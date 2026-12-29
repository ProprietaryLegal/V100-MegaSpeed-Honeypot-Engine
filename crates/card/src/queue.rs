// SPDX-License-Identifier: Apache-2.0
//! Queues of work on a card, events between them, and rounds: launches recorded once and started as one.

use crate::driver::{self, Driver, Graph, Making, NOT_READY, Node, Runnable, Stream, answers};
use crate::fault::{At, Done, Fault, What};
use crate::memory::{HostBlock, Place};
use crate::program::{Function, Shape};
use crate::{Brand, CHANNELS, Card};
use std::cell::{Cell, RefCell};
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

/// What a fill writes, over and over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    Bytes(u8),
    Pairs(u16),
    Words(u32),
}

/// A number that queues wait for and write, to keep in step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    Word(u32),
    Long(u64),
}

mod sealed {
    use super::{Driver, Stream};
    pub trait Line {
        fn line(&self) -> (&'static Driver, Stream);
    }
}

/// What can be put in line, on a queue (then the card does it) or on a lane (then it becomes part of the round).
pub trait Orders<'id>: sealed::Line {
    /// # Safety
    /// Every address inside `arguments` lies in memory of this card that is large enough for what the program does with it.
    unsafe fn launch(&self, function: &Function<'id>, shape: &Shape, arguments: &[u8]) -> Done {
        const PACKED: usize = 1;
        const LENGTH: usize = 2;
        if arguments.len() != function.bytes {
            return Err(Fault::refused(format!("{} takes {} bytes of arguments, not {}", function.name, function.bytes, arguments.len())));
        }
        let (driver, on) = self.line();
        let ([gx, gy, gz], [bx, by, bz]) = (shape.grid, shape.block);
        let done = if shape.together {
            // this call takes the arguments only one by one
            let mut each: Vec<*mut c_void> = function.offsets.iter().map(|offset| arguments[*offset..].as_ptr().cast_mut().cast()).collect();
            // SAFETY: the arguments are as long as the program reads (checked above); the driver copies them before it returns; the caller vouches for the addresses.
            unsafe { driver.launch_together(function.entry, gx, gy, gz, bx, by, bz, shape.shared, on, each.as_mut_ptr()) }
        } else {
            let mut length = arguments.len();
            let mut packed = [ptr::without_provenance_mut(PACKED), arguments.as_ptr().cast_mut().cast(), ptr::without_provenance_mut(LENGTH), (&raw mut length).cast(), ptr::null_mut()];
            // SAFETY: as above.
            unsafe { driver.launch(function.entry, gx, gy, gz, bx, by, bz, shape.shared, on, ptr::null_mut(), packed.as_mut_ptr()) }
        };
        done.at(|| format!("launch of {}", function.name))
    }

    fn copy(&self, to: Place<'id>, from: Place<'id>) -> Done {
        if to.bytes() != from.bytes() {
            return Err(Fault::refused(format!("a copy of {} bytes into {}", from.bytes(), to.bytes())));
        }
        let (driver, on) = self.line();
        // SAFETY: both places are of this length and never given back.
        unsafe { driver.copy(to.address(), from.address(), to.bytes() as usize, on) }
    }

    fn fill(&self, to: Place<'id>, with: Fill) -> Done {
        let (driver, on) = self.line();
        let (at, bytes) = (to.address(), to.bytes() as usize);
        let width = match with { Fill::Bytes(_) => 1, Fill::Pairs(_) => 2, Fill::Words(_) => 4 };
        if !bytes.is_multiple_of(width) || !at.is_multiple_of(width as u64) {
            return Err(Fault::refused(format!("a fill of {bytes} bytes at {at:#x} in steps of {width}")));
        }
        // SAFETY: as for a copy; length and alignment fit the width.
        unsafe {
            match with {
                Fill::Bytes(value) => driver.fill8(at, value, bytes, on),
                Fill::Pairs(value) => driver.fill16(at, value, bytes / 2, on),
                Fill::Words(value) => driver.fill32(at, value, bytes / 4, on),
            }
        }
    }

    /// The driver's own handle, for NVIDIA's libraries. They only put work in line with it.
    fn handle(&self) -> *mut c_void {
        self.line().1.0
    }
}

/// A queue of its card: one thing after the other.
pub struct Queue<'id> {
    driver: &'static Driver,
    stream: Stream,
    /// The card writes here how many ticks have passed; readable even after a fault, when the driver answers nothing else any more.
    passed: HostBlock<'id>,
    ticks: Cell<u32>,
}

impl sealed::Line for Queue<'_> {
    fn line(&self) -> (&'static Driver, Stream) {
        (self.driver, self.stream)
    }
}
impl<'id> Orders<'id> for Queue<'id> {}

/// A point in a queue's work for which other queues, or the host, can wait.
pub struct Event<'id> {
    driver: &'static Driver,
    event: driver::Event,
    brand: Brand<'id>,
}

/// A foreign queue can only wait on a record, never on a fresh event.
/// The sole constructor follows a successful cuEventRecord.
#[derive(Clone)]
pub(crate) struct Recorded(driver::Event);

// SAFETY: events live until process exit. cuStreamWaitEvent explicitly
// accepts events recorded in a different context. The issuing thread
// retains exclusive control of the event and when it is recorded again.
unsafe impl Send for Recorded {}

impl<'id> Queue<'id> {
    pub(crate) fn record(&self, event: &Event<'id>) -> Done<Recorded> {
        self.set(event)?;
        Ok(Recorded(event.event))
    }

    pub(crate) fn follow(&self, record: Recorded) -> Done {
        // SAFETY: see Recorded. The driver snapshots this record at submission.
        unsafe { self.driver.wait_event(self.stream, record.0, 0) }
    }
}

impl Event<'_> {
    /// Returns when everything that stood before it, when it was last set, is done.
    pub fn finish(&self, limit: Duration) -> Done {
        // SAFETY: an event is never destroyed.
        until(self.driver, limit, || unsafe { self.driver.query_event(self.event) })
    }
}

/// A look at the card's own clock at a point in a queue's work.
pub struct Stamp<'id>(Event<'id>);

impl<'id> Stamp<'id> {
    /// From another stamp of this card to this one. Both must have been set, and the queue must have passed them.
    pub fn since(&self, from: &Stamp<'id>) -> Done<Duration> {
        let mut ms = 0f32;
        // SAFETY: two events of this card that keep times, never destroyed; writes one number.
        unsafe { self.0.driver.between(&mut ms, from.0.event, self.0.event) }?;
        Ok(Duration::from_secs_f64(f64::from(ms) / 1e3))
    }
}

pub(crate) fn finish(driver: &Driver, stream: Stream, limit: Duration) -> Done {
    // SAFETY: a stream is never destroyed.
    until(driver, limit, || unsafe { driver.query(stream) })
}

fn until(driver: &Driver, limit: Duration, ask: impl Fn() -> Done) -> Done {
    let start = Instant::now();
    crate::stands::inside("a wait for the card", || {
        while answers(ask(), NOT_READY)? {
            if driver.stopped.load(Ordering::Relaxed) {
                return Err(Fault::new(What::Stopped));
            }
            if start.elapsed() > limit {
                return Err(Fault::new(What::Late { after: limit }));
            }
            std::hint::spin_loop();
        }
        Ok(())
    })
}

impl<'id> Card<'id> {
    /// `flags` and `priority` as the driver takes them.
    pub fn queue(&self, flags: u32, priority: i32) -> Done<Queue<'id>> {
        self.enlist(self.stream(flags, priority)?)
    }

    /// The driver's own first queue, which waits for all ordinary queues and makes them wait. Only for repeating a program that used it.
    pub fn first_queue(&self) -> Done<Queue<'id>> {
        self.enlist(Stream(ptr::without_provenance_mut(1)))
    }

    fn enlist(&self, stream: Stream) -> Done<Queue<'id>> {
        if self.queues.borrow().len() == CHANNELS {
            return Err(Fault::refused(format!("more than {CHANNELS} queues: two would share a channel, and one that waits would hold up the other")));
        }
        self.queues.borrow_mut().push(stream);
        Ok(Queue { driver: self.driver, stream, passed: self.host_block(4)?, ticks: Cell::new(0) })
    }

    fn stream(&self, flags: u32, priority: i32) -> Done<Stream> {
        let mut stream = Stream::NONE;
        // SAFETY: writes one handle.
        unsafe { self.driver.stream(&mut stream, flags, priority) }?;
        Ok(stream)
    }

    pub fn event(&self) -> Done<Event<'id>> {
        Ok(Event { driver: self.driver, event: self.bare_event()?, brand: PhantomData })
    }

    pub fn stamp(&self) -> Done<Stamp<'id>> {
        const WITH_TIMES: u32 = 0;
        Ok(Stamp(Event { driver: self.driver, event: self.any_event(WITH_TIMES)?, brand: PhantomData }))
    }

    fn bare_event(&self) -> Done<driver::Event> {
        const WITHOUT_TIMES: u32 = 2;
        self.any_event(WITHOUT_TIMES)
    }

    fn any_event(&self, flags: u32) -> Done<driver::Event> {
        let mut event = driver::Event::NONE;
        // SAFETY: writes one handle.
        unsafe { self.driver.event(&mut event, flags) }?;
        Ok(event)
    }
}

impl<'id> Queue<'id> {
    /// Queue a copy of startup constants. The driver may read them after this call returns.
    /// ```compile_fail
    /// fn temporary<'a>(q: &card::Queue<'a>, to: card::Place<'a>) -> card::Done {
    ///     let bytes = vec![0; 32];
    ///     q.write(to, &bytes)
    /// }
    /// ```
    pub fn write(&self, to: Place<'id>, from: &'static [u8]) -> Done {
        if to.bytes() != from.len() as u64 {
            return Err(Fault::refused(format!("a copy of {} bytes into {}", from.len(), to.bytes())));
        }
        // SAFETY: the lengths match and both places last for the life of the process.
        unsafe { self.driver.write(to.address(), from.as_ptr().cast(), from.len(), self.stream) }
    }

    /// One submission of independent, non-overlapping 64 KiB peer copies.
    pub fn peer_copy(&self, to: Place<'id>, from: Place<'id>) -> Done {
        const LIMIT: u64 = 64 << 10;
        let bytes = from.bytes();
        if bytes == 0 || bytes != to.bytes() || to.address().abs_diff(from.address()) < bytes {
            return Err(Fault::refused("peer copy needs disjoint equal nonempty packets"));
        }
        let count = bytes.div_ceil(LIMIT) as usize;
        let pointers = |p: Place<'id>| (0..count).map(|i| p.address() + i as u64 * LIMIT).collect::<Vec<_>>();
        let (mut dst, mut src) = (pointers(to), pointers(from));
        let mut sizes = vec![LIMIT as usize; count];
        sizes[count - 1] = (bytes - (count - 1) as u64 * LIMIT) as usize;
        // CU_MEMCPY_SRC_ACCESS_ORDER_STREAM. Both endpoints live forever.
        let mut attrs = driver::CopyAttributes { order: 1, src: [0; 2], dst: [0; 2], flags: 0 };
        let (mut first, mut failed) = (0, usize::MAX);
        // SAFETY: full arrays, one attribute range starting at zero, all
        // addresses within the two checked blocks. The driver copies the list.
        unsafe {
            self.driver.batch(dst.as_mut_ptr(), src.as_mut_ptr(), sizes.as_mut_ptr(), count,
                &mut attrs, &mut first, 1, &mut failed, self.stream)
        }.at(|| format!("peer copy {failed} of {count}"))
    }

    pub fn set(&self, event: &Event<'id>) -> Done {
        // SAFETY: handles of this card, never destroyed.
        unsafe { self.driver.set_event(event.event, self.stream) }
    }

    /// Has the card look at its clock when everything before this is done.
    pub fn look(&self, stamp: &Stamp<'id>) -> Done {
        self.set(&stamp.0)
    }

    /// What comes after this waits for what stood before `event` when it was last set.
    pub fn after(&self, event: &Event<'id>) -> Done {
        // SAFETY: as above.
        unsafe { self.driver.wait_event(self.stream, event.event, 0) }
    }

    /// What comes after this waits until the number at `at` is `value` or later (it may run over).
    pub fn wait_value(&self, at: Place<'id>, value: Value) -> Done {
        const AT_LEAST: u32 = 0;
        fits(at, value)?;
        // SAFETY: an aligned number in memory of this card.
        unsafe {
            match value {
                Value::Word(value) => self.driver.wait32(self.stream, at.address(), value, AT_LEAST),
                Value::Long(value) => self.driver.wait64(self.stream, at.address(), value, AT_LEAST),
            }
        }
    }

    /// Writes the number when everything before it is done.
    pub fn write_value(&self, at: Place<'id>, value: Value) -> Done {
        fits(at, value)?;
        // SAFETY: as above.
        unsafe {
            match value {
                Value::Word(value) => self.driver.write32(self.stream, at.address(), value, 0),
                Value::Long(value) => self.driver.write64(self.stream, at.address(), value, 0),
            }
        }
    }

    pub fn run(&self, round: &Round<'id>) -> Done {
        // SAFETY: the borrow keeps the executable alive through launch.
        unsafe { self.driver.run(round.runnable, self.stream) }
    }

    /// Returns when everything given to this queue is done.
    pub fn finish(&self, limit: Duration) -> Done {
        finish(self.driver, self.stream, limit)
    }

    /// Lets the card count one further when everything before is done. The number of this tick.
    pub fn tick(&self) -> Done<u32> {
        self.ticks.set(self.ticks.get() + 1);
        self.write_value(self.passed.place().part(0, 4).expect("the block holds a word"), Value::Word(self.ticks.get()))?;
        Ok(self.ticks.get())
    }

    /// How many ticks the card has passed; what it wrote into host memory before them is there. After a fault: the work before tick `passed() + 1` is the first
    /// that did not end.
    pub fn passed(&self) -> u32 {
        let passed = self.passed.word(0);
        fence(Ordering::Acquire);
        passed
    }
}

fn fits(at: Place, value: Value) -> Done {
    let width = match value { Value::Word(_) => 4, Value::Long(_) => 8 };
    if at.bytes() == width && at.address().is_multiple_of(width) { Ok(()) } else { Err(Fault::refused(format!("a number of {width} bytes at {:#x}, {} bytes", at.address(), at.bytes()))) }
}

/// Launches recorded once; the card runs them as one.
pub struct Round<'id> {
    runnable: Runnable,
    nodes: usize,
    brand: Brand<'id>,
}

impl Round<'_> {
    /// So many launches, copies and fills it holds.
    pub fn nodes(&self) -> usize {
        self.nodes
    }
}

/// A line of work inside a recording (`'r`). Lanes run beside each other except where one waits for a mark of another.
pub struct Lane<'r, 'id> {
    card: &'r Card<'id>,
    stream: Stream,
    /// The streams this recording has taken.
    taken: &'r RefCell<Vec<Stream>>,
    recording: PhantomData<fn(&'r ()) -> &'r ()>,
}

/// A point in a lane, for which other lanes of the same recording can wait.
pub struct Mark<'r, 'id> {
    card: &'r Card<'id>,
    event: driver::Event,
    taken: &'r RefCell<Vec<Stream>>,
    recording: PhantomData<fn(&'r ()) -> &'r ()>,
}

impl sealed::Line for Lane<'_, '_> {
    fn line(&self) -> (&'static Driver, Stream) {
        (self.card.driver, self.stream)
    }
}
impl<'id> Orders<'id> for Lane<'_, 'id> {}

impl<'r, 'id> Lane<'r, 'id> {
    pub fn mark(&self) -> Done<Mark<'r, 'id>> {
        let event = self.card.bare_event()?;
        // SAFETY: live handles of this card.
        unsafe { self.card.driver.set_event(event, self.stream) }?;
        Ok(Mark { card: self.card, event, taken: self.taken, recording: PhantomData })
    }

    /// What comes after this in the lane waits for the mark.
    pub fn after(&self, mark: &Mark<'r, 'id>) -> Done {
        // SAFETY: as above.
        unsafe { self.card.driver.wait_event(self.stream, mark.event, 0) }
    }
}

impl<'r, 'id> Mark<'r, 'id> {
    /// A new lane that begins behind this mark. (A stream enters a recording by waiting for something in it, so there is no other way to begin one.)
    pub fn lane(&self) -> Done<Lane<'r, 'id>> {
        let lane = Lane { card: self.card, stream: self.card.take(self.taken)?, taken: self.taken, recording: PhantomData };
        lane.after(self)?;
        Ok(lane)
    }
}

impl<'id> Card<'id> {
    /// A stream for a lane. None ever runs anything, so they are used again and need no channel of their own.
    fn take(&self, taken: &RefCell<Vec<Stream>>) -> Done<Stream> {
        const BESIDE_THE_FIRST_QUEUE: u32 = 1;
        let free = self.lanes.borrow_mut().pop();
        let stream = match free {
            Some(stream) => stream,
            None => self.stream(BESIDE_THE_FIRST_QUEUE, 0)?,
        };
        taken.borrow_mut().push(stream);
        Ok(stream)
    }

    /// Records what `work` puts on the lane it is given, and on lanes that start from marks of it. `flags` as the driver takes them.
    pub fn record(&self, flags: u64, work: impl for<'r> FnOnce(Lane<'r, 'id>) -> Done) -> Done<Round<'id>> {
        const OTHER_WORK_GOES_ON: c_int = 2;
        let taken = RefCell::default();
        let stream = self.take(&taken)?;
        let (mut graph, mut nodes, mut runnable) = (Graph::NONE, 0, Runnable::NONE);
        let mut making = Making { flags, upload: Stream::NONE, culprit: Node::NONE, result: 0 };
        // SAFETY: live handles and locals to write into; a null list only asks for the number of nodes.
        unsafe {
            self.driver.begin(stream, OTHER_WORK_GOES_ON)?;
            work(Lane { card: self, stream, taken: &taken, recording: PhantomData })?;
            self.driver.end(stream, &mut graph).at(|| "end of a recording".into())?;
            self.driver.nodes(graph, ptr::null_mut(), &mut nodes)?;
            self.driver.make(&mut runnable, graph, &mut making).at(|| format!("a round of {nodes} launches, reason {}", making.result))?;
            // The executable owns its steps. Forgetting it later does not free the capture.
            self.driver.discard(graph)?;
        }
        self.lanes.borrow_mut().append(&mut taken.into_inner());
        Ok(Round { runnable, nodes, brand: PhantomData })
    }

    /// Gives back what a recording has of the card's memory. One that is at work ends first; the driver sees to that.
    pub fn forget(&self, round: Round<'id>) -> Done {
        // SAFETY: a live handle of this card, and nobody else has it.
        unsafe { self.driver.unmake(round.runnable) }
    }
}

/// Paired trial only. The host must submit all work while execution is
/// stopped. A failed check or blocked driver call must still open the
/// gate before CUDA tears down the context.
#[cfg(feature = "rail-trial")]
impl<'id> Card<'id> {
    pub fn gated(&self, q: &Queue<'id>, submit: impl FnOnce() -> Done) -> Done {
        use std::sync::{atomic::AtomicU32, mpsc};
        let gate = self.host_block(4096)?.place().part(0, 4).unwrap();
        // SAFETY: a fresh aligned zeroed word, pinned for the process.
        // The guard releases it once. The device only reads it.
        let flag = unsafe { &*(gate.address() as *const AtomicU32) };
        let (sent, seen) = mpsc::channel();
        std::thread::scope(|scope| {
            let release = scope.spawn(move || {
                let result = seen.recv_timeout(Duration::from_secs(1));
                flag.store(1, Ordering::Release);
                result
            });
            q.wait_value(gate, Value::Word(1))?;
            let result = submit();
            let _ = sent.send(());
            let ahead = release.join().unwrap();
            result?;
            ahead.map_err(|e| Fault::refused(format!("host blocked submitting to a parked queue: {e}")))
        })
    }
}
