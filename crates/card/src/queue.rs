// SPDX-License-Identifier: Apache-2.0
//! Queues of work on a card, events between them, and rounds: launches recorded once and started as one.

use crate::driver::{self, Driver, Graph, Making, NOT_READY, Node, Runnable, Stream, answers};
use crate::fault::{At, Done, Fault, What};
use crate::memory::{HostBlock, Place, Sort};
use crate::program::{Function, Shape};
use crate::{Brand, Card};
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

// A single DMA must lie inside one registration on each side, including
// when a bank is read back on a different card from the one that wrote it.
fn copy_parts<'id>(to: Place<'id>, from: Place<'id>) -> impl Iterator<Item = (u64, u64)> {
    let mut at = 0;
    std::iter::from_fn(move || {
        if at == to.bytes() {
            return None;
        }
        let bytes = to.registered(at).min(from.registered(at));
        let offset = at;
        at += bytes;
        Some((offset, bytes))
    })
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
        for (at, bytes) in copy_parts(to, from) {
            // SAFETY: matching subranges of the two places, never given back.
            unsafe { driver.copy(to.address() + at, from.address() + at, bytes as usize, on) }?;
        }
        Ok(())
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
    /// The card writes here how many ticks have passed, their low word; readable even after a fault, when the driver answers nothing else any more.
    passed: HostBlock<'id>,
    /// Ticks put in line, and how many had passed when somebody last looked.
    ticks: Cell<u64>,
    seen: Cell<u64>,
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
        if self.queues.borrow().len() == self.channels {
            return Err(Fault::refused(format!("more than {} queues: two would share a channel, and one that waits would hold up the other", self.channels)));
        }
        self.queues.borrow_mut().push(stream);
        Ok(Queue { driver: self.driver, stream, passed: self.host_block(4)?, ticks: Cell::new(0), seen: Cell::new(0) })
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
        let packets = (0..bytes.div_ceil(LIMIT)).map(|i| {
            let part = |p: Place<'id>| p.part(i * LIMIT, LIMIT.min(bytes - i * LIMIT)).expect("a packet lies in its block");
            (part(to), part(from))
        });
        self.batch(&packets.collect::<Vec<_>>())
    }

    /// The same as [`Orders::copy`] for each in turn, in as few calls of the driver as they need: each call costs the host 2 to 8 us, and a card that waits 3.5 to 5.
    pub fn copies(&self, all: &[Pair<'id>]) -> Done {
        if let Some((to, from)) = all.iter().find(|(to, from)| to.bytes() != from.bytes()) {
            return Err(Fault::refused(format!("a copy of {} bytes into {}", from.bytes(), to.bytes())));
        }
        // A pitched copy can span multiple registrations even if its
        // individual lines do not. Keep these transfers on the queue.
        if all.iter().any(|(to, from)| to.has_pins() || from.has_pins()) {
            return all.iter().try_for_each(|&(to, from)| self.copy(to, from));
        }
        let all: Vec<_> = all.iter().copied().filter(|(to, _)| to.bytes() > 0).collect();
        calls(&all).iter().try_for_each(|call| match call {
            Call::Copies(these) => if let [(to, from)] = these[..] { self.copy(to, from) } else { self.batch(these) },
            Call::Lines { first: (to, from), steps: [far_to, far_from], count } => {
                let what = driver::Lines { from: driver::Side::new(from.address(), *far_from), to: driver::Side::new(to.address(), *far_to), width: to.bytes() as usize, lines: *count };
                // SAFETY: every line is one of the copies that were given, and none of their places is ever given back.
                unsafe { self.driver.copy_lines(&what, self.stream) }.at(|| format!("{count} lines of {} bytes", to.bytes()))
            }
        })
    }

    /// The card does them in any order. They are of equal lengths on both sides, and none writes where another reads or writes.
    fn batch(&self, all: &[Pair<'id>]) -> Done {
        let mut to: Vec<_> = all.iter().map(|(to, _)| to.address()).collect();
        let mut from: Vec<_> = all.iter().map(|(_, from)| from.address()).collect();
        let mut sizes: Vec<_> = all.iter().map(|(to, _)| to.bytes() as usize).collect();
        // CU_MEMCPY_SRC_ACCESS_ORDER_STREAM. Both ends live forever.
        let mut attrs = driver::CopyAttributes { order: 1, src: [0; 2], dst: [0; 2], flags: 0 };
        let (mut first, mut failed) = (0, usize::MAX);
        // SAFETY: full arrays, one attribute range starting at zero, all addresses within checked places that are never given back. The driver copies the list.
        unsafe {
            self.driver.batch(to.as_mut_ptr(), from.as_mut_ptr(), sizes.as_mut_ptr(), all.len(),
                &mut attrs, &mut first, 1, &mut failed, self.stream)
        }.at(|| format!("copy {failed} of {}", all.len()))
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
    pub fn tick(&self) -> Done<u64> {
        self.ticks.set(self.ticks.get() + 1);
        self.write_value(self.passed.place().part(0, 4).expect("the block holds a word"), Value::Word(self.ticks.get() as u32))?;
        Ok(self.ticks.get())
    }

    /// How many ticks the card has passed; what it wrote into host memory before them is there. After a fault: the work before tick `passed() + 1` is the first
    /// that did not end.
    pub fn passed(&self) -> u64 {
        let word = self.passed.word(0);
        fence(Ordering::Acquire);
        self.seen.set(whole(self.seen.get(), word));
        self.seen.get()
    }
}

/// The count whose low word is `word`: fewer than 2^32 have come since it stood at `seen`.
fn whole(seen: u64, word: u32) -> u64 {
    seen + u64::from(word.wrapping_sub(seen as u32))
}

/// Where to, and from where.
pub type Pair<'id> = (Place<'id>, Place<'id>);

/// What the driver is told at once.
#[derive(Clone, Debug)]
enum Call<'id> {
    Copies(Vec<Pair<'id>>),
    /// So many equal copies, from one to the next equally far on both sides, such as a page of a chat in every layer. For the driver they are the lines of one copy.
    Lines { first: Pair<'id>, steps: [u64; 2], count: usize },
}

/// These copies in sets, one to be done behind the other. Within a set the card can do what it likes first: none writes where another reads or writes.
pub fn sets<'a, 'id>(mut all: &'a [Pair<'id>]) -> impl Iterator<Item = &'a [Pair<'id>]> {
    std::iter::from_fn(move || {
        let (now, later) = (!all.is_empty()).then(|| all.split_at(apart(all)))?;
        all = later;
        Some(now)
    })
}

/// Whether a launch that reads and writes them brings these copies as soon as the card's copy engines would: all in words of four bytes, and not much. More to or
/// from the host takes the card longer than the driver takes to say it, and the engines leave its programs alone meanwhile; for more of its own they are quick.
/// Measured on a V100 behind PCIe 3.0: a launch takes 6 us and 0.16 for each KiB from the host, the engines 9 us, 2.4 for each copy and 0.07 for each KiB.
pub fn short(set: &[Pair]) -> bool {
    const HOST: u64 = 32 << 10;
    const CARD: u64 = 1 << 20;
    let words = |(to, from): &Pair| [to.address(), from.address(), to.bytes()].iter().all(|n| n.is_multiple_of(4));
    let far = |(to, from): &Pair| [to.sort(), from.sort()].contains(&Sort::Host);
    let bytes = |those: bool| set.iter().filter(|pair| far(pair) == those).map(|(to, _)| to.bytes()).sum::<u64>();
    let from_host = set.iter().filter(|pair| far(pair)).count() as u64;
    set.iter().all(words) && bytes(true) <= HOST * (1 + from_host) && bytes(false) <= CARD
}

/// Calls that have the same outcome one after the other as the copies have, whatever the card does first within a call.
fn calls<'id>(all: &[Pair<'id>]) -> Vec<Call<'id>> {
    let mut calls = vec![];
    for mut now in sets(all) {
        let mut single = vec![];
        while let [first, ..] = now {
            let (steps, count) = lines(now);
            if count > 1 { calls.push(Call::Lines { first: *first, steps, count }) } else { single.push(*first) }
            now = &now[count..];
        }
        if !single.is_empty() {
            calls.push(Call::Copies(single));
        }
    }
    calls
}

/// So many copies from the first on are lines of one: how far apart, and how many. One alone is none.
fn lines(all: &[Pair]) -> ([u64; 2], usize) {
    /// The driver takes no lines that are further apart (CU_DEVICE_ATTRIBUTE_MAX_PITCH, every card).
    const FURTHEST: u64 = i32::MAX as u64;
    /// Two lines are not worth a call of their own.
    const WORTH: usize = 3;
    let step = |[one, next]: &[Pair; 2]| {
        let steps = [next.0.address().checked_sub(one.0.address())?, next.1.address().checked_sub(one.1.address())?];
        (next.0.bytes() == one.0.bytes() && steps.iter().all(|step| (one.0.bytes()..=FURTHEST).contains(step))).then_some(steps)
    };
    let mut pairs = all.array_windows();
    let Some(first) = pairs.next().and_then(step) else { return ([0; 2], 1) };
    let count = 2 + pairs.take_while(|pair| step(pair) == Some(first)).count();
    if count < WORTH { ([0; 2], 1) } else { (first, count) }
}

/// So many copies from the first on have nothing to do with each other: none writes where another reads or writes. One at least.
fn apart(all: &[Pair]) -> usize {
    let ends = |(copy, (to, from)): (usize, &Pair)| [(to.address(), to.bytes(), true, copy), (from.address(), from.bytes(), false, copy)];
    let mut places: Vec<_> = all.iter().enumerate().flat_map(ends).collect();
    places.sort_unstable();
    // of the first `count`, the later one of two that meet
    let meet = |count: usize| {
        let (mut written, mut any) = ((0, 0), (0, 0)); // what reaches furthest up to here, and whose it is
        for &(at, bytes, writes, copy) in places.iter().filter(|place| place.3 < count) {
            let (end, other) = if writes { any } else { written };
            if at < end {
                return Some(copy.max(other));
            }
            any = any.max((at + bytes, copy));
            if writes {
                written = written.max((at + bytes, copy));
            }
        }
        None
    };
    let mut count = all.len();
    while let Some(later) = meet(count) {
        count = later;
    }
    count.max(1)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn place<'id>(at: u64, bytes: u64) -> Place<'id> {
        Place::new(at, bytes, Sort::Card)
    }

    /// A round is late if it is not through after seconds, so far fewer than 2^32 ticks lie between two looks.
    #[test]
    fn ticks_count_on_when_the_cards_word_runs_over() {
        const OVER: u64 = 1 << 32;
        assert_eq!([(0, 0), (0, 3), (3, 3), (OVER - 1, u32::MAX), (OVER - 1, 0), (OVER - 2, 5), (3 * OVER + 7, 9)].map(|(seen, word)| whole(seen, word)), [
            0, 3, 3, OVER - 1, OVER, OVER + 5, 3 * OVER + 9
        ]);
    }

    #[test]
    fn a_quarter_and_a_stage_packet_each_cross_two_pins() {
        // First crossing on rank two and the full prefix at bank eleven.
        let base = 0x10_0000_0000;
        let ends = [base + (1 << 30), base + 76_896_731_136, base + 77_970_472_960];
        let shared = Place::shared(base, 77_970_472_960, &ends);
        for (start, len, first) in [(76_894_470_144, 4_423_680, 2_260_992), (1_018_217_728, 83_820_592, 55_524_096)] {
            let part = shared.part(start - 64, len + 64).unwrap().part(64, len).unwrap();
            let card = place(0, len);
            let expected = [(0, first), (first, len - first)];
            assert_eq!(copy_parts(card, part).collect::<Vec<_>>(), expected);
            assert_eq!(copy_parts(part, card).collect::<Vec<_>>(), expected);
            let whole = Place::new(part.address(), len, Sort::Host);
            assert_eq!(copy_parts(card, whole).collect::<Vec<_>>(), [(0, len)]);
        }
        let range = shared.part(0, 77_970_472_960).unwrap();
        assert_eq!(copy_parts(place(0, range.bytes()), range).count(), 3);
    }

    /// Of each call how many copies it stands for, as a negative number for lines.
    fn counts(all: &[Pair]) -> Vec<isize> {
        calls(all).iter().map(|call| match call {
            Call::Copies(these) => these.len() as isize,
            Call::Lines { count, .. } => -(*count as isize),
        }).collect()
    }

    #[test]
    fn as_few_calls_as_the_copies_need() {
        // a letter from the host, its parts behind each other there and anywhere on the card
        let letter = [(0x1000, 64), (0x7000, 320), (0x3000, 96), (0xa000, 64)];
        let letter: Vec<_> = letter.iter().scan(0xf000_0000, |at, &(to, bytes)| { *at += bytes; Some((place(to, bytes), place(*at - bytes, bytes))) }).collect();
        assert_eq!(counts(&letter), [4]);
        // a page of 4,096 bytes in 96 tables, 1 MiB apart
        let page = |table: u64, page: u64| place(0x10_0000 * table + 4096 * page, 4096);
        let fork = |to, from| (0..96).map(move |t| (page(t, to), page(t, from)));
        assert_eq!(counts(&fork(5, 0).collect::<Vec<_>>()), [-96]);
        assert_eq!(counts(&letter.iter().copied().chain(fork(5, 4)).collect::<Vec<_>>()), [-96, 4]);
        // one page to two others; then the page made just now copied on
        assert_eq!(counts(&fork(5, 0).chain(fork(7, 0)).collect::<Vec<_>>()), [-96, -96]);
        assert_eq!(counts(&fork(5, 0).chain(fork(7, 5)).collect::<Vec<_>>()), [-96, -96]);
        // a branch of a tree moves up: first its row 2, then its row 5 to where 2 was, in two tables that are not worth lines
        let branch: Vec<_> = [(1, 2), (2, 5)].iter().flat_map(|&(to, from)| (0..2).map(move |t| (page(t, to), page(t, from)))).collect();
        assert_eq!(counts(&branch), [2, 2]);
        // tables too far apart for the driver, and one copy that meets itself
        let far: Vec<_> = (0..4).map(|t| (place(t << 31, 64), place((t << 31) + 64, 64))).collect();
        assert_eq!(counts(&far), [4]);
        assert_eq!(counts(&[(place(0, 8), place(100, 8)), (place(204, 8), place(200, 8)), (place(300, 8), place(400, 8))]), [1, 1, 1]);
        assert_eq!(counts(&[]), []);
    }

    #[test]
    fn a_launch_brings_a_letter_and_no_load() {
        let host = |at, bytes| Place::new(at, bytes, Sort::Host);
        let one = |bytes| [(place(0x1000, bytes), host(0x100, bytes))];
        assert!(short(&one(65_536)));
        assert!(!short(&one(65_540)), "one copy of 64 KiB takes the engines as long as a launch");
        let letter = [(place(0x1000, 65_000), host(0x100, 65_000)), (place(0x20000, 33_304), host(0x20000, 33_304))];
        assert!(short(&letter), "98,304 bytes: 32 KiB more for the second");
        assert!(!short(&[letter[0], (place(0x20000, 33_308), host(0x20000, 33_308))]));
        // six rows of two tables, and where sixty experts went
        let six: Vec<_> = (0..2).map(|n| (place(n << 20, 38_016), host(n << 20, 38_016))).chain((0..60).map(|n| (place(0x40_0000 + 160 * n, 4), host(0x40_0000 + 32 * n, 4)))).collect();
        assert!(short(&six) && six.iter().map(|(to, _)| to.bytes()).sum::<u64>() == 76_272);
        assert!(short(&[letter[0], letter[1], (place(0x40000, 1 << 20), place(0x200000, 1 << 20))]), "what stays on the card counts apart");
        assert!(!short(&[letter[0], letter[1], (place(0x40000, 4), place(0x30000, 4)), (host(0x80000, 32_772), place(0x50000, 32_772))]), "and brings no room for more over the bus");
        assert!(!short(&[(place(0x400000, 4 + (1 << 20)), place(0x200000, 4 + (1 << 20)))]));
        for (to, from, bytes) in [(0x1000, 0x100, 6), (0x1002, 0x100, 8), (0x1000, 0x102, 8)] {
            assert!(!short(&[(place(to, bytes), host(from, bytes))]), "{bytes} bytes from {from:#x} to {to:#x} are no words");
        }
    }

    /// Whatever the card does first within a call: the memory is as after one copy behind the other.
    #[test]
    fn no_order_within_a_call_changes_what_comes_of_it() {
        let mut state = 7u64;
        let mut draw = |below: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % below
        };
        let part = |p: &Place| p.address() as usize..(p.address() + p.bytes()) as usize;
        let (mut together, mut in_lines) = (0, 0);
        for lap in 0..4000 {
            let mut copies: Vec<Pair> = vec![];
            while copies.len() < 9 {
                let (bytes, to, from) = (1 + draw(6), draw(120), draw(120));
                // every other time some equal ones that lie equally far apart
                let count = if lap % 2 == 0 { 1 } else { 1 + draw(4) };
                let steps = [draw(20), draw(20)];
                for k in 0..count {
                    let (to, from) = (to + k * steps[0], from + k * steps[1]);
                    if to.max(from) + bytes <= 128 && to.abs_diff(from) >= bytes {
                        copies.push((place(to, bytes), place(from, bytes)));
                    }
                }
            }
            let begin: Vec<u8> = (0..128).collect();
            let mut right = begin.clone();
            for (to, from) in &copies {
                right.copy_within(part(from), to.address() as usize);
            }
            let (mut back, mut at_once) = (begin.clone(), begin);
            for call in calls(&copies) {
                let these = match call {
                    Call::Copies(these) => these,
                    Call::Lines { first: (to, from), steps, count } => {
                        in_lines += count;
                        (0..count as u64).map(|k| (place(to.address() + k * steps[0], to.bytes()), place(from.address() + k * steps[1], to.bytes()))).collect()
                    }
                };
                together += these.len() - 1;
                for (to, from) in these.iter().rev() {
                    back.copy_within(part(from), to.address() as usize);
                }
                let before = at_once.clone();
                for (to, from) in &these {
                    at_once[part(to)].copy_from_slice(&before[part(from)]);
                }
            }
            assert_eq!((&back, &at_once), (&right, &right), "{copies:?}");
        }
        assert!(together > 4000 && in_lines > 1000, "only {together} were spared a call of their own, {in_lines} as lines");
    }
}
