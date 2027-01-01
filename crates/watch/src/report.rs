// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::round::{Order, Ticks};
use std::cell::Cell;
use std::io::{self, Write};
use std::process::Command;
use std::sync::OnceLock;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

/// Process exit status. The supervisor also compares the stable fault key.
#[derive(Clone, Copy)]
#[repr(i32)]
pub enum Exit {
    Late = 70,
    Driver = 71,
    Memory = 72,
    Library = 73,
    Refused = 74,
    Worker = 75,
    Panic = 76,
    Stale = 77,
    Startup = 78,
    Stopped = 79,
}

pub(super) enum Cause {
    Card(Fault),
    Late { card: CardNo, order: Order, number: Number, step: &'static str, after: Duration, ticks: Option<Ticks> },
    Stale(Duration),
    Startup(Duration),
    Worker(CardNo),
    Panic { card: Option<CardNo>, detail: String },
}

pub(super) struct Failure {
    /// No other team met a fault before.
    first: bool,
    was: Phase,
    cause: Cause,
    time: SystemTime,
    thread: thread::Thread,
}

impl Failure {
    pub fn new(was: Phase, cause: Cause, first: bool) -> Self {
        Self { first, was, cause, time: SystemTime::now(), thread: thread::current() }
    }

    pub fn reason(&self) -> String {
        match &self.cause {
            Cause::Card(e) => e.to_string(),
            Cause::Late { card, order, number, step, after, ticks } => {
                let order = match order {
                    Order::Work(piece) => format!("order {}", piece.0),
                    Order::Probe => "idle probe".into(),
                };
                let ticks = ticks.map_or_else(|| "ticks unknown".into(), |t| format!("tick {} issued, {} passed", t.issued, t.passed));
                format!("card {} {order} round {} step {step} late after {after:?}, {ticks}", card.0, number.0)
            }
            Cause::Stale(limit) => format!("no complete round in {limit:?}"),
            Cause::Startup(limit) => format!("still starting after {limit:?}"),
            Cause::Worker(id) => format!("card {} thread returned", id.0),
            Cause::Panic { card, detail } => match card {
                Some(id) => format!("card {} {detail}", id.0),
                None => detail.clone(),
            },
        }
    }

    fn status(&self) -> (Exit, String) {
        match &self.cause {
            Cause::Card(e) => {
                let (code, key) = match &e.what {
                    What::Driver { call, code, .. } => (Exit::Driver, format!("{call} {code}")),
                    What::Taken { bytes, .. } => (Exit::Memory, format!("address for {bytes} bytes")),
                    What::Library { name, .. } => (Exit::Library, name.clone()),
                    What::Refused(why) => (Exit::Refused, why.clone()),
                    What::Late { .. } => (Exit::Late, format!("{:?}", e.place)),
                    What::Stopped => (Exit::Stopped, "stop".into()),
                };
                (code, format!("{:?} {key}", e.card))
            }
            Cause::Late { card, step, .. } => (Exit::Late, format!("card {} {step}", card.0)),
            Cause::Startup(_) => {
                let Phase::Starting { step, .. } = self.was else { unreachable!() };
                (Exit::Startup, step.into())
            }
            Cause::Stale(_) => (Exit::Stale, "stale".into()),
            Cause::Worker(_) => (Exit::Worker, self.reason()),
            Cause::Panic { .. } => (Exit::Panic, self.reason()),
        }
    }
}

thread_local! {
    /// The team and the card this thread works for.
    static CARD: Cell<Option<(usize, CardNo)>> = const { Cell::new(None) };
}

fn line(time: SystemTime, thread: &thread::Thread, words: &str) -> String {
    let at = time.duration_since(UNIX_EPOCH).expect("clock before 1970");
    format!("{}.{:06} {:?} {:?} {:?}", at.as_secs(), at.subsec_micros(), thread.id(), thread.name(), words)
}

static FAREWELL: OnceLock<fn()> = OnceLock::new();
static PROCESS_WATCHES: OnceLock<Vec<Watch>> = OnceLock::new();

/// Once the report of a fault is out, `work` runs, and then the process is gone. It must come back soon.
pub fn before_the_end(work: fn()) {
    assert!(FAREWELL.set(work).is_ok(), "one farewell a process");
}

/// The process ends here and now. By way of `process::exit` the driver would tidy up first, and for that it waits until every program in line is through: beside a
/// card that has stopped each of them looks for that card's words. MEASURED on twelve cards, with a tenth of a second for each: after two and a half minutes it was still at it.
/// Once the process is gone the system takes the cards back, and none of them reports an error.
fn leave(exit: Exit) -> ! {
    unsafe extern "C" {
        fn _exit(status: std::ffi::c_int) -> !;
    }
    if let Some(work) = FAREWELL.get() {
        work()
    }
    // SAFETY: it ends every thread, whatever that is in.
    unsafe { _exit(exit as i32) }
}

/// Ends the process cleanly with status 0 without running user-space `atexit` handlers (such as the
/// driver's sequential page-by-page teardown of contexts and pinned host memory). Call only after
/// every card queue has finished, every archive is synced, open answers are drained, and stdio is
/// flushed; as in [`leave`], the kernel reclaims all cards and memory in bulk and no card reports an error.
/// If any team's watch has already tripped a fault (or expired), parks so the fault guard finishes
/// writing `HONEYPOT-FAULT` and exits with its fault code instead of 0.
pub fn end_clean() -> ! {
    if let Some(watches) = PROCESS_WATCHES.get() {
        for w in watches {
            if w.phase().is_err() {
                park();
            }
        }
        if watches[0].0.house.fault.swap(true, Ordering::AcqRel) {
            park();
        }
    }
    unsafe extern "C" {
        fn _exit(status: std::ffi::c_int) -> !;
    }
    // SAFETY: caller has drained all orders, synchronized all card queues, flushed archives and stdio.
    unsafe { _exit(0) }
}

impl Watch {
    /// The watch of a process with one team.
    pub fn start(cards: NonZeroU8, capacity: NonZeroUsize, startup: Duration) -> io::Result<Self> {
        Ok(Self::teams(NonZeroUsize::MIN, cards, capacity, startup)?.remove(0))
    }

    /// A watch for each of so many teams of so many cards. Start once, after
    /// card::prepare and before opening the driver. Reserve one slot per
    /// order a team's desk can have in flight. The hook must report before
    /// the release profile aborts on panic.
    pub fn teams(teams: NonZeroUsize, cards: NonZeroU8, capacity: NonZeroUsize, startup: Duration) -> io::Result<Vec<Self>> {
        static STARTED: AtomicBool = AtomicBool::new(false);
        if Instant::now().checked_add(startup).is_none() || startup.is_zero() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid startup deadline"));
        }
        if STARTED.swap(true, Ordering::AcqRel) {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "watch already started"));
        }
        let house = House::new();
        let all: Vec<_> = (0..teams.get()).map(|team| Self::new(house, team, cards, capacity, startup, Duration::from_secs(60))).collect();
        let (up, standing) = mpsc::channel();
        for watch in all.iter().cloned() {
            let reporter = watch.clone().reporter(up.clone())?;
            let up = up.clone();
            thread::Builder::new().name("watch".into()).spawn(move || {
                stands(&up);
                drop(up);
                watch.guard(reporter)
            })?;
        }
        drop(up);
        for _ in 0..2 * teams.get() {
            standing.recv().map_err(|_| io::Error::other("a thread of the watch did not come up"))?;
        }
        let _ = PROCESS_WATCHES.set(all.clone());
        let hook = all.clone();
        std::panic::set_hook(Box::new(move |info| {
            let (team, card) = CARD.get().map_or((0, None), |(team, card)| (team, Some(card)));
            hook[team].trip(Cause::Panic { card, detail: info.to_string() });
            park()
        }));
        Ok(all)
    }

    fn reporter(self, up: mpsc::Sender<()>) -> io::Result<Reporter> {
        let (tell, told) = mpsc::sync_channel::<(Arc<Failure>, Exit, String)>(1);
        let (done, written) = mpsc::sync_channel(1);
        thread::Builder::new().name("fault".into()).spawn(move || {
            stands(&up);
            drop(up);
            let Ok((fault, exit, key)) = told.recv() else { return };
            if let Err(e) = self.write_report(&fault, exit, &key) {
                let _ = writeln!(io::stderr(), "fault report incomplete: {e}");
            }
            let _ = done.send(());
        })?;
        Ok(Reporter { tell, written })
    }

    /// Waits for a fault of this team. The first one of the process is reported and ends it.
    fn guard(self, reporter: Reporter) -> ! {
        let fault = self.wait_for_fault();
        if !fault.first {
            park()
        }
        let (exit, key) = fault.status();
        if reporter.tell.send((fault, exit, key)).is_ok() {
            // A blocked journal or log must never hold up process exit. Written or not: two seconds are what a report may take.
            let _ = reporter.written.recv_timeout(Duration::from_secs(2));
        }
        leave(exit)
    }

    pub fn die(&self, fault: Fault) -> ! {
        self.trip(Cause::Card(fault));
        park()
    }

    /// Within Machine::on. A card's loop serves until the desk has [ended](Self::end). One that returns before that is a fault.
    pub fn drive(&self, id: CardNo, work: impl FnOnce() -> Done) {
        CARD.set(Some((self.team(), id)));
        match work() {
            Ok(()) if matches!(self.phase(), Ok(Phase::Ending)) => (),
            Ok(()) => {
                self.trip(Cause::Worker(id));
                park()
            }
            Err(mut e) => {
                e.card.get_or_insert(id.0.into());
                self.die(e)
            }
        }
    }

    /// One physical line even for embedded newlines. Use operational words only.
    pub fn event(&self, words: &str) -> io::Result<()> {
        let event = line(SystemTime::now(), &thread::current(), words);
        {
            let mut b = self.0.board.lock().unwrap();
            if matches!(b.state, State::Fault(_)) {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "engine stopped"));
            }
            if b.events.len() == 1000 {
                b.events.pop_front();
            }
            b.events.push_back(event.clone());
        }
        writeln!(io::stderr(), "{event}")
    }

    fn write_report(&self, fault: &Failure, exit: Exit, key: &str) -> io::Result<()> {
        // Before anything is written: writing takes time, and the threads go on.
        let stands = card::stands::all();
        let mut out = io::stderr();
        writeln!(out, "HONEYPOT-FAULT {} {key:?}", exit as i32)?;
        writeln!(out, "{}", line(fault.time, &fault.thread, &format!("team {}: {}", self.team(), fault.reason())))?;
        writeln!(out, "before fault: {:?}", fault.was)?;
        let (inventory, events) = {
            let b = self.0.board.lock().unwrap();
            (b.inventory(), b.events.clone())
        };
        write!(out, "{inventory}{stands}")?;
        writeln!(out, "last {} events", events.len())?;
        for event in events {
            writeln!(out, "{event}")?;
        }
        writeln!(out, "Xid in last minute (inconclusive until complete)")?;
        kernel(&mut out, fault.time)?;
        // A trace may be long, so it comes last.
        write!(out, "{}", card::stands::kept())
    }
}

/// The thread that writes the report. It is there from the start, and so is its memory: a program that falls apart may give memory back, and until that is done nobody in it gets
/// any from the system, neither for a new thread nor for the first words of one. MEASURED, 2026-12-29: 203 GB of tables, 18 s, and the report never came.
struct Reporter {
    tell: mpsc::SyncSender<(Arc<Failure>, Exit, String)>,
    written: mpsc::Receiver<()>,
}

/// A thread cuts what it needs from a piece of memory of its own, which it fetches when it first needs any. When it says that it stands it has it.
fn stands(up: &mpsc::Sender<()>) {
    drop(std::hint::black_box(Vec::<u8>::with_capacity(1 << 16)));
    let _ = up.send(());
}

fn park() -> ! {
    loop {
        thread::park();
    }
}

fn kernel(out: &mut impl Write, when: SystemTime) -> io::Result<()> {
    let end = when.duration_since(UNIX_EPOCH).map_err(io::Error::other)?;
    let stamp = |d: Duration| format!("@{}.{:06}", d.as_secs(), d.subsec_micros());
    let result = Command::new("journalctl")
        .args(["-k", "--no-pager", "-o", "short-unix"])
        .arg("--since")
        .arg(stamp(end.saturating_sub(Duration::from_secs(60))))
        .arg("--until")
        .arg(stamp(end))
        .output()?;
    if !result.status.success() || !result.stderr.is_empty() {
        return writeln!(out, "Xid inconclusive: {} {}", result.status, String::from_utf8_lossy(&result.stderr));
    }
    let log = String::from_utf8(result.stdout).map_err(io::Error::other)?;
    let mut count = 0;
    for entry in log.lines().filter(|s| s.contains("Xid")) {
        writeln!(out, "{entry}")?;
        count += 1;
    }
    writeln!(out, "Xid lines: {count}")
}
