// SPDX-License-Identifier: Apache-2.0
//! One card and everything that hangs on it: memory, programs, queues, events, recorded rounds, faults.
//!
//! What the types rule out:
//! - Nothing of one card can be used on another: memory, programs, queues and rounds carry the brand `'id` of their card, and no two cards share one.
//! - No call can go to the wrong card: a card is one thread (`Machine::on`), and its parts cannot leave that thread.
//! - Nothing can be used after its end: nothing is ever given back. The engine takes everything at start and ends by ending its process.
//! - A queue can never be "in recording": a round is recorded on lanes, and they exist only while `Card::record` runs.
//! - A recorded round cannot wait for something outside itself: a lane waits for marks of its own recording only.
//!
//! What they cannot rule out stands behind `unsafe`: the addresses inside the arguments of a launch.
//!
//! The compiler as witness. With one card this is a program:
//! ```
//! # use card::*;
//! fn fill<'a>(queue: &Queue<'a>, place: Place<'a>) -> Done { queue.fill(place, Fill::Bytes(0)) }
//! fn run<'a>(queue: &Queue<'a>, round: &Round<'a>) -> Done { queue.run(round) }
//! fn record(card: &Card) -> Done<usize> { let mut lanes = 0; card.record(0, |_lane| { lanes += 1; Ok(()) })?; Ok(lanes) }
//! fn stay<T>(_: T) {}
//! fn here(queue: Queue<'static>) { stay(queue) }
//! ```
//! With two cards, a lane after its recording, or in another thread, none of it is:
//! ```compile_fail
//! # use card::*;
//! fn fill<'a, 'b>(queue: &Queue<'a>, place: Place<'b>) -> Done { queue.fill(place, Fill::Bytes(0)) }
//! ```
//! ```compile_fail
//! # use card::*;
//! fn run<'a, 'b>(queue: &Queue<'a>, round: &Round<'b>) -> Done { queue.run(round) }
//! ```
//! ```compile_fail
//! # use card::*;
//! fn record(card: &Card) -> Done { let mut kept = None; card.record(0, |lane| { kept = Some(lane); Ok(()) })?; Ok(()) }
//! ```
//! ```compile_fail
//! # use card::*;
//! fn go<T: Send>(_: T) {}
//! fn there(queue: Queue<'static>) { go(queue) }
//! ```

mod driver;
mod fault;
mod memory;
mod nodes;
pub mod peers;
mod program;
mod queue;
pub mod seen;
pub mod stands;
mod threads;
mod turn;

pub use driver::Library;
pub use fault::{At, Done, Fault, What};
pub use memory::{Coming, HostBlock, Pages, Place, STEP, Sort, Space};
pub use program::{Function, Program, Shape};
pub use queue::{Event, Fill, Lane, Mark, Orders, Pair, Queue, Round, Stamp, Value, sets, short};
pub use turn::Turn;

use driver::{Context, Driver, Stream};
use std::cell::RefCell;
use std::ffi::{CString, c_int, c_ulong};
use std::marker::PhantomData;
use std::os::unix::process::CommandExt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Ties a thing to one card: `'id` fits nothing but itself, and the thing stays in its thread.
type Brand<'id> = PhantomData<(fn(&'id ()) -> &'id (), *mut ())>;

/// So many hardware channels each card gets. A queue that waits holds up every other queue on its channel, so no two queues may share one, and more queues than channels are refused.
/// An engine has six queues a card at most. Whoever plays many cards on one asks for more by hand, up to 32: every channel takes the driver its time when a card is opened, and it
/// opens one card after the other.
const CHANNELS: usize = 8;
const CHANNELS_ASKED: &str = "CUDA_DEVICE_MAX_CONNECTIONS";

/// Where the program itself lies in memory.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Usual,
    /// Libraries and the driver's own memory far below the places where another process had its own (`Space`): for a player.
    OutOfTheWay,
}

/// What must stand before the first instruction: the number of channels, the layout, and that the system leaves the program's memory where it is. Starts the program
/// once more with all of it and does not return, unless it stands already. Then every thread is to be quick when it wakes. To be called first in `main`.
pub fn prepare(layout: Layout) -> Done {
    prepare_for(layout, &[])
}

/// The same for a program that needs these cards alone: the driver shows it no other. Whoever has set what it may see is asked no further.
pub fn prepare_for(layout: Layout, cards: &[String]) -> Done {
    unsafe extern "C" {
        fn personality(persona: c_ulong) -> c_int;
    }
    const ASK: c_ulong = 0xffff_ffff;
    const BOTTOM_UP: c_ulong = 0x020_0000; // ADDR_COMPAT_LAYOUT
    // SAFETY: only asks.
    let now = unsafe { personality(ASK) } as c_ulong;
    let wanted = if layout == Layout::OutOfTheWay { now | BOTTOM_UP } else { now };
    let left_alone = nodes::leave_memory_alone();
    let only = if std::env::var_os(seen::SEEN).is_none() { seen::only(cards) } else { None };
    if now == wanted && channels().is_some() && only.is_none() {
        // In a container this may be forbidden. All works, only slower.
        if let Err(why) = left_alone {
            eprintln!("honeypot: the system may move this program's memory about while it works, which costs time in every round: {why}");
        }
        if let Err(why) = threads::be_quick() {
            eprintln!("honeypot: the system may let this program's threads wake late and run slowly at first, which costs time in every round: {why}");
        }
        return Ok(());
    }
    // SAFETY: sets a flag that the next start of a program reads.
    unsafe { personality(wanted) };
    let mut arguments = std::env::args_os();
    let name = arguments.next().unwrap_or_default();
    let reason = std::process::Command::new("/proc/self/exe").arg0(name).args(arguments).env(CHANNELS_ASKED, channels().unwrap_or(CHANNELS).to_string()).envs(only.map(|cards| (seen::SEEN, cards))).exec();
    Err(Fault::refused(format!("the program cannot start itself once more: {reason}")))
}

/// The number of channels that stands in the environment, if it is one an engine can work with.
fn channels() -> Option<usize> {
    std::env::var(CHANNELS_ASKED).ok()?.parse().ok().filter(|asked| (CHANNELS..=32).contains(asked))
}

/// The driver, started.
pub struct Machine {
    driver: &'static Driver,
    channels: usize,
    pairs: std::sync::Arc<peers::Pairs>,
    /// The cards that have a thread.
    held: Mutex<Vec<c_int>>,
}

impl Machine {
    /// Once `stopped` is true every wait of the host for a card breaks off. It may lie in memory shared with whoever watches over this program.
    pub fn start(stopped: &'static AtomicBool) -> Done<Self> {
        let channels = channels().ok_or_else(|| Fault::refused(format!("{CHANNELS_ASKED} is not from {CHANNELS} to 32: `prepare` was not called")))?;
        let driver = Box::leak(Box::new(Driver::open(stopped)?));
        // SAFETY: the first call into the driver.
        unsafe { driver.init(0) }?;
        Ok(Self { driver, channels, held: Mutex::default(), pairs: Default::default() })
    }

    /// The cards of this machine: where each sits, and what it is.
    pub fn cards(&self) -> Done<Vec<(String, String)>> {
        let mut count = 0;
        // SAFETY: writes one number.
        unsafe { self.driver.count(&mut count) }?;
        let text = |call: &dyn Fn(*mut std::ffi::c_char, c_int) -> Done| -> Done<String> {
            let mut text = [0 as std::ffi::c_char; 96];
            call(text.as_mut_ptr(), text.len() as c_int)?;
            // SAFETY: the driver ends what it writes with a zero byte, inside of the length it is given.
            Ok(unsafe { std::ffi::CStr::from_ptr(text.as_ptr()) }.to_string_lossy().into_owned())
        };
        (0..count).map(|number| {
            let mut device = 0;
            // SAFETY: the ordinal is within the reported count and the driver writes one device.
            unsafe { self.driver.card_by_number(&mut device, number) }?;
            // SAFETY: text lends the live buffer with its exact capacity for the duration of the call.
            let bus = text(&|at, length| unsafe { self.driver.bus(at, length, device) })?;
            // SAFETY: the model name goes into a fresh buffer under the same bounds.
            Ok((bus, text(&|at, length| unsafe { self.driver.model(at, length, device) })?))
        }).collect()
    }

    /// Runs `work` in a thread of its own, which is this card from its first call to its last. Returns when the card has run dry. The same card can be
    /// held twice, as if it were two; that is for trials with fewer cards than an engine has.
    pub fn on<R: Send>(&self, bus: &str, ordinal: u32, work: impl for<'id> FnOnce(&Card<'id>) -> Done<R> + Send) -> Done<R> {
        std::thread::scope(|scope| {
            let name = std::thread::Builder::new().name(format!("card {ordinal}"));
            let thread = name.spawn_scoped(scope, || {
                fault::HERE.set(Some(ordinal));
                stands::drives(ordinal);
                let card = Card::open(self, bus)?;
                let result = work(&card)?;
                card.finish(Duration::from_secs(10))?;
                Ok((result, stands::finish()))
            }).map_err(|why| Fault::refused(format!("no thread for card {ordinal}: {why}")))?;
            let (result, trace) = thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
            trace();
            Ok(result)
        })
    }
}

/// One card, held by the thread that drives it.
pub struct Card<'id> {
    driver: &'static Driver,
    pairs: std::sync::Arc<peers::Pairs>,
    device: c_int,
    context: Context,
    /// Every queue of this card, to run it dry and to count them.
    channels: usize,
    queues: RefCell<Vec<Stream>>,
    /// Streams on which rounds are recorded and which no recording uses now; nothing ever runs on them.
    lanes: RefCell<Vec<Stream>>,
    brand: Brand<'id>,
}

impl<'id> Card<'id> {
    fn open(machine: &Machine, bus: &str) -> Done<Self> {
        let driver = machine.driver;
        let (mut device, mut context, mut same) = (0, Context::NONE, 0);
        let name = CString::new(bus).map_err(|_| Fault::refused("not the name of a card's place"))?;
        const HOST_ADDRESS_IS_CARD_ADDRESS: c_int = 91;
        // SAFETY: each call writes into the local it is given; `name` ends in a zero byte. The primary context is the one NVIDIA's libraries use too.
        unsafe {
            driver.card_by_bus(&mut device, name.as_ptr()).at(|| format!("card at {bus}"))?;
            driver.can(&mut same, HOST_ADDRESS_IS_CARD_ADDRESS, device)?;
            let mut held = machine.held.lock().expect("no holder panics");
            if held.contains(&device) { driver.another(&mut context, 0, device) } else { driver.retain(&mut context, device) }?;
            held.push(device);
            driver.set_current(context)?;
        }
        if same != 1 {
            return Err(Fault::refused("this card does not see host memory at the host's own address"));
        }
        Ok(Self { driver, device, context, channels: machine.channels, pairs: machine.pairs.clone(), queues: RefCell::default(), lanes: RefCell::default(), brand: PhantomData })
    }

    /// Returns when everything given to the card's queues is done.
    pub fn finish(&self, limit: Duration) -> Done {
        self.queues.borrow().iter().try_for_each(|stream| queue::finish(self.driver, *stream, limit))
    }

    /// A fault, once the program has been stopped: for whoever waits for something else than the card.
    pub fn go_on(&self) -> Done {
        if self.driver.stopped.load(Ordering::Relaxed) { Err(Fault::new(What::Stopped)) } else { Ok(()) }
    }

}
