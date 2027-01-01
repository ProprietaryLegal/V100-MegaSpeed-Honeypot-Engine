// SPDX-License-Identifier: Apache-2.0
//! One watch per team, the cards that carry one copy of the model together.
//! All teams of a process are started at once, before the driver. Give
//! [Watch::stop] to card::Machine::start. Run each card loop inside
//! [Watch::drive]. The first fault of any team ends the process, and only
//! that one is reported.
//!
//! * Starting -> Starting on progress. The original start deadline stays.
//! * Starting -> Well when every card finishes the first round.
//! * Well -> Well on another complete round, including an idle probe.
//! * Starting or Well -> Ending when the desk has given its last answer.
//!   No order comes any more. Rounds under way keep their clocks. A card's
//!   loop returns when it has done its part of them, and that is no fault.
//! * Starting, Well or Ending -> Fault on a missed deadline, stale health,
//!   wrong reply, driver error, early worker return or panic. Fault ->
//!   process exit. The first fault closes open answers and sets the host
//!   stop flag.
//! * A round goes from waiting for every card to done, one numbered reply
//!   per card. A step can shorten its wait. Any failure ends the engine.
//! * Rows that come from a drive ([Watch::fed_by]) start every limit but the
//!   start's again. What hangs is found its limit after the last of them.
//! * An answer goes from open to End, dropped, or disconnected on fault.
//!
//! The desk arms [Watch::order] before dispatch and passes a clone of the
//! [Round] to each card. Publish the result before its [Number] and match
//! the number read back with [Round::done]. Pass errors to [Watch::die].
//! When the desk has no work, use [Watch::idle] as its receive timer.
//! Health requests never schedule work.
//!
//! Policy: probe after 30 quiet seconds. After 60 seconds without a
//! completion the engine faults, even if the desk never woke. Pick order
//! limits for each kind and size of work, within that window. Record the
//! smallest round at startup with its own scratch. Leave chat pages,
//! sampler, saved state and desk piece numbers alone. Each idle probe adds
//! one replay and one tick per card. If it takes d seconds, its estimated
//! share of an idle minute is d / (30 + d). No clock changes.

mod report;
mod round;
#[cfg(test)]
mod tests;

use card::{Done, Fault, What};
pub use report::{Exit, before_the_end, end_clean};
use report::{Cause, Failure};
use round::{CardState, Flight};
pub use round::{Idle, Number, Round};
use std::collections::{HashMap, VecDeque};
use std::num::{NonZeroU8, NonZeroUsize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};
use talk::{Answer, Health, Listening, News};
use units::{CardNo, LastRow, PieceNo};

#[derive(Clone, Copy, Debug)]
pub enum Phase {
    Starting { step: &'static str, done: u64, total: u64 },
    Well { last: Instant },
    Ending,
}

enum State {
    Live(Phase),
    Fault(Arc<Failure>),
}

struct Board {
    team: usize,
    state: State,
    start: Instant,
    startup: Duration,
    fresh: Duration,
    late: Duration,
    row: LastRow,
    cards: Vec<CardState>,
    flights: Vec<Flight>,
    spare: Vec<Vec<round::Reply>>,
    serial: u64,
    answers: HashMap<u64, mpsc::Sender<News>>,
    next_answer: u64,
    events: VecDeque<String>,
    /// The watching thread looks again then at the latest. None: it waits until it is woken.
    looks: Option<Instant>,
}

#[derive(Clone)]
pub struct Watch(Arc<Shared>);

struct Shared {
    board: Mutex<Board>,
    change: Condvar,
    house: House,
}

/// What the teams of a process have in common.
#[derive(Clone, Copy)]
struct House {
    /// A fault is known, whoever met it. What another team meets afterwards comes from this.
    fault: &'static AtomicBool,
    /// Told to every wait in the driver, after the fault is known.
    stop: &'static AtomicBool,
}

impl House {
    /// The driver retains these for the whole process.
    fn new() -> Self {
        let flag = || -> &'static AtomicBool { Box::leak(Box::new(AtomicBool::new(false))) };
        House { fault: flag(), stop: flag() }
    }
}

impl Board {
    fn phase(&self) -> Phase {
        match self.state {
            State::Live(phase) => phase,
            State::Fault(_) => unreachable!("the board is frozen"),
        }
    }

    /// None: an engine that ends has no more to show than the rounds under way. `row`: when the last row came, read once for one look.
    fn deadline(&self, row: Instant) -> Option<Instant> {
        match self.phase() {
            Phase::Starting { .. } => Some(self.start + self.startup),
            Phase::Well { last } => Some(last.max(row) + self.fresh),
            Phase::Ending => None,
        }
    }

    /// None: nothing is awaited.
    fn next(&self, row: Instant) -> Option<Instant> {
        self.flights.iter().filter_map(|f| f.next(row)).chain(self.deadline(row)).min()
    }

    fn expired(&self, now: Instant) -> Option<Cause> {
        let row = self.row.at();
        let deadline = self.next(row).filter(|deadline| *deadline <= now)?;
        self.flights.iter().find_map(|f| f.late(deadline, row)).or_else(|| {
            Some(match self.phase() {
                Phase::Starting { .. } => Cause::Startup(self.startup),
                Phase::Well { .. } => Cause::Stale(self.fresh),
                Phase::Ending => unreachable!("only a round has a deadline now"),
            })
        })
    }
}

impl Watch {
    fn new(house: House, team: usize, cards: NonZeroU8, capacity: NonZeroUsize, startup: Duration, fresh: Duration) -> Self {
        let count = usize::from(cards.get());
        let board = Board {
            team,
            state: State::Live(Phase::Starting { step: "start", done: 0, total: 1 }),
            start: Instant::now(),
            startup,
            fresh,
            // a stale engine is found by the clock of its order, before its health runs out
            late: fresh / 2,
            row: LastRow::default(),
            cards: vec![CardState::default(); count],
            flights: Vec::with_capacity(capacity.get()),
            spare: (0..capacity.get()).map(|_| Vec::with_capacity(count)).collect(),
            serial: 0,
            answers: HashMap::new(),
            next_answer: 0,
            events: VecDeque::with_capacity(1000),
            looks: None,
        };
        Self(Arc::new(Shared { board: Mutex::new(board), change: Condvar::new(), house }))
    }

    /// One that ends no process, sees no panic and has a day for everything: for tests that have several engines, and for cards made of paper.
    pub fn without_end(cards: NonZeroU8, capacity: NonZeroUsize) -> Self {
        const DAY: Duration = Duration::from_secs(86_400);
        Self::new(House::new(), 0, cards, capacity, DAY, DAY)
    }

    /// Rows for the cards come from this drive.
    pub fn fed_by(&self, row: &LastRow) {
        self.0.board.lock().unwrap().row = row.clone();
    }

    /// The longest an order may take.
    pub fn late(&self) -> Duration {
        self.0.board.lock().unwrap().late
    }

    fn team(&self) -> usize {
        self.0.board.lock().unwrap().team
    }

    pub fn stop(&self) -> &'static AtomicBool {
        self.0.house.stop
    }

    fn freeze(&self, board: &mut Board, cause: Cause) {
        let State::Live(was) = board.state else { return };
        let first = !self.0.house.fault.swap(true, Ordering::AcqRel);
        board.state = State::Fault(Arc::new(Failure::new(was, cause, first)));
        self.stop().store(true, Ordering::Release);
        board.answers.clear();
        self.0.change.notify_one();
    }

    fn trip(&self, cause: Cause) {
        let mut b = self.0.board.lock().unwrap();
        if let State::Live(_) = b.state {
            let first = b.expired(Instant::now()).unwrap_or(cause);
            self.freeze(&mut b, first);
        }
    }

    // Only internal, nonblocking edits. No calls to the driver or user code under this lock.
    fn edit<T>(&self, change: impl FnOnce(&mut Board, Instant) -> Done<T>) -> Done<T> {
        let mut b = self.0.board.lock().unwrap();
        if let State::Live(_) = b.state {
            let now = Instant::now();
            if let Some(cause) = b.expired(now) {
                self.freeze(&mut b, cause);
            } else {
                match change(&mut b, now) {
                    Ok(value) => {
                        // a new clock that rings before anybody would look
                        if b.next(b.row.at()).is_some_and(|next| b.looks.is_none_or(|looks| next < looks)) {
                            self.0.change.notify_one();
                        }
                        return Ok(value);
                    }
                    Err(fault) => self.freeze(&mut b, Cause::Card(fault)),
                }
            }
        }
        Err(Fault::new(What::Stopped))
    }

    fn wait_for_fault(&self) -> Arc<Failure> {
        let mut b = self.0.board.lock().unwrap();
        loop {
            if let State::Fault(failure) = &b.state {
                return failure.clone();
            }
            let now = Instant::now();
            if let Some(cause) = b.expired(now) {
                self.freeze(&mut b, cause);
            } else {
                // An order has half of `fresh`. This thread looks twice in that time, so the desk need not wake it for each new clock.
                b.looks = b.next(b.row.at()).map(|next| next.min(now + b.fresh / 4));
                b = match b.looks {
                    Some(looks) => self.0.change.wait_timeout(b, looks.saturating_duration_since(Instant::now())).unwrap().0,
                    None => self.0.change.wait(b).unwrap(),
                };
            }
        }
    }

    pub fn progress(&self, step: &'static str, done: u64, total: u64) -> Done {
        self.edit(|b, _| {
            if total == 0 || done > total || !matches!(b.phase(), Phase::Starting { .. }) {
                return Err(Fault::refused("invalid start progress"));
            }
            b.state = State::Live(Phase::Starting { step, done, total });
            Ok(())
        })
    }

    /// The desk has given its last answer and gives no order any more. From now on a card's loop returns when it has done what is under way.
    pub fn end(&self) -> Done {
        self.edit(|b, _| {
            b.state = State::Live(Phase::Ending);
            Ok(())
        })
    }

    /// The door gets talk::Health. The owner can also see startup progress.
    pub fn phase(&self) -> Result<Phase, String> {
        let mut b = self.0.board.lock().unwrap();
        if matches!(b.state, State::Live(_))
            && let Some(cause) = b.expired(Instant::now())
        {
            self.freeze(&mut b, cause);
        }
        match &b.state {
            State::Live(phase) => Ok(*phase),
            State::Fault(failure) => Err(failure.reason()),
        }
    }

    pub fn health(&self) -> Health {
        match self.phase() {
            Ok(Phase::Starting { .. }) => Health::Starting,
            Ok(Phase::Well { .. }) => Health::Well,
            Ok(Phase::Ending) => Health::Fault("the engine ends".into()),
            Err(why) => Health::Fault(why),
        }
    }

    /// The watch holds the only sender, so a stalled writer cannot hold an answer open.
    pub fn answer(&self, gone: impl FnOnce() + Send + 'static) -> Done<(Writer, Answer)> {
        let (send, news) = mpsc::channel();
        let id = self.edit(|b, _| {
            b.next_answer += 1;
            b.answers.insert(b.next_answer, send);
            Ok(b.next_answer)
        })?;
        Ok((Writer { watch: self.clone(), id }, Answer { news, listening: Listening::new(gone) }))
    }
}

pub struct Writer {
    watch: Watch,
    id: u64,
}

#[derive(Debug)]
pub struct Closed;

impl Writer {
    pub fn send(&self, news: News) -> Result<(), Closed> {
        self.watch
            .edit(|b, _| {
                let end = matches!(news, News::End(_));
                let sent = b.answers.get(&self.id).is_some_and(|s| s.send(news).is_ok());
                if end || !sent {
                    b.answers.remove(&self.id);
                }
                Ok(sent.then_some(()).ok_or(Closed))
            })
            .map_err(|_| Closed)?
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        self.watch.0.board.lock().unwrap().answers.remove(&self.id);
    }
}
