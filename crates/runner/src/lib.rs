// SPDX-License-Identifier: Apache-2.0
//! One card's thread, the same for every family of models. It is the only code that has a card and a model at the same time.
//!
//! ```text
//! Bare::new       the card is open, the kernels are on it: how much room is left?
//! Bare::lay       memory taken, weights loaded, rounds recorded and each run once with nothing in it
//! Runner::work    order after order: letter --> card, round, answer --> host, what it says --> desk
//! ```
//! Errands are put in line as they come, at most [`AHEAD`] of them, so that the card finds the next one waiting. The first fault ends the thread, and with it
//! the program: nothing here tries twice.

use card::{At, Card, Done, Fault, Fill, HostBlock, Orders, Place, Queue, What, peers};
use desk::{Order, Said};
use doors::{Ground, Kernels, Spot};
use model::{Letter, Part, Plan, Step};
use pack::Pack;
use std::collections::VecDeque;
pub mod graphs;
mod mail;
pub mod pipeline;
mod rails;
mod relay;
use graphs::{Graphs, Joined, LEARNED};
use mail::{State, Tick};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};
use units::{CardNo, PieceNo};

mod pages;
mod times;
pub use times::clock;
pub use pages::{Archive, PageErrand, PageLayout, PagePool, StoredRunner};

/// So many errands are in line on the card at most: one runs, one waits, and the host writes the letter of the next.
pub const AHEAD: usize = 3;

/// The card's block begins here, an address nothing else in the program is given. Every card has its own terabyte, so that cards can see each other's blocks.
const BLOCKS: u64 = 0x1000_0000_0000;
const APART: u64 = 1 << 40;

/// What the desk's thread has a card do.
pub enum Errand {
    /// An order, and the clock that runs for it.
    Order(Arc<Order>, watch::Round),
    /// Nobody asks anything: a round with nothing in it, which shows that the card still works.
    Probe(watch::Round),
}

impl Errand {
    fn piece(&self) -> PieceNo {
        match self {
            Self::Order(order, _) => order.piece(),
            Self::Probe(_) => PieceNo(0), // Part::blank, as at warm-up
        }
    }
}

/// Only the first rank interprets model answers. Every other rank confirms
/// the same order after checking its local exchange status.
pub enum Receipt {
    Answer(PieceNo, Vec<Said>),
    Checked(PieceNo),
}

/// Long enough for everything a start does; a round takes less than a tenth of a second, the longest pass some seconds.
const START: Duration = Duration::from_secs(60);

/// So long the timing goes on with a whole round, and with each of its steps.
const ROUND_TIMED: Duration = Duration::from_millis(300);
const STEP_TIMED: Duration = Duration::from_millis(20);

/// While a chat runs the next order comes within this time, and a thread that sleeps would find it later than one that looks.
const AWAKE: Duration = Duration::from_millis(5);

/// A card with the kernels on it and nothing else.
pub struct Bare<'c, 'id> {
    relay: desk::relay::Mode,
    card: &'c Card<'id>,
    me: CardNo,
    kernels: &'c Kernels,
    queue: Queue<'id>,
}

impl<'c, 'id> Bare<'c, 'id> {
    /// `me`: which of the model's cards this is.
    pub fn new(card: &'c Card<'id>, me: CardNo, kernels: &'c Kernels) -> Done<Self> {
        let queue = card.queue(0, 0)?;
        kernels.prepare(&queue).at(|| "the kernels, on this card".into())?;
        queue.finish(START)?;
        Ok(Bare { card, me, kernels, queue, relay: desk::relay::Mode::Off })
    }

    pub fn with_relay(mut self, mode: desk::relay::Mode) -> Self {
        self.relay = mode;
        self
    }

    /// Bytes nobody has.
    pub fn room(&self) -> Done<u64> {
        Ok(self.card.room()?.0)
    }

    pub fn lay<P: Part>(self, part: P, pack: &Pack) -> Done<Runner<'c, 'id, P>> {
        let ordinal = self.me.0;
        self.lay_with(part, pack, None, ordinal)
    }

    /// On a single board the local status ends Plan::answer. A staged
    /// group takes it from the local box separately, including at warm-up.
    /// The address belongs to the process-wide ordinal. Every team starts
    /// over at rank zero, even when several teams share the process.
    pub fn lay_with<P: Part>(self, part: P, pack: &Pack, port: Option<peers::Port>, ordinal: u8) -> Done<Runner<'c, 'id, P>> {
        let Bare { card, me, kernels, queue, relay } = self;
        let rank = pack.head().rank;
        if rank.index() != usize::from(me.0) || (rank.count() > 1) != port.is_some() {
            return Err(Fault::refused(format!("wrong pack or peer group for card {}", me.0)));
        }
        let Plan { here, weights, fixed, letter, answer, .. } = part.plan().clone();
        let here = if rank.count() > 4 { rails::extent(&part, rank.index(), rank.count())? } else { here };
        let (base, bytes) = (BLOCKS + u64::from(ordinal) * APART, here.next_multiple_of(card::Sort::Card.page()));
        if bytes > APART {
            return Err(Fault::refused("model exceeds the terabyte reserved for its card"));
        }
        let reserved = bytes + Joined::most(&part) + LEARNED;
        #[cfg(feature = "rail-trial")]
        let (base, mut space) = if port.as_ref().is_some_and(peers::Port::paired) {
            card.trial_space(reserved)?
        } else {
            (base, card.space(&[base..base + reserved])?)
        };
        #[cfg(not(feature = "rail-trial"))]
        let mut space = card.space(&[base..base + reserved])?;
        space.lay(base, &[&card.pages(bytes)?])?;
        let block = space.place(base, bytes).expect("laid just now");
        let plan = part.plan();
        let span = if rank.count() > 4 { rails::span(plan)? } else { 0 };
        let (peers, ready, mut host, passes) = match port {
            Some(port) => {
                let peers::Fabric { peers, ready, host, passes } = port.fabric(card, &queue, block, span)?;
                if peers.len() != rank.count() || peers[rank.index()].address() != base || answer.bytes < 16 {
                    return Err(Fault::refused("peer group or reply does not fit the pack"));
                }
                (peers, Some(ready), host, passes)
            }
            None => (vec![], None, None, None),
        };
        let relay = relay::Mode::open(relay, card, plan, rank, ordinal, &mut host)?;
        // so much of the host's memory for each order in line: its letter, then its answer
        let letter = letter.next_multiple_of(4096);
        let rails = passes.map(|p| rails::Rails::new(card, p, &part)).transpose()?;
        let reply = if rails.is_some() { rails::POCKET } else { answer.bytes };
        let each = letter + reply.next_multiple_of(4096);
        let desks = (0..AHEAD).map(|_| card.host_block(each as usize)).collect::<Done<Vec<_>>>()?;
        let desks: Vec<_> = desks.into_iter().map(|block| Desk::new(block, letter, reply)).collect();
        let nothing = desks[0].letter.part(0, 0).expect("no bytes lie anywhere");
        let mut ground = Ground { here: block, host: host.unwrap_or(nothing), peers };

        queue.fill(block, Fill::Bytes(0))?;
        load(card, &queue, pack, ground.place(weights)?)?;
        for (spot, bytes) in fixed {
            // Like the card's block, these constants survive even a failed startup with copies pending.
            queue.write(ground.place(spot)?, bytes.leak())?;
        }
        part.begin().iter().try_for_each(|step| graphs::put(kernels, &ground, &queue, step))?;
        let mut joined = Joined::of(kernels, &ground, &part, bytes)?;
        let room = joined.room();
        if room > 0 {
            space.lay(base + bytes, &[&card.pages(room)?])?;
            ground.here = space.place(base, bytes + room).expect("the lists lie right behind the block");
        }
        let rounds = Graphs::record(card, &queue, kernels, &ground, &part, joined)?;
        let trace = match (rails.is_some(), std::env::var_os("HONEYPOT_TRACE_STAGED")) {
            (false, _) | (_, None) => None,
            (_, Some(v)) => {
                let named = v.to_str().and_then(|v| v.split(',').map(Named::read).collect());
                let named = named.ok_or_else(|| Fault::refused("HONEYPOT_TRACE_STAGED: what to time step by step, with commas: 60 is the sixtieth round of writing, r3 the third pass of reading"))?;
                Some(Trace { rounds: 0, passes: 0, named })
            }
        };
        let times = std::env::var_os("HONEYPOT_TRACE_LINE").filter(|_| rails.is_some());
        let times = times.map(|_| times::Times::new(card, me, &queue)).transpose()?;
        let mut runner = Runner { trace, times, card, me, kernels, queue, ground, part, rounds, desks, rails, relay, line: VecDeque::new() };
        if let Some(ready) = ready {
            runner.queue.finish(START)?;
            ready.wait()?;
        }
        // In this order. While 32 threads still read and lock the host's tables, the driver waits for them, and at a first run cards already wait for each other, 100 ms at most.
        runner.part.settle().map_err(Fault::refused)?;
        runner.warm()?;
        Ok(runner)
    }
}

/// The host's side of one errand in line.
struct Desk<'id> {
    letter: Place<'id>,
    answer: Place<'id>,
    // keeps the memory
    _block: HostBlock<'id>,
}

impl<'id> Desk<'id> {
    fn new(block: HostBlock<'id>, letter: u64, answer: u64) -> Self {
        let part = |at, bytes| block.place().part(at, bytes).expect("the block holds a letter and an answer");
        Desk { letter: part(0, letter), answer: part(letter, answer), _block: block }
    }

    // Only after this pocket's own tick, before the desk is reused.
    fn status(&self, rank: CardNo) -> Done {
        let header = self.answer.part(rails::STATUS, 16).expect("stage status");
        // SAFETY: the main queue copied this header before the tick.
        peers::check(rank.0.into(), unsafe { header.on_host() }.unwrap())
    }

    fn put(&self, report: &[u8; mail::REPORT]) {
        let dst = self.answer.part(0, mail::REPORT as u64).expect("stage report");
        // SAFETY: for a receiving write the host alone fills these bytes.
        unsafe { dst.on_host() }.unwrap().copy_from_slice(report);
    }
}

/// The desk stays reserved through the host's acknowledgment.
struct InLine<'id> {
    errand: Errand,
    state: State<'id>,
    desk: usize,
}

pub struct Runner<'c, 'id, P: Part> {
    card: &'c Card<'id>,
    me: CardNo,
    kernels: &'c Kernels,
    queue: Queue<'id>,
    ground: Ground<'id>,
    part: P,
    rounds: Graphs<'id, P::Shape>,
    desks: Vec<Desk<'id>>,
    rails: Option<rails::Rails<'id>>,
    relay: relay::Mode<'id>,
    line: VecDeque<InLine<'id>>,
    trace: Option<Trace>,
    times: Option<times::Times<'id>>,
}

/// With a trace every round of writing tells its time, and the rounds and passes that are named tell the time of each of their steps.
struct Trace {
    rounds: u32,
    passes: u32,
    named: Vec<Named>,
}

/// From the start of the program, counted from one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Named {
    Round(u32),
    Pass(u32),
}

impl Named {
    fn read(text: &str) -> Option<Self> {
        let number = |text: &str| text.parse().ok().filter(|&n: &u32| n > 0);
        text.strip_prefix('r').map_or_else(|| number(text).map(Named::Round), |text| number(text).map(Named::Pass))
    }
}

impl Trace {
    /// One more round or pass begins. Is it one of those that were named?
    fn begins(&mut self, pass: bool) -> bool {
        let count = if pass { &mut self.passes } else { &mut self.rounds };
        *count += 1;
        self.named.contains(&if pass { Named::Pass(*count) } else { Named::Round(*count) })
    }
}

impl<'id, P: Part> Runner<'_, 'id, P> {
    fn put(&self, on: &impl Orders<'id>, step: &Step) -> Done {
        graphs::put(self.kernels, &self.ground, on, step)
    }

    /// This card says what came of `Order::Guess`.
    fn guesses_on(&self) -> bool {
        usize::from(self.me.0) + 4 == self.ground.peers.len()
    }

    fn post(&self, desk: usize, parts: &[(Spot, usize)], copies: &[(Spot, Spot)]) -> Done {
        for (to, from) in parts {
            let from = self.desks[desk].letter.part(*from as u64, to.bytes).expect("a letter lies in its room");
            self.queue.copy(self.ground.place(*to)?, from)?;
        }
        copies.iter().try_for_each(|(to, from)| self.queue.copy(self.ground.place(*to)?, self.ground.place(*from)?))
    }

    /// Move only the read tables out of the ordinary letter. Recorded
    /// turns and short rounds keep the addresses in their plans.
    fn post_pass(&self, desk: usize, parts: &[(Spot, usize)], copies: &[(Spot, Spot)], shape: &P::Shape) -> Done<Vec<Step>> {
        let mut steps = self.part.steps(shape);
        let mut rest = parts.to_vec();
        let rails = self.rails.as_ref().expect("staged read");
        rails.post(&self.ground, self.desks[desk].letter, &mut rest, &mut steps)?;
        self.post(desk, &rest, copies)?;
        Ok(steps)
    }

    /// Puts a letter and its round in line.
    fn send(&self, desk: usize, parts: &[(Spot, usize)], copies: &[(Spot, Spot)], shape: &P::Shape, pass: bool) -> Done<Tick<'id>> {
        self.send_seen(desk, parts, copies, shape, pass, &|_, _| Ok(()))
    }

    /// The same, and `seen` hears of every step of a pass as soon as the driver has it in line.
    fn send_seen(&self, desk: usize, parts: &[(Spot, usize)], copies: &[(Spot, Spot)], shape: &P::Shape, pass: bool, seen: &rails::Seen) -> Done<Tick<'id>> {
        let answer = &self.desks[desk].answer;
        if let Some(rails) = &self.rails {
            let reply = if pass {
                let steps = self.post_pass(desk, parts, copies, shape)?;
                rails.pass(&self.queue, self.kernels, &self.ground, &steps, seen)?;
                None
            } else {
                self.post(desk, parts, copies)?;
                self.rounds.turn(&self.part, &self.queue, self.kernels, &self.ground, shape)?
            };
            // The first card says what the model wrote, and the last board's first card what it guessed on.
            if reply.is_none() && (self.me == CardNo(0) || self.guesses_on()) {
                let from = self.part.plan().answer;
                self.queue.copy(answer.part(0, from.bytes).unwrap(), self.ground.place(from)?)?;
            }
            return rails.complete(&self.queue, &self.ground, desk, *answer, reply);
        }
        self.post(desk, parts, copies)?;
        self.rounds.run(&self.part, &self.queue, self.kernels, &self.ground, shape).at(|| format!("{shape:?}"))?;
        self.report(desk, shape)
    }

    fn report(&self, desk: usize, shape: &P::Shape) -> Done<Tick<'id>> {
        let answer = &self.desks[desk].answer;
        let from = self.part.plan().answer;
        let (start, bytes) = if self.ground.peers.is_empty() {
            (0, self.part.answer_bytes(shape))
        } else if self.me == CardNo(0) {
            // Keep the status and words in the same completed transfer.
            (0, from.bytes)
        } else {
            (from.bytes - 16, 16)
        };
        let to = answer.part(start, bytes).expect("the answer fits the plan");
        self.queue.copy(to, self.ground.place(from.part(start, bytes))?)?;
        Ok(Tick::Main(self.queue.tick()?))
    }

    /// Only warm-up and the deliberately synchronous step trace wait here.
    fn finish(&self, tick: Tick<'id>) -> Done {
        match tick {
            Tick::Back(_) => self.rails.as_ref().expect("staged return").back.finish(START),
            Tick::Write(..) | Tick::Main(_) => self.queue.finish(START),
        }
    }

    fn warm_answer(&self, tick: Tick<'id>) -> Done {
        self.finish(tick)?;
        let mut state = State::OnCard(tick);
        let (main, back) = self.ticks();
        state.observe(main, back, || self.desks[0].status(self.me))?;
        if matches!(state, State::OnCard(_)) {
            return Err(Fault::refused("warm queue finished without its tick"));
        }
        while !state.ready(PieceNo(0), |bytes| self.desks[0].put(bytes))? {
            self.card.go_on()?;
            std::hint::spin_loop();
        }
        if !self.ground.peers.is_empty() {
            self.answer(0)?;
        }
        Ok(())
    }

    /// Every recorded round, and one of every other kind, runs once before anything counts: what the driver does only at a first time, it has done.
    fn warm(&mut self) -> Done {
        if let Some(rails) = &self.rails {
            for shape in self.part.others() {
                rails.acquaint(&self.ground, &self.part.steps(&shape))?;
            }
        }
        let turns = self.part.recorded().into_iter().map(|s| (s, false));
        let passes = self.part.others().into_iter().map(|s| (s, true));
        for (shape, pass) in turns.chain(passes) {
            // The last board's card waits 99 ms at most for what comes from the others, and at a first run the driver takes its time: all begin together.
            // The last board itself waits for nobody at the end of a round.
            self.rails.as_ref().map_or(Ok(()), rails::Rails::meet)?;
            let met = clock();
            // SAFETY: nothing is in line, so the card does not look at this memory.
            let room = unsafe { self.desks[0].letter.on_host() }.expect("a letter lies on the host");
            let mut letter = Letter::new(room);
            self.part.blank(&shape, &mut letter);
            let calls = std::cell::RefCell::new(vec![("letter", met)]);
            let seen = |_, step: Option<&Step>| {
                if self.times.is_some() {
                    calls.borrow_mut().push((step.map_or("begin", name), clock()));
                }
                Ok(())
            };
            let tick = self.send_seen(0, letter.parts(), letter.copies(), &shape, pass, &seen)?;
            let sent = clock();
            self.warm_answer(tick).at(|| format!("the first run of {shape:?}"))?;
            let calls = calls.into_inner();
            if let Some(times) = &mut self.times {
                times.first(&shape, [met, sent, clock()], &calls);
            }
        }
        Ok(())
    }

    /// Trace one actual writer. Repeating an isolated step would break
    /// both mail epochs and the stage protocol. The runner takes the mail.
    fn trace_turn(&self, desk: usize, letter: &Letter, shape: &P::Shape, piece: PieceNo) -> Done<Tick<'id>> {
        let rails = self.rails.as_ref().expect("staged trace");
        let mut steps = self.part.steps(shape);
        let reply = graphs::split_reply(&mut steps);
        let stamps = (0..=steps.len()).map(|_| self.card.stamp()).collect::<Done<Vec<_>>>()?;
        self.post(desk, letter.parts(), letter.copies())?;
        self.queue.look(&stamps[0])?;
        for (step, stamp) in steps.iter().zip(&stamps[1..]) {
            self.put(&self.queue, step)?;
            self.queue.look(stamp)?;
        }
        let tick = rails.complete(&self.queue, &self.ground, desk, self.desks[desk].answer, reply)?;
        self.finish(tick)?;
        self.tell(piece, shape, &steps, &stamps)?;
        Ok(tick)
    }

    /// The same for a pass of a read. A step that waits for another board has that wait in its time.
    fn trace_pass(&self, desk: usize, letter: &Letter, shape: &P::Shape, piece: PieceNo) -> Done<Tick<'id>> {
        let rails = self.rails.as_ref().expect("staged trace");
        let steps = self.post_pass(desk, letter.parts(), letter.copies(), shape)?;
        let stamps = (0..=steps.len()).map(|_| self.card.stamp()).collect::<Done<Vec<_>>>()?;
        rails.pass(&self.queue, self.kernels, &self.ground, &steps, &|n, _| self.queue.look(&stamps[n]))?;
        let answer = self.desks[desk].answer;
        if self.me == CardNo(0) {
            let from = self.part.plan().answer;
            self.queue.copy(answer.part(0, from.bytes).unwrap(), self.ground.place(from)?)?;
        }
        let tick = rails.complete(&self.queue, &self.ground, desk, answer, None)?;
        self.queue.finish(START)?;
        if !steps.is_empty() {
            self.tell(piece, shape, &steps, &stamps)?;
        }
        Ok(tick)
    }

    fn tell(&self, piece: PieceNo, shape: &P::Shape, steps: &[Step], stamps: &[card::Stamp<'id>]) -> Done {
        let mut sums = std::collections::BTreeMap::new();
        for (step, pair) in steps.iter().zip(stamps.windows(2)) {
            let e = sums.entry(name(step)).or_insert((0, Duration::ZERO));
            e.0 += 1;
            e.1 += pair[1].since(&pair[0])?;
        }
        card::stands::record(format_args!("stage-steps {} {} {shape:?}", piece.0, self.me.0));
        for (door, (calls, total)) in sums {
            card::stands::record(format_args!("stage-door {} {} {door} {calls} {:.3}", piece.0, self.me.0, total.as_secs_f64() * 1e6));
        }
        Ok(())
    }

    fn start(&mut self, errand: Errand) -> Done {
        let taken = clock();
        if let Some(rails) = &mut self.rails {
            rails.order(&self.queue, &errand)?;
        }
        let used: Vec<_> = self.line.iter().map(|one| one.desk).collect();
        let desk = (0..AHEAD).find(|desk| !used.contains(desk)).expect("no more errands are taken than there are desks");
        if let Errand::Order(order, _) = &errand && matches!(**order, Order::Guess { .. }) && usize::from(self.me.0) + 4 < self.ground.peers.len() {
            // Only the last board has anything to do, and the round behind it is not to wait for a letter that says nothing.
            self.line.push_back(InLine { errand, state: State::Answered, desk });
            return Ok(());
        }
        if let Errand::Order(order, _) = &errand && let Some(tick) = self.paired(desk, order)? {
            self.line.push_back(InLine { errand, state: State::OnCard(tick), desk });
            return Ok(());
        }
        // SAFETY: nothing in line has this desk, so the card is through with it.
        let room = unsafe { self.desks[desk].letter.on_host() }.expect("a letter lies on the host");
        let mut letter = Letter::new(room);
        let shape = match &errand {
            // Rows of the host's tables are gathered here, and other cards' threads may have a share in that work.
            Errand::Order(order, _) => card::stands::inside("an order's letter", || self.part.letter(order, &mut letter)),
            Errand::Probe(_) => {
                let shape = self.part.recorded().swap_remove(0);
                self.part.blank(&shape, &mut letter);
                shape
            }
        };
        let pass = matches!(&errand, Errand::Order(o, _) if o.reads());
        let tick = if let (Some(trace), Errand::Order(order, _)) = (&mut self.trace, &errand) {
            let named = !matches!(**order, Order::Guess { .. }) && trace.begins(pass);
            // Observe the previous tick after writing this letter, without
            // synchronizing either stream. Named passes themselves time steps.
            if pass && let Some(previous) = self.line.back()
                && let Errand::Order(prior, _) = &previous.errand
                && prior.reads()
            {
                let returned = self.rails.as_ref().expect("staged trace").back.passed();
                let pending = matches!(previous.state, State::OnCard(Tick::Back(t)) if returned < t);
                card::stands::record(format_args!("stage-letter {} {} prior {} pending {pending}", order.piece().0, self.me.0, prior.piece().0));
            }
            if named && pass {
                self.trace_pass(desk, &letter, &shape, order.piece())?
            } else if named {
                self.trace_turn(desk, &letter, &shape, order.piece())?
            } else if pass {
                self.send(desk, letter.parts(), letter.copies(), &shape, true)?
            } else {
                let began = Instant::now();
                let tick = self.send(desk, letter.parts(), letter.copies(), &shape, false)?;
                self.finish(tick)?;
                card::stands::record(format_args!("stage-round {} {} {} {shape:?}", order.piece().0, self.me.0, began.elapsed().as_micros()));
                tick
            }
        } else if let (Some(times), Errand::Order(order, _)) = (&mut self.times, &errand) {
            let what = if matches!(**order, Order::Guess { .. }) { "guess" } else if pass { "part" } else { "round" };
            times.begins(&self.queue, what, order.piece(), self.line.len(), taken)?;
            let tick = self.send(desk, letter.parts(), letter.copies(), &shape, pass)?;
            let (times, rails) = (self.times.as_mut().unwrap(), self.rails.as_ref().unwrap());
            // On X and Y the final device stamp covers local status.
            // The host end stamp below includes the receipt from P.
            let last = if matches!(tick, Tick::Back(_)) { &rails.back } else { &self.queue };
            times.placed(&self.queue, last)?;
            tick
        } else {
            self.send(desk, letter.parts(), letter.copies(), &shape, pass)?
        };
        self.line.push_back(InLine { errand, state: State::OnCard(tick), desk });
        self.rounds.learn(self.card, &self.queue, self.kernels, &self.ground, &self.part, &shape)
    }

    /// Only after the tick or a queue finish. The card can no longer write this desk.
    fn answer(&self, desk: usize) -> Done<&[u8]> {
        // SAFETY: the answer copy is complete and the desk has not been reused.
        let answer = unsafe { self.desks[desk].answer.on_host() }.expect("an answer lies on the host");
        if self.ground.peers.is_empty() {
            return Ok(answer);
        }
        if self.rails.is_some() {
            // The staged tick already checked this pocket's local status.
            return Ok(&answer[..self.part.plan().answer.bytes as usize]);
        }
        let (words, header) = answer.split_at(answer.len() - 16);
        peers::check(self.me.0.into(), header)?;
        Ok(words)
    }

    /// A tick belongs to one queue. A high tick on the other queue
    /// cannot make this pocket readable.
    fn ticks(&self) -> (u32, u32) {
        (self.queue.passed(), self.rails.as_ref().map_or(0, |rails| rails.back.passed()))
    }

    /// Start clocks for all completed writes, but take only the oldest
    /// report. The third turn may point at the first turn's mailbox.
    fn end(&mut self) -> Done<Option<Told>> {
        if self.line.is_empty() {
            return Ok(None);
        }
        let (main, back) = self.ticks();
        for one in &mut self.line {
            one.state.observe(main, back, || self.desks[one.desk].status(self.me))?;
        }
        let head = self.line.front_mut().unwrap();
        if !head.state.ready(head.errand.piece(), |bytes| self.desks[head.desk].put(bytes))? || !self.relay.ready(head.desk)? {
            return Ok(None);
        }
        let one = self.line.pop_front().unwrap();
        if let (Some(times), Errand::Order(order, _)) = (&mut self.times, &one.errand) {
            times.ends(order.piece());
        }
        let answer = self.answer(one.desk)?;
        if let (Some(rails), Errand::Order(order, _)) = (&self.rails, &one.errand)
            && let Order::Read { piece, .. } = order.as_ref()
        {
            rails.returned(*piece)?;
        }
        let (told, round) = match one.errand {
            Errand::Order(order, round) if usize::from(self.me.0) != order.teller(self.ground.peers.len()) => (Some(Receipt::Checked(order.piece())), round),
            Errand::Order(order, round) => {
                let said = self.part.said(&order, answer).map_err(Fault::refused).at(|| format!("{:?}", order.piece()))?;
                (Some(Receipt::Answer(order.piece(), said)), round)
            }
            Errand::Probe(round) => (None, round),
        };
        round.done(self.me, round.number())?;
        Ok(Some(told))
    }

    /// Time real orders between warm-up and service. Page letters establish the slots without
    /// reading prompts. Only write orders run the model. One lap a call; all ranks are given the same calls, even the slowest.
    pub fn measure(&mut self, end: Instant, play: impl FnOnce(&mut dyn FnMut(&Order) -> Done<units::Time>) -> Done) -> Done {
        if self.rails.is_some() || !self.line.is_empty() {
            return Err(Fault::refused("startup timing needs an idle single board"));
        }
        let remaining = || end.checked_duration_since(Instant::now()).ok_or_else(|| Fault::refused("late timing rounds"));
        play(&mut |order| {
            // SAFETY: no errands are in line, and the queue finishes before this desk is reused.
            let room = unsafe { self.desks[0].letter.on_host() }.expect("a letter lies on the host");
            let mut letter = Letter::new(room);
            let shape = self.part.letter(order, &mut letter);
            if matches!(order, Order::Read { .. }) {
                self.post(0, letter.parts(), letter.copies())?;
                self.queue.finish(remaining()?)?;
                return Ok(units::Time(0));
            }
            self.rounds.keep(self.card, &self.queue, self.kernels, &self.ground, &self.part, &shape)?;
            self.queue.finish(remaining()?)?;
            let began = Instant::now();
            self.send(0, letter.parts(), letter.copies(), &shape, false)?;
            self.queue.finish(remaining()?)?;
            let time = units::Time(began.elapsed().as_micros() as u64);
            self.answer(0)?;
            Ok(time)
        })?;
        remaining()?;
        Ok(())
    }

    /// How long the card takes for this order, over so many laps: the round as it is served, and each of its steps alone, in their sequence.
    pub fn time(&mut self, order: &Order) -> Done<(Duration, Vec<(&'static str, Duration)>)> {
        if self.rails.is_some() {
            return Err(Fault::refused("a staged order must be timed across all boards together"));
        }
        // SAFETY: nothing is in line, so the card does not look at this memory.
        let room = unsafe { self.desks[0].letter.on_host() }.expect("a letter lies on the host");
        let mut letter = Letter::new(room);
        let shape = self.part.letter(order, &mut letter);
        self.rounds.keep(self.card, &self.queue, self.kernels, &self.ground, &self.part, &shape)?;
        let round = self.laps(ROUND_TIMED, || self.send(0, letter.parts(), letter.copies(), &shape, false).map(|_| ()))?;
        let steps = self.part.steps(&shape);
        let alone = steps.iter().map(|step| {
            let time = self.laps(STEP_TIMED, || self.put(&self.queue, step))?;
            Ok((name(step), time))
        }).collect::<Done<Vec<_>>>()?;
        Ok((round, alone))
    }

    /// The same for a card of a group, each step where it stands in the round: what it takes there holds what it waits for the other cards. All cards are given
    /// the same orders and laps, since one that did a step more would wait for its neighbours for ever; so nothing here goes by the clock. The middle of all laps.
    pub fn trace(&mut self, order: &Order, laps: u32) -> Done<(Duration, Vec<(&'static str, Duration)>)> {
        if self.rails.is_some() {
            return Err(Fault::refused("a staged order must be timed across all boards together"));
        }
        // SAFETY: nothing is in line, so the card does not look at this memory.
        let room = unsafe { self.desks[0].letter.on_host() }.expect("a letter lies on the host");
        let mut letter = Letter::new(room);
        let shape = self.part.letter(order, &mut letter);
        self.rounds.keep(self.card, &self.queue, self.kernels, &self.ground, &self.part, &shape)?;
        let rounds = |laps: u32| {
            let start = Instant::now();
            (0..laps).try_for_each(|_| self.send(0, letter.parts(), letter.copies(), &shape, false).map(|_| ()))?;
            self.queue.finish(START)?;
            Ok(start.elapsed() / laps)
        };
        rounds(1)?; // whatever was kept from an earlier round is gone behind this one
        let round = rounds(laps)?;
        let steps = self.part.steps(&shape);
        let stamps = (0..=steps.len()).map(|_| self.card.stamp()).collect::<Done<Vec<_>>>()?;
        let mut times = vec![vec![]; steps.len()];
        for _ in 0..laps {
            self.post(0, letter.parts(), letter.copies())?;
            self.queue.look(&stamps[0])?;
            for (step, stamp) in steps.iter().zip(&stamps[1..]) {
                self.put(&self.queue, step)?;
                self.queue.look(stamp)?;
            }
            self.queue.finish(START)?;
            for (times, pair) in times.iter_mut().zip(stamps.windows(2)) {
                times.push(pair[1].since(&pair[0])?);
            }
        }
        if !self.ground.peers.is_empty() {
            self.answer(0)?;
        }
        let each = steps.iter().zip(times).map(|(step, mut times)| {
            times.sort();
            (name(step), times[times.len() / 2])
        });
        Ok((round, each.collect()))
    }

    /// The time of one, from as many behind each other as fill `span`. The driver takes a few microseconds to put a step in line; in a long line the card is never
    /// without work.
    fn laps(&self, span: Duration, mut put: impl FnMut() -> Done) -> Done<Duration> {
        let mut lap = |laps: u32| {
            let start = Instant::now();
            (0..laps).try_for_each(|_| put())?;
            self.queue.finish(START)?;
            Ok(start.elapsed() / laps)
        };
        lap(1)?; // whatever was kept from an earlier round is gone behind this one
        let one = lap(1)?;
        lap((span.as_nanos() / one.as_nanos().max(1)).clamp(2, 100) as u32)
    }

    /// Does what it is told until nobody can tell it anything any more. `tell` hears of every order that is done, in sequence.
    pub fn work(self, errands: &Receiver<Errand>, mut tell: impl FnMut(PieceNo, Vec<Said>)) -> Done {
        if !self.ground.peers.is_empty() {
            return Err(Fault::refused("a group must report every card's receipt"));
        }
        self.serve(errands, |receipt| match receipt {
            Receipt::Answer(piece, said) => tell(piece, said),
            Receipt::Checked(_) => unreachable!("the only card answers"),
        })
    }

    /// Includes completion receipts from ranks that do not interpret the answer.
    pub fn serve(mut self, errands: &Receiver<Errand>, mut tell: impl FnMut(Receipt)) -> Done {
        let mut last = Instant::now();
        loop {
            if self.line.len() < AHEAD {
                let asleep = self.line.is_empty() && last.elapsed() > AWAKE;
                let next = if asleep { errands.recv().map_err(|_| TryRecvError::Disconnected) } else { errands.try_recv() };
                match next {
                    Ok(errand) => {
                        self.start(errand)?;
                        last = Instant::now();
                        continue;
                    }
                    Err(TryRecvError::Disconnected) if self.line.is_empty() => {
                        if let Some(rails) = &self.rails { rails.drained()?; }
                        return Ok(());
                    }
                    Err(_) => (),
                }
            }
            if let Some(told) = self.end()? {
                if let Some(receipt) = told {
                    tell(receipt);
                }
                last = Instant::now();
                continue;
            }
            self.card.go_on()?;
            std::hint::spin_loop();
        }
    }
}

fn name(step: &Step) -> &'static str {
    match step {
        Step::Run(launch) => launch.name(),
        Step::Copy { .. } => "copy",
    }
}

/// An order that is done, and what each chat drew; none for a probe.
type Told = Option<Receipt>;

/// Returns when the card has passed this tick.
fn until(card: &Card, queue: &Queue, tick: u32) -> Done {
    let start = Instant::now();
    while queue.passed() < tick {
        card.go_on()?;
        if start.elapsed() > START {
            return Err(Fault::new(What::Late { after: START }));
        }
        std::hint::spin_loop();
    }
    Ok(())
}

/// The pack's data part to its place on the card: some threads read and check blocks into pinned memory, this one has the card fetch them.
fn load<'id>(card: &Card<'id>, queue: &Queue<'id>, pack: &Pack, weights: Place<'id>) -> Done {
    const READERS: usize = 8;
    /// One the card fetches from, one that is full, one that is read into, for each reader.
    const BUFFERS: usize = 3 * READERS;
    let staging = card.host_block(BUFFERS * pack::BLOCK)?;
    let pinned = staging.place();
    // SAFETY: only a completed copy returns its buffer. On failure the readers stop before
    // pending blocks drop, and the pinned memory stays mapped for the life of the process.
    let mut buffers: Vec<&mut [u8]> = unsafe { staging.bytes() }.chunks_exact_mut(pack::BLOCK).collect();
    let loaded = pack.with_blocks(READERS, &mut buffers, |blocks| {
        let mut held = VecDeque::new();
        while let Some(block) = blocks.next() {
            let block = block?;
            let bytes = block.bytes();
            let from = pinned.part(bytes.as_ptr() as u64 - pinned.address(), bytes.len() as u64).expect("a block lies in the pinned memory");
            let to = weights.part(block.offset as u64, bytes.len() as u64).ok_or_else(|| Fault::refused("the pack's data is longer than its place"));
            let tick = to.and_then(|to| queue.copy(to, from)).and_then(|()| queue.tick()).inspect_err(|_| blocks.cancel())?;
            held.push_back((tick, block));
            if held.len() == READERS && let Some((tick, _block)) = held.pop_front() {
                until(card, queue, tick).inspect_err(|_| blocks.cancel())?;
            }
        }
        Ok(queue.finish(START).inspect_err(|_| blocks.cancel())?)
    });
    let fault = |why: std::io::Error| why.downcast::<Fault>().unwrap_or_else(|why| Fault::refused(why.to_string()));
    loaded.map_err(fault).at(|| "loading the weights".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trace_counts_rounds_and_passes_apart() {
        let named: Option<Vec<_>> = "2,r1,r3".split(',').map(Named::read).collect();
        let mut trace = Trace { rounds: 0, passes: 0, named: named.unwrap() };
        assert_eq!([true, true, false, true, false, false].map(|pass| trace.begins(pass)), [true, false, false, true, true, false]);
        assert_eq!(["0", "r0", "r", "", "x", "-1", "3r"].map(Named::read), [None; 7]);
    }
}
