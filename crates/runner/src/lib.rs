// SPDX-License-Identifier: Apache-2.0
//! One card's thread, the same for every family of models. It is the only code that has a card and a model at the same time.
//!
//! ```text
//! Bare::new       the card is open, the kernels are on it: how much room is left?
//! Bare::lay       memory taken, weights loaded, rounds recorded and each kernel run once with nothing in it
//! Runner::work    order after order: letter --> card, round, answer --> host, what it says --> desk
//! ```
//! Errands are put in line as they come, at most [`AHEAD`] of them, so that the card finds the next one waiting. The first fault ends the thread, and with it
//! the program: nothing here tries twice.

pub use card::Turn;
use card::{At, Card, Coming, Done, Fault, Fill, HostBlock, Orders, Place, Queue, What, peers};
use desk::{Order, Said};
use doors::{Ground, Kernels, Spot};
use model::{Away, Letter, Part, Plan, Step};
use pack::Pack;
use std::collections::VecDeque;
pub mod bank;
mod beat;
pub mod graphs;
mod mail;
mod pace;
pub mod pipeline;
pub mod probe;
mod rails;
pub use mail::{doubled as doubled_reports, walk as walk_line};
pub use rails::{
    BufferKind, RefillState, TransferPlan, check_order, check_receipt, check_transfer_bounds,
    peel_tables, plan_transfer, rail_rooms, span as host_span,
};
use bank::Bank;
use beat::{Beat, Sleeps};
use graphs::{Graphs, Joined, LISTS};
use mail::{State, Tick};
use pace::{Pace, Size};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};
use units::{CardNo, LastRow, PieceNo};

mod pages;
mod firsts;
mod times;
pub use times::clock;
pub use pages::{Archive, PageErrand, PageLayout, PagePool, StoredRunner};

/// So many errands are in line on the card at most: up to three boards working and one standing ready before the first. A pass may have to stay in hand (`mail::doubled`).
pub const AHEAD: usize = 4;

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
            Self::Probe(_) => PieceNo(0), // probes never wait on a staged receipt
        }
    }

    fn reads(&self) -> bool {
        matches!(self, Self::Order(order, _) if order.reads())
    }
}

/// Only the first rank interprets model answers. Every other rank confirms
/// the same order after checking its local exchange status.
pub enum Receipt {
    /// The next answer is near: whoever sleeps until then had better wake.
    Soon,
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
/// Behind an answer the next order is there within this time, if there is one. MEASURED for DeepSeek on four V100s, 2026-12-30: 9 us of the desk, and a letter waits up to
/// 70 us for copies that began before it.
const BETWEEN: Duration = Duration::from_micros(200);

/// Whether a card's thread may sleep between two looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rest {
    Never,
    /// Something is on its way beside the rounds, and it is to see to the next piece in time.
    Short,
    Long,
}

impl Rest {
    fn nap(self) -> Duration {
        match self {
            Self::Never => Duration::ZERO,
            Self::Short => bank::NAP,
            Self::Long => NAP,
        }
    }
}

/// So long a thread sleeps at most while its card works. Then it looks: whether the end has come though nobody expected it, and whether the program is to stop.
const NAP: Duration = Duration::from_micros(500);

/// A card with the kernels on it and nothing else.
pub struct Bare<'c, 'id> {
    store: Option<(PageLayout, Coming<'id>)>,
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
        Ok(Bare { card, me, kernels, queue, store: None })
    }

    /// A store on the host. The driver pins its memory from now on, while the weights come: 24 GB take five seconds.
    pub fn with_store(mut self, layout: PageLayout) -> Done<Self> {
        let memory = self.card.host_block_meanwhile(layout.bytes())?;
        self.store = Some((layout, memory));
        Ok(self)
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
    pub fn lay_with<P: Part>(self, mut part: P, pack: &Pack, port: Option<peers::Port>, ordinal: u8) -> Done<Runner<'c, 'id, P>> {
        let Bare { card, me, kernels, queue, mut store } = self;
        let rank = pack.head().rank;
        if rank.index() != usize::from(me.0) || (rank.count() > 1) != port.is_some() {
            return Err(Fault::refused(format!("wrong pack or peer group for card {}", me.0)));
        }
        let Plan { weights, fixed, letter, answer, .. } = part.plan().clone();
        let (base, bytes) = (BLOCKS + u64::from(ordinal) * APART, probe::block_bytes(&part, rank.index(), rank.count())?);
        if bytes > APART {
            return Err(Fault::refused("model exceeds the terabyte reserved for its card"));
        }
        let reserved = bytes + Joined::most(&part);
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
        let mut fill = part.host_range();
        let exchange = part.host_exchange();
        if exchange != 0 {
            let range = fill.as_mut().ok_or_else(|| Fault::refused("host exchange without a load range"))?;
            if !range.end.is_multiple_of(4) || !exchange.is_multiple_of(4) {
                return Err(Fault::refused("host exchange needs whole aligned words"));
            }
            range.end = range.end.checked_add(exchange).ok_or_else(|| Fault::refused("host exchange overflow"))?;
        }
        let tail = part.replicated_tail();
        if tail.is_some() && part.away() != Away::default() {
            return Err(Fault::refused("a pack of which one part stays away and another one is shared"));
        }
        let fill = match (tail, fill) {
            (None, range) => range,
            (Some(s), None) => {
                if s.on != doors::On::Host || rank.count() < 2 || s.bytes < rank.count() as u64 ||
                    weights.bytes.checked_add(s.bytes) != Some(pack.head().data_bytes as u64) {
                    return Err(Fault::refused("replicated suffix does not complete the pack"));
                }
                let boundary = |r: usize| s.at + s.bytes * r as u64 / rank.count() as u64;
                Some(boundary(rank.index())..boundary(rank.index() + 1))
            }
            (Some(_), Some(_)) => return Err(Fault::refused("two owners for one host load")),
        };
        let span = if rank.count() > 4 || fill.is_some() { rails::span(plan)? } else { 0 };
        let shared = fill.clone().map(|range| {
            let homes = part.host_homes().map_err(|why| Fault::refused(format!("rank {} and the host's memories: {why}", rank.index())))?;
            Ok(peers::Load { range, alone: part.host_alone(), partner: part.host_partner(), homes })
        }).transpose()?;
        let (peers, ready, host, passes) = match port {
            Some(port) => {
                let peers::Fabric { peers, ready, host, passes } = port.fabric_for_load(card, &queue, block, span, shared)?;
                if peers.len() != rank.count() || peers[rank.index()].address() != base || answer.bytes < 16 {
                    return Err(Fault::refused("peer group or reply does not fit the pack"));
                }
                (peers, Some(ready), host, passes)
            }
            None => (vec![], None, None, None),
        };
        let slice;
        let mut suffix = None;
        if let Some(range) = fill {
            slice = host.and_then(|h| h.part(range.start, range.end - range.start))
                .ok_or_else(|| Fault::refused(format!("rank {} has no host mapping for {range:?}", rank.index())))?;
            // SAFETY: fabric checked the nonempty, disjoint ranges in the same
            // meeting. Only this rank can touch its own range before Ready.
            let bytes = unsafe { slice.on_host() }.ok_or_else(|| Fault::refused("load destination is not host memory"))?;
            if let Some(tail) = tail {
                suffix = Some(((weights.bytes + (range.start - tail.at)) as usize, bytes));
            } else {
                let (weights, words) = bytes.split_at_mut(bytes.len() - exchange as usize);
                part.fill_host(pack, weights).map_err(|why| Fault::refused(format!("rank {} host load {range:?}: {why}", rank.index())))?;
                words.fill(0);
                // SAFETY: fabric_for_load gives memory for the life of the process for
                // a declared load. The exclusive writer is finished. No later step
                // changes the panel. The disjoint tail has checked word alignment.
                let panel = unsafe { std::slice::from_raw_parts(weights.as_ptr(), weights.len()) };
                let mail = if words.is_empty() { &[][..] } else {
                    // SAFETY: the same mapping, zeroed above.
                    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() / 4) }
                };
                part.host_loaded(panel, mail).map_err(|why| Fault::refused(format!("rank {} host binding: {why}", rank.index())))?;
            }
        }
        // so much of the host's memory for each order in line: its letter, then its answer
        let letter = letter.next_multiple_of(4096) + LISTS;
        let rails = passes.map(|p| rails::Rails::new(card, p, &part)).transpose()?;
        let reply = if rails.is_some() { rails::POCKET } else { answer.bytes.max(probe::REPLY) };
        let each = letter + reply.next_multiple_of(4096);
        let desks = (0..AHEAD).map(|_| card.host_block(each as usize)).collect::<Done<Vec<_>>>()?;
        let desks: Vec<_> = desks.into_iter().map(|block| Desk::new(block, letter, reply)).collect();
        let nothing = desks[0].letter.part(0, 0).expect("no bytes lie anywhere");
        let peer_bytes: Vec<u64> = peers.iter().copied().map(Place::bytes).collect();
        let probe = probe::Probe::new(me, block.bytes(), &peer_bytes)?;
        let mut ground = Ground { here: block, host: host.unwrap_or(nothing), peers };

        queue.fill(block, Fill::Bytes(0))?;
        load(card, &queue, pack, &part.away(), ground.place(weights)?, suffix)?;
        {
            const CHUNK: usize = 32 << 20;
            let mut staging: Option<HostBlock<'id>> = None;
            let mut failed: Option<Fault> = None;
            let result = part.load_card(pack, &mut |spot, data| {
                if data.len() as u64 != spot.bytes {
                    return Err(format!("load_card size mismatch: {} != {}", data.len(), spot.bytes));
                }
                let block = match staging.as_ref() {
                    Some(b) => b,
                    None => match card.host_block(CHUNK) {
                        Ok(b) => staging.insert(b),
                        Err(e) => {
                            let msg = e.to_string();
                            failed = Some(e);
                            return Err(msg);
                        }
                    },
                };
                let dst = match ground.place(spot) {
                    Ok(p) => p,
                    Err(e) => {
                        let msg = e.to_string();
                        failed = Some(e);
                        return Err(msg);
                    }
                };
                let pinned = block.place();
                // SAFETY: queue.finish(START) completes before the staging buffer is reused or dropped.
                let buf = unsafe { block.bytes() };
                for (i, chunk) in data.chunks(CHUNK).enumerate() {
                    let off = (i * CHUNK) as u64;
                    let len = chunk.len();
                    buf[..len].copy_from_slice(chunk);
                    let to = dst.part(off, len as u64).ok_or("load_card destination out of bounds")?;
                    let from = pinned.part(0, len as u64).ok_or("load_card staging out of bounds")?;
                    if let Err(e) = queue.copy(to, from).and_then(|()| queue.finish(START)) {
                        let msg = e.to_string();
                        failed = Some(e);
                        return Err(msg);
                    }
                }
                Ok(())
            });
            if let Some(e) = failed {
                return Err(e);
            }
            result.map_err(Fault::refused)?;
        }
        part.beside().iter().try_for_each(|(pack, spot)| load(card, &queue, pack, &Away::default(), ground.place(*spot)?, None))?;
        let loaded = Instant::now();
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
        let recorded = Instant::now();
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
        let bank = Bank::new(card)?;
        let stages = Stages { loaded, recorded, warm: recorded };
        let mut runner = Runner { stages, trace, times, card, me, kernels, queue, ground, part, probe, rounds, desks, rails, line: VecDeque::new(), pace: Pace::default(), beat: Beat::new(LastRow::default()), turn: Turn::default(), sleeps: Sleeps::default(), bank, store: None };
        // The host's tables first, and no card goes on before they are there, also one that has none: from a slow drive they can come minutes after the weights. While 32
        // threads still read and lock them the driver waits for them, and at a first run cards already wait for each other, but not for ever. The same for a store's memory.
        let mut settled = || -> Done {
            runner.part.settle().map_err(Fault::refused)?;
            runner.store = store.take().map(|(layout, memory)| Ok((layout, memory.there()?))).transpose()?;
            Ok(())
        };
        match ready {
            Some(ready) => ready.wait(|| settled().and_then(|()| runner.queue.finish(START)))?,
            None => settled()?,
        }
        runner.warm()?;
        runner.stages.warm = Instant::now();
        Ok(runner)
    }
}

/// When a card had its weights, when its rounds were recorded, and when each had run once.
#[derive(Clone, Copy, Debug)]
pub struct Stages {
    pub loaded: Instant,
    pub recorded: Instant,
    pub warm: Instant,
}

impl Stages {
    /// When both cards were so far.
    pub fn both(self, other: Self) -> Self {
        Self { loaded: self.loaded.max(other.loaded), recorded: self.recorded.max(other.recorded), warm: self.warm.max(other.warm) }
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
        // SAFETY: the queue that produced this tick (`main` for writes, `back` for passes)
        // copied this header before the tick.
        peers::check(rank.0.into(), unsafe { header.on_host() }.unwrap())
    }

    fn put(&self, report: &[u8]) {
        assert!(report.len() <= mail::MAX_REPORT, "oversized stage report");
        let dst = self.answer.part(0, report.len() as u64).expect("stage report");
        // SAFETY: for a receiving write the host alone fills these bytes.
        unsafe { dst.on_host() }.unwrap().copy_from_slice(report);
    }
}

/// The desk stays reserved through the host's acknowledgment.
struct InLine<'id> {
    errand: Errand,
    state: State<'id>,
    desk: usize,
    probe: u64,
    size: Size,
    /// The card did not come to it before.
    begun: Instant,
    /// It was not done then.
    seen: Instant,
    end: End,
    /// The part knows that the card is through with it, or never had it.
    left: bool,
}

/// What a card's thread knows of the end of the first order in line.
#[derive(Clone, Copy, PartialEq, Eq)]
enum End {
    /// It sleeps.
    Far,
    /// It looks for it all the time, and the desk knows that.
    Near,
    /// Nobody knows how long a pass of this size takes. It looks for the end all the time, and that may be long.
    Unknown,
}

impl<'id> InLine<'id> {
    fn new(errand: Errand, state: State<'id>, desk: usize, begun: Instant) -> Self {
        let size = match &errand {
            Errand::Order(order, _) => Size::from(&**order),
            Errand::Probe(_) => Size::Probe,
        };
        Self { left: matches!(state, State::Answered), errand, state, desk, probe: 0, size, begun, seen: begun, end: End::Far }
    }

    fn probe(errand: Errand, tick: u64, expected: u64, desk: usize, begun: Instant) -> Self {
        Self { left: false, errand, state: State::OnCard(Tick::Main(tick)), desk, probe: expected, size: Size::Probe, begun, seen: begun, end: End::Far }
    }
}

pub struct Runner<'c, 'id, P: Part> {
    pub stages: Stages,
    card: &'c Card<'id>,
    me: CardNo,
    kernels: &'c Kernels,
    queue: Queue<'id>,
    ground: Ground<'id>,
    part: P,
    probe: probe::Probe,
    rounds: Graphs<'id, P::Shape>,
    desks: Vec<Desk<'id>>,
    rails: Option<rails::Rails<'id>>,
    line: VecDeque<InLine<'id>>,
    pace: Pace,
    beat: Beat,
    turn: Turn,
    sleeps: Sleeps,
    bank: Bank<'id>,
    store: Option<(PageLayout, HostBlock<'id>)>,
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
        let parts = parts.iter().map(|(to, from)| {
            let from = self.desks[desk].letter.part(*from as u64, to.bytes).expect("a letter lies in its room");
            Ok((self.ground.place(*to)?, from))
        });
        let copies = copies.iter().map(|(to, from)| Ok((self.ground.place(*to)?, self.ground.place(*from)?)));
        self.bring(&parts.chain(copies).collect::<Done<Vec<_>>>()?)
    }

    /// As copies one behind the other. What is short goes in one launch: the driver takes up to 3 us for each copy, and a card that is through with a round stands
    /// still meanwhile.
    fn bring(&self, all: &[card::Pair<'id>]) -> Done {
        card::sets(all).try_for_each(|set| if card::short(set) { self.kernels.letter(&self.queue, set) } else { self.queue.copies(set) })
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
                rails.pass(&self.queue, self.kernels, &self.ground, &self.bank, &steps, seen)?;
                None
            } else {
                self.post(desk, parts, copies)?;
                self.rounds.turn(&self.part, &self.queue, self.kernels, &self.ground, shape)?
            };
            // The first card says what the model wrote, and the last board's first card what it guessed on.
            if reply.is_none() && (self.me == CardNo(0) || self.guesses_on()) {
                let from = self.part.plan().answer;
                self.bring(&[(answer.part(0, from.bytes).unwrap(), self.ground.place(from)?)])?;
            }
            return rails.complete(&self.queue, &self.ground, desk, *answer, reply, (self.desks[desk].letter, parts));
        }
        self.post(desk, parts, copies)?;
        self.rounds.run(&self.part, &self.queue, self.kernels, &self.ground, &self.bank, shape).at(|| format!("{shape:?}"))?;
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
        self.bring(&[(to, self.ground.place(from.part(start, bytes))?)])?;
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
            self.answer(&self.desks[0].answer)?;
        }
        Ok(())
    }

    /// Every kernel runs once before anything counts: what the driver does only at a first time, it has done. Where several boards meet in a round, every kind of round does:
    /// there a first time is also the first meeting.
    fn warm(&mut self) -> Done {
        let turns = self.part.recorded().into_iter().map(|s| (s, false));
        let passes = self.part.others().into_iter().map(|s| (s, true));
        let mut rounds: Vec<_> = turns.chain(passes).collect();
        if self.ground.peers.is_empty() {
            return self.warm_alone(rounds.into_iter().map(|(shape, _)| shape).collect());
        }
        if let Some(rails) = &self.rails {
            for shape in self.part.others() {
                rails.acquaint(&self.ground, &self.part.steps(&shape))?;
            }
        } else {
            rounds = firsts::firsts(rounds, |(shape, _)| self.part.steps(shape).iter().map(name).collect(), |(shape, pass), rows| Some((self.part.shorter(shape, rows)?, *pass)));
        }
        for (shape, pass) in rounds {
            // The last board's card waits for what comes from the others, but not for ever, and at a first run the driver takes its time: all begin together.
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
        // Bring the probe's own exchange kernels to the card before serving.
        self.rails.as_ref().map_or(Ok(()), rails::Rails::meet)?;
        self.warm_probe()?;
        self.part.warmed().map_err(Fault::refused)
    }

    /// A card that waits for no other need not keep step with one.
    fn warm_alone(&mut self, rounds: Vec<P::Shape>) -> Done {
        for (shape, steps) in firsts::steps(rounds, |shape| self.part.steps(shape), name) {
            // SAFETY: nothing is in line, so the card does not look at this memory.
            let room = unsafe { self.desks[0].letter.on_host() }.expect("a letter lies on the host");
            let mut letter = Letter::new(room);
            self.part.blank(&shape, &mut letter);
            self.post(0, letter.parts(), letter.copies())?;
            steps.iter().try_for_each(|step| self.put(&self.queue, step)).and_then(|()| self.queue.finish(START)).at(|| format!("the first kernels of {shape:?}"))?;
        }
        self.warm_probe()?;
        self.part.warmed().map_err(Fault::refused)
    }

    fn warm_probe(&mut self) -> Done {
        let (_, expected) = self.probe.queue(&self.queue, self.kernels, &self.ground, self.desks[0].letter, self.desks[0].answer)?;
        self.queue.finish(START).at(|| "the first probe".into())?;
        // SAFETY: the queue has finished and nothing else is in line.
        let reply = unsafe { self.desks[0].answer.on_host() }.expect("an answer lies on the host");
        self.probe.verify(self.me, expected, reply).at(|| "the first probe".into())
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
        let tick = rails.complete(&self.queue, &self.ground, desk, self.desks[desk].answer, reply, (self.desks[desk].letter, letter.parts()))?;
        self.finish(tick)?;
        self.tell(piece, shape, &steps, &stamps)?;
        Ok(tick)
    }

    /// The same for a pass of a read. A step that waits for another board has that wait in its time.
    fn trace_pass(&self, desk: usize, letter: &Letter, shape: &P::Shape, piece: PieceNo) -> Done<Tick<'id>> {
        let rails = self.rails.as_ref().expect("staged trace");
        let steps = self.post_pass(desk, letter.parts(), letter.copies(), shape)?;
        let stamps = (0..=steps.len()).map(|_| self.card.stamp()).collect::<Done<Vec<_>>>()?;
        rails.pass(&self.queue, self.kernels, &self.ground, &self.bank, &steps, &|n, _| self.queue.look(&stamps[n]))?;
        let answer = self.desks[desk].answer;
        if self.me == CardNo(0) {
            let from = self.part.plan().answer;
            self.bring(&[(answer.part(0, from.bytes).unwrap(), self.ground.place(from)?)])?;
        }
        let tick = rails.complete(&self.queue, &self.ground, desk, answer, None, (self.desks[desk].letter, &[]))?;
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
        let (taken, begun) = (clock(), Instant::now());
        if let Some(rails) = &mut self.rails {
            rails.order(&self.queue, &errand)?;
        }
        let used: Vec<_> = self.line.iter().map(|one| one.desk).collect();
        let desk = (0..AHEAD).find(|desk| !used.contains(desk)).expect("no more errands are taken than there are desks");
        if let Errand::Probe(_) = &errand {
            let (tick, expected) = self.probe.queue(&self.queue, self.kernels, &self.ground, self.desks[desk].letter, self.desks[desk].answer)?;
            self.line.push_back(InLine::probe(errand, tick, expected, desk, begun));
            self.beat.here(Instant::now());
            return Ok(());
        }
        if let Errand::Order(order, _) = &errand && order.passes_by(self.me.0.into(), self.ground.peers.len()) {
            // Only one board has anything to do, and the round behind it is not to wait for a letter that says nothing.
            self.line.push_back(InLine::new(errand, State::Answered, desk, begun));
            return Ok(());
        }
        // SAFETY: nothing in line has this desk, so the card is through with it.
        let room = unsafe { self.desks[desk].letter.on_host() }.expect("a letter lies on the host");
        let mut letter = Letter::new(room);
        let Errand::Order(order, _) = &errand else { unreachable!("probe handled above") };
        // Rows of the host's tables are gathered here, and other cards' threads may have a share in that work.
        let shape = card::stands::inside("an order's letter", || self.part.letter(order, &mut letter));
        if self.part.clears() {
            self.bank.clear(&self.queue)?;
        }
        let pass = order.reads();
        if !pass && self.rails.is_none() {
            self.rounds.ready(self.kernels, &self.ground, &self.part, &shape, &mut letter)?;
        }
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
        self.line.push_back(InLine::new(errand, State::OnCard(tick), desk, begun));
        // A part of a prompt has thousands of launches, and the driver takes 1,024 ahead (MEASURED, driver 580.126.20). Then each waits for this thread's own card,
        // and no other card waits for the thread, also those of a round behind such a part. What the system takes from it meanwhile goes unseen.
        if !self.line.iter().any(|one| one.errand.reads()) {
            self.beat.here(Instant::now());
        }
        self.rounds.learn(self.card, &self.queue, self.kernels, &self.ground, &self.part, &shape)?;
        // Every card records the same, and that may take the driver a tenth of a second.
        self.beat.again();
        Ok(())
    }

    /// Only after the tick or a queue finish. The card can no longer write this desk.
    fn answer<'a>(&self, place: &'a Place<'id>) -> Done<&'a [u8]> {
        // SAFETY: the answer copy is complete and the desk has not been reused.
        let answer = unsafe { place.on_host() }.expect("an answer lies on the host");
        if self.ground.peers.is_empty() {
            return Ok(&answer[..self.part.plan().answer.bytes as usize]);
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
    /// Read `back` before `main`: every `Tick::Back` waits on an event recorded on `main`
    /// after all earlier `main` ticks, so reading `back` first makes an old-`main`, new-`back`
    /// snapshot impossible even if this thread is preempted between the two reads.
    fn ticks(&self) -> (u64, u64) {
        let back = self.rails.as_ref().map_or(0, |rails| rails.back.passed());
        (self.queue.passed(), back)
    }

    /// Start clocks for all completed writes, but take only the oldest
    /// report. The third turn may point at the first turn's mailbox.
    fn end(&mut self) -> Done<Option<Told>> {
        if self.line.is_empty() {
            return Ok(None);
        }
        let (now, (main, back)) = (Instant::now(), self.ticks());
        let (desks, me, part) = (&self.desks, self.me, &mut self.part);
        mail::walk(
            &mut self.line,
            main,
            back,
            |one, main, back| one.state.observe(main, back, || desks[one.desk].status(me)),
            |one| matches!(one.state, State::OnCard(_)),
            |one| &mut one.left,
            |one| {
                // On the first of several boards that is long before the answer.
                if let Errand::Order(order, _) = &one.errand {
                    part.ended(order).map_err(Fault::refused).at(|| format!("behind {:?}", order.piece()))?;
                }
                Ok(())
            },
        )?;
        let head = self.line.front_mut().unwrap();
        if !head.state.ready(head.errand.piece(), |bytes| self.desks[head.desk].put(bytes))? {
            head.seen = now;
            return Ok(None);
        }
        let one = self.line.pop_front().unwrap();
        self.pace.took(one.size, one.seen - one.begun);
        if let Some(next) = self.line.front_mut() {
            next.begun = next.begun.max(now);
            next.seen = next.begun;
        }
        if let Errand::Probe(round) = one.errand {
            // SAFETY: the probe's copy finished before its tick, and the desk has not been reused.
            let reply = unsafe { self.desks[one.desk].answer.on_host() }.expect("an answer lies on the host");
            self.probe.verify(self.me, one.probe, reply)?;
            round.done(self.me, round.number())?;
            return Ok(Some(None));
        }
        if let (Some(times), Errand::Order(order, _)) = (&mut self.times, &one.errand) {
            times.ends(order.piece());
        }
        let place = self.desks[one.desk].answer;
        let answer = self.answer(&place)?;
        if let (Some(rails), Errand::Order(order, _)) = (&self.rails, &one.errand)
            && let Order::Read { piece, .. } = order.as_ref()
        {
            rails.returned(*piece)?;
        }
        let Errand::Order(order, round) = one.errand else { unreachable!("probe handled above") };
        let told = if usize::from(self.me.0) != order.teller(self.ground.peers.len()) {
            Some(Receipt::Checked(order.piece()))
        } else {
            let said = self.part.said(&order, answer).map_err(Fault::refused).at(|| format!("{:?}", order.piece()))?;
            Some(Receipt::Answer(order.piece(), said))
        };
        round.done(self.me, round.number())?;
        Ok(Some(told))
    }

    /// Times real orders between warm-up and service: how long the card took for each that writes. `orders` puts them in line, the ones that lay the chats first (their
    /// prompts are not read), all ranks the same ones. The card looks at its own clock in front of a round and behind it, and by then the next is in line: what the host
    /// does meanwhile is in no time, and the card never waits for it.
    pub fn measure(&mut self, end: Instant, orders: impl FnOnce(&mut dyn FnMut(&Order) -> Done) -> Done) -> Done<Vec<units::Time>> {
        if self.rails.is_some() || !self.line.is_empty() {
            return Err(Fault::refused("startup timing needs an idle single board"));
        }
        let in_time = || if Instant::now() < end { Ok(()) } else { Err(Fault::refused("late timing rounds")) };
        let (mut line, mut clocks) = (VecDeque::new(), vec![]);
        orders(&mut |order| {
            let desk = if line.len() < AHEAD { line.len() } else { self.through(&mut line)? };
            // SAFETY: the card is through with the order that had this desk.
            let room = unsafe { self.desks[desk].letter.on_host() }.expect("a letter lies on the host");
            let mut letter = Letter::new(room);
            let shape = self.part.letter(order, &mut letter);
            if matches!(order, Order::Read { .. }) {
                self.post(desk, letter.parts(), letter.copies())?;
            } else {
                // It has its recording before it is timed, if it is one that gets one.
                self.rounds.ready(self.kernels, &self.ground, &self.part, &shape, &mut letter)?;
                self.post(desk, letter.parts(), letter.copies())?;
                self.rounds.keep(self.card, &self.queue, self.kernels, &self.ground, &shape)?;
                let round = || self.send(desk, letter.parts(), letter.copies(), &shape, false).map(|_| ());
                if clocks.is_empty() {
                    round()?; // it counts for nothing: the card has something to do until the first that counts is in line
                }
                let clock = [self.card.stamp()?, self.card.stamp()?];
                self.queue.look(&clock[0])?;
                round()?;
                self.queue.look(&clock[1])?;
                clocks.push(clock);
            }
            line.push_back((desk, self.queue.tick()?));
            in_time()
        })?;
        while !line.is_empty() {
            self.through(&mut line)?;
        }
        in_time()?;
        clocks.iter().map(|[from, to]| Ok(units::Time(to.since(from)?.as_micros() as u64))).collect()
    }

    /// Waits until the card is through with the first of these orders, and gives its desk back.
    fn through(&self, line: &mut VecDeque<(usize, u64)>) -> Done<usize> {
        let (desk, tick) = line.pop_front().expect("an order in line");
        until(self.card, &self.queue, tick)?;
        self.answer(&self.desks[desk].answer)?;
        Ok(desk)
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
        // It has its recording before it is timed, if it is one that gets one.
        self.rounds.ready(self.kernels, &self.ground, &self.part, &shape, &mut letter)?;
        self.post(0, letter.parts(), letter.copies())?;
        self.rounds.keep(self.card, &self.queue, self.kernels, &self.ground, &shape)?;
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
        // It has its recording before it is timed, if it is one that gets one.
        self.rounds.ready(self.kernels, &self.ground, &self.part, &shape, &mut letter)?;
        self.post(0, letter.parts(), letter.copies())?;
        self.rounds.keep(self.card, &self.queue, self.kernels, &self.ground, &shape)?;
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
            self.answer(&self.desks[0].answer)?;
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
            Receipt::Soon => (),
            Receipt::Checked(_) => unreachable!("the only card answers"),
        })
    }

    /// The work waits for rows from a drive, and they come by this clock.
    #[must_use]
    pub fn fed_by(mut self, row: &LastRow) -> Self {
        self.beat = Beat::new(row.clone());
        self
    }

    /// Includes completion receipts from ranks that do not interpret the answer.
    pub fn serve(mut self, errands: &Receiver<Errand>, mut tell: impl FnMut(Receipt)) -> Done {
        let mut last = Instant::now();
        // A pass that may not go to the card yet.
        let mut held = None;
        self.beat.again();
        loop {
            self.part.thinks().map_err(Fault::refused)?;
            let between = self.line.is_empty() && last.elapsed() < BETWEEN;
            let carries = self.bank.carry(self.card, &self.ground, &mut self.part, between)?;
            let next = match held.take() {
                Some(errand) => Ok(errand),
                None => self.next(errands, last, if carries { Rest::Short } else { Rest::Long }),
            };
            match next {
                Ok(errand) if errand.reads() && mail::doubled(self.line.iter().filter_map(|one| one.state.mailbox())) => {
                    self.beat.here(Instant::now());
                    held = Some(errand);
                }
                Ok(errand) => {
                    self.start(errand)?;
                    last = Instant::now();
                    continue;
                }
                Err(TryRecvError::Disconnected) if self.line.is_empty() => {
                    if let Some(rails) = &self.rails { rails.drained()?; }
                    self.bank.drain()?;
                    return Ok(());
                }
                Err(_) => (),
            }
            if let Some(told) = self.look(&mut tell)? {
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

    /// The next errand, if there is one and room for it. If nothing else is on its way that this thread has to care for it sleeps, until an errand comes or the end of
    /// the first in line is near.
    fn next<E>(&mut self, errands: &Receiver<E>, last: Instant, may: Rest) -> Result<E, TryRecvError> {
        let now = Instant::now();
        self.beat.here(now);
        let head = self.line.front();
        let rest = match head {
            Some(head) if head.end == End::Far => (head.begun + self.pace.quiet(&head.size)).saturating_duration_since(now).min(may.nap()),
            _ => Duration::ZERO,
        };
        self.turn.looks_long(may == Rest::Never || head.is_some_and(|head| head.end == End::Unknown));
        if self.line.len() == AHEAD {
            if !rest.is_zero() {
                std::thread::sleep(rest);
                self.woke(now + rest);
            }
            return Err(TryRecvError::Empty);
        }
        let idle = self.line.is_empty() && now.saturating_duration_since(last) > AWAKE;
        if idle && may == Rest::Long {
            let errand = errands.recv().map_err(|_| TryRecvError::Disconnected);
            self.beat.again();
            return errand;
        }
        let rest = if idle { may.nap() } else { rest };
        if rest.is_zero() {
            return errands.try_recv();
        }
        errands.recv_timeout(rest).map_err(|why| match why {
            RecvTimeoutError::Timeout => {
                self.woke(now + rest);
                TryRecvError::Empty
            }
            RecvTimeoutError::Disconnected => TryRecvError::Disconnected,
        })
    }

    /// This thread wanted to sleep until then.
    fn woke(&mut self, then: Instant) {
        self.turn.woke(then);
        if self.turn.refused() {
            self.sleeps.woke(then);
        }
    }

    /// Looks for the end of the first in line. When it cannot be far the desk hears that its answer is near.
    fn look(&mut self, tell: &mut impl FnMut(Receipt)) -> Done<Option<Told>> {
        if let Some(head) = self.line.front_mut().filter(|head| head.end == End::Far)
            && let quiet = self.pace.quiet(&head.size)
            && head.begun.elapsed() >= quiet
        {
            head.end = if quiet.is_zero() && head.size.may_be_long() { End::Unknown } else { End::Near };
            if head.end == End::Near && matches!(&head.errand, Errand::Order(order, _) if usize::from(self.me.0) == order.teller(self.ground.peers.len())) {
                tell(Receipt::Soon);
            }
        }
        self.end()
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
fn until(card: &Card, queue: &Queue, tick: u64) -> Done {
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

/// The pack's data part, but for what stays away, to its place on the card: some threads read and check blocks into pinned memory, this one has the card fetch them.
/// `suffix`: from which byte of the data on the host has the end of it, and this rank's share of that.
fn load<'id>(card: &Card<'id>, queue: &Queue<'id>, pack: &Pack, away: &Away, weights: Place<'id>, mut suffix: Option<(usize, &mut [u8])>) -> Done {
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
            let mut end = (block.offset + block.bytes().len()) as u64;
            if let Some((start, dst)) = &mut suffix {
                let bytes = block.bytes();
                // Every rank still verifies every block. A block may straddle
                // both the device boundary and an initial writer's range.
                let lo = block.offset.max(*start);
                let hi = (block.offset + bytes.len()).min(*start + dst.len());
                if lo < hi {
                    dst[lo - *start..hi - *start].copy_from_slice(&bytes[lo - block.offset..hi - block.offset]);
                }
                end = end.min(weights.bytes());
                if end <= block.offset as u64 {
                    // No more device copies will retire staging slots. The
                    // last tick covers every earlier fetch on this queue.
                    if let Some(&(tick, _)) = held.back() {
                        until(card, queue, tick).inspect_err(|_| blocks.cancel())?;
                        held.clear();
                    }
                    continue;
                }
            }
            let (begin, first) = (block.offset as u64, block.bytes().as_ptr() as u64 - pinned.address());
            let brought = away.pieces(begin..end).try_for_each(|piece| {
                let (to, bytes) = (away.place(&piece), piece.end - piece.start);
                let from = pinned.part(first + piece.start - begin, bytes).expect("a block lies in the pinned memory");
                let to = weights.part(to.start, bytes).ok_or_else(|| Fault::refused("the pack's data is longer than its place"))?;
                queue.copy(to, from)
            });
            let tick = brought.and_then(|()| queue.tick()).inspect_err(|_| blocks.cancel())?;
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
