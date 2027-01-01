// SPDX-License-Identifier: Apache-2.0
//! A single stage can do many chats in the same pass.
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::chat::{Chat, Doing, Holds, Next, Running, Slot};
use crate::copies::{Pick, Text};
use crate::pages::Need;
use crate::policy::{Entry, Reader};
use crate::surest;
use crate::*;

/// Upper bound for one pass of up to this many rows, including any padding.
#[derive(Clone, Debug)]
pub struct Pass {
    pub rows: Rows,
    pub cost: Time,
    price: Price,
    several: bool,
}

#[derive(Clone, Debug)]
enum Price {
    Fixed,
    Measure,
    /// The card's own limits while it tries different numbers of guesses. No rank can change another's trial.
    Draft { drafter: Drafter, ranks: Box<[Arc<[AtomicU32]>]>, greedy: Option<[u32; 5]> },
    /// One line a chat count, one entry a total row count. The bound above is the largest entry.
    Measured { times: Box<[Vec<Time>]>, greedy: Option<[u32; 5]> },
}

/// How a family's drafter works: what one more guess costs, and how its guesses fare.
#[derive(Clone, Copy, Debug)]
pub enum Drafter {
    /// All guesses of all chats come from one run, whose time hangs on the chats' words and guesses together. It says how sure each guess is.
    Block,
    /// All guesses of up to `chunk` rows go in one launch without splitting a chat across launches,
    /// with at most `most` guesses per chat from the drafter. It says how sure each guess is.
    /// `offers`: representative `(predicted %, observed %)` pairs for guesses 1..=7.
    Chunked { chunk: u32, most: u32, offers: &'static [([u8; 7], [u8; 7])] },
    /// Each guess is a further run for all chats. It does not say how sure a guess is. For each kind of text: of a hundred rounds so many had the first guess right,
    /// the first two, the first three.
    Levels(&'static [[u8; 3]]),
}

impl Drafter {
    /// How many guesses bring the most words for the time, if `time` says what a round takes for so many rows and guesses. `room`: rows for guesses in one round,
    /// all chats together.
    pub fn best_guesses(self, chats: usize, most: Rows, room: Rows, time: impl Fn(Rows, Rows) -> Time) -> Rows {
        match self {
            Self::Block => surest::guesses(&surest::muse(), chats, most, room, time),
            Self::Chunked { most: cap, offers, .. } => surest::guesses(&[offers.to_vec()], chats, most.min(Rows(cap)), room, time),
            Self::Levels(kinds) => surest::guesses(&kinds.iter().map(|fared| vec![surest::known(*fared)]).collect::<Vec<_>>(), chats, most, room, time),
        }
    }
}

impl Pass {
    pub const fn new(rows: u32, micros: u64) -> Self {
        Self { rows: Rows(rows), cost: Time(micros), price: Price::Fixed, several: false }
    }

    /// Beside writers only while several prompts are to be read. One alone gains less by so long a pass than whoever writes loses.
    pub const fn for_several(mut self) -> Self {
        self.several = true;
        self
    }

    pub fn measure(mut self) -> Self {
        self.price = Price::Measure;
        self
    }

    pub fn drafting(mut self, ranks: usize, limits: &[Rows], greedy: Option<[u32; 5]>) -> Self {
        let ranks = (0..ranks).map(|_| limits.iter().map(|n| AtomicU32::new(n.0)).collect()).collect();
        self.price = Price::Draft { drafter: Drafter::Block, ranks, greedy };
        self
    }

    /// As `drafting`, for a drafter whose launches each hold up to `chunk` rows without splitting a chat,
    /// and that proposes at most `most` guesses per chat (e.g., 7 for an 8-row block, 4 for a 5-row block).
    pub fn drafting_in_chunks(self, ranks: usize, limits: &[Rows], chunk: u32, most: u32, offers: &'static [([u8; 7], [u8; 7])]) -> Self {
        assert!((1..=7).contains(&most) && chunk > most, "a chunked drafter must fit at least one full chat");
        assert!(!offers.is_empty(), "a chunked drafter needs representative offers");
        let capped: Vec<Rows> = limits.iter().map(|&n| n.min(Rows(most))).collect();
        let mut pass = self.drafting(ranks, &capped, None);
        let Price::Draft { drafter, .. } = &mut pass.price else { unreachable!("just made") };
        *drafter = Drafter::Chunked { chunk, most, offers };
        pass
    }

    /// As `drafting`, for a drafter that runs once more for each guess.
    pub fn drafting_in_levels(self, ranks: usize, limits: &[Rows], fared: &'static [[u8; 3]]) -> Self {
        let mut pass = self.drafting(ranks, limits, None);
        let Price::Draft { drafter, .. } = &mut pass.price else { unreachable!("just made") };
        *drafter = Drafter::Levels(fared);
        pass
    }

    pub fn needs_time(&self) -> bool {
        matches!(self.price, Price::Measure | Price::Draft { .. })
    }

    /// None: the family offers no guesses, or always the same number.
    pub fn drafter(&self) -> Option<Drafter> {
        match &self.price {
            Price::Draft { drafter, .. } => Some(*drafter),
            _ => None,
        }
    }

    pub fn guesses(&self, rank: CardNo, chats: usize) -> Rows {
        let Price::Draft { ranks, .. } = &self.price else { panic!("no adjustable drafter") };
        Rows(ranks[usize::from(rank.0)][chats - 1].load(Ordering::Relaxed))
    }

    pub fn set_guesses(&self, rank: CardNo, chats: usize, guesses: Rows) {
        let Price::Draft { ranks, .. } = &self.price else { panic!("no adjustable drafter") };
        ranks[usize::from(rank.0)][chats - 1].store(guesses.0, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    None,
    Paged { pages: u32, rows: Rows },
}

impl Window {
    pub(crate) fn size(self) -> (u32, u32) {
        match self {
            Window::None => (0, 0),
            Window::Paged { pages, rows } => (pages, rows.0),
        }
    }
}

/// Recorded passes in order of increasing row count. A missing pool has zero pages.
/// A model with additional slot-local state can return this plan from Model::batching.
#[derive(Clone, Debug)]
pub struct Batching {
    pub common: u32,
    pub window: Window,
    /// Entry i is the draft limit when i+1 chats write.
    pub drafts: Vec<Rows>,
    pub read: Vec<Pass>,
    pub write: Vec<Pass>,
    /// The read costs must cover any blend the model allows.
    pub mixed: bool,
    /// Bound between a writer's results when the cards meet their pass times.
    pub max_wait: Time,
    /// Additional costs for callers supplying fixed passes. A measured plan always has one complete price per round.
    pub company: Vec<Time>,
}

impl Batching {
    /// One pool per pass. Every supported vocabulary fits even if every word changes.
    pub const CHANGES: usize = 1 << 20;

    /// Maximum verification rows, including the waiting word. The same
    /// table limits copied and card-supplied proposals for each group size.
    pub fn with_copy_rows(mut self, alone: Rows, together: Rows) -> Self {
        assert!((1..=16).contains(&alone.0) && (1..=8).contains(&together.0), "copy chain exceeds verification rows");
        assert!(alone >= together && alone <= self.max_write(), "copy rows do not fit a write pass");
        self.drafts.fill(Rows(together.0 - 1));
        self.drafts[0] = Rows(alone.0 - 1);
        self
    }

    pub(crate) fn validate(&self, slots: u8) {
        for table in [&self.read, &self.write] {
            assert!(!table.is_empty() && table.iter().all(|p| p.rows.0 > 0 && p.cost.0 > 0), "empty pass or cost");
            assert!(table.windows(2).all(|p| p[0].rows < p[1].rows && p[0].cost <= p[1].cost), "unordered pass table");
        }
        assert!(self.drafts.len() >= usize::from(slots), "missing draft limit");
        assert!(self.company.is_empty() || self.company.len() >= usize::from(slots), "missing time of a round with so many chats");
        if let Window::Paged { pages, rows } = self.window {
            assert!(pages > 0 && rows.0 > 0, "empty window");
        }
        assert!(self.beside_writer(slots, 1).0 > 0, "writer wait too short for a read and a turn for every writer");
    }

    pub(crate) fn max_read(&self) -> Rows {
        self.read.last().expect("no read passes").rows
    }

    /// What a read pass of so many rows takes. Between two passes of the table on the straight line from one to the other.
    pub(crate) fn read_time(&self, rows: Rows) -> Time {
        let k = self.read.iter().position(|p| p.rows >= rows).expect("a read pass no longer than the longest");
        let Some(less) = k.checked_sub(1).map(|k| &self.read[k]) else { return self.read[k].cost };
        let (more, part) = (&self.read[k], u64::from(rows.0 - less.rows.0));
        Time(less.cost.0 + (more.cost.0 - less.cost.0) * part / u64::from(more.rows.0 - less.rows.0))
    }

    /// Whether whoever gets a first word by a pass of so many rows waits at most twice as long for it with so many more.
    fn may_grow(&self, rows: Rows, more: Rows) -> bool {
        let all = Rows(rows.0 + more.0);
        all <= self.max_read() && self.read_time(all).0 <= 2 * self.read_time(rows).0
    }

    pub(crate) fn max_write(&self) -> Rows {
        self.write.last().expect("no write passes").rows
    }

    /// Request the same trials with a fixed proposal width.
    pub fn time_writes(mut self) -> Self {
        self.write.last_mut().expect("no write passes").price = Price::Measure;
        self
    }

    /// Replace the planning bound with the team's complete prices before opening the desk.
    pub fn with_times(mut self, times: Vec<Vec<Time>>) -> Result<Self, String> {
        let rows = self.max_write();
        if times.len() != self.drafts.len() || times.is_empty()
            || times.iter().any(|line| line.len() != rows.0 as usize || line.first().is_none_or(|t| t.0 == 0) || !line.is_sorted())
            || times.windows(2).any(|pair| pair[0].iter().zip(&pair[1]).any(|(a, b)| a > b))
        {
            return Err("incomplete or unordered round times".into());
        }
        let cost = times[times.len() - 1][rows.0 as usize - 1];
        let greedy = match &self.write.last().unwrap().price {
            Price::Draft { greedy, .. } | Price::Measured { greedy, .. } => *greedy,
            Price::Measure | Price::Fixed => None,
        };
        self.write = vec![Pass { rows, cost, price: Price::Measured { times: times.into(), greedy }, several: false }];
        self.company.clear();
        if self.beside_writer(self.drafts.len() as u8, 1) == Rows(0) {
            return Err(format!("a write of {} us leaves no room for a read within {} us", cost.0, self.max_wait.0));
        }
        Ok(self)
    }

    /// Whether every round has its measured price. Then the desk checks the guesses that pay, wherever they come from.
    pub(crate) fn knows_times(&self) -> bool {
        matches!(self.write[0].price, Price::Measured { .. })
    }

    /// What a round of so many chats takes with so many rows.
    pub fn round_time(&self, chats: usize, rows: Rows) -> Time {
        if let Price::Measured { times, .. } = &self.write[0].price {
            return times[chats - 1][rows.0 as usize - 1];
        }
        let pass = self.write.iter().find(|p| p.rows >= rows).expect("a round no larger than the largest");
        if self.company.is_empty() { pass.cost } else { Time(pass.cost.0 + self.company[chats - 1].0) }
    }

    /// A model can specify a reproducible tree for a single greedy writer. A copy is always a chain.
    pub fn checks(&self, offers: &[Vec<Chance>], greedy_tree: bool) -> Vec<u32> {
        if greedy_tree && let [tree] = offers && tree.len() <= 7
            && let Price::Measured { greedy: Some(weights), .. } = &self.write[0].price
        {
            return vec![surest::greedy(tree, weights)];
        }
        surest::choose(offers, self.max_write().0 as usize - offers.len(), |rows| self.round_time(offers.len(), rows))
    }

    /// A prompt that came then and has so many rows to read is due when it has waited twice as long as it takes to read alone. Whoever is due first reads next:
    /// a short prompt passes a long one, but not for ever.
    pub(crate) fn due(&self, came: Time, rows: Rows) -> Time {
        let pass = self.read.last().expect("no read passes");
        Time(came.0 + 2 * pass.cost.0 * u64::from(rows.0) / u64::from(pass.rows.0))
    }

    /// The longest pass beside writers while so many prompts are to be read. In the worst case the oldest writer is last in a full set of batches.
    pub(crate) fn beside_writer(&self, slots: u8, prompts: usize) -> Rows {
        let pass = self.write.last().expect("no write passes");
        let waves = u32::from(slots).div_ceil(pass.rows.0);
        let budget = self.max_wait.0 / u64::from(waves);
        let left = budget.saturating_sub(pass.cost.0);
        self.read.iter().rev().find(|p| p.cost.0 <= left && (prompts > 1 || !p.several)).map_or(Rows(0), |p| p.rows)
    }
}

impl Model for Batching {
    type Memory = ();
    type Proposal = Drafts;

    fn batching(&self) -> Option<&Batching> {
        Some(self)
    }
    fn sizes(&self) -> Sizes {
        Sizes { chunk: self.max_read(), tail: Rows(0), tail_chunks: 0 }
    }
    fn lag(&self) -> &[u8] {
        &[]
    }
    fn next_chunk(&self, reading: &Reading) -> Cut {
        let left = reading.end.since(reading.at);
        let rows = self.max_read().min(left);
        Cut { rows, depth: Depth::All, parts: vec![], save: (rows == left).then_some(Save::Prompt) }
    }
    fn unused(&self) {}
    fn begin(&self, (): &mut (), _: Start, _: Option<()>) {}
    fn ordered(&self, (): &mut (), _: Pos, _: &Arc<[Word]>) {}
    fn pick_up(&self, (): &(), _: Option<&Record>, _: &[Word]) -> Option<Start> {
        None
    }
    fn reach(&self) -> Rows {
        Rows(0)
    }
}

/// Whose turn it is among the prompts.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(Hash))]
pub(crate) struct Turns {
    /// The next pass begins with the prompt that is due first, and not with one that ends in it.
    due: bool,
    /// The next rows are those of somebody new, if one can come in.
    newcomer: bool,
}

impl Turns {
    pub(crate) const FIRST: Self = Self { due: true, newcomer: true };
}

struct Writer {
    chat: ChatNo,
    rows: Rows,
    copy: Option<Pick>,
    declined: Option<Pick>,
    changes: usize,
}

impl<M: Model> Desk<M> {
    /// The row limit applies to the group. Each individual writer is
    /// further limited by the family's draft count at this group size.
    /// Where the rounds have prices the surest guesses of all chats share the rows, else every chat gets the same.
    pub(crate) fn writer_width(&self, chats: u8) -> Rows {
        let plan = self.model.batching().unwrap();
        let spare = plan.max_write().0 - u32::from(chats);
        let own = if plan.knows_times() { spare } else { spare / u32::from(chats) };
        Rows(1 + self.model.drafts(chats).0.min(own))
    }

    /// A form can prove a chain even when no draft model is present.
    pub(crate) fn forced_width(&self, chats: u8) -> u32 {
        if self.model.drafts(1).0 != 0 { return 0 }
        (self.model.batching().unwrap().max_write().0 / u32::from(chats)).min(8)
    }

    /// So many prompts are read or can come in to be read: a pass goes before each round.
    pub(crate) fn prompts(&self) -> usize {
        let free = self.slots.iter().filter(|s| s.is_free()).count();
        self.running.iter().filter(|r| r.reads()).count() + self.waiting.len().min(free)
    }

    /// Price just the next group. On a shortage the newest chat leaves
    /// and the model chooses the width again for the smaller group.
    fn writers(&mut self) -> Vec<Writer> {
        loop {
            let cap = self.model.batching().unwrap().max_write().0;
            let mut ready: Vec<_> = self.running.iter().filter(|r| r.can_write()).collect();
            ready.sort_unstable_by_key(|r| (r.last, r.chat.no));
            ready.truncate(cap as usize);
            if ready.is_empty() {
                return vec![];
            }
            // Keep the oldest writers. Reserve every root before spending
            // anything on drafts, including ones copied late from the prompt.
            let mut room = Batching::CHANGES;
            ready.retain(|r| {
                let cost = r.chat.changes();
                if cost > room { return false }
                room -= cost;
                true
            });
            // A form can replace the offered tree with a forced chain up to fifteen words long.
            let greedy = ready.len() == 1 && ready[0].chat.ask.question.draw == Draw::Greedy
                && ready[0].chat.ask.question.more.as_ref().is_none_or(|m| m.form().is_none());
            let width = self.writer_width(ready.len() as u8);
            let forced = Rows(self.forced_width(ready.len() as u8));
            let reading = self.prompts() > 0;
            let solo = self.running.len() == 1 && !(self.model.batching().unwrap().mixed && !self.waiting.is_empty());
            let books = self.books.as_mut().unwrap();
            let mut group: Vec<_> = ready.into_iter().map(|r| {
                let chat = r.chat.no;
                let end = books.end(chat).0;
                let width = if r.chat.ask.question.more.as_ref().is_some_and(|m| m.form().is_some()) { width.max(forced) } else { width };
                let mut limit = width.min(books.pass(chat)).min(Rows(end - r.done.0));
                if let Some(h) = &r.chat.history {
                    let mut left = room;
                    for depth in 1..limit.0 {
                        let cost = h.draft_cost(depth);
                        if cost > left { limit = Rows(depth); break }
                        left -= cost;
                    }
                }
                let rows = Self::round_rows(r, end, limit);
                let copy = if let Doing::Writing { answer, next: Next::Ready { drafts: Proposed::Here(_) }, .. } = &r.doing {
                    books.copies.get(&chat).and_then(|index| index.propose(Text(&r.chat.ask.question.prompt, answer), limit, solo))
                } else { None };
                let extra = r.chat.history.as_ref().map_or(0, |h| {
                    let n = copy.map_or(rows, |p| rows.max(p.rows()));
                    (1..n.0).map(|depth| h.draft_cost(depth)).sum::<usize>()
                });
                room -= extra;
                Writer { chat, rows, copy, declined: None, changes: r.chat.changes() + extra }
            }).collect();
            let plan = self.model.batching().unwrap();
            let own = |w: &Writer| self.running.iter().find(|r| r.chat.no == w.chat).unwrap().chances(w.rows);
            // A family with a fixed chain may return no probabilities. The whole chain is then checked.
            let timed = (!plan.company.is_empty() || matches!(plan.write.last().unwrap().price, Price::Draft { .. } | Price::Measured { .. })) && group.iter().all(|w| {
                let writer = self.running.iter().find(|r| r.chat.no == w.chat).unwrap();
                matches!(&writer.doing, Doing::Writing { next: Next::Ready { drafts: Proposed::Here(d) }, .. } if d.words.len() == d.chances.len())
            });
            let worth = |w: &Writer, all| w.copy.is_some_and(|p| {
                let index = &books.copies[&w.chat];
                if timed {
                    let words = |chances: Vec<Chance>| chances.iter().map(|c| c.parts()).sum::<u64>();
                    10 * words(index.chances(p)) >= if all { 9 } else { 10 } * words(own(w))
                } else {
                    index.pays(p, w.rows.0 as usize - 1, all)
                }
            });
            let all = group.iter().all(|w| worth(w, true));
            for w in &mut group {
                if !all && !worth(w, false) {
                    w.declined = w.copy.take();
                }
                if let Some(p) = w.copy {
                    w.rows = p.rows();
                }
            }
            if timed {
                let offers: Vec<_> = group.iter().map(|w| w.copy.map_or_else(|| own(w), |p| books.copies[&w.chat].chances(p))).collect();
                let kept = plan.checks(&offers, greedy && group[0].copy.is_none());
                let least = if reading { surest::certain(&offers, cap as usize - offers.len()) } else { vec![0; offers.len()] };
                for (w, kept) in group.iter_mut().zip(kept.into_iter().zip(least).map(|(kept, least)| kept.max(least))) {
                    w.rows = Rows(1 + kept);
                    if let Some(p) = w.copy {
                        w.copy = p.cut(kept);
                        if w.copy.is_none() {
                            w.declined = Some(p);
                        }
                    }
                }
            }
            let charge: Vec<_> = group.iter().map(|w| (w.chat, w.rows)).collect();
            if books.grow(&charge) {
                return group;
            }
            // A forced suffix is optional. Without a drafter, never put a
            // writer aside just to cross a page early for that suffix.
            if forced.0 > 1 && group.iter().any(|w| w.copy.is_none() && w.rows > width) {
                for w in &mut group {
                    if w.copy.is_none() && w.rows > width {
                        w.rows = width;
                        w.changes = self.running.iter().find(|r| r.chat.no == w.chat).unwrap().chat.changes();
                    }
                }
                let roots: Vec<_> = group.iter().map(|w| (w.chat, w.rows)).collect();
                if books.grow(&roots) { return group }
            }
            // Nobody goes back for pages that are held only while they are copied.
            if books.copying() {
                return vec![];
            }
            self.put_back_newest();
        }
    }

    /// Never plan behind a speculative result.
    pub(crate) fn next_batch(&mut self) -> Option<Order> {
        if !self.flight.is_empty() {
            return None;
        }
        let piece = PieceNo(self.given.pieces + 1);
        let residents = self.running.len();
        let writers = self.writers();
        let admit = self.running.len() == residents;
        let plan = self.model.batching().unwrap();
        let n = writers.iter().map(|w| w.rows.0).sum::<u32>();
        // Whoever waits for pages from the host, or to write on, is not to wait for the longest pass.
        let nobody_waits = !self.running.iter().any(Running::can_write) && !self.books.as_ref().unwrap().loading();
        let budget = if nobody_waits { plan.max_read().0 } else { plan.beside_writer(self.settings.slots, self.prompts()).0 };
        // A cheaper width can make mixing possible after a pure read.
        // The previous read already spent this turn's entire read allowance.
        let mixed = plan.mixed && n > 0 && n < budget && !self.reader_was_last && self.writer_credit == 0;
        let mut left = if mixed {
            budget - n
        } else if n > 0 && (self.reader_was_last || self.writer_credit > 0) {
            0
        } else {
            budget
        };
        let mut room = if mixed { Batching::CHANGES - writers.iter().map(|w| w.changes).sum::<usize>() } else { Batching::CHANGES };
        // Whoever finds room comes in at once, and who reads is then a question among all: a short prompt does not stand in line behind long ones.
        // A slot's own state is copied in the order that reads the first rows. There a chat comes in only with these.
        let at_once = !self.model.needs_slot();
        if at_once && admit && left > 0 {
            while let Some(entry) = self.admit_first() {
                self.let_in(entry);
            }
        }
        let mut chunks = Vec::new();
        while left > 0 {
            if let Some(tower) = &self.tower {
                let reader = Reader::Here(tower.chat);
                if let Some(stage) = self.tower_turn(&reader, piece) {
                    self.reader_was_last = n > 0;
                    self.writer_credit = 0;
                    return Some(self.send(stage));
                }
                let (prompt, _) = self.read_rows(reader, piece, Rows(left));
                if prompt.from.plus(prompt.rows) == self.tower.as_ref().unwrap().through { self.tower = None; }
                chunks.push(Chunk::Read(prompt));
                break;
            }
            // Where nobody writes a pass may take long. There no first word waits for rows of a prompt that goes on beyond it, nor for so many that the pass takes
            // more than twice as long.
            let ends = n == 0 && chunks.iter().any(|c| matches!(c, Chunk::Read(p) if p.last.is_some()));
            let plan = self.model.batching().unwrap();
            let joins = |rows: Rows| !ends || plan.may_grow(Rows(budget - left), rows);
            let turns = self.books.as_ref().unwrap().turns;
            let readers = || self.running.iter().filter(|r| r.reads() && r.last != piece && r.chat.changes() <= room && joins(r.left()));
            let due = |r: &&Running| (plan.due(r.chat.came, r.whole()), r.chat.no);
            // The prompts that end in this pass go first, for only they get a word by it. But every other pass begins with the prompt that is due first,
            // so that a long one goes on whoever comes.
            let ending = if chunks.is_empty() && turns.due { None } else { readers().filter(|r| r.left().0 <= left).min_by_key(due) };
            let here = ending.or_else(|| readers().min_by_key(due));
            // Somebody new and those who are here take turns where a newcomer has to wait for the pass that reads its first rows.
            let new = self.waiting.first().filter(|w| !at_once && admit && w.chat.changes() <= room && joins(self.to_read(w)))
                .filter(|_| here.is_none() || turns.newcomer);
            let shows = |chat: &Chat| chat.ask.question.more.as_ref().is_some_and(|m| !m.pictures.is_empty());
            if !chunks.is_empty() && (new.is_some_and(|w| shows(&w.chat)) || here.is_some_and(|r| shows(&r.chat))) {
                break;
            }
            let (new, here) = (new.is_some(), here.map(|r| r.chat.no));
            let reader = match (if new { self.admit_first() } else { None }, here) {
                (Some(entry), _) => Reader::New(entry),
                (None, Some(chat)) => Reader::Here(chat),
                (None, None) => break,
            };
            let turns = &mut self.books.as_mut().unwrap().turns;
            turns.newcomer = here.is_none() || matches!(reader, Reader::Here(_));
            turns.due ^= chunks.is_empty();
            let stage = if self.model.tower().is_some() {
                let stage = self.see_first(&reader);
                // Admission already reserved pages. Keep the slot while the
                // gallery fills, just as for an inline tower's first part.
                if stage.is_some() && let Reader::New(entry) = &reader {
                    self.let_in(entry.clone());
                }
                stage
            } else {
                self.tower_turn(&reader, piece)
            };
            if let Some(stage) = stage {
                assert!(chunks.is_empty());
                self.reader_was_last = n > 0;
                self.writer_credit = 0;
                return Some(self.send(stage));
            }
            let (prompt, _) = self.read_rows(reader, piece, Rows(left));
            room -= prompt.scores.as_ref().map_or(0, |s| s.changes.len());
            left -= prompt.rows.0;
            // One reader with pictures can fill the entire tower scratch.
            let from = prompt.from.0 as usize;
            let picture = !prompt.pictures.is_empty() && (self.model.tower().is_some()
                || prompt.words[from..from + prompt.rows.0 as usize].iter().any(|w| talk::pictures::is_cell(*w)));
            chunks.push(Chunk::Read(prompt));
            if picture { break; }
        }
        if chunks.is_empty() && writers.is_empty() {
            assert!(self.store_busy() || self.waiting.is_empty() && self.running.is_empty(), "a chat fits alone but cannot enter");
            return None;
        }
        let mut rounds = Vec::new();
        if chunks.is_empty() || mixed {
            for w in writers {
                let mut copies_on = false;
                // A read can defer a group. Only score proposals that actually go out.
                if let Some(index) = self.books.as_mut().unwrap().copies.get_mut(&w.chat) {
                    copies_on = w.copy.is_some_and(|p| index.goes_on(p));
                    index.issue(w.copy, w.declined, w.rows);
                    if let Some(p) = w.copy {
                        let r = self.running.iter_mut().find(|r| r.chat.no == w.chat).unwrap();
                        let Doing::Writing { answer, next: Next::Ready { drafts }, .. } = &mut r.doing else { unreachable!() };
                        *drafts = Proposed::Here(p.drafts(Text(&r.chat.ask.question.prompt, answer)));
                    }
                }
                rounds.push(self.round(w.chat, piece, w.rows, copies_on));
            }
        }
        let plan = self.model.batching().unwrap();
        if !chunks.is_empty() && rounds.is_empty() && n > 0 {
            self.reader_was_last = true;
            self.writer_credit = self.model.writer_share_after().map_or(0, |after| {
                let read_rows: u32 = chunks.iter().map(|c| match c { Chunk::Read(p) => p.rows.0, _ => 0 }).sum();
                let max_left: u32 = chunks
                    .iter()
                    .map(|c| match c { Chunk::Read(p) => (p.words.len() as u32).saturating_sub(p.from.0 + p.rows.0), _ => 0 })
                    .max()
                    .unwrap_or(0);
                let pass = plan.read.last().expect("no read passes");
                let left_us = pass.cost.0 * u64::from(max_left) / u64::from(pass.rows.0);
                if left_us > after.0 {
                    let read_us = plan.read.iter().find(|p| p.rows.0 >= read_rows).unwrap_or(pass).cost.0;
                    read_us / 3
                } else {
                    0
                }
            });
        } else if chunks.is_empty() && !rounds.is_empty() {
            self.reader_was_last = false;
            if self.writer_credit > 0 {
                let spent = plan.round_time(rounds.len(), Rows(n)).0.max(1);
                self.writer_credit = self.writer_credit.saturating_sub(spent);
            }
        } else {
            self.reader_was_last = false;
            self.writer_credit = 0;
        }
        let order = if chunks.is_empty() {
            Order::Write { piece, rounds }
        } else {
            chunks.extend(rounds.into_iter().map(Chunk::Write));
            Order::Read { piece, chunks }
        };
        Some(self.send(order))
    }

    fn admit_first(&mut self) -> Option<Entry> {
        let first = self.waiting.first().map(|w| w.chat.no)?;
        if self.vain.enter == Some(first) {
            return None;
        }
        let entry = self.way_in();
        if entry.is_none() {
            self.vain.enter = Some(first);
        }
        entry
    }

    /// Keep the line in arrival order under pressure. An earlier prompt is
    /// the sole producer of any common page that has not yet been committed.
    fn way_in(&mut self) -> Option<Entry> {
        if self.books.as_ref().unwrap().loading() {
            return None;
        }
        let waiting = self.waiting.first()?;
        let chat = waiting.chat.no;
        let ask = &waiting.chat.ask;
        if self.running.iter().any(|r| r.chat.ask.alone) || ask.alone && !self.running.is_empty() {
            return None;
        }
        // Keep a free slot untouched while a running chat still awaits its first read to copy a fork or waypoint from it (e.g. across Order::See).
        let pinned = |i: usize| {
            self.running.iter().any(|r| {
                r.last == PieceNo(0)
                    && match r.start {
                        Start::Fork { from, .. } => usize::from(from.0) == i,
                        Start::Waypoint { bank, .. } => self.waypoints.owner(bank) == Some(SlotNo(i as u8)),
                        _ => false,
                    }
            })
        };
        let free = || self.slots.iter().enumerate().filter(|&(i, s)| s.is_free() && !pinned(i));
        let oldest_free = |skip: Option<SlotNo>| -> Option<SlotNo> {
            let key = |(_, s): &(usize, &Slot<M::Memory>)| match s.holds {
                Holds::Kept { since, .. } => since,
                _ => 0,
            };
            free()
                .filter(|&(i, _)| skip != Some(SlotNo(i as u8)))
                .min_by_key(key)
                .or_else(|| free().min_by_key(key))
                .map(|(i, _)| SlotNo(i as u8))
        };
        let default_slot = oldest_free(None)?;
        let mut slot = default_slot;
        let plan = self.model.batching().unwrap();
        let need = Need::of(ask, self).expect("admitted request changed");
        let books = self.books.as_mut().unwrap();
        let need = need.initial(Pos::of(ask.question.prompt.len()), books.ahead);
        let mut hit = books.find(&ask.question.prompt, need);
        let tree_hit_at = hit.at;
        let mut used_writer_hit = false;
        let outstanding = |r: &Running| {
            !r.writes() && shared(&r.chat.ask.question.prompt, &ask.question.prompt) / PAGE as usize > hit.common.0 as usize / PAGE as usize
        };
        if self.running.iter().any(outstanding) {
            return None;
        }
        let mut start = Start::Empty;
        if !ask.every_row {
            if self.model.needs_slot() {
                let best = free()
                    .filter_map(|(i, s)| {
                        let slot_only = plan.common == 0 && plan.window == Window::None;
                        let words = &ask.question.prompt;
                        // Limit the candidate to the page hit. A newer live state may be
                        // beyond it while an older saved prompt still has every page.
                        let prefix = if plan.window == Window::None && !slot_only {
                            &words[..words.len().min(hit.at.0 as usize + 1)]
                        } else { words };
                        let at = self.model.pick_up(&s.memory, s.record(), prefix)?;
                        let needs_last = self.model.replay_needs_last()
                            && matches!(at, Start::Slot { from_copy: true, .. })
                            && s.record().is_some_and(|r| r.prompt.len() == words.len())
                            && at.at().0 as usize + 1 == words.len();
                        let ok = if needs_last {
                            hit.common.0 as usize >= words.len()
                        } else {
                            at.at() == hit.at || plan.window == Window::None && at.at() < hit.at
                        };
                        (slot_only || ok).then_some((SlotNo(i as u8), at))
                    })
                    .max_by_key(|(_, s)| s.at());
                if let Some((no, s)) = best {
                    slot = no;
                    start = s;
                }
                if plan.window == Window::None && !plan.mixed {
                    for writer in self.running.iter().filter(|r| r.writes()) {
                        let from = writer.slot;
                        let memory = &self.slots[from.0 as usize].memory;
                        if let Some(at) = self.model.fork(memory, &writer.chat.ask.question.prompt, &ask.question.prompt)
                            && at > start.at()
                        {
                            if at > hit.at || (at.0 + 1 == ask.question.prompt.len() as u32 && hit.common <= at) {
                                hit = books.writer_hit(writer, &ask.question.prompt);
                                used_writer_hit = true;
                            }
                            if at <= hit.at {
                                start = Start::Fork { from, at };
                                slot = oldest_free(Some(from)).unwrap_or(default_slot);
                            }
                        }
                    }
                    if self.waypoints.is_enabled()
                        && let Some((bank, at, owner)) = self.waypoints.best(&ask.question.prompt, tree_hit_at)
                        && at > start.at()
                    {
                        if used_writer_hit {
                            hit = books.find(&ask.question.prompt, need);
                        }
                        start = Start::Waypoint { bank, at };
                        slot = oldest_free(Some(owner)).unwrap_or(default_slot);
                    }
                }
            } else if hit.at > Pos::ZERO {
                start = Start::Pages { at: hit.at };
            }
            if let Some(offer) = waiting.offer.as_ref().filter(|o| o.at > start.at()) {
                start = Start::Store { at: offer.at, entry: offer.entry, of: offer.of };
                slot = default_slot;
            }
        }
        // One text is fetched at a time, that of the head of the line. The next one waits for its turn, and is not read from its beginning.
        if !ask.every_row && books.can_fetch_beside(&self.running, &ask.question.prompt)
            && match self.vain.fetch {
                Some((first, lacks_room)) if first == chat => lacks_room,
                _ => books.fetch(&ask.question.prompt, need, plan, start.at()).is_some(),
            }
        {
            return None;
        }
        let admitted = books.admit(chat, need, &hit, start);
        if admitted && let Start::Waypoint { bank, .. } = start {
            self.waypoints.touch(bank);
        }
        admitted.then_some(Entry { chat, slot, start })
    }
}

#[cfg(test)]
mod round_prices {
    use super::*;

    #[test]
    fn the_extra_cost_of_a_chat_depends_on_the_rows() {
        let plan = Batching {
            common: 16, window: Window::None, drafts: vec![Rows(1); 2],
            read: vec![Pass::new(8, 10), Pass::new(16, 20)], write: vec![Pass::new(4, 10)],
            company: vec![], mixed: false, max_wait: Time(40),
        };
        let table = vec![[10, 11, 14, 16].map(Time).to_vec(), [11, 12, 18, 22].map(Time).to_vec()];
        let plan = plan.with_times(table).unwrap();
        assert_eq!(plan.round_time(1, Rows(2)), Time(11));
        assert_eq!(plan.round_time(2, Rows(2)), Time(12));
        assert_eq!(plan.round_time(1, Rows(4)), Time(16));
        assert_eq!(plan.round_time(2, Rows(4)), Time(22));
        assert_eq!(plan.beside_writer(2, 5), Rows(8)); // 40 - 22 leaves only 18.
        assert!(plan.clone().with_times(vec![vec![Time(8); 4]]).is_err());
        assert!(plan.with_times(vec![vec![Time(9); 4], vec![Time(8); 4]]).is_err());
    }

    #[test]
    fn a_read_pass_takes_what_lies_between_the_two_of_the_table() {
        let plan = Batching {
            common: 16, window: Window::None, drafts: vec![Rows(1); 2], read: vec![Pass::new(8, 10), Pass::new(16, 20), Pass::new(32, 60)],
            write: vec![Pass::new(4, 10)], company: vec![], mixed: false, max_wait: Time(40),
        };
        // up to the shortest every pass takes as long as that; 12 lies half way from 8 to 16, and 20 a quarter of the way from 16 to 32
        assert_eq!([3, 8, 12, 16, 20, 32].map(|rows| plan.read_time(Rows(rows)).0), [10, 10, 15, 20, 30, 60]);
        // Eight rows take 10: up to 16 it is twice that. Twelve take 15: up to 20. No pass has more than 32.
        for (rows, more) in [(8, 8), (12, 8), (31, 1)] {
            assert!(plan.may_grow(Rows(rows), Rows(more)) && !plan.may_grow(Rows(rows), Rows(more + 1)), "{rows} rows and {more} more");
        }
    }

    #[test]
    fn writer_share_grants_credit_above_threshold_and_stops_when_writers_leave() {
        #[derive(Clone)]
        struct Shared(Batching, Option<Time>);
        impl Model for Shared {
            type Memory = ();
            type Proposal = Drafts;
            fn batching(&self) -> Option<&Batching> { Some(&self.0) }
            fn writer_share_after(&self) -> Option<Time> { self.1 }
            fn sizes(&self) -> Sizes { self.0.sizes() }
            fn lag(&self) -> &[u8] { &[] }
            fn next_chunk(&self, reading: &Reading) -> Cut { self.0.next_chunk(reading) }
            fn unused(&self) {}
            fn begin(&self, (): &mut (), _: Start, _: Option<()>) {}
            fn ordered(&self, (): &mut (), _: Pos, _: &Arc<[Word]>) {}
            fn pick_up(&self, (): &(), _: Option<&Record>, _: &[Word]) -> Option<Start> { None }
            fn reach(&self) -> Rows { Rows(0) }
        }
        // Pass of 1,024 rows = 150 ms -> credit = 50 ms = 5 rounds of a 10 ms writer; 4,096 rows = 520 ms.
        let plan = Batching {
            common: 4096, window: Window::None, drafts: vec![Rows(0); 2],
            read: vec![Pass::new(1024, 150_000), Pass::new(4096, 520_000)],
            write: vec![Pass::new(2, 10_000)],
            company: vec![], mixed: false, max_wait: Time(200_000),
        };
        let ask = |seed: u32, len: usize, most: u32| Ask {
            question: Question { prompt: (0..len).map(|i| Word(seed + i as u32)).collect(), most: Rows(most), ends: Arc::from([]), draw: Draw::Greedy, more: None },
            alone: false, every_row: false,
        };
        // Without writer_share_after: 1 write round per read pass even on a 20,000-word prompt.
        let mut off = Desk::new(Shared(plan.clone(), None), Settings { slots: 2, longest: Pos(32_768), company_us: 0 });
        off.arrive(ask(1, 16, 100), Time(0)).unwrap();
        let o = off.next(Time(0)).unwrap();
        off.done(o.piece(), vec![Said { words: vec![Word(9)], logs: None, drafts: Drafts::default() }]);
        off.arrive(ask(1000, 20_000, 1), Time(0)).unwrap();
        let r1 = off.next(Time(0)).unwrap();
        assert!(matches!(r1, Order::Read { .. }));
        off.done(r1.piece(), vec![]);
        let w1 = off.next(Time(0)).unwrap();
        assert!(matches!(w1, Order::Write { .. }));
        off.done(w1.piece(), vec![Said { words: vec![Word(9)], logs: None, drafts: Drafts::default() }]);
        assert!(matches!(off.next(Time(0)).unwrap(), Order::Read { .. }));

        // With writer_share_after = 1 s: 5 write rounds after the first 1,024-row pass of 20,000 words,
        // and immediate switch back to full 4,096-row reads if the writer leaves mid-credit!
        let mut on = Desk::new(Shared(plan, Some(Time(1_000_000))), Settings { slots: 2, longest: Pos(32_768), company_us: 0 });
        let writer = on.arrive(ask(1, 16, 100), Time(0)).unwrap();
        let o = on.next(Time(0)).unwrap();
        on.done(o.piece(), vec![Said { words: vec![Word(9)], logs: None, drafts: Drafts::default() }]);
        on.arrive(ask(1000, 20_000, 1), Time(0)).unwrap();
        let r1 = on.next(Time(0)).unwrap();
        assert!(matches!(r1, Order::Read { .. }));
        on.done(r1.piece(), vec![]);
        for _ in 0..5 {
            let w = on.next(Time(0)).unwrap();
            assert!(matches!(w, Order::Write { .. }));
            on.done(w.piece(), vec![Said { words: vec![Word(9)], logs: None, drafts: Drafts::default() }]);
        }
        let r2 = on.next(Time(0)).unwrap();
        assert!(matches!(r2, Order::Read { .. }), "after 50 ms credit, reader must resume");
        on.done(r2.piece(), vec![]);
        // Writer leaves while credit is still non-zero -> reader immediately gets a full 4,096-row pass!
        on.leave(writer);
        on.tidy();
        let r3 = on.next(Time(0)).unwrap();
        let Order::Read { chunks, .. } = r3 else { panic!("expected full read after writer left") };
        let Chunk::Read(p) = &chunks[0] else { panic!("expected text chunk") };
        assert_eq!(p.rows, Rows(4096));
    }
}
