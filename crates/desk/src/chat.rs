// SPDX-License-Identifier: Apache-2.0
//! A chat's life and a slot's. What is true only in one state stands only there.
//!
//! ```text
//! chat   Waiting --a slot--> Running: Reading --last chunk ordered--> FirstWord --word--> Writing: Ready <--> UnderWay
//!        and out from everywhere: gone at once, or Leaving while one of its chunks is still in the lanes
//! slot   Free or Kept --a chat comes in--> Chat --it ends--> Kept (it was read to its prompt's end) or Free
//! ```
//!
//! Bringing saved rows into a slot is no state of its own: they come back in front of the chat's first chunk, in the same order (`Start::Store`).

use std::cell::OnceCell;
use std::sync::Arc;
use std::collections::BTreeMap;
use crate::order::{Chance, Change, Drafts, Proposed, Scores};

use crate::model::Reading;
use crate::order::{Question, Save, Start};
use ::units::*;

/// What somebody asks for.
#[derive(Clone, Debug, PartialEq)]
pub struct Ask {
    pub question: Question,
    /// Structured output: such a chat has the cards to itself.
    pub alone: bool,
    /// The prompt's probabilities are wanted too: every row is read, and through all layers.
    pub every_row: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NoPrompt,
    NoAnswerWanted,
    /// Prompt and first word do not fit.
    TooLong { longest: Pos },
    Pages { pool: crate::Pool, needed: u32, available: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    EndWord(Word),
    Length,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(test, derive(Hash))]
pub struct Chat {
    pub no: ChatNo,
    pub came: Time,
    pub ask: Ask,
    // On readmission the prompt includes the previous answer. Keep the
    // cursor and the original distinction between prompt and output.
    pub history: Option<Box<History>>,
    pub luck: crate::copies::Luck,
}

/// What the store can give a chat that waits: rows up to `at`. `memory`: what else the slot held when they were saved.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Offer<Memory> {
    pub entry: EntryNo,
    pub at: Pos,
    pub of: Save,
    pub memory: Memory,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(test, derive(Hash))]
pub struct Waiting<Memory> {
    pub chat: Chat,
    pub offer: Option<Offer<Memory>>,
    pub to_read: ToRead,
    pub(crate) verified: crate::prefix::Verified,
    pub(crate) lazy_prefix: crate::prefix::LazyPrefix,
}

/// So much of a waiting chat's prompt is not here. Whoever asks first counts it, and that is long work for a long prompt: a desk with pages that serves alone is never asked.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToRead(pub OnceCell<Rows>);

#[cfg(test)]
impl std::hash::Hash for ToRead {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.get().hash(state);
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(test, derive(Hash))]
pub struct Running {
    pub chat: Chat,
    pub slot: SlotNo,
    pub start: Start,
    /// Rows up to here are ordered.
    pub done: Pos,
    /// Its last order. Among writers the one whose last order is oldest goes next, and in a pipeline also among readers; in one stage see `Batching::due`.
    pub last: PieceNo,
    pub doing: Doing,
    pub(crate) prefix: crate::prefix::Prefix,
    /// Writing rounds of others launched while this writer was ready (only tracked when `multi_write_rows() > 1`).
    pub(crate) waited_rounds: u8,
    /// Cumulative writing rows and completed rounds for fairness rotation (only tracked when `multi_write_rows() > 1`).
    pub(crate) rows_given: u32,
    pub(crate) rounds_given: u32,
    /// Last known draft marginal chances (u16 parts), solo row count, and max row count for line-level pricing
    /// (only updated when `multi_write_rows() > 1` so single-chat models and `walk` state hashing stay unchanged).
    pub(crate) last_marg: [u16; 5],
    pub(crate) last_solo: u8,
    pub(crate) last_max: u8,
    /// Earliest contiguous position currently valid in this slot's drafter ring (only tracked when waypoints are enabled).
    pub(crate) ring_from: Pos,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Doing {
    /// Rows of the prompt are left to order.
    Reading,
    /// The whole prompt is ordered, the first word is awaited.
    FirstWord,
    Writing { answer: Vec<Word>, round: RoundNo, next: Next },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Next {
    /// The next round can go: the last word and so many drafts.
    Ready { drafts: crate::Proposed },
    /// A round of so many rows is under way.
    UnderWay { rows: Rows },
}

impl Running {
    pub fn end(&self) -> Pos {
        Pos::of(self.chat.ask.question.prompt.len())
    }

    pub fn reads(&self) -> bool {
        self.doing == Doing::Reading
    }

    pub fn writes(&self) -> bool {
        matches!(self.doing, Doing::Writing { .. })
    }

    pub fn can_write(&self) -> bool {
        matches!(self.doing, Doing::Writing { next: Next::Ready { .. }, .. })
    }

    /// How sure the drafts are that a round of so many rows would check.
    pub fn chances(&self, rows: Rows) -> Vec<Chance> {
        let Doing::Writing { next: Next::Ready { drafts: crate::Proposed::Here(d) }, .. } = &self.doing else { panic!("no drafts to choose from: {:?}", self.doing) };
        assert_eq!(d.chances.len(), d.words.len(), "a family that times its rounds says how sure each draft is");
        d.chances[..rows.0 as usize - 1].to_vec()
    }

    /// It came in, and nothing of it has been ordered yet.
    pub fn is_new(&self) -> bool {
        self.last == PieceNo(0)
    }

    /// Rows of the prompt still to order.
    pub fn left(&self) -> Rows {
        Rows(self.end().0.saturating_sub(self.done.0))
    }

    /// Rows it had to read when it came in.
    pub fn whole(&self) -> Rows {
        self.end().since(self.start.at())
    }

    pub fn reading(&self) -> Reading {
        Reading::new(&self.chat.ask, self.start, self.done)
    }
}

/// Only committed words advance this cursor. The start on Question is immutable.
#[derive(Clone, Debug, PartialEq)]
pub struct History {
    form: Option<talk::Form>,
    counts: BTreeMap<Word, Change>,
    count_output: bool,
}

// The walk fixes all sampling settings. History is determined by prompt and answer.
#[cfg(test)]
impl std::hash::Hash for History {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) { self.counts.len().hash(h) }
}

impl Chat {
    /// Before admission a prompt may repeat words or share them with the bias.
    /// Count both until we have its exact set. One row fits even at this bound.
    pub fn changes(&self) -> usize {
        let q = &self.ask.question;
        if let Some(h) = &self.history { return h.counts.len() }
        q.more.as_ref().map_or(0, |m| {
            let prompt = if m.penalties()[2] == 1. { 0 } else { q.prompt.len() };
            (prompt + m.bias().len()).min(crate::Batching::CHANGES)
        })
    }
}

impl History {
    /// A child can add at most one new word per ancestor in its branch.
    pub fn draft_cost(&self, depth: u32) -> usize {
        self.counts.len() + if self.count_output { depth as usize } else { 0 }
    }

    pub fn start(q: &Question) -> Option<Box<Self>> {
        let more = q.more.as_ref().filter(|m| m.changes_scores())?;
        let mut history = Box::new(Self {
            form: more.form().cloned(), counts: BTreeMap::new(),
            count_output: more.penalties() != [0., 0., 1.],
        });
        if more.penalties()[2] != 1. {
            for &w in q.prompt.iter() {
                if !talk::pictures::is_cell(w) { history.entry(w).prompt = true; }
            }
        }
        for &(word, bias) in more.bias() {
            history.entry(word).bias = bias;
        }
        Some(history)
    }

    fn entry(&mut self, word: Word) -> &mut Change {
        self.counts.entry(word).or_insert(Change { word, bias: 0., prompt: false, count: 0 })
    }

    pub fn accept(&mut self, q: &Question, words: &[Word]) {
        for &word in words {
            if let Some(state) = &self.form {
                if q.ends.contains(&word) {
                    assert!(state.can_end(), "end outside the answer form");
                } else {
                    self.form = Some(state.take(word).expect("word outside the answer form"));
                }
            }
            if self.count_output {
                self.entry(word).count += 1;
            }
        }
    }

    pub fn scores(&self, q: &Question) -> Scores {
        let more = q.more.as_ref().unwrap();
        Scores {
            penalties: more.penalties(),
            changes: self.counts.values().copied().collect(),
            allowed: self.form.as_ref().and_then(|s| s.mask(&q.ends)),
            top: more.top(),
        }
    }

    pub fn rows(&self, q: &Question, words: &[Word], parents: &[u8]) -> Vec<Scores> {
        // The root was already accepted. Each child starts at its own parent.
        let mut rows = vec![self.scores(q)];
        let mut states = vec![self.form.clone()];
        for (i, &word) in words.iter().skip(1).enumerate() {
            let parent = parents.get(i).map_or(i, |&p| usize::from(p));
            let mut row = rows[parent].clone();
            if self.count_output {
                match row.changes.binary_search_by_key(&word, |c| c.word) {
                    Ok(at) => row.changes[at].count += 1,
                    Err(at) => row.changes.insert(at, Change { word, bias: 0., prompt: false, count: 1 }),
                }
            }
            let next = states[parent].as_ref().map(|s| s.take(word).expect("unpruned draft"));
            row.allowed = next.as_ref().and_then(|s| s.mask(&q.ends));
            states.push(next);
            rows.push(row);
        }
        rows
    }

    pub fn prune(&self, q: &Question, drafts: Proposed, limit: usize) -> Proposed {
        // A count alone cannot tell us an ancestor's spelling or its frequency.
        let d = match drafts {
            Proposed::Here(d) => d,
            Proposed::OnCards(_) if self.count_output || self.form.is_some() => Drafts::default(),
            other => return other,
        };
        let Some(root) = &self.form else { return Proposed::Here(d) };
        let told = d.chances.len() == d.words.len();
        let solo = d.solo_count();
        let mut accepted = Drafts::default();
        let mut kept = vec![Some(0usize)];
        let mut states = vec![root.clone()];
        // Of each state how sure it is. A forced word is as sure as its parent, but keeps its place in the order.
        let mut sure = vec![Chance::SURE];
        for (i, &proposal) in d.words.iter().take(solo).enumerate() {
            let parent = d.parents.get(i).map_or(i, |&p| usize::from(p));
            kept.push(None);
            let Some(p) = kept[parent] else { continue };
            let state = &states[p];
            // Forced bytes may have several tokenizations. Only a singleton
            // word mask proves that this particular draft is certain.
            let only = state.mask(&q.ends).as_deref().and_then(forced);
            let word = only.unwrap_or(proposal);
            if q.ends.contains(&word) { continue }
            if let Some(next) = state.take(word) {
                let old = accepted.words.iter().zip(&accepted.parents).position(|(&w, &k)| w == word && usize::from(k) == p);
                let row = old.map_or_else(|| {
                    accepted.words.push(word);
                    accepted.parents.push(u8::try_from(p).expect("parent fits in the draft tree"));
                    states.push(next);
                    let chance = if only.is_some() || !told { sure[p] } else { d.chances[i] };
                    sure.push(chance.min(sure[sure.len() - 1]));
                    states.len() - 1
                }, |j| j + 1);
                kept[i + 1] = Some(row);
            }
        }
        // Fill unused chain positions even when the drafter offered nothing.
        // A forced end is drawn behind the last row, never fed back as input.
        // Only a chain can cross the eight-row family mask.
        let chain = accepted.parents.iter().enumerate().all(|(i, &p)| usize::from(p) == i);
        let limit = if chain { limit } else { limit.min(7) };
        while accepted.words.len() < limit {
            let state = states.last().unwrap();
            let Some(word) = state.mask(&q.ends).as_deref().and_then(forced) else { break };
            if q.ends.contains(&word) { break }
            let next = state.take(word).expect("singleton mask admits its word");
            accepted.parents.push(u8::try_from(states.len() - 1).expect("draft parent fits"));
            accepted.words.push(word);
            states.push(next);
            sure.push(sure[sure.len() - 1]);
        }
        if chain {
            accepted.parents.clear();
        }
        if told {
            accepted.chances = sure.split_off(1);
        }
        Proposed::Here(accepted)
    }
}

fn forced(bits: &[u64]) -> Option<Word> {
    let mut set = bits.iter().enumerate().filter(|&(_, &b)| b != 0);
    let (i, &b) = set.next()?;
    (b.is_power_of_two() && set.next().is_none()).then(|| Word(i as u32 * 64 + b.trailing_zeros()))
}

/// What a chat that ended has left in its slot.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Record {
    pub prompt: Arc<[Word]>,
    pub pictures: crate::pictures::Held,
    pub answer: Vec<Word>,
    /// Rows up to here were computed; refused drafts may lie behind the last word.
    pub done: Pos,
}

impl Record {
    pub fn of(chat: Running) -> Self {
        let answer = if let Doing::Writing { answer, .. } = chat.doing { answer } else { vec![] };
        let mut pictures = crate::pictures::Held::default();
        if let Some(more) = &chat.chat.ask.question.more {
            for p in more.pictures.iter() {
                pictures.insert(p.as_ref().clone());
            }
        }
        Record { prompt: chat.chat.ask.question.prompt, pictures, answer, done: chat.done }
    }

    /// How many of the first `words` are this chat's too.
    pub fn shared(&self, words: &[Word]) -> Pos {
        let prompt = shared(&self.prompt, words);
        let answer = if prompt == self.prompt.len() { shared(&self.answer, &words[prompt..]) } else { 0 };
        Pos::of(prompt + answer)
    }
}

/// How many words two texts have in common at their beginning.
pub fn shared(a: &[Word], b: &[Word]) -> usize {
    // whole blocks first: comparing slices is many times quicker than word by word
    let same = a.as_chunks::<256>().0.iter().zip(b.as_chunks::<256>().0).take_while(|(x, y)| x == y).count() * 256;
    let same = same + a[same..].as_chunks::<16>().0.iter().zip(b[same..].as_chunks::<16>().0).take_while(|(x, y)| x == y).count() * 16;
    same + a[same..].iter().zip(&b[same..]).take_while(|(x, y)| x == y).count()
}

/// A chat that has gone while one of its chunks is still in the lanes: until that is through, the slot stays with it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Leaving {
    pub chat: ChatNo,
    pub slot: SlotNo,
    pub record: Record,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Slot<Memory> {
    /// What the cards hold of the slot besides its rows; the model reads and writes it.
    pub memory: Memory,
    pub holds: Holds,
    /// Picture numbers kept by a slot's saved prompt snapshot (e.g. `DeepSeekV41::Memory`).
    pub(crate) copied: Option<(Pos, crate::pictures::Held)>,
    pub(crate) cache: crate::prefix::SlotCache,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Holds {
    Free,
    Chat(ChatNo),
    /// The rows of a chat that ended. `since`: slots given back earlier have a smaller number.
    Kept { record: Record, since: u64 },
}

impl<Memory> Slot<Memory> {
    pub fn is_free(&self) -> bool {
        !matches!(self.holds, Holds::Chat(_))
    }

    pub fn record(&self) -> Option<&Record> {
        if let Holds::Kept { record, .. } = &self.holds { Some(record) } else { None }
    }
}

#[cfg(test)]
mod scores {
    use super::*;
    #[test]
    fn resumed_outputs_still_count_as_outputs() {
        use crate::{Batching, Chunk, Desk, Order, Pass, Said, Settings, Window};
        let model = Batching {
            company: vec![],
            common: 8, window: Window::None, mixed: false,
            read: vec![Pass::new(32, 4)], write: vec![Pass::new(8, 4)],
            max_wait: Time(20), drafts: vec![Rows(0); 2],
        };
        let mut desk = Desk::new(model, Settings { slots: 2, longest: Pos(128), company_us: 0 });
        let ask = |first, more| Ask {
            question: Question { prompt: [Word(first)].into(), most: Rows(4), ends: [].into(), draw: talk::Draw::Greedy, more },
            alone: false, every_row: false,
        };
        let a = desk.arrive(ask(1, None), Time(0)).unwrap();
        let more = talk::More::new([1., 0.5, 1.2], vec![], 10, None, None).unwrap();
        let b = desk.arrive(ask(2, more), Time(0)).unwrap();
        let order = desk.next(Time(0)).unwrap();
        let say = || Said { words: vec![Word(7)], logs: None, drafts: Drafts::default() };
        desk.done(order.piece(), vec![say(), say()]);
        desk.put_back_newest();
        assert!(desk.leave(a));
        let Some(Order::Read { chunks, .. }) = desk.next(Time(0)) else { panic!("expected readmission") };
        let Chunk::Read(prompt) = &chunks[0] else { panic!("expected prompt") };
        assert_eq!(prompt.chat, b);
        let changes = &prompt.scores.as_ref().unwrap().changes;
        assert_eq!(changes[1], Change { word: Word(7), prompt: false, count: 1, bias: 0. });
    }

    #[test]
    fn branches_only_count_ancestors() {
        let more = talk::More::new([0.2, 0.5, 1.2], vec![(Word(4), -10.)], 10, None, Some(3)).unwrap();
        let q = Question { prompt: [Word(1), Word(1)].into(), most: Rows(8), ends: [].into(), draw: talk::Draw::Greedy, more };
        let mut h = History::start(&q).unwrap();
        assert_eq!(h.scores(&q).changes.len(), 2);
        h.accept(&q, &[Word(2)]);
        let rows = h.rows(&q, &[Word(2), Word(2), Word(3), Word(4)], &[0, 0, 2]);
        let counts = |i: usize| rows[i].changes.iter().map(|c| (c.word.0, c.count)).collect::<Vec<_>>();
        assert_eq!(counts(1), [(1,0), (2,2), (4,0)]);
        assert_eq!(counts(3), [(1,0), (2,1), (3,1), (4,1)]);
        assert!(rows[3].changes[0].prompt);
        assert_eq!(rows[3].changes[3].bias, -10.);
        assert_eq!(h.scores(&q), rows[0]);
        assert_eq!(forced(&[0, 4]), Some(Word(66)));
        assert_eq!(forced(&[1, 4]), None);
    }
}
