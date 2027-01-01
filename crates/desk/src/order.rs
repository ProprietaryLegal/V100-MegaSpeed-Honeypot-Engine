// SPDX-License-Identifier: Apache-2.0
//! Orders run in issue order. Within a pass, pack rows and return answers in vector order.

use ::units::*;
use std::sync::Arc;

pub use talk::{pictures, Draw, Log, Logs, More, Question};

/// For one asking row. Changes are unique and ordered by word.
#[derive(Clone, Debug, PartialEq)]
pub struct Scores {
    pub penalties: [f32; 3],
    pub changes: Vec<Change>,
    pub allowed: Option<Vec<u64>>,
    pub top: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    pub word: Word,
    pub bias: f32,
    pub prompt: bool,
    pub count: u32,
}

/// What a slot holds when a chat begins in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Start {
    /// Nothing of this chat: its rows are read from 0.
    Empty,
    /// The page tables suffice. There is no slot-local state to bring back.
    Pages { at: Pos },
    /// The rows before `at` are the chat's own. `from_copy`: first put back what was copied aside at the end of the slot's last prompt.
    Slot { at: Pos, from_copy: bool },
    /// Copy the immutable prompt boundary of a writer into this reader's slot.
    Fork { from: SlotNo, at: Pos },
    /// Copy a saved intermediate waypoint from waypoint bank `bank` into this slot.
    Waypoint { bank: u8, at: Pos },
    /// Bring the rows of a saved chat into the slot, up to `at`.
    Store { at: Pos, entry: EntryNo, of: Save },
}

impl Start {
    pub fn at(self) -> Pos {
        match self {
            Start::Empty => Pos::ZERO,
            Start::Slot { at, .. } | Start::Fork { at, .. } | Start::Waypoint { at, .. } | Start::Store { at, .. } | Start::Pages { at } => at,
        }
    }
}

/// How deep a chunk is read: rows far from a prompt's end need not pass every layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Depth {
    All,
    First { layers: u8 },
    /// All of them, and from this one on the chunk's rows see no row before the chunk.
    Alone { from: u8 },
}

/// What of a chat is saved for later.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Save {
    /// The end of a prompt.
    Prompt,
    /// A place inside a long read, where another chat with the same beginning can start.
    Place,
    /// Save an on-card waypoint into shared waypoint bank `0..waypoints`.
    Waypoint(u8),
}

/// Two independent physical address spaces. Empty for a slot-only model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Tables {
    pub common: Pages,
    pub window: Pages,
}

/// Append in logical page order. Clear the old table first on any new start.
/// Even when replaying rows for a window, never store into common layers below
/// `read_only`. A store restore must observe the same boundary.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Pages {
    /// Absolute row of add[0], a multiple of PAGE. A window may start after zero.
    pub first: Pos,
    pub add: Vec<PageNo>,
    pub read_only: Pos,
    /// Before reading, copy this many leading rows from the source into the
    /// private page at read_only / PAGE. The source stays pinned until done.
    pub fork: Option<(PageNo, Rows)>,
}

impl Default for Pages {
    fn default() -> Self {
        Self { first: Pos::ZERO, add: vec![], read_only: Pos::ZERO, fork: None }
    }
}

/// Where the gallery of the first board has the rows of a picture (`Model::tower`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shown {
    /// Of its first row in the prompt.
    pub at: Pos,
    pub rows: Rows,
    /// Of the same row in the gallery.
    pub place: u32,
}

/// Some rows of a prompt. Save any slot-local state on a prompt save.
#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    pub pictures: Arc<[pictures::Named]>,
    /// Every picture that some of these rows belong to, where the model has a tower. Otherwise none.
    pub shown: Vec<Shown>,
    /// The complete prompt. This pass reads words[from..from + rows].
    pub words: Arc<[Word]>,
    pub no: ChunkNo,
    pub chat: ChatNo,
    pub slot: SlotNo,
    /// With a chat's first chunk only: how the slot is made ready for it.
    pub start: Option<Start>,
    pub pages: Tables,
    pub from: Pos,
    pub rows: Rows,
    pub depth: Depth,
    /// The prompt ends here: the chat's first word is drawn behind it.
    pub last: Option<Draw>,
    pub scores: Option<Scores>,
    /// Save the slot once this chunk is through.
    pub save: Option<Save>,
}

/// One round of writing: the last word and the drafts behind it.
#[derive(Clone, Debug, PartialEq)]
pub struct Round {
    /// The last word and the proposed words. Empty only for on-card proposals.
    pub words: Vec<Word>,
    /// Empty for a chain. Otherwise row r > 0 follows row parents[r - 1].
    pub parents: Vec<u8>,
    pub no: RoundNo,
    pub chat: ChatNo,
    pub slot: SlotNo,
    pub from: Pos,
    pub rows: Rows,
    pub draw: Draw,
    /// Empty for ordinary questions, otherwise one per row.
    pub scores: Vec<Scores>,
    /// Append only. Rejected drafts keep their pages for the next round.
    pub pages: Tables,
    /// A prompt is read in parts between the rounds. The time from one round to the next is mostly theirs, so one more row costs little of it.
    pub beside_prompt: bool,
    /// The chat copies its own text and most likely goes on with it: what the cards would guess behind this round nobody would check. A family may leave its guesses out.
    pub copies_on: bool,
}

/// How likely a draft is taken, in parts of 65,535.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Chance {
    parts: u16,
    /// Whether the card's solo `worth` check kept this draft (`true` for every other family and legacy reports).
    kept: bool,
}

impl Chance {
    pub const SURE: Self = Self { parts: u16::MAX, kept: true };

    /// None for what is no part of one.
    pub fn of(part: f32) -> Option<Self> {
        Self::of_worth(part, true)
    }

    /// None for what is no part of one. `kept` records whether the card's solo `worth` kept this draft.
    pub fn of_worth(part: f32, kept: bool) -> Option<Self> {
        (0.0..=1.0).contains(&part).then(|| Self { parts: (part * f32::from(u16::MAX)).round() as u16, kept })
    }

    pub(crate) fn parts(self) -> u64 {
        self.parts.into()
    }

    pub(crate) fn is_kept(self) -> bool {
        self.kept
    }
}

/// A tree in parent-first order. Its root is the last word returned in Said.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Drafts {
    pub words: Vec<Word>,
    /// Empty for a chain. Otherwise one parent per draft, counting the root as row zero.
    pub parents: Vec<u8>,
    /// Of each draft the chance that it is taken with all its ancestors, the surest first. Empty: the family does not say. Then the desk goes by what became of the
    /// chat's last guesses, or checks every one where rounds have no measured price.
    pub chances: Vec<Chance>,
}

impl Drafts {
    /// Leading drafts kept by the card's solo `worth` check (all drafts when no `worth` split was marked).
    pub(crate) fn solo_count(&self) -> usize {
        if self.chances.is_empty() {
            self.words.len()
        } else {
            self.chances.iter().take_while(|c| c.is_kept()).count()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Proposed {
    OnCards(Rows),
    Here(Drafts),
}

impl From<Rows> for Proposed {
    fn from(count: Rows) -> Self { Self::OnCards(count) }
}

impl From<Drafts> for Proposed {
    fn from(d: Drafts) -> Self {
        assert!(d.parents.is_empty() || d.parents.len() == d.words.len(), "one parent per draft");
        assert!(d.parents.iter().enumerate().all(|(i, &p)| usize::from(p) <= i), "a draft precedes its parent");
        assert!(d.chances.is_empty() || d.chances.len() == d.words.len(), "one chance per draft");
        assert!(d.chances.is_sorted_by(|a, b| a >= b), "a draft surer than the one before it");
        Self::Here(d)
    }
}

impl Proposed {
    pub(crate) fn count(&self) -> Rows {
        match self {
            Self::Here(d) => Rows(u32::try_from(d.words.len()).expect("too many drafts")),
            Self::OnCards(n) => *n,
        }
    }

    /// Leading drafts kept for a solo round (honoring the card's solo `worth` count when reported).
    pub(crate) fn solo_count(&self) -> Rows {
        match self {
            Self::Here(d) => Rows(u32::try_from(d.solo_count()).expect("too many drafts")),
            Self::OnCards(n) => *n,
        }
    }
}

/// One chat in a read pass. Only models that allow mixing get writers here.
#[derive(Clone, Debug, PartialEq)]
pub enum Chunk {
    Read(Prompt),
    Write(Round),
}

impl Chunk {
    pub fn chat(&self) -> ChatNo {
        match self {
            Self::Read(p) => p.chat,
            Self::Write(r) => r.chat,
        }
    }

    pub fn rows(&self) -> Rows {
        match self {
            Self::Read(p) => p.rows,
            Self::Write(r) => r.rows,
        }
    }
}

/// Parts `first..end` of the `of` parts a chunk has on one stage.
#[derive(Clone, Debug, PartialEq)]
pub struct Work {
    pub chunk: Prompt,
    pub first: u8,
    pub end: u8,
    pub of: u8,
    /// True when this stage-1 layer-20 handoff arrived over the two-board assist shuttle (tag 20)
    /// rather than ordinary `links_stage`.
    pub assisted: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Order {
    Write { piece: PieceNo, rounds: Vec<Round> },
    Read { piece: PieceNo, chunks: Vec<Chunk> },
    /// Every stage goes on with its own chunk (one entry a stage). `out`: the chunk that leaves the last stage; `told_by`: the stage that says "done".
    Part { piece: PieceNo, work: Vec<Option<Work>>, out: Option<ChunkNo>, told_by: StageNo },
    /// The last stage guesses on while the stages before it are at a round whose guesses nobody has checked yet. `words`: that round's, the first at `from`. The answer
    /// is no word of the chat, only what may follow them.
    Guess { piece: PieceNo, chat: ChatNo, slot: SlotNo, from: Pos, words: [Word; 6], draw: Draw },
    /// The tower on the first board looks at a picture: part `part` of the `of` that it takes, about 30 ms each. With the last one the picture's rows lie in the gallery from `place` on.
    /// Nobody gets an answer by it, and the other boards have nothing to do.
    See { piece: PieceNo, picture: pictures::Named, place: u32, part: u8, of: u8 },
}

impl Order {
    /// Return one Said per listed chat, even if the client left in the meantime.
    pub fn answers(&self) -> Vec<ChatNo> {
        match self {
            Self::Guess { chat, .. } => vec![*chat],
            Self::See { .. } => vec![],
            Self::Write { rounds, .. } => rounds.iter().map(|r| r.chat).collect(),
            Self::Read { chunks, .. } => chunks.iter().filter_map(|c| match c {
                Chunk::Read(p) => p.last.map(|_| p.chat),
                Chunk::Write(r) => Some(r.chat),
            }).collect(),
            Self::Part { work, out, .. } => work.iter().flatten()
                .filter(|w| Some(w.chunk.no) == *out && w.chunk.last.is_some()).map(|w| w.chunk.chat).collect(),
        }
    }

    pub fn piece(&self) -> PieceNo {
        match self {
            Order::Write { piece, .. } | Order::Read { piece, .. } | Order::Part { piece, .. } | Order::Guess { piece, .. } | Order::See { piece, .. } => *piece,
        }
    }

    /// A pass over a prompt, whole or in parts, or over a picture of one.
    pub fn reads(&self) -> bool {
        matches!(self, Self::Read { .. } | Self::Part { .. } | Self::See { .. })
    }

    /// The last board alone guesses on, and the first alone has a tower. The others are through with such an order before it begins.
    pub fn passes_by(&self, card: usize, cards: usize) -> bool {
        match self {
            Self::Guess { .. } => card + 4 < cards,
            Self::See { .. } => card >= 4,
            Self::Write { .. } | Self::Read { .. } | Self::Part { .. } => false,
        }
    }

    /// Of so many cards the one that says what came of it. Only the last stage works at a guess, and the first one is still at the round before it: that would tell it late.
    pub fn teller(&self, cards: usize) -> usize {
        if matches!(self, Self::Guess { .. }) { cards - 4 } else { 0 }
    }

    /// No stage has more than one part to do in it, about 30 ms of work (`Cut::parts`). A round may stand in line right behind such an order: its cards wait for one
    /// another, and not for ever.
    pub fn is_short(&self) -> bool {
        let parts = |work: &[Option<Work>]| work.iter().flatten().map(|w| u32::from(w.end - w.first)).sum::<u32>();
        match self {
            Self::Write { .. } | Self::Guess { .. } | Self::See { .. } => true,
            Self::Read { .. } => false,
            Self::Part { work, .. } => {
                // A staged packet holds at most 4,092 rows. Even one
                // part can hand over several packets before a writer.
                if work.len() == 2 && work.iter().flatten().any(|w| w.chunk.rows.0 > 4092) {
                    return false;
                }
                let (first, behind) = work.split_at(if work.len() == 5 || work.len() == 4 { 3 } else { 1 });
                parts(first) <= 1 && behind.chunks(1).all(|one| parts(one) <= 1)
            }
        }
    }
}

/// Three successive chunks on the first stage, each in another third of its layers, and one on each stage behind it. Entries are indexed by age, youngest first. The
/// last stage answers the questions that the first one's layers ask, and it alone can release a chunk. An order has a whole turn of the first stage or, while somebody
/// writes, one piece of it. A chunk that is there and has nothing to do in this order has an empty range on the first stage, and is not named on the others.
pub struct Overlap<'a>(pub &'a [Option<Work>; 5]);

impl<'a> Overlap<'a> {
    /// So many pieces a chunk's fourteen layers on the first stage have. Piece 0 is the first layer, and piece 1 the table rows before the second one with that layer's question.
    /// Piece k up to 13 takes the answer for layer k - 1, does the rest of that layer, and asks for layer k. Piece 14 is the rest of the last layer, and piece 15 the table
    /// rows behind it and the way to the next stage. MEASURED with fourteen, twelve V100s, 2026-12-29: 0 with 1 took 36.5 ms and 14 with 15 33.1 where the others took 14.5,
    /// and a writer had one round behind each.
    pub const PIECES: u8 = 16;
    pub const PARTS: [(u8, u8, u8); 5] = [(0, 5, Self::PIECES), (5, 10, Self::PIECES), (10, Self::PIECES, Self::PIECES), (0, 7, 7), (0, 1, 1)];
    /// A whole turn of the first stage: which age, and which of its pieces. The middle chunk goes first to leave time for the previous answer.
    pub const TURN: [(usize, u8); 16] = [
        (1, 5), (2, 10), (0, 0), (0, 1), (1, 6), (2, 11), (0, 2), (1, 7), (2, 12), (0, 3), (1, 8), (2, 13), (0, 4), (1, 9), (2, 14), (2, 15),
    ];

    /// Does this piece end with a question to the last stage?
    pub fn asks(piece: u8) -> bool {
        (1..=13).contains(&piece)
    }

    pub fn of(order: &'a Order) -> Option<Self> {
        let Order::Part { work, .. } = order else { return None };
        work.as_slice().try_into().ok().map(Self)
    }

    /// A shared run begins with this order: the last stage knows nothing yet of the rows before it.
    pub fn opens(&self) -> bool {
        let [youngest, older, oldest, ..] = self.0;
        youngest.as_ref().is_some_and(|w| w.first == 0 && w.end > 0) && older.is_none() && oldest.is_none()
    }

    /// What the first stage does in this order.
    pub fn turns(&self) -> impl Iterator<Item = (&'a Prompt, u8)> {
        let work = self.0;
        Self::TURN.into_iter().filter_map(move |(age, piece)| {
            let w = work[age].as_ref()?;
            (w.first..w.end).contains(&piece).then_some((&w.chunk, piece))
        })
    }

    /// The pieces whose questions the last stage answers in this order. At the end of a turn none is open. Until then it is one piece behind: a question comes only at
    /// the end of its piece, and a writer's round behind it would wait until it is answered. The question before it lies there already. The first stage takes an answer
    /// up three or four pieces after it has asked, so there is time.
    pub fn replies(&self) -> impl Iterator<Item = (&'a Prompt, u8)> {
        let there = || {
            let work = self.0;
            Self::TURN.into_iter().filter_map(move |(age, piece)| work[age].as_ref().map(|w| (w, piece)))
        };
        let mut now = there().enumerate().filter(|(_, (w, piece))| (w.first..w.end).contains(piece)).map(|(place, _)| place);
        let first = now.next();
        let last = now.last().or(first);
        let (from, to) = match (first, last) {
            (Some(first), Some(last)) => (first.saturating_sub(1), if last + 1 == there().count() { last + 1 } else { last }),
            _ => (0, 0),
        };
        there().skip(from).take(to - from).filter(|&(_, piece)| Self::asks(piece)).map(|(w, piece)| (&w.chunk, piece))
    }
}
