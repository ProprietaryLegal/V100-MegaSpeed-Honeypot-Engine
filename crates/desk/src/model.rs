// SPDX-License-Identifier: Apache-2.0
//! What only the model knows: how its prompts are cut, and what of a slot can be used again. The desk names no model.

use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Arc;

use crate::chat::{Ask, Record};
use crate::order::{Depth, Prompt, Save, Start};
use ::units::*;

/// The sizes the order of reading hangs on.
#[derive(Clone, Copy, Debug)]
pub struct Sizes {
    /// The most rows of one chunk.
    pub chunk: Rows,
    /// The end of a prompt: so many rows, in so many chunks.
    pub tail: Rows,
    pub tail_chunks: u32,
}

/// Where a chat stands in its prompt.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    pub began: Pos,
    pub at: Pos,
    pub end: Pos,
    /// Nothing may be skipped.
    pub every_row: bool,
    /// It began at 0 or at a saved place inside a read, so its rows are those of any other read of the same words.
    pub from_edge: bool,
}

impl Reading {
    pub fn new(ask: &Ask, start: Start, at: Pos) -> Self {
        let from_edge = matches!(start, Start::Empty | Start::Store { of: Save::Place, .. });
        Reading { began: start.at(), at, end: Pos::of(ask.question.prompt.len()), every_row: ask.every_row, from_edge }
    }
}

/// The next chunk of a prompt.
#[derive(Clone, Debug)]
pub struct Cut {
    pub rows: Rows,
    pub depth: Depth,
    /// How many parts of about 30 ms it has on each stage.
    pub parts: Vec<u8>,
    pub save: Option<Save>,
}

/// The first board has a tower that looks at pictures in orders of its own (`Order::See`), and a gallery for what it has seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tower {
    /// So many rows of pictures lie there. The oldest make room for the next.
    pub gallery: Rows,
    /// For a picture with so many rows the tower takes about as long as a part of a chunk, 30 ms.
    pub part: Rows,
}

/// Round timing table in microseconds for one hardware build, indexed by `[chats - 1][rows - 1]`
/// (`1..=4` chats, `1..=8` total rows; `0` means unsupported).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteTimes {
    /// Slowest-board busy time for the round (`max(X, Y, P)`).
    pub beat: [[u32; 8]; 4],
    /// End-to-end round-trip latency through all boards including host launch `put_x`.
    pub way: [[u32; 8]; 4],
    /// Slowest-board duration of one prompt part beside writers (`beside_parts`).
    pub part_us: u32,
}

impl WriteTimes {
    /// Slowest-board duration in microseconds for `chats` in `1..=4` and `rows` in `1..=8`.
    pub const fn us(&self, chats: usize, rows: usize) -> u32 {
        self.beat[chats - 1][rows - 1]
    }

    /// End-to-end round-trip latency (`way`, including `put_x`) in microseconds.
    pub const fn way_us(&self, chats: usize, rows: usize) -> u32 {
        self.way[chats - 1][rows - 1]
    }

    /// Slowest-board duration of one prompt part beside writers (us).
    pub const fn part_us(&self) -> u32 {
        self.part_us
    }
}

pub trait Model {
    /// What the cards hold of a slot besides its rows.
    type Memory: Clone + Debug + PartialEq + Eq + Hash;
    /// Drafts for words carried in orders, Rows for a count kept on the cards.
    type Proposal: Into<crate::Proposed>;

    /// None for the staged pipeline. A single stage may pack rows from many chats.
    fn batching(&self) -> Option<&crate::Batching> { None }
    /// When a prompt read beside active writers still has more than this much estimated reading
    /// time left, grant writers roughly a quarter of the card's time (`read_cost / 3` credit)
    /// between read passes. `None` keeps one write round per read pass.
    fn writer_share_after(&self) -> Option<Time> { None }
    /// Maximum total rows packed into one multi-chat writing round on a staged model (`1` keeps one writer per round).
    fn multi_write_rows(&self) -> usize { 1 }
    /// Round times for choosing chats and rows by expected words per line turn (`None` uses balanced water-filling).
    fn write_times(&self) -> Option<&WriteTimes> { None }
    /// Maximum rows in one single-chat copied writing round on a staged model (`6` by default; `8` on 12-card fast packs).
    fn copy_write_rows(&self) -> Rows { Rows(6) }
    /// Some families must also find their state in a slot before reusing known pages.
    fn needs_slot(&self) -> bool { false }
    /// Number of on-card waypoint banks shared across slots (`0` if the model keeps no waypoints).
    fn waypoints(&self) -> u8 { 0 }
    /// Whether an exact-prompt `Start::Slot { from_copy: true }` at `len - 1` replays without running layers,
    /// and therefore requires the last prompt row (`len`) to already be cached in `hit.common`.
    fn replay_needs_last(&self) -> bool { false }
    /// A writer's prompt snapshot can be copied while the writer keeps its live rows.
    fn fork(&self, _: &Self::Memory, _: &[Word], _: &[Word]) -> Option<Pos> { None }
    fn drafts(&self, chats: u8) -> Rows {
        self.batching().expect("draft table for a batched model").drafts[usize::from(chats) - 1]
    }

    fn sizes(&self) -> Sizes;
    /// For each stage but the last: in the how-manieth part after a chunk's end here it may begin on the next one.
    fn lag(&self) -> &[u8];
    /// The last stage can guess on behind words that nobody has checked yet (`Order::Guess`).
    fn guesses_on(&self) -> bool {
        false
    }
    /// The last stage answers for layers of the first one, so that a shared run (`Overlap`) can go piece by piece. Without it the first stage does a whole chunk of
    /// such a run at once.
    fn lends(&self) -> bool { false }
    /// None: a model of words alone, or one that sees a picture in the pass that reads its rows (`picture_cut.rs`).
    fn tower(&self) -> Option<Tower> { None }
    fn next_chunk(&self, reading: &Reading) -> Cut;
    /// A staged family can read consecutive text chunks as one prompt.
    /// Its parts must be issued singly, even when the reader is alone.
    fn group(&self, _: &Reading) -> Option<Cut> { None }
    /// One reader can give spare stages work until the group hands on.
    fn lone_group(&self, reading: &Reading) -> Option<Cut> { self.group(reading) }
    /// A group that borrowed the unused stage. Only this reader can
    /// enter behind it until the last part has returned what it used.
    fn reserves_stages(&self, _: &[u8]) -> bool { false }
    /// Whether this prompt's chunk is one of those.
    fn is_group(&self, _: &Prompt) -> bool { false }

    /// A slot nobody has used.
    fn unused(&self) -> Self::Memory;
    /// A chat begins in the slot. `saved`: what the slot held when the saved chat was stored (only with `Start::Store`).
    fn begin(&self, memory: &mut Self::Memory, start: Start, saved: Option<Self::Memory>);
    /// Rows up to `to` are ordered in the slot, by a chat with this prompt.
    fn ordered(&self, memory: &mut Self::Memory, to: Pos, prompt: &Arc<[Word]>);
    /// Where in this slot a chat with these words can go on. `record`: the chat that ended there.
    fn pick_up(&self, memory: &Self::Memory, record: Option<&Record>, words: &[Word]) -> Option<Start>;
    /// Same exact result as `pick_up`, using optional running block sums to exclude non-matching slots.
    fn pick_up_with_prefix<'a>(
        &self,
        memory: &Self::Memory,
        record: Option<&Record>,
        words: &[Word],
        _record_prefix: Option<&crate::prefix::Prefix>,
        _copy_prefix: Option<&crate::prefix::Prefix>,
        _query_prefix: &dyn Fn() -> Option<&'a crate::prefix::Prefix>,
    ) -> Option<Start> {
        self.pick_up(memory, record, words)
    }
    /// A chat can go on from one that has ended if it shares all its rows but the last so many.
    fn reach(&self) -> Rows;
}
