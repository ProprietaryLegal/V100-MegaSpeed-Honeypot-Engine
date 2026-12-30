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

pub trait Model {
    /// What the cards hold of a slot besides its rows.
    type Memory: Clone + Debug + PartialEq + Eq + Hash;
    /// Drafts for words carried in orders, Rows for a count kept on the cards.
    type Proposal: Into<crate::Proposed>;

    /// None for the staged pipeline. A single stage may pack rows from many chats.
    fn batching(&self) -> Option<&crate::Batching> { None }
    /// Some families must also find their state in a slot before reusing known pages.
    fn needs_slot(&self) -> bool { false }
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
    /// A chat can go on from one that has ended if it shares all its rows but the last so many.
    fn reach(&self) -> Rows;
}
