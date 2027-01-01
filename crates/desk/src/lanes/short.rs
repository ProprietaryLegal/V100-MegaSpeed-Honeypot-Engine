// SPDX-License-Identifier: Apache-2.0
//! Short questions on three boards. In parts, with everybody's rounds between them, a question of a thousand words takes twice as long as it does by itself, and all that time the others write
//! at half their speed. Read at once it holds them up for a quarter of a second, a single time, and everybody is done sooner.
use crate::chat::Running;
use crate::desk::{Desk, Kind};
use crate::model::Model;
use crate::policy::{Reader, Turn, oldest};
use ::units::*;

/// A question with fewer rows to read than this is short.
const SHORT: Rows = Rows(2048);
/// One short question may follow another as long as every writer has seen fewer orders than this go by since its own last one. That is four questions of a thousand words.
const GONE_BY: u64 = 5;

impl<M: Model> Desk<M> {
    /// What goes next when a short question is to be read and nothing is in the lanes. Its chunks go whole, one behind the other. Before the first of them every writer has the round
    /// that it is owed, unless a chunk is still on its way through the boards: then the questions go in a row. While a picture of the question is still to be looked at it is not its turn:
    /// that goes in parts, with everybody's rounds between them.
    pub(super) fn read_short(&self) -> Option<Turn> {
        let reader = self.next_read().filter(|reader| self.rows_of(reader) < SHORT && self.unseen(reader).is_none())?;
        let in_a_row = self.flight.last().is_some_and(|f| f.kind == Kind::Chunk);
        let due = |r: &&Running| r.can_write() && self.owed.contains(&r.chat.no) && !(in_a_row && self.given.pieces - r.last.0 < GONE_BY);
        if matches!(reader, Reader::New(_)) {
            if let Some(chat) = oldest(self.running.iter().filter(due)) {
                return Some(Turn::Round(chat));
            }
            // Nobody comes in ahead of what a chat that has gone, or a void round, still has under way.
            let here = |chat: &ChatNo| self.running.iter().any(|r| r.chat.no == *chat);
            if !self.flight.iter().all(|f| f.answers.iter().all(here)) {
                return Some(Turn::Wait);
            }
        }
        // Three banks lie between two boards.
        let passes = self.flight.iter().filter(|f| f.kind == Kind::Chunk || f.is_part()).count();
        Some(if passes < self.stages() { Turn::Whole(reader) } else { Turn::Wait })
    }

    /// All the rows that a reader has to read, those it has behind it too.
    pub(super) fn rows_of(&self, reader: &Reader) -> Rows {
        match reader {
            Reader::Here(chat) => self.running.iter().find(|r| r.chat.no == *chat).expect("a reader is here").whole(),
            Reader::New(entry) => {
                let waiting = self.waiting.iter().find(|w| w.chat.no == entry.chat).expect("who comes in waits");
                Pos::of(waiting.chat.ask.question.prompt.len()).since(entry.start.at())
            }
        }
    }
}
