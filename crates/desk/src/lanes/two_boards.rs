// SPDX-License-Identifier: Apache-2.0
//! Two-board (`stages == 2`) shared prompt reads for a lone long prompt (`OverlapTwo`).
//! Without a lone long prompt, returns `None` so the ordinary two-board path runs unchanged.

use crate::chat::Running;
use crate::desk::Desk;
use crate::lanes::{Lanes, Parts, Place};
use crate::model::{Model, Reading};
use crate::order::{Depth, Prompt, Start, Work};
use crate::OverlapTwo;
use crate::policy::{Reader, Turn};
use crate::Command;
use ::units::*;

impl Lanes {
    /// Pieces remaining in a two-board turn from `from` onward: `(turn_index, age, piece)`.
    fn pieces_two(chunks: &[Option<Prompt>; 3], from: usize) -> Vec<(usize, usize, u8)> {
        OverlapTwo::TURN
            .into_iter()
            .enumerate()
            .skip(from)
            .filter(|(_, (age, _))| chunks[*age].is_some())
            .map(|(place, (age, piece))| (place, age, piece))
            .collect()
    }

    /// Advance a two-board shared run by one piece (`Parts::One`) or the rest of the turn (`Parts::All`).
    pub(super) fn share_two(&mut self, enter: Option<Prompt>, parts: Parts, lag: &[u8]) -> (Vec<Option<Work>>, Option<Prompt>) {
        let mut shared = self.shared.take().unwrap_or_default();
        if let Some(chunk) = enter {
            assert!(shared.turn == 0 && shared.chunks[0].is_none(), "a chunk enters in the middle of a turn");
            shared.chunks[0] = Some(chunk);
        }
        let whole = parts == Parts::All;
        let left = Self::pieces_two(&shared.chunks, shared.turn);
        let mut now = if whole { left.len() } else { left.len().min(1) };
        if now == left.len()
            && left.last().is_some_and(|&(.., piece)| piece + 1 == OverlapTwo::PIECES)
            && self.taken(1, whole)
        {
            now -= 1;
        }
        let mut work: Vec<_> = shared
            .chunks
            .iter()
            .zip(&OverlapTwo::PARTS[..3])
            .enumerate()
            .map(|(age, (chunk, &(_, last, of)))| {
                let own = |pieces: &[(usize, usize, u8)]| pieces.iter().filter(|(_, a, _)| *a == age).count() as u8;
                let (first, count) = (last - own(&left), own(&left[..now]));
                chunk.clone().map(|chunk| Work { chunk, first, end: first + count, of, assisted: false })
            })
            .collect();
        // Stage 1 (P) has one short part (layer 20 keys) per released chunk; run it as soon as lag allows.
        let (others, mut through) = self.go_on(1, parts, whole, |_| true);
        work.extend(others);
        shared.turn = left.get(now).map_or(0, |&(place, ..)| place);
        if now == left.len() {
            let [youngest, older, oldest] = std::mem::take(&mut shared.chunks);
            through.extend(oldest.map(|chunk| {
                (0, Place { chunk, parts: vec![OverlapTwo::PIECES, 1], done: OverlapTwo::PIECES, wait: 0, assisted: true })
            }));
            shared.chunks = [None, youngest, older];
        }
        let out = self.hand_on(through, lag);
        // Once X has no shared chunks left, release `shared` immediately so the final assisted
        // layer-20 drain on P (P34) overlaps with the first tail chunk on X (P35).
        if !shared.is_empty() {
            self.shared = Some(shared);
        }
        (work, out)
    }
}

impl<M: Model> Desk<M> {
    /// Handle two-board attention assist when `stages() == 2 && model.lends()`.
    /// Returns `Some(result)` when the two-board assist owns this tick (including `Some(None)` to wait),
    /// or `None` to fall straight through to the unmodified ordinary two-board path.
    pub(super) fn next_two_boards(&mut self, now: Time) -> Option<Option<Command>> {
        if !self.model.lends() || self.model.sizes().chunk != Rows(4092) {
            return None;
        }
        if self.lanes.shared.is_some() {
            self.lanes.writer = None;
            let writes = self.running.iter().any(Running::writes);
            if writes {
                // Never make a writer wait behind a multi-piece turn: interleave rounds with single ~18 ms pieces.
                return Some(match self.choose(now) {
                    Turn::Wait => None,
                    Turn::Round(_) | Turn::Rounds(_) => self.next_command(now),
                    Turn::Part { .. } | Turn::Whole(_) => self.shared_two_part(None, Parts::One),
                });
            }
            if self.in_line() >= self.stages() {
                return Some(None);
            }
            // Admit the next chunk only while this chat is still alone and uncancelled.
            let enter = (self.open() == 1 && self.leaving.is_empty())
                .then(|| self.running.first())
                .flatten()
                .filter(|r| r.reads() && self.can_overlap_two(r.chat.no, r.reading()))
                .map(|r| Reader::Here(r.chat.no));
            return Some(self.shared_two_part(enter, Parts::All));
        }

        // No shared run is active. Open one ONLY for a lone long prompt with an empty pipeline and no recent company.
        if !self.lanes.is_empty()
            || !self.flight.is_empty()
            || !self.leaving.is_empty()
            || self.open() != 1
            || self.cutting(now)
            || self.running.iter().any(Running::writes)
        {
            return None;
        }
        let reader = if let Some(r) = self.running.first() {
            if !r.reads() || !self.can_overlap_two(r.chat.no, r.reading()) {
                return None;
            }
            Reader::Here(r.chat.no)
        } else {
            let entry = self.who_comes_in()?;
            if !matches!(entry.start, Start::Empty | Start::Slot { .. }) {
                return None;
            }
            let w = self.waiting.iter().find(|w| w.chat.no == entry.chat)?;
            let reading = Reading::new(&w.chat.ask, entry.start, entry.start.at());
            if !self.can_overlap_two(entry.chat, reading) {
                return None;
            }
            Reader::New(entry)
        };
        self.lanes.writer = None;
        Some(self.shared_two_part(Some(reader), Parts::All))
    }

    fn shared_two_part(&mut self, enter: Option<Reader>, parts: Parts) -> Option<Command> {
        if let Some(see) = enter.as_ref().and_then(|reader| self.see_first(reader)) {
            return Some(Command::Pass(self.send(see)));
        }
        let piece = PieceNo(self.given.pieces + 1);
        let next = enter.map(|reader| self.read_rows(reader, piece, self.model.sizes().chunk).0);
        let (work, out) = self.lanes.share_two(next, parts, self.model.lag());
        self.pass_part(piece, work, out.map(|p| p.no))
    }

    fn can_overlap_two(&self, chat: ChatNo, mut r: Reading) -> bool {
        let required = if let Some(shared) = &self.lanes.shared {
            let Some(p) = &shared.chunks[1] else { return false };
            if shared.turn != 0 || p.from.plus(p.rows) != r.at || chat != p.chat {
                return false;
            }
            1
        } else {
            // Require at least two full skipped 4,092-row chunks (leaves 1K..=8K byte-for-byte unchanged).
            2
        };
        (0..required).all(|_| {
            if r.at >= r.end || !r.at.0.is_multiple_of(4) {
                return false;
            }
            let cut = self.model.next_chunk(&r);
            r.at = r.at.plus(cut.rows);
            cut.rows == Rows(4092)
                && cut.parts == [20, 1]
                && matches!(cut.depth, Depth::First { layers: 21 })
                && !(r.at.0 / 2).is_power_of_two()
        })
    }
}
