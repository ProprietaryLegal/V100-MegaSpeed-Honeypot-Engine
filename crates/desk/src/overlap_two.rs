// SPDX-License-Identifier: Apache-2.0
//! Two-board shared prompt read (`Order::Part` with four entries: three chunks on board X, one on board P).
//! Board P answers X's attention for layers 1 to 19 while X runs layer 0, experts, Engrams and projections.

use crate::order::{Order, Prompt, Work};
use ::units::Rows;

/// Three successive chunks on the first board (each in one third of its 21 pieces) and one on the second board
/// (layer 20's compressed keys). The second board answers the first board's attention questions for layers 1..=19.
pub struct OverlapTwo<'a>(pub &'a [Option<Work>; 4]);

impl<'a> OverlapTwo<'a> {
    /// Twenty-one pieces for X's twenty layers:
    /// - 0: Seed + pictures + layer 0 locally;
    /// - 1: Engram 1 + layer 1 attention ask;
    /// - 2..=13: take answer (k-1), layer (k-1) experts, ask layer k;
    /// - 14: take answer 13, layer 13 experts, Engram 14, ask layer 14;
    /// - 15..=19: take answer (k-1), layer (k-1) experts, ask layer k;
    /// - 20: take answer 19, layer 19 experts, fold layer 20 quarter and shuttle to P.
    pub const PIECES: u8 = 21;
    /// Minimum prompt length that has at least two full skipped 4,092-row chunks before the exact 2,560-row tail.
    pub const MIN_READ: Rows = Rows(2 * 4092 + 2560);
    /// All live shared passes leave at least the exact final ring (2,560 rows).
    pub const MIN_TAIL: Rows = Rows(2560);
    /// Piece ranges per age on X (youngest first: 0..7, 7..14, 14..21) and the single layer-20 part on P.
    pub const PARTS: [(u8, u8, u8); 4] = [(0, 7, Self::PIECES), (7, 14, Self::PIECES), (14, Self::PIECES, Self::PIECES), (0, 1, 1)];
    /// One whole turn of X: middle chunk first so every ask has at least two full pieces before its answer is taken.
    pub const TURN: [(usize, u8); 21] = [
        (1, 7), (2, 14), (0, 0), (0, 1),
        (1, 8), (2, 15), (0, 2),
        (1, 9), (2, 16), (0, 3),
        (1, 10), (2, 17), (0, 4),
        (1, 11), (2, 18), (0, 5),
        (1, 12), (2, 19), (0, 6),
        (1, 13), (2, 20),
    ];

    /// Whether this piece ends with an attention question to P (layers 1..=19).
    pub fn asks(piece: u8) -> bool {
        (1..=19).contains(&piece)
    }

    pub fn of(order: &'a Order) -> Option<Self> {
        let Order::Part { work, .. } = order else { return None };
        work.as_slice().try_into().ok().map(Self)
    }

    /// True on the first order of a shared run, when X imports prior rings and source caches to P.
    pub fn opens(&self) -> bool {
        let [youngest, older, oldest, _] = self.0;
        youngest.as_ref().is_some_and(|w| w.first == 0 && w.end > 0) && older.is_none() && oldest.is_none()
    }

    /// What board X runs in this order.
    pub fn turns(&self) -> impl Iterator<Item = (&'a Prompt, u8)> {
        let work = self.0;
        Self::TURN.into_iter().filter_map(move |(age, piece)| {
            let w = work[age].as_ref()?;
            (w.first..w.end).contains(&piece).then_some((&w.chunk, piece))
        })
    }

    /// Which questions board P answers in this order (all asks on a whole turn; one piece behind on single pieces).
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
