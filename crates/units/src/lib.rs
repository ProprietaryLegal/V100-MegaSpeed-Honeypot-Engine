// SPDX-License-Identifier: Apache-2.0
//! Every number has a type of its own, so that a place cannot be taken for a count, nor a chat for a slot.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

macro_rules! number {
    ($(#[$doc:meta])* $name:ident($inner:ty)) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(transparent)]
        pub struct $name(pub $inner);
    };
}

number!(/// A word as the model counts them (others say "token").
    Word(u32));
number!(/// A place in a chat's text: so many words lie before it.
    Pos(u32));
number!(/// How many rows (one a word, or one a draft).
    Rows(u32));
number!(/// A chat, numbered as they arrive.
    ChatNo(u64));
number!(/// One of the places on the cards that hold a running chat's rows.
    SlotNo(u8));
number!(/// A page of the cards' common memory for chats: the rows of [`PAGE`] words in every layer that keeps all of a chat.
    PageNo(u32));
number!(/// A stage of the pipeline: some layers on one board.
    StageNo(u8));
number!(/// A card among those that carry one model, from 0.
    CardNo(u8));
number!(/// One order. The cards name it when it is done.
    PieceNo(u64));
number!(/// A chunk of a prompt, as long as it is under way.
    ChunkNo(u64));
number!(/// A chat's rounds of writing, from 1.
    RoundNo(u32));
number!(/// A saved chat in the store.
    EntryNo(u64));
number!(/// Microseconds, from any start; only differences count.
    Time(u64));

/// Rows of one page. Our attention kernels are built for it.
pub const PAGE: u32 = 16;

/// Cross-board or cross-pair wire kinds shared by model plans, card peer crossings,
/// and runner startup checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wire {
    /// Forward stage handoff across four-card boards (`from -> from + 4`).
    Stage,
    /// Bidirectional host-mapped shuttle:
    /// - `cards == 2`: Muse pair (`0 <-> 1`),
    /// - `cards == 8`: two-board assist (`0..4 <-> 4..8`),
    /// - `cards == 12`: three-board assist (`0..4 <-> 8..12`).
    Shuttle,
}

/// Partner rank for a bidirectional shuttle wire, if `rank` participates.
pub const fn shuttle_peer(cards: usize, rank: usize) -> Option<usize> {
    match cards {
        2 if rank < 2 => Some(rank ^ 1),
        8 if rank < 8 => Some(rank ^ 4),
        12 if rank < 4 || (rank >= 8 && rank < 12) => Some(rank ^ 8),
        _ => None,
    }
}

/// Outgoing stage peer (`rank -> rank + 4`), if `rank` feeds a following board.
pub const fn stage_peer(cards: usize, rank: usize) -> Option<usize> {
    if cards >= 8 && cards.is_multiple_of(4) && rank + 4 < cards {
        Some(rank + 4)
    } else {
        None
    }
}

/// Whether `from` may send a `wire` packet to `to` in a `cards`-card team.
pub const fn may_send(cards: usize, wire: Wire, from: usize, to: usize) -> bool {
    if from >= cards || to >= cards {
        return false;
    }
    match wire {
        Wire::Stage => matches!(stage_peer(cards, from), Some(p) if p == to),
        Wire::Shuttle => matches!(shuttle_peer(cards, from), Some(p) if p == to),
    }
}

impl Pos {
    pub const ZERO: Pos = Pos(0);

    pub fn plus(self, rows: Rows) -> Pos {
        Pos(self.0 + rows.0)
    }

    /// The rows from `start` up to here. A place before `start` is a mistake of the caller's own.
    pub fn since(self, start: Pos) -> Rows {
        Rows(self.0.checked_sub(start.0).expect("the place lies before the start"))
    }

    pub fn of(words: usize) -> Pos {
        Pos(u32::try_from(words).expect("a text of more than four billion words"))
    }
}

/// When a row last came from a drive. A limit for what waits for such rows counts from there: a slow drive makes nobody late, and what hangs is still found
/// its whole limit after the last row.
#[derive(Clone, Debug)]
pub struct LastRow(Arc<(Instant, AtomicU64)>);

impl Default for LastRow {
    fn default() -> Self {
        Self(Arc::new((Instant::now(), AtomicU64::new(0))))
    }
}

impl LastRow {
    pub fn came(&self) {
        let (start, last) = &*self.0;
        last.fetch_max(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the first one: when this began.
    pub fn at(&self) -> Instant {
        let (start, last) = &*self.0;
        *start + Duration::from_nanos(last.load(Ordering::Relaxed))
    }
}
