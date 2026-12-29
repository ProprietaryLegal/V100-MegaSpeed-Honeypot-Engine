// SPDX-License-Identifier: Apache-2.0
//! Every number has a type of its own, so that a place cannot be taken for a count, nor a chat for a slot.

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
