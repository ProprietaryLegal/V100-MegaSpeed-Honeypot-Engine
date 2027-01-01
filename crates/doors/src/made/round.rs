// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/round/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Round {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    walk: unsafe extern "C" fn(*const RawWalk, Handle) -> i32,
    qwen: unsafe extern "C" fn(*const RawQwen, Handle) -> i32,
    qwen_cards: unsafe extern "C" fn(*const RawQwenCards, Handle) -> i32,
    nano: unsafe extern "C" fn(*const RawNano, Handle) -> i32,
    nano_draft: unsafe extern "C" fn(*const RawNanoDraft, Handle) -> i32,
    qwen_layers: unsafe extern "C" fn(*const RawQwenLayers, Handle) -> i32,
    qwen_layers_one: unsafe extern "C" fn(*const RawQwenLayersOne, Handle) -> i32,
    qwen_layers_twelve_one: unsafe extern "C" fn(*const RawQwenLayersTwelveOne, Handle) -> i32,
}

impl Round {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "round")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("round", library.entry::<unsafe extern "C" fn() -> u64>("round_doors")?(), 0x9f3b35db0998fe4b)?;
            Ok(Self {
                why: library.entry("round_why")?,
                ready: library.entry("round_open")?,
                walk: library.entry("round_walk")?,
                qwen: library.entry("round_qwen")?,
                qwen_cards: library.entry("round_qwen_cards")?,
                nano: library.entry("round_nano")?,
                nano_draft: library.entry("round_nano_draft")?,
                qwen_layers: library.entry("round_qwen_layers")?,
                qwen_layers_one: library.entry("round_qwen_layers_one")?,
                qwen_layers_twelve_one: library.entry("round_qwen_layers_twelve_one")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("round_open", (self.ready)(queue), self.why) }
    }
}

/// The launches that round_list() joined, 1 to 8 rows of one chat, or 1 to 16 of several or of the drafter, in one program. All its blocks are on the card at once
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Walk {
    /// 1..=16384
    pub steps: i32,
    /// 0..=32. of Q on this card, as round_list() says: 0, 8, 16 or 32
    pub heads: i32,
    /// 1..=4. that share the model, as it says too: 1, 2 or 4. What they send each other goes to the mails that the launches named
    pub cards: i32,
    /// 0..=2. as it says too: 0 rows of one chat, 1 of several, 2 of the drafter, on two or four cards
    pub several: i32,
    /// 8..=16. and for how many rows the program is: 8, or 16 on two or four cards
    pub rows: i32,
    /// read: u8 [steps][192], at a multiple of 16. what round_list() wrote
    pub list: Spot,
    /// read and written: u32 [256], at a multiple of 16. zero before the first walk; every walk leaves them zero
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawWalk {
    steps: i32,
    heads: i32,
    cards: i32,
    several: i32,
    rows: i32,
    list: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawWalk>() == 40 && std::mem::offset_of!(RawWalk, counts) == 32);

impl Walk {
    pub const NAME: &'static str = "round_walk";

    /// So many bytes `list` has; none if the numbers make no size.
    pub fn list_bytes(steps: i32) -> Option<u64> {
        bytes(8, &[whole(steps), whole(192)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 1..=16384)?;
        range("heads", &[self.heads], 0..=32)?;
        range("cards", &[self.cards], 1..=4)?;
        range("several", &[self.several], 0..=2)?;
        range("rows", &[self.rows], 8..=16)?;
        self.list.takes("list", Self::list_bytes(self.steps), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "list", self.list.first(Self::list_bytes(self.steps))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawWalk> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawWalk {
            steps: self.steps,
            heads: self.heads,
            cards: self.cards,
            several: self.several,
            rows: self.rows,
            list: ground.address(self.list)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Round, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.walk)(&raw, queue) }, of.why)
    }
}

/// One-card Qwen round for up to eight rows, made by round_qwen_list
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen {
    /// 1..=16384
    pub steps: i32,
    /// read: u8 [steps][192], at a multiple of 16
    pub list: Spot,
    /// read and written: u32 [256], at a multiple of 16
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawQwen {
    steps: i32,
    list: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawQwen>() == 24 && std::mem::offset_of!(RawQwen, counts) == 16);

impl Qwen {
    pub const NAME: &'static str = "round_qwen";

    /// So many bytes `list` has; none if the numbers make no size.
    pub fn list_bytes(steps: i32) -> Option<u64> {
        bytes(8, &[whole(steps), whole(192)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 1..=16384)?;
        self.list.takes("list", Self::list_bytes(self.steps), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "list", self.list.first(Self::list_bytes(self.steps))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwen> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwen {
            steps: self.steps,
            list: ground.address(self.list)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Round, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen)(&raw, queue) }, of.why)
    }
}

/// One Qwen round across two or four ranks, made by round_qwen_list
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenCards {
    /// 1..=16384
    pub steps: i32,
    /// 2..=4
    pub cards: i32,
    /// read: u8 [steps][192], at a multiple of 16
    pub list: Spot,
    /// read and written: u32 [256], at a multiple of 16
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenCards {
    steps: i32,
    cards: i32,
    list: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawQwenCards>() == 24 && std::mem::offset_of!(RawQwenCards, counts) == 16);

impl QwenCards {
    pub const NAME: &'static str = "round_qwen_cards";

    /// So many bytes `list` has; none if the numbers make no size.
    pub fn list_bytes(steps: i32) -> Option<u64> {
        bytes(8, &[whole(steps), whole(192)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 1..=16384)?;
        range("cards", &[self.cards], 2..=4)?;
        self.list.takes("list", Self::list_bytes(self.steps), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "list", self.list.first(Self::list_bytes(self.steps))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenCards> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenCards {
            steps: self.steps,
            cards: self.cards,
            list: ground.address(self.list)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Round, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_cards)(&raw, queue) }, of.why)
    }
}

/// Nano writes for one through thirty-two rows, joined by round_nano_list
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nano {
    /// 1..=16384
    pub steps: i32,
    /// 8..=32. which program: as round_nano_list says it, 8 or 32
    pub rows: i32,
    /// read: u8 [steps][192], at a multiple of 16
    pub list: Spot,
    /// read and written: u32 [256], at a multiple of 16
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawNano {
    steps: i32,
    rows: i32,
    list: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawNano>() == 24 && std::mem::offset_of!(RawNano, counts) == 16);

impl Nano {
    pub const NAME: &'static str = "round_nano";

    /// So many bytes `list` has; none if the numbers make no size.
    pub fn list_bytes(steps: i32) -> Option<u64> {
        bytes(8, &[whole(steps), whole(192)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 1..=16384)?;
        range("rows", &[self.rows], 8..=32)?;
        self.list.takes("list", Self::list_bytes(self.steps), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "list", self.list.first(Self::list_bytes(self.steps))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNano> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNano {
            steps: self.steps,
            rows: self.rows,
            list: ground.address(self.list)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Round, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano)(&raw, queue) }, of.why)
    }
}

/// The drafter's launches of a Nano round: the keys of its rows and up to three guesses for each chat, joined by round_nano_list
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoDraft {
    /// 1..=16384
    pub steps: i32,
    /// 8..=32. which program, as for nano
    pub rows: i32,
    /// read: u8 [steps][192], at a multiple of 16
    pub list: Spot,
    /// read and written: u32 [256], at a multiple of 16
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoDraft {
    steps: i32,
    rows: i32,
    list: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawNanoDraft>() == 24 && std::mem::offset_of!(RawNanoDraft, counts) == 16);

impl NanoDraft {
    pub const NAME: &'static str = "round_nano_draft";

    /// So many bytes `list` has; none if the numbers make no size.
    pub fn list_bytes(steps: i32) -> Option<u64> {
        bytes(8, &[whole(steps), whole(192)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 1..=16384)?;
        range("rows", &[self.rows], 8..=32)?;
        self.list.takes("list", Self::list_bytes(self.steps), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "list", self.list.first(Self::list_bytes(self.steps))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoDraft> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoDraft {
            steps: self.steps,
            rows: self.rows,
            list: ground.address(self.list)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Round, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_draft)(&raw, queue) }, of.why)
    }
}

/// Half layers of a written round of Qwen4 that follow each other, state layers and experts by turns, for one or two companies of chats, on one of four cards, joined by round_qwen_layers_list
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLayers {
    /// 2..=256. two a half layer
    pub steps: i32,
    /// 0..=254. the step with which the second company begins; 0: there is one
    pub second: i32,
    /// 8..=16. which program: as round_qwen_layers_list says it, 8 or 16
    pub rows: i32,
    /// read: u8 [steps][192], at a multiple of 16
    pub list: Spot,
    /// read and written: u32 [256], at a multiple of 16
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLayers {
    steps: i32,
    second: i32,
    rows: i32,
    list: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawQwenLayers>() == 32 && std::mem::offset_of!(RawQwenLayers, counts) == 24);

impl QwenLayers {
    pub const NAME: &'static str = "round_qwen_layers";

    /// So many bytes `list` has; none if the numbers make no size.
    pub fn list_bytes(steps: i32) -> Option<u64> {
        bytes(8, &[whole(steps), whole(192)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 2..=256)?;
        range("second", &[self.second], 0..=254)?;
        range("rows", &[self.rows], 8..=16)?;
        self.list.takes("list", Self::list_bytes(self.steps), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "list", self.list.first(Self::list_bytes(self.steps))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLayers> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLayers {
            steps: self.steps,
            second: self.second,
            rows: self.rows,
            list: ground.address(self.list)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Round, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_layers)(&raw, queue) }, of.why)
    }
}

/// Half layers of a written round of Qwen4 that follow each other, state layers and experts by turns, for one or two companies of chats, on one card, joined by round_qwen_layers_list
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLayersOne {
    /// 2..=256
    pub steps: i32,
    /// 0..=254
    pub second: i32,
    /// 8..=16
    pub rows: i32,
    /// read: u8 [steps][192], at a multiple of 16
    pub list: Spot,
    /// read and written: u32 [256], at a multiple of 16
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLayersOne {
    steps: i32,
    second: i32,
    rows: i32,
    list: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawQwenLayersOne>() == 32 && std::mem::offset_of!(RawQwenLayersOne, counts) == 24);

impl QwenLayersOne {
    pub const NAME: &'static str = "round_qwen_layers_one";

    /// So many bytes `list` has; none if the numbers make no size.
    pub fn list_bytes(steps: i32) -> Option<u64> {
        bytes(8, &[whole(steps), whole(192)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 2..=256)?;
        range("second", &[self.second], 0..=254)?;
        range("rows", &[self.rows], 8..=16)?;
        self.list.takes("list", Self::list_bytes(self.steps), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "list", self.list.first(Self::list_bytes(self.steps))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLayersOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLayersOne {
            steps: self.steps,
            second: self.second,
            rows: self.rows,
            list: ground.address(self.list)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Round, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_layers_one)(&raw, queue) }, of.why)
    }
}

/// Half layers of a written round of Qwen4 with twelve-bit dense weights, state layers and experts by turns, for one or two companies of chats, on one card, joined by round_qwen_layers_list
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenLayersTwelveOne {
    /// 2..=256
    pub steps: i32,
    /// 0..=254
    pub second: i32,
    /// 8..=16
    pub rows: i32,
    /// read: u8 [steps][192], at a multiple of 16
    pub list: Spot,
    /// read and written: u32 [256], at a multiple of 16
    pub counts: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenLayersTwelveOne {
    steps: i32,
    second: i32,
    rows: i32,
    list: u64,
    counts: u64,
}
const _: () = assert!(size_of::<RawQwenLayersTwelveOne>() == 32 && std::mem::offset_of!(RawQwenLayersTwelveOne, counts) == 24);

impl QwenLayersTwelveOne {
    pub const NAME: &'static str = "round_qwen_layers_twelve_one";

    /// So many bytes `list` has; none if the numbers make no size.
    pub fn list_bytes(steps: i32) -> Option<u64> {
        bytes(8, &[whole(steps), whole(192)])
    }

    /// So many bytes `counts` has; none if the numbers make no size.
    pub fn counts_bytes() -> Option<u64> {
        bytes(32, &[whole(256)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("steps", &[self.steps], 2..=256)?;
        range("second", &[self.second], 0..=254)?;
        range("rows", &[self.rows], 8..=16)?;
        self.list.takes("list", Self::list_bytes(self.steps), 16)?;
        self.counts.takes("counts", Self::counts_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "list", self.list.first(Self::list_bytes(self.steps))),
            (Use::InOut, "counts", self.counts.first(Self::counts_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenLayersTwelveOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenLayersTwelveOne {
            steps: self.steps,
            second: self.second,
            rows: self.rows,
            list: ground.address(self.list)?,
            counts: ground.address(self.counts)?,
        })
    }

    pub(crate) fn go(&self, of: &Round, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_layers_twelve_one)(&raw, queue) }, of.why)
    }
}
