// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/norm/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Norm {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    first: unsafe extern "C" fn(*const RawFirst, Handle) -> i32,
    sandwich: unsafe extern "C" fn(*const RawSandwich, Handle) -> i32,
    rms: unsafe extern "C" fn(*const RawRms, Handle) -> i32,
    first_half: unsafe extern "C" fn(*const RawFirstHalf, Handle) -> i32,
}

impl Norm {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "norm")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("norm", library.entry::<unsafe extern "C" fn() -> u64>("norm_doors")?(), 0xabef77a7a3c7d2ac)?;
            Ok(Self {
                why: library.entry("norm_why")?,
                ready: library.entry("norm_open")?,
                first: library.entry("norm_first")?,
                sandwich: library.entry("norm_sandwich")?,
                rms: library.entry("norm_rms")?,
                first_half: library.entry("norm_first_half")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("norm_open", (self.ready)(queue), self.why) }
    }
}

/// The first rows of a pass: words -> rows of the table, normed without weights; and those normed again for the first layer. One program
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct First {
    /// 1..=8192
    pub rows: i32,
    /// 128..=32768. a multiple of 128
    pub width: i32,
    /// 1..=16777216. rows of the table
    pub words: i32,
    pub eps: f32,
    /// the table's global scale
    pub scale: f32,
    /// read: i32 [rows], at a multiple of 4. a number that is no row of the table gives a row of zeros
    pub word: Spot,
    /// read: u4 [words][width], at a multiple of 16. NVFP4 as in the checkpoint: row after row, the even value in the low half of a byte
    pub codes: Spot,
    /// read: u8 [words][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [width], at a multiple of 16. the first layer's norm, which counts as 1 + w
    pub next: Spot,
    /// written: half [rows][width], at a multiple of 16
    pub past: Spot,
    /// written: half [rows][width], at a multiple of 16
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawFirst {
    rows: i32,
    width: i32,
    words: i32,
    eps: f32,
    scale: f32,
    word: u64,
    codes: u64,
    scales: u64,
    next: u64,
    past: u64,
    hidden: u64,
}
const _: () = assert!(size_of::<RawFirst>() == 72 && std::mem::offset_of!(RawFirst, hidden) == 64);

impl First {
    pub const NAME: &'static str = "norm_first";

    /// So many bytes `word` has; none if the numbers make no size.
    pub fn word_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(words: i32, width: i32) -> Option<u64> {
        bytes(4, &[whole(words), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(words: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(words), over(whole(width), whole(16))])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(width)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8192)?;
        range("width", &[self.width], 128..=32768)?;
        range("words", &[self.words], 1..=16777216)?;
        self.word.takes("word", Self::word_bytes(self.rows), 4)?;
        self.codes.takes("codes", Self::codes_bytes(self.words, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.words, self.width), 16)?;
        self.next.takes("next", Self::next_bytes(self.width), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows, self.width), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows, self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "word", self.word.first(Self::word_bytes(self.rows))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.words, self.width))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.words, self.width))),
            (Use::In, "next", self.next.first(Self::next_bytes(self.width))),
            (Use::Out, "past", self.past.first(Self::past_bytes(self.rows, self.width))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows, self.width))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFirst> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFirst {
            rows: self.rows,
            width: self.width,
            words: self.words,
            eps: self.eps,
            scale: self.scale,
            word: ground.address(self.word)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            next: ground.address(self.next)?,
            past: ground.address(self.past)?,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Norm, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.first)(&raw, queue) }, of.why)
    }
}

/// What a layer gave is normed and added to the rows that go past it; the sum, normed for what comes next, takes its place. One program
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sandwich {
    /// 1..=8192
    pub rows: i32,
    /// 6656..=6656
    pub width: i32,
    pub post_eps: f32,
    pub next_eps: f32,
    /// next counts as 1 + w; false only before the head
    pub next_gemma: bool,
    /// read and written: half [rows][width], at a multiple of 16
    pub hidden: Spot,
    /// read and written: half [rows][width], at a multiple of 16
    pub past: Spot,
    /// read: half [width], at a multiple of 16. counts as 1 + w
    pub post: Spot,
    /// read: half [width], at a multiple of 16
    pub next: Spot,
}

#[repr(C)]
pub(crate) struct RawSandwich {
    rows: i32,
    width: i32,
    post_eps: f32,
    next_eps: f32,
    next_gemma: i32,
    hidden: u64,
    past: u64,
    post: u64,
    next: u64,
}
const _: () = assert!(size_of::<RawSandwich>() == 56 && std::mem::offset_of!(RawSandwich, next) == 48);

impl Sandwich {
    pub const NAME: &'static str = "norm_sandwich";

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(width)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8192)?;
        range("width", &[self.width], 6656..=6656)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows, self.width), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows, self.width), 16)?;
        self.post.takes("post", Self::post_bytes(self.width), 16)?;
        self.next.takes("next", Self::next_bytes(self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "hidden", self.hidden.first(Self::hidden_bytes(self.rows, self.width))),
            (Use::InOut, "past", self.past.first(Self::past_bytes(self.rows, self.width))),
            (Use::In, "post", self.post.first(Self::post_bytes(self.width))),
            (Use::In, "next", self.next.first(Self::next_bytes(self.width))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSandwich> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSandwich {
            rows: self.rows,
            width: self.width,
            post_eps: self.post_eps,
            next_eps: self.next_eps,
            next_gemma: i32::from(self.next_gemma),
            hidden: ground.address(self.hidden)?,
            past: ground.address(self.past)?,
            post: ground.address(self.post)?,
            next: ground.address(self.next)?,
        })
    }

    pub(crate) fn go(&self, of: &Norm, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.sandwich)(&raw, queue) }, of.why)
    }
}

/// RMS norm of whole rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rms {
    /// 1..=4096
    pub rows: i32,
    /// 128..=32768. a multiple of 8
    pub width: i32,
    pub eps: f32,
    /// the weight counts as 1 + w
    pub gemma: bool,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [width], at a multiple of 16
    pub weight: Spot,
    /// written: half [rows][width], at a multiple of 16. may be the input itself
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawRms {
    rows: i32,
    width: i32,
    eps: f32,
    gemma: i32,
    input: u64,
    weight: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawRms>() == 40 && std::mem::offset_of!(RawRms, output) == 32);

impl Rms {
    pub const NAME: &'static str = "norm_rms";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 128..=32768)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes(self.width))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.width))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawRms> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawRms {
            rows: self.rows,
            width: self.width,
            eps: self.eps,
            gemma: i32::from(self.gemma),
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Norm, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.rms)(&raw, queue) }, of.why)
    }
}

/// Muse word rows from an FP16 table, followed by the two input norms
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstHalf {
    /// 1..=8192
    pub rows: i32,
    /// 202240..=202240
    pub words: i32,
    pub eps: f32,
    /// read: i32 [rows], at a multiple of 4
    pub word: Spot,
    /// read: half [words][6656], at a multiple of 16
    pub table: Spot,
    /// read: half [6656], at a multiple of 16
    pub next: Spot,
    /// written: half [rows][6656], at a multiple of 16
    pub past: Spot,
    /// written: half [rows][6656], at a multiple of 16
    pub hidden: Spot,
}

#[repr(C)]
pub(crate) struct RawFirstHalf {
    rows: i32,
    words: i32,
    eps: f32,
    word: u64,
    table: u64,
    next: u64,
    past: u64,
    hidden: u64,
}
const _: () = assert!(size_of::<RawFirstHalf>() == 56 && std::mem::offset_of!(RawFirstHalf, hidden) == 48);

impl FirstHalf {
    pub const NAME: &'static str = "norm_first_half";

    /// So many bytes `word` has; none if the numbers make no size.
    pub fn word_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes(words: i32) -> Option<u64> {
        bytes(16, &[whole(words), whole(6656)])
    }

    /// So many bytes `next` has; none if the numbers make no size.
    pub fn next_bytes() -> Option<u64> {
        bytes(16, &[whole(6656)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// So many bytes `hidden` has; none if the numbers make no size.
    pub fn hidden_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8192)?;
        range("words", &[self.words], 202240..=202240)?;
        self.word.takes("word", Self::word_bytes(self.rows), 4)?;
        self.table.takes("table", Self::table_bytes(self.words), 16)?;
        self.next.takes("next", Self::next_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 16)?;
        self.hidden.takes("hidden", Self::hidden_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "word", self.word.first(Self::word_bytes(self.rows))),
            (Use::In, "table", self.table.first(Self::table_bytes(self.words))),
            (Use::In, "next", self.next.first(Self::next_bytes())),
            (Use::Out, "past", self.past.first(Self::past_bytes(self.rows))),
            (Use::Out, "hidden", self.hidden.first(Self::hidden_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFirstHalf> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFirstHalf {
            rows: self.rows,
            words: self.words,
            eps: self.eps,
            word: ground.address(self.word)?,
            table: ground.address(self.table)?,
            next: ground.address(self.next)?,
            past: ground.address(self.past)?,
            hidden: ground.address(self.hidden)?,
        })
    }

    pub(crate) fn go(&self, of: &Norm, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.first_half)(&raw, queue) }, of.why)
    }
}
