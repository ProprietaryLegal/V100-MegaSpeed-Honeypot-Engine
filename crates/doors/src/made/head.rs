// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/head/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Head {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    capped: unsafe extern "C" fn(*const RawCapped, Handle) -> i32,
    greedy_half: unsafe extern "C" fn(*const RawGreedyHalf, Handle) -> i32,
    shortlist: unsafe extern "C" fn(*const RawShortlist, Handle) -> i32,
    guess: unsafe extern "C" fn(*const RawGuess, Handle) -> i32,
    winner: unsafe extern "C" fn(*const RawWinner, Handle) -> i32,
    scan: unsafe extern "C" fn(*const RawScan, Handle) -> i32,
    nano_sift: unsafe extern "C" fn(*const RawNanoSift, Handle) -> i32,
    qwen_sift: unsafe extern "C" fn(*const RawQwenSift, Handle) -> i32,
    qwen_sift_one: unsafe extern "C" fn(*const RawQwenSiftOne, Handle) -> i32,
    qwen_sift_wide_one: unsafe extern "C" fn(*const RawQwenSiftWideOne, Handle) -> i32,
}

impl Head {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "head")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("head", library.entry::<unsafe extern "C" fn() -> u64>("head_doors")?(), 0x5221ea81cd920d9f)?;
            Ok(Self {
                why: library.entry("head_why")?,
                ready: library.entry("head_open")?,
                capped: library.entry("head_capped")?,
                greedy_half: library.entry("head_greedy_half")?,
                shortlist: library.entry("head_shortlist")?,
                guess: library.entry("head_guess")?,
                winner: library.entry("head_winner")?,
                scan: library.entry("head_scan")?,
                nano_sift: library.entry("head_nano_sift")?,
                qwen_sift: library.entry("head_qwen_sift")?,
                qwen_sift_one: library.entry("head_qwen_sift_one")?,
                qwen_sift_wide_one: library.entry("head_qwen_sift_wide_one")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("head_open", (self.ready)(queue), self.why) }
    }
}

/// Scores as the model means them, cap * tanh(score / cap), and the best word of each row; of equal scores the lower number wins. One program
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capped {
    /// 1..=160
    pub rows: i32,
    /// 32..=524288. a multiple of 8
    pub columns: i32,
    /// 1..=524288. columns that stand for a word; what lies behind them only fills the last panel and gets -inf
    pub words: i32,
    pub cap: f32,
    /// read and written: half [rows][columns], at a multiple of 16
    pub scores: Spot,
    /// work space: u64 [160], at a multiple of 8
    pub found: Spot,
    /// written: i32 [rows], at a multiple of 4. -1: a score of this row is no number; then something before has gone wrong
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawCapped {
    rows: i32,
    columns: i32,
    words: i32,
    cap: f32,
    scores: u64,
    found: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawCapped>() == 40 && std::mem::offset_of!(RawCapped, best) == 32);

impl Capped {
    pub const NAME: &'static str = "head_capped";

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `found` has; none if the numbers make no size.
    pub fn found_bytes() -> Option<u64> {
        bytes(64, &[whole(160)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 32..=524288)?;
        range("words", &[self.words], 1..=524288)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.columns), 16)?;
        self.found.takes("found", Self::found_bytes(), 8)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "scores", self.scores.first(Self::scores_bytes(self.rows, self.columns))),
            (Use::Work, "found", self.found.first(Self::found_bytes())),
            (Use::Out, "best", self.best.first(Self::best_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawCapped> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawCapped {
            rows: self.rows,
            columns: self.columns,
            words: self.words,
            cap: self.cap,
            scores: ground.address(self.scores)?,
            found: ground.address(self.found)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.capped)(&raw, queue) }, of.why)
    }
}

/// Uncapped FP32 logits, greatest wins, lower word on tie, -1 on nonfinite
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreedyHalf {
    /// 1..=8
    pub rows: i32,
    /// 1..=248320
    pub columns: i32,
    /// 0..=248319. zero on one rank, rank*62080 on four
    pub first: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][2048], at a multiple of 16
    pub matrix: Spot,
    /// written: f32 [rows][columns], at a multiple of 4
    pub scores: Spot,
    /// written: i32 [rows], at a multiple of 4. global IDs, compare winning scores across ranks on TP4
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawGreedyHalf {
    rows: i32,
    columns: i32,
    first: i32,
    input: u64,
    matrix: u64,
    scores: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawGreedyHalf>() == 48 && std::mem::offset_of!(RawGreedyHalf, best) == 40);

impl GreedyHalf {
    pub const NAME: &'static str = "head_greedy_half";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(2048)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(columns)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("columns", &[self.columns], 1..=248320)?;
        range("first", &[self.first], 0..=248319)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.columns), 16)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.columns), 4)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.columns))),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes(self.rows, self.columns))),
            (Use::Out, "best", self.best.first(Self::best_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawGreedyHalf> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawGreedyHalf {
            rows: self.rows,
            columns: self.columns,
            first: self.first,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            scores: ground.address(self.scores)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.greedy_half)(&raw, queue) }, of.why)
    }
}

/// Uncapped FP32 projection and best per group of 64 vocabulary rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shortlist {
    /// 1..=160
    pub rows: i32,
    /// 1..=4096
    pub count: i32,
    /// 65536..=131072
    pub columns: i32,
    /// 0..=196608
    pub first: i32,
    /// read: i32 [rows], at a multiple of 4
    pub ask: Spot,
    /// read: half [count][3072], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][3072], at a multiple of 16
    pub matrix: Spot,
    /// written: u64 [rows][columns / 4096][64], at a multiple of 8
    pub offers: Spot,
}

#[repr(C)]
pub(crate) struct RawShortlist {
    rows: i32,
    count: i32,
    columns: i32,
    first: i32,
    ask: u64,
    input: u64,
    matrix: u64,
    offers: u64,
}
const _: () = assert!(size_of::<RawShortlist>() == 48 && std::mem::offset_of!(RawShortlist, offers) == 40);

impl Shortlist {
    pub const NAME: &'static str = "head_shortlist";

    /// So many bytes `ask` has; none if the numbers make no size.
    pub fn ask_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(count: i32) -> Option<u64> {
        bytes(16, &[whole(count), whole(3072)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(3072)])
    }

    /// So many bytes `offers` has; none if the numbers make no size.
    pub fn offers_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(64, &[whole(rows), over(whole(columns), whole(4096)), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("count", &[self.count], 1..=4096)?;
        range("columns", &[self.columns], 65536..=131072)?;
        range("first", &[self.first], 0..=196608)?;
        self.ask.takes("ask", Self::ask_bytes(self.rows), 4)?;
        self.input.takes("input", Self::input_bytes(self.count), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.columns), 16)?;
        self.offers.takes("offers", Self::offers_bytes(self.rows, self.columns), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "ask", self.ask.first(Self::ask_bytes(self.rows))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.count))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.columns))),
            (Use::Out, "offers", self.offers.first(Self::offers_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawShortlist> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawShortlist {
            rows: self.rows,
            count: self.count,
            columns: self.columns,
            first: self.first,
            ask: ground.address(self.ask)?,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            offers: ground.address(self.offers)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.shortlist)(&raw, queue) }, of.why)
    }
}

/// TP4 Nano proposals: four-bit codes in the reduced basis, and in full the two words that look best in each of 160 parts
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guess {
    /// 1..=160
    pub rows: i32,
    /// 0..=196608
    pub first: i32,
    /// read: half [rows][3072], at a multiple of 16
    pub input: Spot,
    /// read: half [rows][768], at a multiple of 16
    pub projected: Spot,
    /// read: u8 [65536][384], at a multiple of 16
    pub codes: Spot,
    /// read: f32 [65536][2], at a multiple of 4
    pub scales: Spot,
    /// read: half [65536][3072], at a multiple of 16
    pub matrix: Spot,
    /// written: u64 [rows][128], at a multiple of 8
    pub offers: Spot,
}

#[repr(C)]
pub(crate) struct RawGuess {
    rows: i32,
    first: i32,
    input: u64,
    projected: u64,
    codes: u64,
    scales: u64,
    matrix: u64,
    offers: u64,
}
const _: () = assert!(size_of::<RawGuess>() == 56 && std::mem::offset_of!(RawGuess, offers) == 48);

impl Guess {
    pub const NAME: &'static str = "head_guess";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3072)])
    }

    /// So many bytes `projected` has; none if the numbers make no size.
    pub fn projected_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(768)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(8, &[whole(65536), whole(384)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(32, &[whole(65536), whole(2)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(65536), whole(3072)])
    }

    /// So many bytes `offers` has; none if the numbers make no size.
    pub fn offers_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[whole(rows), whole(128)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("first", &[self.first], 0..=196608)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.projected.takes("projected", Self::projected_bytes(self.rows), 16)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 4)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.offers.takes("offers", Self::offers_bytes(self.rows), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "projected", self.projected.first(Self::projected_bytes(self.rows))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "offers", self.offers.first(Self::offers_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawGuess> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawGuess {
            rows: self.rows,
            first: self.first,
            input: ground.address(self.input)?,
            projected: ground.address(self.projected)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            matrix: ground.address(self.matrix)?,
            offers: ground.address(self.offers)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.guess)(&raw, queue) }, of.why)
    }
}

/// Choose the greatest FP32 score over the gathered vocabulary shards
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Winner {
    /// 1..=160
    pub rows: i32,
    /// 2..=4
    pub cards: i32,
    /// 4096..=131072
    pub columns: i32,
    /// read: u64 [cards][rows][columns / 4096][64], at a multiple of 8
    pub offers: Spot,
    /// written: i32 [rows], at a multiple of 4. smallest ID on ties, -1 on any invalid group
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawWinner {
    rows: i32,
    cards: i32,
    columns: i32,
    offers: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawWinner>() == 32 && std::mem::offset_of!(RawWinner, best) == 24);

impl Winner {
    pub const NAME: &'static str = "head_winner";

    /// So many bytes `offers` has; none if the numbers make no size.
    pub fn offers_bytes(cards: i32, rows: i32, columns: i32) -> Option<u64> {
        bytes(64, &[whole(cards), whole(rows), over(whole(columns), whole(4096)), whole(64)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("cards", &[self.cards], 2..=4)?;
        range("columns", &[self.columns], 4096..=131072)?;
        self.offers.takes("offers", Self::offers_bytes(self.cards, self.rows, self.columns), 8)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "offers", self.offers.first(Self::offers_bytes(self.cards, self.rows, self.columns))),
            (Use::Out, "best", self.best.first(Self::best_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawWinner> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawWinner {
            rows: self.rows,
            cards: self.cards,
            columns: self.columns,
            offers: ground.address(self.offers)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.winner)(&raw, queue) }, of.why)
    }
}

/// Scan signed QPN4, then score up to 64 candidates per row from FP16
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scan {
    /// 1..=8
    pub rows: i32,
    /// 62080..=248320
    pub columns: i32,
    /// 1..=248320
    pub live: i32,
    /// 0..=186240
    pub first: i32,
    /// 1..=16
    pub take: i32,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: u8 [columns][1088], at a multiple of 16
    pub panel: Spot,
    /// read: half [columns][2048], at a multiple of 16
    pub matrix: Spot,
    /// work space: u32 [8][320][8], at a multiple of 4
    pub partial: Spot,
    /// written: f32 [rows][take], at a multiple of 4
    pub scores: Spot,
    /// written: i32 [rows][take], at a multiple of 4
    pub ids: Spot,
}

#[repr(C)]
pub(crate) struct RawScan {
    rows: i32,
    columns: i32,
    live: i32,
    first: i32,
    take: i32,
    input: u64,
    panel: u64,
    matrix: u64,
    partial: u64,
    scores: u64,
    ids: u64,
}
const _: () = assert!(size_of::<RawScan>() == 72 && std::mem::offset_of!(RawScan, ids) == 64);

impl Scan {
    pub const NAME: &'static str = "head_scan";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `panel` has; none if the numbers make no size.
    pub fn panel_bytes(columns: i32) -> Option<u64> {
        bytes(8, &[whole(columns), whole(1088)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(2048)])
    }

    /// So many bytes `partial` has; none if the numbers make no size.
    pub fn partial_bytes() -> Option<u64> {
        bytes(32, &[whole(8), whole(320), whole(8)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, take: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(take)])
    }

    /// So many bytes `ids` has; none if the numbers make no size.
    pub fn ids_bytes(rows: i32, take: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(take)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8)?;
        range("columns", &[self.columns], 62080..=248320)?;
        range("live", &[self.live], 1..=248320)?;
        range("first", &[self.first], 0..=186240)?;
        range("take", &[self.take], 1..=16)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.panel.takes("panel", Self::panel_bytes(self.columns), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.columns), 16)?;
        self.partial.takes("partial", Self::partial_bytes(), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.take), 4)?;
        self.ids.takes("ids", Self::ids_bytes(self.rows, self.take), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "panel", self.panel.first(Self::panel_bytes(self.columns))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.columns))),
            (Use::Work, "partial", self.partial.first(Self::partial_bytes())),
            (Use::Out, "scores", self.scores.first(Self::scores_bytes(self.rows, self.take))),
            (Use::Out, "ids", self.ids.first(Self::ids_bytes(self.rows, self.take))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawScan> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawScan {
            rows: self.rows,
            columns: self.columns,
            live: self.live,
            first: self.first,
            take: self.take,
            input: ground.address(self.input)?,
            panel: ground.address(self.panel)?,
            matrix: ground.address(self.matrix)?,
            partial: ground.address(self.partial)?,
            scores: ground.address(self.scores)?,
            ids: ground.address(self.ids)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.scan)(&raw, queue) }, of.why)
    }
}

/// Nano's next word of up to sixteen rows over four cards in one launch: the greatest FP32 score, that of shortlist, links.tiles and winner to the last bit. Six-bit codes say which words cannot win, the others are multiplied in full, and the cards tell each other what they have
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoSift {
    /// 0..=3
    pub rank: i32,
    /// 1..=16
    pub rows: i32,
    /// 1..=4096
    pub count: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [123136], at a multiple of 16
    pub post0: Spot,
    /// read and written: u8 [123136], at a multiple of 16
    pub post1: Spot,
    /// read and written: u8 [123136], at a multiple of 16
    pub post2: Spot,
    /// read and written: u8 [123136], at a multiple of 16
    pub post3: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub ask: Spot,
    /// read: half [count][3072], at a multiple of 16
    pub input: Spot,
    /// read: u8 [65536][2304], at a multiple of 16. place p has the card's word 40503 p mod 65536, so that words beside each other are far apart; strips of eight, crates/layers/src/codes.rs
    pub codes: Spot,
    /// read: f32 [65536][2], at a multiple of 16. in the same order: of a word's codes, and the length of what they get wrong
    pub scales: Spot,
    /// read: half [65536][3072], at a multiple of 16. in the words' own order
    pub matrix: Spot,
    /// written: i32 [rows], at a multiple of 4. -1 if a score of the row is no number
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoSift {
    rank: i32,
    rows: i32,
    count: i32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    ask: u64,
    input: u64,
    codes: u64,
    scales: u64,
    matrix: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawNanoSift>() == 104 && std::mem::offset_of!(RawNanoSift, best) == 96);

impl NanoSift {
    pub const NAME: &'static str = "head_nano_sift";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post0` has; none if the numbers make no size.
    pub fn post0_bytes() -> Option<u64> {
        bytes(8, &[whole(123136)])
    }

    /// So many bytes `post1` has; none if the numbers make no size.
    pub fn post1_bytes() -> Option<u64> {
        bytes(8, &[whole(123136)])
    }

    /// So many bytes `post2` has; none if the numbers make no size.
    pub fn post2_bytes() -> Option<u64> {
        bytes(8, &[whole(123136)])
    }

    /// So many bytes `post3` has; none if the numbers make no size.
    pub fn post3_bytes() -> Option<u64> {
        bytes(8, &[whole(123136)])
    }

    /// So many bytes `ask` has; none if the numbers make no size.
    pub fn ask_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(count: i32) -> Option<u64> {
        bytes(16, &[whole(count), whole(3072)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(8, &[whole(65536), whole(2304)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(32, &[whole(65536), whole(2)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(65536), whole(3072)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        range("count", &[self.count], 1..=4096)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.ask.takes("ask", Self::ask_bytes(self.rows), 4)?;
        self.input.takes("input", Self::input_bytes(self.count), 16)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post0", self.post0.first(Self::post0_bytes())),
            (Use::InOut, "post1", self.post1.first(Self::post1_bytes())),
            (Use::InOut, "post2", self.post2.first(Self::post2_bytes())),
            (Use::InOut, "post3", self.post3.first(Self::post3_bytes())),
            (Use::In, "ask", self.ask.first(Self::ask_bytes(self.rows))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.count))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "best", self.best.first(Self::best_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoSift> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoSift {
            rank: self.rank,
            rows: self.rows,
            count: self.count,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            ask: ground.address(self.ask)?,
            input: ground.address(self.input)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            matrix: ground.address(self.matrix)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_sift)(&raw, queue) }, of.why)
    }
}

/// The next word of up to sixteen rows over four cards in one launch: the greatest FP32 score, that of greedy_half and links.qwen_best to the last bit. Six-bit codes say which words cannot win, the others are multiplied in full, and the cards tell each other what they have
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenSift {
    /// 0..=3
    pub rank: i32,
    /// 1..=16
    pub rows: i32,
    /// 80..=62080. of this card's that are words; the last card has some that are none
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [123136], at a multiple of 16
    pub post0: Spot,
    /// read and written: u8 [123136], at a multiple of 16
    pub post1: Spot,
    /// read and written: u8 [123136], at a multiple of 16
    pub post2: Spot,
    /// read and written: u8 [123136], at a multiple of 16
    pub post3: Spot,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: u8 [62080][1536], at a multiple of 16. of the card's words number 0, 80, 160 ... 62000, 1, 81 ...; strips of eight, crates/layers/src/codes.rs
    pub codes: Spot,
    /// read: f32 [62080][2], at a multiple of 16. in the same order: of a word's codes, and the length of what they get wrong
    pub scales: Spot,
    /// read: half [62080][2048], at a multiple of 16. in the words' own order
    pub matrix: Spot,
    /// written: i32 [rows], at a multiple of 4. -1 if a score of the row is no number
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenSift {
    rank: i32,
    rows: i32,
    columns: i32,
    state: u64,
    post0: u64,
    post1: u64,
    post2: u64,
    post3: u64,
    input: u64,
    codes: u64,
    scales: u64,
    matrix: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawQwenSift>() == 96 && std::mem::offset_of!(RawQwenSift, best) == 88);

impl QwenSift {
    pub const NAME: &'static str = "head_qwen_sift";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post0` has; none if the numbers make no size.
    pub fn post0_bytes() -> Option<u64> {
        bytes(8, &[whole(123136)])
    }

    /// So many bytes `post1` has; none if the numbers make no size.
    pub fn post1_bytes() -> Option<u64> {
        bytes(8, &[whole(123136)])
    }

    /// So many bytes `post2` has; none if the numbers make no size.
    pub fn post2_bytes() -> Option<u64> {
        bytes(8, &[whole(123136)])
    }

    /// So many bytes `post3` has; none if the numbers make no size.
    pub fn post3_bytes() -> Option<u64> {
        bytes(8, &[whole(123136)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(8, &[whole(62080), whole(1536)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(32, &[whole(62080), whole(2)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(62080), whole(2048)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("rows", &[self.rows], 1..=16)?;
        range("columns", &[self.columns], 80..=62080)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post0.takes("post0", Self::post0_bytes(), 16)?;
        self.post1.takes("post1", Self::post1_bytes(), 16)?;
        self.post2.takes("post2", Self::post2_bytes(), 16)?;
        self.post3.takes("post3", Self::post3_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post0", self.post0.first(Self::post0_bytes())),
            (Use::InOut, "post1", self.post1.first(Self::post1_bytes())),
            (Use::InOut, "post2", self.post2.first(Self::post2_bytes())),
            (Use::InOut, "post3", self.post3.first(Self::post3_bytes())),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "best", self.best.first(Self::best_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenSift> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenSift {
            rank: self.rank,
            rows: self.rows,
            columns: self.columns,
            state: ground.address(self.state)?,
            post0: ground.address(self.post0)?,
            post1: ground.address(self.post1)?,
            post2: ground.address(self.post2)?,
            post3: ground.address(self.post3)?,
            input: ground.address(self.input)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            matrix: ground.address(self.matrix)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_sift)(&raw, queue) }, of.why)
    }
}

/// The next word of up to sixteen rows on one card in one launch: the greatest FP32 score, that of greedy_half to the last bit. Six-bit codes say which words cannot win, the others are multiplied in full
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenSiftOne {
    /// 1..=16
    pub rows: i32,
    /// 80..=248320. live words; what lies behind them never wins
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// read and written: u8 [61696], at a multiple of 16
    pub post: Spot,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: u8 [248320][1536], at a multiple of 16. [block 0..80][quarter 0..4][own 0..776]: word = block + (own * 4 + quarter) * 80; strips of eight
    pub codes: Spot,
    /// read: f32 [248320][2], at a multiple of 16. in the same order: of a word's codes, and the length of what they get wrong
    pub scales: Spot,
    /// read: half [248320][2048], at a multiple of 16. in the words' own order
    pub matrix: Spot,
    /// written: i32 [rows], at a multiple of 4. -1 if a score of the row is no number
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenSiftOne {
    rows: i32,
    columns: i32,
    state: u64,
    post: u64,
    input: u64,
    codes: u64,
    scales: u64,
    matrix: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawQwenSiftOne>() == 64 && std::mem::offset_of!(RawQwenSiftOne, best) == 56);

impl QwenSiftOne {
    pub const NAME: &'static str = "head_qwen_sift_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `post` has; none if the numbers make no size.
    pub fn post_bytes() -> Option<u64> {
        bytes(8, &[whole(61696)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(8, &[whole(248320), whole(1536)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(32, &[whole(248320), whole(2)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(2048)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16)?;
        range("columns", &[self.columns], 80..=248320)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.post.takes("post", Self::post_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::InOut, "post", self.post.first(Self::post_bytes())),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "best", self.best.first(Self::best_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenSiftOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenSiftOne {
            rows: self.rows,
            columns: self.columns,
            state: ground.address(self.state)?,
            post: ground.address(self.post)?,
            input: ground.address(self.input)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            matrix: ground.address(self.matrix)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_sift_one)(&raw, queue) }, of.why)
    }
}

/// The next word of up to 64 rows on one card, reading six-bit codes once: exact FP32 score of greedy_half to the last bit
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenSiftWideOne {
    /// 1..=64
    pub rows: i32,
    /// 80..=248320. live words; what lies behind them never wins
    pub columns: i32,
    /// read and written: u8 [256], at a multiple of 16
    pub state: Spot,
    /// work space: u8 [8077312], at a multiple of 16. PageWide (128 KB) + looks[80][64][776] (7.58 MiB, only used for rows > 32)
    pub work: Spot,
    /// read: half [rows][2048], at a multiple of 16
    pub input: Spot,
    /// read: u8 [248320][1536], at a multiple of 16. [block 0..80][quarter 0..4][own 0..776]: word = block + (own * 4 + quarter) * 80; strips of eight
    pub codes: Spot,
    /// read: f32 [248320][2], at a multiple of 16. in the same order: of a word's codes, and the length of what they get wrong
    pub scales: Spot,
    /// read: half [248320][2048], at a multiple of 16. in the words' own order
    pub matrix: Spot,
    /// written: i32 [rows], at a multiple of 4. -1 if a score of the row is no number
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenSiftWideOne {
    rows: i32,
    columns: i32,
    state: u64,
    work: u64,
    input: u64,
    codes: u64,
    scales: u64,
    matrix: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawQwenSiftWideOne>() == 64 && std::mem::offset_of!(RawQwenSiftWideOne, best) == 56);

impl QwenSiftWideOne {
    pub const NAME: &'static str = "head_qwen_sift_wide_one";

    /// So many bytes `state` has; none if the numbers make no size.
    pub fn state_bytes() -> Option<u64> {
        bytes(8, &[whole(256)])
    }

    /// So many bytes `work` has; none if the numbers make no size.
    pub fn work_bytes() -> Option<u64> {
        bytes(8, &[whole(8077312)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2048)])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(8, &[whole(248320), whole(1536)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(32, &[whole(248320), whole(2)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(16, &[whole(248320), whole(2048)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=64)?;
        range("columns", &[self.columns], 80..=248320)?;
        self.state.takes("state", Self::state_bytes(), 16)?;
        self.work.takes("work", Self::work_bytes(), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.best.takes("best", Self::best_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::InOut, "state", self.state.first(Self::state_bytes())),
            (Use::Work, "work", self.work.first(Self::work_bytes())),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::Out, "best", self.best.first(Self::best_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenSiftWideOne> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenSiftWideOne {
            rows: self.rows,
            columns: self.columns,
            state: ground.address(self.state)?,
            work: ground.address(self.work)?,
            input: ground.address(self.input)?,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            matrix: ground.address(self.matrix)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Head, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_sift_wide_one)(&raw, queue) }, of.why)
    }
}
