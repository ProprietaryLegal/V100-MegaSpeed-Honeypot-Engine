// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/draw/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Draw {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    tiles: unsafe extern "C" fn(*const RawTiles, Handle) -> i32,
    choose: unsafe extern "C" fn(*const RawChoose, Handle) -> i32,
    pick: unsafe extern "C" fn(*const RawPick, Handle) -> i32,
    adjust: unsafe extern "C" fn(*const RawAdjust, Handle) -> i32,
    mask: unsafe extern "C" fn(*const RawMask, Handle) -> i32,
    logprobs: unsafe extern "C" fn(*const RawLogprobs, Handle) -> i32,
}

impl Draw {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "draw")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("draw", library.entry::<unsafe extern "C" fn() -> u64>("draw_doors")?(), 0x500311d454699820)?;
            Ok(Self {
                why: library.entry("draw_why")?,
                ready: library.entry("draw_open")?,
                tiles: library.entry("draw_tiles")?,
                choose: library.entry("draw_choose")?,
                pick: library.entry("draw_pick")?,
                adjust: library.entry("draw_adjust")?,
                mask: library.entry("draw_mask")?,
                logprobs: library.entry("draw_logprobs")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("draw_open", (self.ready)(queue), self.why) }
    }
}

/// Best 64 of each 4096 local columns, with global word numbers. One card before gathering
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tiles {
    /// 1..=160
    pub rows: i32,
    /// 1..=524288
    pub columns: i32,
    /// 1..=524288
    pub words: i32,
    /// 0..=524287
    pub first: i32,
    /// read: half [rows][columns], at a multiple of 16
    pub scores: Spot,
    /// written: u64 [rows][up(columns, 4096) / 4096][64], at a multiple of 8. ordered half key above inverted word number, 0 empty, all ones fault
    pub best: Spot,
}

#[repr(C)]
pub(crate) struct RawTiles {
    rows: i32,
    columns: i32,
    words: i32,
    first: i32,
    scores: u64,
    best: u64,
}
const _: () = assert!(size_of::<RawTiles>() == 32 && std::mem::offset_of!(RawTiles, best) == 24);

impl Tiles {
    pub const NAME: &'static str = "draw_tiles";

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(64, &[whole(rows), over(up(whole(columns), whole(4096)), whole(4096)), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 1..=524288)?;
        range("words", &[self.words], 1..=524288)?;
        range("first", &[self.first], 0..=524287)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.columns), 16)?;
        self.best.takes("best", Self::best_bytes(self.rows, self.columns), 8)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.rows, self.columns))),
            (Use::Out, "best", self.best.first(Self::best_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTiles> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTiles {
            rows: self.rows,
            columns: self.columns,
            words: self.words,
            first: self.first,
            scores: ground.address(self.scores)?,
            best: ground.address(self.best)?,
        })
    }

    pub(crate) fn go(&self, of: &Draw, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.tiles)(&raw, queue) }, of.why)
    }
}

/// Greedy or top_k 1 to 64. Draw from all cards' tiles together
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choose {
    /// 1..=160
    pub rows: i32,
    /// 1..=524288
    pub columns: i32,
    /// 1..=524288
    pub words: i32,
    /// 1..=4
    pub parts: i32,
    /// read: u64 [parts][rows][up(columns, 4096) / 4096][64], at a multiple of 8
    pub best: Spot,
    /// read: u32 [rows][8], at a multiple of 4
    pub dice: Spot,
    /// written: i32 [rows], at a multiple of 4. global word or -1 on fault
    pub drawn: Spot,
}

#[repr(C)]
pub(crate) struct RawChoose {
    rows: i32,
    columns: i32,
    words: i32,
    parts: i32,
    best: u64,
    dice: u64,
    drawn: u64,
}
const _: () = assert!(size_of::<RawChoose>() == 40 && std::mem::offset_of!(RawChoose, drawn) == 32);

impl Choose {
    pub const NAME: &'static str = "draw_choose";

    /// So many bytes `best` has; none if the numbers make no size.
    pub fn best_bytes(parts: i32, rows: i32, columns: i32) -> Option<u64> {
        bytes(64, &[whole(parts), whole(rows), over(up(whole(columns), whole(4096)), whole(4096)), whole(64)])
    }

    /// So many bytes `dice` has; none if the numbers make no size.
    pub fn dice_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `drawn` has; none if the numbers make no size.
    pub fn drawn_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 1..=524288)?;
        range("words", &[self.words], 1..=524288)?;
        range("parts", &[self.parts], 1..=4)?;
        self.best.takes("best", Self::best_bytes(self.parts, self.rows, self.columns), 8)?;
        self.dice.takes("dice", Self::dice_bytes(self.rows), 4)?;
        self.drawn.takes("drawn", Self::drawn_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "best", self.best.first(Self::best_bytes(self.parts, self.rows, self.columns))),
            (Use::In, "dice", self.dice.first(Self::dice_bytes(self.rows))),
            (Use::Out, "drawn", self.drawn.first(Self::drawn_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawChoose> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawChoose {
            rows: self.rows,
            columns: self.columns,
            words: self.words,
            parts: self.parts,
            best: ground.address(self.best)?,
            dice: ground.address(self.dice)?,
            drawn: ground.address(self.drawn)?,
        })
    }

    pub(crate) fn go(&self, of: &Draw, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.choose)(&raw, queue) }, of.why)
    }
}

/// Every setting, including unlimited top_k. Draw from gathered scores, each row by a team of blocks
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    /// 1..=160
    pub rows: i32,
    /// 1..=524288
    pub columns: i32,
    /// 1..=524288
    pub words: i32,
    /// 1..=4
    pub parts: i32,
    /// read: half [parts][rows][columns], at a multiple of 16
    pub scores: Spot,
    /// read: u32 [rows][8], at a multiple of 4
    pub dice: Spot,
    /// work space: u64 [(768 * rows) + 480], at a multiple of 8. what the blocks tell each other
    pub board: Spot,
    /// written: i32 [rows], at a multiple of 4. global word or -1 on fault
    pub drawn: Spot,
}

#[repr(C)]
pub(crate) struct RawPick {
    rows: i32,
    columns: i32,
    words: i32,
    parts: i32,
    scores: u64,
    dice: u64,
    board: u64,
    drawn: u64,
}
const _: () = assert!(size_of::<RawPick>() == 48 && std::mem::offset_of!(RawPick, drawn) == 40);

impl Pick {
    pub const NAME: &'static str = "draw_pick";

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(parts: i32, rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(parts), whole(rows), whole(columns)])
    }

    /// So many bytes `dice` has; none if the numbers make no size.
    pub fn dice_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `board` has; none if the numbers make no size.
    pub fn board_bytes(rows: i32) -> Option<u64> {
        bytes(64, &[plus(times(whole(768), whole(rows)), whole(480))])
    }

    /// So many bytes `drawn` has; none if the numbers make no size.
    pub fn drawn_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 1..=524288)?;
        range("words", &[self.words], 1..=524288)?;
        range("parts", &[self.parts], 1..=4)?;
        self.scores.takes("scores", Self::scores_bytes(self.parts, self.rows, self.columns), 16)?;
        self.dice.takes("dice", Self::dice_bytes(self.rows), 4)?;
        self.board.takes("board", Self::board_bytes(self.rows), 8)?;
        self.drawn.takes("drawn", Self::drawn_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.parts, self.rows, self.columns))),
            (Use::In, "dice", self.dice.first(Self::dice_bytes(self.rows))),
            (Use::Work, "board", self.board.first(Self::board_bytes(self.rows))),
            (Use::Out, "drawn", self.drawn.first(Self::drawn_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPick> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPick {
            rows: self.rows,
            columns: self.columns,
            words: self.words,
            parts: self.parts,
            scores: ground.address(self.scores)?,
            dice: ground.address(self.dice)?,
            board: ground.address(self.board)?,
            drawn: ground.address(self.drawn)?,
        })
    }

    pub(crate) fn go(&self, of: &Draw, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.pick)(&raw, queue) }, of.why)
    }
}

/// One sparse change per row and word, before the mask. Add bias, apply repetition, subtract frequency and presence
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adjust {
    /// 1..=160
    pub rows: i32,
    /// 1..=524288
    pub columns: i32,
    /// 1..=524288
    pub words: i32,
    /// 0..=524287
    pub first: i32,
    /// 1..=83886080
    pub count: i32,
    /// read: u32 [count][5], at a multiple of 4. sorted unique (row, global word), then bias, repetition, total debit as f32 bits
    pub changes: Spot,
    /// read and written: half [rows][columns], at a multiple of 16
    pub scores: Spot,
}

#[repr(C)]
pub(crate) struct RawAdjust {
    rows: i32,
    columns: i32,
    words: i32,
    first: i32,
    count: i32,
    changes: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawAdjust>() == 40 && std::mem::offset_of!(RawAdjust, scores) == 32);

impl Adjust {
    pub const NAME: &'static str = "draw_adjust";

    /// So many bytes `changes` has; none if the numbers make no size.
    pub fn changes_bytes(count: i32) -> Option<u64> {
        bytes(32, &[whole(count), whole(5)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 1..=524288)?;
        range("words", &[self.words], 1..=524288)?;
        range("first", &[self.first], 0..=524287)?;
        range("count", &[self.count], 1..=83886080)?;
        self.changes.takes("changes", Self::changes_bytes(self.count), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "changes", self.changes.first(Self::changes_bytes(self.count))),
            (Use::InOut, "scores", self.scores.first(Self::scores_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawAdjust> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawAdjust {
            rows: self.rows,
            columns: self.columns,
            words: self.words,
            first: self.first,
            count: self.count,
            changes: ground.address(self.changes)?,
            scores: ground.address(self.scores)?,
        })
    }

    pub(crate) fn go(&self, of: &Draw, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.adjust)(&raw, queue) }, of.why)
    }
}

/// Forbid unmarked words on the listed rows. A zero bit sets the score to minus infinity without hiding faults
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mask {
    /// 1..=160
    pub rows: i32,
    /// 1..=524288
    pub columns: i32,
    /// 1..=524288
    pub words: i32,
    /// 0..=524287
    pub first: i32,
    /// 1..=160
    pub count: i32,
    /// read: u32 [count], at a multiple of 4. strictly increasing row numbers
    pub which: Spot,
    /// read: u64 [count][up(words, 64) / 64], at a multiple of 8. bit 0 is the first word
    pub allowed: Spot,
    /// read and written: half [rows][columns], at a multiple of 16
    pub scores: Spot,
}

#[repr(C)]
pub(crate) struct RawMask {
    rows: i32,
    columns: i32,
    words: i32,
    first: i32,
    count: i32,
    which: u64,
    allowed: u64,
    scores: u64,
}
const _: () = assert!(size_of::<RawMask>() == 48 && std::mem::offset_of!(RawMask, scores) == 40);

impl Mask {
    pub const NAME: &'static str = "draw_mask";

    /// So many bytes `which` has; none if the numbers make no size.
    pub fn which_bytes(count: i32) -> Option<u64> {
        bytes(32, &[whole(count)])
    }

    /// So many bytes `allowed` has; none if the numbers make no size.
    pub fn allowed_bytes(count: i32, words: i32) -> Option<u64> {
        bytes(64, &[whole(count), over(up(whole(words), whole(64)), whole(64))])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 1..=524288)?;
        range("words", &[self.words], 1..=524288)?;
        range("first", &[self.first], 0..=524287)?;
        range("count", &[self.count], 1..=160)?;
        self.which.takes("which", Self::which_bytes(self.count), 4)?;
        self.allowed.takes("allowed", Self::allowed_bytes(self.count, self.words), 8)?;
        self.scores.takes("scores", Self::scores_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "which", self.which.first(Self::which_bytes(self.count))),
            (Use::In, "allowed", self.allowed.first(Self::allowed_bytes(self.count, self.words))),
            (Use::InOut, "scores", self.scores.first(Self::scores_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawMask> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawMask {
            rows: self.rows,
            columns: self.columns,
            words: self.words,
            first: self.first,
            count: self.count,
            which: ground.address(self.which)?,
            allowed: ground.address(self.allowed)?,
            scores: ground.address(self.scores)?,
        })
    }

    pub(crate) fn go(&self, of: &Draw, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.mask)(&raw, queue) }, of.why)
    }
}

/// Drawn word then the best requested alternatives, in decreasing score order, for listed rows only
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Logprobs {
    /// 1..=160
    pub rows: i32,
    /// 1..=524288
    pub columns: i32,
    /// 1..=524288
    pub words: i32,
    /// 1..=4
    pub parts: i32,
    /// 1..=160
    pub count: i32,
    /// read: u32 [count][3], at a multiple of 4. row, n in 0..=20, basis (0 drawn distribution, 1 full eligible distribution)
    pub requests: Spot,
    /// read: half [parts][rows][columns], at a multiple of 16
    pub scores: Spot,
    /// read: u32 [rows][8], at a multiple of 4
    pub dice: Spot,
    /// read: i32 [rows], at a multiple of 4
    pub drawn: Spot,
    /// written: u32 [count][21][2], at a multiple of 4. i32 global word, f32 natural log. Unused (-1,-inf), fault in slot zero (-1,-inf)
    pub logs: Spot,
}

#[repr(C)]
pub(crate) struct RawLogprobs {
    rows: i32,
    columns: i32,
    words: i32,
    parts: i32,
    count: i32,
    requests: u64,
    scores: u64,
    dice: u64,
    drawn: u64,
    logs: u64,
}
const _: () = assert!(size_of::<RawLogprobs>() == 64 && std::mem::offset_of!(RawLogprobs, logs) == 56);

impl Logprobs {
    pub const NAME: &'static str = "draw_logprobs";

    /// So many bytes `requests` has; none if the numbers make no size.
    pub fn requests_bytes(count: i32) -> Option<u64> {
        bytes(32, &[whole(count), whole(3)])
    }

    /// So many bytes `scores` has; none if the numbers make no size.
    pub fn scores_bytes(parts: i32, rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(parts), whole(rows), whole(columns)])
    }

    /// So many bytes `dice` has; none if the numbers make no size.
    pub fn dice_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(8)])
    }

    /// So many bytes `drawn` has; none if the numbers make no size.
    pub fn drawn_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `logs` has; none if the numbers make no size.
    pub fn logs_bytes(count: i32) -> Option<u64> {
        bytes(32, &[whole(count), whole(21), whole(2)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=160)?;
        range("columns", &[self.columns], 1..=524288)?;
        range("words", &[self.words], 1..=524288)?;
        range("parts", &[self.parts], 1..=4)?;
        range("count", &[self.count], 1..=160)?;
        self.requests.takes("requests", Self::requests_bytes(self.count), 4)?;
        self.scores.takes("scores", Self::scores_bytes(self.parts, self.rows, self.columns), 16)?;
        self.dice.takes("dice", Self::dice_bytes(self.rows), 4)?;
        self.drawn.takes("drawn", Self::drawn_bytes(self.rows), 4)?;
        self.logs.takes("logs", Self::logs_bytes(self.count), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "requests", self.requests.first(Self::requests_bytes(self.count))),
            (Use::In, "scores", self.scores.first(Self::scores_bytes(self.parts, self.rows, self.columns))),
            (Use::In, "dice", self.dice.first(Self::dice_bytes(self.rows))),
            (Use::In, "drawn", self.drawn.first(Self::drawn_bytes(self.rows))),
            (Use::Out, "logs", self.logs.first(Self::logs_bytes(self.count))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLogprobs> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLogprobs {
            rows: self.rows,
            columns: self.columns,
            words: self.words,
            parts: self.parts,
            count: self.count,
            requests: ground.address(self.requests)?,
            scores: ground.address(self.scores)?,
            dice: ground.address(self.dice)?,
            drawn: ground.address(self.drawn)?,
            logs: ground.address(self.logs)?,
        })
    }

    pub(crate) fn go(&self, of: &Draw, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.logprobs)(&raw, queue) }, of.why)
    }
}
