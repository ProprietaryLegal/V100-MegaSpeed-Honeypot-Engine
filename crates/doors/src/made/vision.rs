// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/vision/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Vision {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    patch: unsafe extern "C" fn(*const RawPatch, Handle) -> i32,
    dense: unsafe extern "C" fn(*const RawDense, Handle) -> i32,
    start: unsafe extern "C" fn(*const RawStart, Handle) -> i32,
    center: unsafe extern "C" fn(*const RawCenter, Handle) -> i32,
    turn: unsafe extern "C" fn(*const RawTurn, Handle) -> i32,
    attend: unsafe extern "C" fn(*const RawAttend, Handle) -> i32,
    add: unsafe extern "C" fn(*const RawAdd, Handle) -> i32,
    gelu: unsafe extern "C" fn(*const RawGelu, Handle) -> i32,
    shuffle: unsafe extern "C" fn(*const RawShuffle, Handle) -> i32,
    put: unsafe extern "C" fn(*const RawPut, Handle) -> i32,
    flash_patch: unsafe extern "C" fn(*const RawFlashPatch, Handle) -> i32,
    flash_center: unsafe extern "C" fn(*const RawFlashCenter, Handle) -> i32,
    flash_split: unsafe extern "C" fn(*const RawFlashSplit, Handle) -> i32,
    flash_attend: unsafe extern "C" fn(*const RawFlashAttend, Handle) -> i32,
    flash_add: unsafe extern "C" fn(*const RawFlashAdd, Handle) -> i32,
    flash_gate: unsafe extern "C" fn(*const RawFlashGate, Handle) -> i32,
    flash_cells: unsafe extern "C" fn(*const RawFlashCells, Handle) -> i32,
    flash_widen: unsafe extern "C" fn(*const RawFlashWiden, Handle) -> i32,
    flash_rows: unsafe extern "C" fn(*const RawFlashRows, Handle) -> i32,
    flash_frame: unsafe extern "C" fn(*const RawFlashFrame, Handle) -> i32,
    flash_over: unsafe extern "C" fn(*const RawFlashOver, Handle) -> i32,
    qwen_patch: unsafe extern "C" fn(*const RawQwenPatch, Handle) -> i32,
    qwen_center: unsafe extern "C" fn(*const RawQwenCenter, Handle) -> i32,
    qwen_dense: unsafe extern "C" fn(*const RawQwenDense, Handle) -> i32,
    qwen_turn: unsafe extern "C" fn(*const RawQwenTurn, Handle) -> i32,
    qwen_attend: unsafe extern "C" fn(*const RawQwenAttend, Handle) -> i32,
    qwen_add: unsafe extern "C" fn(*const RawQwenAdd, Handle) -> i32,
    qwen_over: unsafe extern "C" fn(*const RawQwenOver, Handle) -> i32,
}

impl Vision {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "vision")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("vision", library.entry::<unsafe extern "C" fn() -> u64>("vision_doors")?(), 0x17078a54d04302c8)?;
            Ok(Self {
                why: library.entry("vision_why")?,
                ready: library.entry("vision_open")?,
                patch: library.entry("vision_patch")?,
                dense: library.entry("vision_dense")?,
                start: library.entry("vision_start")?,
                center: library.entry("vision_center")?,
                turn: library.entry("vision_turn")?,
                attend: library.entry("vision_attend")?,
                add: library.entry("vision_add")?,
                gelu: library.entry("vision_gelu")?,
                shuffle: library.entry("vision_shuffle")?,
                put: library.entry("vision_put")?,
                flash_patch: library.entry("vision_flash_patch")?,
                flash_center: library.entry("vision_flash_center")?,
                flash_split: library.entry("vision_flash_split")?,
                flash_attend: library.entry("vision_flash_attend")?,
                flash_add: library.entry("vision_flash_add")?,
                flash_gate: library.entry("vision_flash_gate")?,
                flash_cells: library.entry("vision_flash_cells")?,
                flash_widen: library.entry("vision_flash_widen")?,
                flash_rows: library.entry("vision_flash_rows")?,
                flash_frame: library.entry("vision_flash_frame")?,
                flash_over: library.entry("vision_flash_over")?,
                qwen_patch: library.entry("vision_qwen_patch")?,
                qwen_center: library.entry("vision_qwen_center")?,
                qwen_dense: library.entry("vision_qwen_dense")?,
                qwen_turn: library.entry("vision_qwen_turn")?,
                qwen_attend: library.entry("vision_qwen_attend")?,
                qwen_add: library.entry("vision_qwen_add")?,
                qwen_over: library.entry("vision_qwen_over")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("vision_open", (self.ready)(queue), self.why) }
    }
}

/// Repeat planar RGB, project exact signed numerators and divide by 255 in float
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Patch {
    /// 4..=16384
    pub rows: i32,
    /// read: u8 [rows][588], at a multiple of 16
    pub input: Spot,
    /// read: half [1536][1176], at a multiple of 16
    pub weight: Spot,
    /// written: f32 [rows][1536], at a multiple of 4
    pub past: Spot,
}

#[repr(C)]
pub(crate) struct RawPatch {
    rows: i32,
    input: u64,
    weight: u64,
    past: u64,
}
const _: () = assert!(size_of::<RawPatch>() == 32 && std::mem::offset_of!(RawPatch, past) == 24);

impl Patch {
    pub const NAME: &'static str = "vision_patch";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(588)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(1536), whole(1176)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1536)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=16384)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::Out, "past", self.past.first(Self::past_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPatch> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPatch {
            rows: self.rows,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            past: ground.address(self.past)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.patch)(&raw, queue) }, of.why)
    }
}

/// FP16 rows times transposed FP16 weights. QKV with bias, feed-forward up, adapter and projection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dense {
    /// 1..=16384
    pub rows: i32,
    /// 1536..=6144
    pub width: i32,
    /// 4096..=8960
    pub columns: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][width], at a multiple of 16
    pub weight: Spot,
    /// read: half [columns], at a multiple of 16; may be missing. only QKV
    pub bias: Option<Spot>,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawDense {
    rows: i32,
    width: i32,
    columns: i32,
    input: u64,
    weight: u64,
    bias: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawDense>() == 48 && std::mem::offset_of!(RawDense, output) == 40);

impl Dense {
    pub const NAME: &'static str = "vision_dense";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(width)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("width", &[self.width], 1536..=6144)?;
        range("columns", &[self.columns], 4096..=8960)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.columns, self.width), 16)?;
        self.bias.map_or(Ok(()), |spot| spot.takes("bias", Self::bias_bytes(self.columns), 16))?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes(self.columns, self.width)))),
            self.bias.map(|spot| (Use::In, "bias", spot.first(Self::bias_bytes(self.columns)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawDense> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawDense {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: self.bias.map_or(Ok(0), |spot| ground.address(spot))?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.dense)(&raw, queue) }, of.why)
    }
}

/// Add the four position taps to projected patches and apply the first affine LayerNorm
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Start {
    /// 4..=16384
    pub rows: i32,
    /// read: half [1024][1536], at a multiple of 16
    pub table: Spot,
    /// read: i32 [rows][4], at a multiple of 4
    pub index: Spot,
    /// read: f32 [rows][4], at a multiple of 4
    pub share: Spot,
    /// read: half [1536], at a multiple of 16
    pub weight: Spot,
    /// read: half [1536], at a multiple of 16
    pub bias: Spot,
    /// read and written: f32 [rows][1536], at a multiple of 4
    pub past: Spot,
}

#[repr(C)]
pub(crate) struct RawStart {
    rows: i32,
    table: u64,
    index: u64,
    share: u64,
    weight: u64,
    bias: u64,
    past: u64,
}
const _: () = assert!(size_of::<RawStart>() == 56 && std::mem::offset_of!(RawStart, past) == 48);

impl Start {
    pub const NAME: &'static str = "vision_start";

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(1536)])
    }

    /// So many bytes `index` has; none if the numbers make no size.
    pub fn index_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `share` has; none if the numbers make no size.
    pub fn share_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(1536)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(1536)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1536)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=16384)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.index.takes("index", Self::index_bytes(self.rows), 4)?;
        self.share.takes("share", Self::share_bytes(self.rows), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::In, "index", self.index.first(Self::index_bytes(self.rows))),
            (Use::In, "share", self.share.first(Self::share_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::InOut, "past", self.past.first(Self::past_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawStart> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawStart {
            rows: self.rows,
            table: ground.address(self.table)?,
            index: ground.address(self.index)?,
            share: ground.address(self.share)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            past: ground.address(self.past)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.start)(&raw, queue) }, of.why)
    }
}

/// Affine LayerNorm of the FP32 residual, population variance and epsilon 1e-5
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Center {
    /// 4..=16384
    pub rows: i32,
    /// read: f32 [rows][1536], at a multiple of 4
    pub past: Spot,
    /// read: half [1536], at a multiple of 16
    pub weight: Spot,
    /// read: half [1536], at a multiple of 16
    pub bias: Spot,
    /// written: half [rows][1536], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawCenter {
    rows: i32,
    past: u64,
    weight: u64,
    bias: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawCenter>() == 40 && std::mem::offset_of!(RawCenter, output) == 32);

impl Center {
    pub const NAME: &'static str = "vision_center";

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1536)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(1536)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(1536)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1536)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=16384)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "past", self.past.first(Self::past_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawCenter> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawCenter {
            rows: self.rows,
            past: ground.address(self.past)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.center)(&raw, queue) }, of.why)
    }
}

/// Two-axis RoPE on Q and K, pairing the first and last 48 values of each head
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turn {
    /// 4..=16384
    pub rows: i32,
    /// read: f32 [rows][2][48], at a multiple of 4. cos then sin
    pub angles: Spot,
    /// read and written: half [rows][3][16][96], at a multiple of 16
    pub qkv: Spot,
}

#[repr(C)]
pub(crate) struct RawTurn {
    rows: i32,
    angles: u64,
    qkv: u64,
}
const _: () = assert!(size_of::<RawTurn>() == 24 && std::mem::offset_of!(RawTurn, qkv) == 16);

impl Turn {
    pub const NAME: &'static str = "vision_turn";

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(2), whole(48)])
    }

    /// So many bytes `qkv` has; none if the numbers make no size.
    pub fn qkv_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3), whole(16), whole(96)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=16384)?;
        self.angles.takes("angles", Self::angles_bytes(self.rows), 4)?;
        self.qkv.takes("qkv", Self::qkv_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.rows))),
            (Use::InOut, "qkv", self.qkv.first(Self::qkv_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTurn> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTurn {
            rows: self.rows,
            angles: ground.address(self.angles)?,
            qkv: ground.address(self.qkv)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.turn)(&raw, queue) }, of.why)
    }
}

/// Bidirectional attention. Each tile takes up to 64 queries of one window or one picture
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attend {
    /// 4..=16384
    pub rows: i32,
    /// 1..=4096
    pub tiles: i32,
    /// read: i32 [tiles][3], at a multiple of 4. first query, first key, exclusive end of keys and queries
    pub spans: Spot,
    /// read: half [rows][3][16][96], at a multiple of 32
    pub qkv: Spot,
    /// written: half [rows][1536], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawAttend {
    rows: i32,
    tiles: i32,
    spans: u64,
    qkv: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawAttend>() == 32 && std::mem::offset_of!(RawAttend, output) == 24);

impl Attend {
    pub const NAME: &'static str = "vision_attend";

    /// So many bytes `spans` has; none if the numbers make no size.
    pub fn spans_bytes(tiles: i32) -> Option<u64> {
        bytes(32, &[whole(tiles), whole(3)])
    }

    /// So many bytes `qkv` has; none if the numbers make no size.
    pub fn qkv_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3), whole(16), whole(96)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1536)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=16384)?;
        range("tiles", &[self.tiles], 1..=4096)?;
        self.spans.takes("spans", Self::spans_bytes(self.tiles), 4)?;
        self.qkv.takes("qkv", Self::qkv_bytes(self.rows), 32)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "spans", self.spans.first(Self::spans_bytes(self.tiles))),
            (Use::In, "qkv", self.qkv.first(Self::qkv_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawAttend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawAttend {
            rows: self.rows,
            tiles: self.tiles,
            spans: ground.address(self.spans)?,
            qkv: ground.address(self.qkv)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.attend)(&raw, queue) }, of.why)
    }
}

/// Attention output or feed-forward down projection, bias and residual addition, all in FP32
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Add {
    /// 1..=16384
    pub rows: i32,
    /// 1536..=8960. 1536 or 8960
    pub width: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [1536][width], at a multiple of 16
    pub weight: Spot,
    /// read: half [1536], at a multiple of 16
    pub bias: Spot,
    /// read and written: f32 [rows][1536], at a multiple of 4
    pub past: Spot,
}

#[repr(C)]
pub(crate) struct RawAdd {
    rows: i32,
    width: i32,
    input: u64,
    weight: u64,
    bias: u64,
    past: u64,
}
const _: () = assert!(size_of::<RawAdd>() == 40 && std::mem::offset_of!(RawAdd, past) == 32);

impl Add {
    pub const NAME: &'static str = "vision_add";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(1536), whole(width)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(1536)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1536)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("width", &[self.width], 1536..=8960)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.width), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes(self.width))),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::InOut, "past", self.past.first(Self::past_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawAdd> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawAdd {
            rows: self.rows,
            width: self.width,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            past: ground.address(self.past)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.add)(&raw, queue) }, of.why)
    }
}

/// Add the feed-forward bias if present and apply erf GELU
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gelu {
    /// 1..=4096
    pub rows: i32,
    /// 4096..=8960. 4096 adapter, 8960 feed-forward
    pub width: i32,
    /// read: half [width], at a multiple of 16; may be missing. only feed-forward
    pub bias: Option<Spot>,
    /// read and written: half [rows][width], at a multiple of 16
    pub values: Spot,
}

#[repr(C)]
pub(crate) struct RawGelu {
    rows: i32,
    width: i32,
    bias: u64,
    values: u64,
}
const _: () = assert!(size_of::<RawGelu>() == 24 && std::mem::offset_of!(RawGelu, values) == 16);

impl Gelu {
    pub const NAME: &'static str = "vision_gelu";

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(width)])
    }

    /// So many bytes `values` has; none if the numbers make no size.
    pub fn values_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 4096..=8960)?;
        self.bias.map_or(Ok(()), |spot| spot.takes("bias", Self::bias_bytes(self.width), 16))?;
        self.values.takes("values", Self::values_bytes(self.rows, self.width), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.bias.map(|spot| (Use::In, "bias", spot.first(Self::bias_bytes(self.width)))),
            Some((Use::InOut, "values", self.values.first(Self::values_bytes(self.rows, self.width)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawGelu> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawGelu {
            rows: self.rows,
            width: self.width,
            bias: self.bias.map_or(Ok(0), |spot| ground.address(spot))?,
            values: ground.address(self.values)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.gelu)(&raw, queue) }, of.why)
    }
}

/// Gather the four window rows of each raster cell, interleaved by channel
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shuffle {
    /// 1..=4096
    pub cells: i32,
    /// read: i32 [cells][4], at a multiple of 4. top left, top right, bottom left, bottom right
    pub source: Spot,
    /// read: half [cells][4][1536], at a multiple of 16
    pub input: Spot,
    /// written: half [cells][6144], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawShuffle {
    cells: i32,
    source: u64,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawShuffle>() == 32 && std::mem::offset_of!(RawShuffle, output) == 24);

impl Shuffle {
    pub const NAME: &'static str = "vision_shuffle";

    /// So many bytes `source` has; none if the numbers make no size.
    pub fn source_bytes(cells: i32) -> Option<u64> {
        bytes(32, &[whole(cells), whole(4)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(cells: i32) -> Option<u64> {
        bytes(16, &[whole(cells), whole(4), whole(1536)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(cells: i32) -> Option<u64> {
        bytes(16, &[whole(cells), whole(6144)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("cells", &[self.cells], 1..=4096)?;
        self.source.takes("source", Self::source_bytes(self.cells), 4)?;
        self.input.takes("input", Self::input_bytes(self.cells), 16)?;
        self.output.takes("output", Self::output_bytes(self.cells), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "source", self.source.first(Self::source_bytes(self.cells))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.cells))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.cells))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawShuffle> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawShuffle {
            cells: self.cells,
            source: ground.address(self.source)?,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.shuffle)(&raw, queue) }, of.why)
    }
}

/// Replace exactly the image rows of the prompt after table normalization
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Put {
    /// 1..=4096
    pub rows: i32,
    /// 1..=4096
    pub cells: i32,
    /// read: i32 [rows], at a multiple of 4. raster cell in the batch, -1 leaves a word alone
    pub source: Spot,
    /// read: half [cells][6656], at a multiple of 16
    pub features: Spot,
    /// read and written: half [rows][6656], at a multiple of 16
    pub past: Spot,
}

#[repr(C)]
pub(crate) struct RawPut {
    rows: i32,
    cells: i32,
    source: u64,
    features: u64,
    past: u64,
}
const _: () = assert!(size_of::<RawPut>() == 32 && std::mem::offset_of!(RawPut, past) == 24);

impl Put {
    pub const NAME: &'static str = "vision_put";

    /// So many bytes `source` has; none if the numbers make no size.
    pub fn source_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `features` has; none if the numbers make no size.
    pub fn features_bytes(cells: i32) -> Option<u64> {
        bytes(16, &[whole(cells), whole(6656)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("cells", &[self.cells], 1..=4096)?;
        self.source.takes("source", Self::source_bytes(self.rows), 4)?;
        self.features.takes("features", Self::features_bytes(self.cells), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "source", self.source.first(Self::source_bytes(self.rows))),
            (Use::In, "features", self.features.first(Self::features_bytes(self.cells))),
            (Use::InOut, "past", self.past.first(Self::past_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPut> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPut {
            rows: self.rows,
            cells: self.cells,
            source: ground.address(self.source)?,
            features: ground.address(self.features)?,
            past: ground.address(self.past)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.put)(&raw, queue) }, of.why)
    }
}

/// Planar RGB bytes as signed numerators, projected and divided by 255 in FP32
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashPatch {
    /// 1..=9216
    pub rows: i32,
    /// read: u8 [rows][588], at a multiple of 16
    pub input: Spot,
    /// read: half [1024][588], at a multiple of 4
    pub weight: Spot,
    /// read: half [1024], at a multiple of 16
    pub bias: Spot,
    /// written: f32 [rows][1024], at a multiple of 4
    pub past: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashPatch {
    rows: i32,
    input: u64,
    weight: u64,
    bias: u64,
    past: u64,
}
const _: () = assert!(size_of::<RawFlashPatch>() == 40 && std::mem::offset_of!(RawFlashPatch, past) == 32);

impl FlashPatch {
    pub const NAME: &'static str = "vision_flash_patch";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(588)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(1024), whole(588)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(1024)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1024)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=9216)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 4)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::Out, "past", self.past.first(Self::past_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashPatch> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashPatch {
            rows: self.rows,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            past: ground.address(self.past)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_patch)(&raw, queue) }, of.why)
    }
}

/// RMS norm of the FP32 residual, epsilon 1e-6
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashCenter {
    /// 1..=9216
    pub rows: i32,
    /// 0..=9215
    pub first: i32,
    /// 1..=9216
    pub all: i32,
    /// read: f32 [rows][1024], at a multiple of 4
    pub past: Spot,
    /// read: half [1024], at a multiple of 16
    pub weight: Spot,
    /// written: half [all][1024], at a multiple of 16
    pub out0: Spot,
    /// written: half [all][1024], at a multiple of 16; may be missing
    pub out1: Option<Spot>,
    /// written: half [all][1024], at a multiple of 16; may be missing
    pub out2: Option<Spot>,
    /// written: half [all][1024], at a multiple of 16; may be missing
    pub out3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawFlashCenter {
    rows: i32,
    first: i32,
    all: i32,
    past: u64,
    weight: u64,
    out0: u64,
    out1: u64,
    out2: u64,
    out3: u64,
}
const _: () = assert!(size_of::<RawFlashCenter>() == 64 && std::mem::offset_of!(RawFlashCenter, out3) == 56);

impl FlashCenter {
    pub const NAME: &'static str = "vision_flash_center";

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1024)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(1024)])
    }

    /// So many bytes `out0` has; none if the numbers make no size.
    pub fn out0_bytes(all: i32) -> Option<u64> {
        bytes(16, &[whole(all), whole(1024)])
    }

    /// So many bytes `out1` has; none if the numbers make no size.
    pub fn out1_bytes(all: i32) -> Option<u64> {
        bytes(16, &[whole(all), whole(1024)])
    }

    /// So many bytes `out2` has; none if the numbers make no size.
    pub fn out2_bytes(all: i32) -> Option<u64> {
        bytes(16, &[whole(all), whole(1024)])
    }

    /// So many bytes `out3` has; none if the numbers make no size.
    pub fn out3_bytes(all: i32) -> Option<u64> {
        bytes(16, &[whole(all), whole(1024)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=9216)?;
        range("first", &[self.first], 0..=9215)?;
        range("all", &[self.all], 1..=9216)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.out0.takes("out0", Self::out0_bytes(self.all), 16)?;
        self.out1.map_or(Ok(()), |spot| spot.takes("out1", Self::out1_bytes(self.all), 16))?;
        self.out2.map_or(Ok(()), |spot| spot.takes("out2", Self::out2_bytes(self.all), 16))?;
        self.out3.map_or(Ok(()), |spot| spot.takes("out3", Self::out3_bytes(self.all), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "past", self.past.first(Self::past_bytes(self.rows)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes()))),
            Some((Use::Out, "out0", self.out0.first(Self::out0_bytes(self.all)))),
            self.out1.map(|spot| (Use::Out, "out1", spot.first(Self::out1_bytes(self.all)))),
            self.out2.map(|spot| (Use::Out, "out2", spot.first(Self::out2_bytes(self.all)))),
            self.out3.map(|spot| (Use::Out, "out3", spot.first(Self::out3_bytes(self.all)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashCenter> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashCenter {
            rows: self.rows,
            first: self.first,
            all: self.all,
            past: ground.address(self.past)?,
            weight: ground.address(self.weight)?,
            out0: ground.address(self.out0)?,
            out1: self.out1.map_or(Ok(0), |spot| ground.address(spot))?,
            out2: self.out2.map_or(Ok(0), |spot| ground.address(spot))?,
            out3: self.out3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_center)(&raw, queue) }, of.why)
    }
}

/// Q, K and V with their bias; Q and K turned by a patch's line and column. K and V go to every card
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashSplit {
    /// 1..=9216
    pub rows: i32,
    /// 0..=9215
    pub first: i32,
    /// 1..=9216
    pub all: i32,
    /// 1..=3072. patches in a line
    pub columns: i32,
    /// 1..=3072. the larger of lines and columns
    pub places: i32,
    /// read: half [rows][1024], at a multiple of 16
    pub input: Spot,
    /// read: half [3072][1024], at a multiple of 16
    pub weight: Spot,
    /// read: half [3072], at a multiple of 16
    pub bias: Spot,
    /// read: f32 [places][2][16], at a multiple of 4. cosines, then sines, for a line's or a column's number
    pub angles: Spot,
    /// written: half [rows][16][64], at a multiple of 16
    pub q: Spot,
    /// written: half [all][2][16][64], at a multiple of 16
    pub kv0: Spot,
    /// written: half [all][2][16][64], at a multiple of 16; may be missing
    pub kv1: Option<Spot>,
    /// written: half [all][2][16][64], at a multiple of 16; may be missing
    pub kv2: Option<Spot>,
    /// written: half [all][2][16][64], at a multiple of 16; may be missing
    pub kv3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawFlashSplit {
    rows: i32,
    first: i32,
    all: i32,
    columns: i32,
    places: i32,
    input: u64,
    weight: u64,
    bias: u64,
    angles: u64,
    q: u64,
    kv0: u64,
    kv1: u64,
    kv2: u64,
    kv3: u64,
}
const _: () = assert!(size_of::<RawFlashSplit>() == 96 && std::mem::offset_of!(RawFlashSplit, kv3) == 88);

impl FlashSplit {
    pub const NAME: &'static str = "vision_flash_split";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1024)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(3072), whole(1024)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(3072)])
    }

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(places: i32) -> Option<u64> {
        bytes(32, &[whole(places), whole(2), whole(16)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(64)])
    }

    /// So many bytes `kv0` has; none if the numbers make no size.
    pub fn kv0_bytes(all: i32) -> Option<u64> {
        bytes(16, &[whole(all), whole(2), whole(16), whole(64)])
    }

    /// So many bytes `kv1` has; none if the numbers make no size.
    pub fn kv1_bytes(all: i32) -> Option<u64> {
        bytes(16, &[whole(all), whole(2), whole(16), whole(64)])
    }

    /// So many bytes `kv2` has; none if the numbers make no size.
    pub fn kv2_bytes(all: i32) -> Option<u64> {
        bytes(16, &[whole(all), whole(2), whole(16), whole(64)])
    }

    /// So many bytes `kv3` has; none if the numbers make no size.
    pub fn kv3_bytes(all: i32) -> Option<u64> {
        bytes(16, &[whole(all), whole(2), whole(16), whole(64)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=9216)?;
        range("first", &[self.first], 0..=9215)?;
        range("all", &[self.all], 1..=9216)?;
        range("columns", &[self.columns], 1..=3072)?;
        range("places", &[self.places], 1..=3072)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.angles.takes("angles", Self::angles_bytes(self.places), 4)?;
        self.q.takes("q", Self::q_bytes(self.rows), 16)?;
        self.kv0.takes("kv0", Self::kv0_bytes(self.all), 16)?;
        self.kv1.map_or(Ok(()), |spot| spot.takes("kv1", Self::kv1_bytes(self.all), 16))?;
        self.kv2.map_or(Ok(()), |spot| spot.takes("kv2", Self::kv2_bytes(self.all), 16))?;
        self.kv3.map_or(Ok(()), |spot| spot.takes("kv3", Self::kv3_bytes(self.all), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes()))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes()))),
            Some((Use::In, "angles", self.angles.first(Self::angles_bytes(self.places)))),
            Some((Use::Out, "q", self.q.first(Self::q_bytes(self.rows)))),
            Some((Use::Out, "kv0", self.kv0.first(Self::kv0_bytes(self.all)))),
            self.kv1.map(|spot| (Use::Out, "kv1", spot.first(Self::kv1_bytes(self.all)))),
            self.kv2.map(|spot| (Use::Out, "kv2", spot.first(Self::kv2_bytes(self.all)))),
            self.kv3.map(|spot| (Use::Out, "kv3", spot.first(Self::kv3_bytes(self.all)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashSplit> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashSplit {
            rows: self.rows,
            first: self.first,
            all: self.all,
            columns: self.columns,
            places: self.places,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            angles: ground.address(self.angles)?,
            q: ground.address(self.q)?,
            kv0: ground.address(self.kv0)?,
            kv1: self.kv1.map_or(Ok(0), |spot| ground.address(spot))?,
            kv2: self.kv2.map_or(Ok(0), |spot| ground.address(spot))?,
            kv3: self.kv3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_split)(&raw, queue) }, of.why)
    }
}

/// Every own patch looks at all patches of its picture
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashAttend {
    /// 1..=9216
    pub rows: i32,
    /// 1..=9216
    pub all: i32,
    /// read: half [rows][16][64], at a multiple of 16
    pub q: Spot,
    /// read: half [all][2][16][64], at a multiple of 16
    pub kv: Spot,
    /// written: half [rows][1024], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashAttend {
    rows: i32,
    all: i32,
    q: u64,
    kv: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFlashAttend>() == 32 && std::mem::offset_of!(RawFlashAttend, output) == 24);

impl FlashAttend {
    pub const NAME: &'static str = "vision_flash_attend";

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(16), whole(64)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes(all: i32) -> Option<u64> {
        bytes(16, &[whole(all), whole(2), whole(16), whole(64)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1024)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=9216)?;
        range("all", &[self.all], 1..=9216)?;
        self.q.takes("q", Self::q_bytes(self.rows), 16)?;
        self.kv.takes("kv", Self::kv_bytes(self.all), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "q", self.q.first(Self::q_bytes(self.rows))),
            (Use::In, "kv", self.kv.first(Self::kv_bytes(self.all))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashAttend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashAttend {
            rows: self.rows,
            all: self.all,
            q: ground.address(self.q)?,
            kv: ground.address(self.kv)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_attend)(&raw, queue) }, of.why)
    }
}

/// Projection back to the residual, times a power of two, with the bias if there is one, all in FP32
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashAdd {
    /// 1..=9216
    pub rows: i32,
    /// 1024..=2816. one of the two
    pub width: i32,
    pub factor: f32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [1024][width], at a multiple of 16
    pub weight: Spot,
    /// read: half [1024], at a multiple of 16; may be missing
    pub bias: Option<Spot>,
    /// read and written: f32 [rows][1024], at a multiple of 4
    pub past: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashAdd {
    rows: i32,
    width: i32,
    factor: f32,
    input: u64,
    weight: u64,
    bias: u64,
    past: u64,
}
const _: () = assert!(size_of::<RawFlashAdd>() == 48 && std::mem::offset_of!(RawFlashAdd, past) == 40);

impl FlashAdd {
    pub const NAME: &'static str = "vision_flash_add";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(1024), whole(width)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(1024)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1024)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=9216)?;
        range("width", &[self.width], 1024..=2816)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.width), 16)?;
        self.bias.map_or(Ok(()), |spot| spot.takes("bias", Self::bias_bytes(), 16))?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes(self.width)))),
            self.bias.map(|spot| (Use::In, "bias", spot.first(Self::bias_bytes()))),
            Some((Use::InOut, "past", self.past.first(Self::past_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashAdd> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashAdd {
            rows: self.rows,
            width: self.width,
            factor: self.factor,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: self.bias.map_or(Ok(0), |spot| ground.address(spot))?,
            past: ground.address(self.past)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_add)(&raw, queue) }, of.why)
    }
}

/// silu of the first 2816 columns times the others, times a power of two
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashGate {
    /// 1..=9216
    pub rows: i32,
    pub factor: f32,
    /// read: half [rows][1024], at a multiple of 16
    pub input: Spot,
    /// read: half [5632][1024], at a multiple of 16
    pub weight: Spot,
    /// written: half [rows][2816], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashGate {
    rows: i32,
    factor: f32,
    input: u64,
    weight: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFlashGate>() == 32 && std::mem::offset_of!(RawFlashGate, output) == 24);

impl FlashGate {
    pub const NAME: &'static str = "vision_flash_gate";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1024)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(5632), whole(1024)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2816)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=9216)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashGate> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashGate {
            rows: self.rows,
            factor: self.factor,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_gate)(&raw, queue) }, of.why)
    }
}

/// The three by three patches of a cell, channel by channel; beyond the picture's edge they are zeros
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashCells {
    /// 1..=1024
    pub cells: i32,
    /// 0..=1023
    pub first: i32,
    /// 1..=3072. of patches
    pub lines: i32,
    /// 1..=3072
    pub columns: i32,
    /// read: half [lines * columns][1024], at a multiple of 16
    pub input: Spot,
    /// written: half [cells][9216], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashCells {
    cells: i32,
    first: i32,
    lines: i32,
    columns: i32,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFlashCells>() == 32 && std::mem::offset_of!(RawFlashCells, output) == 24);

impl FlashCells {
    pub const NAME: &'static str = "vision_flash_cells";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(lines: i32, columns: i32) -> Option<u64> {
        bytes(16, &[times(whole(lines), whole(columns)), whole(1024)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(cells: i32) -> Option<u64> {
        bytes(16, &[whole(cells), whole(9216)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("cells", &[self.cells], 1..=1024)?;
        range("first", &[self.first], 0..=1023)?;
        range("lines", &[self.lines], 1..=3072)?;
        range("columns", &[self.columns], 1..=3072)?;
        self.input.takes("input", Self::input_bytes(self.lines, self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.cells), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.lines, self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.cells))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashCells> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashCells {
            cells: self.cells,
            first: self.first,
            lines: self.lines,
            columns: self.columns,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_cells)(&raw, queue) }, of.why)
    }
}

/// A cell to 5120 numbers, bias, GELU by the error function
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashWiden {
    /// 1..=1024
    pub rows: i32,
    /// read: half [rows][9216], at a multiple of 16
    pub input: Spot,
    /// read: half [5120][9216], at a multiple of 16
    pub weight: Spot,
    /// read: half [5120], at a multiple of 16
    pub bias: Spot,
    /// written: half [rows][5120], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashWiden {
    rows: i32,
    input: u64,
    weight: u64,
    bias: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFlashWiden>() == 40 && std::mem::offset_of!(RawFlashWiden, output) == 32);

impl FlashWiden {
    pub const NAME: &'static str = "vision_flash_widen";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(9216)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(5120), whole(9216)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(5120)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=1024)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashWiden> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashWiden {
            rows: self.rows,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_widen)(&raw, queue) }, of.why)
    }
}

/// The rows of the cells, on every card where they stand between the picture's new lines
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashRows {
    /// 1..=1024
    pub rows: i32,
    /// 0..=1023. cell
    pub first: i32,
    /// 1..=1024. cells in a line
    pub across: i32,
    /// 4..=1024. rows of the whole picture
    pub taken: i32,
    /// read: half [rows][5120], at a multiple of 16
    pub input: Spot,
    /// read: half [5120][5120], at a multiple of 16
    pub weight: Spot,
    /// read: half [5120], at a multiple of 16
    pub bias: Spot,
    /// written: half [taken][5120], at a multiple of 16
    pub out0: Spot,
    /// written: half [taken][5120], at a multiple of 16; may be missing
    pub out1: Option<Spot>,
    /// written: half [taken][5120], at a multiple of 16; may be missing
    pub out2: Option<Spot>,
    /// written: half [taken][5120], at a multiple of 16; may be missing
    pub out3: Option<Spot>,
}

#[repr(C)]
pub(crate) struct RawFlashRows {
    rows: i32,
    first: i32,
    across: i32,
    taken: i32,
    input: u64,
    weight: u64,
    bias: u64,
    out0: u64,
    out1: u64,
    out2: u64,
    out3: u64,
}
const _: () = assert!(size_of::<RawFlashRows>() == 72 && std::mem::offset_of!(RawFlashRows, out3) == 64);

impl FlashRows {
    pub const NAME: &'static str = "vision_flash_rows";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5120)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(5120), whole(5120)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(5120)])
    }

    /// So many bytes `out0` has; none if the numbers make no size.
    pub fn out0_bytes(taken: i32) -> Option<u64> {
        bytes(16, &[whole(taken), whole(5120)])
    }

    /// So many bytes `out1` has; none if the numbers make no size.
    pub fn out1_bytes(taken: i32) -> Option<u64> {
        bytes(16, &[whole(taken), whole(5120)])
    }

    /// So many bytes `out2` has; none if the numbers make no size.
    pub fn out2_bytes(taken: i32) -> Option<u64> {
        bytes(16, &[whole(taken), whole(5120)])
    }

    /// So many bytes `out3` has; none if the numbers make no size.
    pub fn out3_bytes(taken: i32) -> Option<u64> {
        bytes(16, &[whole(taken), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=1024)?;
        range("first", &[self.first], 0..=1023)?;
        range("across", &[self.across], 1..=1024)?;
        range("taken", &[self.taken], 4..=1024)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.out0.takes("out0", Self::out0_bytes(self.taken), 16)?;
        self.out1.map_or(Ok(()), |spot| spot.takes("out1", Self::out1_bytes(self.taken), 16))?;
        self.out2.map_or(Ok(()), |spot| spot.takes("out2", Self::out2_bytes(self.taken), 16))?;
        self.out3.map_or(Ok(()), |spot| spot.takes("out3", Self::out3_bytes(self.taken), 16))?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows)))),
            Some((Use::In, "weight", self.weight.first(Self::weight_bytes()))),
            Some((Use::In, "bias", self.bias.first(Self::bias_bytes()))),
            Some((Use::Out, "out0", self.out0.first(Self::out0_bytes(self.taken)))),
            self.out1.map(|spot| (Use::Out, "out1", spot.first(Self::out1_bytes(self.taken)))),
            self.out2.map(|spot| (Use::Out, "out2", spot.first(Self::out2_bytes(self.taken)))),
            self.out3.map(|spot| (Use::Out, "out3", spot.first(Self::out3_bytes(self.taken)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashRows> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashRows {
            rows: self.rows,
            first: self.first,
            across: self.across,
            taken: self.taken,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            out0: ground.address(self.out0)?,
            out1: self.out1.map_or(Ok(0), |spot| ground.address(spot))?,
            out2: self.out2.map_or(Ok(0), |spot| ground.address(spot))?,
            out3: self.out3.map_or(Ok(0), |spot| ground.address(spot))?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_rows)(&raw, queue) }, of.why)
    }
}

/// The rows for the picture's start, for the end of each of its lines and for its end
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashFrame {
    /// 1..=1024. of cells
    pub lines: i32,
    /// 1..=1024
    pub across: i32,
    /// read: half [5120], at a multiple of 16
    pub start: Spot,
    /// read: half [5120], at a multiple of 16
    pub line: Spot,
    /// read: half [5120], at a multiple of 16
    pub end: Spot,
    /// read and written: half [(lines * (across + 1)) + 2][5120], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashFrame {
    lines: i32,
    across: i32,
    start: u64,
    line: u64,
    end: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawFlashFrame>() == 40 && std::mem::offset_of!(RawFlashFrame, output) == 32);

impl FlashFrame {
    pub const NAME: &'static str = "vision_flash_frame";

    /// So many bytes `start` has; none if the numbers make no size.
    pub fn start_bytes() -> Option<u64> {
        bytes(16, &[whole(5120)])
    }

    /// So many bytes `line` has; none if the numbers make no size.
    pub fn line_bytes() -> Option<u64> {
        bytes(16, &[whole(5120)])
    }

    /// So many bytes `end` has; none if the numbers make no size.
    pub fn end_bytes() -> Option<u64> {
        bytes(16, &[whole(5120)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(lines: i32, across: i32) -> Option<u64> {
        bytes(16, &[plus(times(whole(lines), plus(whole(across), whole(1))), whole(2)), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("lines", &[self.lines], 1..=1024)?;
        range("across", &[self.across], 1..=1024)?;
        self.start.takes("start", Self::start_bytes(), 16)?;
        self.line.takes("line", Self::line_bytes(), 16)?;
        self.end.takes("end", Self::end_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.lines, self.across), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "start", self.start.first(Self::start_bytes())),
            (Use::In, "line", self.line.first(Self::line_bytes())),
            (Use::In, "end", self.end.first(Self::end_bytes())),
            (Use::InOut, "output", self.output.first(Self::output_bytes(self.lines, self.across))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashFrame> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashFrame {
            lines: self.lines,
            across: self.across,
            start: ground.address(self.start)?,
            line: ground.address(self.line)?,
            end: ground.address(self.end)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_frame)(&raw, queue) }, of.why)
    }
}

/// A picture's rows in place of the words' embeddings, in all four streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashOver {
    /// 1..=4092
    pub rows: i32,
    /// 1..=16384. rows that are kept of pictures
    pub taken: i32,
    /// read: i32 [rows], at a multiple of 4. which of them, -1 for a word
    pub source: Spot,
    /// read: half [taken][5120], at a multiple of 16
    pub kept: Spot,
    /// read and written: f32 [rows][4][5120], at a multiple of 4
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawFlashOver {
    rows: i32,
    taken: i32,
    source: u64,
    kept: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawFlashOver>() == 32 && std::mem::offset_of!(RawFlashOver, wide) == 24);

impl FlashOver {
    pub const NAME: &'static str = "vision_flash_over";

    /// So many bytes `source` has; none if the numbers make no size.
    pub fn source_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes(taken: i32) -> Option<u64> {
        bytes(16, &[whole(taken), whole(5120)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(5120)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4092)?;
        range("taken", &[self.taken], 1..=16384)?;
        self.source.takes("source", Self::source_bytes(self.rows), 4)?;
        self.kept.takes("kept", Self::kept_bytes(self.taken), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "source", self.source.first(Self::source_bytes(self.rows))),
            (Use::In, "kept", self.kept.first(Self::kept_bytes(self.taken))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawFlashOver> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawFlashOver {
            rows: self.rows,
            taken: self.taken,
            source: ground.address(self.source)?,
            kept: ground.address(self.kept)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.flash_over)(&raw, queue) }, of.why)
    }
}

/// Project repeated planar RGB and add the interpolated position
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenPatch {
    /// 4..=4096
    pub rows: i32,
    /// 0..=16380
    pub first: i32,
    /// 2..=8192
    pub lines: i32,
    /// 2..=8192
    pub across: i32,
    /// read: u8 [rows][768], at a multiple of 16
    pub input: Spot,
    /// read: half [1152][1536], at a multiple of 16
    pub weight: Spot,
    /// read: half [1152], at a multiple of 16
    pub bias: Spot,
    /// read: half [2304][1152], at a multiple of 16
    pub table: Spot,
    /// written: f32 [rows][1152], at a multiple of 4
    pub past: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenPatch {
    rows: i32,
    first: i32,
    lines: i32,
    across: i32,
    input: u64,
    weight: u64,
    bias: u64,
    table: u64,
    past: u64,
}
const _: () = assert!(size_of::<RawQwenPatch>() == 56 && std::mem::offset_of!(RawQwenPatch, past) == 48);

impl QwenPatch {
    pub const NAME: &'static str = "vision_qwen_patch";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(8, &[whole(rows), whole(768)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(1152), whole(1536)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(1152)])
    }

    /// So many bytes `table` has; none if the numbers make no size.
    pub fn table_bytes() -> Option<u64> {
        bytes(16, &[whole(2304), whole(1152)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1152)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=4096)?;
        range("first", &[self.first], 0..=16380)?;
        range("lines", &[self.lines], 2..=8192)?;
        range("across", &[self.across], 2..=8192)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.table.takes("table", Self::table_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::In, "table", self.table.first(Self::table_bytes())),
            (Use::Out, "past", self.past.first(Self::past_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenPatch> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenPatch {
            rows: self.rows,
            first: self.first,
            lines: self.lines,
            across: self.across,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            table: ground.address(self.table)?,
            past: ground.address(self.past)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_patch)(&raw, queue) }, of.why)
    }
}

/// Layer norm with epsilon 1e-6
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenCenter {
    /// 4..=4096
    pub rows: i32,
    /// read: f32 [rows][1152], at a multiple of 4
    pub past: Spot,
    /// read: half [1152], at a multiple of 16
    pub weight: Spot,
    /// read: half [1152], at a multiple of 16
    pub bias: Spot,
    /// written: half [rows][1152], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenCenter {
    rows: i32,
    past: u64,
    weight: u64,
    bias: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenCenter>() == 40 && std::mem::offset_of!(RawQwenCenter, output) == 32);

impl QwenCenter {
    pub const NAME: &'static str = "vision_qwen_center";

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1152)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes() -> Option<u64> {
        bytes(16, &[whole(1152)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(1152)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1152)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=4096)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        self.weight.takes("weight", Self::weight_bytes(), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "past", self.past.first(Self::past_bytes(self.rows))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes())),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenCenter> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenCenter {
            rows: self.rows,
            past: ground.address(self.past)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_center)(&raw, queue) }, of.why)
    }
}

/// QKV, feed-forward with tanh GELU, merger with erf GELU or final projection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenDense {
    /// 1..=4096
    pub rows: i32,
    /// 1152..=4608
    pub width: i32,
    /// 2048..=4608
    pub columns: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][width], at a multiple of 16
    pub weight: Spot,
    /// read: half [columns], at a multiple of 16
    pub bias: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenDense {
    rows: i32,
    width: i32,
    columns: i32,
    input: u64,
    weight: u64,
    bias: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenDense>() == 48 && std::mem::offset_of!(RawQwenDense, output) == 40);

impl QwenDense {
    pub const NAME: &'static str = "vision_qwen_dense";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(width)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes(columns: i32) -> Option<u64> {
        bytes(16, &[whole(columns)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 1152..=4608)?;
        range("columns", &[self.columns], 2048..=4608)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.columns, self.width), 16)?;
        self.bias.takes("bias", Self::bias_bytes(self.columns), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes(self.columns, self.width))),
            (Use::In, "bias", self.bias.first(Self::bias_bytes(self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenDense> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenDense {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_dense)(&raw, queue) }, of.why)
    }
}

/// Turn query and key by patch line and column, keep the values
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenTurn {
    /// 4..=4096
    pub rows: i32,
    /// 0..=16380
    pub first: i32,
    /// 2..=8192
    pub across: i32,
    /// 2..=8192
    pub places: i32,
    /// read: f32 [places][2][18], at a multiple of 4
    pub angles: Spot,
    /// read: half [rows][3456], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][1152], at a multiple of 16
    pub q: Spot,
    /// written: half [rows][2304], at a multiple of 16
    pub kv: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenTurn {
    rows: i32,
    first: i32,
    across: i32,
    places: i32,
    angles: u64,
    input: u64,
    q: u64,
    kv: u64,
}
const _: () = assert!(size_of::<RawQwenTurn>() == 48 && std::mem::offset_of!(RawQwenTurn, kv) == 40);

impl QwenTurn {
    pub const NAME: &'static str = "vision_qwen_turn";

    /// So many bytes `angles` has; none if the numbers make no size.
    pub fn angles_bytes(places: i32) -> Option<u64> {
        bytes(32, &[whole(places), whole(2), whole(18)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(3456)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1152)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(2304)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=4096)?;
        range("first", &[self.first], 0..=16380)?;
        range("across", &[self.across], 2..=8192)?;
        range("places", &[self.places], 2..=8192)?;
        self.angles.takes("angles", Self::angles_bytes(self.places), 4)?;
        self.input.takes("input", Self::input_bytes(self.rows), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows), 16)?;
        self.kv.takes("kv", Self::kv_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "angles", self.angles.first(Self::angles_bytes(self.places))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows))),
            (Use::Out, "q", self.q.first(Self::q_bytes(self.rows))),
            (Use::Out, "kv", self.kv.first(Self::kv_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenTurn> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenTurn {
            rows: self.rows,
            first: self.first,
            across: self.across,
            places: self.places,
            angles: ground.address(self.angles)?,
            input: ground.address(self.input)?,
            q: ground.address(self.q)?,
            kv: ground.address(self.kv)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_turn)(&raw, queue) }, of.why)
    }
}

/// Each local query against all keys and values of one still
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenAttend {
    /// 4..=4096
    pub rows: i32,
    /// 4..=16384
    pub total: i32,
    /// read: half [rows][1152], at a multiple of 16
    pub q: Spot,
    /// read: half [total][2304], at a multiple of 16
    pub kv: Spot,
    /// written: half [rows][1152], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenAttend {
    rows: i32,
    total: i32,
    q: u64,
    kv: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQwenAttend>() == 32 && std::mem::offset_of!(RawQwenAttend, output) == 24);

impl QwenAttend {
    pub const NAME: &'static str = "vision_qwen_attend";

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1152)])
    }

    /// So many bytes `kv` has; none if the numbers make no size.
    pub fn kv_bytes(total: i32) -> Option<u64> {
        bytes(16, &[whole(total), whole(2304)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(1152)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=4096)?;
        range("total", &[self.total], 4..=16384)?;
        self.q.takes("q", Self::q_bytes(self.rows), 16)?;
        self.kv.takes("kv", Self::kv_bytes(self.total), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "q", self.q.first(Self::q_bytes(self.rows))),
            (Use::In, "kv", self.kv.first(Self::kv_bytes(self.total))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenAttend> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenAttend {
            rows: self.rows,
            total: self.total,
            q: ground.address(self.q)?,
            kv: ground.address(self.kv)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_attend)(&raw, queue) }, of.why)
    }
}

/// Attention or feed-forward projection with bias into the residual
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenAdd {
    /// 4..=4096
    pub rows: i32,
    /// 1152..=4304
    pub width: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [1152][width], at a multiple of 16
    pub weight: Spot,
    /// read: half [1152], at a multiple of 16
    pub bias: Spot,
    /// read and written: f32 [rows][1152], at a multiple of 4
    pub past: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenAdd {
    rows: i32,
    width: i32,
    input: u64,
    weight: u64,
    bias: u64,
    past: u64,
}
const _: () = assert!(size_of::<RawQwenAdd>() == 40 && std::mem::offset_of!(RawQwenAdd, past) == 32);

impl QwenAdd {
    pub const NAME: &'static str = "vision_qwen_add";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `weight` has; none if the numbers make no size.
    pub fn weight_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(1152), whole(width)])
    }

    /// So many bytes `bias` has; none if the numbers make no size.
    pub fn bias_bytes() -> Option<u64> {
        bytes(16, &[whole(1152)])
    }

    /// So many bytes `past` has; none if the numbers make no size.
    pub fn past_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(1152)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 4..=4096)?;
        range("width", &[self.width], 1152..=4304)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.weight.takes("weight", Self::weight_bytes(self.width), 16)?;
        self.bias.takes("bias", Self::bias_bytes(), 16)?;
        self.past.takes("past", Self::past_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::In, "weight", self.weight.first(Self::weight_bytes(self.width))),
            (Use::In, "bias", self.bias.first(Self::bias_bytes())),
            (Use::InOut, "past", self.past.first(Self::past_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenAdd> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenAdd {
            rows: self.rows,
            width: self.width,
            input: ground.address(self.input)?,
            weight: ground.address(self.weight)?,
            bias: ground.address(self.bias)?,
            past: ground.address(self.past)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_add)(&raw, queue) }, of.why)
    }
}

/// Place the selected cells in all four text streams
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenOver {
    /// 1..=4096
    pub rows: i32,
    /// 1..=16384
    pub taken: i32,
    /// read: i32 [rows], at a multiple of 4
    pub source: Spot,
    /// read: half [taken][2048], at a multiple of 16
    pub kept: Spot,
    /// read and written: f32 [rows][4][2048], at a multiple of 4
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawQwenOver {
    rows: i32,
    taken: i32,
    source: u64,
    kept: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawQwenOver>() == 32 && std::mem::offset_of!(RawQwenOver, wide) == 24);

impl QwenOver {
    pub const NAME: &'static str = "vision_qwen_over";

    /// So many bytes `source` has; none if the numbers make no size.
    pub fn source_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows)])
    }

    /// So many bytes `kept` has; none if the numbers make no size.
    pub fn kept_bytes(taken: i32) -> Option<u64> {
        bytes(16, &[whole(taken), whole(2048)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(4), whole(2048)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("taken", &[self.taken], 1..=16384)?;
        self.source.takes("source", Self::source_bytes(self.rows), 4)?;
        self.kept.takes("kept", Self::kept_bytes(self.taken), 16)?;
        self.wide.takes("wide", Self::wide_bytes(self.rows), 4)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "source", self.source.first(Self::source_bytes(self.rows))),
            (Use::In, "kept", self.kept.first(Self::kept_bytes(self.taken))),
            (Use::InOut, "wide", self.wide.first(Self::wide_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQwenOver> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQwenOver {
            rows: self.rows,
            taken: self.taken,
            source: ground.address(self.source)?,
            kept: ground.address(self.kept)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &Vision, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qwen_over)(&raw, queue) }, of.why)
    }
}
