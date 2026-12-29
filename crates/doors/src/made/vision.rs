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
}

impl Vision {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "vision")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("vision", library.entry::<unsafe extern "C" fn() -> u64>("vision_doors")?(), 0x833dd3999c834982)?;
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

/// FP16 rows times transposed FP16 weights. QKV with bias, adapter and projection
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dense {
    /// 1..=16384
    pub rows: i32,
    /// 1536..=6144
    pub width: i32,
    /// 4096..=6656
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
        range("columns", &[self.columns], 4096..=6656)?;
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
