// SPDX-License-Identifier: Apache-2.0
// made by doors-make from kernels/multiply/doors.def. Do not change it here.
#![allow(clippy::too_many_arguments)]

use crate::parts::*;

/// The library of this kind, opened and fitting.
pub struct Multiply {
    why: Why,
    ready: unsafe extern "C" fn(Handle) -> i32,
    plain: unsafe extern "C" fn(*const RawPlain, Handle) -> i32,
    split: unsafe extern "C" fn(*const RawSplit, Handle) -> i32,
    silu: unsafe extern "C" fn(*const RawSilu, Handle) -> i32,
    tall_plain: unsafe extern "C" fn(*const RawTallPlain, Handle) -> i32,
    tall_split: unsafe extern "C" fn(*const RawTallSplit, Handle) -> i32,
    tall_silu: unsafe extern "C" fn(*const RawTallSilu, Handle) -> i32,
    lt_plain: unsafe extern "C" fn(*const RawLtPlain, Handle) -> i32,
    lt_split: unsafe extern "C" fn(*const RawLtSplit, Handle) -> i32,
    lt_silu: unsafe extern "C" fn(*const RawLtSilu, Handle) -> i32,
    tall_taps: unsafe extern "C" fn(*const RawTallTaps, Handle) -> i32,
    nano_panel: unsafe extern "C" fn(*const RawNanoPanel, Handle) -> i32,
    half_rows: unsafe extern "C" fn(*const RawHalfRows, Handle) -> i32,
    qpn8: unsafe extern "C" fn(*const RawQpn8, Handle) -> i32,
    ink_open_local: unsafe extern "C" fn(*const RawInkOpenLocal, Handle) -> i32,
    ink_open_global: unsafe extern "C" fn(*const RawInkOpenGlobal, Handle) -> i32,
    ink_open_out: unsafe extern "C" fn(*const RawInkOpenOut, Handle) -> i32,
    ink_wide: unsafe extern "C" fn(*const RawInkWide, Handle) -> i32,
    twelve_plain: unsafe extern "C" fn(*const RawTwelvePlain, Handle) -> i32,
    twelve_split: unsafe extern "C" fn(*const RawTwelveSplit, Handle) -> i32,
    twelve_silu: unsafe extern "C" fn(*const RawTwelveSilu, Handle) -> i32,
    twelve_deal: unsafe extern "C" fn(*const RawTwelveDeal, Handle) -> i32,
    twelve_rows: unsafe extern "C" fn(*const RawTwelveRows, Handle) -> i32,
}

impl Multiply {
    pub(crate) fn open(folder: &Path) -> Done<Self> {
        let library = Library::own(&file(folder, "multiply")?)?;
        // SAFETY: every library of ours has these entries with these signatures; the fingerprint covers all others.
        unsafe {
            fits("multiply", library.entry::<unsafe extern "C" fn() -> u64>("multiply_doors")?(), 0x8b660753ba3859a1)?;
            Ok(Self {
                why: library.entry("multiply_why")?,
                ready: library.entry("multiply_open")?,
                plain: library.entry("multiply_plain")?,
                split: library.entry("multiply_split")?,
                silu: library.entry("multiply_silu")?,
                tall_plain: library.entry("multiply_tall_plain")?,
                tall_split: library.entry("multiply_tall_split")?,
                tall_silu: library.entry("multiply_tall_silu")?,
                lt_plain: library.entry("multiply_lt_plain")?,
                lt_split: library.entry("multiply_lt_split")?,
                lt_silu: library.entry("multiply_lt_silu")?,
                tall_taps: library.entry("multiply_tall_taps")?,
                nano_panel: library.entry("multiply_nano_panel")?,
                half_rows: library.entry("multiply_half_rows")?,
                qpn8: library.entry("multiply_qpn8")?,
                ink_open_local: library.entry("multiply_ink_open_local")?,
                ink_open_global: library.entry("multiply_ink_open_global")?,
                ink_open_out: library.entry("multiply_ink_open_out")?,
                ink_wide: library.entry("multiply_ink_wide")?,
                twelve_plain: library.entry("multiply_twelve_plain")?,
                twelve_split: library.entry("multiply_twelve_split")?,
                twelve_silu: library.entry("multiply_twelve_silu")?,
                twelve_deal: library.entry("multiply_twelve_deal")?,
                twelve_rows: library.entry("multiply_twelve_rows")?,
            })
        }
    }

    /// Makes ready on this card what must be ready before anything waits.
    pub(crate) fn prepare(&self, queue: Handle) -> Done {
        // SAFETY: as above.
        unsafe { answer("multiply_open", (self.ready)(queue), self.why) }
    }
}

/// One matrix, the rows of a round
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plain {
    /// 1..=512
    pub rows: i32,
    /// 128..=32768. values in a row that is read, a multiple of 128
    pub width: i32,
    /// 32..=524288. values in a row that is written, a multiple of 32
    pub columns: i32,
    /// 1..=64. at most width / 64
    pub parts: i32,
    /// the matrix's global scale
    pub scale: f32,
    /// read: u4 [columns][width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [columns][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: u8 [columns], at a multiple of 16; may be missing
    pub bases: Option<Spot>,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: f32 [up(columns, 64)][parts][up(rows, 8)], at a multiple of 4; may be missing
    pub sums: Option<Spot>,
    /// read and written: u32 [up(rows, 8) / 8][up(columns, 64) / 64], at a multiple of 4; may be missing
    pub met: Option<Spot>,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawPlain {
    rows: i32,
    width: i32,
    columns: i32,
    parts: i32,
    scale: f32,
    codes: u64,
    scales: u64,
    bases: u64,
    input: u64,
    sums: u64,
    met: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawPlain>() == 80 && std::mem::offset_of!(RawPlain, output) == 72);

impl Plain {
    pub const NAME: &'static str = "multiply_plain";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[whole(columns), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(16))])
    }

    /// So many bytes `bases` has; none if the numbers make no size.
    pub fn bases_bytes(columns: i32) -> Option<u64> {
        bytes(8, &[whole(columns)])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(columns: i32, parts: i32, rows: i32) -> Option<u64> {
        bytes(32, &[up(whole(columns), whole(64)), whole(parts), up(whole(rows), whole(8))])
    }

    /// So many bytes `met` has; none if the numbers make no size.
    pub fn met_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(rows), whole(8)), whole(8)), over(up(whole(columns), whole(64)), whole(64))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=512)?;
        range("width", &[self.width], 128..=32768)?;
        range("columns", &[self.columns], 32..=524288)?;
        range("parts", &[self.parts], 1..=64)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.width), 16)?;
        self.bases.map_or(Ok(()), |spot| spot.takes("bases", Self::bases_bytes(self.columns), 16))?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(self.columns, self.parts, self.rows), 4))?;
        self.met.map_or(Ok(()), |spot| spot.takes("met", Self::met_bytes(self.rows, self.columns), 4))?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width)))),
            Some((Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.width)))),
            self.bases.map(|spot| (Use::In, "bases", spot.first(Self::bases_bytes(self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            self.sums.map(|spot| (Use::Work, "sums", spot.first(Self::sums_bytes(self.columns, self.parts, self.rows)))),
            self.met.map(|spot| (Use::InOut, "met", spot.first(Self::met_bytes(self.rows, self.columns)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawPlain> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawPlain {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            parts: self.parts,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            bases: self.bases.map_or(Ok(0), |spot| ground.address(spot))?,
            input: ground.address(self.input)?,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            met: self.met.map_or(Ok(0), |spot| ground.address(spot))?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.plain)(&raw, queue) }, of.why)
    }
}

/// Q, gate, K and V in one multiply, each to a place of its own, the rows of a round
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Split {
    /// 1..=512
    pub rows: i32,
    /// 128..=32768. values in a row that is read, a multiple of 128
    pub width: i32,
    /// 32..=65536. of Q, and as many of the gate; a multiple of 32
    pub columns: i32,
    /// 32..=65536. of K, and as many of V; a multiple of 32
    pub kv_columns: i32,
    /// 1..=64. at most width / 64
    pub parts: i32,
    /// global scales of Q, gate, K, V
    pub scale: [f32; 4],
    /// read: u4 [(2 * columns) + (2 * kv_columns)][width], at a multiple of 16. the panels of Q, of the gate, of K, of V
    pub codes: Spot,
    /// read: u8 [(2 * columns) + (2 * kv_columns)][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: u8 [(2 * columns) + (2 * kv_columns)], at a multiple of 16; may be missing
    pub bases: Option<Spot>,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: f32 [(2 * columns) + (2 * kv_columns)][parts][up(rows, 8)], at a multiple of 4; may be missing
    pub sums: Option<Spot>,
    /// read and written: u32 [up(rows, 8) / 8][((2 * columns) + (2 * kv_columns)) / 64], at a multiple of 4; may be missing
    pub met: Option<Spot>,
    /// written: half [rows][columns], at a multiple of 16
    pub q: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub gate: Spot,
    /// written: half [rows][kv_columns], at a multiple of 16
    pub k: Spot,
    /// written: half [rows][kv_columns], at a multiple of 16
    pub v: Spot,
}

#[repr(C)]
pub(crate) struct RawSplit {
    rows: i32,
    width: i32,
    columns: i32,
    kv_columns: i32,
    parts: i32,
    scale: [f32; 4],
    codes: u64,
    scales: u64,
    bases: u64,
    input: u64,
    sums: u64,
    met: u64,
    q: u64,
    gate: u64,
    k: u64,
    v: u64,
}
const _: () = assert!(size_of::<RawSplit>() == 120 && std::mem::offset_of!(RawSplit, v) == 112);

impl Split {
    pub const NAME: &'static str = "multiply_split";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, kv_columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, kv_columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), over(whole(width), whole(16))])
    }

    /// So many bytes `bases` has; none if the numbers make no size.
    pub fn bases_bytes(columns: i32, kv_columns: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns)))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(columns: i32, kv_columns: i32, parts: i32, rows: i32) -> Option<u64> {
        bytes(32, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), whole(parts), up(whole(rows), whole(8))])
    }

    /// So many bytes `met` has; none if the numbers make no size.
    pub fn met_bytes(rows: i32, columns: i32, kv_columns: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(rows), whole(8)), whole(8)), over(plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), whole(64))])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=512)?;
        range("width", &[self.width], 128..=32768)?;
        range("columns", &[self.columns], 32..=65536)?;
        range("kv_columns", &[self.kv_columns], 32..=65536)?;
        range("parts", &[self.parts], 1..=64)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.kv_columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.kv_columns, self.width), 16)?;
        self.bases.map_or(Ok(()), |spot| spot.takes("bases", Self::bases_bytes(self.columns, self.kv_columns), 16))?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(self.columns, self.kv_columns, self.parts, self.rows), 4))?;
        self.met.map_or(Ok(()), |spot| spot.takes("met", Self::met_bytes(self.rows, self.columns, self.kv_columns), 4))?;
        self.q.takes("q", Self::q_bytes(self.rows, self.columns), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.columns), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_columns), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.kv_columns, self.width)))),
            Some((Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.kv_columns, self.width)))),
            self.bases.map(|spot| (Use::In, "bases", spot.first(Self::bases_bytes(self.columns, self.kv_columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            self.sums.map(|spot| (Use::Work, "sums", spot.first(Self::sums_bytes(self.columns, self.kv_columns, self.parts, self.rows)))),
            self.met.map(|spot| (Use::InOut, "met", spot.first(Self::met_bytes(self.rows, self.columns, self.kv_columns)))),
            Some((Use::Out, "q", self.q.first(Self::q_bytes(self.rows, self.columns)))),
            Some((Use::Out, "gate", self.gate.first(Self::gate_bytes(self.rows, self.columns)))),
            Some((Use::Out, "k", self.k.first(Self::k_bytes(self.rows, self.kv_columns)))),
            Some((Use::Out, "v", self.v.first(Self::v_bytes(self.rows, self.kv_columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSplit> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSplit {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            kv_columns: self.kv_columns,
            parts: self.parts,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            bases: self.bases.map_or(Ok(0), |spot| ground.address(spot))?,
            input: ground.address(self.input)?,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            met: self.met.map_or(Ok(0), |spot| ground.address(spot))?,
            q: ground.address(self.q)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.split)(&raw, queue) }, of.why)
    }
}

/// Gate and up in one multiply: silu(gate) * up, the rows of a round
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Silu {
    /// 1..=512
    pub rows: i32,
    /// 128..=32768. values in a row that is read, a multiple of 128
    pub width: i32,
    /// 32..=262144. of the gate, of up and of what is written; a multiple of 32
    pub columns: i32,
    /// 1..=64. at most width / 64
    pub parts: i32,
    /// global scales of gate and up
    pub scale: [f32; 2],
    /// read: u4 [2 * columns][width], at a multiple of 16. the panels of the gate, then those of up
    pub codes: Spot,
    /// read: u8 [2 * columns][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: u8 [2 * columns], at a multiple of 16; may be missing
    pub bases: Option<Spot>,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: f32 [2 * columns][parts][up(rows, 8)], at a multiple of 4; may be missing
    pub sums: Option<Spot>,
    /// read and written: u32 [up(rows, 8) / 8][columns / 32], at a multiple of 4; may be missing
    pub met: Option<Spot>,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawSilu {
    rows: i32,
    width: i32,
    columns: i32,
    parts: i32,
    scale: [f32; 2],
    codes: u64,
    scales: u64,
    bases: u64,
    input: u64,
    sums: u64,
    met: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawSilu>() == 80 && std::mem::offset_of!(RawSilu, output) == 72);

impl Silu {
    pub const NAME: &'static str = "multiply_silu";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[times(whole(2), whole(columns)), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[times(whole(2), whole(columns)), over(whole(width), whole(16))])
    }

    /// So many bytes `bases` has; none if the numbers make no size.
    pub fn bases_bytes(columns: i32) -> Option<u64> {
        bytes(8, &[times(whole(2), whole(columns))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(columns: i32, parts: i32, rows: i32) -> Option<u64> {
        bytes(32, &[times(whole(2), whole(columns)), whole(parts), up(whole(rows), whole(8))])
    }

    /// So many bytes `met` has; none if the numbers make no size.
    pub fn met_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(32, &[over(up(whole(rows), whole(8)), whole(8)), over(whole(columns), whole(32))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=512)?;
        range("width", &[self.width], 128..=32768)?;
        range("columns", &[self.columns], 32..=262144)?;
        range("parts", &[self.parts], 1..=64)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.width), 16)?;
        self.bases.map_or(Ok(()), |spot| spot.takes("bases", Self::bases_bytes(self.columns), 16))?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.sums.map_or(Ok(()), |spot| spot.takes("sums", Self::sums_bytes(self.columns, self.parts, self.rows), 4))?;
        self.met.map_or(Ok(()), |spot| spot.takes("met", Self::met_bytes(self.rows, self.columns), 4))?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width)))),
            Some((Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.width)))),
            self.bases.map(|spot| (Use::In, "bases", spot.first(Self::bases_bytes(self.columns)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            self.sums.map(|spot| (Use::Work, "sums", spot.first(Self::sums_bytes(self.columns, self.parts, self.rows)))),
            self.met.map(|spot| (Use::InOut, "met", spot.first(Self::met_bytes(self.rows, self.columns)))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawSilu> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawSilu {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            parts: self.parts,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            bases: self.bases.map_or(Ok(0), |spot| ground.address(spot))?,
            input: ground.address(self.input)?,
            sums: self.sums.map_or(Ok(0), |spot| ground.address(spot))?,
            met: self.met.map_or(Ok(0), |spot| ground.address(spot))?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.silu)(&raw, queue) }, of.why)
    }
}

/// One matrix, the rows of a prompt
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TallPlain {
    /// 1..=16384
    pub rows: i32,
    /// 128..=40960. values in a row that is read, a multiple of 128
    pub width: i32,
    /// 32..=524288. values in a row that is written, a multiple of 32
    pub columns: i32,
    /// the matrix's global scale
    pub scale: f32,
    /// read: u4 [columns][width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [columns][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawTallPlain {
    rows: i32,
    width: i32,
    columns: i32,
    scale: f32,
    codes: u64,
    scales: u64,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawTallPlain>() == 48 && std::mem::offset_of!(RawTallPlain, output) == 40);

impl TallPlain {
    pub const NAME: &'static str = "multiply_tall_plain";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[whole(columns), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(16))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("width", &[self.width], 128..=40960)?;
        range("columns", &[self.columns], 32..=524288)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.width))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTallPlain> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTallPlain {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.tall_plain)(&raw, queue) }, of.why)
    }
}

/// Q, gate, K and V in one multiply, each to a place of its own, the rows of a prompt
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TallSplit {
    /// 1..=16384
    pub rows: i32,
    /// 128..=32768. values in a row that is read, a multiple of 128
    pub width: i32,
    /// 32..=65536. of Q, and as many of the gate; a multiple of 32
    pub columns: i32,
    /// 32..=65536. of K, and as many of V; a multiple of 32
    pub kv_columns: i32,
    /// global scales of Q, gate, K, V
    pub scale: [f32; 4],
    /// read: u4 [(2 * columns) + (2 * kv_columns)][width], at a multiple of 16. the panels of Q, of the gate, of K, of V
    pub codes: Spot,
    /// read: u8 [(2 * columns) + (2 * kv_columns)][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub q: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub gate: Spot,
    /// written: half [rows][kv_columns], at a multiple of 16
    pub k: Spot,
    /// written: half [rows][kv_columns], at a multiple of 16
    pub v: Spot,
}

#[repr(C)]
pub(crate) struct RawTallSplit {
    rows: i32,
    width: i32,
    columns: i32,
    kv_columns: i32,
    scale: [f32; 4],
    codes: u64,
    scales: u64,
    input: u64,
    q: u64,
    gate: u64,
    k: u64,
    v: u64,
}
const _: () = assert!(size_of::<RawTallSplit>() == 88 && std::mem::offset_of!(RawTallSplit, v) == 80);

impl TallSplit {
    pub const NAME: &'static str = "multiply_tall_split";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, kv_columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, kv_columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), over(whole(width), whole(16))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("width", &[self.width], 128..=32768)?;
        range("columns", &[self.columns], 32..=65536)?;
        range("kv_columns", &[self.kv_columns], 32..=65536)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.kv_columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.kv_columns, self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.columns), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.columns), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_columns), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.kv_columns, self.width))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.kv_columns, self.width))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Out, "q", self.q.first(Self::q_bytes(self.rows, self.columns))),
            (Use::Out, "gate", self.gate.first(Self::gate_bytes(self.rows, self.columns))),
            (Use::Out, "k", self.k.first(Self::k_bytes(self.rows, self.kv_columns))),
            (Use::Out, "v", self.v.first(Self::v_bytes(self.rows, self.kv_columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTallSplit> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTallSplit {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            kv_columns: self.kv_columns,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            input: ground.address(self.input)?,
            q: ground.address(self.q)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.tall_split)(&raw, queue) }, of.why)
    }
}

/// Gate and up in one multiply: silu(gate) * up, the rows of a prompt
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TallSilu {
    /// 1..=16384
    pub rows: i32,
    /// 128..=32768. values in a row that is read, a multiple of 128
    pub width: i32,
    /// 32..=262144. of the gate, of up and of what is written; a multiple of 32
    pub columns: i32,
    /// global scales of gate and up
    pub scale: [f32; 2],
    /// read: u4 [2 * columns][width], at a multiple of 16. the panels of the gate, then those of up
    pub codes: Spot,
    /// read: u8 [2 * columns][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawTallSilu {
    rows: i32,
    width: i32,
    columns: i32,
    scale: [f32; 2],
    codes: u64,
    scales: u64,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawTallSilu>() == 56 && std::mem::offset_of!(RawTallSilu, output) == 48);

impl TallSilu {
    pub const NAME: &'static str = "multiply_tall_silu";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[times(whole(2), whole(columns)), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[times(whole(2), whole(columns)), over(whole(width), whole(16))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=16384)?;
        range("width", &[self.width], 128..=32768)?;
        range("columns", &[self.columns], 32..=262144)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.width))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTallSilu> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTallSilu {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.tall_silu)(&raw, queue) }, of.why)
    }
}

/// A prompt matrix expanded once, with one final half rounding
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LtPlain {
    /// 1..=4096
    pub rows: i32,
    /// 128..=19968
    pub width: i32,
    /// 32..=6656
    pub columns: i32,
    pub scale: f32,
    /// read: u4 [columns][width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [columns][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: half [columns][width], at a multiple of 256
    pub expanded: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLtPlain {
    rows: i32,
    width: i32,
    columns: i32,
    scale: f32,
    codes: u64,
    scales: u64,
    input: u64,
    expanded: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLtPlain>() == 56 && std::mem::offset_of!(RawLtPlain, output) == 48);

impl LtPlain {
    pub const NAME: &'static str = "multiply_lt_plain";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[whole(columns), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(whole(width), whole(16))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `expanded` has; none if the numbers make no size.
    pub fn expanded_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 128..=19968)?;
        range("columns", &[self.columns], 32..=6656)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.expanded.takes("expanded", Self::expanded_bytes(self.columns, self.width), 256)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.width))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Work, "expanded", self.expanded.first(Self::expanded_bytes(self.columns, self.width))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLtPlain> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLtPlain {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            input: ground.address(self.input)?,
            expanded: ground.address(self.expanded)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.lt_plain)(&raw, queue) }, of.why)
    }
}

/// A prompt attention product, scaled from FP32 into four outputs
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LtSplit {
    /// 1..=4096
    pub rows: i32,
    /// 128..=6656
    pub width: i32,
    /// 32..=4096
    pub columns: i32,
    /// 32..=256
    pub kv_columns: i32,
    pub scale: [f32; 4],
    /// read: u4 [(2 * columns) + (2 * kv_columns)][width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [(2 * columns) + (2 * kv_columns)][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: half [(2 * columns) + (2 * kv_columns)][width], at a multiple of 256
    pub expanded: Spot,
    /// work space: f32 [rows][(2 * columns) + (2 * kv_columns)], at a multiple of 256
    pub sums: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub q: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub gate: Spot,
    /// written: half [rows][kv_columns], at a multiple of 16
    pub k: Spot,
    /// written: half [rows][kv_columns], at a multiple of 16
    pub v: Spot,
}

#[repr(C)]
pub(crate) struct RawLtSplit {
    rows: i32,
    width: i32,
    columns: i32,
    kv_columns: i32,
    scale: [f32; 4],
    codes: u64,
    scales: u64,
    input: u64,
    expanded: u64,
    sums: u64,
    q: u64,
    gate: u64,
    k: u64,
    v: u64,
}
const _: () = assert!(size_of::<RawLtSplit>() == 104 && std::mem::offset_of!(RawLtSplit, v) == 96);

impl LtSplit {
    pub const NAME: &'static str = "multiply_lt_split";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, kv_columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, kv_columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), over(whole(width), whole(16))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `expanded` has; none if the numbers make no size.
    pub fn expanded_bytes(columns: i32, kv_columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), whole(width)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32, columns: i32, kv_columns: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns)))])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 128..=6656)?;
        range("columns", &[self.columns], 32..=4096)?;
        range("kv_columns", &[self.kv_columns], 32..=256)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.kv_columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.kv_columns, self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.expanded.takes("expanded", Self::expanded_bytes(self.columns, self.kv_columns, self.width), 256)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows, self.columns, self.kv_columns), 256)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.columns), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.columns), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_columns), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.kv_columns, self.width))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.kv_columns, self.width))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Work, "expanded", self.expanded.first(Self::expanded_bytes(self.columns, self.kv_columns, self.width))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows, self.columns, self.kv_columns))),
            (Use::Out, "q", self.q.first(Self::q_bytes(self.rows, self.columns))),
            (Use::Out, "gate", self.gate.first(Self::gate_bytes(self.rows, self.columns))),
            (Use::Out, "k", self.k.first(Self::k_bytes(self.rows, self.kv_columns))),
            (Use::Out, "v", self.v.first(Self::v_bytes(self.rows, self.kv_columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLtSplit> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLtSplit {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            kv_columns: self.kv_columns,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            input: ground.address(self.input)?,
            expanded: ground.address(self.expanded)?,
            sums: ground.address(self.sums)?,
            q: ground.address(self.q)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.lt_split)(&raw, queue) }, of.why)
    }
}

/// Gate and up in three paired slabs, kept in FP32 through SiLU
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LtSilu {
    /// 1..=4096
    pub rows: i32,
    /// 128..=6656
    pub width: i32,
    /// 96..=19968. a multiple of 96
    pub columns: i32,
    pub scale: [f32; 2],
    /// read: u4 [2 * columns][width], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [2 * columns][width / 16], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: half [(2 * columns) / 3][width], at a multiple of 256
    pub expanded: Spot,
    /// work space: f32 [rows][(2 * columns) / 3], at a multiple of 256
    pub sums: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawLtSilu {
    rows: i32,
    width: i32,
    columns: i32,
    scale: [f32; 2],
    codes: u64,
    scales: u64,
    input: u64,
    expanded: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawLtSilu>() == 72 && std::mem::offset_of!(RawLtSilu, output) == 64);

impl LtSilu {
    pub const NAME: &'static str = "multiply_lt_silu";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(4, &[times(whole(2), whole(columns)), whole(width)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[times(whole(2), whole(columns)), over(whole(width), whole(16))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `expanded` has; none if the numbers make no size.
    pub fn expanded_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[over(times(whole(2), whole(columns)), whole(3)), whole(width)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(times(whole(2), whole(columns)), whole(3))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 128..=6656)?;
        range("columns", &[self.columns], 96..=19968)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width), 16)?;
        self.scales.takes("scales", Self::scales_bytes(self.columns, self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.expanded.takes("expanded", Self::expanded_bytes(self.columns, self.width), 256)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows, self.columns), 256)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width))),
            (Use::In, "scales", self.scales.first(Self::scales_bytes(self.columns, self.width))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Work, "expanded", self.expanded.first(Self::expanded_bytes(self.columns, self.width))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows, self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawLtSilu> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawLtSilu {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            input: ground.address(self.input)?,
            expanded: ground.address(self.expanded)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.lt_silu)(&raw, queue) }, of.why)
    }
}

/// Five Muse target taps through the drafter's fc matrix
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TallTaps {
    /// 1..=8192
    pub rows: i32,
    pub scale: f32,
    /// read: u4 [6656][33280], at a multiple of 16
    pub codes: Spot,
    /// read: u8 [6656][2080], at a multiple of 16
    pub scales: Spot,
    /// read: half [rows][5][6656], at a multiple of 16
    pub taps: Spot,
    /// written: half [rows][6656], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawTallTaps {
    rows: i32,
    scale: f32,
    codes: u64,
    scales: u64,
    taps: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawTallTaps>() == 40 && std::mem::offset_of!(RawTallTaps, output) == 32);

impl TallTaps {
    pub const NAME: &'static str = "multiply_tall_taps";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes() -> Option<u64> {
        bytes(4, &[whole(6656), whole(33280)])
    }

    /// So many bytes `scales` has; none if the numbers make no size.
    pub fn scales_bytes() -> Option<u64> {
        bytes(8, &[whole(6656), whole(2080)])
    }

    /// So many bytes `taps` has; none if the numbers make no size.
    pub fn taps_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(5), whole(6656)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8192)?;
        self.codes.takes("codes", Self::codes_bytes(), 16)?;
        self.scales.takes("scales", Self::scales_bytes(), 16)?;
        self.taps.takes("taps", Self::taps_bytes(self.rows), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes())),
            (Use::In, "scales", self.scales.first(Self::scales_bytes())),
            (Use::In, "taps", self.taps.first(Self::taps_bytes(self.rows))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTallTaps> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTallTaps {
            rows: self.rows,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            scales: ground.address(self.scales)?,
            taps: ground.address(self.taps)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.tall_taps)(&raw, queue) }, of.why)
    }
}

/// Nano FP16 projections with a shared 32-column panel
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoPanel {
    /// 9..=64
    pub rows: i32,
    /// 3072..=3072
    pub width: i32,
    /// 8..=248320. a multiple of eight
    pub columns: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][width], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawNanoPanel {
    rows: i32,
    width: i32,
    columns: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawNanoPanel>() == 40 && std::mem::offset_of!(RawNanoPanel, output) == 32);

impl NanoPanel {
    pub const NAME: &'static str = "multiply_nano_panel";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 9..=64)?;
        range("width", &[self.width], 3072..=3072)?;
        range("columns", &[self.columns], 8..=248320)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.columns, self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.columns, self.width))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawNanoPanel> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawNanoPanel {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.nano_panel)(&raw, queue) }, of.why)
    }
}

/// FP16 matrix projections including concatenated output rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfRows {
    /// 1..=4096
    pub rows: i32,
    /// 1..=12352
    pub width: i32,
    /// 1..=248320
    pub columns: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: half [columns][width], at a multiple of 16
    pub matrix: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawHalfRows {
    rows: i32,
    width: i32,
    columns: i32,
    input: u64,
    matrix: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawHalfRows>() == 40 && std::mem::offset_of!(RawHalfRows, output) == 32);

impl HalfRows {
    pub const NAME: &'static str = "multiply_half_rows";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 1..=12352)?;
        range("columns", &[self.columns], 1..=248320)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.columns, self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.columns, self.width))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawHalfRows> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawHalfRows {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.half_rows)(&raw, queue) }, of.why)
    }
}

/// QPN8 projections, 128 inputs per scale, with optional FP16 B and A
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qpn8 {
    /// 1..=4096
    pub rows: i32,
    /// 2048..=10240
    pub width: i32,
    /// 32..=12288
    pub columns: i32,
    /// 0..=64
    pub gates: i32,
    /// 0..=1
    pub indexed: i32,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// read: u8 [(columns * width) + ((columns * width) / 64)], at a multiple of 16
    pub matrix: Spot,
    /// read: half [64][2048], at a multiple of 16; may be missing
    pub ba: Option<Spot>,
    /// written: half [rows][columns + gates], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawQpn8 {
    rows: i32,
    width: i32,
    columns: i32,
    gates: i32,
    indexed: i32,
    input: u64,
    matrix: u64,
    ba: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawQpn8>() == 56 && std::mem::offset_of!(RawQpn8, output) == 48);

impl Qpn8 {
    pub const NAME: &'static str = "multiply_qpn8";

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(columns), whole(width)), over(times(whole(columns), whole(width)), whole(64)))])
    }

    /// So many bytes `ba` has; none if the numbers make no size.
    pub fn ba_bytes() -> Option<u64> {
        bytes(16, &[whole(64), whole(2048)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32, gates: i32) -> Option<u64> {
        bytes(16, &[whole(rows), plus(whole(columns), whole(gates))])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=4096)?;
        range("width", &[self.width], 2048..=10240)?;
        range("columns", &[self.columns], 32..=12288)?;
        range("gates", &[self.gates], 0..=64)?;
        range("indexed", &[self.indexed], 0..=1)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(self.columns, self.width), 16)?;
        self.ba.map_or(Ok(()), |spot| spot.takes("ba", Self::ba_bytes(), 16))?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns, self.gates), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes(self.columns, self.width)))),
            self.ba.map(|spot| (Use::In, "ba", spot.first(Self::ba_bytes()))),
            Some((Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns, self.gates)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawQpn8> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawQpn8 {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            gates: self.gates,
            indexed: self.indexed,
            input: ground.address(self.input)?,
            matrix: ground.address(self.matrix)?,
            ba: self.ba.map_or(Ok(0), |spot| ground.address(spot))?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.qpn8)(&raw, queue) }, of.why)
    }
}

/// Open the local Q, gate, relative, sink, K and V strips as FP16 prompt tiles
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkOpenLocal {
    /// read: i32 [16], at a multiple of 16; may be missing
    pub head: Option<Spot>,
    /// read: u8 [18216768], at a multiple of 16
    pub matrix: Spot,
    /// written: u8 [35109760], at a multiple of 16
    pub opened: Spot,
}

#[repr(C)]
pub(crate) struct RawInkOpenLocal {
    head: u64,
    matrix: u64,
    opened: u64,
}
const _: () = assert!(size_of::<RawInkOpenLocal>() == 24 && std::mem::offset_of!(RawInkOpenLocal, opened) == 16);

impl InkOpenLocal {
    pub const NAME: &'static str = "multiply_ink_open_local";

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(18216768)])
    }

    /// So many bytes `opened` has; none if the numbers make no size.
    pub fn opened_bytes() -> Option<u64> {
        bytes(8, &[whole(35109760)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.head.map_or(Ok(()), |spot| spot.takes("head", Self::head_bytes(), 16))?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.opened.takes("opened", Self::opened_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.head.map(|spot| (Use::In, "head", spot.first(Self::head_bytes()))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::Out, "opened", self.opened.first(Self::opened_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkOpenLocal> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkOpenLocal {
            head: self.head.map_or(Ok(0), |spot| ground.address(spot))?,
            matrix: ground.address(self.matrix)?,
            opened: ground.address(self.opened)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_open_local)(&raw, queue) }, of.why)
    }
}

/// Open the global wide strips with dynamic K and V taps
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkOpenGlobal {
    /// read: i32 [16], at a multiple of 16; may be missing
    pub head: Option<Spot>,
    /// read: u8 [18447296], at a multiple of 16
    pub matrix: Spot,
    /// written: u8 [35699840], at a multiple of 16
    pub opened: Spot,
}

#[repr(C)]
pub(crate) struct RawInkOpenGlobal {
    head: u64,
    matrix: u64,
    opened: u64,
}
const _: () = assert!(size_of::<RawInkOpenGlobal>() == 24 && std::mem::offset_of!(RawInkOpenGlobal, opened) == 16);

impl InkOpenGlobal {
    pub const NAME: &'static str = "multiply_ink_open_global";

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(18447296)])
    }

    /// So many bytes `opened` has; none if the numbers make no size.
    pub fn opened_bytes() -> Option<u64> {
        bytes(8, &[whole(35699840)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.head.map_or(Ok(()), |spot| spot.takes("head", Self::head_bytes(), 16))?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.opened.takes("opened", Self::opened_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.head.map(|spot| (Use::In, "head", spot.first(Self::head_bytes()))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::Out, "opened", self.opened.first(Self::opened_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkOpenGlobal> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkOpenGlobal {
            head: self.head.map_or(Ok(0), |spot| ground.address(spot))?,
            matrix: ground.address(self.matrix)?,
            opened: ground.address(self.opened)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_open_global)(&raw, queue) }, of.why)
    }
}

/// Open the 9-bit output projection as FP16 prompt tiles
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkOpenOut {
    /// read: i32 [16], at a multiple of 16; may be missing
    pub head: Option<Spot>,
    /// read: u8 [8202240], at a multiple of 16
    pub matrix: Spot,
    /// written: u8 [14174208], at a multiple of 16
    pub opened: Spot,
}

#[repr(C)]
pub(crate) struct RawInkOpenOut {
    head: u64,
    matrix: u64,
    opened: u64,
}
const _: () = assert!(size_of::<RawInkOpenOut>() == 24 && std::mem::offset_of!(RawInkOpenOut, opened) == 16);

impl InkOpenOut {
    pub const NAME: &'static str = "multiply_ink_open_out";

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(8202240)])
    }

    /// So many bytes `opened` has; none if the numbers make no size.
    pub fn opened_bytes() -> Option<u64> {
        bytes(8, &[whole(14174208)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.head.map_or(Ok(()), |spot| spot.takes("head", Self::head_bytes(), 16))?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.opened.takes("opened", Self::opened_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            self.head.map(|spot| (Use::In, "head", spot.first(Self::head_bytes()))),
            Some((Use::In, "matrix", self.matrix.first(Self::matrix_bytes()))),
            Some((Use::Out, "opened", self.opened.first(Self::opened_bytes()))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkOpenOut> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkOpenOut {
            head: self.head.map_or(Ok(0), |spot| ground.address(spot))?,
            matrix: ground.address(self.matrix)?,
            opened: ground.address(self.opened)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_open_out)(&raw, queue) }, of.why)
    }
}

/// Inkling global projection at the start of the middle stage, eight slots
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InkWide {
    /// read: i32 [16], at a multiple of 16
    pub head: Spot,
    /// read: u8 [18447296], at a multiple of 16
    pub matrix: Spot,
    /// read: half [8][4608], at a multiple of 16
    pub xq: Spot,
    /// read: half [8][4608], at a multiple of 16
    pub xk: Spot,
    /// read: half [8][4608], at a multiple of 16
    pub xv: Spot,
    /// written: half [8][3872], at a multiple of 16
    pub wide: Spot,
}

#[repr(C)]
pub(crate) struct RawInkWide {
    head: u64,
    matrix: u64,
    xq: u64,
    xk: u64,
    xv: u64,
    wide: u64,
}
const _: () = assert!(size_of::<RawInkWide>() == 48 && std::mem::offset_of!(RawInkWide, wide) == 40);

impl InkWide {
    pub const NAME: &'static str = "multiply_ink_wide";

    /// So many bytes `head` has; none if the numbers make no size.
    pub fn head_bytes() -> Option<u64> {
        bytes(32, &[whole(16)])
    }

    /// So many bytes `matrix` has; none if the numbers make no size.
    pub fn matrix_bytes() -> Option<u64> {
        bytes(8, &[whole(18447296)])
    }

    /// So many bytes `xq` has; none if the numbers make no size.
    pub fn xq_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(4608)])
    }

    /// So many bytes `xk` has; none if the numbers make no size.
    pub fn xk_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(4608)])
    }

    /// So many bytes `xv` has; none if the numbers make no size.
    pub fn xv_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(4608)])
    }

    /// So many bytes `wide` has; none if the numbers make no size.
    pub fn wide_bytes() -> Option<u64> {
        bytes(16, &[whole(8), whole(3872)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        self.head.takes("head", Self::head_bytes(), 16)?;
        self.matrix.takes("matrix", Self::matrix_bytes(), 16)?;
        self.xq.takes("xq", Self::xq_bytes(), 16)?;
        self.xk.takes("xk", Self::xk_bytes(), 16)?;
        self.xv.takes("xv", Self::xv_bytes(), 16)?;
        self.wide.takes("wide", Self::wide_bytes(), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "head", self.head.first(Self::head_bytes())),
            (Use::In, "matrix", self.matrix.first(Self::matrix_bytes())),
            (Use::In, "xq", self.xq.first(Self::xq_bytes())),
            (Use::In, "xk", self.xk.first(Self::xk_bytes())),
            (Use::In, "xv", self.xv.first(Self::xv_bytes())),
            (Use::Out, "wide", self.wide.first(Self::wide_bytes())),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawInkWide> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawInkWide {
            head: ground.address(self.head)?,
            matrix: ground.address(self.matrix)?,
            xq: ground.address(self.xq)?,
            xk: ground.address(self.xk)?,
            xv: ground.address(self.xv)?,
            wide: ground.address(self.wide)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.ink_wide)(&raw, queue) }, of.why)
    }
}

/// An fp12 projection with a single half rounding
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwelvePlain {
    /// 1..=8192
    pub rows: i32,
    /// 128..=19968
    pub width: i32,
    /// 8..=6656
    pub columns: i32,
    /// 4..=16
    pub parts: i32,
    pub scale: f32,
    /// 0..=1
    pub eight: i32,
    /// read: u8 [columns][(width * (96 - (31 * eight))) / 64], at a multiple of 16
    pub codes: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: half [columns][width], at a multiple of 256
    pub expanded: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawTwelvePlain {
    rows: i32,
    width: i32,
    columns: i32,
    parts: i32,
    scale: f32,
    eight: i32,
    codes: u64,
    input: u64,
    expanded: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawTwelvePlain>() == 56 && std::mem::offset_of!(RawTwelvePlain, output) == 48);

impl TwelvePlain {
    pub const NAME: &'static str = "multiply_twelve_plain";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32, eight: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(times(whole(width), less(whole(96), times(whole(31), whole(eight)))), whole(64))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `expanded` has; none if the numbers make no size.
    pub fn expanded_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(columns), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8192)?;
        range("width", &[self.width], 128..=19968)?;
        range("columns", &[self.columns], 8..=6656)?;
        range("parts", &[self.parts], 4..=16)?;
        range("eight", &[self.eight], 0..=1)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width, self.eight), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.expanded.takes("expanded", Self::expanded_bytes(self.columns, self.width), 256)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width, self.eight))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Work, "expanded", self.expanded.first(Self::expanded_bytes(self.columns, self.width))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTwelvePlain> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTwelvePlain {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            parts: self.parts,
            scale: self.scale,
            eight: self.eight,
            codes: ground.address(self.codes)?,
            input: ground.address(self.input)?,
            expanded: ground.address(self.expanded)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.twelve_plain)(&raw, queue) }, of.why)
    }
}

/// Four contiguous fp12 projections into separate Q, gate, K, V rows
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwelveSplit {
    /// 1..=8192
    pub rows: i32,
    /// 128..=6656
    pub width: i32,
    /// 8..=4096
    pub columns: i32,
    /// 8..=256
    pub kv_columns: i32,
    /// 4..=16
    pub parts: i32,
    pub scale: [f32; 4],
    /// read: u8 [(2 * columns) + (2 * kv_columns)][(width * 3) / 2], at a multiple of 16
    pub codes: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: half [(2 * columns) + (2 * kv_columns)][width], at a multiple of 256
    pub expanded: Spot,
    /// work space: f32 [rows][(2 * columns) + (2 * kv_columns)], at a multiple of 256
    pub sums: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub q: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub gate: Spot,
    /// written: half [rows][kv_columns], at a multiple of 16
    pub k: Spot,
    /// written: half [rows][kv_columns], at a multiple of 16
    pub v: Spot,
}

#[repr(C)]
pub(crate) struct RawTwelveSplit {
    rows: i32,
    width: i32,
    columns: i32,
    kv_columns: i32,
    parts: i32,
    scale: [f32; 4],
    codes: u64,
    input: u64,
    expanded: u64,
    sums: u64,
    q: u64,
    gate: u64,
    k: u64,
    v: u64,
}
const _: () = assert!(size_of::<RawTwelveSplit>() == 104 && std::mem::offset_of!(RawTwelveSplit, v) == 96);

impl TwelveSplit {
    pub const NAME: &'static str = "multiply_twelve_split";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, kv_columns: i32, width: i32) -> Option<u64> {
        bytes(8, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), over(times(whole(width), whole(3)), whole(2))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `expanded` has; none if the numbers make no size.
    pub fn expanded_bytes(columns: i32, kv_columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns))), whole(width)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32, columns: i32, kv_columns: i32) -> Option<u64> {
        bytes(32, &[whole(rows), plus(times(whole(2), whole(columns)), times(whole(2), whole(kv_columns)))])
    }

    /// So many bytes `q` has; none if the numbers make no size.
    pub fn q_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `gate` has; none if the numbers make no size.
    pub fn gate_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// So many bytes `k` has; none if the numbers make no size.
    pub fn k_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// So many bytes `v` has; none if the numbers make no size.
    pub fn v_bytes(rows: i32, kv_columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(kv_columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8192)?;
        range("width", &[self.width], 128..=6656)?;
        range("columns", &[self.columns], 8..=4096)?;
        range("kv_columns", &[self.kv_columns], 8..=256)?;
        range("parts", &[self.parts], 4..=16)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.kv_columns, self.width), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.expanded.takes("expanded", Self::expanded_bytes(self.columns, self.kv_columns, self.width), 256)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows, self.columns, self.kv_columns), 256)?;
        self.q.takes("q", Self::q_bytes(self.rows, self.columns), 16)?;
        self.gate.takes("gate", Self::gate_bytes(self.rows, self.columns), 16)?;
        self.k.takes("k", Self::k_bytes(self.rows, self.kv_columns), 16)?;
        self.v.takes("v", Self::v_bytes(self.rows, self.kv_columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.kv_columns, self.width))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Work, "expanded", self.expanded.first(Self::expanded_bytes(self.columns, self.kv_columns, self.width))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows, self.columns, self.kv_columns))),
            (Use::Out, "q", self.q.first(Self::q_bytes(self.rows, self.columns))),
            (Use::Out, "gate", self.gate.first(Self::gate_bytes(self.rows, self.columns))),
            (Use::Out, "k", self.k.first(Self::k_bytes(self.rows, self.kv_columns))),
            (Use::Out, "v", self.v.first(Self::v_bytes(self.rows, self.kv_columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTwelveSplit> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTwelveSplit {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            kv_columns: self.kv_columns,
            parts: self.parts,
            scale: self.scale,
            codes: ground.address(self.codes)?,
            input: ground.address(self.input)?,
            expanded: ground.address(self.expanded)?,
            sums: ground.address(self.sums)?,
            q: ground.address(self.q)?,
            gate: ground.address(self.gate)?,
            k: ground.address(self.k)?,
            v: ground.address(self.v)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.twelve_split)(&raw, queue) }, of.why)
    }
}

/// Gate and up in three pairs of fp12 slabs, FP32 through SiLU
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwelveSilu {
    /// 1..=8192
    pub rows: i32,
    /// 128..=6656
    pub width: i32,
    /// 24..=19968
    pub columns: i32,
    /// 4..=16
    pub parts: i32,
    pub scale: [f32; 2],
    /// 0..=1
    pub eight: i32,
    /// read: u8 [2 * columns][(width * (96 - (31 * eight))) / 64], at a multiple of 16
    pub codes: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: half [(2 * columns) / 3][width], at a multiple of 256
    pub expanded: Spot,
    /// work space: f32 [rows][(2 * columns) / 3], at a multiple of 256
    pub sums: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawTwelveSilu {
    rows: i32,
    width: i32,
    columns: i32,
    parts: i32,
    scale: [f32; 2],
    eight: i32,
    codes: u64,
    input: u64,
    expanded: u64,
    sums: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawTwelveSilu>() == 72 && std::mem::offset_of!(RawTwelveSilu, output) == 64);

impl TwelveSilu {
    pub const NAME: &'static str = "multiply_twelve_silu";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32, eight: i32) -> Option<u64> {
        bytes(8, &[times(whole(2), whole(columns)), over(times(whole(width), less(whole(96), times(whole(31), whole(eight)))), whole(64))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `expanded` has; none if the numbers make no size.
    pub fn expanded_bytes(columns: i32, width: i32) -> Option<u64> {
        bytes(16, &[over(times(whole(2), whole(columns)), whole(3)), whole(width)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(32, &[whole(rows), over(times(whole(2), whole(columns)), whole(3))])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=8192)?;
        range("width", &[self.width], 128..=6656)?;
        range("columns", &[self.columns], 24..=19968)?;
        range("parts", &[self.parts], 4..=16)?;
        range("eight", &[self.eight], 0..=1)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width, self.eight), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.expanded.takes("expanded", Self::expanded_bytes(self.columns, self.width), 256)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows, self.columns), 256)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width, self.eight))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Work, "expanded", self.expanded.first(Self::expanded_bytes(self.columns, self.width))),
            (Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows, self.columns))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTwelveSilu> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTwelveSilu {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            parts: self.parts,
            scale: self.scale,
            eight: self.eight,
            codes: ground.address(self.codes)?,
            input: ground.address(self.input)?,
            expanded: ground.address(self.expanded)?,
            sums: ground.address(self.sums)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.twelve_silu)(&raw, queue) }, of.why)
    }
}

/// Send an fp12 prompt projection to the owners of its 128-row tiles in FP32
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwelveDeal {
    /// 0..=3
    pub rank: i32,
    /// 2..=4
    pub cards: i32,
    /// 16..=1073741824
    pub stride: i32,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box0: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16
    pub box1: Spot,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box2: Option<Spot>,
    /// read and written: u8 [256 + ((2 * (cards - 1)) * stride)], at a multiple of 16; may be missing
    pub box3: Option<Spot>,
    /// 81..=8192
    pub rows: i32,
    /// 1024..=9984
    pub width: i32,
    /// 4..=16
    pub parts: i32,
    pub scale: f32,
    /// 0..=1
    pub eight: i32,
    /// read: u8 [6656][(width * (96 - (31 * eight))) / 64], at a multiple of 16
    pub codes: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// work space: half [6656][width], at a multiple of 256
    pub expanded: Spot,
    /// work space: f32 [rows][6656], at a multiple of 256
    pub sums: Spot,
}

#[repr(C)]
pub(crate) struct RawTwelveDeal {
    rank: i32,
    cards: i32,
    stride: i32,
    box0: u64,
    box1: u64,
    box2: u64,
    box3: u64,
    rows: i32,
    width: i32,
    parts: i32,
    scale: f32,
    eight: i32,
    codes: u64,
    input: u64,
    expanded: u64,
    sums: u64,
}
const _: () = assert!(size_of::<RawTwelveDeal>() == 104 && std::mem::offset_of!(RawTwelveDeal, sums) == 96);

impl TwelveDeal {
    pub const NAME: &'static str = "multiply_twelve_deal";

    /// So many bytes `box0` has; none if the numbers make no size.
    pub fn box0_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box1` has; none if the numbers make no size.
    pub fn box1_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box2` has; none if the numbers make no size.
    pub fn box2_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `box3` has; none if the numbers make no size.
    pub fn box3_bytes(cards: i32, stride: i32) -> Option<u64> {
        bytes(8, &[plus(whole(256), times(times(whole(2), less(whole(cards), whole(1))), whole(stride)))])
    }

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(width: i32, eight: i32) -> Option<u64> {
        bytes(8, &[whole(6656), over(times(whole(width), less(whole(96), times(whole(31), whole(eight)))), whole(64))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `expanded` has; none if the numbers make no size.
    pub fn expanded_bytes(width: i32) -> Option<u64> {
        bytes(16, &[whole(6656), whole(width)])
    }

    /// So many bytes `sums` has; none if the numbers make no size.
    pub fn sums_bytes(rows: i32) -> Option<u64> {
        bytes(32, &[whole(rows), whole(6656)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rank", &[self.rank], 0..=3)?;
        range("cards", &[self.cards], 2..=4)?;
        range("stride", &[self.stride], 16..=1073741824)?;
        self.box0.takes("box0", Self::box0_bytes(self.cards, self.stride), 16)?;
        self.box1.takes("box1", Self::box1_bytes(self.cards, self.stride), 16)?;
        self.box2.map_or(Ok(()), |spot| spot.takes("box2", Self::box2_bytes(self.cards, self.stride), 16))?;
        self.box3.map_or(Ok(()), |spot| spot.takes("box3", Self::box3_bytes(self.cards, self.stride), 16))?;
        range("rows", &[self.rows], 81..=8192)?;
        range("width", &[self.width], 1024..=9984)?;
        range("parts", &[self.parts], 4..=16)?;
        range("eight", &[self.eight], 0..=1)?;
        self.codes.takes("codes", Self::codes_bytes(self.width, self.eight), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.expanded.takes("expanded", Self::expanded_bytes(self.width), 256)?;
        self.sums.takes("sums", Self::sums_bytes(self.rows), 256)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        [
            Some((Use::InOut, "box0", self.box0.first(Self::box0_bytes(self.cards, self.stride)))),
            Some((Use::InOut, "box1", self.box1.first(Self::box1_bytes(self.cards, self.stride)))),
            self.box2.map(|spot| (Use::InOut, "box2", spot.first(Self::box2_bytes(self.cards, self.stride)))),
            self.box3.map(|spot| (Use::InOut, "box3", spot.first(Self::box3_bytes(self.cards, self.stride)))),
            Some((Use::In, "codes", self.codes.first(Self::codes_bytes(self.width, self.eight)))),
            Some((Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width)))),
            Some((Use::Work, "expanded", self.expanded.first(Self::expanded_bytes(self.width)))),
            Some((Use::Work, "sums", self.sums.first(Self::sums_bytes(self.rows)))),
        ].into_iter().flatten().collect()
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTwelveDeal> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTwelveDeal {
            rank: self.rank,
            cards: self.cards,
            stride: self.stride,
            box0: ground.address(self.box0)?,
            box1: ground.address(self.box1)?,
            box2: self.box2.map_or(Ok(0), |spot| ground.address(spot))?,
            box3: self.box3.map_or(Ok(0), |spot| ground.address(spot))?,
            rows: self.rows,
            width: self.width,
            parts: self.parts,
            scale: self.scale,
            eight: self.eight,
            codes: ground.address(self.codes)?,
            input: ground.address(self.input)?,
            expanded: ground.address(self.expanded)?,
            sums: ground.address(self.sums)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.twelve_deal)(&raw, queue) }, of.why)
    }
}

/// Read fp12 strips directly for writing or the head
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwelveRows {
    /// 1..=128
    pub rows: i32,
    /// 128..=19968
    pub width: i32,
    /// 8..=202240
    pub columns: i32,
    /// 4..=16
    pub parts: i32,
    pub scale: f32,
    /// 0..=1
    pub eight: i32,
    /// read: u8 [columns][(width * (96 - (31 * eight))) / 64], at a multiple of 16
    pub codes: Spot,
    /// read: half [rows][width], at a multiple of 16
    pub input: Spot,
    /// written: half [rows][columns], at a multiple of 16
    pub output: Spot,
}

#[repr(C)]
pub(crate) struct RawTwelveRows {
    rows: i32,
    width: i32,
    columns: i32,
    parts: i32,
    scale: f32,
    eight: i32,
    codes: u64,
    input: u64,
    output: u64,
}
const _: () = assert!(size_of::<RawTwelveRows>() == 48 && std::mem::offset_of!(RawTwelveRows, output) == 40);

impl TwelveRows {
    pub const NAME: &'static str = "multiply_twelve_rows";

    /// So many bytes `codes` has; none if the numbers make no size.
    pub fn codes_bytes(columns: i32, width: i32, eight: i32) -> Option<u64> {
        bytes(8, &[whole(columns), over(times(whole(width), less(whole(96), times(whole(31), whole(eight)))), whole(64))])
    }

    /// So many bytes `input` has; none if the numbers make no size.
    pub fn input_bytes(rows: i32, width: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(width)])
    }

    /// So many bytes `output` has; none if the numbers make no size.
    pub fn output_bytes(rows: i32, columns: i32) -> Option<u64> {
        bytes(16, &[whole(rows), whole(columns)])
    }

    /// Whether numbers and places are what the door takes.
    pub fn check(&self) -> Result<(), String> {
        range("rows", &[self.rows], 1..=128)?;
        range("width", &[self.width], 128..=19968)?;
        range("columns", &[self.columns], 8..=202240)?;
        range("parts", &[self.parts], 4..=16)?;
        range("eight", &[self.eight], 0..=1)?;
        self.codes.takes("codes", Self::codes_bytes(self.columns, self.width, self.eight), 16)?;
        self.input.takes("input", Self::input_bytes(self.rows, self.width), 16)?;
        self.output.takes("output", Self::output_bytes(self.rows, self.columns), 16)?;
        Ok(())
    }

    /// What it reads and what it writes, as much as it really touches.
    pub fn touches(&self) -> Vec<(Use, &'static str, Spot)> {
        vec![
            (Use::In, "codes", self.codes.first(Self::codes_bytes(self.columns, self.width, self.eight))),
            (Use::In, "input", self.input.first(Self::input_bytes(self.rows, self.width))),
            (Use::Out, "output", self.output.first(Self::output_bytes(self.rows, self.columns))),
        ]
    }

    /// What the library is given.
    pub(crate) fn raw(&self, ground: &Ground) -> Done<RawTwelveRows> {
        self.check().map_err(|what| refused(Self::NAME, what))?;
        Ok(RawTwelveRows {
            rows: self.rows,
            width: self.width,
            columns: self.columns,
            parts: self.parts,
            scale: self.scale,
            eight: self.eight,
            codes: ground.address(self.codes)?,
            input: ground.address(self.input)?,
            output: ground.address(self.output)?,
        })
    }

    pub(crate) fn go(&self, of: &Multiply, ground: &Ground, queue: Handle) -> Done {
        let raw = self.raw(ground)?;
        // SAFETY: the numbers are in range, every address lies in memory of this card with room for what the door touches (`check`, `Ground`).
        answer(Self::NAME, unsafe { (of.twelve_rows)(&raw, queue) }, of.why)
    }
}
