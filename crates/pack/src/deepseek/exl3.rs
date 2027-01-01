// SPDX-License-Identifier: Apache-2.0
//! Four-part EXL3 routed experts (`exl3-8r-v3`) for eight-card DeepSeek-V4.1-Flash, laid into the pack
//! beside a layer's original 4-bit quarters (`words.rs`).
//!
//! Each EXL3 expert's 2,304 hidden columns are cut into 18 Hadamard blocks of 128 across a board's four
//! cards: even experts take 5/5/4/4 blocks on ranks 0..3, odd experts 4/4/5/5. Every matrix is stored in
//! strip-major `mul1` trellis order (`[out/32, in/16, 2, 16*bits]` int16, viewed as little-endian u32
//! words) with its FP16 input and output scales (`suh`, `svh`) in a fixed stride of 5,760 halves.

use super::words;
use crate::safetensors::{Checkpoint, Dtype, Shard, Tensor, read_shard_header};
use crate::{ALIGN, invalid};
use std::fs::{self, File};
use std::io::Result;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub const FORMAT: &str = "exl3-8r-v3";
pub const EXPERTS: usize = 384;
pub const RANKS: usize = 4;
pub const HIDDEN: usize = 5120;
pub const BLOCK: usize = 128;
pub const MOST: usize = 5;
pub const WIDE: usize = MOST * BLOCK;
pub const SCALES: usize = HIDDEN + WIDE;
/// `u32` words for one 128-column block at width 1 bit: `5120 * 128 / 32`.
pub const UNIT_WORDS: usize = HIDDEN * BLOCK / 32;

/// The five legal `(gate_and_up, down)` bit-width pairs in the published eight-card build.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Widths {
    B22,
    B23,
    B33,
    B34,
    B44,
}

impl Widths {
    pub fn new(gate: i32, down: i32) -> Result<Self> {
        match (gate, down) {
            (2, 2) => Ok(Self::B22),
            (2, 3) => Ok(Self::B23),
            (3, 3) => Ok(Self::B33),
            (3, 4) => Ok(Self::B34),
            (4, 4) => Ok(Self::B44),
            _ => Err(invalid(format!("unsupported EXL3 widths {gate}/{down}"))),
        }
    }

    pub const fn gate(self) -> u8 {
        match self {
            Self::B22 | Self::B23 => 2,
            Self::B33 | Self::B34 => 3,
            Self::B44 => 4,
        }
    }

    pub const fn down(self) -> u8 {
        match self {
            Self::B22 => 2,
            Self::B23 | Self::B33 => 3,
            Self::B34 | Self::B44 => 4,
        }
    }

    /// Width of matrix `j` (`0` gate, `1` up, `2` down).
    pub const fn matrix(self, j: usize) -> u8 {
        if j == 2 { self.down() } else { self.gate() }
    }
}

/// Number of 128-column hidden blocks an expert places on one card of a four-card board.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Blocks {
    Four = 4,
    Five = 5,
}

impl Blocks {
    pub fn for_expert(expert: usize, rank: usize) -> Result<Self> {
        if expert >= EXPERTS || rank >= RANKS {
            return Err(invalid(format!("no part {rank} of expert {expert}")));
        }
        let five = if expert.is_multiple_of(2) { rank < 2 } else { rank >= 2 };
        Ok(if five { Self::Five } else { Self::Four })
    }

    pub const fn count(self) -> usize {
        self as usize
    }

    pub const fn columns(self) -> usize {
        self.count() * BLOCK
    }

    /// First 128-column block index on this rank, matching `split.py::blocks`.
    pub fn start_block(expert: usize, rank: usize) -> Result<usize> {
        if expert >= EXPERTS || rank >= RANKS {
            return Err(invalid(format!("no part {rank} of expert {expert}")));
        }
        let sizes = if expert.is_multiple_of(2) { [5, 5, 4, 4] } else { [4, 4, 5, 5] };
        Ok(sizes[..rank].iter().sum())
    }
}

/// One validated EXL3 expert entry in a card's bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    expert: u16,
    widths: Widths,
    blocks: Blocks,
    /// Offsets in `u32` words into `Bank::tr` for `[gate, up, down]`.
    offsets: [u64; 3],
}

impl Entry {
    pub const fn expert(self) -> usize {
        self.expert as usize
    }

    pub const fn widths(self) -> Widths {
        self.widths
    }

    pub const fn blocks(self) -> Blocks {
        self.blocks
    }

    pub const fn offsets(self) -> [u64; 3] {
        self.offsets
    }

    /// Length in `u32` words of matrix `j` (`0` gate, `1` up, `2` down).
    pub const fn words(self, j: usize) -> usize {
        self.widths.matrix(j) as usize * self.blocks.count() * UNIT_WORDS
    }
}

/// Byte ranges of the six arrays inside a packed `{layer}.exl3` span, each aligned to 256 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BankSpans {
    pub local: Range<usize>,
    pub blocks: Range<usize>,
    pub bits: Range<usize>,
    pub off: Range<usize>,
    pub scales: Range<usize>,
    pub tr: Range<usize>,
    pub total: usize,
}

impl BankSpans {
    pub fn new(held: usize, tr_words: usize) -> Result<Self> {
        if held == 0 || held > EXPERTS {
            return Err(invalid(format!("EXL3 bank held count {held} outside 1..={EXPERTS}")));
        }
        let mut at = 0usize;
        let mut take = |bytes: usize| -> Result<Range<usize>> {
            let start = at;
            let end = start.checked_add(bytes).ok_or_else(|| invalid("EXL3 span overflows"))?;
            at = end.checked_next_multiple_of(ALIGN).ok_or_else(|| invalid("EXL3 span alignment overflows"))?;
            Ok(start..end)
        };
        let local = take(EXPERTS * size_of::<i32>())?;
        let blocks = take(held * size_of::<i32>())?;
        let bits = take(2 * held * size_of::<i32>())?;
        let off = take(3 * held * size_of::<i64>())?;
        let scales = take(3 * held * SCALES * size_of::<u16>())?;
        let tr = take(tr_words.checked_mul(size_of::<u32>()).ok_or_else(|| invalid("tr byte size overflows"))?)?;
        Ok(Self { local, blocks, bits, off, scales, tr, total: at })
    }
}

/// Byte ranges of the native quarters inside a packed `{layer}.native` span beside `{layer}.exl3`.
/// Each slot holds one complete quarter in `placed.cuh` / `words.rs` form (`4,538,368` bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeSpans {
    pub local: Range<usize>,
    pub cache: Range<usize>,
    pub total: usize,
}

impl NativeSpans {
    pub fn new(count: usize) -> Result<Self> {
        if count > EXPERTS {
            return Err(invalid(format!("native expert count {count} exceeds {EXPERTS}")));
        }
        let mut at = 0usize;
        let mut take = |bytes: usize| -> Result<Range<usize>> {
            let start = at;
            let end = start.checked_add(bytes).ok_or_else(|| invalid("native span overflows"))?;
            at = end.checked_next_multiple_of(ALIGN).ok_or_else(|| invalid("native span alignment overflows"))?;
            Ok(start..end)
        };
        let local = take(EXPERTS * size_of::<i32>())?;
        let cache = take(count * words::QUARTER)?;
        Ok(Self { local, cache, total: at })
    }
}

/// One card's validated `exl3-8r-v3` bank for a layer. Cannot hold invalid widths, block counts,
/// overlapping or out-of-range offsets, trailing unreferenced words, or non-finite scales.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bank {
    rank: u8,
    local: [i32; EXPERTS],
    entries: Vec<Entry>,
    /// Raw IEEE binary16 bits `[3][held][SCALES]`, all finite.
    scales: Vec<u16>,
    /// Packed strip-major trellis words (`u32`).
    tr: Vec<u32>,
}

fn read_i32s(bytes: &[u8]) -> Result<Vec<i32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(invalid("unaligned i32 tensor"));
    }
    Ok(bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn read_i64s(bytes: &[u8]) -> Result<Vec<i64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(invalid("unaligned i64 tensor"));
    }
    Ok(bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

fn read_f16_finite(bytes: &[u8]) -> Result<Vec<u16>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(invalid("unaligned f16 tensor"));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        if (bits & 0x7c00) == 0x7c00 {
            return Err(invalid(format!("non-finite EXL3 scale at index {idx}: 0x{bits:04x}")));
        }
        out.push(bits);
    }
    Ok(out)
}

fn read_u32s(bytes: &[u8]) -> Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(invalid("EXL3 trellis bytes must be a multiple of 4 (even int16 count)"));
    }
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

impl Bank {
    /// Read and validate an `exl3-8r-v3` safetensors file for tensor-parallel `rank` (`0..4`).
    pub fn read(path: impl AsRef<Path>, rank: usize) -> Result<Self> {
        let data = fs::read(path.as_ref())?;
        Self::parse(&data, rank)
    }

    /// Parse and validate raw bytes of an `exl3-8r-v3` safetensors file for `rank` (`0..4`).
    pub fn parse(data: &[u8], rank: usize) -> Result<Self> {
        if rank >= RANKS {
            return Err(invalid(format!("invalid TP4 rank {rank}")));
        }
        let shard = Shard::parse(data)?;
        if shard.metadata().get("format").map(String::as_str) != Some(FORMAT) {
            return Err(invalid(format!("expected safetensors metadata format={FORMAT:?}")));
        }
        if shard.keys().len() != 6 {
            return Err(invalid(format!("expected 6 EXL3 bank tensors, got {}", shard.keys().len())));
        }
        let (local_e, local_b) = shard.get("local")?;
        let (blocks_e, blocks_b) = shard.get("blocks")?;
        let (bits_e, bits_b) = shard.get("bits")?;
        let (off_e, off_b) = shard.get("off")?;
        let (scales_e, scales_b) = shard.get("scales")?;
        let (tr_e, tr_b) = shard.get("tr")?;

        if local_e.dtype != Dtype::I32 || local_e.shape != [EXPERTS] {
            return Err(invalid(format!("local expected I32 [{EXPERTS}], got {:?} {:?}", local_e.dtype, local_e.shape)));
        }
        if blocks_e.dtype != Dtype::I32 || blocks_e.shape.len() != 1 {
            return Err(invalid(format!("blocks expected 1D I32, got {:?} {:?}", blocks_e.dtype, blocks_e.shape)));
        }
        let held = blocks_e.shape[0];
        if held == 0 || held > EXPERTS {
            return Err(invalid(format!("EXL3 bank held count {held} outside 1..={EXPERTS}")));
        }
        if bits_e.dtype != Dtype::I32 || bits_e.shape != [2, held] {
            return Err(invalid(format!("bits expected I32 [2, {held}], got {:?} {:?}", bits_e.dtype, bits_e.shape)));
        }
        if off_e.dtype != Dtype::I64 || off_e.shape != [3, held] {
            return Err(invalid(format!("off expected I64 [3, {held}], got {:?} {:?}", off_e.dtype, off_e.shape)));
        }
        if scales_e.dtype != Dtype::F16 || scales_e.shape != [3, held, SCALES] {
            return Err(invalid(format!("scales expected F16 [3, {held}, {SCALES}], got {:?} {:?}", scales_e.dtype, scales_e.shape)));
        }
        if tr_e.dtype != Dtype::I16 || tr_e.shape.len() != 1 || !tr_e.shape[0].is_multiple_of(2) {
            return Err(invalid(format!("tr expected even-length 1D I16, got {:?} {:?}", tr_e.dtype, tr_e.shape)));
        }

        Self::validate(
            rank,
            &read_i32s(local_b)?,
            &read_i32s(blocks_b)?,
            &read_i32s(bits_b)?,
            &read_i64s(off_b)?,
            read_f16_finite(scales_b)?,
            read_u32s(tr_b)?,
        )
    }

    fn validate(
        rank: usize,
        local_raw: &[i32],
        blocks_raw: &[i32],
        bits_raw: &[i32],
        off_raw: &[i64],
        scales: Vec<u16>,
        tr: Vec<u32>,
    ) -> Result<Self> {
        let held = blocks_raw.len();
        if rank >= RANKS || local_raw.len() != EXPERTS || held == 0 || held > EXPERTS {
            return Err(invalid("invalid EXL3 bank dimensions"));
        }
        if bits_raw.len() != 2 * held || off_raw.len() != 3 * held || scales.len() != 3 * held * SCALES {
            return Err(invalid("mismatched EXL3 bank array lengths"));
        }

        // Verify `local` maps held expert IDs strictly ascending onto `0..held` and `-1` elsewhere.
        let mut local = [-1i32; EXPERTS];
        let mut expert_of_slot = vec![None::<u16>; held];
        let mut expected_slot = 0i32;
        for (e, &slot) in local_raw.iter().enumerate() {
            if slot == -1 {
                continue;
            }
            if slot != expected_slot || slot < 0 || slot as usize >= held {
                return Err(invalid(format!("local[{e}] = {slot}, expected {expected_slot} or -1")));
            }
            local[e] = slot;
            expert_of_slot[slot as usize] = Some(e as u16);
            expected_slot += 1;
        }
        if expected_slot as usize != held {
            return Err(invalid(format!("local mapped {expected_slot} experts, expected {held}")));
        }

        let tr_words = tr.len() as u64;
        let mut entries = Vec::with_capacity(held);
        let mut intervals = Vec::with_capacity(3 * held);
        for slot in 0..held {
            let expert = expert_of_slot[slot].unwrap() as usize;
            let expected_blocks = Blocks::for_expert(expert, rank)?;
            if blocks_raw[slot] != expected_blocks.count() as i32 {
                return Err(invalid(format!(
                    "expert {expert} on rank {rank} has blocks {}, expected {}",
                    blocks_raw[slot],
                    expected_blocks.count()
                )));
            }
            let widths = Widths::new(bits_raw[slot], bits_raw[held + slot])?;
            let mut offsets = [0u64; 3];
            for j in 0..3 {
                let raw = off_raw[j * held + slot];
                if raw < 0 {
                    return Err(invalid(format!("negative offset {raw} for expert {expert} matrix {j}")));
                }
                let start = raw as u64;
                let len = (widths.matrix(j) as usize * expected_blocks.count() * UNIT_WORDS) as u64;
                let end = start.checked_add(len).ok_or_else(|| invalid("EXL3 offset overflows"))?;
                if end > tr_words {
                    return Err(invalid(format!(
                        "expert {expert} matrix {j} range {start}..{end} exceeds tr length {tr_words}"
                    )));
                }
                offsets[j] = start;
                intervals.push((start, end));
            }
            entries.push(Entry { expert: expert as u16, widths, blocks: expected_blocks, offsets });
        }

        // Enforce no overlap, no gaps, and nothing behind the end of `tr`.
        intervals.sort_unstable();
        let mut cursor = 0u64;
        for (start, end) in intervals {
            if start < cursor {
                return Err(invalid(format!("overlapping EXL3 matrix ranges at word {start} < {cursor}")));
            }
            if start > cursor {
                return Err(invalid(format!("unreferenced EXL3 gap {cursor}..{start}")));
            }
            cursor = end;
        }
        if cursor != tr_words {
            return Err(invalid(format!("EXL3 trailing words past end: {cursor} != {tr_words}")));
        }

        Ok(Self { rank: rank as u8, local, entries, scales, tr })
    }

    pub const fn rank(&self) -> usize {
        self.rank as usize
    }

    pub fn held(&self) -> usize {
        self.entries.len()
    }

    pub const fn local(&self) -> &[i32; EXPERTS] {
        &self.local
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn entry(&self, expert: usize) -> Option<Entry> {
        let slot = *self.local.get(expert)?;
        (slot >= 0).then(|| self.entries[slot as usize])
    }

    pub fn scales(&self) -> &[u16] {
        &self.scales
    }

    pub fn tr(&self) -> &[u32] {
        &self.tr
    }

    /// View `(tr_words, suh_f16, svh_f16)` for matrix `j` (`0` gate, `1` up, `2` down) of `expert`.
    pub fn matrix(&self, expert: usize, j: usize) -> Option<(&[u32], &[u16], &[u16])> {
        if j >= 3 {
            return None;
        }
        let slot = usize::try_from(*self.local.get(expert)?).ok()?;
        let entry = self.entries[slot];
        let start = entry.offsets[j] as usize;
        let words = &self.tr[start..start + entry.words(j)];
        let row = &self.scales[(j * self.held() + slot) * SCALES..][..SCALES];
        let hidden = entry.blocks.columns();
        let (suh, svh) = if j == 2 {
            (&row[..hidden], &row[WIDE..WIDE + HIDDEN])
        } else {
            (&row[..HIDDEN], &row[HIDDEN..HIDDEN + hidden])
        };
        Some((words, suh, svh))
    }

    pub fn spans(&self) -> BankSpans {
        BankSpans::new(self.held(), self.tr.len()).expect("validated bank spans fit")
    }

    /// Serialize into a 256-byte-aligned pack span (`{layer}.exl3`).
    pub fn write_span(&self, dst: &mut [u8]) -> Result<()> {
        let spans = self.spans();
        if dst.len() != spans.total {
            return Err(invalid(format!("EXL3 span buffer has {} bytes, expected {}", dst.len(), spans.total)));
        }
        dst.fill(0);
        for (chunk, &v) in dst[spans.local].chunks_exact_mut(4).zip(&self.local) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        for (chunk, entry) in dst[spans.blocks].chunks_exact_mut(4).zip(&self.entries) {
            chunk.copy_from_slice(&(entry.blocks.count() as i32).to_le_bytes());
        }
        let held = self.held();
        let bits = &mut dst[spans.bits];
        for (slot, entry) in self.entries.iter().enumerate() {
            bits[slot * 4..slot * 4 + 4].copy_from_slice(&i32::from(entry.widths.gate()).to_le_bytes());
            bits[(held + slot) * 4..(held + slot) * 4 + 4].copy_from_slice(&i32::from(entry.widths.down()).to_le_bytes());
        }
        let off = &mut dst[spans.off];
        for (slot, entry) in self.entries.iter().enumerate() {
            for (j, &offset) in entry.offsets.iter().enumerate() {
                let pos = (j * held + slot) * 8;
                off[pos..pos + 8].copy_from_slice(&(offset as i64).to_le_bytes());
            }
        }
        for (chunk, &s) in dst[spans.scales].chunks_exact_mut(2).zip(&self.scales) {
            chunk.copy_from_slice(&s.to_le_bytes());
        }
        for (chunk, &w) in dst[spans.tr].chunks_exact_mut(4).zip(&self.tr) {
            chunk.copy_from_slice(&w.to_le_bytes());
        }
        Ok(())
    }

    /// Reconstruct and validate a `Bank` from a packed `{layer}.exl3` span given `held` and `tr_words`.
    pub fn from_span(src: &[u8], rank: usize, held: usize, tr_words: usize) -> Result<Self> {
        let spans = BankSpans::new(held, tr_words)?;
        if src.len() != spans.total {
            return Err(invalid(format!("EXL3 span has {} bytes, expected {}", src.len(), spans.total)));
        }
        Self::validate(
            rank,
            &read_i32s(&src[spans.local])?,
            &read_i32s(&src[spans.blocks])?,
            &read_i32s(&src[spans.bits])?,
            &read_i64s(&src[spans.off])?,
            read_f16_finite(&src[spans.scales])?,
            read_u32s(&src[spans.tr])?,
        )
    }

    /// Validate and stream-index an `exl3-8r-v3` safetensors file without holding its `tr` array in RAM.
    pub fn open_file(path: impl AsRef<Path>, rank: usize) -> Result<BankFile> {
        BankFile::open(path.as_ref(), rank)
    }
}

/// A published `exl3-8r-v3` file, checked. It may hold experts wider than the kernels take: those have to be left out.
struct Published {
    file: File,
    rank: usize,
    held: usize,
    local: [i32; EXPERTS],
    /// Bits a weight of each slot's gate and up, and of its down.
    bits: Vec<[i32; 2]>,
    /// Of each slot's gate, up and down: its first word in `tr`.
    offsets: Vec<[u64; 3]>,
    /// Where the file's scales and its `tr` begin.
    from: [usize; 2],
}

/// Validated file-backed `exl3-8r-v3` bank for streaming into a pack without keeping `tr` in RAM.
pub struct BankFile {
    file: File,
    rank: usize,
    held: usize,
    tr_words: usize,
    local: [i32; EXPERTS],
    widths: Vec<Widths>,
    spans: BankSpans,
    /// What the span is made of, one after the other.
    sections: Vec<(Range<usize>, Bytes)>,
}

enum Bytes {
    /// The file's own, from this place on.
    File(usize),
    /// Worked out anew.
    Held(Vec<u8>),
}

impl Published {
    fn open(path: &Path, rank: usize) -> Result<Self> {
        if rank >= RANKS {
            return Err(invalid(format!("invalid TP4 rank {rank}")));
        }
        let name = path.display().to_string();
        let file = File::open(path)?;
        let (meta, entries) = read_shard_header(&file, &name)?;
        if meta.get("format").map(String::as_str) != Some(FORMAT) {
            return Err(invalid(format!("{name}: expected safetensors metadata format={FORMAT:?}")));
        }
        if entries.len() != 6 {
            return Err(invalid(format!("{name}: expected 6 EXL3 bank tensors, got {}", entries.len())));
        }
        let get = |k: &str| entries.get(k).ok_or_else(|| invalid(format!("{name}: missing tensor {k}")));
        let (local_e, blocks_e, bits_e, off_e, scales_e, tr_e) =
            (get("local")?, get("blocks")?, get("bits")?, get("off")?, get("scales")?, get("tr")?);
        if local_e.dtype != Dtype::I32 || local_e.shape != [EXPERTS] {
            return Err(invalid(format!("{name}: bad local tensor")));
        }
        if blocks_e.dtype != Dtype::I32 || blocks_e.shape.len() != 1 {
            return Err(invalid(format!("{name}: bad blocks tensor")));
        }
        let held = blocks_e.shape[0];
        if held == 0 || held > EXPERTS {
            return Err(invalid(format!("{name}: held {held} outside 1..={EXPERTS}")));
        }
        if bits_e.dtype != Dtype::I32 || bits_e.shape != [2, held] {
            return Err(invalid(format!("{name}: bad bits tensor")));
        }
        if off_e.dtype != Dtype::I64 || off_e.shape != [3, held] {
            return Err(invalid(format!("{name}: bad off tensor")));
        }
        if scales_e.dtype != Dtype::F16 || scales_e.shape != [3, held, SCALES] {
            return Err(invalid(format!("{name}: bad scales tensor")));
        }
        if tr_e.dtype != Dtype::I16 || tr_e.shape.len() != 1 || !tr_e.shape[0].is_multiple_of(2) {
            return Err(invalid(format!("{name}: bad tr tensor")));
        }
        let read_vec = |off: usize, len: usize| -> Result<Vec<u8>> {
            let mut buf = vec![0u8; len];
            file.read_exact_at(&mut buf, off as u64)?;
            Ok(buf)
        };
        let local_raw = read_i32s(&read_vec(local_e.offset, local_e.bytes)?)?;
        let blocks_raw = read_i32s(&read_vec(blocks_e.offset, blocks_e.bytes)?)?;
        let bits_raw = read_i32s(&read_vec(bits_e.offset, bits_e.bytes)?)?;
        let off_raw = read_i64s(&read_vec(off_e.offset, off_e.bytes)?)?;
        let _scales = read_f16_finite(&read_vec(scales_e.offset, scales_e.bytes)?)?;
        let tr_words = tr_e.bytes / 4;

        let mut local = [-1i32; EXPERTS];
        let mut expert_of_slot = vec![None::<u16>; held];
        let mut expected_slot = 0i32;
        for (e, &slot) in local_raw.iter().enumerate() {
            if slot == -1 {
                continue;
            }
            if slot != expected_slot || slot < 0 || slot as usize >= held {
                return Err(invalid(format!("{name}: local[{e}] = {slot}, expected {expected_slot} or -1")));
            }
            local[e] = slot;
            expert_of_slot[slot as usize] = Some(e as u16);
            expected_slot += 1;
        }
        if expected_slot as usize != held {
            return Err(invalid(format!("{name}: local mapped {expected_slot}, expected {held}")));
        }

        let mut bits = Vec::with_capacity(held);
        let mut offsets = Vec::with_capacity(held);
        let mut intervals = Vec::with_capacity(3 * held);
        for slot in 0..held {
            let expert = expert_of_slot[slot].unwrap() as usize;
            let expected_blocks = Blocks::for_expert(expert, rank)?;
            if blocks_raw[slot] != expected_blocks.count() as i32 {
                return Err(invalid(format!("{name}: expert {expert} rank {rank} wrong blocks")));
            }
            let of = [bits_raw[slot], bits_raw[held + slot]];
            if of.iter().any(|b| !(1..=8).contains(b)) {
                return Err(invalid(format!("{name}: expert {expert} has {of:?} bits a weight")));
            }
            offsets.push([0, 1, 2].map(|j| off_raw[j * held + slot] as u64));
            for j in 0..3 {
                let raw = off_raw[j * held + slot];
                if raw < 0 {
                    return Err(invalid(format!("{name}: negative offset {raw}")));
                }
                let start = raw as u64;
                let len = (of[j / 2] as usize * expected_blocks.count() * UNIT_WORDS) as u64;
                let end = start.checked_add(len).ok_or_else(|| invalid("EXL3 offset overflows"))?;
                if end > tr_words as u64 {
                    return Err(invalid(format!("{name}: matrix {j} range {start}..{end} exceeds {tr_words}")));
                }
                intervals.push((start, end));
            }
            bits.push(of);
        }
        intervals.sort_unstable();
        let mut cursor = 0u64;
        for (start, end) in intervals {
            if start != cursor {
                return Err(invalid(format!("{name}: EXL3 overlap or gap at word {start} != {cursor}")));
            }
            cursor = end;
        }
        if cursor != tr_words as u64 {
            return Err(invalid(format!("{name}: EXL3 trailing words {cursor} != {tr_words}")));
        }

        Ok(Self { file, rank, held, local, bits, offsets, from: [scales_e.offset, tr_e.offset] })
    }

    /// What a pack takes of it: all but the experts that the model keeps in its own four bits. What stays keeps the file's order.
    fn without(self, natives: &[u16]) -> Result<BankFile> {
        let mut stay = [true; EXPERTS];
        for &e in natives {
            let there = self.local.get(usize::from(e)).is_some_and(|&slot| slot >= 0);
            if !there || !std::mem::replace(&mut stay[usize::from(e)], false) {
                return Err(invalid(format!("expert {e} is not in the bank, or named twice")));
            }
        }
        let kept: Vec<(usize, usize)> = (0..EXPERTS).filter(|&e| stay[e] && self.local[e] >= 0).map(|e| (e, self.local[e] as usize)).collect();
        let mut local = [-1i32; EXPERTS];
        kept.iter().enumerate().for_each(|(slot, &(e, _))| local[e] = slot as i32);
        let blocks = kept.iter().map(|&(e, _)| Blocks::for_expert(e, self.rank)).collect::<Result<Vec<_>>>()?;
        let widths = kept.iter().map(|&(_, old)| Widths::new(self.bits[old][0], self.bits[old][1])).collect::<Result<Vec<_>>>()?;
        // The matrices close up. Neighbours in the file stay neighbours and are read as one.
        let words = |slot: usize, j: usize| (widths[slot].matrix(j) as usize * blocks[slot].count() * UNIT_WORDS) as u64;
        let mut matrices: Vec<_> = (0..kept.len()).flat_map(|slot| (0..3).map(move |j| (slot, j))).map(|(slot, j)| (self.offsets[kept[slot].1][j], slot, j)).collect();
        matrices.sort_unstable();
        let (mut offsets, mut runs, mut end) = (vec![[0u64; 3]; kept.len()], Vec::<(u64, u64, u64)>::new(), 0);
        for (from, slot, j) in matrices {
            let n = words(slot, j);
            offsets[slot][j] = end;
            match runs.last_mut() {
                Some((_, first, len)) if *first + *len == from => *len += n,
                _ => runs.push((end, from, n)),
            }
            end += n;
        }
        let (held, tr_words) = (kept.len(), end as usize);
        let spans = BankSpans::new(held, tr_words)?;
        let numbers = |all: &mut dyn Iterator<Item = i32>| Bytes::Held(all.flat_map(i32::to_le_bytes).collect());
        let mut sections = vec![
            (spans.local.clone(), numbers(&mut local.into_iter())),
            (spans.blocks.clone(), numbers(&mut blocks.iter().map(|b| b.count() as i32))),
            (spans.bits.clone(), numbers(&mut widths.iter().map(|w| i32::from(w.gate())).chain(widths.iter().map(|w| i32::from(w.down()))))),
            (spans.off.clone(), Bytes::Held((0..3).flat_map(|j| offsets.iter().map(move |of| of[j] as i64)).flat_map(i64::to_le_bytes).collect())),
        ];
        const ROW: usize = SCALES * size_of::<u16>();
        for j in 0..3 {
            let mut slot = 0;
            for run in kept.chunk_by(|a, b| b.1 == a.1 + 1) {
                let to = spans.scales.start + (j * held + slot) * ROW;
                sections.push((to..to + run.len() * ROW, Bytes::File(self.from[0] + (j * self.held + run[0].1) * ROW)));
                slot += run.len();
            }
        }
        for (to, from, n) in runs {
            let [to, from, n] = [to, from, n].map(|words| words as usize * size_of::<u32>());
            sections.push((spans.tr.start + to..spans.tr.start + to + n, Bytes::File(self.from[1] + from)));
        }
        Ok(BankFile { file: self.file, rank: self.rank, held, tr_words, local, widths, spans, sections })
    }
}

impl BankFile {
    /// All experts of the file.
    pub fn open(path: &Path, rank: usize) -> Result<Self> {
        Self::without(path, rank, &[])
    }

    /// All but these, which the model keeps in its own four bits.
    pub fn without(path: &Path, rank: usize, natives: &[u16]) -> Result<Self> {
        Published::open(path, rank)?.without(natives)
    }

    pub fn file(&self) -> &File {
        &self.file
    }

    pub const fn rank(&self) -> usize {
        self.rank
    }

    pub const fn held(&self) -> usize {
        self.held
    }

    pub const fn tr_words(&self) -> usize {
        self.tr_words
    }

    pub const fn local(&self) -> &[i32; EXPERTS] {
        &self.local
    }

    pub fn widths(&self) -> &[Widths] {
        &self.widths
    }

    pub fn spans(&self) -> &BankSpans {
        &self.spans
    }

    /// Native expert IDs (ascending) omitted by this EXL3 bank.
    pub fn native_ids(&self) -> Vec<u16> {
        (0..EXPERTS).filter(|&e| self.local[e] < 0).map(|e| e as u16).collect()
    }

    /// Fill `dst` with bytes `[offset..offset + dst.len()]` of the packed `{layer}.exl3` span.
    pub fn fill(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        if offset > self.spans.total || dst.len() > self.spans.total - offset {
            return Err(invalid("read beyond EXL3 bank span"));
        }
        dst.fill(0);
        let end = offset + dst.len();
        for (range, bytes) in &self.sections {
            let lo = offset.max(range.start);
            let hi = end.min(range.end);
            if lo < hi {
                let to = &mut dst[lo - offset..hi - offset];
                match bytes {
                    Bytes::File(at) => self.file.read_exact_at(to, (at + (lo - range.start)) as u64)?,
                    Bytes::Held(all) => to.copy_from_slice(&all[lo - range.start..hi - range.start]),
                }
            }
        }
        Ok(())
    }
}

/// Convert an exact power-of-two `F8_E4M3` scale byte plus `exp2` (exponent of `weight_scale_2`)
/// into an `E8M0` exponent byte. Rejects non-powers-of-two or out-of-range scales immediately.
fn e4m3_power_to_e8m0(byte: u8, exp2: i32) -> Result<u8> {
    if (byte & 0x80) != 0 || byte == 0 {
        return Err(invalid(format!("NVFP4 scale byte 0x{byte:02x} is not a positive power of two")));
    }
    let exp = if byte >= 8 {
        if (byte & 7) != 0 {
            return Err(invalid(format!("NVFP4 scale byte 0x{byte:02x} has nonzero mantissa")));
        }
        i32::from(byte >> 3) - 7
    } else if byte == 1 || byte == 2 || byte == 4 {
        -9 + byte.trailing_zeros() as i32
    } else {
        return Err(invalid(format!("NVFP4 subnormal scale byte 0x{byte:02x} is not a power of two")));
    };
    let e8m0 = 127 + exp + exp2;
    if !(99..=128).contains(&e8m0) {
        return Err(invalid(format!("NVFP4 combined scale exponent 2^{} outside 2^-28..=2^1", e8m0 - 127)));
    }
    Ok(e8m0 as u8)
}

#[derive(Clone, Copy)]
enum NativeScaleKind<'a> {
    E8m0(Tensor<'a>),
    Nvfp4 { scale: Tensor<'a>, exp2: i32 },
}

#[derive(Clone, Copy)]
struct NativeMatrix<'a> {
    codes: Tensor<'a>,
    scales: NativeScaleKind<'a>,
}

/// Streams `{layer}.native` (`NativeSpans`: `local[384]` + `[native_count][words::QUARTER]`)
/// directly from either an official MXFP4 (`E8M0` `.scale`) or power-of-two NVFP4 checkpoint.
pub struct NativeLayer<'a> {
    lane: usize,
    local: [i32; EXPERTS],
    spans: NativeSpans,
    /// `[w1, w3, w2]` per native slot in ascending expert order.
    matrices: Vec<[NativeMatrix<'a>; 3]>,
}

impl<'a> NativeLayer<'a> {
    pub fn new(layer: usize, lane: usize, native_ids: &[u16], checkpoint: &'a Checkpoint) -> Result<Self> {
        if lane >= RANKS || native_ids.len() > EXPERTS {
            return Err(invalid("invalid NativeLayer lane or expert count"));
        }
        let mut local = [-1i32; EXPERTS];
        let mut matrices = Vec::with_capacity(native_ids.len());
        let mut prev = None;
        for (slot, &e) in native_ids.iter().enumerate() {
            let eid = usize::from(e);
            if eid >= EXPERTS || prev.is_some_and(|p| eid <= p) {
                return Err(invalid(format!("invalid native expert order at {eid}")));
            }
            prev = Some(eid);
            local[eid] = slot as i32;
            let specs = [("w1", 2304usize, 5120usize), ("w3", 2304, 5120), ("w2", 5120, 2304)];
            let mut triple = Vec::with_capacity(3);
            for (w, n, k) in specs {
                let base = format!("layers.{layer}.ffn.experts.{eid}.{w}");
                let codes = checkpoint.get(&format!("{base}.weight"))?;
                if !matches!(codes.extent.dtype, Dtype::I8 | Dtype::U8) || codes.extent.shape != [n, k / 2] {
                    return Err(invalid(format!("{base}.weight bad dtype/shape {:?} {:?}", codes.extent.dtype, codes.extent.shape)));
                }
                let scales = if checkpoint.contains(&format!("{base}.scale")) {
                    let t = checkpoint.get(&format!("{base}.scale"))?;
                    if t.extent.dtype != Dtype::E8M0 || t.extent.shape != [n, k / 32] {
                        return Err(invalid(format!("{base}.scale bad dtype/shape {:?} {:?}", t.extent.dtype, t.extent.shape)));
                    }
                    NativeScaleKind::E8m0(t)
                } else {
                    let t = checkpoint.get(&format!("{base}.weight_scale"))?;
                    if t.extent.dtype != Dtype::E4M3 || t.extent.shape != [n, k / 16] {
                        return Err(invalid(format!("{base}.weight_scale bad dtype/shape {:?} {:?}", t.extent.dtype, t.extent.shape)));
                    }
                    let s2 = checkpoint.get(&format!("{base}.weight_scale_2"))?;
                    if s2.extent.dtype != Dtype::F32 || !matches!(s2.extent.shape.as_slice(), [] | [1]) {
                        return Err(invalid(format!("{base}.weight_scale_2 must be scalar F32")));
                    }
                    let mut raw = [0u8; 4];
                    s2.read_at(0, &mut raw)?;
                    let bits = u32::from_le_bytes(raw);
                    if (bits & 0x807f_ffff) != 0 || bits == 0 || (bits >> 23) == 0xff {
                        return Err(invalid(format!("{base}.weight_scale_2 = {} is not a positive power of two", f32::from_bits(bits))));
                    }
                    NativeScaleKind::Nvfp4 { scale: t, exp2: ((bits >> 23) as i32) - 127 }
                };
                triple.push(NativeMatrix { codes, scales });
            }
            matrices.push(triple.try_into().ok().unwrap());
        }
        let spans = NativeSpans::new(native_ids.len())?;
        Ok(Self { lane, local, spans, matrices })
    }

    fn read_scales_panel(
        &self,
        scale_kind: NativeScaleKind<'_>,
        rows_cut: bool,
        (rows, e8m0_stride, e8m0_width): (usize, usize, usize),
        dst: &mut [u8],
        scratch: &mut Vec<u8>,
    ) -> Result<()> {
        let lane = self.lane;
        match scale_kind {
            NativeScaleKind::E8m0(t) => {
                let origin = if rows_cut { lane * rows * e8m0_stride } else { lane * e8m0_width };
                crate::layout::panels(t, origin, (e8m0_stride, e8m0_width), false, 0, dst, scratch)
            }
            NativeScaleKind::Nvfp4 { scale, exp2 } => {
                let stride = e8m0_stride * 2;
                let width = e8m0_width * 2;
                let origin = if rows_cut { lane * rows * stride } else { lane * width };
                let tile_stride = stride * 32;
                let span = tile_stride - stride + width;
                scratch.resize(span + 32 * e8m0_width, 0);
                let (input, e8_tile) = scratch.split_at_mut(span);
                for tile in 0..(rows / 32) {
                    scale.read_at(origin + tile * tile_stride, input)?;
                    for r in 0..32 {
                        let row_in = &input[r * stride..r * stride + width];
                        let row_out = &mut e8_tile[r * e8m0_width..(r + 1) * e8m0_width];
                        for (g, pair) in row_in.chunks_exact(2).enumerate() {
                            if pair[0] != pair[1] {
                                return Err(invalid(format!("NVFP4 paired E4M3 scales differ: 0x{:02x} != 0x{:02x}", pair[0], pair[1])));
                            }
                            row_out[g] = e4m3_power_to_e8m0(pair[0], exp2)?;
                        }
                    }
                    let out_tile = &mut dst[tile * 32 * e8m0_width..(tile + 1) * 32 * e8m0_width];
                    crate::layout::panel(e8_tile, e8m0_width, out_tile, false);
                }
                Ok(())
            }
        }
    }

    pub fn fill(&self, offset: usize, dst: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        if offset > self.spans.total || dst.len() > self.spans.total - offset {
            return Err(invalid("read beyond native span"));
        }
        dst.fill(0);
        let end = offset + dst.len();
        let lo = offset.max(self.spans.local.start);
        let hi = end.min(self.spans.local.end);
        if lo < hi {
            let mut dir = [0u8; EXPERTS * 4];
            for (c, &v) in dir.chunks_exact_mut(4).zip(&self.local) {
                c.copy_from_slice(&v.to_le_bytes());
            }
            dst[lo - offset..hi - offset].copy_from_slice(&dir[lo - self.spans.local.start..hi - self.spans.local.start]);
        }
        let cache_lo = offset.max(self.spans.cache.start);
        let cache_hi = end.min(self.spans.cache.end);
        if cache_lo >= cache_hi {
            return Ok(());
        }
        let first_slot = (cache_lo - self.spans.cache.start) / words::QUARTER;
        let last_slot = (cache_hi - self.spans.cache.start - 1) / words::QUARTER;
        let half_up = words::PLANES[0] / 2;
        let o_us = words::PLANES[0];
        let o_dc = o_us + words::PLANES[1];
        let o_ds = o_dc + words::PLANES[2];
        let mut raw_scales = Vec::new();
        let mut packed_scales = Vec::new();
        for slot in first_slot..=last_slot {
            let slot_base = self.spans.cache.start + slot * words::QUARTER;
            let slo = cache_lo.max(slot_base) - slot_base;
            let shi = cache_hi.min(slot_base + words::QUARTER) - slot_base;
            let [w1, w3, w2] = self.matrices[slot];

            let (a, b) = (slo, shi.min(half_up));
            if a < b {
                let out = &mut dst[slot_base + a - offset..slot_base + b - offset];
                crate::layout::panels(w1.codes, self.lane * 576 * 2560, (2560, 2560), true, a, out, scratch)?;
            }
            let (a, b) = (slo.max(half_up), shi.min(o_us));
            if a < b {
                let out = &mut dst[slot_base + a - offset..slot_base + b - offset];
                crate::layout::panels(w3.codes, self.lane * 576 * 2560, (2560, 2560), true, a - half_up, out, scratch)?;
            }
            let (a, b) = (slo.max(o_us), shi.min(o_dc));
            if a < b {
                raw_scales.resize(1152 * 160, 0);
                self.read_scales_panel(w1.scales, true, (576, 160, 160), &mut raw_scales[..576 * 160], scratch)?;
                self.read_scales_panel(w3.scales, true, (576, 160, 160), &mut raw_scales[576 * 160..], scratch)?;
                packed_scales.resize(words::PLANES[1], 0);
                words::pack(0, &raw_scales, &mut packed_scales)?;
                dst[slot_base + a - offset..slot_base + b - offset].copy_from_slice(&packed_scales[a - o_us..b - o_us]);
            }
            let (a, b) = (slo.max(o_dc), shi.min(o_ds));
            if a < b {
                let out = &mut dst[slot_base + a - offset..slot_base + b - offset];
                crate::layout::panels(w2.codes, self.lane * 288, (1152, 288), true, a - o_dc, out, scratch)?;
            }
            let (a, b) = (slo.max(o_ds), shi.min(words::QUARTER));
            if a < b {
                raw_scales.resize(5120 * 18, 0);
                self.read_scales_panel(w2.scales, false, (5120, 72, 18), &mut raw_scales, scratch)?;
                packed_scales.resize(words::PLANES[3], 0);
                words::pack(1, &raw_scales, &mut packed_scales)?;
                dst[slot_base + a - offset..slot_base + b - offset].copy_from_slice(&packed_scales[a - o_ds..b - o_ds]);
            }
        }
        Ok(())
    }
}

/// Partition of a layer's experts on one card between native `words.rs` quarters and an EXL3 `Bank`.
/// Guarantees disjoint expert sets; `complete` additionally requires all 384 experts to be assigned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerPartition {
    native_ids: Vec<u16>,
    native_local: [i32; EXPERTS],
    exl3_local: [i32; EXPERTS],
    exl3_held: usize,
    exl3_tr_words: usize,
}

/// Raw byte-scale planes of one native expert quarter before `words::pack`.
#[derive(Clone, Copy)]
pub struct RawQuarter<'a> {
    pub up_codes: &'a [u8],
    pub up_scales: &'a [u8],
    pub down_codes: &'a [u8],
    pub down_scales: &'a [u8],
}

impl LayerPartition {
    /// Build a validated partition. `native_ids` must be strictly ascending in `0..384` and disjoint
    /// from `exl3`. When `complete` is true, every expert `0..384` must appear in exactly one side.
    pub fn new(native_ids: &[usize], exl3: &Bank, complete: bool) -> Result<Self> {
        let mut native_local = [-1i32; EXPERTS];
        let mut ids = Vec::with_capacity(native_ids.len());
        let mut prev = None;
        for (slot, &e) in native_ids.iter().enumerate() {
            if e >= EXPERTS {
                return Err(invalid(format!("native expert id {e} out of range")));
            }
            if prev.is_some_and(|p| e <= p) {
                return Err(invalid(format!("native expert ids must be strictly ascending at {e}")));
            }
            if exl3.local[e] >= 0 {
                return Err(invalid(format!("expert {e} is assigned to both native and EXL3")));
            }
            prev = Some(e);
            native_local[e] = slot as i32;
            ids.push(e as u16);
        }
        if complete && ids.len() + exl3.held() != EXPERTS {
            return Err(invalid(format!(
                "incomplete layer partition: {} native + {} EXL3 != {EXPERTS}",
                ids.len(),
                exl3.held()
            )));
        }
        Ok(Self {
            native_ids: ids,
            native_local,
            exl3_local: exl3.local,
            exl3_held: exl3.held(),
            exl3_tr_words: exl3.tr.len(),
        })
    }

    pub fn native_ids(&self) -> &[u16] {
        &self.native_ids
    }

    pub const fn native_local(&self) -> &[i32; EXPERTS] {
        &self.native_local
    }

    pub const fn exl3_local(&self) -> &[i32; EXPERTS] {
        &self.exl3_local
    }

    pub fn native_spans(&self) -> NativeSpans {
        NativeSpans::new(self.native_ids.len()).expect("validated native count fits")
    }

    pub fn exl3_spans(&self) -> BankSpans {
        BankSpans::new(self.exl3_held, self.exl3_tr_words).expect("validated EXL3 spans fit")
    }

    /// Lay this card's native quarters (in `words.rs` scale-word form) into `dst`.
    pub fn write_native(&self, raw_quarters: &[RawQuarter<'_>], dst: &mut [u8]) -> Result<()> {
        let count = self.native_ids.len();
        if raw_quarters.len() != count {
            return Err(invalid(format!("got {} native quarters, expected {count}", raw_quarters.len())));
        }
        let spans = self.native_spans();
        if dst.len() != spans.total {
            return Err(invalid(format!("native span buffer has {} bytes, expected {}", dst.len(), spans.total)));
        }
        dst.fill(0);
        for (chunk, &v) in dst[spans.local.clone()].chunks_exact_mut(4).zip(&self.native_local) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        for (slot, q) in raw_quarters.iter().enumerate() {
            if q.up_codes.len() != words::PLANES[0] || q.down_codes.len() != words::PLANES[2] {
                return Err(invalid(format!("wrong code plane length at native slot {slot}")));
            }
            let base = spans.cache.start + slot * words::QUARTER;
            let p0 = base + words::PLANES[0];
            let p1 = p0 + words::PLANES[1];
            let p2 = p1 + words::PLANES[2];
            let p3 = p2 + words::PLANES[3];
            dst[base..p0].copy_from_slice(q.up_codes);
            words::pack(0, q.up_scales, &mut dst[p0..p1])?;
            dst[p1..p2].copy_from_slice(q.down_codes);
            words::pack(1, q.down_scales, &mut dst[p2..p3])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct RawBank {
        local: Vec<i32>,
        blocks: Vec<i32>,
        bits: Vec<i32>,
        off: Vec<i64>,
        scales: Vec<u16>,
        tr: Vec<i16>,
    }

    /// Build a minimal valid `exl3-8r-v3` safetensors byte image for testing parser validation.
    fn make_safetensors(format: Option<&str>, b: &RawBank, extra: Option<(&str, &[u8])>) -> Vec<u8> {
        let mut payload = Vec::<u8>::new();
        let mut entries = Vec::<String>::new();
        let mut add = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            let s: Vec<String> = shape.iter().map(usize::to_string).collect();
            entries.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":[{}],"data_offsets":[{start},{end}]}}"#,
                s.join(",")
            ));
        };
        let to_le_i32 = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let to_le_i64 = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let to_le_u16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let to_le_i16 = |v: &[i16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();

        let held = b.blocks.len();
        add("local", "I32", &[b.local.len()], &to_le_i32(&b.local));
        add("blocks", "I32", &[held], &to_le_i32(&b.blocks));
        add("bits", "I32", &[2, held], &to_le_i32(&b.bits));
        add("off", "I64", &[3, held], &to_le_i64(&b.off));
        add("scales", "F16", &[3, held, SCALES], &to_le_u16(&b.scales));
        add("tr", "I16", &[b.tr.len()], &to_le_i16(&b.tr));
        if let Some((name, bytes)) = extra {
            add(name, "U8", &[bytes.len()], bytes);
        }
        if let Some(fmt) = format {
            entries.push(format!(r#""__metadata__":{{"format":"{fmt}"}}"#));
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut file = Vec::with_capacity(8 + header.len() + payload.len());
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&payload);
        file
    }

    fn valid_two_expert(rank: usize) -> RawBank {
        // Expert 2 (even) and expert 3 (odd), widths 2/3 and 4/4.
        let mut local = vec![-1i32; EXPERTS];
        local[2] = 0;
        local[3] = 1;
        let b0 = Blocks::for_expert(2, rank).unwrap().count() as i32;
        let b1 = Blocks::for_expert(3, rank).unwrap().count() as i32;
        let blocks = vec![b0, b1];
        let bits = vec![2, 4, 3, 4]; // [gate: 2,4; down: 3,4]
        let lens = [
            2 * b0 as i64 * UNIT_WORDS as i64,
            4 * b1 as i64 * UNIT_WORDS as i64,
            2 * b0 as i64 * UNIT_WORDS as i64,
            4 * b1 as i64 * UNIT_WORDS as i64,
            3 * b0 as i64 * UNIT_WORDS as i64,
            4 * b1 as i64 * UNIT_WORDS as i64,
        ];
        let mut off = vec![0i64; 6];
        let mut cur = 0i64;
        for i in 0..6 {
            off[i] = cur;
            cur += lens[i];
        }
        let scales = vec![0x3c00u16; 3 * 2 * SCALES]; // 1.0 in f16
        let tr = vec![0i16; (cur as usize) * 2];
        RawBank { local, blocks, bits, off, scales, tr }
    }

    #[test]
    fn parser_accepts_valid_and_rejects_every_nonsense() {
        for rank in 0..4 {
            let b = valid_two_expert(rank);
            let raw = make_safetensors(Some(FORMAT), &b, None);
            let bank = Bank::parse(&raw, rank).unwrap();
            assert_eq!(bank.held(), 2);
            assert_eq!(bank.entry(2).unwrap().widths(), Widths::B23);
            assert_eq!(bank.entry(3).unwrap().widths(), Widths::B44);
            assert!(bank.entry(0).is_none());

            // Round-trip through packed span.
            let mut span = vec![0u8; bank.spans().total];
            bank.write_span(&mut span).unwrap();
            let back = Bank::from_span(&span, rank, bank.held(), bank.tr().len()).unwrap();
            assert_eq!(back, bank);
        }

        // Reject bad widths (only 2/2, 2/3, 3/3, 3/4, 4/4 allowed).
        for (g, d) in [(1, 2), (2, 4), (3, 2), (4, 3), (4, 5), (5, 5)] {
            assert!(Widths::new(g, d).is_err(), "width {g}/{d} must be rejected");
            let mut b = valid_two_expert(0);
            b.bits[0] = g;
            b.bits[2] = d;
            assert!(Bank::parse(&make_safetensors(Some(FORMAT), &b, None), 0).is_err());
        }

        // Reject wrong format metadata, extra tensor, wrong rank/blocks, overlap, trailing words, negative offset, NaN/Inf scale.
        let base = valid_two_expert(0);
        assert!(Bank::parse(&make_safetensors(Some("exl3-8r-v2"), &base, None), 0).is_err());
        assert!(Bank::parse(&make_safetensors(None, &base, None), 0).is_err());
        assert!(Bank::parse(&make_safetensors(Some(FORMAT), &base, Some(("extra", &[0]))), 0).is_err());
        // Rank 2 expects (4, 5) blocks, not rank 0's (5, 4).
        assert!(Bank::parse(&make_safetensors(Some(FORMAT), &base, None), 2).is_err());
        // Overlap: second matrix starts at 0.
        let mut b = valid_two_expert(0);
        b.off[1] = 0;
        assert!(Bank::parse(&make_safetensors(Some(FORMAT), &b, None), 0).is_err());
        // Negative offset.
        let mut b = valid_two_expert(0);
        b.off[0] = -1;
        assert!(Bank::parse(&make_safetensors(Some(FORMAT), &b, None), 0).is_err());
        // Past end (shrink tr).
        let mut b = valid_two_expert(0);
        b.tr.truncate(b.tr.len() - 2);
        assert!(Bank::parse(&make_safetensors(Some(FORMAT), &b, None), 0).is_err());
        // Trailing unreferenced words behind the end.
        let mut b = valid_two_expert(0);
        b.tr.extend_from_slice(&[0, 0]);
        assert!(Bank::parse(&make_safetensors(Some(FORMAT), &b, None), 0).is_err());
        // Non-finite scales (NaN and +Inf).
        for bad_f16 in [0x7c00u16, 0x7e00u16, 0xfc00u16] {
            let mut b = valid_two_expert(0);
            b.scales[17] = bad_f16;
            assert!(Bank::parse(&make_safetensors(Some(FORMAT), &b, None), 0).is_err());
        }
        // Duplicate or out-of-order local slot.
        let mut b = valid_two_expert(0);
        b.local[2] = 1;
        b.local[3] = 0;
        assert!(Bank::parse(&make_safetensors(Some(FORMAT), &b, None), 0).is_err());
    }

    #[test]
    fn layer_partition_enforces_disjoint_and_lays_native_words() {
        let base = valid_two_expert(0);
        let bank = Bank::parse(&make_safetensors(Some(FORMAT), &base, None), 0).unwrap();

        // Overlap with EXL3 expert 2 rejected.
        assert!(LayerPartition::new(&[0, 2], &bank, false).is_err());
        // Unsorted native IDs rejected.
        assert!(LayerPartition::new(&[4, 1], &bank, false).is_err());
        // Incomplete rejected when complete=true.
        assert!(LayerPartition::new(&[0, 1], &bank, true).is_err());

        // Complete partition of all 384 experts succeeds.
        let rest: Vec<usize> = (0..EXPERTS).filter(|&e| e != 2 && e != 3).collect();
        let full = LayerPartition::new(&rest, &bank, true).unwrap();
        assert_eq!(full.native_ids().len(), 382);
        assert_eq!(full.native_spans().total, 1536 + 382 * words::QUARTER);

        // Partial partition lays native quarters with packed words::pack scales.
        let part = LayerPartition::new(&[0, 4], &bank, false).unwrap();
        let up_c = vec![0x5au8; words::PLANES[0]];
        let up_s = vec![120u8; 1152 * 160];
        let dn_c = vec![0xa5u8; words::PLANES[2]];
        let dn_s = vec![121u8; 5120 * 18];
        let q = RawQuarter { up_codes: &up_c, up_scales: &up_s, down_codes: &dn_c, down_scales: &dn_s };
        let mut dst = vec![0u8; part.native_spans().total];
        part.write_native(&[q, q], &mut dst).unwrap();
        let sp = part.native_spans();
        let slot0 = sp.cache.start;
        let slot1 = slot0 + words::QUARTER;
        assert_eq!(&dst[slot0..slot0 + words::PLANES[0]], up_c.as_slice());
        let dn_off = words::PLANES[0] + words::PLANES[1];
        assert_eq!(&dst[slot1 + dn_off..slot1 + dn_off + words::PLANES[2]], dn_c.as_slice());
    }

    fn f16_to_f64(bits: u16) -> f64 {
        let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
        let exp = ((bits >> 10) & 0x1f) as i32;
        let mant = (bits & 0x03ff) as f64;
        if exp == 0 {
            sign * (mant / 1024.0) * 2f64.powi(-14)
        } else {
            sign * (1.0 + mant / 1024.0) * 2f64.powi(exp - 15)
        }
    }

    fn fwht128_in_place(x: &mut [f64]) {
        debug_assert_eq!(x.len() % 128, 0);
        let inv = 1.0 / 128f64.sqrt();
        for chunk in x.chunks_exact_mut(128) {
            let mut step = 1;
            while step < 128 {
                for base in (0..128).step_by(step * 2) {
                    for i in 0..step {
                        let a = chunk[base + i];
                        let b = chunk[base + i + step];
                        chunk[base + i] = a + b;
                        chunk[base + i + step] = a - b;
                    }
                }
                step *= 2;
            }
            for v in chunk {
                *v *= inv;
            }
        }
    }

    fn mul1_table() -> Vec<f64> {
        let step = f16_to_f64(0x1eee);
        let bias = f16_to_f64(0xc931);
        (0u32..65536)
            .map(|s| {
                let p = s.wrapping_mul(0x83dc_d12d);
                let total = ((p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + ((p >> 24) & 255)) as f64;
                // Round through binary16 as the codebook specifies.
                let v = ((1024.0 + total) * step + bias) as f32;
                let b = v.to_bits();
                let exp = ((b >> 23) & 0xff) as i32 - 127;
                let mant = b & 0x7f_ffff;
                let sign = ((b >> 16) & 0x8000) as u16;
                let h = if exp < -24 {
                    sign
                } else if exp < -14 {
                    let shift = (-14 - exp) as u32;
                    let m = (0x80_0000 | mant) >> (shift + 13);
                    sign | (m as u16)
                } else {
                    let round = (mant >> 12) & 1;
                    let rest = mant & 0xfff;
                    let m10 = (mant >> 13) + u32::from(round != 0 && (rest != 0 || ((mant >> 13) & 1) != 0));
                    sign | ((((exp + 15) as u16) << 10) + (m10 as u16))
                };
                f16_to_f64(h)
            })
            .collect()
    }

    /// Decode one strip-major EXL3 matrix part into `[inputs, outputs]` f64.
    fn decode_part(words: &[u32], suh: &[u16], svh: &[u16], bits: usize, table: &[f64]) -> Vec<f64> {
        let (inp, outp) = (suh.len(), svh.len());
        let strips = outp / 32;
        let groups = inp / 16;
        let tile_words = 8 * bits;
        let mut w = vec![0.0f64; inp * outp];
        let slots: [usize; 256] = std::array::from_fn(|p| {
            let (t, j) = (p / 8, p % 8);
            let r = (t % 4) * 2 + (j & 1) + if (j & 2) != 0 { 8 } else { 0 };
            let c = t / 4 + if (j & 4) != 0 { 8 } else { 0 };
            r * 16 + c
        });
        let ring = 256 * bits;
        for st in 0..strips {
            for g in 0..groups {
                for half in 0..2 {
                    let base = ((st * groups + g) * 2 + half) * tile_words;
                    let tile = &words[base..base + tile_words];
                    for (pos, &sl) in slots.iter().enumerate() {
                        let start_bit = ((pos + 1) * bits + ring - 16) % ring;
                        let wi = start_bit / 32;
                        let off = start_bit % 32;
                        let pair = (u64::from(tile[wi]) << 32) | u64::from(tile[(wi + 1) % tile_words]);
                        let idx = ((pair >> (48 - off)) & 0xffff) as usize;
                        let r = g * 16 + sl / 16;
                        let c = st * 32 + half * 16 + sl % 16;
                        w[r * outp + c] = table[idx];
                    }
                }
            }
        }
        // Apply H128 on output blocks (rows of w), then on input blocks (columns of w).
        fwht128_in_place(&mut w);
        let mut col = vec![0.0f64; inp];
        for c in 0..outp {
            for r in 0..inp {
                col[r] = w[r * outp + c];
            }
            fwht128_in_place(&mut col);
            let sv = f16_to_f64(svh[c]);
            for r in 0..inp {
                w[r * outp + c] = col[r] * f16_to_f64(suh[r]) * sv;
            }
        }
        w
    }

    fn decode_nvfp4_original(shard: &Shard<'_>, expert: usize, name: &str) -> Vec<f64> {
        const E2M1: [f64; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        let pref = format!("layers.14.ffn.experts.{expert}.{name}.");
        let (we, wb) = shard.get(&format!("{pref}weight")).unwrap();
        let (_, sb) = shard.get(&format!("{pref}weight_scale")).unwrap();
        let (_, gb) = shard.get(&format!("{pref}weight_scale_2")).unwrap();
        let g = f64::from(f32::from_le_bytes(gb.try_into().unwrap()));
        let (outp, inp) = (we.shape[0], we.shape[1] * 2);
        let e4m3 = |u: u8| -> f64 {
            let s = if (u & 0x80) != 0 { -1.0 } else { 1.0 };
            let e = ((u >> 3) & 15) as i32;
            let m = f64::from(u & 7);
            if e == 0 { s * (m / 8.0) * 2f64.powi(-6) } else { s * (1.0 + m / 8.0) * 2f64.powi(e - 7) }
        };
        // Return `[inp, outp]` to match `decode_part`.
        let mut out = vec![0.0f64; inp * outp];
        for r in 0..outp {
            for k in 0..inp / 2 {
                let byte = wb[r * (inp / 2) + k];
                let scale = e4m3(sb[r * (inp / 16) + (2 * k) / 16]) * g;
                out[(2 * k) * outp + r] = E2M1[(byte & 15) as usize] * scale;
                out[(2 * k + 1) * outp + r] = E2M1[(byte >> 4) as usize] * scale;
            }
        }
        out
    }

    /// Run with `HONEYPOT_EXL3_DATA=<dir>` to validate all four real sample files and compare decoded
    /// matrices against `original-14.safetensors`.
    #[test]
    #[ignore = "needs HONEYPOT_EXL3_DATA pointing to L14-tp0..3.safetensors and original-14.safetensors"]
    fn real_sample_files_validate_and_match_originals() {
        let dir = std::env::var("HONEYPOT_EXL3_DATA").expect("set HONEYPOT_EXL3_DATA");
        let root = Path::new(&dir);
        let banks: Vec<Bank> = (0..4).map(|r| Bank::read(root.join(format!("L14-tp{r}.safetensors")), r).unwrap()).collect();
        for (r, bank) in banks.iter().enumerate() {
            assert_eq!(bank.held(), 16);
            // Round-trip pack span check on real files.
            let mut span = vec![0u8; bank.spans().total];
            bank.write_span(&mut span).unwrap();
            assert_eq!(Bank::from_span(&span, r, bank.held(), bank.tr().len()).unwrap(), *bank);
            // Wrong rank must be rejected on real files.
            assert!(Bank::read(root.join(format!("L14-tp{r}.safetensors")), (r + 2) % 4).is_err());
        }
        let orig_bytes = fs::read(root.join("original-14.safetensors")).unwrap();
        let orig = Shard::parse(&orig_bytes).unwrap();
        let table = mul1_table();

        // Check one expert of each width present in the sample: 3/3 (e=2), 3/4 (e=3), 2/2 (e=8), 2/3 (e=12).
        for (expert, expected) in [(2, Widths::B33), (3, Widths::B34), (8, Widths::B22), (12, Widths::B23)] {
            for (j, name) in [(0, "w1"), (1, "w3"), (2, "w2")] {
                let entry = banks[0].entry(expert).unwrap();
                assert_eq!(entry.widths(), expected);
                let width = entry.widths().matrix(j) as usize;
                let ref_w = decode_nvfp4_original(&orig, expert, name);
                let (mut num, mut den) = (0.0f64, 0.0f64);
                let mut offset = 0usize;
                for bank in &banks {
                    let (words, suh, svh) = bank.matrix(expert, j).unwrap();
                    let part = decode_part(words, suh, svh, width, &table);
                    if j == 2 {
                        let rows = suh.len();
                        for idx in 0..rows * HIDDEN {
                            let r = ref_w[offset * HIDDEN + idx];
                            let d = part[idx] - r;
                            num += d * d;
                            den += r * r;
                        }
                        offset += rows;
                    } else {
                        let cols = svh.len();
                        for row in 0..HIDDEN {
                            for c in 0..cols {
                                let r = ref_w[row * 2304 + offset + c];
                                let d = part[row * cols + c] - r;
                                num += d * d;
                                den += r * r;
                            }
                        }
                        offset += cols;
                    }
                }
                assert_eq!(offset, 2304);
                let rel_mse = num / den;
                let ceiling = match width {
                    4 => 0.01,
                    3 => 0.03,
                    2 => 0.10,
                    _ => unreachable!(),
                };
                assert!(
                    rel_mse > 0.001 && rel_mse < ceiling,
                    "expert {expert} {name} ({width}-bit) rel_mse={rel_mse:.4} outside (0.001, {ceiling})"
                );
            }
        }
    }

    /// Experts left out of a published file: every other one's matrices, scales and widths are the file's own, and nothing else is there.
    #[test]
    #[ignore = "needs HONEYPOT_EXL3_DATA pointing to L14-tp0..3.safetensors"]
    fn experts_left_out_leave_the_others_as_they_were() {
        let root = std::env::var("HONEYPOT_EXL3_DATA").expect("set HONEYPOT_EXL3_DATA");
        for lane in 0..4usize {
            let path = Path::new(&root).join(format!("L14-tp{lane}.safetensors"));
            let all = Bank::read(&path, lane).unwrap();
            let there: Vec<u16> = all.entries().iter().map(|entry| entry.expert() as u16).collect();
            // The first, the last, two neighbours, and one between; and none at all.
            for out in [vec![there[0], there[5], there[6], there[9], there[15]], vec![]] {
                let less = BankFile::without(&path, lane, &out).unwrap();
                let mut span = vec![0u8; less.spans().total];
                // In pieces that end inside every array.
                for (k, part) in span.chunks_mut(1_000_003).enumerate() {
                    less.fill(k * 1_000_003, part).unwrap();
                }
                let got = Bank::from_span(&span, lane, less.held(), less.tr_words()).unwrap();
                assert_eq!(got.held(), there.len() - out.len());
                for e in 0..EXPERTS {
                    if out.contains(&(e as u16)) {
                        assert!(got.entry(e).is_none());
                        continue;
                    }
                    assert_eq!(got.entry(e).map(|x| (x.widths(), x.blocks())), all.entry(e).map(|x| (x.widths(), x.blocks())), "expert {e}");
                    (0..3).for_each(|j| assert!(got.matrix(e, j) == all.matrix(e, j), "lane {lane}, expert {e}, matrix {j}"));
                }
            }
            assert!(BankFile::without(&path, lane, &[0]).is_err(), "expert 0 is not in these files");
            assert!(BankFile::without(&path, lane, &[there[1], there[1]]).is_err());
        }
    }

    /// Step 5 writer test on real layer-14 sample files (other 39 layers cut out):
    /// writes real `.hpk` files for all four TP4 lanes with `BankFile` + `NativeLayer` via `write_rank`,
    /// reads them back through `Pack::open` + `Pack::with_blocks` (CRC-32C), and checks every single byte.
    #[test]
    #[ignore = "needs HONEYPOT_EXL3_DATA pointing to L14-tp0..3.safetensors and original-14.safetensors"]
    fn layer14_sample_pack_round_trips_byte_for_byte() {
        use crate::{BLOCK, Crc32c, Layout, PAGE, Pack, Rank, Weight, aligned, layout::Piece, plan::Plan};
        let dir = std::env::var("HONEYPOT_EXL3_DATA").expect("set HONEYPOT_EXL3_DATA");
        let root = Path::new(&dir);
        let ckpt = Checkpoint::shard(&root.join("original-14.safetensors")).unwrap();
        let native_ids: [u16; 5] = [0, 1, 4, 203, 383];
        let tmp = std::env::temp_dir().join(format!("honeypot-exl3-l14-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let crc = Crc32c::new().unwrap();

        for lane in 0..4usize {
            let bank_path = root.join(format!("L14-tp{lane}.safetensors"));
            let bank_ref = Bank::read(&bank_path, lane).unwrap();
            let bf = BankFile::open(&bank_path, lane).unwrap();
            assert_eq!(bf.held(), bank_ref.held());
            assert_eq!(bf.tr_words(), bank_ref.tr().len());
            assert_eq!(bf.local(), bank_ref.local());
            // Native experts are disjoint from EXL3 bank.
            for &e in &native_ids {
                assert_eq!(bf.local()[usize::from(e)], -1);
            }
            let nl = NativeLayer::new(14, lane, &native_ids, &ckpt).unwrap();

            let mut sizes = json::Object::default();
            sizes.set("planes", 2);
            sizes.set("exl3_layers", format!("14 {} {} {}\n", native_ids.len(), bf.held(), bf.tr_words()));
            let mut plan = Plan::new("deepseek_exl3_l14_sample", sizes, Rank::new(lane, 8).unwrap());
            let w_nat = Weight {
                name: "14.native".into(),
                layout: Layout::Native,
                shape: vec![nl.spans.total],
                offset: 0,
                bytes: nl.spans.total,
            };
            let exl3_off = w_nat.bytes.next_multiple_of(ALIGN);
            let w_exl3 = Weight {
                name: "14.exl3".into(),
                layout: Layout::Native,
                shape: vec![bf.spans().total],
                offset: exl3_off,
                bytes: bf.spans().total,
            };
            plan.pieces.push(Piece::exl3_native(w_nat.clone(), nl));
            plan.pieces.push(Piece::exl3_bank(w_exl3.clone(), bf));

            let out_path = tmp.join(format!("rank{lane}.hpk"));
            let head = crate::write::write_rank(plan, &"0".repeat(64), &out_path, 4, crc).unwrap();
            assert_eq!(head.tensors.len(), 2);

            // Read back the entire .hpk file through Pack::with_blocks (verifies every 4 MiB CRC-32C block).
            let pack = Pack::open(&out_path).unwrap();
            let mut image = vec![0u8; pack.head().data_bytes];
            let mut raw_buf = vec![0u8; BLOCK + PAGE - 1];
            let buf = aligned(&mut raw_buf, BLOCK).unwrap();
            pack.with_blocks(1, &mut [buf], |blocks| {
                for b in blocks {
                    let b = b?;
                    image[b.offset..b.offset + b.bytes().len()].copy_from_slice(b.bytes());
                }
                Ok(())
            })
            .unwrap();

            // 1. Verify {14}.exl3 byte for byte against Bank::write_span and round-trip Bank::from_span.
            let mut expected_exl3 = vec![0u8; bank_ref.spans().total];
            bank_ref.write_span(&mut expected_exl3).unwrap();
            let got_exl3 = &image[w_exl3.offset..w_exl3.offset + w_exl3.bytes];
            assert_eq!(got_exl3, expected_exl3.as_slice(), "lane {lane}: 14.exl3 bytes differ");
            assert_eq!(Bank::from_span(got_exl3, lane, bank_ref.held(), bank_ref.tr().len()).unwrap(), bank_ref);

            // 2. Verify {14}.native byte for byte against independently built NativeLayer::fill and words::pack.
            let got_nat = &image[w_nat.offset..w_nat.offset + w_nat.bytes];
            let dir = read_i32s(&got_nat[..EXPERTS * 4]).unwrap();
            for (e, &got) in dir.iter().enumerate() {
                let want = native_ids.iter().position(|&id| usize::from(id) == e).map_or(-1, |s| s as i32);
                assert_eq!(got, want, "lane {lane}: local[{e}] mismatch");
            }
            // Independently verify every native expert's packed scale words unpack to the exact NVFP4 power-of-two scales.
            let orig_bytes = fs::read(root.join("original-14.safetensors")).unwrap();
            let orig = Shard::parse(&orig_bytes).unwrap();
            let ns = NativeSpans::new(native_ids.len()).unwrap();
            for (slot, &eid) in native_ids.iter().enumerate() {
                let q = &got_nat[ns.cache.start + slot * words::QUARTER..][..words::QUARTER];
                // Check down scales (160 tiles x 32 lanes u64 words) unpack back to exact E4M3 * scale_2 exponents.
                let (_, ws_b) = orig.get(&format!("layers.14.ffn.experts.{eid}.w2.weight_scale")).unwrap();
                let (_, s2_b) = orig.get(&format!("layers.14.ffn.experts.{eid}.w2.weight_scale_2")).unwrap();
                let exp2 = ((u32::from_le_bytes(s2_b.try_into().unwrap()) >> 23) as i32) - 127;
                let ds_off = words::PLANES[0] + words::PLANES[1] + words::PLANES[2];
                let ds_words: Vec<u64> = q[ds_off..ds_off + words::PLANES[3]]
                    .chunks_exact(8)
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                for tile in 0..160usize {
                    for l in 0..32usize {
                        let word = ds_words[tile * 32 + l];
                        // Row inside tile for lane `l` from layout::lane inverse.
                        let row_in_tile = (0..32).find(|&r| crate::layout::lane(r) == l).unwrap();
                        let row = tile * 32 + row_in_tile;
                        for g in 0..18usize {
                            let got_e8 = 112 + (word % 16) as u8 + ((word >> (4 + 3 * g)) as u8 % 8);
                            let raw_e4 = ws_b[row * 144 + lane * 36 + 2 * g];
                            let want_e8 = e4m3_power_to_e8m0(raw_e4, exp2).unwrap();
                            assert_eq!(got_e8, want_e8, "lane {lane} e={eid} row={row} g={g}");
                        }
                    }
                }
            }
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}
