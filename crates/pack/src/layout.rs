// SPDX-License-Identifier: Apache-2.0
//! A rank selects output rows, input columns, or a whole weight. Its transform
//! can be asked for any subrange, including the middle of a panel.
use crate::planes::{Bundle, Published};
use crate::safetensors::{Dtype, Tensor};
use crate::{Layout, Rank, Weight, invalid};
use std::io::Result;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
pub(crate) enum Split {
    Whole,
    Outputs,
    Heads(usize),
    Inputs,
    Vocabulary { padded: usize, shared: bool },
}

pub(crate) struct Slice {
    pub rows: usize,
    pub width: usize,
    first: usize,
    column: usize,
    valid: usize,
}

fn divide(n: usize, parts: usize) -> Result<usize> {
    if parts == 0 || n == 0 || !n.is_multiple_of(parts) {
        return Err(invalid(format!("cannot divide {n} over {parts} parts")));
    }
    Ok(n / parts)
}

impl Split {
    pub fn select(self, rank: Rank, n: usize, k: usize) -> Result<Slice> {
        let (id, cards) = (rank.index(), rank.count());
        let (rows, first, width, column) = match self {
            Self::Whole => (n, 0, k, 0),
            Self::Outputs => {
                let chunk = divide(n, cards)?;
                (chunk, id * chunk, k, 0)
            }
            Self::Heads(heads) => {
                divide(n, heads)?;
                let parts = cards.min(heads);
                let replicas = divide(cards, parts)?;
                divide(heads, parts)?;
                let chunk = divide(n, parts)?;
                (chunk, id / replicas * chunk, k, 0)
            }
            Self::Inputs => {
                let chunk = divide(k, cards)?;
                (n, 0, chunk, id * chunk)
            }
            Self::Vocabulary { padded, shared } => {
                if padded < n {
                    return Err(invalid("vocabulary truncation"));
                }
                if shared {
                    (padded, 0, k, 0)
                } else {
                    let chunk = divide(padded, cards)?;
                    (chunk, id * chunk, k, 0)
                }
            }
        };
        Ok(Slice { rows, width, first, column, valid: rows.min(n.saturating_sub(first)) })
    }
}

impl Slice {
    /// Which rows of the whole matrix these are; behind them come rows that only fill up.
    pub fn valid_rows(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.valid
    }

    /// Whether both ends of its columns are multiples of so many.
    pub fn cuts_at(&self, columns: usize) -> bool {
        self.column.is_multiple_of(columns) && self.width.is_multiple_of(columns)
    }
}

enum Transform<'a> {
    Inkling(crate::inkling::Experts),
    Stripe(crate::nano::Plane),
    Native(crate::deepseek::Stripe),
    Rows,
    Bf16,
    Twelve(crate::twelve::Strips),
    Eight(crate::muse_eight::Strips<'a>),
    MxFp8(Tensor<'a>),
    Panel { source_stride: usize, width: usize, codes: bool },
}

pub(crate) struct Piece<'a> {
    pub weight: Weight,
    origin: Origin<'a>,
}

enum Origin<'a> {
    Tensor(Cut<'a>),
    Qwen(crate::qwen4::panels::Plane<'a>),
    /// Worked out while the plan was made.
    Held(Vec<u8>),
    /// Made whole when its first block is written; whoever needs another block of it waits.
    Made { bundle: Bundle, lane: usize, from: Published<'a>, bytes: OnceLock<std::result::Result<Vec<u8>, String>> },
    /// Four-part EXL3 bank streamed from its validated safetensors file.
    Exl3Bank(crate::deepseek::exl3::BankFile),
    /// Resident native quarters (`words.rs`) streamed from the original checkpoint.
    Exl3Native(crate::deepseek::exl3::NativeLayer<'a>),
}

struct Cut<'a> {
    source: Tensor<'a>,
    origin: usize,
    valid_bytes: usize,
    transform: Transform<'a>,
}

/// One tensor's own bytes from the first on, for transforms that know their place in it.
fn whole<'a>(weight: Weight, source: Tensor<'a>, transform: Transform<'a>) -> Piece<'a> {
    Piece { origin: Origin::Tensor(Cut { source, origin: 0, valid_bytes: weight.bytes, transform }), weight }
}

impl<'a> Piece<'a> {
    pub fn inkling(weight: Weight, source: Tensor<'a>, block: crate::inkling::Experts) -> Self {
        whole(weight, source, Transform::Inkling(block))
    }

    pub fn qwen(weight: Weight, plane: crate::qwen4::panels::Plane<'a>) -> Self {
        Self { origin: Origin::Qwen(plane), weight }
    }

    pub fn held(weight: Weight, bytes: Vec<u8>) -> Self {
        Self { origin: Origin::Held(bytes), weight }
    }

    pub fn stripe(plane: crate::nano::Plane, source: Tensor<'a>) -> Self {
        use crate::nano::Storage;
        let layout = match plane.storage {
            Storage::Half => Layout::Fp16,
            Storage::Float => Layout::Fp32,
            Storage::Codes => Layout::Mxfp4Rows,
            Storage::Scales => Layout::Mxfp4Scales,
        };
        let weight = Weight { name: plane.name.clone(), layout, shape: plane.shape.clone(),
                              offset: plane.offset, bytes: plane.bytes };
        whole(weight, source, Transform::Stripe(plane))
    }

    pub fn native(weight: Weight, source: Tensor<'a>, stripe: crate::deepseek::Stripe) -> Self {
        whole(weight, source, Transform::Native(stripe))
    }
    pub fn made(weight: Weight, bundle: Bundle, lane: usize, from: Published<'a>) -> Self {
        Self { weight, origin: Origin::Made { bundle, lane, from, bytes: OnceLock::new() } }
    }
    pub fn exl3_bank(weight: Weight, bank: crate::deepseek::exl3::BankFile) -> Self {
        Self { weight, origin: Origin::Exl3Bank(bank) }
    }
    pub fn exl3_native(weight: Weight, native: crate::deepseek::exl3::NativeLayer<'a>) -> Self {
        Self { weight, origin: Origin::Exl3Native(native) }
    }
    pub fn mxfp8(weight: Weight, source: Tensor<'a>, scales: Tensor<'a>) -> Self {
        whole(weight, source, Transform::MxFp8(scales))
    }

    pub fn eight(weight: Weight, source: Tensor<'a>, scales: Tensor<'a>, slice: &Slice) -> Result<Self> {
        if !slice.cuts_at(128) || slice.valid != slice.rows {
            return Err(invalid(format!("{} needs whole W8 groups and no padding", weight.name)));
        }
        let stride = source.extent.bytes / source.extent.shape[0];
        let origin = slice.first * stride + slice.column;
        let transform = Transform::Eight(crate::muse_eight::Strips { scales, stride, width: slice.width });
        let valid_bytes = weight.bytes;
        Ok(Self { weight, origin: Origin::Tensor(Cut { source, origin, valid_bytes, transform }) })
    }

    pub fn new(weight: Weight, source: Tensor<'a>, slice: &Slice) -> Result<Self> {
        let width = weight.bytes / slice.rows;
        let stride = source.extent.bytes / source.extent.shape[0];
        let (transform, column) = match weight.layout {
            Layout::Fp12 { by, parts } => {
                if source.extent.dtype != Dtype::BF16 || !slice.valid.is_multiple_of(8) {
                    return Err(invalid(format!("{} needs whole strips of eight BF16 rows", weight.name)));
                }
                let strips = crate::twelve::Strips { by, parts, stride, width: slice.width };
                (Transform::Twelve(strips), 2 * slice.column)
            }
            Layout::Qpn2 { .. } | Layout::Qpn2Scales => {
                let codes = matches!(weight.layout, Layout::Qpn2 { .. });
                if !slice.column.is_multiple_of(16) || !slice.valid.is_multiple_of(32) {
                    return Err(invalid(format!("partial QPN2 panel in {}", weight.name)));
                }
                (Transform::Panel { source_stride: stride, width, codes }, slice.column / if codes { 2 } else { 16 })
            }
            _ if slice.column != 0 || width != stride => return Err(invalid("row layout needs whole rows")),
            _ if source.extent.dtype == Dtype::BF16 => (Transform::Bf16, 0),
            _ => (Transform::Rows, 0),
        };
        let origin = slice.first.min(source.extent.shape[0]) * stride + column;
        Ok(Self { weight, origin: Origin::Tensor(Cut { source, origin, valid_bytes: slice.valid * width, transform }) })
    }

    /// Padding stays zero in the caller's cleared block.
    pub fn fill(&self, offset: usize, dst: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        match &self.origin {
            Origin::Qwen(plane) => plane.fill(offset, dst, scratch),
            Origin::Tensor(cut) => cut.fill(offset, dst, scratch),
            Origin::Held(bytes) => {
                dst.copy_from_slice(&bytes[offset..offset + dst.len()]);
                Ok(())
            }
            Origin::Made { bundle, lane, from, bytes } => {
                let made = bytes.get_or_init(|| bundle.make(*lane, *from).map_err(|e| e.to_string())).as_ref().map_err(invalid)?;
                let part = &made[offset.min(made.len())..(offset + dst.len()).min(made.len())];
                dst[..part.len()].copy_from_slice(part);
                Ok(())
            }
            Origin::Exl3Bank(bank) => bank.fill(offset, dst),
            Origin::Exl3Native(native) => native.fill(offset, dst, scratch),
        }
    }
}

impl Cut<'_> {
    fn fill(&self, offset: usize, dst: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        let len = dst.len().min(self.valid_bytes.saturating_sub(offset));
        if len == 0 {
            return Ok(());
        }
        let dst = &mut dst[..len];
        match self.transform {
            Transform::Inkling(block) => block.fill(self.source, offset, dst, scratch),
            Transform::Stripe(ref plane) => plane.fill(self.source, offset, dst, scratch),
            Transform::Native(ref stripe) => stripe.read_with(self.source, offset, dst, scratch),
            Transform::MxFp8(scales) => crate::muse_eyes::fill(self.source, scales, offset, dst, scratch),
            Transform::Rows => self.source.read_at(self.origin + offset, dst),
            Transform::Twelve(ref strips) => strips.fill(self.source, self.origin, offset, dst, scratch),
            Transform::Eight(ref strips) => strips.fill(self.source, self.origin, offset, dst, scratch),
            Transform::Bf16 => {
                self.source.read_at(self.origin + offset, dst)?;
                for word in dst.as_chunks_mut::<2>().0 {
                    *word = half(u16::from_le_bytes(*word)).to_le_bytes();
                }
                Ok(())
            }
            Transform::Panel { source_stride, width, codes } => {
                panels(self.source, self.origin, (source_stride, width), codes, offset, dst, scratch)
            }
        }
    }
}

/// Bytes of a matrix in panels of 32 rows, from `offset` on. A row takes `width` of the source's `stride` bytes, from `origin` on.
pub(crate) fn panels(
    source: Tensor<'_>,
    origin: usize,
    (source_stride, width): (usize, usize),
    codes: bool,
    offset: usize,
    dst: &mut [u8],
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let len = dst.len();
    let stride = source_stride * 32;
    let size = width * 32;
    // Keep two panels at most, even for a projection hundreds of MB across.
    let span = stride - source_stride + width;
    scratch.resize(span + size, 0);
    let (input, partial) = scratch.split_at_mut(span);
    for tile in offset / size..(offset + len).div_ceil(size) {
        let start = tile * size;
        let left = offset.max(start);
        let right = (offset + len).min(start + size);
        source.read_at(origin + tile * stride, input)?;
        let out = &mut dst[left - offset..right - offset];
        if out.len() == size {
            panel(input, source_stride, out, codes);
        } else {
            panel(input, source_stride, partial, codes);
            out.copy_from_slice(&partial[left - start..right - start]);
        }
    }
    Ok(())
}

// Two independent groups of eight nibbles. Exchange adjacent nibbles
// within each pair of bytes, then exchange the middle bytes in each word.
#[inline(always)]
pub(crate) fn even_odd(mut word: u64) -> u64 {
    let pairs = (word ^ (word >> 4)) & 0x00f0_00f0_00f0_00f0;
    word ^= pairs ^ (pairs << 4);
    let bytes = (word ^ (word >> 8)) & 0x0000_ff00_0000_ff00;
    word ^ bytes ^ (bytes << 8)
}

/// The lane of a row of a panel. Four adjacent rows per quad. Bit 2 of the row chooses the half warp.
pub(crate) fn lane(row: usize) -> usize {
    (row % 4) + 4 * (row / 8) + 16 * ((row / 4) % 2)
}

pub(crate) fn panel(input: &[u8], stride: usize, output: &mut [u8], codes: bool) {
    let width = output.len() / 32;
    for row in 0..32 {
        let lane = lane(row);
        let src = &input[row * stride..row * stride + width];
        if codes {
            let words = src.as_chunks::<8>().0;
            for (group, word) in output.as_chunks_mut::<256>().0.iter_mut().zip(words) {
                group[lane * 8..lane * 8 + 8].copy_from_slice(&even_odd(u64::from_le_bytes(*word)).to_le_bytes());
            }
        } else {
            for (group, &scale) in output.as_chunks_mut::<32>().0.iter_mut().zip(src) {
                group[lane] = scale;
            }
        }
    }
}

// BF16 already has fewer fraction bits. Rounding is needed only at the
// subnormal boundary, where halfway cases go to the even FP16 bit pattern.
pub(crate) fn half(b: u16) -> u16 {
    let sign = b & 0x8000;
    let fraction = b & 127;
    let exp = (b >> 7) & 255;
    sign | match exp {
        0..=101 => 0,
        102..=112 => {
            let shift = 110i32 - (exp as i32);
            let mantissa = 128 + fraction;
            if shift <= 0 {
                mantissa << (-shift)
            } else {
                let odd = (mantissa >> shift) & 1;
                (mantissa + ((1 << (shift - 1)) - 1) + odd) >> shift
            }
        }
        113..=142 => ((exp - 112) << 10) | (fraction << 3),
        255 if fraction != 0 => 0x7e00 | (fraction << 3),
        _ => 0x7c00,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary16_edges() {
        for (bf, fp) in [
            (0x8000, 0x8000),
            (0x3f80, 0x3c00),
            (0x3300, 0),
            (0x3380, 1),
            (0x33c0, 2),
            (0x3800, 512),
            (0x3880, 1024),
            (0x4780, 0x7c00),
        ] {
            assert_eq!(half(bf), fp, "{bf:x}");
        }
    }

    #[test]
    fn panel_order() {
        // Each input nibble is its logical column, so the answer is the physical order.
        assert_eq!(even_odd(0xfedc_ba98_7654_3210), 0xfdb9_eca8_7531_6420);
        let mut physical = [0; 32];
        panel(&std::array::from_fn::<_, 32, _>(|i| i as u8), 1, &mut physical, false);
        assert_eq!(
            physical,
            [
                0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27, 4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23,
                28, 29, 30, 31
            ]
        );
    }
}
