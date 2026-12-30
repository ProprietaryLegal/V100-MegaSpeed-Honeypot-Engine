// SPDX-License-Identifier: Apache-2.0
//! BF16 in strips of eight outputs. See docs/formats.md, "Twelve-bit weights".
use crate::safetensors::{Checkpoint, Dtype, Tensor};
use crate::{invalid, write::parallel};
use std::collections::BTreeMap;
use std::io::Result;

/// One exponent for the whole matrix before any rank takes its rows or columns.
pub(crate) fn exponents(source: &Checkpoint, workers: usize) -> Result<BTreeMap<String, u16>> {
    let matrices: Vec<_> = source.iter().filter(|(name, t)| {
        (name.starts_with("model.language_model.layers.") && name.ends_with("_proj.weight") || *name == "lm_head.weight")
            && t.extent.dtype == Dtype::BF16
    }).collect();
    let pairs = parallel(workers, matrices.len(), |i, block: &mut Vec<u8>| {
        let (name, source) = matrices[i];
        let mut largest = 0;
        for start in (0..source.extent.bytes).step_by(crate::BLOCK) {
            block.resize(crate::BLOCK.min(source.extent.bytes - start), 0);
            source.read_at(start, block)?;
            for bytes in block.as_chunks::<2>().0 {
                largest = largest.max(u16::from_le_bytes(*bytes) & 0x7fff);
            }
        }
        let exponent = largest >> 7;
        if exponent > 142 {
            return Err(invalid(format!("{name} has a weight outside finite FP16")));
        }
        Ok((name.to_owned(), exponent.saturating_sub(124)))
    })?;
    Ok(pairs.into_iter().collect())
}

/// Bias change from BF16 to half, including the factor 2^(3-by).
/// In the subnormal range round *once*, straight to a multiple of 2^(by-24).
#[inline]
fn code(bits: u16, by: u16) -> u16 {
    let size = bits & 0x7fff;
    let exponent = size >> 7;
    let first = 110 + by;
    let units = if exponent >= first {
        size - ((first - 1) << 7)
    } else if exponent + 8 < first {
        0
    } else {
        let shift = first - exponent;
        let mantissa = 128 + (size & 127);
        let odd = (mantissa >> shift) & 1;
        (mantissa + (1 << (shift - 1)) - 1 + odd) >> shift
    };
    (bits & 0x8000) | (units << 3)
}

#[inline]
fn eight(values: [u16; 8]) -> [u32; 3] {
    let [a, b, c, d] = std::array::from_fn(|i| u32::from(values[2*i]) | u32::from(values[2*i+1]) << 16);
    [
        (a & 0xa7e0a7e0) | (b & 0x1f581f58).rotate_left(8),
        (c & 0xa7e0a7e0) | (d & 0x1f581f58).rotate_left(8),
        (a & 0x18181818) | (b & 0xa0a0a0a0) | (c & 0x18181818).rotate_left(30) | (d & 0xa0a0a0a0).rotate_left(1),
    ]
}

pub(crate) struct Strips {
    pub stride: usize,
    pub width: usize,
    pub parts: usize,
    pub by: u16,
}

impl Strips {
    /// A pack block can start or end in the middle of any strip.
    pub fn fill(&self, source: Tensor<'_>, origin: usize, offset: usize, dst: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        let bytes = 12 * self.width;
        let span = 7 * self.stride + 2 * self.width;
        scratch.resize(span + bytes, 0);
        let (rows, strip) = scratch.split_at_mut(span);
        let end = offset + dst.len();
        for i in offset / bytes..end.div_ceil(bytes) {
            let start = i * bytes;
            source.read_at(origin + i * 8 * self.stride, rows)?;
            let left = offset.max(start);
            let right = end.min(start + bytes);
            let out = &mut dst[left - offset..right - offset];
            if out.len() == bytes {
                self.pack(rows, out);
            } else {
                self.pack(rows, strip);
                out.copy_from_slice(&strip[left - start..right - start]);
            }
        }
        Ok(())
    }

    fn pack(&self, rows: &[u8], dst: &mut [u8]) {
        let span = self.width / self.parts;
        for (i, unit) in dst.as_chunks_mut::<1536>().0.iter_mut().enumerate() {
            let (phase, inside) = (i / (span / 32), i % (span / 32));
            for lane in 0..32 {
                let row = (lane & 3) + 4 * (lane >> 4);
                let part = phase * 4 + (lane >> 2 & 3);
                let at = row * self.stride + 2 * (part * span + 32 * inside);
                for (group, data) in rows[at..at+64].as_chunks::<16>().0.iter().enumerate() {
                    let h = std::array::from_fn(|k| code(u16::from_le_bytes([data[2*k], data[2*k+1]]), self.by));
                    for (j, word) in eight(h).into_iter().enumerate() {
                        let w = 3 * group + j;
                        let pos = (w / 4 * 32 + lane) * 16 + (w % 4) * 4;
                        unit[pos..pos+4].copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_from_the_format() {
        let weights = [1.0_f32, -2.0, 0.5, 0.75, -0.125, 3.0, 2.0_f32.powi(-10), -1.5];
        let words = weights.map(|x| code((x.to_bits() >> 16) as u16, 4));
        assert_eq!(words, [0x3800, 0xbc00, 0x3400, 0x3600, 0xac00, 0x3e00, 0x1000, 0xba00]);
        assert_eq!(eight(words), [0xa4142016, 0x2610a41a, 0x7e003a01]);
    }

    #[test]
    fn every_finite_bf16_that_fits_half_obeys_the_bound() {
        for by in 0..=18 {
            let step = 2.0_f32.powi(i32::from(by) - 24);
            for bits in 0..=u16::MAX {
                let x = f32::from_bits(u32::from(bits) << 16);
                if !x.is_finite() || x.abs() >= step * 4194304.0 {
                    continue;
                }
                let h = code(bits, by);
                assert_eq!(h & 0x4007, 0);
                let exponent = (h >> 10) & 15;
                let units = if exponent == 0 { h >> 3 & 127 } else { (h >> 3 & 127) + 128 };
                let magnitude = f32::from(units) * 2.0_f32.powi(i32::from(exponent.saturating_sub(1)));
                let got = if h & 0x8000 != 0 { -magnitude } else { magnitude };
                assert_eq!(got.to_bits(), (x / step).round_ties_even().to_bits(), "{x} by {by}");
            }
        }
    }
}
