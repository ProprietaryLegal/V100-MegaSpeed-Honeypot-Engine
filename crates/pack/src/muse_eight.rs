// SPDX-License-Identifier: Apache-2.0
//! W8A16 in the same eight-output, four-parts-per-warp order as fp12.
use crate::safetensors::Tensor;
use crate::{invalid, layout::half};
use std::io::Result;

pub(crate) struct Strips<'a> {
    pub scales: Tensor<'a>,
    pub stride: usize,
    pub width: usize,
}

/// S is 128 times the checkpoint's upward-rounded BF16 scale.
fn scale(bits: u16) -> Result<u16> {
    if bits == 0 { return Ok(0); }
    let exp = bits >> 7;
    if !(96..=135).contains(&exp) || (exp < 103 && !(bits & 127).is_multiple_of(1 << (103 - exp))) {
        return Err(invalid("W8 group scale times 128 must fit nonnegative FP16 exactly"));
    }
    Ok(half(bits + (7 << 7)))
}

impl Strips<'_> {
    pub fn fill(&self, codes: Tensor<'_>, origin: usize, offset: usize, dst: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        let bytes = 65 * (self.width / 8);
        let span = 7 * self.stride + self.width;
        scratch.resize(span + span / 64 + bytes, 0);
        let (rows, rest) = scratch.split_at_mut(span);
        let (scales, strip) = rest.split_at_mut(span / 64);
        let end = offset + dst.len();
        for i in offset / bytes..end.div_ceil(bytes) {
            let first = origin + i * 8 * self.stride;
            codes.read_at(first, rows)?;
            self.scales.read_at(first / 64, scales)?;
            let start = i * bytes;
            let (left, right) = (offset.max(start), end.min(start + bytes));
            let out = &mut dst[left - offset..right - offset];
            if out.len() == bytes {
                self.pack(rows, scales, out)?;
            } else {
                self.pack(rows, scales, strip)?;
                out.copy_from_slice(&strip[left - start..right - start]);
            }
        }
        Ok(())
    }

    fn pack(&self, rows: &[u8], scales: &[u8], strip: &mut [u8]) -> Result<()> {
        let (codes, factors) = strip.split_at_mut(8 * self.width);
        let span = self.width / if self.width.is_multiple_of(512) { 16 } else { 12 };
        for (i, unit) in codes.as_chunks_mut::<1024>().0.iter_mut().enumerate() {
            let (phase, inside) = (i / (span / 32), i % (span / 32));
            for lane in 0..32 {
                let row = (lane & 3) + 4 * (lane >> 4);
                let part = phase * 4 + (lane >> 2 & 3);
                let at = row * self.stride + part * span + 32 * inside;
                for j in 0..2 {
                    let to = (j * 32 + lane) * 16;
                    unit[to..to+16].copy_from_slice(&rows[at+16*j..at+16*(j+1)]);
                }
            }
        }
        if codes.contains(&0) {
            return Err(invalid("W8 code -128 is outside the symmetric range -127..127"));
        }
        for (i, target) in factors.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let at = (i % 8) * (self.stride / 64) + (i / 8) * 2;
            *target = scale(u16::from_le_bytes([scales[at], scales[at+1]]))?.to_le_bytes();
        }
        Ok(())
    }
}
