// SPDX-License-Identifier: Apache-2.0
//! Qwen4 native panels. The only temporary storage is a tile of source
//! rows and a tile of codes. A writer may start at any byte in either.
use crate::layout::Piece;
use crate::{Layout, invalid};
use std::io::Result;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Packing {
    Dense,
    Delta,
    Indexed,
    Head,
    Down { inject: bool },
    Up,
}

pub(crate) struct Plane<'a> {
    parts: Vec<Piece<'a>>,
    kind: Packing,
    rows: usize,
    width: usize,
}

impl Packing {
    pub fn inputs(self) -> usize {
        match self {
            Self::Dense | Self::Head | Self::Up => 1,
            Self::Down { inject } => 1 + usize::from(inject),
            Self::Delta => 2,
            Self::Indexed => 4,
        }
    }

    pub fn prepare(self, parts: Vec<Piece<'_>>) -> Result<Plane<'_>> {
        let shape = |i: usize| parts[i].weight.shape.as_slice();
        let &[n, width] = shape(0) else {
            return Err(invalid("expected a Qwen4 matrix"));
        };
        let valid = match self {
            Self::Down { inject } => shape(0) == [256, 8192] && (!inject || shape(1) == [4, 8192]),
            Self::Up => shape(0) == [8192, 256],
            Self::Delta => shape(0) == [8192, 2048] && shape(1) == [4096, 2048],
            Self::Indexed => shape(0) == [8192, 2048] && shape(1) == [512, 2048]
                && shape(2) == [512, 2048] && shape(3) == [640, 2048],
            Self::Head => n.is_multiple_of(32) && width == 2048,
            Self::Dense => n.is_multiple_of(32) && width.is_multiple_of(128),
        };
        if !valid || parts.iter().any(|p| p.weight.layout != Layout::Fp16) {
            return Err(invalid(format!("invalid panel inputs at {}", parts[0].weight.name)));
        }
        let rows = parts.iter().map(|p| p.weight.shape[0]).sum();
        Ok(Plane { parts, kind: self, rows, width })
    }
}

impl<'a> Plane<'a> {
    pub fn first(&self) -> &Piece<'a> {
        &self.parts[0]
    }

    pub fn bytes(&self) -> usize {
        let count = self.rows * self.width;
        match self.kind {
            Packing::Down { .. } => self.rows.next_multiple_of(8) * self.width * 2,
            Packing::Up => count * 2,
            Packing::Head => count / 2 + count / 32,
            _ => count + count / 64,
        }
    }

    // Q and gate alternate every head in the checkpoint. The projected
    // panels read all queries, keys, values, gates and finally the index.
    fn source(&self, row: usize) -> (&Piece<'a>, usize) {
        let (part, local) = match self.kind {
            Packing::Delta if row >= 8192 => (1, row - 8192),
            Packing::Indexed => match row {
                0..4096 => (0, row / 256 * 512 + row % 256),
                4096..4608 => (1, row - 4096),
                4608..5120 => (2, row - 4608),
                5120..9216 => (0, (row - 5120) / 256 * 512 + 256 + row % 256),
                _ => (3, row - 9216),
            },
            _ => (0, row),
        };
        (&self.parts[part], local)
    }

    pub fn fill(&self, start: usize, out: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        match self.kind {
            Packing::Down { .. } | Packing::Up => self.mix(start, out, scratch),
            Packing::Head => self.quant::<64>(start, out, scratch),
            _ => self.quant::<128>(start, out, scratch),
        }
    }

    fn mix(&self, start: usize, out: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        let up = self.kind == Packing::Up;
        // A tile takes sixteen output columns from each of the four streams
        // for up, or eight full rows for down (only four for injection).
        let size = if up { 32768 } else { 131072 };
        scratch.resize(2 * size, 0);
        let (input, tile) = scratch.split_at_mut(size);
        let end = start + out.len();
        for t in start / size..end.div_ceil(size) {
            if up {
                for (stream, buffer) in input.chunks_exact_mut(8192).enumerate() {
                    self.first().fill((stream * 128 + t) * 8192, buffer, &mut Vec::new())?;
                }
            } else if t == 32 {
                input.fill(0);
                self.parts[1].fill(0, &mut input[..size / 2], &mut Vec::new())?;
            } else {
                self.first().fill(t * size, input, &mut Vec::new())?;
            }
            for (slot, dst) in tile.chunks_exact_mut(32).enumerate() {
                let index = if up {
                    let stream = slot / 256;
                    let group = slot / 16 % 16;
                    let col = (slot % 4) + (slot / 4 % 2) * 8 + (slot / 8 % 2) * 4;
                    stream * 256 + col * 16 + group
                } else {
                    (slot % 8) * 512 + slot / 8
                };
                dst.copy_from_slice(&input[index * 32..][..32]);
            }
            copy_range(out, start, tile, t * size);
        }
        Ok(())
    }

    fn quant<const GROUP: usize>(&self, start: usize, out: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        let end = start + out.len();
        let tile_bytes = 32 * self.width * GROUP / 128;
        let codes = self.rows / 32 * tile_bytes;
        let source_bytes = self.width * 32 * 2;
        scratch.resize(source_bytes + tile_bytes, 0);
        let (input, tile) = scratch.split_at_mut(source_bytes);
        // Scales are in input-group order. Only revisit the relevant groups
        // when a large plane straddles two or more checksum blocks.
        let groups = self.width / GROUP;
        let first_group = start.saturating_sub(codes) / (self.rows * 2);
        let last_group = end.saturating_sub(codes).div_ceil(self.rows * 2);
        let code_tiles = start.min(codes) / tile_bytes..end.min(codes).div_ceil(tile_bytes);
        let tiles = if end > codes { 0..self.rows / 32 } else { code_tiles.clone() };
        for t in tiles {
            let (part, row) = self.source(32 * t);
            part.fill(row * self.width * 2, input, &mut Vec::new())?;
            let emit = code_tiles.contains(&t);
            let range = if emit { 0..groups } else { first_group..last_group };
            for (r, data) in input.chunks_exact(self.width * 2).enumerate() {
                let lane = r % 4 + r / 8 * 4 + (r / 4 % 2) * 16;
                for group in range.clone() {
                    let raw = &data[group * GROUP * 2..][..GROUP * 2];
                    let max = raw.as_chunks::<2>().0.iter().map(|&w| u16::from_le_bytes(w) & 0x7fff).max().unwrap();
                    if max >= 0x7c00 {
                        return Err(invalid(format!("nonfinite weight in {} row {}", part.weight.name, row + r)));
                    }
                    let scale = magnitude(max) / if GROUP == 64 { 7.0 } else { 127.0 };
                    let at = codes + 2 * (group * self.rows + 32 * t + r);
                    if at < end && at + 2 > start {
                        let stored = if GROUP == 64 { scale } else { scale * 128.0 };
                        copy_range(out, start, &round_half(stored).to_le_bytes(), at);
                    }
                    if emit {
                        let inverse = if max == 0 { 0.0 } else { scale.recip() };
                        let base = group * GROUP * GROUP / 128 * 32 + lane * 16;
                        encode::<GROUP>(raw, inverse, &mut tile[base..]);
                    }
                }
            }
            if emit {
                copy_range(out, start, tile, t * tile_bytes);
            }
        }
        Ok(())
    }
}

fn copy_range(out: &mut [u8], start: usize, src: &[u8], at: usize) {
    let left = start.max(at);
    let right = (start + out.len()).min(at + src.len());
    out[left - start..right - start].copy_from_slice(&src[left - at..right - at]);
}

fn magnitude(bits: u16) -> f32 {
    if bits < 1024 {
        f32::from(bits) / 16777216.0
    } else {
        f32::from_bits((u32::from(bits) + (112 << 10)) << 13)
    }
}

// Positive finite scales round once, including ties below the normal range.
fn round_half(value: f32) -> u16 {
    let bits = value.min(65504.0).to_bits();
    if bits < 113 << 23 {
        return (value * 16777216.0).round_ties_even() as u16;
    }
    let top = bits >> 13;
    (top - (112 << 10) + u32::from((bits & 8191) + (top & 1) > 4096)) as u16
}

fn encode<const GROUP: usize>(raw: &[u8], inverse: f32, tile: &mut [u8]) {
    let quant = |i: usize| {
        let word = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        let q = (magnitude(word & 0x7fff) * inverse).round_ties_even() as u8;
        let zero = if GROUP == 64 { 8 } else { 128 };
        if word & 0x8000 == 0 { zero + q } else { zero - q }
    };
    // Each vector holds four little-endian words. The even entries of
    // each eight-value group come first, followed by the odd entries.
    for (v, start) in (0..GROUP).step_by(if GROUP == 64 { 32 } else { 16 }).enumerate() {
        let bytes = &mut tile[v * 512..][..16];
        if GROUP == 64 {
            for (j, byte) in bytes.iter_mut().enumerate() {
                let i = start + (j / 4) * 8 + (j % 2) * 4 + (j / 2 % 2);
                *byte = quant(i) | (quant(i + 2) << 4);
            }
        } else {
            for (j, byte) in bytes.iter_mut().enumerate() {
                *byte = quant(start + (j / 8) * 8 + (j % 4) * 2 + (j / 4 % 2));
            }
        }
    }
}
