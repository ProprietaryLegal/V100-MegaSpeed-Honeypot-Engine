// SPDX-License-Identifier: Apache-2.0
//! A card's quarter of an expert as it lies in the host's memory and in a card's places: 3.4 % smaller than in the pack.
//!
//! The codes are the pack's. Of the scales the pack has a byte for 32 weights, b for 2^(b - 127). In every stretch of twenty scales of a column the largest is at most
//! six steps above the smallest (MEASURED, all of DeepSeek-V4.1-Flash-1214's). So a stretch is one word, exactly: bits 0 to 3 have the smallest one's b - 112, which is its
//! exponent as a half, and bits 4 + 3 j to 6 + 3 j how far scale j lies above it. Gate and up have eight stretches of twenty, down has one of eighteen. The order: tile,
//! stretch, lane. After PLI Labs V-4, v41ram/scale_word.h. The cards read it in kernels/experts/placed.cuh, the processor in crates/deepseek/src/processor/simd.rs.

use crate::invalid;
use std::io::Result;

/// So many scales have room in a word.
pub const STRETCH: usize = 20;
const LANES: usize = 32;
/// Columns and scales of a column: of gate and up, then of down.
const SHAPES: [(usize, usize); 2] = [(1152, 160), (5120, 18)];

const fn words(of: (usize, usize)) -> usize {
    of.0 * of.1.div_ceil(STRETCH) * size_of::<u64>()
}

/// The bytes of a quarter's planes: codes and scales of gate and up, then of down.
pub const PLANES: [usize; 4] = [1152 * 2560, words(SHAPES[0]), 5120 * 288, words(SHAPES[1])];
pub const QUARTER: usize = PLANES[0] + PLANES[1] + PLANES[2] + PLANES[3];
/// All 384 of a layer, plane by plane.
pub const LAYER: usize = 384 * QUARTER;
pub const ROUTED: usize = 40 * 4 * LAYER;

/// The scales of whole matrices, a byte each as `[tile][scale][lane]`, as words. `half`: 0 for gates and ups, 1 for downs.
pub fn pack(half: usize, bytes: &[u8], to: &mut [u8]) -> Result<()> {
    let (columns, scales) = SHAPES[half];
    if !bytes.len().is_multiple_of(columns * scales) || to.len() != bytes.len() / (columns * scales) * PLANES[2 * half + 1] {
        return Err(invalid("scales of no whole matrix"));
    }
    let tiles = bytes.chunks_exact(scales * LANES).zip(to.chunks_exact_mut(scales.div_ceil(STRETCH) * LANES * size_of::<u64>()));
    for (tile, words) in tiles {
        for (stretch, words) in tile.chunks(STRETCH * LANES).zip(words.as_chunks_mut::<{ LANES * size_of::<u64>() }>().0) {
            let rows = stretch.as_chunks::<LANES>().0;
            let (mut least, mut most) = ([u8::MAX; LANES], [0; LANES]);
            for row in rows {
                for lane in 0..LANES {
                    least[lane] = least[lane].min(row[lane]);
                    most[lane] = most[lane].max(row[lane]);
                }
            }
            // A half, which the cards make of it, has no exponent for more than 128.
            let fits = |(&least, &most): (&u8, &u8)| (113..=127).contains(&least) && most - least <= 7 && most <= 128;
            if !least.iter().zip(&most).all(fits) {
                return Err(invalid("an expert's scales lie too far apart for one word"));
            }
            let mut all: [u64; LANES] = std::array::from_fn(|lane| u64::from(least[lane] - 112));
            for (j, row) in rows.iter().enumerate() {
                for lane in 0..LANES {
                    all[lane] |= u64::from(row[lane] - least[lane]) << (4 + 3 * j);
                }
            }
            for (word, value) in words.as_chunks_mut::<{ size_of::<u64>() }>().0.iter_mut().zip(all) {
                *word = value.to_le_bytes();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_says_of_twenty_scales_what_their_bytes_say() {
        // What the words are to give back, from their description above and not from `pack`.
        let of = |word: u64, j: u32| 112 + (word % 16) as u8 + (word >> (4 + 3 * j)) as u8 % 8;
        assert_eq!((PLANES, QUARTER), ([2_949_120, 73_728, 1_474_560, 40_960], 4_538_368));
        for (half, (columns, scales)) in SHAPES.into_iter().enumerate() {
            // Smallest ones of all fifteen kinds, and every distance up to seven above them, also in one word, but nothing above 128.
            // An odd stride visits zero and every other distance in eight steps.
            let byte = |tile: usize, j: usize, lane: usize| ((113 + (tile + j / 20 + lane) % 15 + (j * (2 * lane + 1) + tile) % 8) as u8).min(128);
            let mut bytes: Vec<u8> = (0..2 * columns * scales).map(|at| byte(at / (scales * 32), at / 32 % scales, at % 32)).collect();
            let mut words = vec![0; 2 * PLANES[2 * half + 1]];
            pack(half, &bytes, &mut words).unwrap();
            let words: Vec<u64> = words.as_chunks::<8>().0.iter().map(|word| u64::from_le_bytes(*word)).collect();
            for (at, &byte) in bytes.iter().enumerate() {
                let (tile, j, lane) = (at / (scales * 32), at / 32 % scales, at % 32);
                let word = words[(tile * scales.div_ceil(20) + j / 20) * 32 + lane];
                assert_eq!(of(word, j as u32 % 20), byte, "tile {tile}, scale {j}, lane {lane}");
            }
            // Eight steps apart, too small, and not all of a matrix.
            let mut to = vec![0; 2 * PLANES[2 * half + 1]];
            bytes.fill(120);
            pack(half, &bytes, &mut to).unwrap();
            for wrong in [128, 112] {
                bytes[7 * 32 + 5] = wrong;
                assert!(pack(half, &bytes, &mut to).is_err());
            }
            bytes.fill(128);
            assert!(pack(half, &bytes, &mut to).is_err());
            bytes.fill(120);
            assert!(pack(half, &bytes[..columns * scales], &mut to).is_err() && pack(half, &bytes[32..], &mut to).is_err());
        }
    }
}
