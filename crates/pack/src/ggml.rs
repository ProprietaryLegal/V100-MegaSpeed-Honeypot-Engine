// SPDX-License-Identifier: Apache-2.0 AND MIT
//! Q8_0 and Q5_K as ggml's reference functions make them: quantize_row_q8_0_ref, make_qkx2_quants and quantize_row_q5_K_ref of
//! ggml/src/ggml-quants.c, github.com/ggml-org/llama.cpp @ 1acee6bf. Every sum is taken in their order, so the bytes are theirs.
// Copyright (c) 2023-2026 The ggml authors, MIT License: its text stands in NOTICE.
use crate::planes::{halved, unhalved};

/// To the nearest whole number, halfway to the even one.
fn nearest(v: f32) -> i32 {
    ((v + 12_582_912.).to_bits() & 0x7f_ffff) as i32 - 0x40_0000
}

/// Each 32 weights in 34 bytes: a scale as FP16, then 32 signed bytes.
pub fn q8(weights: &[f32]) -> Vec<u8> {
    let (blocks, []) = weights.as_chunks::<32>() else { panic!("{} weights are no whole blocks of 32", weights.len()) };
    let mut out = Vec::with_capacity(34 * blocks.len());
    for x in blocks {
        let step = x.iter().fold(0f32, |most, v| most.max(v.abs())) / 127.;
        let inverse = if step == 0. { 0. } else { 1. / step };
        out.extend(halved(step).to_le_bytes());
        out.extend(x.map(|v| (v * inverse).round() as i8 as u8));
    }
    out
}

/// 32 weights as code x step - below, a code from 0 to 31.
struct Group {
    codes: [u8; 32],
    step: f32,
    below: f32,
}

/// The first try spans the weights from the least to the greatest. Sixteen more spread the codes a little less or more, each with the step and the
/// offset of the least squares, and the best of all stays. A large weight counts more.
fn fit(x: &[f32; 32]) -> Group {
    let mut squares = 0.;
    x.iter().for_each(|v| squares += v * v);
    let mean = f32::sqrt(squares / 32.);
    let count = x.map(|v| mean + v.abs());
    let (mut least, mut most, mut all, mut sum) = (x[0], x[0], count[0], count[0] * x[0]);
    for (&v, w) in x.iter().zip(count).skip(1) {
        least = if v < least { v } else { least };
        most = if v > most { v } else { most };
        all += w;
        sum += w * v;
    }
    least = if least > 0. { 0. } else { least };
    if most == least {
        return Group { codes: [0; 32], step: 0., below: -least };
    }
    let coded = |scale: f32, least: f32| x.map(|v| nearest(scale * (v - least)).clamp(0, 31) as u8);
    let error = |codes: &[u8; 32], step: f32, least: f32| {
        let mut error = 0.;
        for ((&v, w), &c) in x.iter().zip(count).zip(codes) {
            let off = step * f32::from(c) + least - v;
            error += w * (off * off);
        }
        error
    };
    let scale = 31. / (most - least);
    let mut step = 1. / scale;
    let mut codes = coded(scale, least);
    let mut best = error(&codes, step, least);
    for spread in 0..16u8 {
        let trial = coded((-0.5 + 0.1 * f32::from(spread) + 31.) / (most - least), least);
        let (mut c1, mut c2, mut cx) = (0., 0., 0.);
        for ((&v, w), &c) in x.iter().zip(count).zip(&trial) {
            let c = f32::from(c);
            c1 += w * c;
            c2 += w * c * c;
            cx += w * c * v;
        }
        let d = all * c2 - c1 * c1;
        if d > 0. {
            let (mut slope, mut start) = ((all * cx - sum * c1) / d, (c2 * sum - c1 * cx) / d);
            if start > 0. {
                (slope, start) = (cx / c2, 0.);
            }
            let left = error(&trial, slope, start);
            if left < best {
                (codes, best, step, least) = (trial, left, slope, start);
            }
        }
    }
    Group { codes, step, below: -least }
}

/// Each 256 weights in 176 bytes: the units of the steps and of the offsets as FP16, 12 bytes with six bits of each for all eight groups, 32 bytes of
/// fifth bits, 128 of codes.
pub fn q5(weights: &[f32]) -> Vec<u8> {
    let (blocks, []) = weights.as_chunks::<256>() else { panic!("{} weights are no whole blocks of 256", weights.len()) };
    blocks.iter().flat_map(block).collect()
}

fn block(x: &[f32; 256]) -> [u8; 176] {
    let mut groups: [Group; 8] = std::array::from_fn(|g| fit(&x.as_chunks::<32>().0[g]));
    let most = |of: fn(&Group) -> f32| groups.iter().map(of).fold(0f32, |a, v| if v > a { v } else { a });
    let tops = [most(|g| g.step), most(|g| g.below)];
    let inverse = tops.map(|top| if top > 0. { 63. / top } else { 0. });
    let six = |v: f32| (nearest(v) as u8).min(63);
    let sixes: [[u8; 2]; 8] = std::array::from_fn(|g| [six(inverse[0] * groups[g].step), six(inverse[1] * groups[g].below)]);
    let units = tops.map(|top| halved(top / 63.).to_le_bytes());

    let mut out = [0; 176];
    out[..4].copy_from_slice(units.as_flattened());
    for (g, [step, below]) in sixes.into_iter().enumerate() {
        // The first four have a byte each, whose upper two bits belong to the last four.
        if g < 4 {
            out[4 + g] |= step;
            out[8 + g] |= below;
        } else {
            out[8 + g] = step & 15 | below << 4;
            out[g] |= step >> 4 << 6;
            out[4 + g] |= below >> 4 << 6;
        }
        // Once more against the steps as they are kept.
        let (step, below) = (unhalved(units[0]) * f32::from(step), unhalved(units[1]) * f32::from(below));
        if step != 0. {
            groups[g].codes = x.as_chunks::<32>().0[g].map(|v| nearest((v + below) / step).clamp(0, 31) as u8);
        }
    }
    for (g, group) in groups.iter().enumerate() {
        for (j, code) in group.codes.iter().enumerate() {
            out[16 + j] |= code >> 4 << g;
            out[48 + g / 2 * 32 + j] |= (code & 15) << (g % 2 * 4);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64 blocks of 256: 24 bits around zero from a 32-bit congruential generator, times a power of two for each 32; then groups that are empty, all
    /// alike, never below zero, never above, and one with a single large weight.
    fn weights() -> Vec<f32> {
        let mut state = 1u32;
        let mut x: Vec<f32> = (0..64 * 256)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as i32 - (1 << 23)) as f32 * 2f32.powi(-24 - i / 32 * 7 % 13)
            })
            .collect();
        x[256..512].fill(0.);
        x[512..544].fill(0.25);
        x[544..576].iter_mut().for_each(|v| *v = v.abs());
        x[576..608].iter_mut().for_each(|v| *v = -v.abs());
        x[608..640].fill(0.);
        x[640] = 3.;
        x
    }
    fn digest(bytes: &[u8]) -> String {
        crate::sha256(bytes).map(|b| format!("{b:02x}")).concat()
    }

    /// What ggml_quantize_chunk of llama.cpp 1acee6bf (its Release build) makes of the same numbers.
    #[test]
    fn every_byte_is_ggmls() {
        let x = weights();
        assert_eq!(digest(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()), "b33b6a67d6271a194f09c1bb65d85bfbd1e9768270ebf932d61dcde30928ae2d");
        assert_eq!(q8(&x)[..16], [204, 27, 187, 222, 1, 54, 138, 222, 72, 15, 129, 37, 190, 236, 24, 89]);
        assert_eq!(digest(&q8(&x)), "7005c11a559b3678741bbeb8f849ed3e6cb143a49ffc0f0575a4abf3c07723ee");
        assert_eq!(q5(&x)[..16], [24, 16, 224, 31, 63, 0, 32, 0, 127, 0, 32, 0, 15, 0, 136, 0]);
        assert_eq!(digest(&q5(&x)), "af7d3cb4fe70431292da90215ba61254de3444681dd95f268262e3040ff41bd6");
    }
}
