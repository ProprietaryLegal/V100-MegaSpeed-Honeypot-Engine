// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from PLI Labs V-4 a0a16b1c, v41ram/lane_kernel.h and lane.cpp.
// The grouped SM70 tile order comes through vLLM from dnv2003/v100-skinny
// (MIT, see LICENSE.v100-skinny).

use super::{GROUP, SHORT};
use pack::deepseek::words::STRETCH;
use std::arch::x86_64::*;

mod long;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Block {
    pairs: [i64; 8],
    step: f32,
}

#[derive(Clone, Copy)]
pub(super) struct Plane<'a> {
    codes: &'a [[u8; 512]],
    words: &'a [[u8; 256]],
    first: usize,
}

impl<'a> Plane<'a> {
    pub fn new(codes: &'a [u8], words: &'a [u8]) -> Self {
        Self { codes: codes.as_chunks().0, words: words.as_chunks().0, first: 0 }
    }

    pub fn tile(self, tile: usize, blocks: usize) -> Self {
        let stretches = blocks.div_ceil(STRETCH);
        Self {
            codes: &self.codes[tile * blocks..][..blocks],
            words: &self.words[tile * stretches..][..stretches],
            first: 0,
        }
    }

    /// Leave the first word in place when the cards took only part of it.
    pub fn from(self, block: usize) -> Self {
        let first = self.first + block;
        Self { codes: &self.codes[block..], words: &self.words[first / STRETCH..], first: first % STRETCH }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Machine(());

impl Machine {
    pub fn detect() -> Result<Self, &'static str> {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            Ok(Self(()))
        } else {
            Err("host experts need AVX2, FMA and F16C")
        }
    }

    pub fn prefetch(&self, plane: Plane<'_>, first: usize) {
        for line in plane.codes[first..][..2].as_flattened().chunks_exact(64) {
            // SAFETY: SSE is present on x86-64 and this is a complete cache line.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast()) };
        }
    }

    pub fn input(&self, row: &[u16; 5120], to: &mut [Block; 160]) -> bool {
        // SAFETY: only detect constructs Machine. Both rows have 160 complete blocks.
        unsafe { pack(row, to) }
    }

    pub fn product<'a, const R: usize>(
        &self,
        tile: Plane<'_>,
        next: Option<Plane<'_>>,
        x: impl Fn(usize, usize) -> &'a Block,
        out: &mut [[f32; 32]],
    ) {
        // SAFETY: detect checked all features. The slices contain complete tiles.
        unsafe { sums::<R>(tile, next, x, out) }
    }

    pub fn inner(&self, g: &[f32; 32], u: &[f32; 32], weight: f32) -> Option<Block> {
        // SAFETY: checked features and two complete groups of 32.
        unsafe { activate(g, u, weight) }
    }

    pub fn half(&self, sum: &[f32; 32]) -> [u16; 32] {
        // SAFETY: checked features and four groups of eight floats.
        unsafe { narrow(sum) }
    }
}

// The 16-bit values follow the nibble pairs. With twice the code in the high
// byte, each i32 accumulates at most 16 * 32768 * 12 * 256, without overflow.
// Integer max on sign-cleared bits orders +Inf (0x7f80_0000) and every NaN
// (0x7f80_0001..=0x7fff_ffff) above all finite floats, so no lane's NaN is lost.
#[target_feature(enable = "avx2,fma,f16c")]
fn quantize(x: [__m256; 4]) -> Option<Block> {
    let mask = _mm256_set1_epi32(0x7fff_ffff);
    let [a, b, c, d] = x.map(|v| _mm256_and_si256(_mm256_castps_si256(v), mask));
    let m = _mm256_max_epi32(_mm256_max_epi32(a, b), _mm256_max_epi32(c, d));
    let h = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
    let h = _mm_max_epi32(h, _mm_shuffle_epi32::<0x4e>(h));
    let h = _mm_max_epi32(h, _mm_shuffle_epi32::<0xb1>(h));
    let power = (_mm_cvtsi128_si32(h) as u32) >> 23;
    if power < 32 {
        return Some(Block::default());
    }
    if power == 255 {
        return None;
    }
    let mult = _mm256_set1_ps(f32::from_bits((268 - power) << 23));
    let [a, b, c, d] = x.map(|v| _mm256_cvtps_epi32(_mm256_mul_ps(v, mult)));
    let mut pairs = [0i64; 8];
    // SAFETY: each unaligned store covers four successive i64 slots.
    unsafe {
        for (dst, v) in pairs
            .chunks_exact_mut(4)
            .zip([_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d)])
        {
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), _mm256_shuffle_epi32::<0xd8>(v));
        }
    }
    Some(Block {
        pairs,
        step: f32::from_bits((power - 23) << 23),
    })
}

#[target_feature(enable = "avx2,fma,f16c")]
fn pack(row: &[u16; 5120], to: &mut [Block; 160]) -> bool {
    for (v, out) in row.as_chunks::<32>().0.iter().zip(to) {
        // SAFETY: four disjoint eight-half loads in one block.
        let Some(block) = quantize(std::array::from_fn(|i| unsafe {
            _mm256_cvtph_ps(_mm_loadu_si128(v.as_ptr().add(8 * i).cast()))
        })) else {
            return false;
        };
        *out = block;
    }
    true
}

#[target_feature(enable = "avx2,fma,f16c")]
fn narrow(sum: &[f32; 32]) -> [u16; 32] {
    let mut out = [0u16; 32];
    for (to, x) in out.chunks_exact_mut(8).zip(sum.chunks_exact(8)) {
        // SAFETY: eight floats in, eight halves out.
        unsafe {
            _mm_storeu_si128(
                to.as_mut_ptr().cast(),
                _mm256_cvtps_ph::<0>(_mm256_loadu_ps(x.as_ptr())),
            )
        }
    }
    out
}

// Four words to a register, each exponent twice for the two halves of the sum.
// Bring the field's one or two bytes to bits 16..31 and shift it to bit 23.
#[repr(align(32))]
struct Field {
    bytes: [u8; 32],
    shift: [i32; 8],
}

static FIELDS: [Field; STRETCH] = {
    let mut fields = [const { Field { bytes: [128; 32], shift: [0; 8] } }; STRETCH];
    let mut j = 0;
    while j < STRETCH {
        let bit = 4 + 3 * j;
        let mut i = 0;
        while i < 8 {
            let from = (i % 4 / 2 * 8 + bit / 8) as u8;
            fields[j].bytes[4 * i + 2] = from;
            if bit / 8 < 7 {
                fields[j].bytes[4 * i + 3] = from + 1;
            }
            fields[j].shift[i] = (7 - bit % 8) as i32;
            i += 1;
        }
        j += 1;
    }
    fields
};

#[target_feature(enable = "avx2,fma,f16c")]
fn sums<'a, const R: usize>(
    tile: Plane<'_>,
    next: Option<Plane<'_>>,
    x: impl Fn(usize, usize) -> &'a Block,
    out: &mut [[f32; 32]],
) {
    let mut total = [[_mm256_setzero_ps(); 8]; R];
    let mask = _mm256_set1_epi8(15);
    let high = _mm256_set1_epi16(-256);
    let twice = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    ));
    let codes = tile.codes;
    let mut j = tile.first;
    let mut stretches = tile.words.iter();
    let mut words = stretches.next().expect("a tile has scales");
    let mut least = [_mm256_setzero_si256(); 8];
    // A long part overwrites every entry once per strip. Reuse the same
    // space so there is no 2 KiB clear between strips.
    let mut decoded = [[_mm256_setzero_si256(); 8]; 8];
    let mut scales = [_mm256_setzero_ps(); 8];
    for (b, strip) in codes.iter().enumerate() {
        if j == STRETCH {
            j = 0;
            words = stretches.next().expect("one word per stretch");
        }
        let quads = words.as_chunks::<32>().0;
        if j == 0 || b == 0 {
            for (base, quad) in least.iter_mut().zip(quads) {
                // SAFETY: four complete words, with no alignment promise on a borrowed plane.
                let w = unsafe { _mm256_loadu_si256(quad.as_ptr().cast()) };
                let low = _mm256_and_si256(w, _mm256_set1_epi64x(15));
                let pair = _mm256_shuffle_epi32::<0xa0>(low);
                *base = _mm256_slli_epi32::<23>(_mm256_add_epi32(pair, _mm256_set1_epi32(112)));
            }
        }
        let field = &FIELDS[j];
        // SAFETY: both arrays in Field occupy 32 bytes.
        let (bytes, shift) = unsafe {
            (_mm256_loadu_si256(field.bytes.as_ptr().cast()), _mm256_loadu_si256(field.shift.as_ptr().cast()))
        };
        let left = (STRETCH - j).min(codes.len() - b);
        if (left == 3 || (b == 0 && left < 3))
            && let Some(then) = stretches.as_slice().first().or_else(|| next?.words.first())
        {
            for line in then.chunks_exact(64) {
                _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
            }
        }
        j += 1;

        // Keep the same 1,024-byte lead across short down tiles. The next
        // tile can belong to a different rank or even a different expert.
        let ahead = b + 2;
        if let Some(lines) = codes.get(ahead).or_else(|| next?.codes.get(ahead - codes.len())) {
            for line in lines.chunks_exact(64) {
                _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
            }
        }
        // Short turns keep each group's dot products in registers. Longer
        // parts reuse the decoded strip and scales across all groups.
        let short: Option<[_; R]> = (R <= SHORT).then(|| std::array::from_fn(|i| x(i, b)));
        for q in 0..8 {
            let mut products = [_mm256_setzero_si256(); R];
            for half in 0..2 {
                // SAFETY: two groups of eight 32-byte vectors in this strip.
                let w =
                    unsafe { _mm256_loadu_si256(strip.as_ptr().add(half * 256 + q * 32).cast()) };
                let lo = _mm256_shuffle_epi8(twice, _mm256_and_si256(w, mask));
                let hi =
                    _mm256_shuffle_epi8(twice, _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask));
                let weights = [
                    _mm256_slli_epi16::<8>(lo),
                    _mm256_slli_epi16::<8>(hi),
                    _mm256_and_si256(lo, high),
                    _mm256_and_si256(hi, high),
                ];
                let Some(inputs) = &short else {
                    for (i, v) in weights.into_iter().enumerate() {
                        decoded[half * 4 + i][q] = v;
                    }
                    continue;
                };
                for (r, p) in products.iter_mut().enumerate() {
                    let mul = |j: usize| {
                        _mm256_madd_epi16(
                            weights[j],
                            _mm256_set1_epi64x(inputs[r].pairs[half * 4 + j]),
                        )
                    };
                    *p = _mm256_add_epi32(
                        *p,
                        _mm256_add_epi32(
                            _mm256_add_epi32(mul(0), mul(1)),
                            _mm256_add_epi32(mul(2), mul(3)),
                        ),
                    );
                }
            }
            // SAFETY: each quad holds four complete little-endian words.
            let w = unsafe { _mm256_loadu_si256(quads[q].as_ptr().cast()) };
            let delta = _mm256_sllv_epi32(_mm256_shuffle_epi8(w, bytes), shift);
            let bits = _mm256_and_si256(delta, _mm256_set1_epi32(7 << 23));
            let power = _mm256_castsi256_ps(_mm256_add_epi32(least[q], bits));
            if let Some(inputs) = &short {
                for r in 0..R {
                    let unit = _mm256_mul_ps(power, _mm256_set1_ps(inputs[r].step));
                    total[r][q] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(products[r]), unit, total[r][q]);
                }
            } else {
                scales[q] = power;
            }
        }
        if short.is_none() {
            for (g, group) in total[..out.len()].chunks_mut(GROUP).enumerate() {
                for (r, acc) in group.iter_mut().enumerate() {
                    long::add_row(x(g * GROUP + r, b), &decoded, &scales, acc);
                }
            }
        }
    }
    for (acc, row) in total.iter().zip(out) {
        // Each group of four output columns is followed by its partner
        // sixteen lanes away in the packed panel.
        for (q, to) in row.chunks_exact_mut(8).enumerate() {
            let pairs = _mm256_hadd_ps(acc[q], acc[q + 4]);
            let ordered = _mm256_permute4x64_pd::<0xd8>(_mm256_castps_pd(pairs));
            // SAFETY: to holds exactly eight f32s.
            unsafe { _mm256_storeu_ps(to.as_mut_ptr(), _mm256_castpd_ps(ordered)) }
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn activate(g: &[f32; 32], u: &[f32; 32], weight: f32) -> Option<Block> {
    let ten = _mm256_set1_ps(10.);
    quantize(std::array::from_fn(|i| {
        // SAFETY: four groups of eight in each argument.
        let (g, u) = unsafe {
            (
                _mm256_loadu_ps(g.as_ptr().add(i * 8)),
                _mm256_loadu_ps(u.as_ptr().add(i * 8)),
            )
        };
        let g = _mm256_min_ps(ten, g);
        let u = _mm256_max_ps(_mm256_set1_ps(-10.), _mm256_min_ps(ten, u));
        let exp = exp8(_mm256_sub_ps(_mm256_setzero_ps(), g));
        let silu = _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.), exp));
        _mm256_mul_ps(_mm256_mul_ps(silu, u), _mm256_set1_ps(weight))
    }))
}

// V-4's vector form of the Cephes expf polynomial.
#[target_feature(enable = "avx2,fma,f16c")]
fn exp8(x: __m256) -> __m256 {
    let mut x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.)), _mm256_set1_ps(88.));
    let n = _mm256_round_ps::<8>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375), x);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.1219444e-4), x);
    let mut p = _mm256_set1_ps(1.98756915e-4);
    for c in [
        1.39819995e-3,
        8.33345191e-3,
        4.16657959e-2,
        1.66666655e-1,
        5.00000012e-1,
        1.,
        1.,
    ] {
        p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(c));
    }
    let e = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pack::deepseek::words;

    /// The next of a fixed row of numbers (xorshift).
    fn draw(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Every sum from the format's definition: code 1 to 7 is .5 to 6, its highest bit the sign, a scale's byte b is 2^(b - 127). In a column's eight bytes the
    /// nibbles stand for inputs 0, 2, 4, 6, 1, 3, 5, 7 and the same from 8 on, and columns 4 to 7 of every eight lie sixteen lanes behind the first four.
    #[test]
    fn sums_are_what_the_format_says_for_the_smallest_and_largest_scales_too() {
        const VALUES: [f64; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
        let machine = Machine::detect().unwrap();
        let mut state = 0x2545_f491_4f6c_dd1d;
        for (half, (tiles, blocks)) in [(36_usize, 160_usize), (160, 18)].into_iter().enumerate() {
            // Codes and scales of a whole matrix, five tiles of which are summed. In every word one scale is the smallest, and the others are up to seven steps above it.
            let codes: Vec<u8> = (0..words::PLANES[2 * half]).map(|_| draw(&mut state) as u8).collect();
            let least: Vec<u8> = (0..tiles * blocks.div_ceil(STRETCH) * 32).map(|_| [113, 119, 121, 127][draw(&mut state) as usize % 4]).collect();
            let scale = |at: usize, more: u64| (least[(at / (blocks * 32) * blocks.div_ceil(STRETCH) + at / 32 % blocks / STRETCH) * 32 + at % 32] + more as u8).min(128);
            let scales: Vec<u8> = (0..tiles * blocks * 32).map(|at| scale(at, if at / 32 % blocks % STRETCH == at % 18 { 0 } else { draw(&mut state) % 8 })).collect();
            let mut packed = vec![0; words::PLANES[2 * half + 1]];
            words::pack(half, &scales, &mut packed).unwrap();
            // Halves between 1/8 and 1, either sign: exact also with a block's common step.
            let rows: Vec<[u16; 5120]> = (0..12).map(|_| std::array::from_fn(|_| (draw(&mut state) & 0x83ff) as u16 | ((12 + draw(&mut state) % 3) as u16 * 1024))).collect();
            let inputs: Vec<[Block; 160]> = rows.iter().map(|row| {
                let mut to = [Block::default(); 160];
                assert!(machine.input(row, &mut to));
                to
            }).collect();
            let number = |bits: u16| f64::from(1024 + (bits & 1023)) * 2f64.powi(i32::from(bits >> 10 & 31) - 25) * if bits >> 15 == 0 { 1. } else { -1. };
            for (tile, done) in [(0, 0), (tiles - 1, 0), (1, 1), (2, 5), (3, 17)] {
                let mut few = [[0.; 32]; 3];
                let mut many = [[0.; 32]; 12];
                let plane = Plane::new(&codes, &packed).tile(tile, blocks).from(done);
                machine.product::<3>(plane, None, |r, b| &inputs[r][done + b], &mut few);
                machine.product::<12>(plane, None, |r, b| &inputs[r][done + b], &mut many);
                for (r, row) in rows.iter().enumerate() {
                    for column in 0..32 {
                        let lane = column % 4 + column / 8 * 4 + column / 4 % 2 * 16;
                        let (mut sum, mut size) = (0., 0.);
                        for b in done..blocks {
                            let by = 2f64.powi(i32::from(scales[(tile * blocks + b) * 32 + lane]) - 127);
                            for input in 0..32 {
                                let nibble = input % 16 / 8 * 8 + input % 2 * 4 + input % 8 / 2;
                                let byte = codes[(tile * blocks + b) * 512 + input / 16 * 256 + lane * 8 + nibble / 2];
                                let code = byte >> (nibble % 2 * 4) & 15;
                                let term = VALUES[usize::from(code & 7)] * by * number(row[b * 32 + input]) * if code < 8 { 1. } else { -1. };
                                sum += term;
                                size += term.abs();
                            }
                        }
                        for got in [few.get(r), Some(&many[r])].into_iter().flatten() {
                            let off = (f64::from(got[column]) - sum).abs();
                            assert!(off <= 1e-6 * size, "half {half}, tile {tile} from block {done}, row {r}, column {column}: {} and not {sum}", got[column]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn quantize_rejects_nan_and_infinity_in_every_lane() {
        let machine = Machine::detect().unwrap();
        let mut to = [Block::default(); 160];
        let base = [0x3c00u16; 5120];
        assert!(machine.input(&base, &mut to));
        for lane in 0..32 {
            for bad in [0x7e00u16, 0xfe00, 0x7c00, 0xfc00] {
                let mut row = base;
                row[lane] = bad;
                assert!(!machine.input(&row, &mut to), "lane {lane} half {bad:#06x} passed input");
            }
            for bad in [f32::NAN, -f32::NAN, f32::NEG_INFINITY] {
                let (mut g, u) = ([1.0f32; 32], [1.0f32; 32]);
                g[lane] = bad;
                assert!(machine.inner(&g, &u, 1.0).is_none(), "lane {lane} g={bad} passed inner");
            }
            for bad in [f32::NAN, -f32::NAN] {
                let (g, mut u) = ([1.0f32; 32], [1.0f32; 32]);
                u[lane] = bad;
                assert!(machine.inner(&g, &u, 1.0).is_none(), "lane {lane} u={bad} passed inner");
            }
        }
    }
}
