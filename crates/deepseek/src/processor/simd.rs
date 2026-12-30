// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from PLI Labs V-4 a0a16b1c, v41ram/lane_kernel.h and lane.cpp.
// The grouped SM70 tile order comes through vLLM from dnv2003/v100-skinny
// (MIT, see LICENSE.v100-skinny). Here the scales are the original bytes.

use std::arch::x86_64::*;

#[derive(Clone, Copy, Default)]
pub(super) struct Block {
    pairs: [i64; 8],
    step: f32,
}

#[derive(Clone, Copy)]
pub(super) struct Plane<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
}

impl<'a> Plane<'a> {
    pub fn tile(self, tile: usize, blocks: usize) -> Self {
        let start = tile * blocks;
        Self {
            codes: &self.codes[start * 512..][..blocks * 512],
            scales: &self.scales[start * 32..][..blocks * 32],
        }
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
        for line in plane.codes[first * 512..][..1024].chunks_exact(64) {
            // SAFETY: SSE is present on x86-64 and this is a complete cache line.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast()) };
        }
    }

    pub fn input(&self, row: &[u16; 5120], to: &mut [Block; 160]) {
        // SAFETY: only detect constructs Machine. Both rows have 160 complete blocks.
        unsafe { pack(row, to) }
    }

    pub fn product<'a, const R: usize>(
        &self,
        tile: Plane<'_>,
        next: Option<Plane<'_>>,
        x: impl Fn(usize, usize) -> &'a Block,
    ) -> [[f32; 32]; R] {
        // SAFETY: detect checked all features. The slices contain complete tiles.
        unsafe { sums(tile, next, x) }
    }

    pub fn inner(&self, g: &[f32; 32], u: &[f32; 32], weight: f32) -> Block {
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
#[target_feature(enable = "avx2,fma,f16c")]
fn quantize(x: [__m256; 4]) -> Block {
    let [a, b, c, d] = x.map(|v| _mm256_andnot_ps(_mm256_set1_ps(-0.), v));
    let m = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
    let h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
    let h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    let power = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h))).to_bits() >> 23;
    if power < 32 {
        return Block::default();
    }
    assert!(power < 255, "nonfinite expert input");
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
    Block {
        pairs,
        step: f32::from_bits((power - 23) << 23),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn pack(row: &[u16; 5120], to: &mut [Block; 160]) {
    for (v, out) in row.as_chunks::<32>().0.iter().zip(to) {
        // SAFETY: four disjoint eight-half loads in one block.
        *out = quantize(std::array::from_fn(|i| unsafe {
            _mm256_cvtph_ps(_mm_loadu_si128(v.as_ptr().add(8 * i).cast()))
        }));
    }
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

#[target_feature(enable = "avx2,fma,f16c")]
fn sums<'a, const R: usize>(
    tile: Plane<'_>,
    next: Option<Plane<'_>>,
    x: impl Fn(usize, usize) -> &'a Block,
) -> [[f32; 32]; R] {
    let mut total = [[_mm256_setzero_ps(); R]; 8];
    let mask = _mm256_set1_epi8(15);
    let high = _mm256_set1_epi16(-256);
    let twice = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    ));
    let codes = tile.codes.as_chunks::<512>().0;
    let scales = tile.scales.as_chunks::<32>().0;
    assert_eq!(codes.len(), scales.len());
    for b in 0..codes.len() {
        let strip = &codes[b];
        let scale = &scales[b];
        let inputs: [_; R] = std::array::from_fn(|i| x(i, b));
        // Keep the same 1,024-byte lead across short down tiles. The next
        // tile can belong to a different rank or even a different expert.
        let ahead = b + 2;
        if let Some((lines, power)) = if ahead < codes.len() {
            Some((&codes[ahead], &scales[ahead]))
        } else {
            next.map(|p| {
                let i = ahead - codes.len();
                (
                    &p.codes.as_chunks::<512>().0[i],
                    &p.scales.as_chunks::<32>().0[i],
                )
            })
        } {
            _mm_prefetch::<_MM_HINT_T0>(power.as_ptr().cast());
            for line in lines.chunks_exact(64) {
                _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast());
            }
        }
        for (q, acc) in total.iter_mut().enumerate() {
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
            let raw = _mm_cvtsi32_si128(i32::from_le_bytes(scale.as_chunks::<4>().0[q]));
            let exponents = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(raw, raw));
            let power = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(exponents));
            for r in 0..R {
                let unit = _mm256_mul_ps(power, _mm256_set1_ps(inputs[r].step));
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(products[r]), unit, acc[r]);
            }
        }
    }
    std::array::from_fn(|r| {
        let mut row = [0f32; 32];
        // Each group of four output columns is followed by its partner
        // sixteen lanes away in the packed panel.
        for (q, to) in row.chunks_exact_mut(8).enumerate() {
            let pairs = _mm256_hadd_ps(total[q][r], total[q + 4][r]);
            let ordered = _mm256_permute4x64_pd::<0xd8>(_mm256_castps_pd(pairs));
            // SAFETY: to holds exactly eight f32s.
            unsafe { _mm256_storeu_ps(to.as_mut_ptr(), _mm256_castpd_ps(ordered)) }
        }
        row
    })
}

#[target_feature(enable = "avx2,fma,f16c")]
fn activate(g: &[f32; 32], u: &[f32; 32], weight: f32) -> Block {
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
