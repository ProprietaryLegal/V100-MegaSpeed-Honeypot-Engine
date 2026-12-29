// SPDX-License-Identifier: Apache-2.0
//! QPN2 panels. Decode sixteen coefficients per group. No expanded
//! matrix, even for the vocabulary. Eight FP32 subtotals, in door order.
use crate::{
    Card,
    number::{E2M1, e4m3},
};
use doors::{Spot, multiply};
use std::arch::x86_64::*;

const WORKERS: usize = 19;
const COLUMNS: usize = 32;
const GROUP: usize = 16;
const ORDER: [usize; GROUP] = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15];

fn column(lane: usize) -> usize {
    lane % 4 + 8 * ((lane / 4) % 4) + 4 * (lane / 16)
}

#[derive(Clone, Copy)]
struct Matrix<'a> {
    width: usize,
    codes: &'a [u8],
    scales: &'a [u8],
    input: &'a [f32],
}

fn scalar(m: Matrix, output: &mut [f32]) {
    let groups = m.width / GROUP;
    let mut decoded = vec![[0f32; GROUP]; groups / 8];
    for (p, panel) in output.chunks_exact_mut(COLUMNS * m.input.len() / m.width).enumerate() {
        for lane in 0..COLUMNS {
            for piece in 0..8 {
                let first = piece * (groups / 8);
                for (j, weights) in decoded.iter_mut().enumerate() {
                    let at = (p * groups + first + j) * COLUMNS + lane;
                    let factor = e4m3(m.scales[at]);
                    for (i, weight) in weights.iter_mut().enumerate() {
                        let byte = m.codes[at * 8 + i / 2];
                        let code = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
                        *weight = E2M1[code as usize] * factor;
                    }
                }
                for (input, row) in m.input.chunks_exact(m.width).zip(panel.as_chunks_mut::<COLUMNS>().0) {
                    let mut sum = 0.;
                    for (j, weights) in decoded.iter().enumerate() {
                        for (i, &pos) in ORDER.iter().enumerate() {
                            sum += input[(first + j) * GROUP + pos] * weights[i];
                        }
                    }
                    row[column(lane)] += sum;
                }
            }
        }
    }
}

const SCALES: [f32; 256] = {
    let mut t = [0.; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = e4m3(i as u8) * 0.5;
        i += 1
    }
    t
};

#[target_feature(enable = "avx2,fma")]
fn vector<const R: usize>(m: Matrix, output: &mut [f32]) {
    let groups = m.width / GROUP;
    let codes = m.codes.as_chunks::<8>().0;
    let zero = _mm256_setzero_ps();
    for (p, panel) in output.chunks_exact_mut(COLUMNS * R).enumerate() {
        for lane in 0..COLUMNS {
            let mut total = [0f32; R];
            for piece in 0..8 {
                let mut sums = [zero; R];
                for g in piece * (groups / 8)..(piece + 1) * (groups / 8) {
                    let at = (p * groups + g) * COLUMNS + lane;
                    let [lo, hi] = unpack(codes[at], m.scales[at]);
                    for (r, sum) in sums.iter_mut().enumerate() {
                        let x = &m.input[r * m.width + g * GROUP..][..GROUP];
                        // SAFETY: x contains two complete unaligned vectors.
                        unsafe {
                            *sum = _mm256_fmadd_ps(lo, _mm256_loadu_ps(x.as_ptr()), *sum);
                            *sum = _mm256_fmadd_ps(hi, _mm256_loadu_ps(x[8..].as_ptr()), *sum);
                        }
                    }
                }
                for (t, sum) in total.iter_mut().zip(sums) {
                    *t += horizontal(sum);
                }
            }
            for (r, t) in total.iter().enumerate() {
                panel[r * COLUMNS + column(lane)] = *t
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
fn unpack(bytes: [u8; 8], scale: u8) -> [__m256; 2] {
    let lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let mask = _mm_set1_epi8(15);
    let bytes = _mm_cvtsi64_si128(i64::from_le_bytes(bytes));
    let indices = _mm_and_si128(mask, _mm_unpacklo_epi8(bytes, _mm_srli_epi16::<4>(bytes)));
    let vals = _mm_shuffle_epi8(lut, indices);
    let scale = _mm256_set1_ps(SCALES[scale as usize]);
    let lo = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals)));
    let hi = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(vals))));

    [lo, hi]
}

#[target_feature(enable = "avx2,fma")]
fn horizontal(sum: __m256) -> f32 {
    let pairs = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
    let halves = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
    _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps::<0x55>(halves, halves)))
}

// One piece of four columns at a time. Each activation vector feeds four
// outputs. Each decoded vector serves all three rows before we advance.
#[target_feature(enable = "avx2,fma")]
fn tile<const R: usize>(x: &[f32], stride: usize, w: &[[__m256; 4]], out: &mut [f32]) {
    let zero = _mm256_setzero_ps();
    let mut sum = [[zero; 4]; R];
    assert!(x.len() >= (R - 1) * stride + w.len() * 8);
    for (j, weights) in w.iter().enumerate() {
        for (r, acc) in sum.iter_mut().enumerate() {
            // SAFETY: the checked bound includes the last complete 8-float vector.
            let v = unsafe { _mm256_loadu_ps(x.as_ptr().add(r * stride + j * 8)) };
            for i in 0..4 {
                acc[i] = _mm256_fmadd_ps(v, weights[i], acc[i]);
            }
        }
    }
    for (r, acc) in sum.into_iter().enumerate() {
        for i in 0..4 {
            out[r * COLUMNS + i] += horizontal(acc[i]);
        }
    }
}

// At Muse's widest projection, one eighth of 32 columns is 312 KiB.
// Keep it across the pass. A short row tile visits all 32 columns before
// advancing, so it can reuse the same piece of input eight times.
#[target_feature(enable = "avx2,fma")]
fn blocked(m: Matrix, output: &mut [f32]) {
    let rows = m.input.len() / m.width;
    let groups = m.width / GROUP;
    let piece_width = m.width / 8;
    let vectors = piece_width / 8;
    let codes = m.codes.as_chunks::<8>().0;
    let mut weights = vec![[_mm256_setzero_ps(); 4]; vectors * 8];
    for (p, panel) in output.chunks_exact_mut(rows * COLUMNS).enumerate() {
        for piece in 0..8 {
            let first = p * groups + piece * (groups / 8);
            for j in 0..groups / 8 {
                for lane in 0..COLUMNS {
                    let at = (first + j) * COLUMNS + lane;
                    let col = column(lane);
                    let [lo, hi] = unpack(codes[at], m.scales[at]);
                    let v = col / 4 * vectors + j * 2;
                    weights[v][col % 4] = lo;
                    weights[v + 1][col % 4] = hi;
                }
            }
            for r in (0..rows).step_by(3) {
                let x = &m.input[r * m.width + piece * piece_width..];
                for (i, w) in weights.chunks_exact(vectors).enumerate() {
                    let out = &mut panel[r * COLUMNS + i * 4..];
                    match rows - r {
                        1 => tile::<1>(x, m.width, w, out),
                        2 => tile::<2>(x, m.width, w, out),
                        _ => tile::<3>(x, m.width, w, out),
                    }
                }
            }
        }
    }
}

fn permute(input: &mut [f32]) {
    for a in input.as_chunks_mut::<16>().0 {
        *a = ORDER.map(|i| a[i]);
    }
}

#[derive(Clone, Copy)]
enum Method {
    Plain,
    Avx2,
}
impl Method {
    fn host() -> Self {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            Self::Avx2
        } else {
            Self::Plain
        }
    }

    fn panels(self, m: Matrix, out: &mut [f32]) {
        match self {
            Self::Plain => scalar(m, out),
            // SAFETY: host checked both CPU features. The slices in vector
            // check their own sizes before any load through a pointer.
            Self::Avx2 => unsafe {
                match m.input.len() / m.width {
                    1 => vector::<1>(m, out),
                    2 => vector::<2>(m, out),
                    3 => vector::<3>(m, out),
                    4 => vector::<4>(m, out),
                    5 => vector::<5>(m, out),
                    6 => vector::<6>(m, out),
                    7 => vector::<7>(m, out),
                    8 => vector::<8>(m, out),
                    _ => blocked(m, out),
                }
            },
        }
    }
}

impl Card {
    fn product(&self, rows: i32, width: i32, columns: usize, codes: Spot, scales: Spot, input: Spot) -> Result<Vec<f32>, String> {
        let (rows, width) = (rows as usize, width as usize);
        if !width.is_multiple_of(128) || !columns.is_multiple_of(COLUMNS) {
            return Err("incomplete matrix panel".into());
        }
        let method = Method::host();
        let mut x = self.halves(input, rows * width);
        if matches!(method, Method::Avx2) {
            permute(&mut x)
        }
        let mut result = vec![0.; rows * columns];
        let panels = columns / COLUMNS;
        let share = panels.div_ceil(WORKERS);
        let codes = self.bytes(codes, columns * width / 2);
        let scales = self.bytes(scales, columns * width / 16);
        std::thread::scope(|scope| {
            for (i, out) in result.chunks_mut(share * COLUMNS * rows).enumerate() {
                let at = i * share * COLUMNS * width;
                let m = Matrix {
                    width,
                    codes: &codes[at / 2..],
                    scales: &scales[at / 16..],
                    input: &x,
                };
                scope.spawn(move || method.panels(m, out));
            }
        });
        Ok(result)
    }

    pub(super) fn plain(&mut self, d: multiply::Plain) -> Result<(), String> {
        let n = d.columns as usize;
        let panels = self.product(d.rows, d.width, n, d.codes, d.scales, d.input)?;
        self.project(&panels, d.rows as usize, 0, n, d.scale, d.output);
        Ok(())
    }

    fn project(&mut self, panels: &[f32], rows: usize, offset: usize, n: usize, scale: f32, to: Spot) {
        let mut values = vec![0.; rows * n];
        for (p, panel) in panels[rows * offset..][..rows * n].chunks_exact(COLUMNS * rows).enumerate() {
            for (row, x) in panel.as_chunks::<COLUMNS>().0.iter().enumerate() {
                for j in 0..COLUMNS {
                    values[row * n + p * COLUMNS + j] = x[j] * scale
                }
            }
        }
        self.write(to, &values);
    }

    pub(super) fn split(&mut self, d: multiply::Split) -> Result<(), String> {
        let (n, k) = (d.columns as usize, d.kv_columns as usize);
        if !n.is_multiple_of(COLUMNS) || !k.is_multiple_of(COLUMNS) {
            return Err("incomplete split panel".into());
        }
        let p = self.product(d.rows, d.width, 2 * (n + k), d.codes, d.scales, d.input)?;
        let mut start = 0;
        for ((size, to), scale) in [(n, d.q), (n, d.gate), (k, d.k), (k, d.v)].into_iter().zip(d.scale) {
            self.project(&p, d.rows as usize, start, size, scale, to);
            start += size;
        }
        Ok(())
    }

    pub(super) fn silu(&mut self, d: multiply::Silu) -> Result<(), String> {
        let n = d.columns as usize;
        if !n.is_multiple_of(COLUMNS) {
            return Err("incomplete SiLU panel".into());
        }
        let mut p = self.product(d.rows, d.width, 2 * n, d.codes, d.scales, d.input)?;
        let (gate, up) = p.split_at_mut(d.rows as usize * n);
        for (g, u) in gate.iter_mut().zip(up) {
            let x = *g * d.scale[0];
            *g = (x / (1. + (-x).exp())) * (*u * d.scale[1]);
        }
        self.project(gate, d.rows as usize, 0, n, 1., d.output);
        Ok(())
    }
}

#[test]
fn all_nibbles_and_rows() {
    assert!(matches!(Method::host(), Method::Avx2), "AVX2 comparison inconclusive on this host");
    let codes = std::array::from_fn::<_, 8192, _>(|i| (i * 137 + i / 37) as u8);
    let scales = std::array::from_fn::<_, 1024, _>(|i| (48 + i % 24) as u8);
    for rows in (1..=8).chain([9, 17, 64, 65, 512]) {
        // Exact binary fractions small enough that even a whole sum fits
        // the FP32 significand. There is no tolerance for a permutation.
        let mut input: Vec<_> = (0..rows * 256).map(|i| (i % 23) as f32 - 11.).collect();
        let mut reference = vec![0.; rows * 64];
        let mut output = reference.clone();
        scalar(
            Matrix {
                width: 256,
                codes: &codes,
                scales: &scales,
                input: &input,
            },
            &mut reference,
        );
        permute(&mut input);
        Method::host().panels(
            Matrix {
                width: 256,
                codes: &codes,
                scales: &scales,
                input: &input,
            },
            &mut output,
        );
        assert_eq!(reference, output);
    }
}
