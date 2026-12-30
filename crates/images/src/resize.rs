// SPDX-License-Identifier: Apache-2.0
use crate::{Limits, Picture, Wrong};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
}
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}
impl Filter {
    fn kernel(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Self::Bilinear => (1.0 - x).max(0.0),
            Self::Bicubic if x < 1.0 => 1.0 + x * x * (1.5 * x - 2.5),
            Self::Bicubic if x < 2.0 => 2.0 + x * (-4.0 + x * (2.5 - 0.5 * x)),
            Self::Lanczos if x < 3.0 => sinc(x) * sinc(x / 3.0),
            _ => 0.0,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Precision {
    Pillow,
    Torch,
}
struct Axis {
    taps: Vec<(usize, Vec<i32>)>,
    shift: u32,
}
impl Axis {
    fn new(src: usize, dst: usize, filter: Filter, precision: Precision) -> Self {
        let scale = src as f64 / dst as f64;
        let stretch = scale.max(1.0);
        let reach = stretch
            * match filter {
                Filter::Bilinear => 1.,
                Filter::Bicubic => 2.,
                Filter::Lanczos => 3.,
            };
        let mut peak = 0f64;
        let mut weights = Vec::with_capacity(dst);
        for i in 0..dst {
            let center = (i as f64 + 0.5) * scale;
            let first = (center - reach + 0.5) as usize;
            let end = ((center + reach + 0.5) as usize).min(src);
            let mut row: Vec<_> = (first..end)
                .map(|j| filter.kernel((j as f64 - center + 0.5) * (1.0 / stretch)))
                .collect();
            let total: f64 = row.iter().sum();
            for w in &mut row {
                *w /= total;
                peak = peak.max(*w)
            }
            weights.push((first, row));
        }
        // CPU tensor resampling chooses one precision per axis to fit
        // its largest coefficient into a signed 16-bit lane.
        let shift = match precision {
            Precision::Pillow => 22,
            Precision::Torch => (0..=22)
                .rev()
                .find(|s| (peak * f64::from(1 << s)).round() < 32768.)
                .expect("normalized filter fits i16"),
        };
        let taps = weights
            .into_iter()
            .map(|(x, row)| {
                let q: Vec<_> = row
                    .into_iter()
                    .map(|w| (w * f64::from(1 << shift)).round() as i32)
                    .collect();
                let most: i64 = q.iter().map(|&q| i64::from(q).abs() * 255).sum();
                assert!(most + (1 << (shift - 1)) <= i64::from(i32::MAX), "a sum that 32 bits do not hold");
                (x, q)
            })
            .collect();
        Self { taps, shift }
    }

    /// Lines of `stride` bytes in, lines of `stride` bytes out. A tap goes over a whole line, so the processor works on many bytes at once; the sums fit, as `new` has seen.
    fn apply(&self, lines: &[u8], stride: usize) -> Vec<u8> {
        let (mut out, mut sums) = (vec![0; stride * self.taps.len()], vec![0i32; stride]);
        for ((start, coeff), out) in self.taps.iter().zip(out.chunks_exact_mut(stride)) {
            sums.fill(1 << (self.shift - 1));
            for (line, &q) in lines[start * stride..].chunks_exact(stride).zip(coeff) {
                for (sum, &x) in sums.iter_mut().zip(line) {
                    *sum = sum.wrapping_add(q.wrapping_mul(i32::from(x)))
                }
            }
            for (out, sum) in out.iter_mut().zip(&sums) {
                *out = (sum >> self.shift).clamp(0, 255) as u8
            }
        }
        out
    }
}

/// Its columns as lines, sixteen lines at a time so that what is written stays near.
fn turned(rgb: &[u8], width: usize) -> Vec<u8> {
    let pixels = rgb.as_chunks::<3>().0;
    let height = pixels.len() / width;
    let mut out = vec![[0; 3]; pixels.len()];
    for (block, lines) in pixels.chunks(16 * width).enumerate() {
        for (y, line) in lines.chunks_exact(width).enumerate() {
            for (pixel, column) in line.iter().zip(out.chunks_exact_mut(height)) {
                column[16 * block + y] = *pixel
            }
        }
    }
    out.into_flattened()
}

pub(crate) fn resize(
    pic: &Picture,
    width: usize,
    height: usize,
    filter: Filter,
    precision: Precision,
) -> Result<Picture, Wrong> {
    let limits = Limits {
        max_side: 1 << 20,
        max_pixels: 1 << 26,
        ..Limits::default()
    };
    limits.check(width, height)?;
    // Pillow 13 changes pass order when the height reduction exceeds
    // twice the width reduction. The intermediate is already rounded.
    if matches!(precision, Precision::Pillow)
        && width != pic.width
        && pic.height.saturating_sub(height) > 2 * pic.width.saturating_sub(width)
    {
        let first = resize(pic, pic.width, height, filter, precision)?;
        return resize(&first, width, height, filter, precision);
    }
    let mut rgb = None;
    if width != pic.width {
        limits.check(width, pic.height)?;
        let columns = Axis::new(pic.width, width, filter, precision).apply(&turned(pic.rgb(), pic.width), 3 * pic.height);
        rgb = Some(turned(&columns, pic.height));
    }
    if height != pic.height {
        let lines = rgb.as_deref().unwrap_or(pic.rgb());
        rgb = Some(Axis::new(pic.height, height, filter, precision).apply(lines, 3 * width));
    }
    Ok(Picture { width, height, rgb: rgb.unwrap_or_else(|| pic.rgb().to_vec()) })
}

/// Pillow RGB8, antialiased, rounded after each axis.
pub fn scale(pic: &Picture, width: usize, height: usize, filter: Filter) -> Result<Picture, Wrong> {
    resize(pic, width, height, filter, Precision::Pillow)
}
