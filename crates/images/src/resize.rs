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
                let q = row
                    .into_iter()
                    .map(|w| (w * f64::from(1 << shift)).round() as i32)
                    .collect();
                (x, q)
            })
            .collect();
        Self { taps, shift }
    }

    fn apply(&self, line: &[u8], step: usize, i: usize, out: &mut [u8]) {
        let (start, coeff) = &self.taps[i];
        let mut sums = [1 << (self.shift - 1); 3];
        for (j, &q) in coeff.iter().enumerate() {
            let p = (start + j) * step;
            for k in 0..3 {
                sums[k] += q * i32::from(line[p + k])
            }
        }
        for k in 0..3 {
            out[k] = (sums[k] >> self.shift).clamp(0, 255) as u8
        }
    }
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
    let mut intermediate = vec![];
    let stride = 3 * width;
    let pixels = if width == pic.width {
        pic.rgb()
    } else {
        limits.check(width, pic.height)?;
        let x = Axis::new(pic.width, width, filter, precision);
        intermediate.resize(stride * pic.height, 0);
        for (src, dst) in pic
            .rgb
            .chunks_exact(3 * pic.width)
            .zip(intermediate.chunks_exact_mut(stride))
        {
            for (i, rgb) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                x.apply(src, 3, i, rgb)
            }
        }
        intermediate.as_slice()
    };
    if pic.height == height {
        return Ok(if width == pic.width {
            pic.clone()
        } else {
            Picture {
                width,
                height,
                rgb: intermediate,
            }
        });
    }
    let y = Axis::new(pic.height, height, filter, precision);
    let mut rgb = vec![0; stride * height];
    for (i, row) in rgb.chunks_exact_mut(stride).enumerate() {
        for (j, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            y.apply(&pixels[3 * j..], stride, i, px)
        }
    }
    Ok(Picture { width, height, rgb })
}

/// Pillow RGB8, antialiased, rounded after each axis.
pub fn scale(pic: &Picture, width: usize, height: usize, filter: Filter) -> Result<Picture, Wrong> {
    resize(pic, width, height, filter, Precision::Pillow)
}
