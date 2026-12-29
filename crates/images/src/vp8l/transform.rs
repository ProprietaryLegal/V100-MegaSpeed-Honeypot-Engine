// SPDX-License-Identifier: Apache-2.0
//! RFC 9649 §3.5. Subimages contain residuals directly. Only the top
//! image can declare transforms, and a palette changes its coded width.
use super::{Bits, Blocks, Level, Pixel, Wrong, gradient, unpack};

enum Transform {
    Predictor(Blocks),
    Color(Blocks),
    Green,
    Palette {
        colors: Vec<Pixel>,
        width: usize,
        bundle: usize,
    },
}

pub(super) fn restore(
    bits: &mut Bits<'_>,
    mut width: usize,
    height: usize,
) -> Result<Vec<Pixel>, Wrong> {
    let mut transforms = Vec::new();
    let mut seen = [false; 4];
    while bits.take(1)? == 1 {
        let tag = bits.take(2)?;
        if seen[tag] {
            return Err(Wrong("duplicate VP8L transform"));
        }
        seen[tag] = true;
        transforms.push(match tag {
            0 => {
                let modes = Blocks::parse(bits, width, height)?;
                if modes.values.iter().any(|p| p[1] > 13) {
                    return Err(Wrong("unknown VP8L predictor"));
                }
                Transform::Predictor(modes)
            }
            1 => Transform::Color(Blocks::parse(bits, width, height)?),
            2 => Transform::Green,
            _ => {
                let count = bits.take(8)? + 1;
                let mut colors = unpack(bits, count, 1, Level::Subimage)?;
                for i in 1..count {
                    colors[i] = add(colors[i], colors[i - 1]);
                }
                // The format assigns transparent black to out-of-range indices.
                colors.resize(256, [0; 4]);
                let bundle = match count {
                    1..=2 => 8,
                    3..=4 => 4,
                    5..=16 => 2,
                    _ => 1,
                };
                let palette = Transform::Palette {
                    colors,
                    width,
                    bundle,
                };
                width = width.div_ceil(bundle);
                palette
            }
        });
    }
    let mut pixels = unpack(bits, width, height, Level::Main)?;
    for transform in transforms.into_iter().rev() {
        match transform {
            Transform::Predictor(modes) => predict(&mut pixels, width, &modes),
            Transform::Color(coefficients) => {
                for (i, [blue, green, red, _]) in pixels.iter_mut().enumerate() {
                    let [gr, gb, rb, _] = coefficients.at(i % width, i / width);
                    *red = red.wrapping_add(delta(gr, *green));
                    *blue = blue
                        .wrapping_add(delta(gb, *green))
                        .wrapping_add(delta(rb, *red));
                }
            }
            Transform::Green => {
                for [b, g, r, _] in &mut pixels {
                    *b = b.wrapping_add(*g);
                    *r = r.wrapping_add(*g);
                }
            }
            Transform::Palette {
                colors,
                width: full,
                bundle,
            } => {
                // Expand backwards in place, including partial bundles at row ends.
                let size = 8 / bundle;
                let mask = (1usize << size) - 1;
                pixels.resize(full * height, [0; 4]);
                for y in (0..height).rev() {
                    for x in (0..full).rev() {
                        let byte = pixels[width * y + x / bundle][1];
                        let shift = (x % bundle) * size;
                        pixels[full * y + x] = colors[usize::from(byte >> shift) & mask];
                    }
                }
                width = full;
            }
        }
    }
    Ok(pixels)
}

fn delta(coefficient: u8, value: u8) -> u8 {
    ((i16::from(coefficient as i8) * i16::from(value as i8)) >> 5) as u8
}

fn add(a: Pixel, b: Pixel) -> Pixel {
    std::array::from_fn(|i| a[i].wrapping_add(b[i]))
}

fn mean(a: Pixel, b: Pixel) -> Pixel {
    std::array::from_fn(|i| (a[i] & b[i]) + ((a[i] ^ b[i]) >> 1))
}

fn difference(a: Pixel, b: Pixel) -> u16 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| u16::from(x.abs_diff(y)))
        .sum()
}

const BLACK: Pixel = [0, 0, 0, 255];

fn predict(pixels: &mut [Pixel], width: usize, modes: &Blocks) {
    pixels[0] = add(pixels[0], BLACK);
    for x in 1..width {
        pixels[x] = add(pixels[x], pixels[x - 1]);
    }
    for y in 1..pixels.len() / width {
        let first = y * width;
        pixels[first] = add(pixels[first], pixels[first - width]);
        for x in 1..width {
            let i = first + x;
            let left = pixels[i - 1];
            let top = pixels[i - width];
            let corner = pixels[i - width - 1];
            // At the right edge this is the first pixel of the current row.
            let right = pixels[i - width + 1];
            let guess = match modes.at(x, y)[1] {
                0 => BLACK,
                1 => left,
                2 => top,
                3 => right,
                4 => corner,
                5 => mean(mean(left, right), top),
                6 => mean(left, corner),
                7 => mean(left, top),
                8 => mean(corner, top),
                9 => mean(top, right),
                10 => mean(mean(left, corner), mean(top, right)),
                11 => {
                    if difference(top, corner) < difference(left, corner) {
                        left
                    } else {
                        top
                    }
                }
                12 => std::array::from_fn(|c| gradient(left[c], top[c], corner[c])),
                _ => {
                    let center = mean(left, top);
                    std::array::from_fn(|c| {
                        let v = i16::from(center[c]);
                        (v + (v - i16::from(corner[c])) / 2).clamp(0, 255) as u8
                    })
                }
            };
            pixels[i] = add(guess, pixels[i]);
        }
    }
}
