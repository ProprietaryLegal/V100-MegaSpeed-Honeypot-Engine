// SPDX-License-Identifier: Apache-2.0
use super::bits::Mode;

// The two transforms share the column pass, transposition and rounding
// points. The Walsh transform supplies DC to the sixteen luma blocks.
pub(super) fn inverse(mut block: [i32; 16], walsh: bool) -> [i32; 16] {
    for pass in 0..2 {
        let mut out = [0; 16];
        for i in 0..4 {
            let [a, b, c, d] = [block[i], block[i + 4], block[i + 8], block[i + 12]];
            let [s, t, u, v] = if walsh {
                [a + d, a - d, b - c, b + c]
            } else {
                let sin = |v: i32| (v * 35468) >> 16;
                let cos = |v: i32| v + ((v * 20091) >> 16);
                [a + c, a - c, sin(b) - cos(d), cos(b) + sin(d)]
            };
            let points = if walsh {
                [s + v, t + u, s - v, t - u]
            } else {
                [s + v, t + u, t - u, s - v]
            };
            for (k, v) in points.into_iter().enumerate() {
                out[4 * i + k] = if pass == 0 {
                    v as i16 as i32
                } else {
                    (v + if walsh { 3 } else { 4 }) >> 3
                };
            }
        }
        block = out;
    }
    block
}

fn clip(n: i32) -> u8 {
    n.clamp(0, 255) as u8
}

pub(super) struct Plane {
    pub stride: usize,
    pub pixels: Vec<u8>,
}

impl Plane {
    pub(super) fn new(stride: usize, height: usize) -> Self {
        Self {
            stride,
            pixels: vec![0; stride * height],
        }
    }

    fn sample(&self, x: usize, y: usize) -> i32 {
        self.pixels[y * self.stride + x] as i32
    }

    fn corner(&self, x: usize, y: usize) -> i32 {
        if y == 0 {
            127
        } else if x == 0 {
            129
        } else {
            self.sample(x - 1, y - 1)
        }
    }

    pub(super) fn whole(&mut self, x: usize, y: usize, size: usize, mode: Mode) {
        let corner = self.corner(x, y);
        let mut top = [127; 16];
        let mut left = [129; 16];
        let mut sum = 0;
        for i in 0..size {
            if x != 0 {
                left[i] = self.sample(x - 1, y + i);
                sum += left[i];
            }
            if y != 0 {
                top[i] = self.sample(x + i, y - 1);
                sum += top[i];
            }
        }
        let count = size as i32 * (i32::from(x != 0) + i32::from(y != 0));
        let dc = if count == 0 {
            128
        } else {
            (sum + count / 2) / count
        };
        for (j, &l) in left[..size].iter().enumerate() {
            for (i, &t) in top[..size].iter().enumerate() {
                self.pixels[(y + j) * self.stride + x + i] = clip(match mode {
                    Mode::Vertical => t,
                    Mode::Horizontal => l,
                    Mode::Gradient => t + l - corner,
                    _ => dc,
                });
            }
        }
    }

    pub(super) fn small(&mut self, x: usize, y: usize, mode: Mode) {
        // A signed distance measured around the top-left corner. Extend
        // both ends by one pixel for the three-point interpolation.
        let mut edge = [127; 15];
        edge[5] = self.corner(x, y);
        for i in 0..4 {
            edge[4 - i] = if x == 0 {
                129
            } else {
                self.sample(x - 1, y + i)
            };
        }
        for i in 0..8 {
            // The unseen right neighbours use the row above the macroblock.
            let row = if (x % 16) + i >= 16 { y / 16 * 16 } else { y };
            if row > 0 {
                edge[6 + i] = self.sample((x + i).min(self.stride - 1), row - 1);
            }
        }
        edge[0] = edge[1];
        edge[14] = edge[13];
        let at = |k: i32| edge[(5 + k) as usize];
        let mid = |k: i32| (at(k) + at(k + 1) + 1) >> 1;
        let smooth = |k: i32| (at(k - 1) + 2 * at(k) + at(k + 1) + 2) >> 2;
        let flat = (edge[1..5].iter().sum::<i32>() + edge[6..10].iter().sum::<i32>() + 4) >> 3;
        use Mode::*;
        for j in 0..4i32 {
            for i in 0..4i32 {
                let predicted = match mode {
                    Flat => flat,
                    Gradient => at(i + 1) + at(-j - 1) - at(0),
                    Vertical => smooth(i + 1),
                    Horizontal => smooth(-j - 1),
                    DownLeft => smooth(2 + i + j),
                    DownRight => smooth(i - j),
                    VerticalRight => match 2 * i - j {
                        k if k < 0 => smooth(k + 1),
                        k if k % 2 == 0 => mid(k / 2),
                        k => smooth((k + 1) / 2),
                    },
                    HorizontalDown => match 2 * j - i {
                        k if k < 0 => smooth(-k - 1),
                        k if k % 2 == 0 => mid(-k / 2 - 1),
                        k => smooth(-(k + 1) / 2),
                    },
                    VerticalLeft => match 2 * i + j {
                        k if k >= 8 => smooth(k - 2),
                        k if k % 2 == 0 => mid(k / 2 + 1),
                        k => smooth(k / 2 + 2),
                    },
                    HorizontalUp => match 2 * j + i {
                        k if k >= 6 => at(-4),
                        k if k % 2 == 0 => mid(-k / 2 - 2),
                        k => smooth(-k / 2 - 2),
                    },
                };
                self.pixels[(y + j as usize) * self.stride + x + i as usize] = clip(predicted);
            }
        }
    }

    pub(super) fn add(&mut self, x: usize, y: usize, block: [i32; 16]) {
        for (i, value) in inverse(block, false).into_iter().enumerate() {
            let offset = (y + i / 4) * self.stride + x + i % 4;
            self.pixels[offset] = clip(self.pixels[offset] as i32 + value);
        }
    }

    fn interpolate(&self, x: usize, y: usize, width: usize, height: usize) -> i32 {
        // Chroma samples lie at the centres of 2x2 squares. Interpolate
        // the two axes together so that only the final result is rounded.
        let near = |a: usize, size: usize| {
            if a & 1 == 0 {
                (a / 2).saturating_sub(1)
            } else {
                (a / 2 + 1).min((size - 1) / 2)
            }
        };
        let (xx, yy) = (near(x, width), near(y, height));
        let (x, y) = (x / 2, y / 2);
        (9 * self.sample(x, y)
            + 3 * (self.sample(x, yy) + self.sample(xx, y))
            + self.sample(xx, yy)
            + 8)
            >> 4
    }
}

pub(super) fn rgb([luma, u, v]: [Plane; 3], width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            // BT.601 limited range. Keep six fractional bits per product
            // and include the rounding bias in the translation.
            let y0 = (luma.sample(x, y) * 19077) >> 8;
            let cb = u.interpolate(x, y, width, height);
            let cr = v.interpolate(x, y, width, height);
            out.extend_from_slice(&[
                clip((y0 + ((cr * 26149) >> 8) - 14234) >> 6),
                clip((y0 - ((cb * 6419) >> 8) - ((cr * 13320) >> 8) + 8708) >> 6),
                clip((y0 + ((cb * 33050) >> 8) - 17685) >> 6),
            ]);
        }
    }
    out
}
