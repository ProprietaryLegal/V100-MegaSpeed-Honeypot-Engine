// SPDX-License-Identifier: Apache-2.0
use super::{bits::Header, pixels::Plane};

pub(super) struct Filter {
    level: i32,
    inside: bool,
}

impl Filter {
    pub(super) fn new(level: i32, inside: bool) -> Self {
        Self { level, inside }
    }

    pub(super) fn apply(&self, planes: &mut [Plane; 3], mx: usize, my: usize, h: &Header) {
        if self.level == 0 {
            return;
        }
        let inner = match h.sharp {
            0 => self.level,
            s => (self.level >> (1 + i32::from(s > 4))).min(9 - s).max(1),
        };
        let threshold = match self.level {
            40.. => 2,
            15.. => 1,
            _ => 0,
        };
        let edge = Edge {
            limit: 2 * self.level + inner,
            inner,
            threshold,
            simple: h.simple,
        };
        for (i, plane) in planes.iter_mut().enumerate() {
            if h.simple && i != 0 {
                break;
            }
            let size = if i == 0 { 16 } else { 8 };
            let w = plane.stride;
            let base = (my * w + mx) * size;
            // Finish vertical edges before changing the same pixels across
            // horizontal edges.
            for (start, along, across) in [(mx, w, 1), (my, 1, w)] {
                if start > 0 {
                    for n in 0..size {
                        edge.smooth(&mut plane.pixels, base + n * along, across, true);
                    }
                }
                if self.inside {
                    for k in (4..size).step_by(4) {
                        for n in 0..size {
                            edge.smooth(
                                &mut plane.pixels,
                                base + k * across + n * along,
                                across,
                                false,
                            );
                        }
                    }
                }
            }
        }
    }
}

struct Edge {
    limit: i32,
    inner: i32,
    threshold: i32,
    simple: bool,
}

impl Edge {
    fn smooth(&self, pixels: &mut [u8], index: usize, step: usize, outer: bool) {
        let left = |i: usize| index - step * (1 + i);
        let right = |i: usize| index + step * i;
        let l = |i| pixels[left(i)] as i32;
        let r = |i| pixels[right(i)] as i32;
        let gap = r(0) - l(0);
        let side = l(1) - r(1);
        if 2 * gap.abs() + side.abs() / 2 > self.limit + if outer { 4 } else { 0 } {
            return;
        }
        if !self.simple
            && (0..3).any(|i| {
                (l(i) - l(i + 1)).abs() > self.inner || (r(i) - r(i + 1)).abs() > self.inner
            })
        {
            return;
        }
        let steep = self.simple
            || (l(0) - l(1)).abs() > self.threshold
            || (r(0) - r(1)).abs() > self.threshold;
        let mut pair = |i: usize, add: i32, sub: i32| {
            pixels[left(i)] = (pixels[left(i)] as i32 + add).clamp(0, 255) as u8;
            pixels[right(i)] = (pixels[right(i)] as i32 - sub).clamp(0, 255) as u8;
        };
        let signed = |v: i32| v.clamp(-128, 127);
        let weight = signed(3 * gap + if outer || steep { signed(side) } else { 0 });
        if !steep && outer {
            for (i, scale) in [27, 18, 9].into_iter().enumerate() {
                let change = (weight * scale + 63) >> 7;
                pair(i, change, change);
            }
        } else {
            let change = signed(weight + 4) >> 3;
            pair(0, signed(weight + 3) >> 3, change);
            if !steep {
                let mild = (change + 1) >> 1;
                pair(1, mild, mild);
            }
        }
    }
}
