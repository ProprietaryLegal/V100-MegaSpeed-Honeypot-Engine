// SPDX-License-Identifier: Apache-2.0
//! Pure geometry. All indices in a batch count from the first picture's first patch.
use super::{CELLS, Grid};

#[derive(Default)]
pub(super) struct Geometry {
    pub index: Vec<i32>,
    pub share: Vec<f32>,
    pub angles: Vec<f32>,
    pub shuffle: Vec<i32>,
    pub windows: Vec<i32>,
    pub pictures: Vec<i32>,
}

fn tiles(out: &mut Vec<i32>, first: usize, end: usize) {
    for query in (first..end).step_by(64) {
        out.extend([query as i32, first as i32, end as i32]);
    }
}

// Half-pixel centers, without border replication. A clamped address of an
// out-of-range sample must still be in the table, even though its weight is zero.
fn taps(i: usize, size: usize) -> [(i32, f32); 2] {
    let x = (i as f32 + 0.5) * 32.0 / size as f32 - 0.5;
    let lo = x.floor();
    let fraction = x - lo;
    [0, 1].map(|d| {
        let k = lo as i32 + d;
        let w = if (0..32).contains(&k) { 1.0 - (fraction - d as f32).abs() } else { 0.0 };
        (k.clamp(0, 31), w)
    })
}

impl Geometry {
    pub fn append(&mut self, grid: Grid) {
        let (height, width) = (grid.height * 2, grid.width * 2);
        let first = self.shuffle.len();
        let end = first + height * width;
        debug_assert!(end <= 4 * CELLS);
        self.shuffle.resize(end, -1);
        tiles(&mut self.pictures, first, end);
        let inv: [f32; 24] = std::array::from_fn(|j| 1.0 / 10000f32.powf(j as f32 / 24.0));
        let mut patch = first;
        for top in (0..height).step_by(32) {
            for left in (0..width).step_by(32) {
                let begin = patch;
                for y in top..height.min(top + 32) {
                    for x in left..width.min(left + 32) {
                        let cell = (y / 2) * grid.width + x / 2;
                        self.shuffle[first + 4 * cell + 2 * (y % 2) + x % 2] = patch as i32;
                        // Meta swaps the grid dimensions before decoding the flat
                        // position. Merely swapping y and x changes nonsquare inputs.
                        let i = y * width + x;
                        let columns = taps(i % height, height);
                        for (r, a) in taps(i / height, width) {
                            for (c, b) in columns {
                                self.index.push(r * 32 + c);
                                self.share.push(a * b);
                            }
                        }
                        let mut row = [0f32; 96];
                        for (axis, position) in [x + 1, y + 1].into_iter().enumerate() {
                            for (j, freq) in inv.iter().enumerate() {
                                let (s, c) = (position as f32 * freq).sin_cos();
                                row[axis * 24 + j] = c;
                                row[48 + axis * 24 + j] = s;
                            }
                        }
                        self.angles.extend(row);
                        patch += 1;
                    }
                }
                tiles(&mut self.windows, begin, patch);
            }
        }
    }
}
