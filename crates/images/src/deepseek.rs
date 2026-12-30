// SPDX-License-Identifier: Apache-2.0
//! DeepSeek V4.1's still pictures: patches of 14 pixels a side, three by three of them a cell. Sizes, scaling and the grey border are those of the maker's
//! image_processor.py with Pillow, to the byte (tests/deepseek.py).
use crate::{Filter, Picture, Wrong, resize::scale};

/// A patch's pixels a side.
pub const PATCH: usize = 14;
/// A cell's patches a side.
pub const CELL: usize = 3;
/// A picture with fewer pixels is made larger, to 544 x 544 in all.
const FEWEST_PIXELS: usize = 295_936;
/// The most rows of a prompt that a picture takes, with its start, its end and a new line behind each line of cells.
pub const MOST_ROWS: usize = 1024;
const GREY: u8 = 127;

/// A picture's lines and columns of patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Grid {
    pub lines: usize,
    pub columns: usize,
}

impl Grid {
    /// Lines and columns of cells. A cell at the right or lower edge may lack patches.
    pub fn cells(self) -> (usize, usize) {
        (self.lines.div_ceil(CELL), self.columns.div_ceil(CELL))
    }

    /// So many rows of a prompt it takes.
    pub fn rows(self) -> usize {
        let (lines, columns) = self.cells();
        lines * (columns + 1) + 2
    }
}

/// The patches of a picture of this size. The order of every rounding is the maker's.
pub fn grid(width: usize, height: usize) -> Grid {
    assert!(width > 0 && height > 0, "a picture without pixels");
    let (mut width, mut height) = (width, height);
    if width * height < FEWEST_PIXELS {
        let ratio = (FEWEST_PIXELS as f64 / (width * height) as f64).powf(0.5);
        (width, height) = ((width as f64 * ratio) as usize, (height as f64 * ratio) as usize);
    }
    let whole = Grid { lines: height.div_ceil(PATCH), columns: width.div_ceil(PATCH) };
    if whole.rows() <= MOST_ROWS {
        return whole;
    }
    let (width, height) = (width as f64, height as f64);
    let ratio = height / width;
    let columns = ((MOST_ROWS - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
    let lines = columns * ratio;
    let smaller = if columns < 1.0 {
        Grid { lines: (MOST_ROWS - 2) / 2 * CELL, columns: CELL }
    } else if lines < 1.0 {
        Grid { lines: CELL, columns: (MOST_ROWS - 3) * CELL }
    } else {
        let side = (PATCH * CELL) as f64;
        let shrink = (columns.floor() * side / width).min(lines.floor() * side / height);
        let patches = |pixels: f64| (pixels * shrink / PATCH as f64).floor() as usize;
        Grid { lines: patches(height), columns: patches(width) }
    };
    assert!((1..=MOST_ROWS).contains(&smaller.rows()), "{smaller:?} of a picture of {width} by {height}");
    smaller
}

/// The patches in reading order: of each all its red values line by line, then the green ones, then the blue ones.
pub fn prepare(picture: &Picture) -> Result<(Grid, Vec<[u8; 3 * PATCH * PATCH]>), Wrong> {
    let grid = grid(picture.width(), picture.height());
    let (width, height) = (grid.columns * PATCH, grid.lines * PATCH);
    let ratio = |w: usize, h: usize| w as f64 / h as f64;
    let (have, want) = (ratio(picture.width(), picture.height()), ratio(width, height));
    // The picture keeps its shape; what is left of the grid on two sides is grey.
    let (wide, high) = if have > want {
        (width, (ratio(picture.height(), picture.width()) * width as f64).round_ties_even() as usize)
    } else if have < want {
        ((have * height as f64).round_ties_even() as usize, height)
    } else {
        (width, height)
    };
    let scaled = scale(picture, wide, high, Filter::Bicubic)?;
    let middle = |all: usize, part: usize| ((all - part) as f64 * 0.5).round_ties_even() as usize;
    let (left, top) = (middle(width, wide), middle(height, high));
    let mut patches = vec![[GREY; 3 * PATCH * PATCH]; grid.lines * grid.columns];
    for (y, line) in scaled.rgb().chunks_exact(3 * wide).enumerate() {
        let y = top + y;
        for (x, pixel) in line.as_chunks::<3>().0.iter().enumerate() {
            let x = left + x;
            let patch = &mut patches[y / PATCH * grid.columns + x / PATCH];
            for (colour, &value) in pixel.iter().enumerate() {
                patch[(colour * PATCH + y % PATCH) * PATCH + x % PATCH] = value;
            }
        }
    }
    Ok((grid, patches))
}

#[cfg(test)]
mod tests {
    use super::*;

    // From the maker's plan_image_grid, printed by tests/deepseek.py: width, height, lines and columns of patches.
    const SIZES: [[usize; 4]; 14] = [
        [1, 1, 39, 39],
        [41, 43, 40, 38],
        [544, 544, 39, 39],
        [543, 545, 39, 39],
        [640, 480, 35, 46],
        [1920, 1080, 69, 122],
        [1080, 1920, 122, 69],
        [4000, 3000, 81, 108],
        [5000, 5000, 93, 93],
        [10_000, 20, 2, 869],
        [20, 10_000, 869, 2],
        [30_000, 1, 3, 3063],
        [1, 30_000, 1533, 3],
        [2550, 3300, 104, 81],
    ];

    #[test]
    fn a_picture_has_the_makers_patches() {
        for [width, height, lines, columns] in SIZES {
            assert_eq!(grid(width, height), Grid { lines, columns }, "{width} by {height}");
        }
    }

    #[test]
    fn a_strip_lies_in_the_middle_of_grey() {
        let strip = Picture::new(100, 1, vec![255; 300]).unwrap();
        let (grid, patches) = prepare(&strip).unwrap();
        assert_eq!(grid, Grid { lines: 4, columns: 389 });
        let line = |y: usize| patches[y / PATCH * grid.columns][(y % PATCH) * PATCH];
        let white: Vec<_> = (0..grid.lines * PATCH).filter(|&y| line(y) == 255).collect();
        // 389 x 14 pixels wide, a hundredth of it high: 54, and one line of grey above and below
        assert_eq!((white.len(), white[0], *white.last().unwrap()), (54, 1, 54));
        assert!((0..56).filter(|y| !white.contains(y)).all(|y| line(y) == GREY));
    }
}
