// SPDX-License-Identifier: Apache-2.0
//! When few rows are multiplied, the width of a matrix is summed in pieces, so that all of the card has work (kernels/multiply/doors.def). What the pieces give
//! meets in the card's memory.

use doors::{Spot, multiply::Plain};
use model::Lay;

/// Where they meet. One place for every multiply of a round: they run one after the other.
#[derive(Clone, Copy, Debug)]
pub struct Pieces {
    sums: Spot,
    /// Zero at the start and after every multiply.
    pub met: Spot,
}

impl Pieces {
    /// `matrices`: rows, columns and number of pieces of whatever will be multiplied. Several outputs of one multiply count together.
    pub fn new(lay: &mut Lay, matrices: &[(i32, i32, i32)]) -> Self {
        let more = || matrices.iter().filter(|(_, _, parts)| *parts > 1);
        let size = |bytes: Option<u64>| bytes.expect("the plan's numbers give the pieces no size");
        Pieces {
            sums: lay.take(more().map(|&(rows, columns, parts)| size(Plain::sums_bytes(columns, parts, rows))).max().unwrap_or(0)),
            met: lay.take(more().map(|&(rows, columns, _)| size(Plain::met_bytes(rows, columns))).max().unwrap_or(0)),
        }
    }

    /// `sums` and `met` of a door that is told `parts`.
    pub fn places(&self, parts: i32) -> (Option<Spot>, Option<Spot>) {
        if parts > 1 { (Some(self.sums), Some(self.met)) } else { (None, None) }
    }

    /// The number of pieces that is fastest on a V100. Eight warps, each with 64 columns of a piece, keep one of its 80 processors busy: so many pieces that every
    /// processor has such a block, and no few of them a second one. A block takes as long as its piece has values, and about 128 values longer to begin; every sum
    /// goes through the card's memory once more.
    pub fn best(width: i32, columns: i32) -> i32 {
        let (values, blocks) = (width as u32 / 64, (columns as u32).div_ceil(512));
        let long = |parts: &u32| 6 * (blocks * parts).div_ceil(80) * (values.div_ceil(*parts) + 2) + blocks * parts;
        (1..=values.min(64)).min_by_key(long).expect("a width of 64 values or more") as i32
    }

    /// The same for a matrix whose columns several cards share, when it is multiplied in the program of an exchange (kernels/links/next.cuh). There the pieces meet
    /// in a block of eight warps: 1, 2, 4 or 8. `units`: so many warps the columns are for, 32 of them each, or 32 of the gate and as many of up. The most pieces
    /// with which no processor has more than two blocks, for then all of them are at work from the start.
    pub fn in_a_block(units: i32) -> i32 {
        [8, 4, 2].into_iter().find(|parts| units * parts <= 80 * 2 * 8).unwrap_or(1)
    }
}

#[test]
fn the_fastest() {
    // MEASURED on a V100, 2026-12-28, at 1 to 64 rows: no other number is more than 3 % faster. First what a round of Muse multiplies, then its drafter's.
    for (width, columns, parts) in [(6656, 8704, 4), (4096, 6656, 5), (6656, 39936, 1), (19968, 6656, 6), (6656, 1024, 15), (6656, 4096, 8), (6656, 19968, 2)] {
        assert_eq!(Pieces::best(width, columns), parts, "{width} by {columns}");
    }
    assert_eq!(Pieces::best(6656, 202240), 1);
}
