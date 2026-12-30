// SPDX-License-Identifier: Apache-2.0
//! Where a card keeps its quarters of the experts: so many places for each
//! layer, and on a board that reads in groups room for all that one layer
//! can miss. There a group's missing quarters come once for all its pieces.

use super::DIRECTORY;
use model::{On, Plan, Spot};
use pack::deepseek::QUARTER;
use std::ops::Range;

/// kernels/experts/bank.cuh, Table.
const TABLE: u64 = 8460 * 4;
const QUARTERS: u64 = 384;
const UNIT: u64 = QUARTER as u64;
/// A layer gets its places in bands of so many.
const BAND: u64 = 16;
/// Groups are read through these layers. The rest sees a prompt's end alone.
const GROUPED: Range<usize> = 0..20;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bank {
    pub table: Spot,
    pub pool: Spot,
    pub width: u64,
}

impl Bank {
    /// `bytes` are for the places of so many layers, their directories and this. A layer misses at most what it has no place for, so
    /// a smaller bank asks for more places in every grouped layer. This is the smallest for which none of them needs more than the
    /// layers have on average.
    pub fn reserve(at: u64, bytes: u64, layers: u64) -> Self {
        let free = bytes.saturating_sub(layers * DIRECTORY + TABLE.next_multiple_of(256)) / UNIT;
        // layers * (384 - width) + width places fit.
        let width = (QUARTERS * layers).saturating_sub(free).div_ceil(layers - 1).clamp(1, QUARTERS - 1);
        let table = Spot { on: On::Here, at, bytes: TABLE };
        Self { table, pool: Spot { at: table.end().next_multiple_of(256), bytes: width * UNIT, ..table }, width }
    }

    pub fn end(self) -> u64 {
        self.pool.end()
    }

    pub fn begin(self, plan: &mut Plan) {
        // No tag: empty. What is on its way outlives the rounds that the desk admits between two pieces.
        plan.fixed.push((self.table, vec![0; self.table.bytes as usize]));
        plan.kept.extend([self.table, self.pool]);
    }
}

/// Give each layer its first places, then buy bands in order of the distinct misses that each saved on the public c1 fit turns.
/// `None`: with this bank there are too few places.
pub(crate) fn places(bank: Option<Bank>, layers: Range<usize>, total: u64) -> Option<[u64; 40]> {
    const BANDS: &[u8; 40 * 23] = include_bytes!("../bands.bin");
    let mut places = [0; 40];
    let count = layers.len() as u64;
    if bank.is_none() && total < BAND * count {
        for (n, layer) in layers.enumerate() {
            places[layer] = total / count + u64::from((n as u64) < total % count);
        }
        return Some(places);
    }
    for layer in layers.clone() {
        let least = bank.filter(|_| GROUPED.contains(&layer)).map_or(BAND, |bank| QUARTERS - bank.width);
        places[layer] = least;
    }
    let mut left = total.checked_sub(places.iter().sum())?;
    let mut wanted = [BAND; 40];
    for i in BANDS.iter().map(|&id| usize::from(id)).filter(|i| layers.contains(i)) {
        wanted[i] += BAND;
        let more = wanted[i].saturating_sub(places[i]).min(left);
        places[i] += more;
        left -= more;
    }
    assert_eq!(left, 0, "more places than experts");
    Some(places)
}
