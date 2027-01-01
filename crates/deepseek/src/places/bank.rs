// SPDX-License-Identifier: Apache-2.0
//! Where a card keeps its quarters of the experts: so many places for each
//! layer, and on a board that reads in groups room for all that one layer
//! can miss. There a group's missing quarters come once for all its pieces.

use super::Pool;
use model::{On, Plan, Spot};
use pack::deepseek::words::QUARTER;
use std::ops::Range;

/// kernels/experts/bank.cuh, Table and Arrivals.
const TABLE: u64 = 2312 * 4;
const ARRIVALS: u64 = 770 * 4;
/// A list for each piece that is about to be read, and one for what is still missing after the last routing.
const LISTS: u64 = 10;
/// The next layer's experts are chosen while this one's are still in use.
const LAYERS: u64 = 2;
const HEAD: u64 = (LAYERS * (TABLE + LISTS * ARRIVALS)).next_multiple_of(256);
const QUARTERS: u64 = 384;
const UNIT: u64 = QUARTER as u64;
/// A layer gets its places in bands of so many.
const BAND: u64 = 16;
/// Groups are read through these layers. The rest sees a prompt's end alone.
const GROUPED: Range<usize> = 0..20;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Bank {
    /// Tables and lists.
    pub head: Spot,
    pub pool: Spot,
    pub width: u64,
}

/// Which layers of `layers` read in groups: `0..20` on the first (or only) board,
/// and the lent layers `29..40` on the second board.
fn grouped(layers: &Range<usize>) -> Range<usize> {
    if layers.start == 20 { 20 + crate::read::sweep::PARTNER.start..40 } else { GROUPED }
}

/// What a layer of a board with a bank of `width` keeps at least: a grouped layer
/// leaves at most `width` misses, and any other takes one band up to the same share.
pub(crate) fn keep(layers: Range<usize>, layer: usize, width: u64) -> u64 {
    debug_assert!(layers.contains(&layer));
    let cap = QUARTERS - width;
    if grouped(&layers).contains(&layer) { cap } else { BAND.min(cap) }
}

impl Bank {
    /// `bytes` are for the places of so many layers, their pool head and this: by `keep`, no layer keeps more than `384 - width`, whatever is grouped.
    /// Choosing the smallest width with `layers * (384 - width) + width <= free` therefore leaves enough for all of them.
    pub fn reserve(at: u64, bytes: u64, layers: u64) -> Self {
        let free = bytes.saturating_sub(Pool::head(layers) + HEAD) / UNIT;
        // layers * (384 - width) + width places fit.
        let width = (QUARTERS * layers).saturating_sub(free).div_ceil(layers - 1).clamp(1, QUARTERS - 1);
        let head = Spot { on: On::Here, at, bytes: HEAD };
        Self { head, pool: Spot { at: head.end(), bytes: width * UNIT, ..head }, width }
    }

    /// Minimum bytes for a bank of `layers` layers, its pool head, and one resident place each.
    pub fn minimum(layers: u64) -> u64 {
        HEAD + (QUARTERS - 1) * UNIT + Pool::head(layers) + layers * UNIT
    }

    pub fn end(self) -> u64 {
        self.pool.end()
    }

    pub fn begin(self, plan: &mut Plan) {
        // No tag: empty. What is on its way outlives the rounds that the desk admits between two pieces.
        plan.fixed.push((self.head, vec![0; self.head.bytes as usize]));
        plan.kept.extend([self.head, self.pool]);
    }

    /// Where a layer's missing experts lie or will lie.
    pub fn table(self, layer: i32) -> Spot {
        self.head.part(layer as u64 % LAYERS * TABLE, TABLE)
    }

    /// Of each table the word that says whose it is. Zero: nobody's.
    pub fn tags(self) -> [Spot; LAYERS as usize] {
        std::array::from_fn(|k| self.table(k as i32).part(0, 4))
    }

    /// Those that the choice before a piece sends for.
    pub fn list(self, layer: i32, piece: u64) -> Spot {
        assert!(piece < LISTS);
        self.head.part(LAYERS * TABLE + (layer as u64 % LAYERS * LISTS + piece) * ARRIVALS, ARRIVALS)
    }

    pub fn last(self, layer: i32) -> Spot {
        self.list(layer, LISTS - 1)
    }
}

/// So many experts a layer keeps at least: what it misses has to fit in the bank when a group is read.
pub(crate) fn least(bank: Option<Bank>, layers: Range<usize>, layer: usize) -> Option<u64> {
    bank.filter(|_| grouped(&layers).contains(&layer)).map(|bank| QUARTERS - bank.width)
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
        places[layer] = bank.map_or(BAND, |bank| keep(layers.clone(), layer, bank.width));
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
