// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
//! The drafter has 128 experts in each of its three layers, and a quarter of them is never asked for. Where a card needs the room for the model's own experts these stay away, and
//! the router names nobody but the others. A number that it gives is a place in the panels on the card, so its lines are brought into their order. Only guesses hang on it.
use crate::Image;
use crate::round::Arrays;
use model::Spot;
use pack::Pack;
use std::ops::Range;

/// COUNTED with PLI Labs' four-card build on 82 public texts of four kinds, agents' tool work, reasoning, dialogue and plain text: they asked for 287 of the 384. One more is kept.
const UNUSED: [&[u8]; 3] = [
    &[10, 12, 25, 32, 40, 44, 91, 103, 116],
    &[0, 2, 8, 9, 13, 14, 15, 17, 33, 36, 40, 59, 65, 67, 69, 72, 75, 81, 84, 86, 88, 91, 93, 99, 104, 105, 106, 117],
    &[0, 2, 3, 4, 7, 8, 18, 22, 23, 25, 26, 28, 29, 30, 31, 32, 33, 34, 36, 37, 41, 42, 44, 45, 50, 55, 56, 57, 60, 62, 63, 64, 65, 68, 70, 71, 72, 73, 75, 76, 89, 90, 92, 95, 99, 100, 104, 105, 106, 107, 108, 113, 115, 117, 121, 123, 124, 125, 126],
];
const EXPERTS: usize = 128;
/// What an expert has of the two panels of its layer: codes and scales of gate and up, and of down.
const UP: [u64; 2] = [1152 * 2560, 1152 * 160];
const DOWN: [u64; 2] = [5120 * 288, 5120 * 18];
/// Of the router, 32-bit floats: what an expert's score comes from, and what is added to it. The scores' lines are all before that.
const LINE: usize = 4 * 5120;
const ADDED: usize = 4;

/// One layer's on a card that has not all of them.
pub(crate) struct Guessers {
    layer: usize,
    /// Where the pack has the router.
    source: u64,
    router: Spot,
}

/// Of the pack's data what stays away for that.
pub(crate) fn away(image: &Image) -> Vec<Range<u64>> {
    let mut parts = vec![];
    for (layer, unused) in UNUSED.iter().enumerate() {
        for (name, planes) in [("up", UP), ("down", DOWN)] {
            let mut at = image.spans[&format!("{}.{name}", 40 + layer)].start as u64;
            for bytes in planes {
                parts.extend(unused.iter().map(|&expert| at + u64::from(expert) * bytes..at + (u64::from(expert) + 1) * bytes));
                at += EXPERTS as u64 * bytes;
            }
        }
    }
    parts
}

impl Guessers {
    /// `open`: the arrays of the layer's router and of its shared expert, in the pack and on the card. The router lies behind two matrices of that, each with a byte for every weight
    /// and one more for every 1,024.
    pub(crate) fn new(layer: usize, open: &Range<usize>, card: Spot) -> Self {
        let mut arrays = Arrays(card);
        for bytes in [576 * 5120, 576 * 5120 / 1024].repeat(2) {
            arrays.take(bytes);
        }
        let router = arrays.take((EXPERTS * (LINE + ADDED)) as u64);
        Self { layer, source: open.start as u64 + (router.at - card.at), router }
    }

    #[cfg(test)]
    pub(crate) fn router(&self) -> Spot {
        self.router
    }

    /// So many there are on the card.
    pub(crate) fn count(&self) -> u64 {
        (EXPERTS - UNUSED[self.layer].len()) as u64
    }

    /// The router for these, once the pack is open.
    pub(crate) fn bind(&self, pack: &Pack) -> std::io::Result<(Spot, Vec<u8>)> {
        let mut found = vec![0; EXPERTS * (LINE + ADDED)];
        pack.read_at(self.source as usize, &mut found)?;
        Ok((self.router, told(&found, UNUSED[self.layer])))
    }
}

/// The lines of those that are there come first. The others' scores are less than any.
fn told(router: &[u8], unused: &[u8]) -> Vec<u8> {
    let (lines, added) = router.split_at(EXPERTS * LINE);
    let (there, away): (Vec<usize>, Vec<usize>) = (0..EXPERTS).partition(|&expert| !unused.contains(&(expert as u8)));
    let order = there.iter().chain(&away);
    let mut told: Vec<u8> = order.flat_map(|&expert| &lines[expert * LINE..][..LINE]).copied().collect();
    told.extend(there.iter().flat_map(|&expert| &added[expert * ADDED..][..ADDED]));
    told.extend(away.iter().flat_map(|_| f32::NEG_INFINITY.to_le_bytes()));
    told
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Experts that score by one input each: the router as it is and the one that is told choose the same three, by their places on the card, as long as none that stays away wins.
    #[test]
    fn the_router_names_places_on_the_card() {
        for unused in UNUSED {
            let mut router = vec![0f32; EXPERTS * 5120 + EXPERTS];
            for expert in 0..EXPERTS {
                router[expert * 5120 + 7 * expert] = 1. + expert as f32;
                router[EXPERTS * 5120 + expert] = 0.25 * expert as f32;
            }
            let bytes: Vec<u8> = router.iter().flat_map(|n| n.to_le_bytes()).collect();
            let told: Vec<f32> = told(&bytes, unused).as_chunks().0.iter().map(|n| f32::from_le_bytes(*n)).collect();
            assert_eq!(told.len(), router.len());
            let there: Vec<usize> = (0..EXPERTS).filter(|&expert| !unused.contains(&(expert as u8))).collect();
            for (place, &expert) in there.iter().enumerate() {
                assert_eq!(told[place * 5120..][..5120], router[expert * 5120..][..5120]);
                assert_eq!(told[EXPERTS * 5120 + place], 0.25 * expert as f32);
            }
            assert!(told[EXPERTS * 5120 + there.len()..].iter().all(|&added| added == f32::NEG_INFINITY));
        }
    }

    #[test]
    fn a_quarter_of_them_stays_away() {
        assert_eq!(UNUSED.map(<[u8]>::len), [9, 28, 59]);
        assert!(UNUSED.iter().all(|unused| unused.is_sorted_by(|a, b| a < b) && unused.iter().all(|&expert| expert < 128)));
    }
}
