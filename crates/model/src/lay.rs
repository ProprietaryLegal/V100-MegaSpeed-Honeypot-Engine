// SPDX-License-Identifier: Apache-2.0
//! Divides a card's block, from its front to its end.

use doors::{On, Spot};

/// Every place begins at a multiple of this: a whole line of the card's second cache, and more than any door asks for.
pub const ALIGNED: u64 = 256;

#[derive(Clone, Debug, Default)]
pub struct Lay {
    used: u64,
}

impl Lay {
    pub fn take(&mut self, bytes: u64) -> Spot {
        let spot = Spot { on: On::Here, at: self.used.next_multiple_of(ALIGNED), bytes };
        self.used = spot.end();
        spot
    }
    /// For sizes that a door has worked out. None is a mistake of the plan itself: the numbers make no size.
    pub fn fit(&mut self, bytes: Option<u64>) -> Spot {
        self.take(bytes.expect("the plan's numbers give a place no size"))
    }
    /// So many of the same size.
    pub fn each(&mut self, count: usize, bytes: Option<u64>) -> Vec<Spot> {
        (0..count).map(|_| self.fit(bytes)).collect()
    }
    pub fn used(&self) -> u64 {
        self.used
    }
}
