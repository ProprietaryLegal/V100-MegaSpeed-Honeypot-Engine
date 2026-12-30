// SPDX-License-Identifier: Apache-2.0
//! Inkling 2 Small on three four-card stages. Record once, before serving.
//! PLI Labs V-12 7cc56eb3, shape.py and engine/halves.py, adapted to Rust.
mod chunk;
mod projections;
mod round;
mod tables;
pub use chunk::{Action, Age, Chunk, CopyPart, Parcel, Piece, Wait};
pub use projections::{Product, Projections};
pub use round::Round;
pub use tables::{LayerTables, Tables};

use pack::Rank;
use pack::inkling::{CARDS, CUT, TP};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    First,
    Middle,
    Last,
}

impl Stage {
    pub const ALL: [Stage; 3] = [Self::First, Self::Middle, Self::Last];

    pub fn split(rank: Rank) -> Result<(Self, usize), String> {
        if rank.count() != CARDS {
            return Err(format!("Inkling needs {CARDS} ranks, got {}", rank.count()));
        }
        Ok((Self::ALL[rank.index() / TP], rank.index() % TP))
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn layers(self) -> Range<usize> {
        CUT[self.index()]..CUT[self.index() + 1]
    }

    /// Between entry and the transfer or head. Every sixth attention
    /// reads the entire past, so its launch separates two lists of halves.
    pub fn writing(self) -> Vec<Write> {
        let mut launches = Vec::new();
        let mut halves = Vec::new();
        let mut first = 0;
        let layers = self.layers();
        let mut flush = |halves: &mut Vec<Half>, launches: &mut Vec<Write>| {
            if !halves.is_empty() {
                assert!(halves.len() <= 13 && first + halves.len() <= 64);
                let next = first + halves.len();
                launches.push(Write::Run(Run {
                    first,
                    halves: std::mem::take(halves).into_boxed_slice(),
                }));
                first = next;
            }
        };
        for layer in layers.clone() {
            if global(layer) {
                if layer == layers.start {
                    // Layer 17 has no previous layer on this board to settle.
                    launches.push(Write::Wide(layer));
                } else {
                    halves.push(Half::Wide(layer));
                    flush(&mut halves, &mut launches);
                }
                launches.push(Write::Attend(layer));
                halves.push(Half::Out(layer));
            } else if layer == layers.start {
                halves.push(Half::First(layer));
            } else {
                halves.push(Half::Local(layer));
            }
            halves.push(Half::Experts(layer));
        }
        flush(&mut halves, &mut launches);
        launches.push(Write::Settle(layers.end - 1));
        launches
    }
}

fn global(layer: usize) -> bool {
    layer % 6 == 5
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Half {
    First(usize),
    Local(usize),
    Experts(usize),
    Wide(usize),
    Out(usize),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Run {
    first: usize,
    halves: Box<[Half]>,
}

impl Run {
    /// Offset in the per-stage list of cancellation decisions.
    pub fn first(&self) -> usize {
        self.first
    }

    pub fn halves(&self) -> &[Half] {
        &self.halves
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Write {
    Wide(usize),
    Attend(usize),
    Run(Run),
    Settle(usize),
}
