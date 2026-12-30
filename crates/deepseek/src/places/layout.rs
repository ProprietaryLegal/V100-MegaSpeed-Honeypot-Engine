// SPDX-License-Identifier: Apache-2.0
//! A layer can leave its quarters on the host, borrow one full panel,
//! or share two compact banks. Compute the smaller reservation directly.

use super::DIRECTORY;
use model::{On, Plan, Spot};
use pack::deepseek::{QUARTER, recut::LAYER};
use std::ops::Range;

const TABLES: u64 = 2 * 640 * 4;
const QUARTERS: u64 = 384;
const UNIT: u64 = QUARTER as u64;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Staging {
    None,
    Panel(Spot),
    Pair { span: Spot, width: i32 },
}

impl Staging {
    /// Give each layer its first 16 places, then buy bands in order of
    /// distinct misses saved on the public c1 fit turns. A paired sweep
    /// needs an entire complement in each bank, so it divides evenly.
    pub fn allocation(self, layers: Range<usize>, total: u64) -> [u64; 40] {
        const BAND: u64 = 16;
        const BANDS: &[u8; 40 * 23] = include_bytes!("../bands.bin");
        let count = layers.len() as u64;
        let mut places = [0; 40];
        if total < BAND * count || matches!(self, Self::Pair { .. }) {
            for (n, layer) in layers.enumerate() {
                places[layer] = total / count + u64::from((n as u64) < total % count);
            }
            return places;
        }
        places[layers.clone()].fill(BAND);
        let mut left = total - BAND * count;
        for &id in BANDS {
            if left == 0 {
                break;
            }
            let i = usize::from(id);
            if layers.contains(&i) {
                let take = left.min(BAND);
                places[i] += take;
                left -= take;
            }
        }
        assert_eq!(left, 0);
        places
    }

    /// The available bytes include the permanent slots and directories.
    /// For n layers with b places in each of two temporary banks we need
    /// n * (384 - b) permanent places plus 2 * b temporary ones.
    pub fn reserve(at: u64, bytes: u64, layers: u64) -> Self {
        assert!(layers > 2);
        let free = bytes.saturating_sub(layers * DIRECTORY);
        let full = QUARTERS * layers;
        if free >= full * UNIT {
            return Self::None;
        }
        let available = free.saturating_sub(TABLES) / UNIT;
        let width = (full - available).div_ceil(layers - 2);
        let span = |bytes| Spot { on: On::Here, at, bytes };
        if 2 * width >= QUARTERS {
            Self::Panel(span(LAYER as u64))
        } else {
            Self::Pair { span: span(TABLES + 2 * width * UNIT), width: width as i32 }
        }
    }

    pub fn span(self) -> Option<Spot> {
        match self {
            Self::None => None,
            Self::Panel(span) | Self::Pair { span, .. } => Some(span),
        }
    }

    pub fn begin(self, plan: &mut Plan) {
        if let Self::Pair { span, .. } = self {
            // Zero tags mean empty. The two banks live across adjacent
            // groups and the writes the desk can admit between them.
            plan.fixed.push((span.part(0, TABLES), vec![0; TABLES as usize]));
            plan.kept.push(span.from(TABLES));
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "no temporary panel",
            Self::Panel(_) => "one temporary panel",
            Self::Pair { .. } => "two alternating banks",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Resident {
    pub places: Spot,
    pub source: Spot,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Pair {
    pub layer: i32,
    pub source: Spot,
    pub width: i32,
    pub tables: Spot,
    pub pool: Spot,
    pub next: Option<Resident>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Pass {
    Single,
    Panel(Spot),
    Ahead(Pair),
}

impl Pass {
    pub fn new(stage: Staging, layer: usize, source: Spot) -> Self {
        match stage {
            Staging::None => Self::Single,
            Staging::Panel(panel) => Self::Panel(panel),
            Staging::Pair { span, width } => Self::Ahead(Pair {
                layer: layer as i32,
                source,
                width,
                tables: span.part(0, TABLES),
                pool: span.from(TABLES),
                next: None,
            }),
        }
    }
}
