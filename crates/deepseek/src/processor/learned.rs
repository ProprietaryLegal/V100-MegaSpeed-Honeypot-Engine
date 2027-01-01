// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
//! How the experts that a round's layer misses are divided between the cards and the processor. Of some of them the cards compute the first tiles themselves, with weights
//! that they read by PCIe, and the processor computes the rest. A layer lasts as long as the later of the two, so both should be through at the same moment. How much the
//! cards have to take for that they learn from who waited for whom: it changes with what else goes by PCIe. From PLI Labs' four-card build (v41ram/share.h, learned.h).
use super::INNER;

/// Layers are of a kind by how many experts they miss, 1, 2, 3, 4, 5 or 6, or more, and by whether one of these has more than one row: then the processor computes longer
/// for the same bytes. kernels/experts/host.cuh, kind_of.
pub(super) const KINDS: usize = 2 * SIZES;
const SIZES: usize = 6;

/// What a layer missed, and what of it the cards have computed: so many tiles, eighteen an expert.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Division {
    pub experts: usize,
    pub routes: usize,
    pub tiles: usize,
}

impl Division {
    fn kind(&self) -> usize {
        let size = match self.experts {
            0..5 => self.experts - 1,
            5..7 => 4,
            _ => 5,
        };
        size + if self.routes > self.experts { SIZES } else { 0 }
    }
}

/// So many quarters of a tile the cards take for every missing expert, by the kind of the layer.
pub(super) struct Learned([f32; KINDS]);

impl Learned {
    /// What a tile costs, in us: the cards 261,120 bytes by PCIe, the processor an eighteenth of an expert. MEASURED on one machine. They only say how far a step goes: where it
    /// ends is who waits.
    const CARDS: f32 = 40.;
    const PROCESSOR: f32 = 15.;
    /// So much of the way to what the last layer would have wanted.
    const PACE: f32 = 1. / 16.;
    /// So many quarters one layer may want at most: something else may have held it up.
    const FARTHEST: f32 = 8.;
    const START: f32 = 18.;
    /// The processor always has some of it, or nobody would learn any more who waits.
    const MOST: f32 = 4. * (INNER - 5) as f32;

    pub(super) fn new() -> Self {
        Self([Self::START; KINDS])
    }

    /// `waited`: so many us the cards were through before the processor's answer was there; below zero it was there first.
    pub(super) fn turn(&mut self, division: Division, waited: f32) {
        let own = &mut self.0[division.kind()];
        // A tile too many costs the cards more than one too few costs the processor, so the first counts more.
        let weight = if waited < 0. { Self::CARDS / Self::PROCESSOR } else { 1. };
        let wanted = 4. / division.experts as f32 * (division.tiles as f32 + waited / (Self::CARDS + Self::PROCESSOR)) - *own;
        *own = (*own + Self::PACE * weight * wanted.clamp(-Self::FARTHEST, Self::FARTHEST)).clamp(0., Self::MOST);
    }

    pub(super) fn table(&self) -> [u8; KINDS] {
        self.0.map(|quarters| quarters.round() as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer by arithmetic: both begin together, the cards' other work takes 120 us, and then they are through when their tiles are.
    fn play(learned: &mut Learned, experts: usize, card: f32, processor: f32) -> usize {
        let tiles = usize::from(learned.table()[Division { experts, routes: experts, tiles: 0 }.kind()]) * experts / 4;
        let (cards, answer) = (120. + card * tiles as f32, processor * (INNER * experts - tiles) as f32);
        learned.turn(Division { experts, routes: experts, tiles }, answer - cards);
        tiles
    }

    #[test]
    fn both_are_through_at_the_same_moment_and_follow_when_the_link_changes() {
        let mut learned = Learned::new();
        for experts in 1..=6 {
            // 120 + 40 t = 15 (18 n - t): t = (270 n - 120) / 55, which is 2.7 for one expert and 12.5 for three. The rest is less than a tile's difference.
            for (card, processor) in [(40., 15.), (90., 15.), (40., 30.)] {
                for _ in 0..400 {
                    play(&mut learned, experts, card, processor);
                }
                let even = (processor * (INNER * experts) as f32 - 120.) / (card + processor);
                let tiles = play(&mut learned, experts, card, processor) as f32;
                assert!((tiles - even).abs() <= 1.5, "{experts} experts at {card} and {processor} us: {tiles} tiles, and {even} would be even");
            }
        }
    }

    #[test]
    fn a_layer_that_something_else_held_up_moves_little_and_the_processor_keeps_some() {
        let mut learned = Learned::new();
        let one = Division { experts: 1, routes: 1, tiles: 4 };
        learned.turn(one, 1e6);
        assert_eq!(learned.0[0], 18.5, "a sixteenth of eight quarters");
        learned.turn(one, -1e6);
        assert!((learned.0[0] - (18.5 - 8. / 16. * 40. / 15.)).abs() < 1e-4);
        for _ in 0..1000 {
            learned.turn(Division { tiles: 13, ..one }, 1e6);
        }
        assert_eq!(learned.table()[0], 52, "thirteen of eighteen tiles");
        // The other kinds have learned nothing from it.
        assert_eq!(learned.table()[1..], [18; KINDS - 1]);
    }

    #[test]
    fn layers_are_of_twelve_kinds() {
        let kind = |experts, routes| Division { experts, routes, tiles: 0 }.kind();
        assert_eq!([1, 2, 3, 4, 5, 6, 7, 36].map(|n| kind(n, n)), [0, 1, 2, 3, 4, 4, 5, 5]);
        assert_eq!([1, 2, 3, 4, 5, 6, 7, 35].map(|n| kind(n, n + 1)), [6, 7, 8, 9, 10, 10, 11, 11]);
    }
}
