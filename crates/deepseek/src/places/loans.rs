// SPDX-License-Identifier: Apache-2.0
//! A loan borrows places of layers 29..40 in the shared pool for layers 9..20.
//! The owner and borrower keep independent directories and histories.
use super::*;

/// Directory mapping the most-used experts of partner `layer` (`9..20`) into `places`.
pub(crate) fn partner_table(layer: usize, places: impl ExactSizeIterator<Item = i32>) -> [i32; 384] {
    assert!(crate::read::sweep::PARTNER.contains(&layer));
    let count = places.len() as u64;
    let mut table = [-1i32; 384];
    for (place, expert) in places.zip(most_used(layer, count)) {
        table[usize::from(expert)] = place;
    }
    table
}

impl Cache {
    /// P lends the places named in the borrower's directory.
    pub(crate) fn lend(self, status: Spot) -> Step {
        assert!((9..20).contains(&self.layer));
        self.fill_block(status)
    }

    /// P refills the places named in the owner's directory.
    pub(crate) fn give_back(self, status: Spot) -> Step {
        assert!((29..40).contains(&self.layer));
        self.fill_block(status)
    }

    fn fill_block(self, status: Spot) -> Step {
        experts::Refill {
            status,
            layer: self.layer,
            slots: self.slots,
            source: self.source,
            places: self.places,
            cache: self.cache,
        }.into()
    }

    /// Bind the partner at startup using the owner's initial places in the shared pool.
    /// With a learning store (`Hand`), each loan's opening letter writes `places` from the owner's live places.
    pub(crate) fn partner(self, initial: Range<u64>, directory: Spot, plan: &mut Plan) -> Self {
        assert!((29..40).contains(&self.layer));
        assert_eq!(directory.bytes, DIRECTORY);
        let layer = self.layer - 20;
        let count = initial.end - initial.start;
        assert!(count + self.bank().width >= 384);
        let places = directory.part(0, TABLE);
        let history = directory.part(TABLE, TABLE);
        let table = partner_table(layer as usize, initial.start as i32..initial.end as i32);
        plan.fixed.push((places, table.iter().flat_map(|place| place.to_le_bytes()).collect()));
        plan.kept.push(history);
        // All eight ranks lay out their expert panels in rank order, four ranks apart.
        let source = Spot { at: self.source.at - 4 * 20 * LAYER as u64, ..self.source };
        Self { layer, residents: count as i32, places, history, source, ..self }
    }

    pub(crate) fn directory(self) -> Spot {
        self.places
    }

    pub(crate) fn source_spot(self) -> Spot {
        self.source
    }
}
