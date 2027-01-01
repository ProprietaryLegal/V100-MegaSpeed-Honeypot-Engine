// SPDX-License-Identifier: Apache-2.0
//! One temporary copy of the working windows, shared by all slots.
//! Before another reader can start, the first board has them back.
use super::*;
use crate::family::RING;
use crate::places::DIRECTORY;

pub(crate) fn reserve(m: &mut Memory) -> Spot {
    assert_eq!(m.stage, Stage::Last);
    m.streams = Some(Space::new(&mut m.plan, 8));
    // Board P reads only layer 14's Engram table; the prompt's end uses `m.read.taps[2]` only afterwards.
    m.features[1] = m.read.taps[2].part(0, PASS * FEATURES);
    m.plan.letter += PASS * FEATURES + PARTNER.len() as u64 * (DIRECTORY / 2 + 16);
    let mut lay = Lay::default();
    lay.take(m.plan.here);
    let mut keep = |bytes| {
        let spot = lay.take(bytes);
        m.plan.kept.push(spot);
        spot
    };
    for layer in PARTNER {
        let ring = keep(RING);
        for slot in &mut m.slots {
            assert!(slot.rings.insert(layer, ring).is_none());
        }
    }
    let tail = keep(256 * 2 * 512 * 4);
    for slot in &mut m.slots {
        assert!(slot.tails.insert(14, tail).is_none());
    }
    for layer in [8, 14] {
        let keys = keep(u64::from(m.cap).div_ceil(2) * 356);
        for slot in &mut m.slots {
            assert!(slot.cache.insert(layer, keys).is_none());
        }
    }
    let directories = lay.take(PARTNER.len() as u64 * DIRECTORY);
    m.plan.here = lay.used();
    directories
}

pub(crate) fn borrow(m: &mut Memory, directories: Spot, initial: &[Range<u64>]) {
    assert_eq!(initial.len(), PARTNER.len());
    let mut partner_dirs = [Spot { on: model::On::Here, at: 0, bytes: 0 }; 11];
    for (k, layer) in PARTNER.enumerate() {
        let directory = directories.part(k as u64 * DIRECTORY, DIRECTORY);
        let loan = m.caches[&(layer + 20)].partner(initial[k].clone(), directory, &mut m.plan);
        partner_dirs[k] = loan.directory();
        assert!(m.caches.insert(layer, loan).is_none());
    }
    if let Some(hand) = &mut m.hand {
        hand.set_partner(partner_dirs);
    }
    let first = m.caches[&PARTNER.start].source_spot();
    m.plan.kept.push(Spot { bytes: PARTNER.len() as u64 * first.bytes, ..first });
}
