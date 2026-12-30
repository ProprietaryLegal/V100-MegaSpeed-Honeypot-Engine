// SPDX-License-Identifier: Apache-2.0
//! What a board keeps of its experts, and the bank for what its groups miss.
use super::*;

/// What a card of 32 GB has for the engine.
const ROOM: u64 = 33_775_157_248;
/// A quarter of an expert: 1152 * 2560, a sixteenth of it, 5120 * 288, a sixteenth of it.
const UNIT: u64 = 4_700_160;
/// The bank's table, 8460 words, up to a multiple of 256 bytes.
const TABLE: u64 = 34_048;
/// The rows of eight pieces and a prompt's end, parked between the parts of a group.
const STREAMS: u64 = 1_077_015_808;

fn first(rank: usize, cards: usize) -> Memory {
    let config = json::parse(include_bytes!("../../tests/1214.json")).unwrap();
    let sizes = Sizes::read(config.at("config").object().unwrap()).unwrap();
    let image = Image::with_planes(&sizes, Rank::new(rank, cards).unwrap()).unwrap();
    Memory::new(&image, 524288, 1, None, false)
}

fn slots(m: &Memory) -> Vec<u64> {
    m.caches.values().map(|c| c.slots()).collect()
}

#[test]
fn every_budget_fills_exactly_the_requested_number_of_places() {
    for layers in [0..20, 20..40, 0..40] {
        let count = layers.len() as u64;
        for total in 0..=384 * count {
            let slots = places(None, layers.clone(), total).unwrap();
            assert_eq!(slots.iter().sum::<u64>(), total);
            let local = &slots[layers.clone()];
            assert_eq!(local.iter().sum::<u64>(), total);
            let floor = 16.min(total / count);
            assert!(local.iter().all(|n| (floor..=384).contains(n)));
            assert_eq!(local.iter().filter(|&&n| n > 0).count() as u64, count.min(total));
        }
    }
}

#[test]
fn the_bank_has_a_place_for_all_that_a_grouped_layer_can_miss() {
    let none = Spot { on: On::Here, at: 0, bytes: 0 };
    for layers in [0..20, 0..40] {
        for width in [1, 94, 263, 383] {
            let bank = Some(Bank { table: none, pool: none, width });
            // A layer behind the grouped ones reads a prompt's end alone and gets a band at least.
            let least = 20 * (384 - width) + 16 * (layers.len() as u64 - 20);
            assert_eq!(places(bank, layers.clone(), least - 1), None);
            for total in least..=384 * layers.len() as u64 {
                let slots = places(bank, layers.clone(), total).unwrap();
                assert_eq!(slots.iter().sum::<u64>(), total);
                assert!(slots[..20].iter().all(|n| (384 - width..=384).contains(n)));
                assert!(slots[20..layers.end].iter().all(|n| (16..=384).contains(n)));
            }
        }
    }
}

#[test]
fn a_bank_is_as_small_as_the_average_layer_allows() {
    for layers in [20, 40] {
        // With so many quarters in all, a bank of `width` leaves every layer 384 less that.
        let fits = |free: u64, width: u64| free >= width && (384 - width) * layers <= free - width;
        for free in 383 + layers..=384 * layers + 1 {
            let bank = Bank::reserve(256, layers * 3072 + TABLE + free * UNIT, layers);
            assert!(fits(free, bank.width), "{free} quarters, {layers} layers");
            assert!(bank.width == 1 || !fits(free, bank.width - 1), "{free} quarters, {layers} layers");
            assert_eq!((bank.table.at, bank.pool.at, bank.end()), (256, 256 + TABLE, 256 + TABLE + bank.width * UNIT));
        }
    }
}

#[test]
fn only_a_board_that_reads_in_groups_has_a_bank() {
    for (rank, cards) in [(0, 4), (0, 8), (4, 8)] {
        let mut m = first(rank, cards);
        m.place(ROOM, false).unwrap();
        assert!(m.bank.is_none());
    }
    let mut m = first(0, 8);
    // The first board's fixed bytes, the table, room for all but one expert of a layer, and one place and two tables for each layer.
    let needed = 4_977_067_776 + TABLE + 383 * UNIT + 20 * (UNIT + 2 * 384 * 4);
    let err = m.place(needed - 1, true).unwrap_err();
    assert!(err.contains("short by 1 "), "{err}");
    let mut m = first(0, 8);
    m.place(needed, true).unwrap();
    assert_eq!((m.bank.unwrap().width, slots(&m)), (383, vec![1; 20]));
}

#[test]
fn a_full_board_still_groups() {
    let mut m = first(0, 8);
    m.place(4_977_067_776 + TABLE + UNIT + 20 * (384 * UNIT + 2 * 384 * 4), true).unwrap();
    assert_eq!((m.bank.unwrap().width, slots(&m)), (1, vec![384; 20]));
}

#[test]
fn one_bank_serves_the_grouped_layers_of_both_packs() {
    // Eight cards: 33,775,157,248 less 4,977,067,776 of the first board, the streams, the bank's table and 20 * 3,072 for the directories
    // are 5,897 quarters. (7,680 - 5,897) / 19 = 93.8. The other 5,803 are 290 for each layer and three more.
    let mut m = first(0, 8);
    m.plan.here += STREAMS;
    m.place(ROOM, true).unwrap();
    let mut two = slots(&m);
    two.sort();
    assert_eq!((m.bank.unwrap().width, two), (94, [vec![290; 19], vec![293]].concat()));

    // Four cards have 5,346 places without groups (tests/residency.rs). The streams and the table cost 229.2 of them: 5,117 or 5,116 are
    // left. (15,360 - 5,117) / 39 = 262.6. The first twenty layers have 121 places at least.
    let mut m = first(0, 4);
    m.plan.here += STREAMS;
    m.place(ROOM, true).unwrap();
    let all = slots(&m);
    assert_eq!(m.bank.unwrap().width, 263);
    assert!([5_117 - 263, 5_116 - 263].contains(&all.iter().sum::<u64>()), "{all:?}");
    assert!(all[..20].iter().all(|&n| n >= 121) && all[20..].iter().all(|&n| n >= 16), "{all:?}");
}

#[test]
fn the_bank_holds_nothing_at_the_start() {
    let mut m = first(0, 4);
    m.place(ROOM, true).unwrap();
    let bank = m.bank.unwrap();
    let begun: Vec<_> = m.plan.fixed.iter().filter(|(spot, _)| spot.meets(bank.table)).collect();
    // Its first word names the layer it is for. Zero: none.
    assert_eq!(begun, [&(bank.table, vec![0; 8460 * 4])]);
}
