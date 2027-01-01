// SPDX-License-Identifier: Apache-2.0
//! What a board keeps of its experts, and the bank for what its groups miss.
use super::*;

/// What a card of 32 GB has for the engine.
const ROOM: u64 = 33_775_157_248;
/// Eight words of scales for each gate and up column, one for each down column.
const UNIT: u64 = 1152 * (2560 + 8 * 8) + 5120 * (288 + 8);
/// The bank's two tables of 2,312 words and twenty lists of 770, up to a multiple of 256 bytes.
const HEAD: u64 = 80_128;
/// The rows of eight pieces and a prompt's end, parked between the parts of a group.
const STREAMS: u64 = 1_077_015_808;
/// What the first of two boards has besides (Memory::new = 2,584,552,448 B aligned to 256, plus unified runner BANK 94,660,352 B and 4 Engram rooms 103,707,648 B,
/// plus host maps 128 MiB and unified `model::graph_bytes(12)`): 4,415,450,880 less the 129,280 * 5,120 * 2 = 1,323,827,200 B words' table = 3,091,623,680 B.
const FIXED: u64 = 4_509_400_832 - (256 << 20) + model::graph_bytes(12) - 129_280 * 5120 * 2;

fn first(rank: usize, cards: usize) -> Memory {
    let config = json::parse(include_bytes!("../../tests/1214.json")).unwrap();
    let sizes = Sizes::read(config.at("config").object().unwrap()).unwrap();
    let image = Image::with_planes(&sizes, Rank::new(rank, cards).unwrap()).unwrap();
    Memory::new(&image, pack::deepseek::DEFAULT_YP, 524288, 1, None, false)
}

fn slots(m: &Memory) -> Vec<u64> {
    m.caches.values().map(|c| c.residents()).collect()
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
            let bank = Some(Bank { head: none, pool: none, width });
            // A layer behind the grouped ones reads a prompt's end alone and gets a band at most, never more than a grouped layer.
            let rest = 16.min(384 - width);
            let least = 20 * (384 - width) + rest * (layers.len() as u64 - 20);
            assert_eq!(places(bank, layers.clone(), least - 1), None);
            for total in least..=384 * layers.len() as u64 {
                let slots = places(bank, layers.clone(), total).unwrap();
                assert_eq!(slots.iter().sum::<u64>(), total);
                assert!(slots[..20].iter().all(|n| (384 - width..=384).contains(n)));
                assert!(slots[20..layers.end].iter().all(|n| (rest..=384).contains(n)));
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
            let bank = Bank::reserve(256, layers * 3072 + 256 + HEAD + free * UNIT, layers);
            assert!(fits(free, bank.width), "{free} quarters, {layers} layers");
            assert!(bank.width == 1 || !fits(free, bank.width - 1), "{free} quarters, {layers} layers");
            assert_eq!((bank.head.at, bank.pool.at, bank.end()), (256, 256 + HEAD, 256 + HEAD + bank.width * UNIT));
        }
    }
}

#[test]
fn only_a_board_that_reads_in_groups_has_a_bank() {
    for (rank, cards) in [(0, 4), (0, 8), (4, 8)] {
        let mut m = first(rank, cards);
        m.place(ROOM, false, false, &mut None).unwrap();
        assert!(m.bank.is_none());
    }
    let mut m = first(0, 8);
    // The first board's fixed bytes, the table, room for all but one expert of a layer, one place and two tables for each layer, and what a missing expert costs.
    let needed = FIXED + HEAD + 383 * UNIT + 20 * (UNIT + 2 * 384 * 4) + 256;
    let err = m.place(needed - 1, true, false, &mut None).unwrap_err();
    assert!(err.contains("short by 1 "), "{err}");
    let mut m = first(0, 8);
    m.place(needed, true, false, &mut None).unwrap();
    assert_eq!((m.bank.unwrap().width, slots(&m)), (383, vec![1; 20]));
}

#[test]
fn a_full_board_still_groups() {
    let mut m = first(0, 8);
    m.place(FIXED + HEAD + UNIT + 20 * (384 * UNIT + 2 * 384 * 4) + 256, true, false, &mut None).unwrap();
    assert_eq!((m.bank.unwrap().width, slots(&m)), (1, vec![384; 20]));
}

#[test]
fn one_bank_serves_the_grouped_layers_of_both_packs() {
    // Eight cards: 33,775,157,248 - 3,091,623,680 (FIXED) - 1,077,015,808 (STREAMS) - 80,128 (HEAD) - 61,696 (20 * 3,072 + 256 Pool::head)
    // = 29,606,375,936 B; floor(29,606,375,936 / 4,538,368) = 6,523 quarters.
    // Bank width = ceil((7,680 - 6,523) / 19) = ceil(1,157 / 19) = 61, leaving 6,523 - 61 = 6,462 = 19 * 323 + 325 places.
    let mut m = first(0, 8);
    m.plan.here += STREAMS;
    m.place(ROOM, true, false, &mut None).unwrap();
    let mut two = slots(&m);
    two.sort();
    assert_eq!((m.bank.unwrap().width, two), (61, [vec![323; 19], vec![325]].concat()));

    // Four cards: after fixed bytes (including unified graph_bytes(12)), directories, streams and bank table, 5,814 places.
    // (15,360 - 5,814) / 39 rounds up to 245. Each grouped layer needs at least 139.
    let mut m = first(0, 4);
    m.plan.here += STREAMS;
    m.place(ROOM, true, false, &mut None).unwrap();
    let all = slots(&m);
    assert_eq!(m.bank.unwrap().width, 245);
    assert_eq!(all.iter().sum::<u64>(), 5_814 - 245);
    assert!(all[..20].iter().all(|&n| n >= 139) && all[20..].iter().all(|&n| n >= 16), "{all:?}");
}

#[test]
fn the_bank_holds_nothing_at_the_start() {
    let mut m = first(0, 4);
    m.place(ROOM, true, false, &mut None).unwrap();
    let bank = m.bank.unwrap();
    let begun: Vec<_> = m.plan.fixed.iter().filter(|(spot, _)| spot.meets(bank.head)).collect();
    // The first word of a table names the layer it is for. Zero: none.
    assert_eq!(begun, [&(bank.head, vec![0; 80_128])]);
}

#[test]
fn bank_reserve_covers_keep_for_every_width_and_board() {
    let none = Spot { on: On::Here, at: 0, bytes: 0 };
    for (layers, grouped) in [(0..20, 0..20), (20..40, 29..40), (0..40, 0..20)] {
        let count = layers.len() as u64;
        for width in 1..=383u64 {
            let cap = 384 - width;
            let mut least = 0u64;
            for layer in layers.clone() {
                let floor = crate::places::keep(layers.clone(), layer, width);
                let want = if grouped.contains(&layer) { cap } else { 16.min(cap) };
                assert_eq!(floor, want);
                assert!(floor <= cap);
                least += floor;
            }
            assert!(least <= count * cap);
            let bank = Some(Bank { head: none, pool: none, width });
            assert_eq!(places(bank, layers.clone(), least - 1), None);
            assert!(places(bank, layers.clone(), least).is_some());
            assert!(places(bank, layers.clone(), count * cap).is_some());
        }
        let mut prev_total = 0u64;
        for free in 383 + count..=384 * count {
            let bank = Bank::reserve(256, Pool::head(count) + HEAD + free * UNIT, count);
            let total = free - bank.width;
            assert!(total >= prev_total, "{layers:?} free={free} total={total} < {prev_total}");
            prev_total = total;
            let least: u64 = layers.clone().map(|l| crate::places::keep(layers.clone(), l, bank.width)).sum();
            assert!(least <= count * (384 - bank.width) && count * (384 - bank.width) <= total);
            let placed = places(Some(bank), layers.clone(), total).unwrap();
            assert_eq!(placed.iter().sum::<u64>(), total);
            for l in layers.clone() {
                assert!(placed[l] >= crate::places::keep(layers.clone(), l, bank.width));
            }
        }
    }
}

#[test]
fn four_card_grouped_bank_places_from_minimum_and_stays_monotonic() {
    let mut prev = 0u64;
    for free in 383 + 40..=384 * 40 {
        let bank = Bank::reserve(256, Pool::head(40) + HEAD + free * UNIT, 40);
        let total = free - bank.width;
        assert!(total >= prev, "four-card free={free} shrank total {total} < {prev}");
        prev = total;
        let placed = places(Some(bank), 0..40, total)
            .unwrap_or_else(|| panic!("four-card rejected free={free} (width={}, total={total})", bank.width));
        assert_eq!(placed.iter().sum::<u64>(), total);
    }
    let mut probe = first(0, 4);
    probe.plan.here += STREAMS;
    let Err(err) = probe.place(0, true, false, &mut None) else { panic!("zero room cannot fit") };
    let needed: u64 = err.split_whitespace().nth(3).unwrap().parse().unwrap();
    let mut short = first(0, 4);
    short.plan.here += STREAMS;
    assert!(short.place(needed - 1, true, false, &mut None).is_err());
    // Covers all 566 budgets (free = 423..=988) that previously failed on four cards.
    let mut prev_places = 0u64;
    for step in 0..=600u64 {
        let mut m = first(0, 4);
        m.plan.here += STREAMS;
        m.place(needed + step * UNIT, true, false, &mut None)
            .unwrap_or_else(|e| panic!("four-card grouped failed at +{step} places: {e}"));
        let sum: u64 = slots(&m).into_iter().sum();
        assert!(sum >= prev_places, "four-card grouped shrank places at +{step}: {sum} < {prev_places}");
        prev_places = sum;
    }
}

#[test]
fn partner_bank_placement_agrees_with_its_own_reserve_and_stays_monotonic() {
    // End-to-end non-monotonicity on DeepSeek::fit: adding 4.7 MB of free card memory turns Ok into Err.
    let source = json::parse(include_bytes!("../../tests/1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    let index = include_str!("../../tests/index.sha256").trim();
    let heads: Vec<_> = (0..8)
        .map(|r| Image::with_planes(&sizes, Rank::new(r, 8).unwrap()).unwrap().reserved_head(config.clone(), index).unwrap())
        .collect();
    let family = DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().using_processor(false);
    let smaller = 12_833_121_280u64; // free = 668 quarters on rank 4 (width = 370, total = 298)
    let larger = smaller + UNIT;     // free = 669 quarters on rank 4 (width = 369, total = 300 < 309)
    assert!(family.fit(smaller, &Wishes::default()).is_ok());
    family.fit(larger, &Wishes::default()).expect("more card memory should not break a working fit");

    // Bank::reserve(.., 20) reserves width so 20 * (384 - width) <= free - width,
    // but places(Some(bank), 20..40, total) demands 16 slots for each of layers 20..29.
    for free in 383 + 20..=384 * 20 {
        let bank = Bank::reserve(256, Pool::head(20) + HEAD + free * UNIT, 20);
        let total = free - bank.width;
        assert!(
            places(Some(bank), 20..40, total).is_some(),
            "board P rejected free={free} quarters (width={}, total={total})",
            bank.width,
        );
    }
}

#[test]
fn plans_at_32_gb_match_f7decea3_on_four_eight_and_twelve_cards() {
    let source = json::parse(include_bytes!("../../tests/1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    let index = include_str!("../../tests/index.sha256").trim();
    let published = pack::deepseek::Choices::published();
    let make = |cards: usize, form1: bool| {
        let heads: Vec<_> = (0..cards)
            .map(|r| {
                let rank = Rank::new(r, cards).unwrap();
                let mut h = Image::with_planes(&sizes, rank).unwrap().reserved_head(config.clone(), index).unwrap();
                if form1 {
                    h.sizes.set("planes", 1);
                    Image::of_head(&sizes, &h, &published).unwrap().reserved_head(config.clone(), index).unwrap()
                } else {
                    h
                }
            })
            .collect();
        DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().using_processor(false).using_paired(true)
    };
    // Exact 32 GB plans on join-gains (updated for unified RAIL = 64 + 4092 * 23133,
    // unified `model::graph_bytes` = 128 MiB + 3.2 MiB/round, and 12-card packed scales + Multi buffers).
    type BoardPlan<'a> = (u64, Option<u64>, &'a [u64]);
    let cases: &[(&str, usize, bool, Wishes, &[BoardPlan<'_>])] = &[
        (
            "4c_f2_c3_def",
            4,
            false,
            Wishes::default(),
            &[(
                33_380_455_936,
                Some(251),
                &[
                    192, 176, 144, 133, 144, 133, 133, 133, 133, 133, 133, 133, 133, 154, 133, 160, 133, 133, 133, 176,
                    112, 112, 128, 160, 112, 96, 112, 128, 96, 112, 112, 112, 128, 128, 128, 128, 128, 128, 144, 144,
                ],
            )],
        ),
        (
            "4c_f2_c3_p4092",
            4,
            false,
            Wishes { pass: Some(Rows(4092)), ..Wishes::default() },
            &[(
                33_380_141_568,
                None,
                &[
                    224, 199, 160, 144, 160, 144, 112, 128, 128, 128, 128, 128, 144, 176, 144, 176, 128, 144, 144, 208,
                    128, 128, 144, 176, 128, 112, 128, 144, 112, 128, 128, 128, 144, 144, 144, 144, 144, 144, 160, 160,
                ],
            )],
        ),
        (
            "4c_f2_c3_grp",
            4,
            false,
            Wishes { pass: Some(Rows(32736)), ..Wishes::default() },
            &[(
                33_380_455_936,
                Some(251),
                &[
                    192, 176, 144, 133, 144, 133, 133, 133, 133, 133, 133, 133, 133, 154, 133, 160, 133, 133, 133, 176,
                    112, 112, 128, 160, 112, 96, 112, 128, 96, 112, 112, 112, 128, 128, 128, 128, 128, 128, 144, 144,
                ],
            )],
        ),
        (
            "8c_f2_c3_def",
            8,
            false,
            Wishes::default(),
            &[
                (
                    33_184_519_424,
                    Some(69),
                    &[315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315, 315],
                ),
                (
                    33_185_879_552,
                    Some(99),
                    &[240, 256, 272, 320, 256, 240, 264, 288, 272, 288, 288, 304, 304, 304, 304, 304, 288, 304, 304, 304],
                ),
            ],
        ),
        (
            "8c_f1_c3_def",
            8,
            true,
            Wishes::default(),
            &[
                (
                    33_183_651_072,
                    Some(85),
                    &[309, 304, 299, 299, 299, 299, 299, 299, 299, 299, 299, 299, 299, 299, 299, 299, 299, 299, 299, 299],
                ),
                (
                    33_185_240_576,
                    Some(130),
                    &[224, 224, 240, 304, 224, 208, 240, 256, 240, 256, 256, 270, 256, 256, 272, 272, 256, 272, 272, 288],
                ),
            ],
        ),
        (
            "12c_f2_c3_def",
            12,
            false,
            Wishes::default(),
            // Includes fused multi-chat attention/search buffers (`board.search` 16 rows + `Multi::{attn_scores,attn_taken,zero}` + 12-row `write.chosen`).
            &[
                (29_994_382_592, None, &[0; 14]),
                (28_087_780_608, None, &[0; 14]),
                // Board P includes MultiDraft (+7,539,968 B) + fused multi-chat attention/search buffers.
                (29_884_246_528, None, &[0; 12]),
            ],
        ),
    ];
    for &(name, cards, form1, ref wishes, boards) in cases {
        let fit = make(cards, form1).fit(ROOM, wishes).unwrap();
        assert_eq!(fit.parts.len(), cards, "{name}");
        for (b, &(here, width, expected)) in boards.iter().enumerate() {
            for lane in 0..4 {
                let p = &fit.parts[b * 4 + lane];
                let layers = p.m.stage.layers();
                let got: Vec<u64> = layers.map(|i| p.m.caches.get(&i).map_or(0, |c| c.residents())).collect();
                assert_eq!((p.m.plan.here, p.m.bank.map(|bk| bk.width), got.as_slice()), (here, width, expected), "{name} rank {}", b * 4 + lane);
            }
        }
    }
}

fn eight_card_family(form1: bool) -> DeepSeek {
    let source = json::parse(include_bytes!("../../tests/1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    let index = include_str!("../../tests/index.sha256").trim();
    let published = pack::deepseek::Choices::published();
    let heads: Vec<_> = (0..8)
        .map(|r| {
            let rank = Rank::new(r, 8).unwrap();
            let mut h = Image::with_planes(&sizes, rank).unwrap().reserved_head(config.clone(), index).unwrap();
            if form1 {
                h.sizes.set("planes", 1);
                Image::of_head(&sizes, &h, &published).unwrap().reserved_head(config.clone(), index).unwrap()
            } else {
                h
            }
        })
        .collect();
    DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().using_processor(false)
}

fn board_slots(part: &Share) -> Vec<u64> {
    part.m.stage.layers().map(|i| part.m.caches.get(&i).map_or(0, |c| c.residents())).collect()
}

#[test]
fn eight_card_ram_board_p_keeps_all_6240_places_without_paired_reads() {
    use model::Part;
    // With paired reads off by default in `paired_decision` and unified `model::graph_bytes`
    // (128 MiB + 3.2 MiB/round = 243.2 MiB for 36 rounds, saving 12.8 MiB vs the old 256 MiB slab),
    // board P keeps all 6,270 places at `ROOM` (33,775,157,248 B) and 6,243 at a card reporting
    // 32,094 MiB free (3 more than main's 6,240, byte-for-byte equal to unpaired `pass=4092`).
    for (room, expected_places) in [(ROOM, 6_270u64), (32_094u64 << 20, 6_243u64)] {
        for proc_on in [true, false] {
            let fam = eight_card_family(false).using_processor(proc_on);
            if proc_on && !fam.processor {
                continue;
            }
            let fit = fam.fit(room, &Wishes::default()).unwrap();
            let pass4092 = fam.fit(room, &Wishes { pass: Some(Rows(4092)), ..Wishes::default() }).unwrap();
            for rank in 4..8 {
                let p = &fit.parts[rank];
                assert!(
                    p.m.bank.is_none() && p.m.borrow.is_none() && p.m.streams.is_none() && p.host_partner().is_none(),
                    "room={room} proc={proc_on} rank {rank} must not reserve paired-read loan state by default"
                );
                let places: u64 = board_slots(p).into_iter().sum();
                assert_eq!(places, expected_places, "room={room} proc={proc_on} rank {rank} board P places");
                assert_eq!(
                    p.plan(),
                    pass4092.parts[rank].plan(),
                    "room={room} proc={proc_on} rank {rank} board P plan drifted from unpaired main"
                );
            }
        }
    }
}

#[test]
fn unpaired_fallback_matches_00060954_plan_and_bytes() {
    let form2 = eight_card_family(false);
    let form1 = eight_card_family(true);
    // Exact unpaired-fallback plans on join-gains (updated for unified RAIL = 64 + 4092 * 23133
    // and unified `model::graph_bytes` = 128 MiB + 3.2 MiB/round):
    // (form1, chats, room, b0.here, b0.bank.width, b0.places, b1.here, b1.places).
    #[allow(clippy::type_complexity)]
    let unpaired: &[(bool, u8, u64, u64, u64, [u64; 20], u64, [u64; 20])] = &[
        (
            false, 3, 7_000_000_000,
            6_408_148_224, 380,
            [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 13],
            6_513_966_848,
            [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 32, 16, 18, 32, 16, 32],
        ),
        (
            false, 3, 8u64 << 30,
            8_001_115_392, 362,
            [30, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 32],
            8_102_395_648,
            [32, 32, 32, 48, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 48, 32, 32, 48, 48, 48],
        ),
        (
            false, 3, 9_000_000_000,
            8_409_568_512, 357,
            [32, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 30, 27, 27, 27, 32],
            8_515_387_136,
            [32, 32, 43, 48, 32, 32, 32, 32, 32, 48, 32, 32, 48, 48, 48, 48, 48, 48, 48, 48],
        ),
        (
            false, 12, 10_000_000_000,
            9_047_102_720, 380,
            [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 6],
            9_150_988_032,
            [16, 16, 29, 32, 32, 16, 16, 32, 32, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32],
        ),
        (
            false, 12, 10u64 << 30,
            9_786_856_704, 372,
            [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 25],
            9_890_742_016,
            [32, 32, 32, 48, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 48, 32, 32, 48, 48, 48],
        ),
        (
            true, 3, 10_000_000_000,
            9_411_679_488, 360,
            [24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 26],
            9_513_189_120,
            [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 28, 32, 32, 32, 32, 32, 32, 32],
        ),
        (
            true, 3, 10u64 << 30,
            10_146_895_104, 352,
            [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 44],
            10_252_943_104,
            [31, 16, 32, 32, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32],
        ),
        (
            true, 12, 12_000_000_000,
            11_047_654_656, 372,
            [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 14],
            11_151_769_344,
            [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 32, 32, 27, 32, 32, 16, 32],
        ),
        (
            true, 12, 12u64 << 30,
            11_932_636_416, 362,
            [22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 29],
            12_036_751_104,
            [30, 16, 32, 32, 32, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32],
        ),
    ];
    for &(is_form1, chats, room, x_here, x_width, x_places, p_here, p_places) in unpaired {
        let fam = if is_form1 { &form1 } else { &form2 };
        let wishes = Wishes { chats: Some(chats), ..Wishes::default() };
        let fit = fam.fit(room, &wishes).unwrap_or_else(|e| panic!("form1={is_form1} chats={chats} room={room}: {e}"));
        for (rank, p) in fit.parts[..4].iter().enumerate() {
            assert_eq!(
                (p.m.plan.here, p.m.bank.map(|b| b.width), board_slots(p).as_slice()),
                (x_here, Some(x_width), x_places.as_slice()),
                "board X mismatch form1={is_form1} chats={chats} room={room} rank={rank}",
            );
        }
        for (offset, p) in fit.parts[4..8].iter().enumerate() {
            let rank = offset + 4;
            assert!(p.m.bank.is_none() && p.m.borrow.is_none() && p.m.streams.is_none());
            assert_eq!(
                (p.m.plan.here, board_slots(p).as_slice()),
                (p_here, p_places.as_slice()),
                "board P mismatch form1={is_form1} chats={chats} room={room} rank={rank}",
            );
        }
    }
    // Settings that cannot fit even unpaired refuse cleanly.
    for (is_form1, chats, room) in [
        (false, 3, 6_000_000_000),
        (false, 20, 12_000_000_000),
        (false, 24, 12_000_000_000),
        (false, 24, 12u64 << 30),
        (true, 3, 8_000_000_000),
        (true, 20, 12u64 << 30),
        (true, 24, 12u64 << 30),
    ] {
        let fam = if is_form1 { &form1 } else { &form2 };
        assert!(fam.fit(room, &Wishes { chats: Some(chats), ..Wishes::default() }).is_err());
    }
}

#[test]
fn paired_choice_agrees_across_all_eight_cards_and_exact_boundary() {
    // Exact 1-byte threshold between unpaired and paired on form-2, form-1, processor-on, and pictures-on.
    for (label, fam) in [
        ("form2", eight_card_family(false).using_paired(true)),
        ("form1", eight_card_family(true).using_paired(true)),
        ("form2+proc", eight_card_family(false).using_processor(true).using_paired(true)),
        ("form2+eyes", eight_card_family(false).planning_pictures().using_paired(true)),
    ] {
        let team = fam.processor.then(|| Arc::new(Team::new(8)));
        let (unpaired_need, paired_need) = fam.partner_needs(524288, 3, &team);
        assert!(paired_need > unpaired_need, "{label}");
        assert_eq!(fam.paired_decision(paired_need, 524288, 3, &team), (true, None), "{label}");
        let (paired_below, note) = fam.paired_decision(paired_need - 1, 524288, 3, &team);
        assert!(!paired_below, "{label}");
        let note = note.expect("expected startup note when unpaired fits");
        assert!(note.contains("paired read off") && note.contains("short by 1 bytes"), "{label}: {note}");
        assert_eq!(fam.paired_decision(unpaired_need - 1, 524288, 3, &team), (false, None), "{label}");

        let below = fam.fit(paired_need - 1, &Wishes::default()).unwrap_or_else(|e| panic!("{label} below: {e}"));
        let at = fam.fit(paired_need, &Wishes::default()).unwrap_or_else(|e| panic!("{label} at: {e}"));
        for rank in 4..8 {
            assert!(below.parts[rank].m.bank.is_none() && below.parts[rank].m.borrow.is_none(), "{label} rank {rank} below");
            assert_eq!(model::block_rails(&below.parts[rank], rank, 8).unwrap().tables.bytes, 0, "{label} rank {rank} below");
            assert_eq!(at.parts[rank].m.bank.map(|b| b.width), Some(383), "{label} rank {rank} at");
            assert_eq!((at.parts[rank].m.features[0].bytes, at.parts[rank].m.features[1].bytes), (0, PASS * FEATURES), "{label} rank {rank} at");
            assert!(at.parts[rank].m.plan.letter >= PASS * FEATURES && at.parts[rank].m.plan.letter < 2 * PASS * FEATURES, "{label} rank {rank} at");
            assert_eq!(model::block_rails(&at.parts[rank], rank, 8).unwrap().tables.bytes, 4 * (PASS * FEATURES).next_multiple_of(256), "{label} rank {rank} at");
            let slots = board_slots(&at.parts[rank]);
            if fam.processor {
                assert_eq!(slots.iter().sum::<u64>(), 20, "{label} rank {rank} at");
                assert!(slots[sweep::PARTNER].iter().all(|&n| n >= 1), "{label} rank {rank} at: {slots:?}");
            } else {
                assert_eq!(slots, vec![1; 20], "{label} rank {rank} at");
            }
            assert!(at.parts[rank].m.borrow.is_some() && at.parts[rank].m.streams.is_some(), "{label} rank {rank} at");
        }
    }
}

#[test]
fn non_loan_plans_match_pre_merge_byte_for_byte() {
    use model::Part;
    let source = json::parse(include_bytes!("../../tests/1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    let index = include_str!("../../tests/index.sha256").trim();
    let make = |cards: usize| {
        let heads: Vec<_> = (0..cards)
            .map(|r| Image::with_planes(&sizes, Rank::new(r, cards).unwrap()).unwrap().reserved_head(config.clone(), index).unwrap())
            .collect();
        DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap()
    };
    let sig = |p: &Share| -> (u64, u64, u64, usize, usize, u64) {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        let mix_spot = |h: &mut u64, s: Spot| {
            let on: u8 = match s.on {
                On::Here => 0,
                On::Host => 1,
                On::Peer(r) => 2 + r,
            };
            mix(h, &[on]);
            mix(h, &s.at.to_le_bytes());
            mix(h, &s.bytes.to_le_bytes());
        };
        let plan = p.plan();
        mix(&mut h, &plan.here.to_le_bytes());
        mix(&mut h, &plan.letter.to_le_bytes());
        mix_spot(&mut h, plan.weights);
        mix_spot(&mut h, plan.answer);
        for &s in &plan.kept {
            mix_spot(&mut h, s);
        }
        for (s, data) in &plan.fixed {
            mix_spot(&mut h, *s);
            mix(&mut h, &(data.len() as u64).to_le_bytes());
            mix(&mut h, data);
        }
        if let Some(r) = p.host_range() {
            mix(&mut h, &r.start.to_le_bytes());
            mix(&mut h, &r.end.to_le_bytes());
        }
        if let Some(r) = p.host_alone() {
            mix(&mut h, &r.start.to_le_bytes());
            mix(&mut h, &r.end.to_le_bytes());
        }
        (plan.here, plan.letter, plan.weights.bytes, plan.kept.len(), plan.fixed.len(), h)
    };
    // Exact plan signatures on join-gains (updated for unified RAIL = 64 + 4092 * 23133,
    // unified `model::graph_bytes` = 128 MiB + 3.2 MiB/round, 12-card packed scales + Multi buffers, and four mailboxes
    // a pair of cards instead of two: nothing on a card moved, on twelve the answers of shared reads lie 4,096 bytes further).
    type PlanSig = (u64, u64, u64, usize, usize, u64);
    let baselines: &[(&str, usize, u64, Wishes, &[PlanSig])] = &[
        (
            "4c_default", 4, ROOM, Wishes::default(),
            &[
                (33380455936, 51993868, 3992125440, 129, 62, 8475497295468370908),
                (33380455936, 51993868, 3992125440, 129, 62, 4732042558817921640),
                (33380455936, 51993868, 3992125440, 129, 62, 717812115486636859),
                (33380455936, 51993868, 3992125440, 129, 62, 3511821253996257923),
            ],
        ),
        (
            "4c_1chat_64k", 4, ROOM, Wishes { chats: Some(1), longest: Some(Pos(65_536)), ..Wishes::default() },
            &[
                (33459803648, 51993868, 3992125440, 117, 62, 2683139870927314175),
                (33459803648, 51993868, 3992125440, 117, 62, 232707179438494519),
                (33459803648, 51993868, 3992125440, 117, 62, 16220471637374706828),
                (33459803648, 51993868, 3992125440, 117, 62, 16904702896257045868),
            ],
        ),
        (
            "8c_60k", 8, ROOM, Wishes { longest: Some(Pos(60_000)), ..Wishes::default() },
            &[
                (33183994880, 51932428, 1045954560, 119, 39, 16654873842772519703),
                (33183994880, 51932428, 1045954560, 119, 39, 7255998975774840079),
                (33183994880, 51932428, 1045954560, 119, 39, 18153973564910559339),
                (33183994880, 51932428, 1045954560, 119, 39, 3936724223112176212),
                (33288132864, 77996, 2947743744, 71, 40, 12431431358395988325),
                (33288132864, 77996, 2947743744, 71, 40, 4028502303237750663),
                (33288132864, 77996, 2947743744, 71, 40, 12114682870619356006),
                (33288132864, 77996, 2947743744, 71, 40, 9877307849264773799),
            ],
        ),
        (
            "8c_pass4092", 8, ROOM, Wishes { pass: Some(Rows(4092)), ..Wishes::default() },
            &[
                (33185797376, 51931820, 1045954560, 66, 38, 6983912125932456540),
                (33185797376, 51931820, 1045954560, 66, 38, 10611935229037288718),
                (33185797376, 51931820, 1045954560, 66, 38, 8777190139414023818),
                (33185797376, 51931820, 1045954560, 66, 38, 13800606582045265501),
                (33290338048, 77996, 2947743744, 71, 40, 13868759369856680367),
                (33290338048, 77996, 2947743744, 71, 40, 13554804765458565077),
                (33290338048, 77996, 2947743744, 71, 40, 12923095140422798668),
                (33290338048, 77996, 2947743744, 71, 40, 15274381514326858393),
            ],
        ),
        (
            "8c_8gib_512k", 8, 8u64 << 30, Wishes::default(),
            &[
                (8001115392, 51932428, 1045954560, 119, 39, 16625988404173687882),
                (8001115392, 51932428, 1045954560, 119, 39, 17561726039251156170),
                (8001115392, 51932428, 1045954560, 119, 39, 11931948204007923694),
                (8001115392, 51932428, 1045954560, 119, 39, 11994133509770632357),
                (8102395648, 77996, 2947743744, 71, 40, 12228781256872474848),
                (8102395648, 77996, 2947743744, 71, 40, 1056593425546366758),
                (8102395648, 77996, 2947743744, 71, 40, 12876309737683641363),
                (8102395648, 77996, 2947743744, 71, 40, 5336042871842662058),
            ],
        ),
        (
            "8c_1m", 8, ROOM, Wishes { chats: Some(2), longest: Some(Pos(1_048_576)), ..Wishes::default() },
            &[
                (33224316160, 51932428, 1045954560, 114, 39, 4721729231977263578),
                (33224316160, 51932428, 1045954560, 114, 39, 331003846860460706),
                (33224316160, 51932428, 1045954560, 114, 39, 1219990172640442066),
                (33224316160, 51932428, 1045954560, 114, 39, 8620057278341078349),
                (33330528000, 77996, 2947743744, 68, 40, 7744945304656661766),
                (33330528000, 77996, 2947743744, 68, 40, 6537423078984626722),
                (33330528000, 77996, 2947743744, 68, 40, 4246102343561914525),
                (33330528000, 77996, 2947743744, 68, 40, 10178655295007098982),
            ],
        ),
        (
            "12c_default", 12, ROOM, Wishes::default(),
            &[
                (29994382592, 51870560, 26865041408, 116, 30, 1093357292760777651),
                (29994382592, 51870560, 26865041408, 116, 30, 9329356100898663676),
                (29994382592, 51870560, 26865041408, 116, 30, 14205651854678771517),
                (29994382592, 51870560, 26865041408, 116, 30, 12865951147070203078),
                (28087780608, 16640, 25164251136, 102, 28, 6567741321220854603),
                (28087780608, 16640, 25164251136, 102, 28, 13018756833859857786),
                (28087780608, 16640, 25164251136, 102, 28, 8292774132327069435),
                (28087780608, 16640, 25164251136, 102, 28, 18017393208652931825),
                // Board P includes MultiDraft (+7,539,968 B, +7 kept, +4 fixed) + fused multi-chat attention/search buffers (Multi.chosen removed).
                (29884246528, 16736, 26987200512, 164, 35, 12421425786957357550),
                (29884246528, 16736, 26987200512, 164, 35, 6441509622960335956),
                (29884246528, 16736, 26987200512, 164, 35, 11027099650282833972),
                (29884246528, 16736, 26987200512, 164, 35, 12958122369508415367),
            ],
        ),
    ];
    for &(name, cards, room, ref wishes, expected) in baselines {
        let fit = make(cards).fit(room, wishes).unwrap();
        let got: Vec<_> = fit.parts.iter().map(sig).collect();
        assert_eq!(got.as_slice(), expected, "non-loan plan changed on {name}");
        assert!(fit.parts.iter().all(|p| p.host_partner().is_none()), "{name} set host_partner without a loan");
    }
}

#[test]
fn paired_plans_fit_and_keep_x_identical_to_00060954() {
    let form2 = eight_card_family(false).using_paired(true);
    let form1 = eight_card_family(true).using_paired(true);
    // Budgets where board P's loan fits across 10, 12, 16.9, and 31.7 GB (form 1 and form 2, 3/12/20/24 chats).
    // Updated for unified RAIL = 64 + 4092 * 23133 and unified `model::graph_bytes` = 128 MiB + 3.2 MiB/round.
    // Even when paired is on, board X keeps the exact same bytes and places as an unpaired build (verified directly below).
    #[allow(clippy::type_complexity)]
    let paired_cases: &[(bool, u8, u64, u64, u64, [u64; 20])] = &[
        (
            false, 3, 10_000_000_000,
            9_408_009_472, 345,
            [39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 44],
        ),
        (
            false, 3, 12_000_000_000,
            11_409_429_760, 322,
            [64, 64, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 62, 67],
        ),
        (
            false, 3, 16_900_000_000,
            16_310_867_200, 265,
            [119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 119, 125],
        ),
        (
            false, 3, 31_700_000_000,
            31_110_485_248, 94,
            [304, 294, 290, 290, 290, 290, 290, 290, 290, 290, 290, 290, 290, 290, 290, 290, 290, 290, 290, 290],
        ),
        (
            false, 12, 16_900_000_000,
            15_949_960_448, 300,
            [84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 84, 87],
        ),
        (
            false, 20, 16_900_000_000,
            15_623_607_552, 332,
            [56, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 52, 64],
        ),
        (
            false, 24, 16_900_000_000,
            15_462_700_288, 347,
            [37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37, 41],
        ),
        (
            false, 24, 31_700_000_000,
            30_262_318_336, 176,
            [224, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208, 208],
        ),
        (
            true, 3, 12_000_000_000,
            11_408_561_408, 337,
            [48, 48, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 48, 47, 48, 47, 47, 47, 48],
        ),
        (
            true, 3, 16_900_000_000,
            16_309_998_848, 280,
            [104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 104, 106],
        ),
        (
            true, 3, 31_700_000_000,
            31_109_616_896, 109,
            [288, 276, 275, 275, 275, 275, 275, 275, 275, 275, 275, 275, 275, 275, 275, 275, 275, 275, 275, 275],
        ),
        (
            true, 12, 16_900_000_000,
            15_949_092_096, 316,
            [74, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 80],
        ),
        (
            true, 20, 31_700_000_000,
            30_426_895_616, 175,
            [215, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209],
        ),
        (
            true, 24, 31_700_000_000,
            30_265_988_352, 191,
            [206, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193, 193],
        ),
    ];
    for &(is_form1, chats, room, x_here, x_width, x_places) in paired_cases {
        let fam = if is_form1 { &form1 } else { &form2 };
        let wishes = Wishes { chats: Some(chats), ..Wishes::default() };
        let fit = fam.fit(room, &wishes).unwrap_or_else(|e| panic!("paired form1={is_form1} chats={chats} room={room}: {e}"));
        // Directly confirm paired mode changes nothing in board X's VRAM plan.
        let mut mx_unpaired = Memory::new(
            &fam.images[0],
            pack::deepseek::DEFAULT_YP,
            524_288,
            chats,
            Some(Partner::Prefix(&fam.images[4], fam.panel_heads[4].clone())),
            false,
        );
        mx_unpaired.streams = Some(sweep::Space::new(&mut mx_unpaired.plan, 8));
        mx_unpaired.place(room, true, false, &mut None).unwrap();
        let x0_unpaired_places: Vec<u64> = mx_unpaired.stage.layers().map(|i| mx_unpaired.caches[&i].residents()).collect();
        assert_eq!(
            (mx_unpaired.plan.here, mx_unpaired.bank.map(|b| b.width), x0_unpaired_places.as_slice()),
            (x_here, Some(x_width), x_places.as_slice()),
            "paired X drifted from unpaired X on form1={is_form1} chats={chats} room={room}",
        );
        for (rank, p) in fit.parts[..4].iter().enumerate() {
            assert_eq!(
                (p.m.plan.here, p.m.bank.map(|b| b.width), board_slots(p).as_slice()),
                (x_here, Some(x_width), x_places.as_slice()),
                "paired X mismatch form1={is_form1} chats={chats} room={room} rank={rank}",
            );
        }
        let p4 = (&fit.parts[4].m.plan.here, fit.parts[4].m.bank.map(|b| b.width), board_slots(&fit.parts[4]));
        for p in &fit.parts[4..8] {
            assert!(p.m.bank.is_some() && p.m.borrow.is_some() && p.m.streams.is_some());
            assert!(p.m.plan.here <= room);
            assert_eq!((&p.m.plan.here, p.m.bank.map(|b| b.width), board_slots(p)), p4);
        }
    }
}

#[test]
fn memory_sweep_four_eight_and_twelve_cards_from_minimum_to_32_gb() {
    let source = json::parse(include_bytes!("../../tests/1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    let index = include_str!("../../tests/index.sha256").trim();
    let published = pack::deepseek::Choices::published();
    let limit = 32u64 << 30; // 34,359,738,368 bytes (covers both 32 GB and 32 GiB)

    // Sweep Memory::place in steps of UNIT (4,700,160 bytes) from stated minimum to 32 GiB.
    let sweep_board = |label: &str, mut m: Memory, grouped: bool, loan: Option<Spot>| {
        let base_here = m.plan.here;
        let base_fixed = m.plan.fixed.len();
        let base_kept = m.plan.kept.len();
        let base_weights = m.weights.clone();
        let needed = m.needed(grouped);
        assert!(needed < limit, "{label}: minimum {needed} exceeds 32 GiB");

        let reset = |m: &mut Memory| {
            m.panels = None;
            m.bank = None;
            m.prices = None;
            m.processor_mail = None;
            m.caches.clear();
            m.preload.clear();
            m.plan.here = base_here;
            m.plan.fixed.truncate(base_fixed);
            m.plan.kept.truncate(base_kept);
            m.weights = base_weights.clone();
        };

        // Stated minimum minus one byte must fail cleanly.
        let err = m.place(needed - 1, grouped, loan.is_some(), &mut None).unwrap_err();
        assert!(err.contains("short by 1 "), "{label}: unexpected error at needed-1: {err}");
        reset(&mut m);

        let mut prev_places = 0u64;
        let mut steps = 0usize;
        let mut room = needed;
        loop {
            let initial = m.place(room, grouped, loan.is_some(), &mut None).unwrap_or_else(|e| panic!("{label} failed at room={room} (step {steps}): {e}"));
            if let Some(directories) = loan {
                sweep::borrow(&mut m, directories, &initial[sweep::PARTNER]);
            }
            assert!(m.plan.here <= room, "{label} exceeded room at step {steps}: {} > {room}", m.plan.here);
            let sum: u64 = m.stage.layers().map(|i| m.caches.get(&i).map_or(0, |c| c.residents())).sum();
            assert!(sum >= prev_places, "{label} shrank total places at step {steps} (room={room}): {sum} < {prev_places}");
            if let Some(bank) = m.bank {
                for l in m.stage.layers() {
                    let got = m.caches.get(&l).map_or(0, |c| c.residents());
                    assert!(got >= crate::places::keep(m.stage.layers(), l, bank.width), "{label} layer {l} below keep");
                }
            }
            prev_places = sum;
            steps += 1;
            reset(&mut m);
            if room == limit {
                break;
            }
            room = (room + UNIT).min(limit);
        }
        assert!(steps > 3000, "{label}: expected >3000 UNIT steps, got {steps}");
    };

    // Four cards (1 board, layers 0..40): unpaired and grouped (pass = 32736) on form-2 and form-1 packs.
    for form1 in [false, true] {
        let img4 = |r: usize| {
            let rank = Rank::new(r, 4).unwrap();
            let mut h = Image::with_planes(&sizes, rank).unwrap().reserved_head(config.clone(), index).unwrap();
            if form1 {
                h.sizes.set("planes", 1);
                Image::of_head(&sizes, &h, &published).unwrap()
            } else {
                Image::with_planes(&sizes, rank).unwrap()
            }
        };
        let (img4_0, img4_1) = (img4(0), img4(1));
        assert_eq!(
            Memory::new(&img4_0, pack::deepseek::DEFAULT_YP, 524288, 3, None, false).needed(false),
            Memory::new(&img4_1, pack::deepseek::DEFAULT_YP, 524288, 3, None, false).needed(false),
        );
        let tag = if form1 { "4c_f1" } else { "4c_f2" };
        sweep_board(&format!("{tag}_unpaired"), Memory::new(&img4_1, pack::deepseek::DEFAULT_YP, 524288, 3, None, false), false, None);
        let mut m4g = Memory::new(&img4_1, pack::deepseek::DEFAULT_YP, 524288, 3, None, false);
        m4g.streams = Some(sweep::Space::new(&mut m4g.plan, 8));
        sweep_board(&format!("{tag}_grouped"), m4g, true, None);
    }

    // Eight cards (2 boards: X 0..20 grouped, P 20..40 unpaired and paired) on form-2 and form-1 packs.
    for form1 in [false, true] {
        let img = |r: usize| {
            let rank = Rank::new(r, 8).unwrap();
            let mut h = Image::with_planes(&sizes, rank).unwrap().reserved_head(config.clone(), index).unwrap();
            if form1 {
                h.sizes.set("planes", 1);
                Image::of_head(&sizes, &h, &published).unwrap()
            } else {
                Image::with_planes(&sizes, rank).unwrap()
            }
        };
        let (x1, p5) = (img(1), img(5));
        let p5_head = Arc::new(p5.reserved_head(config.clone(), index).unwrap());
        let tag = if form1 { "8c_f1" } else { "8c_f2" };

        let mut mx = Memory::new(&x1, pack::deepseek::DEFAULT_YP, 524288, 3, Some(Partner::Prefix(&p5, p5_head)), false);
        mx.streams = Some(sweep::Space::new(&mut mx.plan, 8));
        sweep_board(&format!("{tag}_X"), mx, true, None);

        sweep_board(&format!("{tag}_P_unpaired"), Memory::new(&p5, pack::deepseek::DEFAULT_YP, 524288, 3, None, false), false, None);

        let mut mp = Memory::new(&p5, pack::deepseek::DEFAULT_YP, 524288, 3, Some(Partner::Paired(&x1)), false);
        let dirs = sweep::reserve(&mut mp);
        sweep_board(&format!("{tag}_P_paired"), mp, true, Some(dirs));
    }

    // Twelve cards (3 boards, all experts resident): sweep stated minimum up to 32 GiB in UNIT steps.
    let heads12: Vec<_> = (0..12)
        .map(|r| Image::with_planes(&sizes, Rank::new(r, 12).unwrap()).unwrap().reserved_head(config.clone(), index).unwrap())
        .collect();
    let fam12 = DeepSeek::read(&heads12.iter().collect::<Vec<_>>()).unwrap().using_processor(false);
    for chats in [1u8, 3] {
        let wishes = Wishes { chats: Some(chats), ..Wishes::default() };
        let mut min12 = 0u64;
        let mut plan12 = Vec::with_capacity(12);
        for img in &fam12.images {
            let from = matches!(img.stage, Stage::P if img.planes()).then(|| Partner::Questions(&fam12.images[img.rank.index() % 4], 13, 8));
            let m = Memory::new(img, pack::deepseek::DEFAULT_YP, 524288, chats, from, false);
            assert!(!img.offloaded());
            plan12.push(m.plan.here);
            let part = Share::new(m, chats, &fam12.host, Eyes::None, Experts::Resident);
            min12 = min12.max(model::card_bytes(&part, img.rank.index(), 12).unwrap());
        }
        assert!(min12 < limit);
        assert!(fam12.fit(min12 - 1, &wishes).is_err());
        let fit_min = fam12.fit(min12, &wishes).unwrap_or_else(|e| panic!("12c chats={chats} failed at {min12}: {e}"));
        for (r, part) in fit_min.parts.iter().enumerate() {
            assert_eq!(part.m.plan.here, plan12[r]);
            assert!(part.m.plan.here <= min12);
            assert!(part.m.bank.is_none() && part.m.caches.is_empty());
        }
        let mut room = min12;
        let mut steps12 = 0usize;
        loop {
            assert!(plan12.iter().all(|&here| here <= room));
            steps12 += 1;
            if room == limit {
                break;
            }
            room = (room + UNIT).min(limit);
        }
        assert!(steps12 > 700, "12c chats={chats}: expected >700 UNIT steps from {min12} to {limit}, got {steps12}");
    }
}
