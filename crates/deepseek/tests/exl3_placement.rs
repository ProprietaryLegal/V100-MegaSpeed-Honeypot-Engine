// SPDX-License-Identifier: Apache-2.0
//! Eight-card resident mixed native (`words.rs`) + four-part EXL3 (`exl3-8r-v3`) placement test.

use deepseek::DeepSeek;
use model::{Family, Part, Wishes};
use pack::{Rank, deepseek::{Image, LayerExl3, Sizes, Stage}};
use std::collections::BTreeMap;
use units::Pos;

fn checkpoint() -> json::Object {
    let text = include_bytes!("1214.json");
    json::parse(text)
        .unwrap()
        .at("config")
        .object()
        .unwrap()
        .clone()
}

// Published V-8 40-layer partition: (native_count, exl3_held, [tr_words per TP4 rank]).
// Board 0 (L0..19): 3,952 native / 3,728 EXL3; Board 1 (L20..39): 3,497 native / 4,183 EXL3.
const V8_LAYERS: [(usize, usize, [usize; 4]); 40] = [
    (79, 305, [191139840, 191139840, 192430080, 192430080]),
    (140, 244, [177192960, 177192960, 177070080, 177070080]),
    (131, 253, [181555200, 181555200, 181002240, 181002240]),
    (130, 254, [173035520, 173035520, 172933120, 172933120]),
    (147, 237, [168284160, 168284160, 170680320, 170680320]),
    (162, 222, [163450880, 163450880, 161873920, 161873920]),
    (146, 238, [169820160, 169820160, 170434560, 170434560]),
    (181, 203, [147066880, 147066880, 146186240, 146186240]),
    (177, 207, [151408640, 151408640, 151060480, 151060480]),
    (199, 185, [135659520, 135659520, 135290880, 135290880]),
    (225, 159, [115998720, 115998720, 115138560, 115138560]),
    (232, 152, [110223360, 110223360, 110776320, 110776320]),
    (254, 130, [99676160, 99676160, 96993280, 96993280]),
    (246, 138, [99328000, 99328000, 99368960, 99368960]),
    (262, 122, [87511040, 87511040, 84275200, 84275200]),
    (228, 156, [108236800, 108236800, 107970560, 107970560]),
    (264, 120, [81920000, 81920000, 82677760, 82677760]),
    (275, 109, [73277440, 73277440, 72151040, 72151040]),
    (251, 133, [90316800, 90316800, 89763840, 89763840]),
    (223, 161, [108441600, 108441600, 107950080, 107950080]),
    (131, 253, [175718400, 175718400, 174489600, 174489600]),
    (150, 234, [159027200, 159027200, 159109120, 159109120]),
    (152, 232, [152678400, 152678400, 152555520, 152555520]),
    (172, 212, [133222400, 133222400, 134778880, 134778880]),
    (175, 209, [134123520, 134123520, 133693440, 133693440]),
    (144, 240, [148275200, 148275200, 147189760, 147189760]),
    (188, 196, [120975360, 120975360, 122511360, 122511360]),
    (184, 200, [123453440, 123453440, 122060800, 122060800]),
    (206, 178, [110735360, 110735360, 110632960, 110632960]),
    (206, 178, [106004480, 106004480, 105041920, 105041920]),
    (189, 195, [114974720, 114974720, 116162560, 116162560]),
    (206, 178, [102891520, 102891520, 101888000, 101888000]),
    (204, 180, [105246720, 105246720, 103956480, 103956480]),
    (221, 163, [92241920, 92241920, 94658560, 94658560]),
    (230, 154, [86609920, 86609920, 88309760, 88309760]),
    (198, 186, [103464960, 103464960, 102973440, 102973440]),
    (205, 179, [101335040, 101335040, 100679680, 100679680]),
    (127, 257, [182456320, 182456320, 184340480, 184340480]),
    (120, 264, [178626560, 178626560, 176558080, 176558080]),
    (89, 295, [200867840, 200867840, 199106560, 199106560]),
];

fn specs_for(rank: Rank) -> BTreeMap<usize, LayerExl3> {
    let lane = rank.index() % 4;
    let stage = Stage::of(rank).unwrap();
    stage
        .layers()
        .map(|i| {
            let (native, held, words) = V8_LAYERS[i];
            (i, LayerExl3 { native, held, tr_words: words[lane] })
        })
        .collect()
}

#[test]
fn eight_card_resident_exl3_fits_four_524k_chats_without_host_experts() {
    let source = checkpoint();
    let sizes = Sizes::read(&source).unwrap();
    let digest = include_str!("index.sha256").trim();

    let total_native: usize = V8_LAYERS.iter().map(|l| l.0).sum();
    let total_exl3: usize = V8_LAYERS.iter().map(|l| l.1).sum();
    assert_eq!((total_native, total_exl3), (7449, 7911));

    // Build all eight rank heads and round-trip through Family::read.
    let heads: Vec<_> = (0..8)
        .map(|r| {
            let rank = Rank::new(r, 8).unwrap();
            let image = Image::with_exl3(&sizes, rank, specs_for(rank)).unwrap();
            assert!(image.planes());
            assert!(!image.offloaded(), "resident EXL3 pack must not offload experts to host");
            let head = image.reserved_head(source.clone(), digest).unwrap();
            image.verify(&head).unwrap();
            head
        })
        .collect();

    let family = DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap();
    // Resident packs have no host expert tables, so multiple 8-card teams are allowed.
    family.check_cards(8).unwrap();
    family.check_cards(16).unwrap();
    let direct = DeepSeek::with_exl3(&source, specs_for).unwrap();
    assert!(direct.with_processor(true).is_err(), "resident EXL3 pack computes every expert on cards");

    // Host pinned bytes: stage rails + receipts (16 * 94,660,352 + 8 * 4 * 256 = 1,514,573,824 B)
    // + assist::HOST (24 * (1,023 * 10,240 + 256) = 251,418,624 B) = 1,765,992,448 B,
    // aligned to 4 KiB (1,765,994,496 B), plus the words' table (129,280 * 5,120 * 2 = 1,323,827,200 B)
    // = 3,089,821,696 B (no routed host table).
    let table_bytes = 129_280u64 * 5120 * 2;
    let shuttles_and_assist: u64 = {
        let rail = 64 + 4092 * 23133;
        let bank = (rail + 255) & !255;
        let shuttles = 4 * 4 * bank + 8 * 4 * 256;
        let assist = 24 * (1023 * 10240 + 256);
        shuttles + assist
    };
    let expected_host = shuttles_and_assist.next_multiple_of(4096) + table_bytes;
    assert_eq!(expected_host, 3_089_821_696);
    assert_eq!(family.host_bytes(), expected_host);

    // Fit four chats of 524,288 tokens on 32,290 MiB V100 cards (also audits all 40 layers' CrewSix, CrewEight & Exl3Read).
    let room = 32_290u64 << 20;
    let wishes = Wishes {
        chats: Some(4),
        longest: Some(Pos(524_288)),
        ..Wishes::default()
    };
    let fit = family.fit(room, &wishes).unwrap();
    assert_eq!(fit.parts.len(), 8);
    assert_eq!(fit.settings.slots, 4);
    assert_eq!(fit.settings.longest, Pos(524_288));
    // Resident EXL3 keeps guesses_on=false (measured -1.5% on two boards) and enables 8-row multi-chat rounds.
    assert!(!desk::Model::guesses_on(&fit.batching));
    assert_eq!(desk::Model::multi_write_rows(&fit.batching), 8);
    // Resident EXL3 stays Ending::Exact: a 2,000-word prompt reads with Depth::All, never Depth::Alone, and does not group.
    let reading = desk::Reading { began: Pos::ZERO, at: Pos::ZERO, end: Pos(2000), every_row: false, from_edge: true };
    assert!(desk::Model::group(&fit.batching, &reading).is_none());
    assert_eq!(desk::Model::next_chunk(&fit.batching, &reading).depth, desk::Depth::All);

    let mut board_max = [0u64; 2];
    for (r, part) in fit.parts.iter().enumerate() {
        let used = part.plan().here;
        assert!(used <= room, "rank {r} exceeds room: {used} > {room}");
        board_max[r / 4] = board_max[r / 4].max(used);
        // Every card gets the 1,323,827,200 B words' table back; rank 0 fills the standalone host front.
        assert_eq!(part.away().bytes(), table_bytes);
        assert_eq!(part.host_range(), (r == 0).then_some(0..expected_host));
        assert_eq!(part.host_alone(), None);
        assert_eq!(runner::host_span(part.plan()).unwrap(), expected_host);
        if r == 0 {
            assert_eq!(part.host_homes().unwrap(), [(expected_host, vec![]), (0, vec![]), (0, vec![])]);
        }
        // Verify no host expert table exists in kept spots.
        for spot in &part.plan().kept {
            if spot.on == model::On::Host {
                assert!(
                    spot.end() <= expected_host,
                    "rank {r} maps unexpected host bytes past rails/receipts and words' table: {:?}",
                    spot
                );
            }
        }
    }
    eprintln!(
        "8-card resident EXL3 (4 x 524,288): board 0 max = {} B ({:.1} MiB, +{:.1} MiB), board 1 max = {} B ({:.1} MiB, +{:.1} MiB)",
        board_max[0],
        board_max[0] as f64 / (1u64 << 20) as f64,
        (room - board_max[0]) as f64 / (1u64 << 20) as f64,
        board_max[1],
        board_max[1] as f64 / (1u64 << 20) as f64,
        (room - board_max[1]) as f64 / (1u64 << 20) as f64,
    );

    // Freeing 1,323,827,200 B (1,262.5 MiB) per card adds room for more chats:
    // Board 0 slot = 296,747,008 B (283.0 MiB) at 524K, 576,716,800 B (550.0 MiB) at 1M;
    // Board 1 slot = 198,705,152 B (189.5 MiB) at 524K, 385,351,680 B (367.5 MiB) at 1M.
    // A start also takes, behind the plan of the first card, the stage packet (94,660,300 B), four rooms for the n-gram rows (103,707,648 B) and the probe's 1,024 B, up to whole
    // pages of 2 MiB (`model::block_bytes`), plus the unified recorded-graph reserve (`model::graph_bytes`: 128 MiB + 3.2 MiB/round above `bare.room()`/`V100`,
    // matching 408 MiB + 3.2 MiB/round against 32,494 MiB in `answers/graph-mem2.txt`).
    // On both 33,775,157,248 B (32,210.5 MiB) and 32,290 MiB (33,858,519,040 B) that fits 4 chats at 1M and 7 chats at 524K.
    for (budget, longest, max_chats) in [
        (33_775_157_248u64, 1_048_576u32, 4u8),
        (33_775_157_248u64, 524_288u32, 7u8),
        (32_290u64 << 20, 1_048_576u32, 4u8),
        (32_290u64 << 20, 524_288u32, 7u8),
    ] {
        let ok = Wishes { chats: Some(max_chats), longest: Some(Pos(longest)), ..Wishes::default() };
        let over = Wishes { chats: Some(max_chats + 1), longest: Some(Pos(longest)), ..Wishes::default() };
        assert!(family.fit(budget, &ok).is_ok(), "{max_chats} x {longest} must fit in {budget}");
        let err = family.fit(budget, &over).err().expect("over-budget chat count must be refused");
        assert!(err.contains(&format!("at most {max_chats} chats fit")), "{err}");
    }

    // Before freeing `embed` (`budget - table_bytes`), 4 chats of 524K did not fit on a V100.
    for budget in [33_775_157_248u64, 32_290u64 << 20] {
        let old = budget - table_bytes;
        assert!(
            family.fit(old, &Wishes { chats: Some(4), longest: Some(Pos(524_288)), ..Wishes::default() }).is_err(),
            "budget={budget}: 4 x 524K must not fit before freeing embed"
        );
    }
}

#[test]
fn resident_exl3_rejects_bad_layer_specs() {
    let source = checkpoint();
    let sizes = Sizes::read(&source).unwrap();
    let r0 = Rank::new(0, 8).unwrap();

    // Wrong card count (4 or 12).
    assert!(Image::with_exl3(&sizes, Rank::new(0, 4).unwrap(), BTreeMap::new()).is_err());
    assert!(Image::with_exl3(&sizes, Rank::new(0, 12).unwrap(), BTreeMap::new()).is_err());

    // Wrong sum (native + held != 384).
    let mut bad = specs_for(r0);
    bad.get_mut(&0).unwrap().native += 1;
    assert!(Image::with_exl3(&sizes, r0, bad).is_err());

    // Zero trellis words.
    let mut bad = specs_for(r0);
    bad.get_mut(&0).unwrap().tr_words = 0;
    assert!(Image::with_exl3(&sizes, r0, bad).is_err());

    // Missing layer.
    let mut bad = specs_for(r0);
    bad.remove(&19);
    assert!(Image::with_exl3(&sizes, r0, bad).is_err());
}
