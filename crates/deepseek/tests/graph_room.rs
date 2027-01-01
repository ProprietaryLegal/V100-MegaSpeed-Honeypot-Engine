// SPDX-License-Identifier: Apache-2.0
//! Card memory checks for recorded CUDA graphs across twelve-, eight- and four-card DeepSeek layouts.

use deepseek::DeepSeek;
use desk::Model;
use model::{Family, Wishes};
use pack::{Rank, deepseek::{Image, LayerExl3, Sizes, Stage}};
use units::Pos;

/// Standard 32 GB V100 check room (`honeypot::options::V100`).
const V100: u64 = 33_775_157_248;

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

fn checkpoint() -> json::Object {
    json::parse(include_bytes!("1214.json"))
        .unwrap()
        .at("config")
        .object()
        .unwrap()
        .clone()
}

fn exl3_family() -> DeepSeek {
    let cfg = checkpoint();
    DeepSeek::with_exl3(&cfg, |rank: Rank| {
        let lane = rank.index() % 4;
        let stage = Stage::of(rank).unwrap();
        stage
            .layers()
            .map(|i| {
                let (native, held, words) = V8_LAYERS[i];
                (i, LayerExl3 { native, held, tr_words: words[lane] })
            })
            .collect()
    })
    .unwrap()
}

fn offloaded_family(cards: usize) -> DeepSeek {
    let cfg = checkpoint();
    let sizes = Sizes::read(&cfg).unwrap();
    let digest = include_str!("index.sha256").trim();
    let heads: Vec<_> = (0..cards)
        .map(|r| {
            Image::with_planes(&sizes, Rank::new(r, cards).unwrap())
                .unwrap()
                .reserved_head(cfg.clone(), digest)
                .unwrap()
        })
        .collect();
    DeepSeek::read(&heads.iter().collect::<Vec<_>>())
        .unwrap()
        .using_processor(false)
}

#[test]
fn eight_card_exl3_accepts_five_six_seven_and_refuses_eight_naming_seven() {
    let family = exl3_family();
    for room in [V100, 32_290u64 << 20] {
        // 1..=5 chats fit with two-board attention assist enabled.
        for chats in [1u8, 3, 4, 5] {
            let w = Wishes { chats: Some(chats), longest: Some(Pos(524_288)), ..Wishes::default() };
            let fit = family
                .fit(room, &w)
                .unwrap_or_else(|e| panic!("room={room} {chats} x 524,288 must fit: {e}"));
            assert!(fit.batching.lends(), "room={room} {chats} x 524,288 must keep two-board assist");
            model::check_room(&fit.parts, room).unwrap();
        }
        // 6 chats fall back to the smaller room without two-board assist so they run instead of OOMing at start.
        // 7 chats also fit without two-board assist.
        for chats in [6u8, 7] {
            let w = Wishes { chats: Some(chats), longest: Some(Pos(524_288)), ..Wishes::default() };
            let fit = family
                .fit(room, &w)
                .unwrap_or_else(|e| panic!("room={room} {chats} x 524,288 must fit via fallback: {e}"));
            assert!(!fit.batching.lends(), "room={room} {chats} x 524,288 must fall back to smaller room");
            model::check_room(&fit.parts, room).unwrap();
        }
        // 8 chats are refused with a line naming 7.
        let bad8 = Wishes { chats: Some(8), longest: Some(Pos(524_288)), ..Wishes::default() };
        let err = family
            .fit(room, &bad8)
            .err()
            .unwrap_or_else(|| panic!("room={room}: 8 x 524,288 must be refused"));
        assert!(
            err.contains("at most 7 chats fit"),
            "room={room}: refusal must name 7 chats, got: {err}"
        );
    }
}

#[test]
fn unified_graph_bytes_accepts_twelve_eight_ram_and_four_card_builds() {
    use model::Part;
    let cfg = checkpoint();
    // Twelve cards with 8 chats of 524,288 words fits (including with 138 recorded rounds).
    let f12 = DeepSeek::with_planes(&cfg).unwrap();
    let w12 = Wishes { chats: Some(8), longest: Some(Pos(524_288)), ..Wishes::default() };
    let fit12 = f12
        .fit(V100, &w12)
        .expect("12-card planes 8 x 524,288 must fit on a 32 GB V100");
    assert!(fit12.parts[0].graph_bytes() > 0, "12-card must use the unified graph_bytes rule");
    model::check_room(&fit12.parts, V100).unwrap();
    for (rank, part) in fit12.parts.iter().enumerate() {
        let with_138 = model::block_bytes(part, rank, 12).unwrap() + model::graph_bytes(138);
        assert!(with_138 <= V100, "12-card rank {rank} with 138 rounds ({with_138}) exceeds V100 ({V100})");
    }

    // Eight cards offloaded with 3 chats of 524,288 words fits under the unified rule.
    let f8_ram = offloaded_family(8);
    let w8_ram = Wishes { chats: Some(3), longest: Some(Pos(524_288)), ..Wishes::default() };
    let fit8_ram = f8_ram
        .fit(V100, &w8_ram)
        .expect("8-card offloaded 3 x 524,288 must fit on a 32 GB V100");
    assert!(fit8_ram.parts[0].graph_bytes() > 0, "8-card RAM must use the unified graph_bytes rule");
    model::check_room(&fit8_ram.parts, V100).unwrap();

    // Four cards offloaded with 3 chats of 524,288 words fits under the unified rule.
    let f4 = offloaded_family(4);
    let w4 = Wishes { chats: Some(3), longest: Some(Pos(524_288)), ..Wishes::default() };
    let fit4 = f4.fit(V100, &w4).expect("4-card offloaded 3 x 524,288 must fit on a 32 GB V100");
    assert!(fit4.parts[0].graph_bytes() > 0, "4-card RAM must use the unified graph_bytes rule");
    model::check_room(&fit4.parts, V100).unwrap();

    // Every build refuses a room equal to block_bytes alone (graph_bytes is always enforced).
    for (label, parts, cards) in [
        ("12-card NVFP4", &fit12.parts, 12usize),
        ("8-card RAM", &fit8_ram.parts, 8),
        ("4-card RAM", &fit4.parts, 4),
    ] {
        let max_block = parts
            .iter()
            .enumerate()
            .map(|(r, p)| model::block_bytes(p, r, cards).unwrap())
            .max()
            .unwrap();
        assert!(
            model::check_room(parts, max_block).is_err(),
            "{label}: check_room must refuse room == block_bytes alone ({max_block})"
        );
    }
    let f8_exl3 = exl3_family();
    let w_exl3 = Wishes { chats: Some(7), longest: Some(Pos(524_288)), ..Wishes::default() };
    let fit7 = f8_exl3.fit(V100, &w_exl3).unwrap();
    let max_block = fit7
        .parts
        .iter()
        .enumerate()
        .map(|(r, p)| model::block_bytes(p, r, 8).unwrap())
        .max()
        .unwrap();
    assert!(
        f8_exl3.fit(max_block, &w_exl3).is_err(),
        "8-card EXL3: room equal to 7-chat block_bytes alone ({max_block}) must be refused"
    );
}
