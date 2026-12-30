// SPDX-License-Identifier: Apache-2.0
//! The plan of a card and the steps of every recorded round, for the model as Meta published it.

use desk::{Chunk, Draw, Order, PageNo, Pages, Prompt, Round, Tables};
use doors::{Launch, On, Spot};
use layers::dice::Route;
use json::Value;
use model::{Family, Letter, Part, Step, Wishes, audit};
use muse::{Asks, FAMILY, Look, Muse, Need, Pages as Counts, Shape, Share};
use pack::{Head, Layout, Rank, Weight};
use units::*;

#[path = "checks/card.rs"]
mod card;
#[path = "checks/plan.rs"]
mod plan;

/// From `config.json` of Muse-Glimmer-1.5-30B-NVFP4 (`text_config`), with the number of words filled up to panels of 256, as the packer does.
fn sizes() -> json::Object {
    let every_fourth = |all: &str, window: &str| (0..52).map(|k| if k % 4 == 3 { all } else { window }).collect::<Vec<_>>().join(",");
    let text = format!(
        r#"{{"head_dim": 128, "hidden_size": 6656, "intermediate_size": 19968, "num_attention_heads": 32, "num_key_value_heads": 2, "num_hidden_layers": 52,
        "vocab_size": 202048, "padded_vocab_size": 202240, "max_position_embeddings": 1048576, "sliding_window": 2048, "rms_norm_eps": 1e-05, "post_norm_eps": 1e-08,
        "qk_scale_factor": 3.87, "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0, "rope_parameters": {{"rope_theta": 500000.0, "rope_type": "default"}},
        "layer_types": [{}], "layer_rope_theta": [{}]}}"#,
        every_fourth("\"full_attention\"", "\"sliding_attention\""),
        every_fourth("0", "500000.0"),
    );
    let Value::Object(sizes) = json::parse(text.as_bytes()).unwrap() else { panic!("not an object") };
    sizes
}

/// A pack's head: the matrices of one multiply behind each other, codes first, then scales; everything at multiples of 256.
fn head() -> Head {
    let mut tensors: Vec<Weight> = vec![];
    let mut end = 0usize;
    let mut add = |name: String, layout: Layout, shape: Vec<usize>, bytes: usize| {
        let offset = end.next_multiple_of(256);
        tensors.push(Weight { name, layout, shape, offset, bytes });
        end = offset + bytes;
    };
    let mut scale = 0.0;
    let mut matrices = |names: &[(String, usize, usize)], rows: bool| {
        for (name, n, k) in names {
            scale += 0.001;
            let layout = if rows { Layout::Nvfp4Rows { global_scale: scale } } else { Layout::Qpn2 { global_scale: scale } };
            add(name.clone(), layout, vec![*n, *k], n * k / 2);
        }
        for (name, n, k) in names {
            add(format!("{name}_scale"), if rows { Layout::Nvfp4RowsScales } else { Layout::Qpn2Scales }, vec![*n, k / 16], n * k / 16);
        }
    };
    matrices(&[("embed_tokens.weight".into(), 202_240, 6656)], true);
    for k in 0..52 {
        let name = |part: &str, n, w| (format!("layers.{k}.{part}.weight"), n, w);
        matrices(&[name("self_attn.q_proj", 4096, 6656), name("self_attn.gate_proj", 4096, 6656), name("self_attn.k_proj", 256, 6656), name("self_attn.v_proj", 256, 6656)], false);
        matrices(&[name("self_attn.o_proj", 6656, 4096)], false);
        matrices(&[name("mlp.gate_proj", 19_968, 6656), name("mlp.up_proj", 19_968, 6656)], false);
        matrices(&[name("mlp.down_proj", 6656, 19_968)], false);
    }
    matrices(&[("lm_head.weight".into(), 202_240, 6656)], false);
    let norms = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"];
    for name in (0..52).flat_map(|k| norms.map(|norm| format!("layers.{k}.{norm}.weight"))).chain(["norm.weight".into()]) {
        add(name, Layout::Fp16, vec![6656], 13_312);
    }
    Head {
        family: FAMILY.into(),
        sizes: sizes(),
        rank: Rank::new(0, 1).unwrap(),
        drafter: None,
        pictures: false,
        tokenizer: "tokenizer.json".into(),
        chat_form: "chat_template.jinja".into(),
        fingerprint: "0".repeat(64),
        data_bytes: end.next_multiple_of(2 << 20),
        tensors,
        crc32c: vec![],
    }
}

const COUNTS: Counts = Counts { common: 1000, window: 300 };

#[test]
fn a_window_pool_must_hold_a_chat_and_fit_its_page_count() {
    let model = Muse::read(&[&head()]).unwrap();
    let need = Need { longest: Pos(16_000), chats: 1, pass: 4096 };
    assert!(model.pages(32 << 30, 0, need).is_err());
    assert!(model.pages(32 << 30, u32::MAX, need).is_err());
}

fn share() -> Share {
    Muse::read(&[&head()]).unwrap().share(COUNTS, Need { longest: Pos(16_000), chats: 2, pass: 4096 }).unwrap()
}

fn look(line: u8, rows: i32, length: i32) -> Look {
    Look { line, rows, length, gone: 0 }
}

/// What is on the card before a round: every weight to the byte, tables, pages, the letter, what was written at the start.
fn given(share: &Share) -> Vec<Spot> {
    let plan = share.plan();
    let weights = head().tensors.into_iter().map(|w| Spot { on: On::Here, at: w.offset as u64, bytes: w.bytes as u64 });
    weights.chain(plan.kept.iter().copied()).chain(plan.fixed.iter().map(|(spot, _)| *spot)).collect()
}

#[test]
fn the_card_is_divided_as_the_arithmetic_says() {
    let muse = Muse::read(&[&head()]).unwrap();
    // a common page: 13 layers, 16 rows, K and V, 2 heads of 128 half numbers; a page of the window: 39 layers
    let (common, window) = (13 * 16 * 2 * 2 * 128 * 2, 39 * 16 * 2 * 2 * 128 * 2);
    assert_eq!((common, window), (212_992, 638_976));
    let share = share();
    let pools = 1000 * common + 300 * window;
    let rest = share.plan().here - head().data_bytes as u64 - pools;
    // a pass of 4,096 rows, in half precision: the rows and what goes past them, three times the queries' 4,096, K and V, the MLP's 19,968;
    // then the angles of each row; and for 64 rows the scores of all words, the best 64 of each of their 50 parts, the rows that ask, and the work space of attention;
    // and for 80 rows six sums of each of the 6,656 columns of O or down
    let extra = 20 * 1_048_576 + 64 * (25_256 + 4 + 12 + 168);
    // One third each of gate and up, expanded weights and unrounded results.
    let slab = 2 * (19_968 / 3) * (6656 * 2 + 4096 * 4);
    let idle = 2 * 4096 * (3 * 4096 + 2 * 256) + 64 * (2 * 202_240 + 4 * 85_760);
    assert_eq!(slab - idle, 242_614_272);
    let places = slab - idle + extra + 2 * 4096 * (2 * 6656 + 3 * 4096 + 2 * 256 + 19_968) + 4 * 4096 * 128 + 64 * (2 * 202_240 + 8 * 50 * 64 + 2 * 6656 + 4 * 85_760) + 80 * 6 * 6656 * 4;
    assert!((places..places + (1 << 20)).contains(&rest), "{rest} bytes beside weights and pages, {places} by the arithmetic");

    // a V100 with 32 GB has 34,089,730,048 bytes; some 300 MB of them are the driver's
    let room = 34_089_730_048 - (300 << 20);
    let need = Need { longest: Pos(1 << 20), chats: 16, pass: 4096 };
    let pages = muse.pages(room, 16, need).unwrap();
    // each window may begin in the middle of a page and has a group behind it; and one pass is read for all of them
    assert_eq!(pages.window, 16 * 130 + 256);
    // two sets of tables, each with a line for 65,536 pages for every chat and for whoever is alone
    let tables = 2 * 17 * 4 * 65_536;
    let left = room - (512 << 20) - share.plan().weights.bytes - places - tables - u64::from(pages.common) * common - u64::from(pages.window) * window;
    assert!(left < 4 << 20, "{left} bytes are left over");
    assert!(pages.common * 16 > 1_100_000, "{pages:?}");
    // 27.9 billion weights at half a byte and a 16th are 15.7 GB: a card with 16 GB has no room for chats beside them
    assert!((15_600_000_000..15_800_000_000).contains(&share.plan().weights.bytes));
    assert!(muse.pages(16 << 30, 16, need).unwrap_err().contains("are free on the card"));
    // a 512-row pass needs no expanded matrix and saves seven eighths of the row storage and window pages
    let shorter = muse.pages(room, 16, Need { pass: 512, ..need }).unwrap();
    let spared = slab - idle + 7 * (2 * 4096 * (2 * 6656 + 3 * 4096 + 2 * 256 + 19_968) + 4 * 4096 * 128) / 8 + (256 - 32) * window;
    assert_eq!(shorter.window, 16 * 130 + 32);
    assert!((spared / common - 1..=spared / common + 1).contains(&u64::from(shorter.common - pages.common)));

    // and what it tells the desk
    let wishes = Wishes { longest: Some(Pos(100_000)), windows: Some(16), ..Wishes::default() };
    let fit = muse.fit(room, &wishes).unwrap();
    assert_eq!(fit.batching.drafts[0], Rows(7), "a singleton form may fill a group without a draft model");
    assert_eq!((fit.parts.len(), fit.settings.longest, fit.settings.slots, fit.batching.common, fit.words), (1, Pos(100_000), 16, pages.common, 202_048));
    assert_eq!(muse.fit(room, &Wishes { longest: Some(Pos(2_000_000)), ..wishes }).err().unwrap(), "chats of 2000000 words; there is room for 1048576");
    assert!(muse.fit(room, &Wishes { chats: Some(0), ..wishes }).is_err() && muse.fit(room, &Wishes { chats: Some(65), ..wishes }).is_err());
}

/// Steps of a round: the first norm; Q to V, attention, O, norm, gate and up, down, norm in every layer; the scores and the best of them.
const WHOLE: usize = 1 + 52 * 7 + 2;

#[test]
fn every_round_reads_only_what_is_there() {
    let share = share();
    let given = given(&share);
    let shapes = share.recorded();
    // one row that asks is both the last and all of them
    assert_eq!(shapes.len(), 8 * 3 - 1);
    let mut tails = std::collections::HashMap::new();
    for shape in share.others() {
        if let Some((_, Some(n))) = share.drawing(&shape) {
            assert!(tails.insert(n, share.draw_steps(&shape)).is_none());
        }
    }
    assert_eq!(tails.len(), 16);
    for body in &shapes {
        let Shape::Alone { rows, asks, drafts, .. } = *body else { panic!() };
        if asks == Asks::Nobody { continue }
        for route in [Route::Bounded, Route::Full] {
            let base = Shape::Alone { rows, asks, route, drafts };
            let scored = Shape::Scored { base: Box::new(base.clone()), changes: 5, masks: 1, logs: 1 };
            for shape in [base, scored] {
                let (key, index) = share.drawing(&shape).unwrap();
                assert_eq!(&key, body);
                let mut joined = share.steps(&key);
                joined.extend(index.map_or_else(|| share.draw_steps(&shape), |n| tails[&n].clone()));
                assert_eq!(joined, share.steps(&shape));
            }
        }
    }
    let pass = |chats: &[(u8, i32)], asks: &[i32]| Shape::Pass { chats: chats.iter().map(|(line, rows)| look(*line, *rows, 5000)).collect(), asks: asks.into(), route: Route::Greedy, drafts: muse::Proposal::None };
    let groups = |asks: &[i32]| Shape::Groups { rows: 20, groups: 3, asks: asks.into(), route: Route::Greedy, drafts: muse::Proposal::None };
    // rows that nobody asks about are done with their last keys and values; a word is drawn in two steps from the best 64 of each part, in one from all scores
    let expected = |shape: &Shape| {
        let drawn = match shape.route() {
            Route::Greedy => 0,
            Route::Bounded => 2,
            Route::Full => 1,
        };
        drawn + match shape {
            Shape::Tower(_) | Shape::Pictures { .. } => unreachable!("local text round"),
            Shape::Scored { changes: 0, logs: 0, .. } => WHOLE + 1,
            Shape::Scored { .. } => WHOLE + 3,
            Shape::Alone { asks: Asks::Nobody, .. } => WHOLE - 2 - 5,
            Shape::Alone { .. } => WHOLE,
            Shape::Groups { asks, .. } if asks.is_empty() => WHOLE - 2 - 5,
            Shape::Groups { rows, asks, .. } if asks.len() == *rows as usize || asks.len() == 1 => WHOLE,
            // the rows that ask are brought together first
            Shape::Groups { asks, .. } => WHOLE + asks.len(),
            // keys and values are kept in a step of their own, and each chat looks alone
            Shape::Pass { chats, asks, .. } => match asks.len() {
                0 => WHOLE + 51 * chats.len() - 2 - 5,
                1 => WHOLE + 51 * chats.len() + 1,
                many => WHOLE + 52 * chats.len() + many,
            },
        }
    };
    let more = [
        groups(&[]),
        groups(&[19]),
        groups(&[4, 19]),
        pass(&[(1, 65)], &[]),
        pass(&[(1, 1000), (0, 24)], &[999]),
        pass(&[(1, 1000), (0, 24)], &[1023]),
        pass(&[(1, 1000), (0, 24)], &[999, 1023]),
    ];
    for shape in shapes.iter().chain(&share.others()).chain(&more) {
        let steps = share.steps(shape);
        assert_eq!(steps.len(), expected(shape), "{shape:?}");
        audit(&steps, &given).unwrap_or_else(|why| panic!("{shape:?}: {why}"));
    }
    // and it is seen when one of the first steps is missing, or a weight
    let steps = share.steps(&shapes[0]);
    let without = |k: usize| steps.iter().enumerate().filter(|(n, _)| *n != k).map(|(_, step)| *step).collect::<Vec<_>>();
    for missing in 0..3 {
        audit(&without(missing), &given).unwrap_err();
    }
    for missing in [0, 1, 2, 3, 100, 800] {
        let given: Vec<_> = given.iter().enumerate().filter(|(n, _)| *n != missing).map(|(_, spot)| *spot).collect();
        audit(&share.steps(&shapes[1]), &given).unwrap_err();
    }
}

fn names(steps: &[Step]) -> Vec<&'static str> {
    steps.iter().map(|step| if let Step::Run(launch) = step { launch.name() } else { "copy" }).collect()
}

#[test]
fn layers_take_their_turn_and_the_last_row_asks() {
    let share = share();
    let steps = share.steps(&Shape::Alone { rows: 5, asks: Asks::Last, route: Route::Greedy, drafts: muse::Proposal::None });
    let names = names(&steps);
    let looks: Vec<_> = names.iter().filter(|name| name.starts_with("attention")).copied().collect();
    assert_eq!(looks[..8], ["attention_round_window", "attention_round_window", "attention_round_window", "attention_round_all"].repeat(2));
    assert_eq!((looks.len(), looks.iter().filter(|name| **name == "attention_round_all").count()), (52, 13));
    let [.., Step::Run(Launch::NormSandwich(last)), Step::Run(Launch::MultiplyPlain(scores)), Step::Run(Launch::HeadCapped(best))] = &steps[..] else { panic!("{names:?}") };
    assert!(!last.next_gemma && last.next == share.memory().last_norm);
    assert_eq!((last.rows, scores.rows, scores.input.at, best.rows), (1, 1, share.memory().work.hidden.at + 4 * 13_312, 1));
    // every layer has keys and values of its own
    let mut keys: Vec<_> = steps.iter().filter_map(|step| match step {
        Step::Run(Launch::AttentionRoundWindow(look)) => Some(look.keys),
        Step::Run(Launch::AttentionRoundAll(look)) => Some(look.keys),
        _ => None,
    }).collect();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), 52);
}

#[test]
fn in_a_pass_each_chat_looks_at_its_own_pages_and_only_one_row_goes_to_the_end() {
    let share = share();
    let steps = share.steps(&Shape::Pass { chats: vec![look(1, 1000, 3000), look(0, 24, 24)], asks: vec![999], route: Route::Greedy, drafts: muse::Proposal::None });
    let memory = share.memory();
    let looks: Vec<_> = steps.iter().filter_map(|step| match step {
        Step::Run(Launch::AttentionPromptWindow(look)) => Some((look.table, look.length, look.rows, look.q, look.output)),
        Step::Run(Launch::AttentionPromptAll(look)) => Some((look.table, look.length, look.rows, look.q, look.output)),
        _ => None,
    }).collect();
    assert_eq!(looks.len(), 51 * 2 + 1);
    // the line of slot 1 for the first chat, that of slot 0 for the second, whose rows stand behind the 1,000 of the first
    let row = |place: Spot, from: u64, rows: u64| place.part(from * 8192, rows * 8192);
    let (first, second) = (memory.sheet.length.part(0, 4), memory.sheet.length.part(4, 4));
    assert_eq!(looks[0], (memory.window_tables.lines[1].spot, first, 1000, row(memory.work.q, 0, 1000), row(memory.work.seen, 0, 1000)));
    assert_eq!(looks[1], (memory.window_tables.lines[0].spot, second, 24, row(memory.work.q, 1000, 24), row(memory.work.seen, 1000, 24)));
    assert_eq!(looks[6], (memory.common_tables.lines[1].spot, first, 1000, row(memory.work.q, 0, 1000), row(memory.work.seen, 0, 1000)));
    assert_eq!(looks[102], (memory.common_tables.lines[1].spot, first, 1, row(memory.work.q, 999, 1), row(memory.work.seen, 999, 1)));
    // many rows go through the multiplies for many, the last row through those for a few
    let names = names(&steps);
    assert_eq!(names[..6], ["norm_first", "multiply_tall_split", "attention_keep_window", "attention_prompt_window", "attention_prompt_window", "multiply_lt_plain"]);
    assert_eq!(names[names.len() - 9..], ["multiply_tall_split", "attention_keep_all", "attention_prompt_all", "multiply_plain", "norm_sandwich", "multiply_silu", "multiply_plain", "norm_sandwich", "multiply_plain"].into_iter().chain(["head_capped"]).skip(1).collect::<Vec<_>>());
}

fn numbers(room: &[u8], letter: &[(Spot, usize)], at: Spot) -> Vec<i32> {
    let (spot, from) = letter.iter().find(|(spot, _)| spot.at <= at.at && at.end() <= spot.end()).expect("the letter says nothing there");
    model::numbers(&room[from + (at.at - spot.at) as usize..][..at.bytes as usize]).collect()
}

fn pages(first: u32, add: &[u32], read_only: u32, fork: Option<(u32, u32)>) -> Pages {
    Pages { first: Pos(first), add: add.iter().map(|page| PageNo(*page)).collect(), read_only: Pos(read_only), fork: fork.map(|(page, rows)| (PageNo(page), Rows(rows))) }
}

#[test]
fn a_letter_says_where_every_row_goes() {
    let mut share = share();
    let mut room = vec![0u8; share.plan().letter as usize];
    // a chat goes on from another one at row 20: page 7 is shared, 4 rows of page 9 are copied into page 11; the window is read again from row 16 on
    let prompt = Prompt {
        pictures: Default::default(),
        shown: vec![],
        scores: None,
        words: (0..23).map(|k| Word(1000 + k)).collect(),
        no: ChunkNo(1),
        chat: ChatNo(5),
        slot: SlotNo(1),
        start: Some(desk::Start::Pages { at: Pos(20) }),
        pages: Tables { common: pages(0, &[7, 11], 20, Some((9, 4))), window: pages(16, &[3], 0, None) },
        from: Pos(16),
        rows: Rows(7),
        depth: desk::Depth::All,
        last: Some(Draw::Greedy),
        save: None,
    };
    let order = Order::Read { piece: PieceNo(1), chunks: vec![Chunk::Read(prompt)] };
    let mut letter = Letter::new(&mut room);
    let shape = share.letter(&order, &mut letter);
    assert_eq!(shape, Shape::Alone { rows: 7, asks: Asks::Last, route: Route::Greedy, drafts: muse::Proposal::None });
    let (parts, copies) = (letter.parts().to_vec(), letter.copies().to_vec());
    let memory = share.memory();
    let sheet = &memory.note;
    let at = |spot| numbers(&room, &parts, spot);
    assert_eq!(at(sheet.word), [1016, 1017, 1018, 1019, 1020, 1021, 1022, -1]);
    assert_eq!(at(sheet.common), [-1, -1, -1, -1, 11 * 16 + 4, 11 * 16 + 5, 11 * 16 + 6, -1]);
    assert_eq!(at(sheet.window), [48, 49, 50, 51, 52, 53, 54, -1]);
    assert_eq!(at(sheet.family), [1, 0b11 + 256, 0b111 + 512, 0b1111 + 768, 0b11111 + 1024, 0b111111 + 1280, 0b1111111 + 1536, 0]);
    assert_eq!(at(sheet.length.part(0, 4)), [23]);
    // whoever is alone has the last line of the tables, wherever its slot is
    assert_eq!(at(memory.common_tables.lines[2].spot.part(0, 8)), [7, 11]);
    assert_eq!(at(memory.window_tables.lines[2].spot.part(0, 8)), [-1, 3]);
    // K and V of 13 layers: rows of 512 bytes, 4 of them from page 9 to page 11
    assert_eq!(copies.len(), 26);
    assert_eq!(copies[0], (memory.common.keys[0].part(11 * 16 * 512, 2048), memory.common.keys[0].part(9 * 16 * 512, 2048)));
    assert_eq!(copies[25], (memory.common.values[12].part(11 * 16 * 512, 2048), memory.common.values[12].part(9 * 16 * 512, 2048)));

    // it writes: a word and two drafts in a tree, both behind the word; the card says 500 behind the word, so the second draft was right, and 700 behind that one
    let round = Round {
        scores: vec![],
        words: vec![Word(42), Word(499), Word(500)],
        parents: vec![0, 0],
        no: RoundNo(1),
        chat: ChatNo(5),
        slot: SlotNo(1),
        from: Pos(23),
        rows: Rows(3),
        draw: Draw::Greedy,
        pages: Tables::default(),
        beside_prompt: false, copies_on: false,
    };
    let order = Order::Write { piece: PieceNo(2), rounds: vec![round] };
    let mut letter = Letter::new(&mut room);
    assert_eq!(share.letter(&order, &mut letter), Shape::Alone { rows: 3, asks: Asks::All, route: Route::Greedy, drafts: muse::Proposal::None });
    let parts = letter.parts().to_vec();
    let sheet = &share.memory().note;
    assert_eq!(parts.len(), 1, "nothing but the sheet is sent when no page is new");
    assert_eq!(numbers(&room, &parts, sheet.common)[..4], [11 * 16 + 7, 11 * 16 + 8, 11 * 16 + 9, -1]);
    assert_eq!(numbers(&room, &parts, sheet.family)[..4], [1, 0b011 + 256, 0b101 + 256, 0]);
    // Both drafts follow row 23 directly. The first RoPE frequency is one radian per position.
    let angles = numbers(&room, &parts, sheet.angles);
    for (row, position) in [23.0_f64, 24.0, 24.0].into_iter().enumerate() {
        assert_eq!(f32::from_bits(angles[128 * row] as u32), position.cos() as f32, "row {row}");
        assert_eq!(f32::from_bits(angles[128 * row + 64] as u32), position.sin() as f32, "row {row}");
    }
    let answer: Vec<u8> = [500i32, 600, 700, 0, 0, 0, 0, 0].into_iter().flat_map(i32::to_le_bytes).collect();
    assert_eq!(share.said(&order, &answer).unwrap()[0].words, [Word(500), Word(700)]);
    let broken: Vec<u8> = [500i32, -1, 700, 0, 0, 0, 0, 0].into_iter().flat_map(i32::to_le_bytes).collect();
    assert_eq!(share.said(&order, &broken).unwrap_err(), "the scores of a row are no numbers");
    // Even if the first draft misses, all three results must be present and name real words.
    let mut answer = answer;
    answer[..4].copy_from_slice(&202_047_i32.to_le_bytes());
    assert_eq!(share.said(&order, &answer).unwrap()[0].words, [Word(202_047)]);
    let short = share.said(&order, &answer[..11]);
    answer[8..12].copy_from_slice(&202_048_i32.to_le_bytes());
    let padded = share.said(&order, &answer);
    assert!(short.is_err() && padded.is_err(), "short {short:?}, padded {padded:?}");
}

fn prompt(slot: u8, words: u32, from: u32, rows: u32, first: u32) -> Prompt {
    let pages = |first: u32| pages(from, &(first..first + rows.div_ceil(16)).collect::<Vec<_>>(), 0, None);
    Prompt {
        pictures: Default::default(),
        shown: vec![],
        scores: None,
        words: (0..words).map(|k| Word(100 * u32::from(slot) + k)).collect(),
        no: ChunkNo(1),
        chat: ChatNo(10 + u64::from(slot)),
        slot: SlotNo(slot),
        start: (from == 0).then_some(desk::Start::Empty),
        pages: Tables { common: pages(first), window: pages(first + 100) },
        from: Pos(from),
        rows: Rows(rows),
        depth: desk::Depth::All,
        last: (from + rows == words).then_some(Draw::Greedy),
        save: None,
    }
}

fn round(slot: u8, from: u32, words: &[u32], parents: &[u8]) -> Round {
    Round {
        scores: vec![],
        words: words.iter().copied().map(Word).collect(),
        parents: parents.into(),
        no: RoundNo(1),
        chat: ChatNo(10 + u64::from(slot)),
        slot: SlotNo(slot),
        from: Pos(from),
        rows: Rows(words.len() as u32),
        draw: Draw::Greedy,
        pages: Tables::default(),
        beside_prompt: false, copies_on: false,
    }
}

#[test]
fn several_chats_go_through_in_groups() {
    let mut share = share();
    let mut room = vec![0u8; share.plan().letter as usize];
    // the first 20 rows of a chat that goes on, and a whole prompt of 12
    let order = Order::Read { piece: PieceNo(1), chunks: vec![Chunk::Read(prompt(1, 40, 0, 20, 4)), Chunk::Read(prompt(0, 12, 0, 12, 7))] };
    let mut letter = Letter::new(&mut room);
    assert_eq!(share.letter(&order, &mut letter), Shape::Groups { rows: 32, groups: 5, asks: vec![31], route: Route::Greedy, drafts: muse::Proposal::None });
    let parts = letter.parts().to_vec();
    let memory = share.memory();
    let (sheet, at) = (&memory.sheet, |spot: Spot, count: u64| numbers(&room, &parts, spot.part(0, 4 * count)));
    assert_eq!(at(sheet.starts, 6), [0, 8, 16, 20, 28, 32]);
    assert_eq!(at(sheet.length, 5), [8, 16, 20, 8, 12]);
    assert_eq!(at(sheet.whose, 5), [1, 1, 1, 0, 0]);
    assert_eq!(at(sheet.word, 32), (100..120).chain(0..12).collect::<Vec<_>>());
    assert_eq!(at(sheet.common, 32), (64..84).chain(112..124).collect::<Vec<_>>());
    assert_eq!(at(sheet.window, 32), (1664..1684).chain(1712..1724).collect::<Vec<_>>());
    let chain: Vec<i32> = (0..8).map(|row| (2 << row) - 1 + (row << 8)).collect();
    assert_eq!(at(sheet.family, 32), [&chain[..], &chain, &chain[..4], &chain, &chain[..4]].concat());
    assert_eq!((at(memory.common_tables.lines[1].spot, 2), at(memory.common_tables.lines[0].spot, 1)), (vec![4, 5], vec![7]));
    assert_eq!((at(memory.window_tables.lines[1].spot, 2), at(memory.window_tables.lines[0].spot, 1)), (vec![104, 105], vec![107]));
    assert_eq!(share.said(&order, &5_i32.to_le_bytes()).unwrap().len(), 1, "only the second prompt ends here");

    // both write: one with two drafts that both follow its word, the other with one draft that misses
    let order = Order::Write { piece: PieceNo(3), rounds: vec![round(0, 12, &[5, 6, 7], &[0, 0]), round(1, 20, &[8, 9], &[])] };
    let mut letter = Letter::new(&mut room);
    assert_eq!(share.letter(&order, &mut letter), Shape::Groups { rows: 5, groups: 2, asks: (0..5).collect(), route: Route::Greedy, drafts: muse::Proposal::None });
    let parts = letter.parts().to_vec();
    let sheet = &share.memory().sheet;
    let at = |spot: Spot, count: u64| numbers(&room, &parts, spot.part(0, 4 * count));
    assert_eq!((at(sheet.starts, 3), at(sheet.length, 2), at(sheet.whose, 2)), (vec![0, 3, 5], vec![15, 22], vec![0, 1]));
    assert_eq!(at(sheet.family, 5), [1, 0b11 + 256, 0b101 + 256, 1, 0b11 + 256]);
    let angles = numbers(&room, &parts, sheet.angles.part(0, 5 * 512));
    for (row, position) in [12.0_f64, 13.0, 13.0, 20.0, 21.0].into_iter().enumerate() {
        assert_eq!(f32::from_bits(angles[128 * row] as u32), position.cos() as f32, "row {row}");
    }
    let answer: Vec<u8> = [7, 1, 2, 3, 4].into_iter().flat_map(i32::to_le_bytes).collect();
    let said: Vec<_> = share.said(&order, &answer).unwrap().into_iter().map(|said| said.words).collect();
    assert_eq!(said, [vec![Word(7), Word(2)], vec![Word(3)]]);
}

/// Temperature, top_p, min_p, top_k, seed, and the place in the chat that the word is for: 0 for the first word of a prompt.
fn dice(numbers: &[i32]) -> Vec<(f32, f32, f32, i32, i32, i32)> {
    numbers.as_chunks::<8>().0.iter().map(|d| (f32::from_bits(d[0] as u32), f32::from_bits(d[1] as u32), f32::from_bits(d[2] as u32), d[3], d[4], d[6])).collect()
}

#[test]
fn a_word_is_drawn_by_the_place_it_is_for() {
    let mut share = share();
    let mut room = vec![0u8; share.plan().letter as usize];
    let as_muse_wants = Draw::new(1.0, 0.95, 64, 0.0, 7).unwrap();
    let mut letter = Letter::new(&mut room);
    let mut first = prompt(1, 5, 0, 5, 4);
    first.last = Some(as_muse_wants);
    let order = Order::Read { piece: PieceNo(1), chunks: vec![Chunk::Read(first)] };
    let shape = share.letter(&order, &mut letter);
    assert_eq!(shape, Shape::Alone { rows: 5, asks: Asks::Last, route: Route::Bounded, drafts: muse::Proposal::None });
    let parts = letter.parts().to_vec();
    // the prompt has the places 0 to 4, so the word it asks for is number 5
    assert_eq!(dice(&numbers(&room, &parts, share.memory().note.dice))[0], (1.0, 0.95, 0.0, 64, 7, 5));
    let steps = share.steps(&shape);
    assert_eq!(names(&steps)[steps.len() - 3..], ["head_capped", "draw_tiles", "draw_choose"]);
    let Some(Step::Run(Launch::DrawChoose(last))) = steps.last() else { panic!("no draw") };
    assert_eq!((last.rows, last.drawn, last.dice.at), (1, share.memory().best, share.memory().note.dice.at));

    // a tree: two drafts for the same place, one behind the first of them; beside it a chat that takes the best word
    let mut writes = round(1, 5, &[8, 9, 10, 11], &[0, 0, 1]);
    writes.draw = Draw::new(0.5, 1.0, 0, 0.125, 1 << 32 | 3).unwrap();
    let mut second = prompt(0, 3, 0, 3, 9);
    second.no = ChunkNo(2);
    let order = Order::Read { piece: PieceNo(2), chunks: vec![Chunk::Read(second)] };
    share.letter(&order, &mut Letter::new(&mut room));
    let order = Order::Write { piece: PieceNo(3), rounds: vec![writes, round(0, 3, &[1], &[])] };
    let mut letter = Letter::new(&mut room);
    let shape = share.letter(&order, &mut letter);
    assert_eq!(shape, Shape::Groups { rows: 5, groups: 2, asks: (0..5).collect(), route: Route::Full, drafts: muse::Proposal::None });
    let parts = letter.parts().to_vec();
    let said = dice(&numbers(&room, &parts, share.memory().sheet.dice.part(0, 5 * 32)));
    let drawn = |place| (0.5, 1.0, 0.125, 0, 3, place);
    assert_eq!(said, [drawn(6), drawn(7), drawn(7), drawn(8), (0.0, 1.0, 0.0, 1, 0, 4)]);
    assert_eq!(names(&share.steps(&shape)).last(), Some(&"draw_pick"));
}

#[test]
fn only_the_rows_on_the_taken_branch_tell_their_probabilities() {
    let mut share = share();
    let mut room = vec![0u8; share.plan().letter as usize];
    let chunks = vec![Chunk::Read(prompt(0, 5, 0, 5, 1)), Chunk::Read(prompt(1, 5, 0, 5, 2))];
    let plain = share.letter(&Order::Read { piece: PieceNo(1), chunks }, &mut Letter::new(&mut room));
    assert_eq!(share.answer_bytes(&plain), 256);
    let mut tree = round(1, 5, &[8, 9, 10, 11], &[0, 0, 2]);
    tree.scores = vec![desk::Scores {
        penalties: [1., 0.25, 2.],
        changes: vec![desk::Change { word: Word(9), bias: 5., prompt: false, count: 2 }],
        allowed: Some(vec![u64::MAX; 3157]), top: Some(0),
    }; 4];
    let order = Order::Write { piece: PieceNo(2), rounds: vec![round(0, 5, &[4], &[]), tree] };
    let mut letter = Letter::new(&mut room);
    let shape = share.letter(&order, &mut letter);
    let steps = share.steps(&shape);
    assert_eq!(names(&steps)[steps.len()-6..], ["head_capped", "draw_adjust", "draw_mask", "draw_tiles", "draw_choose", "draw_logprobs"]);
    let parts = letter.parts().to_vec();
    let extra = &share.memory().extra;
    assert_eq!(numbers(&room, &parts, extra.which.part(0, 16)), [1, 2, 3, 4]);
    assert_eq!(numbers(&room, &parts, extra.changes.part(0, 20)), [1, 9, 5f32.to_bits() as i32, 2f32.to_bits() as i32, 1.5f32.to_bits() as i32]);
    assert_eq!(share.answer_bytes(&shape), 256 + 4 * 168);
    let mut answer = vec![0; 256];
    for (i, word) in [7i32, 10, 999, 11, 12].into_iter().enumerate() {
        answer[i*4..i*4+4].copy_from_slice(&word.to_le_bytes());
        if i == 0 { continue }
        answer.extend(word.to_le_bytes());
        answer.extend((-(i as f32)).to_le_bytes());
        for _ in 0..20 {
            answer.extend((-1i32).to_le_bytes());
            answer.extend(f32::NEG_INFINITY.to_le_bytes());
        }
    }
    let replies = share.said(&order, &answer).unwrap();
    assert!(replies[0].logs.is_none());
    assert_eq!(replies[1].words, [Word(10), Word(11), Word(12)]);
    let logs = replies[1].logs.as_ref().unwrap();
    assert_eq!(logs.iter().map(|l| l.drawn.value()).collect::<Vec<_>>(), [-1., -3., -4.]);
    answer[256 + 2 * 168] ^= 1;
    assert!(share.said(&order, &answer).unwrap_err().contains("wrong word"));
}

#[test]
fn long_prompts_go_through_in_a_pass() {
    let mut share = share();
    let mut room = vec![0u8; share.plan().letter as usize];
    let order = Order::Read { piece: PieceNo(1), chunks: vec![Chunk::Read(prompt(1, 90, 0, 90, 4)), Chunk::Read(prompt(0, 200, 0, 50, 20))] };
    let mut letter = Letter::new(&mut room);
    assert_eq!(share.letter(&order, &mut letter), Shape::Pass { chats: vec![look(1, 90, 90), look(0, 50, 50)], asks: vec![89], route: Route::Greedy, drafts: muse::Proposal::None });
    let parts = letter.parts().to_vec();
    let sheet = &share.memory().sheet;
    let at = |spot: Spot, count: u64| numbers(&room, &parts, spot.part(0, 4 * count));
    assert_eq!(at(sheet.length, 2), [90, 50]);
    assert_eq!(at(sheet.window, 140), (1664..1754).chain(1920..1970).collect::<Vec<_>>());
    assert!(!parts.iter().any(|(spot, _)| spot.meets(sheet.family) || spot.meets(sheet.starts)), "a pass knows no groups");
}

/// A prompt of 3,000 words in pieces of 768. When it has been read the drafter looks back to word 952: past the whole first piece and 184 words of the second.
#[test]
fn every_piece_of_a_prompt_knows_what_the_drafter_will_not_see() {
    let mut share = share();
    let mut room = vec![0u8; share.plan().letter as usize];
    let mut gone = vec![];
    for (k, rows) in [768, 768, 768, 696].into_iter().enumerate() {
        let order = Order::Read { piece: PieceNo(k as u64), chunks: vec![Chunk::Read(prompt(0, 3000, 768 * k as u32, rows, 48 * k as u32))] };
        let Shape::Pass { chats, .. } = share.letter(&order, &mut Letter::new(&mut room)) else { panic!("{rows} rows are a pass") };
        gone.extend(chats.iter().map(|chat| (chat.rows, chat.gone)));
    }
    assert_eq!(gone, [(768, 768), (768, 184), (768, 0), (696, 0)]);
}

/// The desk and the letters together: before every round, each row that a row looks at in the layers with a window has a page, and no page stands twice.
#[test]
fn no_row_looks_at_a_page_that_is_not_there() {
    let muse = Muse::read(&[&head()]).unwrap();
    // Four windows hold two full prompts. With one the second prompt drives out the first.
    for windows in [4, 1] {
        let wishes = Wishes { windows: Some(windows), longest: Some(Pos(4097)), chats: Some(1), ..Wishes::default() };
        let fit = muse.fit(32 << 30, &wishes).unwrap();
        let mut desk = desk::Desk::new(fit.batching, fit.settings);
        let mut share = fit.parts.into_iter().next().unwrap();
        let mut room = vec![0; share.plan().letter as usize];
        // what stands in the tables on the card
        let mut tables = vec![-1; share.memory().window_tables.all.bytes as usize / 4];
        for first in [0, 4096, 0] {
            let words = (first..first + 4096).map(Word).collect();
            let question = desk::Question { more: None, prompt: words, most: Rows(1), ends: [].into(), draw: Draw::Greedy };
            desk.arrive(desk::Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
            let mut end = 0;
            while let Some(order) = desk.next(Time(0)) {
                let Order::Read { chunks, .. } = &order else { panic!("only prompts") };
                let [Chunk::Read(prompt)] = chunks.as_slice() else { panic!("one prompt") };
                let from = prompt.from.0 as usize;
                assert!(prompt.start.is_some() || from == end, "rows {end} to {from} are left out");
                end = from + prompt.rows.0 as usize;
                let mut letter = Letter::new(&mut room);
                let shape = share.letter(&order, &mut letter);
                let (memory, parts) = (share.memory(), letter.parts().to_vec());
                for (part, offset) in parts.into_iter().filter(|(part, _)| part.meets(memory.window_tables.all)) {
                    let to = (part.at - memory.window_tables.all.at) as usize / 4;
                    model::numbers(&room[offset..offset + part.bytes as usize]).enumerate().for_each(|(k, page)| tables[to + k] = page);
                }
                let line = if matches!(shape, Shape::Alone { .. }) { 1 } else { 0 };
                let table = &tables[line * memory.window_tables.entries() as usize..];
                // the earliest row sees itself and up to 2,047 rows before it
                let mut seen = std::collections::BTreeSet::new();
                for page in &table[from.saturating_sub(2047) / 16..end.div_ceil(16)] {
                    assert!(*page >= 0, "row {from} needs a page of the window that is not there");
                    assert!(seen.insert(page), "page {page} stands twice at row {from}");
                }
                let said = if prompt.last.is_some() { share.said(&order, &4096_i32.to_le_bytes()).unwrap() } else { vec![] };
                desk.done(order.piece(), said);
            }
            assert!(desk.is_idle());
            assert_eq!(end, 4096);
        }
    }
}
