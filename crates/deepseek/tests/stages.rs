// SPDX-License-Identifier: Apache-2.0
use deepseek::{DeepSeek, Policy};
use desk::{Ask, Desk, Draw, Order, Pos, Question, Rows, Time, Word};
use model::{Family, Part, Spot, Wishes};
use std::path::Path;

fn checkpoint() -> json::Object {
    let text = include_bytes!("1214.json");
    json::parse(text)
        .unwrap()
        .at("config")
        .object()
        .unwrap()
        .clone()
}

#[test]
fn only_one_team_can_map_the_host_experts() {
    let source = checkpoint();
    let sizes = pack::deepseek::Sizes::read(&source).unwrap();
    let digest = include_str!("index.sha256").trim();
    for cards in [4, 8, 12] {
        let heads: Vec<_> = (0..cards).map(|index| {
            let rank = pack::Rank::new(index, cards).unwrap();
            let image = deepseek::Image::with_planes(&sizes, rank).unwrap();
            image.reserved_head(source.clone(), digest).unwrap()
        }).collect();
        let family = DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap();
        assert!(family.check_cards(0).is_err());
        assert!(family.check_cards(cards - 1).is_err());
        family.check_cards(cards).unwrap();
        if cards == 12 {
            family.check_cards(24).unwrap();
        } else {
            assert!(family.check_cards(2 * cards).unwrap_err().contains("host experts"));
        }
    }
    let resident = DeepSeek::with_choices(&source, 8, &pack::deepseek::Choices::mia()).unwrap();
    resident.check_cards(16).unwrap();
}

#[test]
fn a_picture_pack_can_warm_a_text_only_round() {
    let model = DeepSeek::with_planes(&checkpoint()).unwrap().planning_pictures();
    for longest in [6, 2, 7] {
        let wishes = Wishes { longest: Some(Pos(longest)), chats: Some(1), ..Wishes::default() };
        let fit = model.fit(31998 << 20, &wishes).unwrap();
        for part in fit.parts {
            // Two text passes on every rank. Picture warmup needs the wide dispatch.
            let warm = part.others();
            assert_eq!(warm.len(), if longest <= 6 { 2 } else { 4 });
            for shape in warm {
                part.plan().audit(&part.steps(&shape)).unwrap();
            }
        }
    }
}

#[test]
fn a_missing_picture_target_is_not_a_text_pack() {
    use pack::deepseek_eyes::{FILE, open};
    let source = checkpoint();
    let sizes = pack::deepseek::Sizes::read(&source).unwrap();
    let rank = deepseek::Image::with_planes(&sizes, pack::Rank::new(0, 12).unwrap()).unwrap();
    let head = rank.reserved_head(source, include_str!("index.sha256").trim()).unwrap();
    let folder = std::env::temp_dir().join(format!("honeypot-tower-{}", std::process::id()));
    std::fs::create_dir(&folder).unwrap();
    assert!(open(&folder, &head).unwrap().is_none());
    let link = folder.join(FILE);
    std::os::unix::fs::symlink("experts/pictures.hpk", &link).unwrap();
    let result = open(&folder, &head);
    std::fs::remove_file(&link).unwrap();
    std::fs::remove_dir(folder).unwrap();
    assert!(matches!(result, Err(e) if e.kind() == std::io::ErrorKind::NotFound && e.to_string().contains(FILE)));
}

// Independent byte accounting from config and header dimensions. Include
// the padding of *each* small scale plane, vector and EXL marker.
fn weight_bytes(cards: usize, board: usize) -> u64 {
    let f = |n: u64, k: u64| n * k + (n * k / 1024).next_multiple_of(256);
    let first = board == 0;
    let last = board + 1 == cards / 4;
    let (lo, hi) = match (cards, board) {
        (12, 0) => (0, 14),
        (12, 1) => (14, 28),
        (12, 2) => (28, 40),
        (8, 0) => (0, 20),
        (8, 1) => (20, 40),
        _ => unreachable!(),
    };
    let h = 5120;
    let table = 129280 * h * 2;
    let hc = 24 * 20480 * 4 + 2 * 256 + h * 2;
    let attention = f(1280, h)
        + 1280 * 2
        + f(8192, 1280)
        + f(512, h)
        + 512 * 2
        + 256
        + f(2048, 4096)
        + f(h, 2048);
    let idx = f(4096, 1280) + 32 * h * 2;
    let shared = 2 * f(576, h) + f(h, 576);
    let block = |n| 2 * hc + attention + shared + (h * 2 + 4) * n;
    let expert = 3 * h * 576 * 17 / 32;
    let mut n = if first {
        table + 2 * (f(25600, 6144) + 4 * h * 4)
    } else {
        0
    };
    for i in lo..hi {
        n += block(384);
        if [2, 8, 14, 20].contains(&i) {
            n += 512 * h * 2 * if i == 20 { 1 } else { 2 };
            n += (512 + 128 * 512 + 128) * 2;
        }
        if [2, 8, 14, 20, 24, 28, 32, 36].contains(&i) {
            n += idx;
        }
        n += if cards == 12 {
            384 * expert
        } else {
            let bits = if (18..26).contains(&i) { 5 } else { 6 };
            96 * 3 * (h * 2304 * bits / 16 + 2 * (h + 2304) + 256)
        };
    }
    if last {
        n += 2 * table
            + 3 * (block(128) + 128 * expert)
            + f(h, h * 3)
            + 3 * h * 2
            + 2 * 129280 * 256 * 2
            + 5376 * 2;
    }
    // The pack file itself is padded to whole 2 MiB steps with the words' table included;
    // on two boards the table (129,280 * 5,120 * 2 = 1,323,827,200 B) stays off the cards.
    n.next_multiple_of(2 << 20) - if cards == 8 { table } else { 0 }
}

#[test]
fn native_stage_plans() {
    for (cards, counts) in [(12, vec![14, 14, 12]), (8, vec![20, 20])] {
        let source = checkpoint();
        let sizes = deepseek::Sizes::read(&source).unwrap();
        sizes
            .check_mia(&json::parse(include_bytes!("mia-v3-2.9.json")).unwrap())
            .unwrap();
        assert!(
            sizes
                .check_mia(&json::parse(include_bytes!("mia-2.5.json")).unwrap())
                .is_err()
        );
        let digest = include_str!("index.sha256").trim();
        let choices = if cards == 8 {
            pack::deepseek::Choices::mia()
        } else {
            pack::deepseek::Choices::published()
        };
        let mut heads: Vec<_> = (0..cards)
            .map(|index| {
                let image = deepseek::Image::with_choices(
                    &sizes,
                    pack::Rank::new(index, cards).unwrap(),
                    &choices,
                )
                .unwrap();
                image.reserved_head(source.clone(), digest).unwrap()
            })
            .collect();
        let read = |data: &[pack::Head]| DeepSeek::read(&data.iter().collect::<Vec<_>>());
        let first = &mut heads[0].sizes;
        let lines = first
            .get("expert_lines")
            .expect("missing per-expert addresses")
            .clone();
        let host = first
            .get("host_tables")
            .expect("missing host residency")
            .clone();
        assert_eq!(
            lines.at("expert_lines").text().unwrap().lines().count(),
            counts[0] * 384
        );
        let host_bytes: u64 = host
            .at("host")
            .object()
            .unwrap()
            .iter()
            .map(|(k, v)| v.at(k).whole::<u64>().unwrap())
            .sum();
        assert_eq!(host_bytes, (384006168 + 384016682) * 264 + 129280 * 4);
        first.set(
            "expert_lines",
            lines
                .at("lines")
                .text()
                .unwrap()
                .replacen("0 0 ", "0 1 ", 1),
        );
        assert!(read(&heads).is_err(), "duplicate expert accepted");
        heads[0].sizes.set("expert_lines", lines);
        heads[0].sizes.set("host_tables", json::Object::default());
        assert!(read(&heads).is_err(), "missing host residency accepted");
        heads[0].sizes.set("host_tables", host);
        let second = heads[1].sizes.get("expert_lines").unwrap().clone();
        let text = second.at("lines").text().unwrap();
        let row = text.lines().nth(1).unwrap();
        let mut fields: Vec<String> = row.split_whitespace().map(str::to_owned).collect();
        fields[4] = (fields[4].parse::<usize>().unwrap() + 256).to_string();
        heads[1]
            .sizes
            .set("expert_lines", text.replacen(row, &fields.join(" "), 1));
        assert!(
            read(&heads).is_err(),
            "displaced expert on second rank accepted"
        );
        heads[1].sizes.set("expert_lines", second);
        heads[0].tensors[0].offset += 256;
        assert!(read(&heads).is_err(), "displaced embedding accepted");
        heads[0].tensors[0].offset -= 256;
        let family = read(&heads).unwrap();
        drop(heads);
        let wishes = Wishes {
            longest: Some(Pos(1048576)),
            chats: Some(3),
            ..Wishes::default()
        };
        let fit = family.fit(31998 << 20, &wishes).unwrap();
        let mut one = family
            .fit(
                31998 << 20,
                &Wishes {
                    chats: Some(1),
                    ..wishes
                },
            )
            .unwrap();
        let original = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        // The host's tables are read beside the cards' loading. What is wrong with them reaches every card of the first board before it serves.
        family.prepare_host(&original).unwrap();
        for part in &mut one.parts[..2] {
            Part::bind(part, &original).unwrap();
            assert!(Part::bind(part, &original).unwrap_err().contains("already bound"));
            let failed = Part::settle(part).expect_err("unpacked host assets");
            assert!(failed.starts_with("Engram at ") && failed.contains("No such file"), "{failed}");
        }
        let three_short = family
            .fit(
                31998 << 20,
                &Wishes {
                    longest: Some(Pos(524288)),
                    ..wishes
                },
            )
            .unwrap();
        assert!(
            family
                .fit(
                    31998 << 20,
                    &Wishes {
                        longest: Some(Pos(1048577)),
                        ..wishes
                    }
                )
                .is_err()
        );
        assert!(family.fit(26000000000, &wishes).is_err());
        assert_eq!(fit.parts.len(), cards);
        for cap in [2, 193] {
            let tiny = family
                .fit(
                    31998 << 20,
                    &Wishes {
                        longest: Some(Pos(cap)),
                        ..wishes
                    },
                )
                .unwrap();
            for part in tiny.parts {
                part.audit_shapes().unwrap();
                for shape in part.recorded().into_iter().chain(part.others()) {
                    for step in part.steps(&shape) {
                        if let model::Step::Run(doors::Launch::LinksStage(d)) = step {
                            assert!(
                                d.rows <= 7,
                                "startup should exercise the wide path without a full record"
                            );
                            assert!(
                                d.rows <= d.groups,
                                "warm-up sends {} rows into {} positions",
                                d.rows,
                                d.groups
                            );
                        }
                    }
                }
            }
        }
        let high = fit
            .parts
            .iter()
            .flat_map(|p| &p.plan().kept)
            .filter(|s| s.on == model::On::Host)
            .map(|s| s.at + s.bytes)
            .max()
            .unwrap();
        // Four mapped Y-P lanes. X-Y has four device lanes. Every lane has four host receipts, two for rounds and two for passes.
        let banks = 4 * (64u64 + 4092 * (20484 + 89 + 2048 + 512)).next_multiple_of(256);
        let pinned = 4 * banks + (cards as u64 - 4) * 4 * 64;
        for (rank, part) in fit.parts.iter().enumerate() {
            let rails: Vec<_> = part
                .plan()
                .kept
                .iter()
                .filter(|s| s.bytes == 64 + 4092 * 23133)
                .collect();
            let device = |s: &&&model::Spot| s.on != model::On::Host;
            let xy = cards == 12 && rank < 8;
            assert_eq!(rails.iter().filter(device).count(), if xy { 4 } else { 0 });
            if xy {
                let location = if rank < 4 {
                    model::On::Peer((4 + rank) as u8)
                } else {
                    model::On::Here
                };
                for (bank, rail) in rails.iter().filter(device).enumerate() {
                    assert_eq!(rail.on, location);
                    assert_eq!(
                        rail.at,
                        256 + 6 * 4092 * 5120 * 2 + bank as u64 * (banks / 4)
                    );
                }
            }
        }
        // Two boards have the table of 129,280 words behind rails+receipts (1,514,566,656 -> 1,514,569,728 + 1,323,827,200 = 2,838,396,928 B).
        // On three boards the table stays on the cards.
        let pinned = if cards == 12 { pinned } else { pinned.next_multiple_of(4096) + 129_280 * 5120 * 2 };
        assert_eq!(
            high, pinned,
            "reserve only the links crossing real board edges"
        );
        assert_eq!(family.host_bytes(), pinned);
        for (rank, part) in fit.parts.iter().enumerate() {
            let expected_range = (cards == 8 && rank == 0).then_some(0..pinned);
            assert_eq!(part.host_range(), expected_range);
            assert_eq!(part.host_alone(), None);
        }
        for (i, part) in fit.parts.iter().enumerate() {
            let plan = part.plan();
            assert_eq!(plan.weights.bytes, weight_bytes(cards, i / 4));
            let decode = part.steps(&part.recorded()[0]);
            let names = decode
                .iter()
                .filter_map(|s| match s {
                    model::Step::Run(d) => Some(d.name()),
                    _ => None,
                })
                .collect::<Vec<_>>();
            let searches = match (cards, i / 4) {
                (12, 0) => 2,
                (12, 1) | (8, 0) => 3,
                (12, 2) => 3,
                (8, 1) => 5,
                _ => unreachable!(),
            };
            assert_eq!(
                names
                    .windows(4)
                    .filter(|s| s[..3]
                        == [
                            "attention_latent_scan",
                            "attention_latent_sum",
                            "attention_latent_post"
                        ]
                        && matches!(s[3], "attention_latent_best" | "attention_latent_wide"))
                    .count(),
                searches
            );
            assert!(!names.contains(&"attention_select"));
            let prompt = part.steps(&part.others()[0]);
            assert!(
                !prompt
                    .iter()
                    .any(|s| matches!(s, model::Step::Run(doors::Launch::AttentionSelect(_))))
            );
            let frames: Vec<_> = prompt
                .iter()
                .filter_map(|s| match s {
                    model::Step::Run(doors::Launch::AttentionLatentFrame(f)) => {
                        Some((f.first, f.rows))
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(frames, [(0, 6), (6, 1)].repeat(searches));
            let carried = decode
                .iter()
                .filter(|s| matches!(s, model::Step::Run(d) if d.name()=="links_carry"))
                .count();
            assert_eq!(
                carried,
                2 * (counts[i / 4] + if i >= cards - 4 { 3 } else { 0 }),
                "one mail and transport per residual"
            );
            if i % 4 == 0 {
                let cache = match (cards, i) {
                    (12, 4) | (8, 0) => 534,
                    _ => 356,
                };
                assert_eq!(
                    plan.here - three_short.parts[i].plan().here,
                    3 * 524288 * cache
                );
                println!(
                    "{cards} cards rank {i}: {} weights, {} one 1M slot, {} three 512K slots, {} three 1M slots",
                    plan.weights.bytes,
                    one.parts[i].plan().here,
                    three_short.parts[i].plan().here,
                    plan.here
                );
            }
            for shape in part.recorded().into_iter().chain(part.others()) {
                plan.audit(&part.steps(&shape))
                    .unwrap_or_else(|e| panic!("rank {i} {shape:?} {e}"));
            }
        }
        let mut d: Desk<Policy> = Desk::new(fit.batching.clone(), fit.settings);
        // The publisher's tokenizer encodes "We the People" into these ids.
        let ask = |n| Ask {
            question: Question {
                prompt: [Word(2581), Word(270), Word(9637)].repeat(n).into(),
                most: Rows(16),
                ends: [Word(1)].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        d.arrive(ask(1), Time(0)).unwrap();
        let first = d.next(Time(0)).unwrap();
        assert!(matches!(first, Order::Read { .. }));

        for (r, p) in fit.parts.iter().enumerate() {
            let shape = p.shape(&first);
            let steps = p.steps(&shape);
            p.plan().audit(&steps).unwrap();
            let layers = steps
                .iter()
                .filter(|s| {
                    matches!(
                        s,
                        model::Step::Run(
                            doors::Launch::StateTransport(_) | doors::Launch::LinksCarry(_)
                        )
                    )
                })
                .count();

            assert_eq!(
                layers,
                2 * (counts[r / 4] + if r >= cards - 4 { 3 } else { 0 })
            );
            assert!(p.said(&first, &[]).is_err());
        }
        // The CPU chain from "We the People". Spoil its first guess by
        // substituting the prompt's last word. A rejected tail is empty.
        let chain = [734, 270, 4087, 16, 1, 10257].map(Word);
        d.done(
            first.piece(),
            vec![desk::Said {
                logs: None,
                words: vec![chain[0]],
                drafts: desk::Drafts {
                    chances: vec![],
                    words: chain[1..].to_vec(),
                    parents: vec![],
                },
            }],
        );
        let write = d.next(Time(1)).unwrap();
        assert!(matches!(&write, Order::Write { rounds, .. } if rounds[0].words == chain));
        let reply = |count: i32, words: &[Word]| {
            let no = write.piece().0;
            let mut raw = [-1; 14];
            raw[..3].copy_from_slice(&[no as i32, (no >> 32) as i32, count]);
            for (d, w) in raw[3..9].iter_mut().zip(words) {
                *d = w.0 as i32
            }
            raw[9..].copy_from_slice(&chain[1..].iter().map(|w| w.0 as i32).collect::<Vec<_>>());
            let bytes: Vec<_> = raw.into_iter().flat_map(i32::to_le_bytes).collect();
            fit.parts[0].said(&write, &bytes)
        };
        assert_eq!(reply(1, &[Word(9637)]).unwrap()[0].words, [Word(9637)]);
        assert!(reply(1, &chain[1..2]).is_err(), "stopped at a match");
        assert!(
            reply(1, &[Word(9637), Word(270)]).is_err(),
            "filled a rejected row"
        );
        assert!(
            reply(2, &[Word(9637), Word(270)]).is_err(),
            "accepted after refusal"
        );
        assert_eq!(
            reply(
                6,
                &[chain[1], chain[2], chain[3], chain[4], chain[5], Word(9637)]
            )
            .unwrap()[0]
                .words
                .len(),
            6
        );
        // The last board found two of its five guesses worth a row: the next round has three. Every board has that round recorded.
        let guesses = |told: [i32; 5]| {
            let no = write.piece().0 as i32;
            let raw = [no, 0, 1, 9637, -1, -1, -1, -1, -1].into_iter().chain(told);
            fit.parts[0].said(&write, &raw.flat_map(i32::to_le_bytes).collect::<Vec<_>>())
        };
        assert!(guesses([270, -1, 4087, -1, -1]).is_err(), "a guess behind one that was given up");
        d.done(write.piece(), guesses([270, 4087, -1, -1, -1]).unwrap());
        let short = d.next(Time(2)).unwrap();
        assert!(matches!(&short, Order::Write { rounds, .. } if rounds[0].words == [9637, 270, 4087].map(Word)));
        for p in &fit.parts {
            let shape = p.shape(&short);
            assert!(p.recorded().contains(&shape));
            p.plan().audit(&p.steps(&shape)).unwrap();
        }

        // A writer can interrupt *any* chunk, including the fourth.
        // A shared rail there would wait for a reader behind this writer.
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        desk.arrive(ask(6820), Time(0)).unwrap();
        let rails = |steps: Vec<model::Step>| {
            steps
                .into_iter()
                .filter_map(|s| match s {
                    model::Step::Run(doors::Launch::LinksStage(l)) => Some(l.rail.at),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        for _ in 0..5 {
            let order = desk.next(Time(1)).unwrap();
            for p in fit.parts.iter().step_by(4) {
                let writing = rails(p.steps(&p.recorded()[0]));
                let reading = rails(p.steps(&p.shape(&order)));
                assert!(
                    reading.iter().all(|r| !writing.contains(r)),
                    "prompt and writer share a landing"
                );
            }
            desk.done(order.piece(), vec![]);
        }
    }
}

#[test]
fn mixed_placement() {
    use pack::Rank;
    use pack::deepseek::Choices;

    let source = checkpoint();
    let sizes = deepseek::Sizes::read(&source).unwrap();
    let published = Choices::published().recipe();
    let text = published
        .replacen("0 0 mx4", "0 0 exl3", 1)
        .replacen("0 59 mx4", "0 59 nvfp4", 1)
        .replacen("\n20 0 mx4", "\n20 0 exl3", 1);
    let choices = Choices::parse(&text).unwrap();
    assert!(choices.needs_mia());
    assert_eq!(choices.recipe(), text);
    for damaged in [
        text.replacen("0 0 exl3", "0 1 exl3", 1),
        text.replacen("0 59 nvfp4\n", "", 1),
        text.replacen("nvfp4", "fp4", 1),
    ] {
        assert!(Choices::parse(&damaged).is_err());
    }

    let default = deepseek::Image::new(&sizes, Rank::new(0, 8).unwrap()).unwrap();
    assert_eq!(default.banks[&0][0].words()[0], 0);
    assert!(default.bytes() > 31998 << 20);
    // Three FP8 matrices with a padded 18 x 160 exponent plane each.
    let shared = 3 * (5120 * 576 + 3072);
    let mx = 3 * 5120 * 576 * 17 / 32;
    let nv = 3 * 5120 * 576 * 9 / 16;
    let trellis = 3 * (5120 * 2304 * 6 / 16 + 2 * (5120 + 2304) + 256);
    for cards in [8, 12] {
        for rank in 0..4 {
            let image =
                deepseek::Image::with_choices(&sizes, Rank::new(rank, cards).unwrap(), &choices)
                    .unwrap();
            let bank = &image.banks[&0];
            let start = if rank == 0 { shared + trellis } else { shared };
            assert_eq!(
                bank[0].words(),
                if rank == 0 {
                    [48, shared, trellis, 1]
                } else {
                    [48, 0, 0, 1]
                }
            );
            assert_eq!(bank[1].words(), [0, start, mx, 15]);
            assert_eq!(bank[59].words(), [1, start + 58 * mx, nv, 15]);
            let first = image.get("layers.0.ffn.experts.59.w1.weight").unwrap();
            assert_eq!(
                first.offset,
                image.spans["0.bank"].start + (start + 58 * mx) as usize
            );
            assert_eq!(
                image.spans["0.bank"].len(),
                (start + 382 * mx + nv) as usize
            );
        }
        let later =
            deepseek::Image::with_choices(&sizes, Rank::new(4, cards).unwrap(), &choices).unwrap();
        assert_eq!(later.banks[&20][0].words()[0], 40);
    }
    let model = DeepSeek::with_choices(&source, 12, &choices).unwrap();
    let fit = model.fit(31998 << 20, &Wishes::default()).unwrap();
    for (rank, part) in fit.parts.iter().take(4).enumerate() {
        let fixed = &part.plan().fixed[0].1;
        assert_eq!(fixed.len(), 384 * 16);
        let words: Vec<_> = model::numbers(&fixed[59 * 16..60 * 16])
            .map(|i| i as u32)
            .collect();
        assert_eq!(
            words,
            [
                1,
                shared + if rank == 0 { trellis } else { 0 } + 58 * mx,
                nv,
                15
            ]
        );
    }
}

/// A pack with the fast round's arrays: every program of every rank and width reads only what is there, the layers of a round of up to six
/// rows and of a prompt go through the fast programs.
#[test]
fn planes() {
    let source = checkpoint();
    let family = DeepSeek::with_planes(&source).unwrap();
    let wishes = Wishes { longest: Some(Pos(524288)), chats: Some(3), ..Wishes::default() };
    let mut fit = family.fit(32 << 30, &wishes).unwrap_or_else(|e| panic!("{e}"));
    // P must obtain its own lane of X's weights from the original rank.
    for r in 0..4 {
        let part = &mut fit.parts[8 + r];
        let error = part.bind(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap_err();
        assert!(error.contains(&format!("rank{r}.hpk")), "{error}");
    }
    let names = |part: &deepseek::Share, shape: &deepseek::Shape| -> Vec<&'static str> {
        let run = |s| if let model::Step::Run(d) = s { Some(d.name()) } else { None };
        part.steps(shape).into_iter().filter_map(run).collect()
    };
    let mut desk = Desk::new(Policy::new(12).unwrap(), fit.settings);
    desk.arrive(Ask {
        question: Question {
            prompt: [Word(2581), Word(270), Word(9637)].repeat(342).into(),
            most: Rows(16),
            ends: [Word(1)].into(),
            draw: Draw::new(0.7, 1.0, 0, 0.0, 7).unwrap(),
            more: None,
        },
        alone: false,
        every_row: false,
    }, Time(0)).unwrap();
    let prompt = desk.next(Time(0)).unwrap();
    assert!(matches!(prompt, Order::Read { .. }));
    // A pass leaves its packet on the host's rail as it was sent. A writing round would take it for its own: so neither the passes before the
    // first round nor those of a chat may use a bank that rounds use.
    let rails = |part: &deepseek::Share, shapes: &[deepseek::Shape]| -> Vec<Spot> {
        let rail = |step| if let model::Step::Run(doors::Launch::LinksStage(d)) = step { Some(d.rail) } else { None };
        shapes.iter().flat_map(|shape| part.steps(shape)).filter_map(rail).collect()
    };
    for (rank, part) in fit.parts.iter().enumerate() {
        let (rounds, before, chat) = (rails(part, &part.recorded()), rails(part, &part.others()), rails(part, &[part.shape(&prompt)]));
        assert!(!rounds.is_empty() && !before.is_empty() && !chat.is_empty(), "rank {rank} hands nothing over");
        assert!(before.iter().chain(&chat).all(|rail| !rounds.contains(rail)), "rank {rank}: a pass on the rounds' bank");
    }
    for (rank, part) in fit.parts.iter().enumerate() {
        let layers = [14, 14, 12][rank / 4];
        let round = names(part, &part.recorded()[0]);
        let count = |of: &[&str], name| of.iter().filter(|n| **n == name).count();
        for name in ["attention_latent_split", "attention_latent_query", "attention_latent_groups", "attention_latent_back", "experts_six_moe"] {
            assert_eq!(count(&round, name), layers, "{name} on rank {rank}");
        }
        // A layer that has an index reads in another program. Layers 0 and 1 have none.
        let plain = if rank < 4 { 2 } else { 0 };
        for (name, times) in [
            ("attention_latent_mixed", layers - plain),
            ("attention_latent_near", plain),
            ("attention_latent_attend", 0),
            ("attention_latent_queries", 0),
        ] {
            assert_eq!(count(&round, name), times, "{name} on rank {rank}");
        }
        // Layers 0 and 1 have turns of their own (fused into one launch on board X).
        assert_eq!(count(&round, "attention_latent_clock_both"), usize::from(rank < 4), "rank {rank}");
        assert_eq!(count(&round, "attention_latent_clock"), usize::from(rank >= 4), "rank {rank}");
        // Two a layer; one where a board begins and one behind the Engram before layer 1.
        // On board P, layers 36..39 fuse state_tap into links_six_settle_tap.
        let taps = if rank >= 8 { 3 } else { 0 };
        assert_eq!(count(&round, "links_six_settle_tap"), taps, "rank {rank}");
        assert_eq!(count(&round, "links_six_settle"), 2 * layers + 1 + usize::from(rank < 4) - taps, "rank {rank}");
        assert_eq!(count(&round, "state_tap"), 0, "rank {rank}");
        let guesses = if rank < 8 { 0 } else { 3 };
        for name in ["draft_spark_open", "draft_spark_up", "draft_spark_down"] {
            assert_eq!(count(&round, name), guesses, "{name} on rank {rank}");
        }
        let head = usize::from(rank >= 8);
        for (name, times) in [
            ("draft_spark_scan", 2 * head),
            ("draft_spark_flat_head", 2 * head),
            ("draft_spark_sift_confirm", head),
            ("state_seed_stamp", head),
            ("draft_spark_stamp", 0),
            ("draft_spark_confirm", 0),
            ("draft_spark_flat", 0),
            ("draft_spark_logits", 0),
        ] {
            assert_eq!(count(&round, name), times, "{name} on rank {rank}");
        }
        assert_eq!(part.begin().len(), head, "the head in five bits is made on board P, once");
        assert_eq!(count(&round, "draft_spark_settle"), if rank < 8 { 0 } else { 2 * guesses + 1 });
        for name in ["state_engram_rows", "attention_latent_engram", "links_six_gather", "state_engram_gate"] {
            assert_eq!(count(&round, name), if rank < 4 { 2 } else { 0 }, "{name} on rank {rank}");
        }
        for name in ["experts_bank", "experts_rank_slots", "state_engram", "state_sinkhorn", "links_carry"] {
            assert_eq!(count(&round, name), 0, "nothing of a round is left to the reference");
        }
        let early = names(part, &part.others()[1]);
        let b = rank / 4;
        assert_eq!(count(&early, "experts_flash_read"), [14, 6, 0][b]);
        assert_eq!(count(&early, "attention_latent_publish"), [14, 7, 0][b]);
        assert_eq!(count(&early, "attention_latent_compress_pair"), [2, 1, 0][b]);
        assert_eq!(count(&early, "attention_latent_compress_single"), [0, 1, 0][b]);
        assert_eq!(count(&early, "attention_latent_append"), 0);
        assert_eq!(count(&early, "attention_latent_prompt_place"), [2, 1, 0][b]);
        assert_eq!(count(&early, "draft_spark_context"), 0);
        let full = names(part, &part.shape(&prompt));
        let pushes = count(&full, "attention_latent_prompt_push");
        assert_eq!(pushes, [6, 3, 0][rank/4]);
        assert_eq!(count(&full, "attention_latent_prompt_take"), pushes);
        // 1026 rows split 257 + 257 + 257 + 255. Row 770 starts
        // the saved window on rank 10. Rank 11 owns the remaining 255.
        let taps = part.steps(&part.shape(&prompt)).into_iter().filter_map(|s| match s {
            model::Step::Run(doors::Launch::StateFlashReadTap(d)) => Some(d.rows),
            _ => None,
        }).collect::<Vec<_>>();
        let expected = match rank {
            10 => vec![1; 3],
            11 => vec![255; 3],
            _ => vec![],
        };
        assert_eq!(taps, expected, "draft windows on rank {rank}");
        assert_eq!(count(&full, "draft_spark_context"), if rank < 8 { 0 } else { 2 });
        assert_eq!(count(&full, "state_tap"), 0);
        if rank >= 8 {
            let sizes = part.steps(&part.shape(&prompt)).into_iter().filter_map(|s| match s {
                model::Step::Run(doors::Launch::ExpertsFlashRead(bank)) => Some(bank.rows),
                _ => None,
            }).collect::<Vec<_>>();
            // Layer 39 needs one output, 38 needs all 256 saved keys,
            // each predecessor supplies another causal window of 127.
            assert_eq!(sizes, [1026, 1026, 1026, 1026, 1024, 896, 768, 640, 512, 384, 256, 128]);
        }
        let read = names(part, &part.others()[0]);
        // The expert fold consumes the just-expanded attention result.
        // Each layer still makes both transport matrices.
        for name in ["state_flash_read_fold", "state_flash_read_update", "state_flash_read_write"] {
            assert_eq!(count(&read, name), layers, "{name} on rank {rank}");
        }
        assert_eq!(count(&read, "state_flash_read_mix"), 2 * layers, "rank {rank}");
        for name in ["state_sinkhorn", "state_transport"] {
            assert_eq!(count(&read, name), 0, "{name} on rank {rank}");
        }
        assert_eq!(count(&read, "experts_six_moe"), 0);
        for name in ["experts_flash_logits", "experts_flash_choose"] {
            assert_eq!(count(&read, name), layers, "{name} on rank {rank}");
        }
        assert_eq!(count(&read, "attention_latent_prompt_product"), layers * 5 + if rank < 4 { 2 } else { 0 });
        assert_eq!(count(&read, "attention_latent_prompt_down"), layers);
        for name in ["state_flash_read_rows", "state_flash_read_gate"] {
            assert_eq!(count(&read, name), if rank < 4 { 2 } else { 0 }, "{name} on rank {rank}");
        }
        assert_eq!(count(&read, "state_engram"), 0);
        assert_eq!(count(&read, "experts_bank"), 0, "rank {rank} still calls the reference bank");
        for name in ["experts_flash_read", "experts_flash_act", "experts_flash_third", "experts_flash_join"] {
            assert_eq!(count(&read, name), layers, "missing {name} on rank {rank}");
        }
        for name in ["attention_latent_pack", "attention_latent_prompt_place"] {
            let k = count(&read, name);
            assert_eq!(k, [2, 3, 3][rank / 4], "missing {name} on rank {rank}");
        }
        assert_eq!(count(&read, "attention_latent_frame"), 0);
        for name in ["attention_latent_prompt_split", "attention_latent_prompt_read", "attention_latent_publish"] {
            assert_eq!(count(&read, name), layers, "missing {name} on rank {rank}");
        }
        for name in ["attention_latent", "attention_compress", "attention_attend", "links_six_settle"] {
            assert_eq!(count(&read, name), 0, "unexpected {name} on rank {rank}");
        }
        let mut kinds = std::collections::BTreeMap::new();
        round.iter().for_each(|name| *kinds.entry(name).or_insert(0) += 1);
        println!("rank {rank}: {} bytes of weights, {} in all, {} launches a round: {kinds:?}", part.plan().weights.bytes, part.plan().here, round.len());
    }
}

#[test]
fn shared_read() {
    use doors::Launch::*;
    use model::Step;
    use std::collections::BTreeMap;
    let family = DeepSeek::with_planes(&checkpoint()).unwrap();
    let fit = family.fit(31998 << 20, &Wishes {
        longest: Some(Pos(1048576)), chats: Some(3), ..Wishes::default()
    }).unwrap();
    let mut desk = Desk::new(fit.batching, fit.settings);
    desk.arrive(Ask {
        question: Question {
            prompt: [Word(2581), Word(270), Word(9637)].repeat(42667).into(),
            most: Rows(16), ends: [Word(1)].into(), draw: Draw::Greedy, more: None,
        },
        alone: false, every_row: false,
    }, Time(0)).unwrap();
    let mut live = BTreeMap::new();
    let mut sent = [0usize; 3];
    let mut ticks = 0;
    while let Some(desk::Command::Pass(order)) = desk.next_pipeline(Time(0)) {
        if let Some(shared) = desk::Overlap::of(&order) {
            if ticks == 0 {
                for (lane, x) in fit.parts.iter().take(4).enumerate() {
                    let mut slices = vec![];
                    let mut rings = 0;
                    for s in x.steps(&x.shape(&order)) {
                        match s {
                            Step::Run(AttentionLatentPromptSplit(d)) => slices.push((d.first, d.rows)),
                            Step::Run(AttentionLatentPublish(d)) if d.rows == 1023 => rings += 1,
                            _ => (),
                        }
                    }
                    assert_eq!(slices.remove(0), (0, 4092));
                    assert_eq!(slices, [(lane as i32 * 1023, 1023); 4]);
                    assert_eq!(rings, if lane == 3 { 4 } else { 0 });
                }
            }
            let mut events = [vec![], vec![]];
            for (b, rank) in [0, 4, 8].into_iter().enumerate() {
                let part = &fit.parts[rank];
                let steps = part.steps(&part.shape(&order));
                part.plan().audit(&steps).unwrap();
                let mut experts = 0;
                let mut local_pairs = 0;
                for step in steps {
                    match step {
                        Step::Run(LinksShuttle(d)) => {
                            assert_ne!(b, 1);
                            assert_eq!(d.peer as usize, rank ^ 8);
                            assert!(d.rail.end() <= family.host_bytes());
                            if d.send { sent[b] += 1; }
                            events[b/2].push((d.send, d.rail.at, d.tag, d.length));
                        }
                        Step::Run(ExpertsFlashRead(_)) => experts += 1,
                        Step::Run(AttentionLatentPromptProduct(d)) if b == 0 && d.columns == 1792 => {
                            // QKV_ROWS, one disjoint quarter per X lane. Layer zero stays local.
                            assert!(matches!(d.rows, 1023 | 4092));
                            local_pairs += usize::from(d.rows == 1023);
                        }
                        _ => (),
                    }
                }
                if b == 0 {
                    // A piece each asks for layers 1 to 13.
                    assert_eq!(local_pairs, shared.turns().filter(|(_, i)| (1..=13).contains(i)).count());
                }
                // The second piece and the last have table rows to add, and no experts.
                let with_experts = shared.turns().filter(|(_, i)| !matches!(i, 1 | 15)).count();
                assert_eq!(experts, [with_experts, usize::from(shared.0[3].is_some()) * 6, 0][b]);
            }
            // Simulate FIFO ownership in both directions. If both queues
            // want to receive first or reuse a full slot, no progress.
            let mut cursor = [0usize; 2];
            while cursor != events.each_ref().map(Vec::len) {
                let before = cursor;
                for side in 0..2 {
                    let Some(&(send, bank, tag, bytes)) = events[side].get(cursor[side]) else { continue };
                    if send {
                        if live.contains_key(&bank) { continue; }
                        live.insert(bank, (side, tag, bytes));
                    } else {
                        let Some(posted) = live.remove(&bank) else { continue };
                        assert_eq!(posted, (1-side, tag, bytes));
                    }
                    cursor[side] += 1;
                }
                assert_ne!(before, cursor, "both boards blocked at tick {ticks}");
            }
            ticks += 1;
        }
        if !order.answers().is_empty() { break; }
        desk.done(order.piece(), vec![]);
    }
    // 128,001 words are 31 full chunks and the end. The last full one goes with the end, so thirty are shared, from the first on, and four turns empty the boards.
    assert_eq!(ticks, 30 + 4);
    assert!(live.is_empty());
    // A question for every layer but the first, and once the rings as the run opens. There is no text yet whose keys have to go over.
    assert_eq!(sent, [30 * 13 + 1, 0, 30 * 13]);
}

#[test]
fn balanced_cut_14_29_40() {
    use pack::deepseek::{BALANCED_YP, DEFAULT_YP};
    let source = checkpoint();
    let sizes = pack::deepseek::Sizes::read(&source).unwrap();
    let digest = include_str!("index.sha256").trim();
    let heads: Vec<_> = (0..12)
        .map(|index| {
            let rank = pack::Rank::new(index, 12).unwrap();
            let image = deepseek::Image::with_planes_cut(&sizes, rank, BALANCED_YP).unwrap();
            image.reserved_head(source.clone(), digest).unwrap()
        })
        .collect();
    // Board X (0..14) is byte-for-byte identical to 14/28/40: no stage_layers tag, so deepseek-recut symlinks rank0..3.hpk.
    for h in &heads[..4] {
        assert!(h.sizes.get("stage_layers").is_none());
    }
    assert_eq!(heads[4].sizes.get("stage_layers").unwrap().at("stage_layers").text().unwrap(), "14 29");
    assert_eq!(heads[8].sizes.get("stage_layers").unwrap().at("stage_layers").text().unwrap(), "29 40");
    // Mixing a 14/28/40 board Y with a 14/29/40 board P must fail cleanly.
    let mut mixed = heads.clone();
    for (r, head) in (4..8).zip(&mut mixed[4..8]) {
        let img = deepseek::Image::with_planes_cut(&sizes, pack::Rank::new(r, 12).unwrap(), DEFAULT_YP).unwrap();
        *head = img.reserved_head(source.clone(), digest).unwrap();
    }
    assert!(DeepSeek::read(&mixed.iter().collect::<Vec<_>>()).is_err());

    let family = DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap();
    let room = 31998u64 << 20;
    let fit_3x1m = family
        .fit(room, &Wishes { longest: Some(Pos(1_048_576)), chats: Some(3), ..Wishes::default() })
        .unwrap();
    let fit_4x512 = family
        .fit(room, &Wishes { longest: Some(Pos(524_288)), chats: Some(4), ..Wishes::default() })
        .unwrap();
    let fit_8x512 = family
        .fit(room, &Wishes { longest: Some(Pos(524_288)), chats: Some(8), ..Wishes::default() })
        .unwrap();
    for (label, fit) in [("3x1M", &fit_3x1m), ("4x512K", &fit_4x512), ("8x512K", &fit_8x512)] {
        println!(
            "14/29/40 {label}: X={} Y={} P={} (Y margin {} MiB)",
            fit.parts[0].plan().here,
            fit.parts[4].plan().here,
            fit.parts[8].plan().here,
            (room - fit.parts[4].plan().here) >> 20
        );
    }

    // Verify layer counts, indexed searches, taps (37..40 stay on P), and full audit on every rank.
    for (rank, part) in fit_4x512.parts.iter().enumerate() {
        let layers = [14, 15, 11][rank / 4];
        let names: Vec<_> = part
            .steps(&part.recorded()[0])
            .into_iter()
            .filter_map(|s| match s {
                model::Step::Run(d) => Some(d.name()),
                _ => None,
            })
            .collect();
        let count = |name| names.iter().filter(|&&n| n == name).count();
        assert_eq!(count("experts_six_moe"), layers, "rank {rank}");
        assert_eq!(count("attention_latent_round_ask"), [2, 4, 2][rank / 4], "rank {rank}");
        assert_eq!(count("links_six_settle_tap"), if rank >= 8 { 3 } else { 0 }, "taps 37..40 stay on P");
        assert_eq!(count("state_tap"), 0, "taps 37..40 are fused into settle");
        assert_eq!(count("draft_spark_chain_four"), usize::from(rank >= 8));
        assert_eq!(count("draft_spark_attend"), if rank >= 8 { 3 } else { 0 });
    }
}

#[test]
fn multi_chat_eight_row_rounds_on_twelve_cards() {
    use desk::{Ask, Command, Desk, Drafts, Draw, Order, Question, Said};
    use model::{Letter, Part};
    use pack::deepseek::{BALANCED_YP, DEFAULT_YP};
    use std::collections::VecDeque;
    use units::{Time, Word};

    let source = checkpoint();
    let sizes = pack::deepseek::Sizes::read(&source).unwrap();
    let digest = include_str!("index.sha256").trim();
    let room = 31998u64 << 20;

    for yp in [DEFAULT_YP, BALANCED_YP] {
        let heads: Vec<_> = (0..12)
            .map(|index| {
                let rank = pack::Rank::new(index, 12).unwrap();
                let image = deepseek::Image::with_planes_cut(&sizes, rank, yp).unwrap();
                image.reserved_head(source.clone(), digest).unwrap()
            })
            .collect();
        let family = DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap();
        let mut fit = family
            .fit(room, &Wishes { longest: Some(Pos(524_288)), chats: Some(8), ..Wishes::default() })
            .unwrap();
        // Verify Y still has > 1.1 GiB free even with 8x512K + 14/29/40 + multi-chat 8-row buffers.
        assert!(room - fit.parts[4].plan().here > (1100 << 20), "yp={yp}: Y headroom shrank");

        // Verify K == 1 recorded round uses ZERO multi-chat kernels (no 1-chat regression).
        for part in &fit.parts {
            let names: Vec<_> = part
                .steps(&part.recorded()[0])
                .into_iter()
                .filter_map(|s| match s {
                    model::Step::Run(d) => Some(d.name()),
                    _ => None,
                })
                .collect();
            assert!(!names.iter().any(|n| n.contains("eight") || n.contains("multi")), "K=1 touched multi-chat kernel: {names:?}");
        }

        // Drive 6 concurrent chats through Desk<Policy> and inspect multi-chat steps, letters, and receipts.
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        for k in 0..6u32 {
            let prompt = (0..32u32).map(|i| Word(1000 + k * 100 + i)).collect();
            desk.arrive(
                Ask {
                    question: Question { prompt, most: Rows(12), ends: [].into(), draw: Draw::Greedy, more: None },
                    alone: false,
                    every_row: false,
                },
                Time(0),
            )
            .unwrap();
        }
        let mut line = VecDeque::new();
        let mut multi_order = None;
        for step in 0..80u32 {
            while let Some(Command::Pass(order)) = desk.next_pipeline(Time(0)) {
                if let Order::Write { rounds, .. } = &order && rounds.len() >= 2 && multi_order.is_none() {
                    multi_order = Some(order.clone());
                }
                line.push_back(order);
            }
            if multi_order.is_some() {
                break;
            }
            let Some(order) = line.pop_front() else { break };
            let said = order
                .answers()
                .iter()
                .map(|_| Said {
                    words: vec![Word(400 + step)],
                    logs: None,
                    drafts: Drafts { words: vec![Word(500), Word(501), Word(502)], parents: vec![], chances: vec![] },
                })
                .collect();
            desk.done(order.piece(), said);
        }
        let order = multi_order.expect("6 concurrent writers on 12 cards must emit multi-chat rounds");
        let Order::Write { piece, rounds } = &order else { unreachable!() };
        assert!(rounds.len() >= 2);
        let layers_per_board = [14, yp - 14, 40 - yp];
        for (rank, part) in fit.parts.iter_mut().enumerate() {
            let shape = part.shape(&order);
            let steps = part.steps(&shape);
            part.plan().audit(&steps).unwrap();
            let names: Vec<_> = steps
                .iter()
                .filter_map(|s| match s {
                    model::Step::Run(d) => Some(d.name()),
                    _ => None,
                })
                .collect();
            let count = |name| names.iter().filter(|&&n| n == name).count();
            assert_eq!(count("experts_eight_moe"), layers_per_board[rank / 4], "yp={yp} rank={rank}");
            assert_eq!(count("attention_eight_split"), layers_per_board[rank / 4]);
            assert_eq!(count("attention_eight_query"), layers_per_board[rank / 4]);
            assert_eq!(count("attention_eight_groups"), layers_per_board[rank / 4]);
            assert_eq!(count("experts_eight_balance"), 0);
            assert_eq!(count("attention_eight_back"), layers_per_board[rank / 4]);
            assert_eq!(count("links_stage_eight"), [1, 2, 1][rank / 4]);
            let copy_count = steps.iter().filter(|s| matches!(s, model::Step::Copy { .. })).count();
            assert_eq!(copy_count, 0, "multi-chat round should emit zero Step::Copy launches (yp={yp} rank={rank})");
            // Board P runs ONE fused SparkFlatHeadMulti + ONE shared SparkScan for the target rows,
            // per-chat SparkSiftConfirm (with pre-stamped context) + StateSeedStamp + SparkFlatHead + SparkScan for drafter chain,
            // and fuses state_tap into LinksEightSettleTap on layers 36..39.
            if rank >= 8 {
                assert_eq!(count("links_eight_settle_tap"), 3);
                assert_eq!(count("state_tap"), 0);
                assert_eq!(count("draft_spark_flat_head_multi"), 1);
                assert_eq!(count("draft_spark_chain_head_multi"), 1);
                assert_eq!(count("draft_spark_flat_head"), 0);
                assert_eq!(count("draft_spark_scan"), 1);
                assert_eq!(count("draft_spark_scan_many"), 1);
                assert_eq!(count("draft_spark_attend_many"), 3);
                assert_eq!(count("draft_spark_attend"), 0);
                assert_eq!(count("draft_spark_settle_many"), 7);
                assert_eq!(count("draft_spark_settle"), 0);
                assert_eq!(count("draft_spark_open_many"), 3);
                assert_eq!(count("draft_spark_open"), 0);
                assert_eq!(count("draft_spark_up_many"), 3);
                assert_eq!(count("draft_spark_up"), 0);
                assert_eq!(count("draft_spark_down_many"), 3);
                assert_eq!(count("draft_spark_down"), 0);
                assert_eq!(count("draft_spark_sift_confirm_many"), 1);
                assert_eq!(count("draft_spark_sift_confirm"), 0);
                assert_eq!(count("draft_spark_context_many"), 1);
                assert_eq!(count("draft_spark_context"), 0);
                assert_eq!(count("state_seed_stamp_many"), 1);
                assert_eq!(count("state_seed_stamp"), 0);
                assert_eq!(count("draft_spark_chain_four_many"), 1);
                assert_eq!(count("draft_spark_chain_four"), 0);
                assert_eq!(count("draft_spark_note"), 0);
                for eliminated in [
                    "draft_spark_flat",
                    "draft_spark_head",
                    "draft_spark_sift",
                    "draft_spark_confirm",
                    "draft_spark_stamp",
                ] {
                    assert_eq!(count(eliminated), 0, "{eliminated} should be fused");
                }
            }
            assert_eq!(count("attention_eight_clock"), 1);
            assert_eq!(count("attention_latent_clock_both"), 0);
            assert_eq!(count("attention_latent_clock"), 0);
            assert!(
                steps.iter().all(|s| !matches!(s, model::Step::Copy { .. })),
                "multi-chat round must have zero Step::Copy on rank {rank}"
            );
            assert_eq!(count("attention_eight_compress_pair"), [2, 1, 0][rank / 4]);
            assert_eq!(count("attention_eight_compress_single"), [0, 1, 0][rank / 4]);
            assert_eq!(count("attention_latent_compress_pair") + count("attention_latent_compress_single"), 0);
            assert_eq!(count("links_receipt_multi"), if rank < 8 { 1 } else { 2 });
        }
        // Verify Share::said decodes all K packed chat reports (with chances) independently and rejects stale pieces.
        let lo = piece.0 as i32;
        let hi = (piece.0 >> 32) as i32;
        let mut raw = Vec::new();
        for (c, r) in rounds.iter().enumerate() {
            let mut fields = [-1i32; 14];
            fields[0] = lo;
            fields[1] = hi;
            fields[2] = 1;
            fields[3] = (2000 + c as i32) + usize::from(r.words[0] == Word(2000)) as i32;
            for d in 0..5u32 {
                let q = 3600 - d * 450;
                let kept = u32::from(d < 2);
                fields[9 + d as usize] = ((1u32 << 30) | (q << 18) | (kept << 17) | (3000 + c as u32 * 10 + d)) as i32;
            }
            raw.extend(fields.into_iter().flat_map(i32::to_le_bytes));
        }
        let said = fit.parts[0].said(&order, &raw).unwrap();
        assert_eq!(said.len(), rounds.len());
        for (c, s) in said.iter().enumerate() {
            assert_eq!(s.words.len(), 1);
            assert_eq!(s.drafts.words, (0..5u32).map(|d| Word(3000 + c as u32 * 10 + d)).collect::<Vec<_>>());
            let mut all = 1.0f32;
            let expected: Vec<desk::Chance> = (0..5u32)
                .map(|d| {
                    all *= (3600 - d * 450) as f32 / 4095.0;
                    desk::Chance::of_worth(all, d < 2).unwrap()
                })
                .collect();
            assert_eq!(s.drafts.chances, expected, "multi-chat round must decode all five packed draft chances");
        }
        // Exercise Share::letter on boards Y and P (multi-chat headers + token ids).
        for rank in [4usize, 8] {
            let part = &mut fit.parts[rank];
            let mut room = vec![0u8; part.plan().letter as usize];
            let mut letter = Letter::new(&mut room);
            let shape = part.letter(&order, &mut letter);
            assert_eq!(shape, part.shape(&order));
            assert!(letter.parts().len() >= rounds.len(), "expected per-chat headers in multi-chat letter");
        }
        // Corrupt chat 1's piece number: must be rejected.
        let mut bad = raw.clone();
        bad[56] ^= 1;
        assert!(fit.parts[0].said(&order, &bad).is_err());
    }
}

/// Replacement for write 1 (main's `22621` rail width was intentionally superseded by the unified
/// `RAIL = 64 + 4092 * 23133` geometry in commit 01403572; builds without 8-row multi-chat rounds
/// keep the 6-row `FRAME_SIX = (64 + 6 * 23133 + 255) & !255` stride).
/// Verifies 4-card packs emit no stage rails and 8-card write parities 0 and 1 stay 256-byte aligned,
/// disjoint, and strictly inside bank zero with room for every 6-row write packet.
#[test]
fn write_1_eight_card_write_rails_fit_disjoint_parities_in_bank_zero() {
    const RAIL: u64 = 64 + 4092 * 23133;
    const BANK: u64 = (RAIL + 255) & !255;
    const FRAME_SIX: u64 = (64 + 6 * 23133 + 255) & !255;
    const MAX_SIX_PACKET: u64 = 64 + 6 * 23133;

    let cfg = checkpoint();
    let sizes = pack::deepseek::Sizes::read(&cfg).unwrap();
    let digest = include_str!("index.sha256").trim();

    // 4-card packs have a single board and must emit zero stage transfers.
    let h4: Vec<_> = (0..4)
        .map(|r| {
            deepseek::Image::with_planes(&sizes, pack::Rank::new(r, 4).unwrap())
                .unwrap()
                .reserved_head(cfg.clone(), digest)
                .unwrap()
        })
        .collect();
    let f4 = DeepSeek::read(&h4.iter().collect::<Vec<_>>())
        .unwrap()
        .fit(33_775_157_248, &Wishes { longest: Some(Pos(65_536)), chats: Some(2), ..Wishes::default() })
        .unwrap();
    for part in &f4.parts {
        for shape in part.recorded() {
            for step in part.steps(&shape) {
                assert!(!matches!(
                    step,
                    model::Step::Run(doors::Launch::LinksStage(_) | doors::Launch::LinksStageEight(_))
                ));
            }
        }
    }

    // 8-card packs: every recorded write uses single-chat LinksStage with disjoint parities 0 and 1 inside bank 0.
    let h8: Vec<_> = (0..8)
        .map(|r| {
            deepseek::Image::with_planes(&sizes, pack::Rank::new(r, 8).unwrap())
                .unwrap()
                .reserved_head(cfg.clone(), digest)
                .unwrap()
        })
        .collect();
    let f8 = DeepSeek::read(&h8.iter().collect::<Vec<_>>())
        .unwrap()
        .fit(33_775_157_248, &Wishes { longest: Some(Pos(65_536)), chats: Some(2), ..Wishes::default() })
        .unwrap();
    let mut parity0 = 0usize;
    let mut parity1 = 0usize;
    for part in &f8.parts {
        for shape in part.recorded() {
            for step in part.steps(&shape) {
                assert!(!matches!(step, model::Step::Run(doors::Launch::LinksStageEight(_))));
                if let model::Step::Run(doors::Launch::LinksStage(d)) = step && d.turn {
                    assert!((1..=6).contains(&d.rows) && d.chosen.is_none());
                    let bank_off = d.rail.at % BANK;
                    assert_eq!(bank_off % 256, 0, "unaligned write frame offset {bank_off}");
                    if bank_off == 0 {
                        assert_eq!(d.rail.bytes, RAIL);
                        const { assert!(FRAME_SIX >= MAX_SIX_PACKET); }
                        parity0 += 1;
                    } else {
                        assert_eq!(bank_off, FRAME_SIX, "unexpected parity-1 offset {bank_off}");
                        assert_eq!(d.rail.bytes, RAIL - FRAME_SIX);
                        assert!(d.rail.bytes >= MAX_SIX_PACKET);
                        assert!(bank_off + d.rail.bytes <= RAIL);
                        parity1 += 1;
                    }
                }
            }
        }
    }
    assert!(parity0 > 0 && parity0 == parity1, "parity counts mismatch: p0={parity0}, p1={parity1}");
}

/// DESIGN.md rule 2 and Runner::warm require every kernel to run once during warm-up before serving.
/// On a 12-card fast pack with chats >= 2, Share::recorded() warms one two-chat multi-chat shape
/// across both parities so all thirteen multi-chat doors are recorded and warmed at startup.
#[test]
fn write_4_multi_chat_doors_are_warmed_at_startup() {
    let family = DeepSeek::with_planes(&checkpoint()).unwrap();
    let fit = family
        .fit(31_998 << 20, &Wishes { longest: Some(Pos(32_768)), chats: Some(4), ..Wishes::default() })
        .unwrap();
    let mut warmed = std::collections::BTreeSet::new();
    let mut multi_rails = std::collections::BTreeSet::new();
    for part in &fit.parts {
        for shape in part.recorded().into_iter().chain(part.others()) {
            for step in part.steps(&shape) {
                if let model::Step::Run(d) = step {
                    warmed.insert(d.name());
                    if let doors::Launch::LinksStageEight(s) = d {
                        multi_rails.insert((s.rail.on, s.rail.at));
                    }
                }
            }
        }
    }
    let required = [
        "attention_eight_split",
        "attention_eight_query",
        "attention_eight_groups",
        "attention_eight_back",
        "attention_eight_engram",
        "experts_eight_moe",
        "links_eight_settle",
        "links_eight_settle_tap",
        "links_eight_gather",
        "links_stage_eight",
        "links_receipt_multi",
        "draft_spark_flat_head_multi",
        "draft_spark_chain_head_multi",
        "draft_spark_scan_many",
        "draft_spark_attend_many",
        "draft_spark_settle_many",
        "draft_spark_open_many",
        "draft_spark_up_many",
        "draft_spark_down_many",
        "draft_spark_chain_four_many",
        "draft_spark_context_many",
        "draft_spark_sift_confirm_many",
        "state_seed_stamp_many",
        "state_engram_rows8",
        "state_engram_gate8",
    ];
    let missing: Vec<_> = required.into_iter().filter(|d| !warmed.contains(d)).collect();
    assert!(
        missing.is_empty(),
        "multi-chat doors have no warm-up shape in recorded()/others(): {missing:?}",
    );
    assert!(multi_rails.len() >= 2, "both parities of links_stage_eight must be warmed: {multi_rails:?}");
}

/// All 43 distinct sorted partitions of `2..=8` rows into `2..=4` chats (each `1..=6` rows)
/// pass full memory-plan audit, letter construction, and packed-chance report decoding on all 12 ranks.
#[test]
fn all_multi_chat_layouts_from_two_to_eight_rows_audit_and_decode_cleanly() {
    use desk::{Draw, Order, Round};
    use model::Part;
    use pack::deepseek::{BALANCED_YP, DEFAULT_YP};
    use units::{ChatNo, PieceNo, RoundNo, SlotNo, Word};

    let mut layouts = Vec::new();
    for total in 2..=8usize {
        for chats in 2..=4usize.min(total) {
            fn parts(rem: usize, left: usize, max_part: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
                if left == 0 {
                    if rem == 0 {
                        out.push(cur.clone());
                    }
                    return;
                }
                let hi = max_part.min(rem - (left - 1));
                let lo = rem.div_ceil(left);
                for p in lo..=hi {
                    cur.push(p);
                    parts(rem - p, left - 1, p, cur, out);
                    cur.pop();
                }
            }
            parts(total, chats, 6, &mut Vec::new(), &mut layouts);
        }
    }
    assert_eq!(layouts.len(), 43, "expected all 43 sorted partitions of 2..=8 into 2..=4 chats");

    let source = checkpoint();
    let room = 31_998u64 << 20;
    for yp in [DEFAULT_YP, BALANCED_YP] {
        let family = DeepSeek::with_planes_cut(&source, yp).unwrap();
        let fit = family
            .fit(room, &Wishes { longest: Some(Pos(32_768)), chats: Some(8), ..Wishes::default() })
            .unwrap();
        let mut pos = [64u32; 4];
        for (idx, layout) in layouts.iter().enumerate() {
            let piece = PieceNo(100 + idx as u64);
            let rounds: Vec<Round> = layout
                .iter()
                .enumerate()
                .map(|(c, &r)| {
                    let from = Pos(pos[c]);
                    pos[c] += 1;
                    Round {
                        words: (0..r).map(|j| Word(500 + (c as u32) * 20 + j as u32)).collect(),
                        parents: vec![],
                        no: RoundNo(1 + idx as u32),
                        chat: ChatNo(1 + c as u64),
                        slot: SlotNo(c as u8),
                        from,
                        rows: Rows(r as u32),
                        draw: Draw::Greedy,
                        scores: vec![],
                        pages: Default::default(),
                        beside_prompt: false,
                        copies_on: false,
                    }
                })
                .collect();
            let order = Order::Write { piece, rounds: rounds.clone() };
            for (rank, part) in fit.parts.iter().enumerate() {
                let shape = part.shape(&order);
                let steps = part.steps(&shape);
                part.plan().audit(&steps).unwrap_or_else(|e| panic!("yp={yp} rank={rank} layout={layout:?}: {e}"));
            }
            // Build packed 56-byte reports for every chat in the layout and verify `said()` decodes all 5 drafts + chances.
            let lo = piece.0 as i32;
            let hi = (piece.0 >> 32) as i32;
            let mut raw = Vec::with_capacity(layout.len() * 56);
            for (c, r) in rounds.iter().enumerate() {
                let mut fields = [-1i32; 14];
                fields[0] = lo;
                fields[1] = hi;
                fields[2] = 1;
                fields[3] = 2000 + c as i32 + i32::from(r.words[0] == Word(2000));
                for d in 0..5u32 {
                    let q = 3500 - d * 400;
                    let kept = u32::from(d < 2);
                    fields[9 + d as usize] = ((1u32 << 30) | (q << 18) | (kept << 17) | (3000 + c as u32 * 10 + d)) as i32;
                }
                raw.extend(fields.into_iter().flat_map(i32::to_le_bytes));
            }
            let said = fit.parts[0].said(&order, &raw).unwrap();
            assert_eq!(said.len(), layout.len());
            for s in &said {
                assert_eq!(s.drafts.words.len(), 5);
                assert_eq!(s.drafts.chances.len(), 5);
            }
        }
    }

    // Same 43 layouts on 8-card resident EXL3 (2 boards, crew_eight).
    let exl3_specs = |rank: pack::Rank| -> std::collections::BTreeMap<usize, pack::deepseek::LayerExl3> {
        pack::deepseek::Stage::of(rank)
            .unwrap()
            .layers()
            .map(|i| (i, pack::deepseek::LayerExl3 { native: 180, held: 204, tr_words: 130_000_000 }))
            .collect()
    };
    let exl3 = DeepSeek::with_exl3(&source, exl3_specs).unwrap();
    let fit8 = exl3
        .fit(32_290u64 << 20, &Wishes { longest: Some(Pos(32_768)), chats: Some(4), ..Wishes::default() })
        .unwrap();
    assert_eq!(desk::Model::write_times(&fit8.batching), Some(&desk::DeepSeekV41::TWO_BOARD_EXL3_TIMES));
    let mut pos8 = [64u32; 4];
    for (idx, layout) in layouts.iter().enumerate() {
        let piece = PieceNo(500 + idx as u64);
        let rounds: Vec<Round> = layout
            .iter()
            .enumerate()
            .map(|(c, &r)| {
                let from = Pos(pos8[c]);
                pos8[c] += 1;
                Round {
                    words: (0..r).map(|j| Word(500 + (c as u32) * 20 + j as u32)).collect(),
                    parents: vec![],
                    no: RoundNo(1 + idx as u32),
                    chat: ChatNo(1 + c as u64),
                    slot: SlotNo(c as u8),
                    from,
                    rows: Rows(r as u32),
                    draw: Draw::Greedy,
                    scores: vec![],
                    pages: Default::default(),
                    beside_prompt: false,
                    copies_on: false,
                }
            })
            .collect();
        let order = Order::Write { piece, rounds };
        for (rank, part) in fit8.parts.iter().enumerate() {
            let shape = part.shape(&order);
            let steps = part.steps(&shape);
            part.plan().audit(&steps).unwrap_or_else(|e| panic!("8-card EXL3 rank={rank} layout={layout:?}: {e}"));
        }
    }
}

#[test]
fn multi_chat_eight_row_rounds_on_eight_card_exl3() {
    use desk::{Ask, Command, Desk, Drafts, Draw, Model, Order, Question, Said};
    use model::{Letter, Part};
    use pack::{Rank, deepseek::{LayerExl3, Stage}};
    use std::collections::{BTreeMap, VecDeque};
    use units::{Time, Word};

    let source = checkpoint();
    let specs_for = |rank: Rank| -> BTreeMap<usize, LayerExl3> {
        Stage::of(rank)
            .unwrap()
            .layers()
            .map(|i| (i, LayerExl3 { native: 180, held: 204, tr_words: 130_000_000 }))
            .collect()
    };
    let family = DeepSeek::with_exl3(&source, specs_for).unwrap();
    let room = 32_290u64 << 20;
    let mut fit = family
        .fit(room, &Wishes { longest: Some(Pos(524_288)), chats: Some(4), ..Wishes::default() })
        .unwrap();
    assert_eq!(fit.parts.len(), 8);
    assert!(!fit.batching.guesses_on(), "8-card EXL3 keeps guesses_on=false");
    assert_eq!(fit.batching.multi_write_rows(), 8, "8-card EXL3 enables 8-row multi-chat rounds");

    // Verify K == 1 recorded round uses crew_six and ZERO multi-chat / eight-row kernels.
    for (rank, part) in fit.parts.iter().enumerate() {
        let names: Vec<_> = part
            .steps(&part.recorded()[0])
            .into_iter()
            .filter_map(|s| match s {
                model::Step::Run(d) => Some(d.name()),
                _ => None,
            })
            .collect();
        assert_eq!(names.iter().filter(|&&n| n == "experts_crew_six").count(), 20, "rank {rank}");
        assert!(!names.iter().any(|n| n.contains("eight") || n.contains("multi")), "K=1 touched multi-chat kernel: {names:?}");
    }

    // With 2 concurrent writers on 2 stages, Desk keeps solo rounds (K == 1, zero overhead).
    {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        for k in 0..2u32 {
            let prompt = (0..32u32).map(|i| Word(1000 + k * 100 + i)).collect();
            desk.arrive(
                Ask {
                    question: Question { prompt, most: Rows(10), ends: [].into(), draw: Draw::Greedy, more: None },
                    alone: false,
                    every_row: false,
                },
                Time(0),
            )
            .unwrap();
        }
        let mut line = VecDeque::new();
        for step in 0..30u32 {
            while let Some(Command::Pass(order)) = desk.next_pipeline(Time(0)) {
                if let Order::Write { rounds, .. } = &order {
                    assert_eq!(rounds.len(), 1, "2 writers on 2 stages must stay single-chat");
                }
                line.push_back(order);
            }
            let Some(order) = line.pop_front() else { break };
            let said = order
                .answers()
                .iter()
                .map(|_| Said {
                    words: vec![Word(400 + step)],
                    logs: None,
                    drafts: Drafts { words: vec![Word(500), Word(501), Word(502)], parents: vec![], chances: vec![] },
                })
                .collect();
            desk.done(order.piece(), said);
        }
    }

    // With 3 and 4 concurrent writers on 8 cards, Desk emits multi-chat 8-row rounds across both boards.
    for writers in [3u32, 4u32] {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        for k in 0..writers {
            let prompt = (0..32u32).map(|i| Word(2000 + k * 100 + i)).collect();
            desk.arrive(
                Ask {
                    question: Question { prompt, most: Rows(12), ends: [].into(), draw: Draw::Greedy, more: None },
                    alone: false,
                    every_row: false,
                },
                Time(0),
            )
            .unwrap();
        }
        let mut line = VecDeque::new();
        let mut multi_order = None;
        for step in 0..80u32 {
            while let Some(Command::Pass(order)) = desk.next_pipeline(Time(0)) {
                if let Order::Write { rounds, .. } = &order && rounds.len() >= 2 && multi_order.is_none() {
                    multi_order = Some(order.clone());
                }
                line.push_back(order);
            }
            if multi_order.is_some() {
                break;
            }
            let Some(order) = line.pop_front() else { break };
            let said = order
                .answers()
                .iter()
                .map(|_| Said {
                    words: vec![Word(400 + step)],
                    logs: None,
                    drafts: Drafts { words: vec![Word(500), Word(501), Word(502)], parents: vec![], chances: vec![] },
                })
                .collect();
            desk.done(order.piece(), said);
        }
        let order = multi_order.unwrap_or_else(|| panic!("{writers} writers on 8-card EXL3 must emit multi-chat rounds"));
        let Order::Write { piece, rounds } = &order else { unreachable!() };
        assert!(rounds.len() >= 2);
        let total_rows: u32 = rounds.iter().map(|r| r.rows.0).sum();
        assert!(total_rows <= 8);

        for (rank, part) in fit.parts.iter_mut().enumerate() {
            let shape = part.shape(&order);
            let steps = part.steps(&shape);
            part.plan().audit(&steps).unwrap();
            let names: Vec<_> = steps
                .iter()
                .filter_map(|s| match s {
                    model::Step::Run(d) => Some(d.name()),
                    _ => None,
                })
                .collect();
            let count = |name| names.iter().filter(|&&n| n == name).count();
            // Experts: 20 layers of crew_eight per board, zero eight_moe.
            assert_eq!(count("experts_crew_eight"), 20, "writers={writers} rank={rank}");
            assert_eq!(count("experts_eight_moe"), 0);
            // Attention 8-row projections: 20 per board.
            assert_eq!(count("attention_eight_split"), 20);
            assert_eq!(count("attention_eight_query"), 20);
            assert_eq!(count("attention_eight_groups"), 20);
            assert_eq!(count("attention_eight_back"), 20);
            assert_eq!(count("experts_eight_balance"), 0);
            // Engram before layers 1 and 14 on Board 0 only (20/20 split, no trailing layer-14 on X).
            assert_eq!(count("state_engram_rows8"), if rank < 4 { 2 } else { 0 });
            assert_eq!(count("attention_eight_engram"), if rank < 4 { 2 } else { 0 });
            assert_eq!(count("links_eight_gather"), if rank < 4 { 2 } else { 0 });
            assert_eq!(count("state_engram_gate8"), if rank < 4 { 2 } else { 0 });
            // Single-launch multi-chat attention & search across all K chats.
            assert_eq!(count("attention_eight_near"), if rank < 4 { 2 } else { 0 });
            assert_eq!(count("attention_eight_mixed"), if rank < 4 { 18 } else { 20 });
            assert_eq!(count("attention_latent_near"), 0);
            assert_eq!(count("attention_latent_mixed"), 0);
            // Layer 20 index runs locally on Board 1 (P): fused EightContend + EightShort for the round.
            assert_eq!(count("attention_eight_contend"), if rank < 4 { 3 } else { 5 });
            assert_eq!(count("attention_eight_short"), if rank >= 4 { 1 } else { 0 });
            assert_eq!(count("attention_latent_share"), 0);
            assert_eq!(count("attention_latent_short"), 0);
            assert_eq!(count("attention_eight_seek_mixed"), if rank < 4 { 3 } else { 5 });
            assert_eq!(count("attention_latent_seek_mixed"), 0);
            assert_eq!(count("attention_eight_clock"), 1);
            assert_eq!(count("attention_latent_clock"), 0);
            assert_eq!(count("attention_latent_clock_both"), 0);
            // Stage transfer: 1 StageEight per board, no layer-20 mirror/blocks/chosen across 19->20 cut.
            let stages: Vec<_> = steps
                .iter()
                .filter_map(|s| match s {
                    model::Step::Run(doors::Launch::LinksStageEight(d)) => Some(*d),
                    _ => None,
                })
                .collect();
            assert_eq!(stages.len(), 1);
            assert_eq!(stages[0].send, i32::from(rank < 4));
            assert!(stages[0].mirror0.is_none() && stages[0].blocks.is_none() && stages[0].chosen.is_none());
            // Board 1 drafter & vocabulary scan (batched across all chats in old-decode 8c291e88).
            if rank >= 4 {
                assert_eq!(count("links_eight_settle_tap"), 3);
                assert_eq!(count("state_tap"), 0);
                assert_eq!(count("draft_spark_flat_head_multi"), 1);
                assert_eq!(count("draft_spark_scan"), 1);
                assert_eq!(count("draft_spark_sift_confirm_many"), 1);
                assert_eq!(count("draft_spark_context_many"), 1);
                assert_eq!(count("state_seed_stamp_many"), 1);
                assert_eq!(count("draft_spark_attend_many"), 3);
                assert_eq!(count("draft_spark_open_many"), 3);
                assert_eq!(count("draft_spark_up_many"), 3);
                assert_eq!(count("draft_spark_down_many"), 3);
                assert_eq!(count("draft_spark_settle_many"), 7);
                assert_eq!(count("draft_spark_chain_head_multi"), 1);
                assert_eq!(count("draft_spark_scan_many"), 1);
                assert_eq!(count("draft_spark_chain_four_many"), 1);
                assert_eq!(count("draft_spark_flat_head"), 0);
                assert_eq!(count("draft_spark_sift_confirm"), 0);
                assert_eq!(count("state_seed_stamp"), 0);
                assert_eq!(count("draft_spark_chain_four"), 0);
            }
            assert_eq!(count("links_receipt_multi"), 1);
        }

        // Verify Share::said decodes all K packed chat reports (with chances) independently and rejects stale pieces.
        let lo = piece.0 as i32;
        let hi = (piece.0 >> 32) as i32;
        let mut raw = Vec::new();
        for (c, r) in rounds.iter().enumerate() {
            let mut fields = [-1i32; 14];
            fields[0] = lo;
            fields[1] = hi;
            fields[2] = 1;
            fields[3] = (2000 + c as i32) + usize::from(r.words[0] == Word(2000)) as i32;
            for d in 0..5u32 {
                let q = 3600 - d * 450;
                let kept = u32::from(d < 2);
                fields[9 + d as usize] = ((1u32 << 30) | (q << 18) | (kept << 17) | (3000 + c as u32 * 10 + d)) as i32;
            }
            raw.extend(fields.into_iter().flat_map(i32::to_le_bytes));
        }
        let said = fit.parts[0].said(&order, &raw).unwrap();
        assert_eq!(said.len(), rounds.len());
        for (c, s) in said.iter().enumerate() {
            assert_eq!(s.words.len(), 1);
            assert_eq!(s.drafts.words, (0..5u32).map(|d| Word(3000 + c as u32 * 10 + d)).collect::<Vec<_>>());
            let mut all = 1.0f32;
            let expected: Vec<desk::Chance> = (0..5u32)
                .map(|d| {
                    all *= (3600 - d * 450) as f32 / 4095.0;
                    desk::Chance::of_worth(all, d < 2).unwrap()
                })
                .collect();
            assert_eq!(s.drafts.chances, expected, "multi-chat round must decode all five packed draft chances");
        }
        let mut bad = raw.clone();
        bad[56] ^= 1;
        assert!(fit.parts[0].said(&order, &bad).is_err());

        // Exercise Share::letter on Board 1 (Board 0 needs bound Engram tables for gather).
        let part = &mut fit.parts[4];
        let mut buf = vec![0u8; part.plan().letter as usize];
        let mut letter = Letter::new(&mut buf);
        let shape = part.letter(&order, &mut letter);
        assert_eq!(shape, part.shape(&order));
        assert!(letter.parts().len() >= rounds.len(), "expected per-chat headers in 8-card multi-chat letter");
    }
}

/// Rounds without guesses (1 row) beside a long prompt and inside multi-chat rounds
/// must still store the chat's confirmed tap rows into its drafter ring (`SparkContext`)
/// so the drafter's 256-row window stays continuous into the next drafting round.
#[test]
fn drafter_window_survives_guessless_rounds_beside_prompt_and_multi_chat() {
    use desk::{ChatNo, Chunk, ChunkNo, Depth, Drafts, PieceNo, Prompt, Round, RoundNo, Said, SlotNo, Start, Tables};
    use doors::Launch;
    use model::Step;

    let family = DeepSeek::with_planes(&checkpoint()).unwrap();
    let fit = family
        .fit(32 << 30, &Wishes { longest: Some(Pos(16_384)), chats: Some(6), ..Wishes::default() })
        .unwrap();
    let board_p = &fit.parts[8];

    // Helper: extract (rows, ring_spot) of every DraftSparkContext on board P, verifying
    // taps at layers 37..39 and SparkStamp(following=Some) precede it.
    let context_updates = |order: &Order| -> Vec<(i32, Spot)> {
        let shape = board_p.shape(order);
        let steps = board_p.steps(&shape);
        board_p.plan().audit(&steps).unwrap();
        let taps = steps
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    Step::Run(
                        Launch::StateTap(_)
                            | Launch::StateFlashReadTap(_)
                            | Launch::LinksSixSettleTap(_)
                            | Launch::LinksEightSettleTap(_)
                    )
                )
            })
            .count();
        assert_eq!(taps, 3, "expected 3 drafter taps (layers 37..39) on {order:?}");
        let mut stamped_with_following = 0usize;
        let mut out = Vec::new();
        for step in &steps {
            match step {
                Step::Run(Launch::DraftSparkStamp(s)) if s.following.is_some() => stamped_with_following += 1,
                Step::Run(Launch::DraftSparkSiftConfirm(s)) if s.ctx_kept.is_some() => stamped_with_following += 1,
                Step::Run(Launch::DraftSparkSiftConfirmMany(s)) => stamped_with_following += s.chats as usize,
                Step::Run(Launch::DraftSparkContext(c)) => out.push((c.rows, c.ring)),
                Step::Run(Launch::DraftSparkContextMany(c)) => {
                    out.push((c.rows0, c.ring0));
                    out.push((c.rows1, c.ring1));
                    if let Some(r) = c.ring2 {
                        out.push((c.rows2, r));
                    }
                    if let Some(r) = c.ring3 {
                        out.push((c.rows3, r));
                    }
                }
                _ => (),
            }
        }
        assert_eq!(stamped_with_following, out.len(), "each SparkContext must stamp kept from following");
        out
    };

    // 1. Prompt end for chat 1 in slot 0 (64 words): seeds slot 0's drafter ring.
    let prompt_order = Order::Read {
        piece: PieceNo(1),
        chunks: vec![Chunk::Read(Prompt {
            pictures: Default::default(),
            shown: vec![],
            words: (100..164).map(Word).collect(),
            no: ChunkNo(1),
            chat: ChatNo(1),
            slot: SlotNo(0),
            start: Some(Start::Empty),
            from: Pos(0),
            rows: Rows(64),
            last: Some(Draw::Greedy),
            scores: None,
            depth: Depth::All,
            save: Some(desk::Save::Prompt),
            pages: Tables::default(),
        })],
    };
    let seeded = context_updates(&prompt_order);
    assert_eq!(seeded.len(), 1);
    let slot0_ring = seeded[0].1;

    // 2. Guessless 1-row write for chat 1 in slot 0 beside a long prompt (`beside_prompt: true`).
    let guessless_beside = Order::Write {
        piece: PieceNo(2),
        rounds: vec![Round {
            chat: ChatNo(1),
            slot: SlotNo(0),
            no: RoundNo(1),
            from: Pos(64),
            rows: Rows(1),
            draw: Draw::Greedy,
            words: vec![Word(200)],
            parents: vec![],
            pages: Tables::default(),
            scores: vec![],
            beside_prompt: true,
            copies_on: false,
        }],
    };
    assert_eq!(context_updates(&guessless_beside), vec![(1, slot0_ring)]);

    // 3. Multi-chat round mixing 1-row guessless chats (slots 0 and 2) with 3-row chats (slots 1 and 3).
    let make_round = |chat: u64, slot: u8, from: u32, words: &[u32]| Round {
        chat: ChatNo(chat),
        slot: SlotNo(slot),
        no: RoundNo(2),
        from: Pos(from),
        rows: Rows(words.len() as u32),
        draw: Draw::Greedy,
        words: words.iter().copied().map(Word).collect(),
        parents: vec![],
        pages: Tables::default(),
        scores: vec![],
        beside_prompt: false,
        copies_on: false,
    };
    let multi_guessless = Order::Write {
        piece: PieceNo(3),
        rounds: vec![
            make_round(1, 0, 65, &[201]),
            make_round(2, 1, 32, &[301, 302, 303]),
            make_round(3, 2, 48, &[401]),
            make_round(4, 3, 24, &[501, 502, 503]),
        ],
    };
    let multi_ctx = context_updates(&multi_guessless);
    assert_eq!(multi_ctx.len(), 4);
    assert_eq!(multi_ctx[0], (1, slot0_ring), "1-row chat in slot 0 must still update slot 0's drafter ring");
    assert_eq!(multi_ctx[2].0, 1, "1-row chat in slot 2 must still update slot 2's drafter ring");
    assert_ne!(multi_ctx[0].1, multi_ctx[1].1);
    assert_ne!(multi_ctx[0].1, multi_ctx[2].1);

    // 4. Next drafting round for chat 1 in slot 0: SparkAttend reads the exact same 3 rings.
    let next_draft = Order::Write {
        piece: PieceNo(4),
        rounds: vec![make_round(1, 0, 66, &[202, 203, 204, 205, 206, 207])],
    };
    let shape = board_p.shape(&next_draft);
    let steps = board_p.steps(&shape);
    board_p.plan().audit(&steps).unwrap();
    let attend_caches: Vec<Spot> = steps
        .iter()
        .filter_map(|s| match s {
            Step::Run(Launch::DraftSparkAttend(a)) => Some(a.cache),
            _ => None,
        })
        .collect();
    assert_eq!(attend_caches.len(), 3);
    for (k, cache) in attend_caches.iter().enumerate() {
        assert_eq!(*cache, slot0_ring.part(k as u64 * (slot0_ring.bytes / 3), slot0_ring.bytes / 3));
    }

    // Also drive a real Desk with a writer beside a 10,000-word prompt where the writer gets 0 drafts
    // and verify the desk emits 1-row `beside_prompt: true` rounds that update the drafter ring.
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let writer = desk
        .arrive(
            Ask {
                question: Question { prompt: (10..42).map(Word).collect(), most: Rows(8), ends: [Word(1)].into(), draw: Draw::Greedy, more: None },
                alone: false,
                every_row: false,
            },
            Time(0),
        )
        .unwrap();
    let Some(desk::Command::Pass(o)) = desk.next_pipeline(Time(1)) else { panic!("first read") };
    desk.done(o.piece(), vec![Said { words: vec![Word(700)], logs: None, drafts: Drafts::default() }]);
    let _long = desk
        .arrive(
            Ask {
                question: Question { prompt: (1000..11000).map(Word).collect(), most: Rows(2), ends: [Word(1)].into(), draw: Draw::Greedy, more: None },
                alone: false,
                every_row: false,
            },
            Time(2),
        )
        .unwrap();
    let mut saw_guessless_beside = false;
    let mut line = std::collections::VecDeque::new();
    for step in 0..40u32 {
        while let Some(desk::Command::Pass(ord)) = desk.next_pipeline(Time(10 + step as u64 * 1000)) {
            if let Order::Write { rounds, .. } = &ord
                && rounds.len() == 1
                && rounds[0].chat == writer
                && rounds[0].rows == Rows(1)
                && rounds[0].beside_prompt
            {
                assert_eq!(context_updates(&ord), vec![(1, slot0_ring)]);
                saw_guessless_beside = true;
            }
            line.push_back(ord);
        }
        if saw_guessless_beside {
            break;
        }
        let Some(ord) = line.pop_front() else { break };
        let said = ord.answers().iter().map(|_| Said { words: vec![Word(701 + step)], logs: None, drafts: Drafts::default() }).collect();
        desk.done(ord.piece(), said);
    }
    assert!(saw_guessless_beside, "desk must issue a 1-row guessless write beside a long prompt");
}

#[test]
fn single_chat_eight_row_copy_round_on_twelve_cards() {
    use desk::{ChatNo, Drafts, PieceNo, Round, RoundNo, Said, SlotNo, Tables};
    use model::{Letter, Step};

    let source = checkpoint();
    for yp in [pack::deepseek::DEFAULT_YP, pack::deepseek::BALANCED_YP] {
        let family = DeepSeek::with_planes_cut(&source, yp).unwrap();
        let mut fit = family
            .fit(32 << 30, &Wishes { longest: Some(Pos(4096)), chats: Some(2), ..Wishes::default() })
            .unwrap();
        assert_eq!(desk::Model::copy_write_rows(&fit.batching), Rows(8), "12-card fast pack must allow 8-row single-chat copies");
        assert_eq!(desk::Model::copy_write_rows(&Policy::new(8).unwrap()), Rows(6));
        assert_eq!(desk::Model::copy_write_rows(&Policy::new(4).unwrap()), Rows(6));

        // 8-row single-chat copy rounds must be recorded on every rank.
        for (rank, part) in fit.parts.iter().enumerate() {
            let has_eight = part.recorded().iter().any(|s| {
                let steps = part.steps(s);
                steps.iter().any(|st| matches!(st, Step::Run(doors::Launch::ExpertsEightMoe(d)) if d.rows == 8))
            });
            assert!(has_eight, "yp={yp} rank={rank}: 8-row single-chat write must be in recorded()");
        }

        let words: Vec<Word> = (100..108).map(Word).collect();
        let piece = PieceNo(42);
        let order = Order::Write {
            piece,
            rounds: vec![Round {
                chat: ChatNo(1),
                slot: SlotNo(0),
                no: RoundNo(1),
                from: Pos(256),
                rows: Rows(8),
                draw: Draw::Greedy,
                words: words.clone(),
                parents: vec![],
                pages: Tables::default(),
                scores: vec![],
                beside_prompt: false,
                copies_on: false,
            }],
        };

        let layers_per_board = [14, yp - 14, 40 - yp];
        for (rank, part) in fit.parts.iter_mut().enumerate() {
            let shape = part.shape(&order);
            let steps = part.steps(&shape);
            part.plan().audit(&steps).unwrap();
            let names: Vec<_> = steps
                .iter()
                .filter_map(|s| match s {
                    Step::Run(d) => Some(d.name()),
                    _ => None,
                })
                .collect();
            let count = |name| names.iter().filter(|&&n| n == name).count();
            assert_eq!(count("experts_eight_moe"), layers_per_board[rank / 4], "yp={yp} rank={rank}");
            assert_eq!(count("attention_eight_split"), layers_per_board[rank / 4]);
            assert_eq!(count("attention_eight_query"), layers_per_board[rank / 4]);
            assert_eq!(count("attention_eight_groups"), layers_per_board[rank / 4]);
            assert_eq!(count("attention_eight_back"), layers_per_board[rank / 4]);
            assert_eq!(count("links_stage_eight"), 0, "single-chat 8-row uses unified links_stage");
            if yp == pack::deepseek::BALANCED_YP && rank >= 4 {
                let with_chosen = steps
                    .iter()
                    .filter(|s| matches!(s, Step::Run(doors::Launch::LinksStage(d)) if d.chosen.is_some()))
                    .count();
                assert_eq!(with_chosen, 1);
            }
            assert_eq!(count("links_receipt_multi"), if rank < 8 { 1 } else { 2 });
            if rank >= 8 {
                assert_eq!(count("draft_spark_scan"), 2);
                assert_eq!(count("draft_spark_sift"), 2);
                assert_eq!(count("draft_spark_confirm_wide"), 1);
                assert_eq!(count("draft_spark_context"), 1);
                assert_eq!(count("draft_spark_attend"), 3);
                assert_eq!(count("draft_spark_chain_four"), 1);
                let seq: Vec<_> = names
                    .iter()
                    .copied()
                    .filter(|&n| matches!(n, "draft_spark_confirm_wide" | "draft_spark_context" | "draft_spark_chain_four"))
                    .collect();
                assert_eq!(
                    seq,
                    ["draft_spark_confirm_wide", "draft_spark_context", "draft_spark_chain_four"]
                );
            }
            // Exercise letter on Y and P (and blank on all).
            if rank >= 4 {
                let mut room = vec![0u8; part.plan().letter as usize];
                let mut letter = Letter::new(&mut room);
                assert_eq!(part.letter(&order, &mut letter), shape);
            }
        }

        // Verify Share::said for all four break-off and match cases.
        let lo = piece.0 as i32;
        let hi = (piece.0 >> 32) as i32;
        let pack_report = |targets: &[u32], draft0: Option<u32>| -> Vec<u8> {
            let mut f = [-1i32; 14];
            f[0] = lo;
            f[1] = hi;
            f[2] = targets.len() as i32;
            for (i, &w) in targets.iter().enumerate() {
                f[3 + i] = w as i32;
            }
            if let Some(d) = draft0 {
                f[9] = d as i32;
            }
            f.into_iter().flat_map(i32::to_le_bytes).collect()
        };
        // Full 8-word match (words 101..108 + bonus 108) -> returns 8 words and the single drafter's draft in report0.
        let raw_full = [pack_report(&[101, 102, 103, 104, 105, 106], Some(901)), pack_report(&[107, 108], None)].concat();
        let got = fit.parts[0].said(&order, &raw_full).unwrap();
        assert_eq!(got[0].words, (101..109).map(Word).collect::<Vec<_>>());
        assert_eq!(got[0].drafts.words, vec![Word(901)]);

        // 7-word match (slice 1 breaks at row 7 -> returns 7 words and report0's draft).
        let raw_seven = [pack_report(&[101, 102, 103, 104, 105, 106], Some(902)), pack_report(&[777], None)].concat();
        let got = fit.parts[0].said(&order, &raw_seven).unwrap();
        assert_eq!(got[0].words, vec![Word(101), Word(102), Word(103), Word(104), Word(105), Word(106), Word(777)]);
        assert_eq!(got[0].drafts.words, vec![Word(902)]);

        // Seam break-off (keep0 == 6, bonus 777 != words[6] == 106) -> report1 has keep1 == 0, returns 6 words and report0's draft.
        let raw_seam = [pack_report(&[101, 102, 103, 104, 105, 777], Some(903)), pack_report(&[], None)].concat();
        let got = fit.parts[0].said(&order, &raw_seam).unwrap();
        assert_eq!(got[0].words, vec![Word(101), Word(102), Word(103), Word(104), Word(105), Word(777)]);
        assert_eq!(got[0].drafts.words, vec![Word(903)]);

        // Early break-off inside slice 0 (keep0 == 3) -> report1 has keep1 == 0, returns 3 words and report0's draft.
        let raw_early = [pack_report(&[101, 102, 777], Some(905)), pack_report(&[], None)].concat();
        let got = fit.parts[0].said(&order, &raw_early).unwrap();
        assert_eq!(got[0].words, vec![Word(101), Word(102), Word(777)]);
        assert_eq!(got[0].drafts.words, vec![Word(905)]);

        // Slice 1 report filled despite slice 0 break-off must be rejected.
        let raw_leak = [pack_report(&[101, 102, 777], Some(905)), pack_report(&[107], None)].concat();
        assert!(fit.parts[0].said(&order, &raw_leak).is_err());

        // Corrupted piece in report 1 must be rejected even on early break-off.
        let mut raw_bad = raw_early;
        raw_bad[56] ^= 1;
        assert!(fit.parts[0].said(&order, &raw_bad).is_err());

        // Real Desk drives an 8-row copy flight on 12 cards (Watching -> OneAhead -> TwoAhead).
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let phrase: Vec<Word> = (500..540).map(Word).collect();
        let prompt: std::sync::Arc<[Word]> = [phrase.as_slice(), &phrase[..12]].concat().into();
        let _chat = desk
            .arrive(
                Ask {
                    question: Question { prompt, most: Rows(80), ends: [Word(1)].into(), draw: Draw::Greedy, more: None },
                    alone: false,
                    every_row: false,
                },
                Time(0),
            )
            .unwrap();
        let Some(desk::Command::Pass(read @ Order::Read { .. })) = desk.next_pipeline(Time(1)) else { panic!("read") };
        desk.done(read.piece(), vec![Said { words: vec![phrase[12]], logs: None, drafts: Drafts::default() }]);
        let mut sent_rows = Vec::new();
        while let Some(desk::Command::Pass(Order::Write { rounds, .. })) = desk.next_pipeline(Time(2)) {
            assert_eq!(rounds.len(), 1);
            sent_rows.push(rounds[0].rows);
        }
        assert_eq!(sent_rows, vec![Rows(8), Rows(8), Rows(8)], "12-card fast pack must pipeline three 8-row copy rounds");
    }
}

#[test]
fn copies_1_wide_single_breakoff_overwrites_drafter_ring_before_guess() {
    use desk::{Ask, Command, Desk, Drafts, Draw, Order, Pos, Question, Rows, Said, Time, Word};
    use model::{Family, Launch, Part, Step, Wishes};

    let source = checkpoint();
    let family = DeepSeek::with_planes(&source).unwrap();
    let fit = family
        .fit(32 << 30, &Wishes { longest: Some(Pos(4096)), chats: Some(2), ..Wishes::default() })
        .unwrap();
    let board_p = &fit.parts[8];

    // 6-word match starts an 8-row copy round with no follower ahead (repeat() needs 8 words).
    let base: Vec<Word> = (500..540).map(Word).collect();
    let mut prompt = base.clone();
    prompt.extend([Word(800), Word(801)]);
    prompt.extend_from_slice(&base[10..15]);

    for kept0 in 2..=6usize {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let q = Question {
            prompt: prompt.clone().into(),
            most: Rows(80),
            ends: [Word(1)].into(),
            draw: Draw::Greedy,
            more: None,
        };
        desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
        let Some(Command::Pass(read @ Order::Read { .. })) = desk.next_pipeline(Time(1)) else {
            panic!("expected prompt read");
        };
        desk.done(
            read.piece(),
            vec![Said {
                words: vec![base[15]],
                logs: None,
                drafts: Drafts { words: vec![Word(900), Word(901), Word(902), Word(903), Word(904)], ..Default::default() },
            }],
        );

        let Some(Command::Pass(write_ord @ Order::Write { .. })) = desk.next_pipeline(Time(2)) else {
            panic!("expected 8-row copy write");
        };
        let Order::Write { piece, rounds } = &write_ord else { unreachable!() };
        assert_eq!(rounds[0].rows, Rows(8));
        assert!(desk.next_pipeline(Time(2)).is_none(), "no follower ahead on 6-word match");

        // Break off inside slice 0 at kept0 (rows 2..=6, including seam at kept0 == 6).
        let mut returned = rounds[0].words[1..kept0].to_vec();
        returned.push(Word(9999));
        desk.done(
            *piece,
            vec![Said {
                words: returned,
                logs: None,
                drafts: Drafts { words: vec![Word(7001), Word(7002), Word(7003), Word(7004), Word(7005)], ..Default::default() },
            }],
        );

        let next = desk.next_pipeline(Time(3));
        let Some(Command::Pass(guess_ord @ Order::Guess { .. })) = next else {
            continue;
        };

        // Check whether slice 1 of the broken 8-row write overwrote slot 0's drafter rings
        // at from+6.. after slice 0 wrote its 5 temporary guess keys at [from+kept0..from+kept0+4].
        let write_steps = board_p.steps(&board_p.shape(&write_ord));
        let guess_steps = board_p.steps(&board_p.shape(&guess_ord));
        let guess_caches: Vec<_> = guess_steps
            .iter()
            .filter_map(|s| match s {
                Step::Run(Launch::DraftSparkAttend(a)) => Some(a.cache),
                _ => None,
            })
            .collect();
        assert_eq!(guess_caches.len(), 3, "Order::Guess reads all 3 drafter rings");

        let mut slice0_attends = 0usize;
        let mut slice1_ring_writes = 0usize;
        for step in &write_steps {
            match step {
                Step::Run(Launch::DraftSparkAttend(a)) if guess_caches.contains(&a.cache) => {
                    if slice0_attends < 3 {
                        slice0_attends += 1;
                    } else {
                        slice1_ring_writes += 1;
                    }
                }
                Step::Run(Launch::DraftSparkContext(c))
                    if slice0_attends == 3 && guess_caches.iter().any(|g| c.ring.meets(*g)) =>
                {
                    slice1_ring_writes += 1;
                }
                _ => {}
            }
        }
        assert_eq!(
            slice1_ring_writes, 0,
            "kept0={kept0}: Desk issued Order::Guess reading [from+{kept0}..from+{}] from slot 0 drafter rings, \
             but slice 1 already overwrote [from+6..] in those exact rings ({slice1_ring_writes} writes)",
            kept0 + 4
        );
    }
}

/// Eight-card EXL3 wide-copy path on the Desk: `copy_write_rows() == Rows(8)` and
/// `multi_write_rows() == 8` while keeping `guesses_on() == false`.
/// On a repeated prompt the 2-board desk issues 8-row `Order::Write` rounds and pipelines `OneAhead`
/// across both boards, recovers cleanly from a break-off, and never issues `Order::Guess`.
#[test]
fn eight_card_exl3_wide_copy_desk_sends_eight_row_one_ahead_rounds() {
    use desk::{Command, Drafts, Model, Said, Settings};
    use pack::{Rank, deepseek::{LayerExl3, Stage}};
    use std::collections::BTreeMap;
    let source = checkpoint();
    let specs_for = |rank: Rank| -> BTreeMap<usize, LayerExl3> {
        Stage::of(rank)
            .unwrap()
            .layers()
            .map(|i| (i, LayerExl3 { native: 180, held: 204, tr_words: 130_000_000 }))
            .collect()
    };
    let family = DeepSeek::with_exl3(&source, specs_for).unwrap();
    let fit = family
        .fit(32_290u64 << 20, &Wishes { longest: Some(Pos(4096)), chats: Some(4), ..Wishes::default() })
        .unwrap();
    let policy = fit.batching;
    assert_eq!(policy.copy_write_rows(), Rows(8));
    assert!(!policy.guesses_on());
    assert_eq!(policy.multi_write_rows(), 8);

    let mut d = Desk::new(policy, Settings { slots: 4, longest: Pos(4096), company_us: 0 });
    let prompt: Vec<Word> = (100..260).map(Word).collect();
    // Answer copies prompt[10..110], breaks off for 12 fresh words, then copies prompt[120..155].
    let mut answer: Vec<Word> = Vec::new();
    answer.extend_from_slice(&prompt[10..110]);
    answer.extend((5000..5012).map(Word));
    answer.extend_from_slice(&prompt[120..155]);

    d.arrive(
        Ask {
            question: Question {
                more: None,
                prompt: prompt.into(),
                most: Rows(answer.len() as u32),
                ends: Default::default(),
                draw: Draw::Greedy,
            },
            alone: false,
            every_row: false,
        },
        Time(0),
    )
    .unwrap();

    let mut in_flight: std::collections::VecDeque<Order> = std::collections::VecDeque::new();
    let mut delivered: Vec<Word> = Vec::new();
    let mut eight_row_rounds = 0usize;
    let mut saw_one_ahead_eight = false;

    while !d.is_idle() {
        while let Some(Command::Pass(order)) = d.next_pipeline(Time(0)) {
            d.tidy();
            match &order {
                Order::Guess { .. } => panic!("8-card EXL3 must never issue Order::Guess"),
                Order::Write { rounds, .. } => {
                    assert_eq!(rounds.len(), 1, "8-card EXL3 must stay single-chat");
                    if rounds[0].rows == Rows(8) {
                        eight_row_rounds += 1;
                    }
                }
                _ => {}
            }
            in_flight.push_back(order);
            if in_flight.iter().filter(|o| matches!(o, Order::Write { rounds, .. } if rounds[0].rows == Rows(8))).count() >= 2 {
                saw_one_ahead_eight = true;
            }
        }
        let order = in_flight.pop_front().expect("desk not idle must have flight");
        let replies = match &order {
            Order::Read { .. } if order.answers().is_empty() => vec![],
            Order::Read { .. } => {
                let first = answer[0];
                let d0 = Drafts { words: vec![Word(9999); 5], chances: vec![], parents: vec![] };
                vec![Said { logs: None, words: vec![first], drafts: d0 }]
            }
            Order::Write { rounds, .. } => {
                let r = &rounds[0];
                let at = (r.from.0 as usize).saturating_sub(160);
                // Void pipelined rounds may lie beyond `delivered.len()`; produce valid target words.
                let words = if at < delivered.len() && at < answer.len() && r.words[0] == answer[at] {
                    let take = 1 + r.words[1..].iter().zip(&answer[at + 1..]).take_while(|(a, b)| a == b).count();
                    let end = (at + 1 + take).min(answer.len());
                    answer[at + 1..end].to_vec()
                } else {
                    vec![Word(8888)]
                };
                let drafts = Drafts { words: vec![Word(9999); 5], chances: vec![], parents: vec![] };
                vec![Said { logs: None, words, drafts }]
            }
            other => panic!("unexpected order {other:?}"),
        };
        for got in d.done(order.piece(), replies) {
            delivered.extend(got.words);
        }
    }
    assert_eq!(delivered, answer);
    assert!(eight_row_rounds >= 10, "expected >=10 eight-row copy rounds, got {eight_row_rounds}");
    assert!(saw_one_ahead_eight, "expected pipelined OneAhead 8-row copy rounds on 2 boards");
}
