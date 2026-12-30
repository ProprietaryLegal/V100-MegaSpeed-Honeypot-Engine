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
    n.next_multiple_of(2 << 20)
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
        // Four mapped Y-P lanes. X-Y has four device lanes. Every lane has two host receipts.
        let banks = 4 * (64u64 + 4092 * (20484 + 89 + 2048)).next_multiple_of(256);
        let pinned = 4 * banks + (cards as u64 - 4) * 2 * 64;
        for (rank, part) in fit.parts.iter().enumerate() {
            let rails: Vec<_> = part
                .plan()
                .kept
                .iter()
                .filter(|s| s.bytes == 64 + 4092 * 22621)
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
        assert_eq!(
            high, pinned,
            "reserve only the links crossing real board edges"
        );
        assert_eq!(family.host_bytes(), pinned);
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
        let mut d: Desk<Policy> = Desk::new(fit.batching, fit.settings);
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
        let mut desk = Desk::new(Policy::new(cards).unwrap(), fit.settings);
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
        // Layers 0 and 1 have turns of their own.
        assert_eq!(count(&round, "attention_latent_clock"), if rank < 4 { 2 } else { 1 }, "rank {rank}");
        // Two a layer; one where a board begins and one behind the Engram before layer 1.
        assert_eq!(count(&round, "links_six_settle"), 2 * layers + 1 + usize::from(rank < 4), "rank {rank}");
        let guesses = if rank < 8 { 0 } else { 3 };
        for name in ["draft_spark_open", "draft_spark_up", "draft_spark_down"] {
            assert_eq!(count(&round, name), guesses, "{name} on rank {rank}");
        }
        let head = usize::from(rank >= 8);
        for (name, times) in [("draft_spark_scan", 2 * head), ("draft_spark_sift", head), ("draft_spark_logits", 0)] {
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
        assert_eq!(count(&early, "attention_latent_append"), [2, 2, 0][b]);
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
