// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "registered")]

use desk::{Ask, Desk, Draw, Model, Pos, Question, Record, Rows, Start, Time, Word};
use model::{Family, Letter, Part, Step, Wishes};
use pack::{Head, Pack};
use qwen4::{End, Policy, Qwen4};
use std::path::PathBuf;

fn real() -> Head {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").expect("the folder tp1 of crates/qwen4/README.md"));
    Pack::open(root.join("rank0.hpk")).unwrap().head().clone()
}

fn fixed_words(name: &str, key: &str) -> Vec<Word> {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let raw = std::fs::read(root.parent().unwrap().join("hf-cases").join(name)).unwrap();
    json::parse(&raw)
        .unwrap()
        .at("")
        .field(key)
        .unwrap()
        .list()
        .unwrap()
        .into_iter()
        .map(|v| Word(v.whole().unwrap()))
        .collect()
}

#[test]
fn copied_chains_respect_the_requested_limit() {
    let prompt = fixed_words("words.json", "prompt");
    let output = fixed_words("expected.json", "ids");
    let family = Qwen4::read(&[&real()]).unwrap();
    for limit in [0, 3, 7] {
        let fit = family.fit(32 << 30, &Wishes { drafts: Some(Rows(limit)), ..Default::default() }).unwrap();
        let mut desk = Desk::new(Policy(fit.batching), fit.settings);
        let question =
            Question { more: None, prompt: prompt.clone().into(), most: Rows(32), ends: vec![Word(248046)].into(), draw: Draw::Greedy };
        desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        let mut at = 0;
        let mut widest = 0;
        while at < output.len() {
            let order = desk.next(Time(at as u64)).unwrap();
            let count = match &order {
                desk::Order::Read { .. } => order.answers().len(),
                desk::Order::Write { rounds, .. } => {
                    let chain = &rounds[0].words;
                    assert_eq!(chain.as_slice(), &output[at - 1..at - 1 + chain.len()]);
                    widest = widest.max(chain.len() - 1);
                    chain.len()
                }
                _ => unreachable!(),
            };
            let bytes: Vec<_> = output[at..at + count].iter().flat_map(|id| id.0.to_le_bytes()).collect();
            let said = fit.parts[0].said(&order, &bytes).unwrap();
            for got in desk.done(order.piece(), said) {
                at += got.words.len();
            }
        }
        assert_eq!(widest, limit as usize);
    }
}

#[test]
fn fork_a_writers_prompt_and_resume_a_shorter_snapshot() {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let ids = |file: &str, key: &str| {
        let bytes = std::fs::read(root.parent().unwrap().join("hf-cases").join(file)).unwrap();
        json::parse(&bytes).unwrap().at("").field(key).unwrap().list().unwrap().into_iter()
            .map(|id| Word(id.whole().unwrap())).collect::<Vec<_>>()
    };
    let prompt = ids("words.json", "prompt");
    let answer = ids("expected.json", "ids");
    let family = Qwen4::read(&[&real()]).unwrap();
    for active in [true, false] {
        let fit = family.fit(32 << 30, &Wishes { chats: Some(2), drafts: Some(Rows(0)), ..Default::default() }).unwrap();
        let mut desk = Desk::new(Policy(fit.batching), fit.settings);
        let ask = |words: Vec<Word>| Ask {
            question: Question { more: None, prompt: words.into(), most: Rows(32), ends: vec![Word(248046)].into(), draw: Draw::Greedy },
            alone: false, every_row: false,
        };
        let first = desk.arrive(ask(prompt.clone()), Time(0)).unwrap();
        for (i, id) in answer.iter().take(12).enumerate() {
            let order = desk.next(Time(i as u64)).unwrap();
            let said = fit.parts[0].said(&order, &id.0.to_le_bytes()).unwrap();
            desk.done(order.piece(), said);
        }
        if !active { assert!(desk.leave(first)); }
        let mut branch = prompt.clone();
        branch.extend_from_slice(&answer[..6]);
        branch.extend_from_slice(&prompt[..3]);
        desk.arrive(ask(branch), Time(13)).unwrap();
        let order = desk.next(Time(14)).unwrap();
        let desk::Order::Read { chunks, .. } = order else { panic!("missing branch") };
        let desk::Chunk::Read(p) = &chunks[0] else { unreachable!() };
        assert_eq!(p.from, Pos::of(prompt.len()), "active {active} start {:?} pages {:?} slot {:?}", p.start, p.pages.common.read_only, p.slot);
        assert_eq!(p.slot.0, u8::from(active));
        assert!(p.pages.common.read_only > p.from);
    }
}

#[test]
fn four_rank_budget_and_bad_rank_order() {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let full = root.parent().unwrap().join("tp4");
    let packs: Vec<_> = (0..4).map(|i| Pack::open(full.join(format!("rank{i}.hpk"))).unwrap()).collect();
    let mut heads: Vec<_> = packs.iter().map(Pack::head).collect();
    let family = Qwen4::read(&heads).unwrap();
    heads.swap(1, 2);
    assert!(Qwen4::read(&heads).is_err());
    let room = 16144 << 20;
    // The full TP4 pack leaves 6,741,294,592 bytes for one-KV-head pages: of a chat's thirty state layers (536,576 bytes each on a card)
    // one output and not eight, and the head a second time in codes of six bits, 95,974,656 bytes with their steps and letters.
    // A page holds 16 tokens and costs 178,048 bytes at pass 256.
    let one = Wishes { pass: Some(Rows(256)), ..Default::default() };
    let maximum = family.fit(room, &one).unwrap();
    assert_eq!(maximum.settings.longest, Pos(37_862 * 16));
    assert_eq!(maximum.batching.common, 37_862);
    assert!(family.fit(room, &Wishes { longest: Some(Pos(37_862 * 16 + 1)), ..one }).is_err());
    let fit = family.fit(room, &Wishes { chats: Some(4), pass: Some(Rows(256)), longest: Some(Pos(65536)), ..Default::default() }).unwrap();
    assert_eq!(fit.parts.len(), 4);
    for part in fit.parts {
        assert!(part.plan().here + (384 << 20) <= room);
        let shape = part.recorded().into_iter().find(|b| b.0[0].end == End::Verify && b.rows() == 8).unwrap();
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();
        let mut heads = 0;
        let mut whole = (0, 0, 0);
        let mut first = vec![];
        for step in steps {
            match step {
                Step::Run(model::Launch::HeadQwenSift(d)) => {
                    assert_eq!((d.rows, d.columns), (8, (248077 - d.rank * 62080).min(62080)));
                    heads += 1;
                }
                Step::Run(model::Launch::ExpertsSkinny(_) | model::Launch::ExpertsQwenSend(_) | model::Launch::StateQwenLexical(_) | model::Launch::StateMix(_)) => {
                    panic!("the first layer goes by letters as all others do")
                }
                Step::Run(model::Launch::HeadGreedyHalf(_) | model::Launch::LinksQwenBest(_)) => {
                    panic!("one launch finds the words of all cards")
                }
                Step::Run(model::Launch::StateQwenFeatures(d)) => {
                    assert_eq!((d.rows, first.len()), (8, 0), "the features hang on nothing");
                    first.push("features");
                }
                Step::Run(model::Launch::StateQwenMixer(d)) => {
                    assert_eq!((d.rows, d.incoming, whole), (8, 0, (0, 0, 0)), "the first mixer of all");
                    first.push("mixer");
                }
                Step::Run(model::Launch::StateQwenLexed(d)) => {
                    assert_eq!((d.rows, whole), (8, (1, 0, 1)), "the n-gram update comes behind the first layer");
                    first.push("update");
                }
                Step::Run(model::Launch::StateQwenDelta(_)) => whole.0 += 1,
                Step::Run(model::Launch::AttentionQwenHeads(_)) => whole.1 += 1,
                Step::Run(model::Launch::ExpertsQwenMoe(d)) => {
                    // The first layer's sums go to the n-gram update, all others' into the mixer behind them; the last one of all needs no gain.
                    assert_eq!([d.mix_norm, d.mix_down, d.mix_up].map(|m| m.is_some()), [whole.2 > 0; 3]);
                    assert_eq!(d.mix_block.is_some(), (1..39).contains(&whole.2));
                    whole.2 += 1;
                }
                _ => {}
            }
        }
        assert_eq!((heads, first), (1, vec!["features", "mixer", "update"]));
        assert_eq!(whole, (30, 10, 40), "a launch for each state layer, each attention layer and each layer's experts");
    }
}

#[test]
fn eight_disjoint_writer_states() {
    let family = Qwen4::read(&[&real()]).unwrap();
    let wishes = Wishes { chats: Some(8), pass: Some(Rows(256)), longest: Some(Pos(8192)), ..Default::default() };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    assert!(family.fit(32 << 30, &Wishes { chats: Some(9), ..wishes }).is_err());
    assert_eq!(fit.settings.slots, 8);
    let part = &fit.parts[0];
    let batch = part.others().into_iter().find(|b| b.0.len() == 8).unwrap();
    let steps = part.steps(&batch);
    part.plan().audit(&steps).unwrap();
    let mut counts = [0usize; 6];
    let mut heads = Vec::new();
    for step in &steps {
        match step {
            Step::Run(model::Launch::StateQwenFeaturesOne(d)) => {
                assert_eq!(d.rows, 8);
                counts[0] += 1;
            }
            Step::Run(model::Launch::StateQwenMixerOne(d)) => {
                assert_eq!((d.rows, d.incoming), (8, 0));
                counts[1] += 1;
            }
            Step::Run(model::Launch::StateQwenDeltaOne(d)) => {
                assert_eq!((d.rows, d.slots, d.which, d.counts), (8, 8, [0, 1, 2, 3, 4, 5, 6, 7], [1; 8]));
                counts[2] += 1;
            }
            Step::Run(model::Launch::AttentionQwenHeadsOne(d)) => {
                assert_eq!((d.rows, d.slots, d.which, d.counts), (8, 8, [0, 1, 2, 3, 4, 5, 6, 7], [1; 8]));
                counts[3] += 1;
            }
            Step::Run(model::Launch::StateQwenLexedOne(d)) => {
                assert_eq!((d.rows, d.slots, d.which, d.counts), (8, 8, [0, 1, 2, 3, 4, 5, 6, 7], [1; 8]));
                counts[4] += 1;
            }
            Step::Run(model::Launch::ExpertsQwenMoeOne(d)) => {
                assert_eq!(d.rows, 8);
                counts[5] += 1;
            }
            Step::Run(model::Launch::HeadQwenSiftOne(d)) => {
                assert_eq!((d.rows, d.columns), (8, 248077));
                heads.push(d);
            }
            Step::Run(
                model::Launch::StateDelta(_)
                | model::Launch::AttentionIndexed(_)
                | model::Launch::StateLexical(_)
                | model::Launch::ExpertsSkinny(_)
                | model::Launch::HeadGreedyHalf(_),
            ) => panic!("a written round on one card uses the joined one-card doors"),
            _ => {}
        }
    }
    assert_eq!(counts, [1, 1, 30, 10, 1, 40]);
    assert_eq!(heads.len(), 1);
    let answer = part.plan().answer;
    let reply = (answer.bytes - 16) / 8;
    let replies: Vec<_> = steps.iter().filter_map(|step| match step {
        Step::Copy { to, from } if to.meets(answer) => Some((*to, *from)),
        _ => None,
    }).collect();
    assert_eq!(replies.len(), 8);
    for (i, &(to, from)) in replies.iter().enumerate() {
        assert_eq!(from, heads[0].best.part(i as u64 * 4, 4));
        assert_eq!(to, answer.part(i as u64 * reply, 4));
    }
}

#[test]
fn score_doors_before_draw() {
    let fit = Qwen4::read(&[&real()]).unwrap().fit(32 << 30, &Wishes::default()).unwrap();
    let part = &fit.parts[0];
    for shape in part.others() {
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();
        let names: Vec<_> = steps
            .iter()
            .filter_map(|s| match s {
                Step::Run(d) => Some(d.name()),
                _ => None,
            })
            .collect();
        if names.ends_with(&["draw_adjust", "draw_mask", "draw_tiles", "draw_choose", "draw_logprobs"]) {
            let mut bytes = vec![0; part.plan().letter as usize];
            part.blank(&shape, &mut Letter::new(&mut bytes));
            return;
        }
    }
    panic!("no scored draw");
}

#[test]
fn shapes_fit_and_bad_planes_fail() {
    let mut head = real();
    let family = Qwen4::read(&[&head]).unwrap();
    assert!(family.fit(23_771_217_920, &Wishes::default()).is_err());
    let fit = family.fit(32 << 30, &Wishes { pass: Some(Rows(8)), ..Wishes::default() }).unwrap();
    // Taping Delta states spares 450,723,840 B/chat, minus 383,467,776 B (6-bit sift) and 43,167,104 B (One workspace):
    // net +24,089,216 B (+71 pages, +1,136 tokens) MORE room than before (445,360 -> 446,496).
    assert_eq!(fit.batching.common * 16, 446496);
    let part = &fit.parts[0];
    assert!(part.plan().here < 32 << 30);
    let mut buf = vec![0; part.plan().letter as usize];
    let mut lengths = [false; 8];
    for shape in part.recorded() {
        part.blank(&shape, &mut Letter::new(&mut buf));
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();
        let launches: Vec<_> = steps
            .iter()
            .filter_map(|s| match s {
                Step::Run(d) => Some(d.name()),
                Step::Copy { .. } => None,
            })
            .collect();
        // An unfinished prompt stops after the last layer's cache is written.
        let final_read = usize::from(!matches!(shape.0[0].end, End::Prompt { last: false, .. }));
        let saves = usize::from(matches!(shape.0[0].end, End::Prompt { save: true, .. }));
        if shape.0[0].end == End::Verify {
            assert_eq!(steps.len() - launches.len(), 0);
            for (name, expected) in [
                ("state_expand", 1),
                ("state_qwen_features_one", 1),
                ("state_qwen_mixer_one", 1),
                ("state_qwen_delta_one", 30),
                ("attention_qwen_heads_one", 10),
                ("state_qwen_lexed_one", 1),
                ("experts_qwen_moe_one", 40),
                ("head_qwen_sift_one", 1),
                ("state_delta", 0),
                ("attention_indexed", 0),
                ("state_lexical", 0),
                ("experts_skinny", 0),
                ("head_greedy_half", 0),
            ] {
                assert_eq!(launches.iter().filter(|s| **s == name).count(), expected, "{shape:?} {name}");
            }
        } else {
            // Short prompts (1..=8 rows) go through the joined one-card round; saved prompts settle
            // their outgoing tape (1 extra 4-byte pending copy + settle_one) before copying snapshots.
            assert_eq!(steps.len() - launches.len(), saves * (1 + 30 * 2 + 10 + 1));
            for (name, expected) in [
                ("state_expand", 1),
                ("state_qwen_features_one", 1),
                ("state_qwen_mixer_one", 1),
                ("state_qwen_delta_one", 30),
                ("attention_qwen_heads_one", 10),
                ("state_qwen_lexed_one", 1),
                ("experts_qwen_moe_one", 39 + final_read),
                ("state_qwen_settle_one", saves),
                ("head_qwen_sift_one", final_read),
                ("head_greedy_half", 0),
                ("state_delta", 0),
                ("attention_indexed", 0),
                ("experts_skinny", 0),
            ] {
                assert_eq!(launches.iter().filter(|s| **s == name).count(), expected, "{shape:?} {name}");
            }
        }
        lengths[shape.rows() - 1] = true;
    }
    assert!(lengths.iter().all(|&seen| seen));
    head.sizes.set("indexer_budget", 2047);
    assert!(Qwen4::read(&[&head]).is_err());
    head.sizes.set("indexer_budget", 2048);
    for key in ["model_type", "mamba_ssm_dtype"] {
        let mut damaged = head.clone();
        damaged.sizes.set(key, "incompatible");
        assert!(Qwen4::read(&[&damaged]).is_err(), "accepted incompatible {key}");
    }
    head.tensors.iter_mut().find(|t| t.name == "layers.39.mlp.experts.255.down_proj.weight").unwrap().offset += 256;
    assert!(Qwen4::read(&[&head]).and_then(|f| f.fit(32 << 30, &Wishes::default())).is_err());
}

#[test]
fn an_immediate_repeat_replays_the_saved_final_row() {
    let prompt = fixed_words("words.json", "prompt");
    let first = fixed_words("expected.json", "ids")[0];
    let family = Qwen4::read(&[&real()]).unwrap();
    let fit = family.fit(32 << 30, &Wishes { pass: Some(Rows(64)), drafts: Some(Rows(0)), ..Default::default() }).unwrap();
    let mut desk = Desk::new(Policy(fit.batching), fit.settings);
    let ask = Ask {
        question: Question { more: None, prompt: prompt.clone().into(), most: Rows(1), ends: vec![Word(248046)].into(), draw: Draw::Greedy },
        alone: false, every_row: false,
    };
    let last = Pos::of(prompt.len() - 1);
    assert!(last > Pos::ZERO);
    for start in [Pos::ZERO, last, last] {
        let chat = desk.arrive(ask.clone(), Time(0)).unwrap();
        let mut at = start;
        while at < Pos::of(prompt.len()) {
            let order = desk.next(Time(0)).unwrap();
            let desk::Order::Read { chunks, .. } = &order else { panic!("expected read") };
            let desk::Chunk::Read(p) = &chunks[0] else { panic!("expected text") };
            assert_eq!(p.chat, chat);
            assert_eq!(p.from, at);
            if at == start && at > Pos::ZERO {
                assert_eq!(p.start, Some(Start::Slot { at, from_copy: true }));
                assert!(p.pages.common.read_only >= Pos::of(prompt.len()));
            }
            at = at.plus(p.rows);
            let bytes = if p.last.is_some() { first.0.to_le_bytes().to_vec() } else { Vec::new() };
            let said = fit.parts[0].said(&order, &bytes).unwrap();
            desk.done(order.piece(), said);
        }
    }
}

#[test]
fn the_desk_never_resumes_from_bare_pages() {
    let family = Qwen4::read(&[&real()]).unwrap();
    let fit = family.fit(32 << 30, &Wishes::default()).unwrap();
    let policy = Policy(fit.batching);
    assert!(policy.needs_slot());
    let prompt = [Word(248045), Word(8678), Word(198)];
    let record = Record { prompt: prompt.into(), pictures: Default::default(), answer: vec![Word(248046)], done: Pos(3) };
    let next = [prompt.as_slice(), &[Word(198)]].concat();
    let mut state = policy.unused();
    policy.begin(&mut state, Start::Empty, None);
    policy.ordered(&mut state, Pos(3), &record.prompt);
    assert_eq!(policy.pick_up(&state, Some(&record), &next), Some(Start::Slot { at: Pos(3), from_copy: true }));
    assert_eq!(policy.pick_up(&state, Some(&record), &prompt), Some(Start::Slot { at: Pos(2), from_copy: true }));
    policy.begin(&mut state, Start::Empty, None);
    policy.ordered(&mut state, Pos(2), &record.prompt);
    policy.ordered(&mut state, Pos(3), &record.prompt);
    assert_eq!(policy.pick_up(&state, Some(&record), &prompt), Some(Start::Slot { at: Pos(2), from_copy: true }));
    let mut changed = prompt;
    changed.swap(0, 1);
    assert_eq!(policy.pick_up(&state, Some(&record), &changed), None);
    // A write can run before cancellation, even if none of its rows were kept: the saved snapshot at end survives.
    policy.ordered(&mut state, Pos(4), &record.prompt);
    assert_eq!(policy.pick_up(&state, Some(&record), &prompt), Some(Start::Slot { at: Pos(2), from_copy: true }));
    assert_eq!(policy.pick_up(&state, Some(&record), &next), Some(Start::Slot { at: Pos(3), from_copy: true }));
    let mut desk = Desk::new(policy, fit.settings);
    let ask = Ask {
        question: Question { more: None, prompt: prompt.into(), most: Rows(2), ends: vec![Word(248046)].into(), draw: Draw::Greedy },
        alone: false,
        every_row: false,
    };
    let chat = desk.arrive(ask, Time(0)).unwrap();
    let order = desk.next(Time(0)).unwrap();
    assert_eq!(order.answers(), [chat]);
    assert!(fit.parts[0].said(&order, &(-1i32).to_le_bytes()).is_err());
    assert!(fit.parts[0].said(&order, &248320i32.to_le_bytes()).is_err());
}

#[test]
fn full_prompt_pass_keeps_only_one_boundary() {
    let family = Qwen4::read(&[&real()]).unwrap();
    let fit = family.fit(34_089_730_048, &Wishes { longest: Some(Pos(65536)), pass: Some(Rows(4096)), ..Wishes::default() }).unwrap();
    assert_eq!(fit.batching.read.last().unwrap().rows, Rows(4096));
    let part = &fit.parts[0];
    let shape = part.others().into_iter().find(|s| s.rows() == 4096).unwrap();
    let steps = part.steps(&shape);
    part.plan().audit(&steps).unwrap();
    let mut total = [0; 4];
    for step in steps {
        if let Step::Run(d) = step {
            match d.name() {
                "state_qwen_block_delta_one" => {
                    let (_, _, matrices) = d.touches().into_iter().find(|(_, name, _)| *name == "matrices").unwrap();
                    assert_eq!(matrices.bytes, 32 * 128 * 128 * 4);
                    total[0] += 1;
                }
                "experts_qwen_rows_one" => total[1] += 1,
                "experts_qwen_shared_one" => total[2] += 1,
                "attention_qwen_long_index_one" => total[3] += 1,
                "state_delta" | "experts_skinny" | "experts_shared" | "attention_indexed" => {
                    panic!("4096-row pass fell back to {}", d.name());
                }
                _ => (),
            }
        }
    }
    assert_eq!(total, [30, 40, 40, 10]);
    assert!(family.fit(34_089_730_048, &Wishes { pass: Some(Rows(4097)), ..Wishes::default() }).is_err());
}

#[test]
fn silent_pass_stops_after_last_cache() {
    use model::Launch;
    use qwen4::{Batch, Shape};

    let family = Qwen4::read(&[&real()]).unwrap();
    let fit = family
        .fit(34_089_730_048, &Wishes { chats: Some(2), longest: Some(Pos(65536)), pass: Some(Rows(4096)), ..Wishes::default() })
        .unwrap();
    let part = &fit.parts[0];
    for rows in [9usize, 64, 4096] {
        for save in [false, true] {
            let silent = part.steps(&Batch(vec![Shape::new(rows, End::Prompt { last: false, save })]));
            let asking = part.steps(&Batch(vec![Shape::new(rows, End::Prompt { last: true, save })]));
            part.plan().audit(&silent).unwrap();
            let last_cache = asking
                .iter()
                .rposition(|s| matches!(s, Step::Run(d) if d.name() == "attention_qwen_long_index_one"))
                .expect("last layer indexed cache");
            let saves = usize::from(save) * (30 * 2 + 10 + 1);
            assert_eq!(silent.len(), last_cache + 1 + saves, "rows={rows} save={save}");
            assert_eq!(silent[..last_cache], asking[..last_cache], "prefix before last cache must match");
            let Step::Run(Launch::AttentionQwenLongIndexOne(s)) = silent[last_cache] else { unreachable!() };
            let Step::Run(Launch::AttentionQwenLongIndexOne(a)) = asking[last_cache] else { unreachable!() };
            assert!(s.output.is_none(), "silent pass last layer must run cache-only");
            assert!(a.output.is_some());
            assert_eq!(s.keys, a.keys);
            assert_eq!(s.values, a.values);
            assert_eq!(s.index, a.index);
            assert_eq!(s.history, a.history);
            assert_eq!(silent[last_cache + 1..], asking[asking.len() - saves..], "saved boundaries must match");
        }
    }
    let mut second = Shape::new(64, End::Prompt { last: false, save: true });
    second.slot = 1;
    let both_silent = part.steps(&Batch(vec![Shape::new(64, End::Prompt { last: false, save: true }), second]));
    part.plan().audit(&both_silent).unwrap();
    assert_eq!(both_silent.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "experts_qwen_rows_one")).count(), 39);
    let one_asking = part.steps(&Batch(vec![Shape::new(64, End::Prompt { last: true, save: true }), second]));
    part.plan().audit(&one_asking).unwrap();
    assert_eq!(one_asking.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "experts_qwen_rows_one")).count(), 40);
}

#[test]
fn one_card_pass_plan_all_sizes_multi_chat_and_verify_invariance() {
    use qwen4::{Batch, Shape};

    let head = real();
    let family = Qwen4::read(&[&head]).unwrap();
    // Room for chats at pass=8 and pass=4096 (expanded by qwen-twelve 12-bit weights; 0 extra bytes from pass doors).
    let fit8 = family.fit(32 << 30, &Wishes { pass: Some(Rows(8)), ..Wishes::default() }).unwrap();
    assert_eq!((fit8.batching.common * 16, fit8.parts[0].plan().here), (485520, 33_859_890_944));
    let fit4096 = family.fit(32 << 30, &Wishes { pass: Some(Rows(4096)), ..Wishes::default() }).unwrap();
    assert_eq!((fit4096.batching.common * 16, fit4096.parts[0].plan().here), (375536, 33_845_301_760));
    let fit = family.fit(32 << 30, &Wishes { chats: Some(3), pass: Some(Rows(4096)), longest: Some(Pos(32768)), ..Wishes::default() }).unwrap();
    let part = &fit.parts[0];
    let mut buf = vec![0; part.plan().letter as usize];
    for rows in [9usize, 10, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256, 512, 640, 1024, 2048, 4095, 4096] {
        for end in [
            End::Prompt { last: false, save: false },
            End::Prompt { last: false, save: true },
            End::Prompt { last: true, save: false },
            End::Prompt { last: true, save: true },
        ] {
            let batch = Batch(vec![Shape::new(rows, end)]);
            part.blank(&batch, &mut Letter::new(&mut buf));
            let steps = part.steps(&batch);
            part.plan().audit(&steps).unwrap();
            let count = |name: &str| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();
            let full = usize::from(matches!(end, End::Prompt { last: true, .. }));
            let (want_block, want_old_delta) = if rows >= 64 { (30, 0) } else { (0, 30) };
            let (want_new_exp, want_old_exp) = if rows >= 64 { (39 + full, 0) } else { (0, 39 + full) };
            assert_eq!(count("state_qwen_block_delta_one"), want_block, "rows={rows} {end:?}");
            assert_eq!(count("state_delta"), want_old_delta, "rows={rows} {end:?}");
            assert_eq!(count("attention_qwen_long_index_one"), 10, "rows={rows} {end:?}");
            assert_eq!(count("experts_qwen_rows_one"), want_new_exp, "rows={rows} {end:?}");
            assert_eq!(count("experts_qwen_shared_one"), want_new_exp, "rows={rows} {end:?}");
            assert_eq!(count("experts_skinny"), want_old_exp, "rows={rows} {end:?}");
            assert_eq!(count("experts_shared"), want_old_exp, "rows={rows} {end:?}");
            assert_eq!(count("attention_indexed"), 0);
        }
    }
    // Multi-chat pass mixing short (<=8), medium (9..64), and long (>=64) chats, plus three long chats totaling 4096.
    let mut b1 = Shape::new(32, End::Prompt { last: false, save: true });
    b1.slot = 1;
    let mut b2 = Shape::new(5, End::Prompt { last: true, save: true });
    b2.slot = 2;
    let mixed = Batch(vec![Shape::new(64, End::Prompt { last: false, save: true }), b1, b2]);
    let steps = part.steps(&mixed);
    part.plan().audit(&steps).unwrap();
    let count = |name: &str| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();
    assert_eq!((count("state_qwen_block_delta_one"), count("state_delta")), (30, 60));
    assert_eq!((count("attention_qwen_long_index_one"), count("attention_indexed")), (20, 10));
    assert_eq!((count("experts_qwen_rows_one"), count("experts_qwen_shared_one")), (40, 40));

    let mut c1 = Shape::new(1500, End::Prompt { last: false, save: false });
    c1.slot = 1;
    let mut c2 = Shape::new(1096, End::Prompt { last: true, save: true });
    c2.slot = 2;
    let three = Batch(vec![Shape::new(1500, End::Prompt { last: false, save: true }), c1, c2]);
    let steps3 = part.steps(&three);
    part.plan().audit(&steps3).unwrap();
    assert_eq!(steps3.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "state_qwen_block_delta_one")).count(), 90);
    assert_eq!(steps3.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "attention_qwen_long_index_one")).count(), 30);
    assert_eq!(steps3.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "experts_qwen_rows_one")).count(), 40);

    // Multi-chat Verify (>8 total rows) stays on joined/wide one-card write doors, never pass doors.
    let mut v1 = Shape::new(8, End::Verify);
    v1.slot = 1;
    let verify = Batch(vec![Shape::new(8, End::Verify), v1]);
    let vsteps = part.steps(&verify);
    part.plan().audit(&vsteps).unwrap();
    assert_eq!(vsteps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "state_qwen_block_delta_one")).count(), 0);
    assert_eq!(vsteps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "attention_qwen_long_index_one")).count(), 0);
    assert_eq!(vsteps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "state_qwen_delta_one")).count(), 30);
    assert_eq!(vsteps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "attention_qwen_heads_one")).count(), 10);
    assert_eq!(vsteps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "experts_qwen_wide_one")).count(), 40);
    assert_eq!(vsteps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "experts_qwen_rows_one")).count(), 0);
    assert_eq!(vsteps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "experts_qwen_shared_one")).count(), 0);
    assert!(vsteps.iter().any(|s| matches!(s, Step::Run(d) if d.name().contains("twelve_one") || d.name() == "experts_qwen_wide_one")));
}

#[test]
fn one_card_fault_status_fails_immediately() {
    let family = Qwen4::read(&[&real()]).unwrap();
    let fit = family.fit(32 << 30, &Wishes::default()).unwrap();
    let part = &fit.parts[0];
    let mut desk = Desk::new(Policy(fit.batching), fit.settings);
    let ask = Ask {
        question: Question {
            more: None,
            prompt: vec![Word(248045), Word(8678), Word(198)].into(),
            most: Rows(2),
            ends: vec![Word(248046)].into(),
            draw: Draw::Greedy,
        },
        alone: false,
        every_row: false,
    };
    desk.arrive(ask, Time(0)).unwrap();
    let order = desk.next(Time(0)).unwrap();
    let mut answer = vec![0u8; part.plan().answer.bytes as usize];
    answer[0..4].copy_from_slice(&198u32.to_le_bytes());
    assert!(part.said(&order, &answer).is_ok());
    let len = answer.len();
    answer[len - 16..len - 12].copy_from_slice(&1u32.to_le_bytes());
    let err = part.said(&order, &answer).unwrap_err();
    assert!(err.contains("fault"), "expected fault error, got: {err}");
}

#[test]
fn four_card_plan_stays_byte_for_byte_unchanged() {
    // Synthesize a 4-rank Head set directly from tp1 so this always verifies 4-card invariance.
    let tp1 = real();
    let mut heads = Vec::with_capacity(4);
    for rank in 0..4 {
        let mut h = tp1.clone();
        h.rank = pack::Rank::new(rank, 4).unwrap();
        let (mut off, mut prev_end) = (0usize, 0usize);
        for t in &mut h.tensors {
            let gap = t.offset - prev_end;
            prev_end = t.offset + t.bytes;
            let n = t.name.as_str();
            let mut shard = |shape: &mut Vec<usize>, dim: usize| {
                shape[dim] /= 4;
                t.bytes /= 4;
            };
            if n == "lm_head.weight" {
                shard(&mut t.shape, 0);
            } else if n.contains(".mlp.experts.") {
                if n.ends_with(".down_proj.weight") || n.ends_with(".down_proj.weight_scale") {
                    shard(&mut t.shape, 1);
                } else if n.ends_with(".gate_proj.weight")
                    || n.ends_with(".gate_proj.weight_scale")
                    || n.ends_with(".up_proj.weight")
                    || n.ends_with(".up_proj.weight_scale")
                {
                    shard(&mut t.shape, 0);
                }
            }
            off += gap;
            t.offset = off;
            off += t.bytes;
        }
        h.data_bytes = off.next_multiple_of(pack::STEP);
        heads.push(h);
    }
    let refs: Vec<_> = heads.iter().collect();
    let family = Qwen4::read(&refs).unwrap();
    let room = 16144 << 20;
    let one = Wishes { pass: Some(Rows(256)), ..Default::default() };
    let maximum = family.fit(room, &one).unwrap();
    // Exact byte-for-byte page budget of 5480544a (see four_rank_budget_and_bad_rank_order).
    assert_eq!(maximum.settings.longest, Pos(37_862 * 16));
    assert_eq!(maximum.batching.common, 37_862);
    let fit = family.fit(room, &Wishes { chats: Some(4), pass: Some(Rows(256)), longest: Some(Pos(65536)), ..Default::default() }).unwrap();
    for part in &fit.parts {
        for shape in part.recorded() {
            let steps = part.steps(&shape);
            part.plan().audit(&steps).unwrap();
            for step in &steps {
                if let Step::Run(d) = step {
                    assert!(!d.name().ends_with("_one"), "4-card plan unexpectedly emitted one-card door {}", d.name());
                }
            }
        }
    }
}

#[test]
fn one_card_draft_pack_plans_and_binds_cleanly() {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let draft_dir = root.parent().unwrap().join("draft1");
    if !draft_dir.join("rank0.hpk").exists() {
        return;
    }
    let pack = Pack::open(draft_dir.join("rank0.hpk")).unwrap();
    let family = Qwen4::read(&[pack.head()]).unwrap();
    let mut fit = family
        .fit(32 << 30, &Wishes { chats: Some(4), pass: Some(Rows(256)), drafts: Some(Rows(7)), ..Default::default() })
        .unwrap();
    let part = &mut fit.parts[0];
    assert!(part.plan().here < 32 << 30);
    // Verify joined one-card drafter doors in verify rounds and audit every recorded shape.
    let mut saw_drafter = [0usize; 3];
    for shape in part.recorded() {
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();
        if shape.0[0] == qwen4::Shape::new(8, End::Verify) {
            for step in &steps {
                match step {
                    Step::Run(model::Launch::DraftQwenPastOne(_)) => saw_drafter[0] += 1,
                    Step::Run(model::Launch::DraftQwenBlockOne(_)) => saw_drafter[1] += 1,
                    Step::Run(model::Launch::DraftQwenPickOne(_)) => saw_drafter[2] += 1,
                    Step::Run(
                        model::Launch::DraftQwenPast(_)
                        | model::Launch::DraftQwenBlock(_)
                        | model::Launch::DraftQwenPick(_),
                    ) => panic!("one-card drafter emitted 4-card door"),
                    _ => {}
                }
            }
        }
    }
    assert_eq!(saw_drafter, [1, 1, 1], "expected past_one, block_one, pick_one on 1-card draft verify");
    // Exercise bind() on the real 24.5 GB pack (L4_16 overlays, 4-quarter draft pick, 6-bit sift).
    part.bind(&draft_dir).unwrap();
}

#[test]
fn short_prompts_use_joined_rounds_on_one_and_four_cards() {
    // 1-card real pack + synthesized 4-card heads: prompts of 1..=8 rows must go through the joined
    // round (with settle + save_settled only when save=true, and layer-39 MoE skipped when last=false),
    // while prompts of >=9 rows stay on the long prompt path.
    let tp1 = real();
    let fit1 = Qwen4::read(&[&tp1]).unwrap().fit(32 << 30, &Wishes { pass: Some(Rows(16)), ..Default::default() }).unwrap();
    let part1 = &fit1.parts[0];
    for (rows, last, save) in [(1, false, false), (4, false, true), (8, true, false), (8, true, true)] {
        let batch = qwen4::Batch(vec![qwen4::Shape::new(rows, End::Prompt { last, save })]);
        let steps = part1.steps(&batch);
        part1.plan().audit(&steps).unwrap();
        let count = |name: &str| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();
        assert_eq!(count("state_qwen_delta_one"), 30, "1c {rows}r last={last} save={save}");
        assert_eq!(count("attention_qwen_heads_one"), 10, "1c {rows}r last={last} save={save}");
        assert_eq!(count("experts_qwen_moe_one"), 39 + usize::from(last), "1c {rows}r last={last} save={save}");
        assert_eq!(count("state_qwen_settle_one"), usize::from(save), "1c {rows}r last={last} save={save}");
        assert_eq!(count("state_delta"), 0, "1c short prompt must not use unjoined state_delta");
        assert_eq!(count("experts_skinny"), 0, "1c short prompt must not use unjoined experts_skinny");
    }
    // 9-row prompt stays on the unjoined long-prompt path (owned by qwen-pass).
    let long1 = part1.steps(&qwen4::Batch(vec![qwen4::Shape::new(9, End::Prompt { last: true, save: true })]));
    part1.plan().audit(&long1).unwrap();
    assert_eq!(long1.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "state_delta")).count(), 30);

    // 4-card synthesized heads: short prompts use joined 4-card doors with zero new machine code.
    let mut heads = Vec::with_capacity(4);
    for rank in 0..4 {
        let mut h = tp1.clone();
        h.rank = pack::Rank::new(rank, 4).unwrap();
        let (mut off, mut prev_end) = (0usize, 0usize);
        for t in &mut h.tensors {
            let gap = t.offset - prev_end;
            prev_end = t.offset + t.bytes;
            let n = t.name.as_str();
            if n == "lm_head.weight" {
                t.shape[0] /= 4;
                t.bytes /= 4;
            } else if n.contains(".mlp.experts.") {
                if n.ends_with(".down_proj.weight") || n.ends_with(".down_proj.weight_scale") {
                    t.shape[1] /= 4;
                    t.bytes /= 4;
                } else if n.ends_with(".gate_proj.weight")
                    || n.ends_with(".gate_proj.weight_scale")
                    || n.ends_with(".up_proj.weight")
                    || n.ends_with(".up_proj.weight_scale")
                {
                    t.shape[0] /= 4;
                    t.bytes /= 4;
                }
            }
            off += gap;
            t.offset = off;
            off += t.bytes;
        }
        h.data_bytes = off.next_multiple_of(pack::STEP);
        heads.push(h);
    }
    let refs: Vec<_> = heads.iter().collect();
    let fit4 = Qwen4::read(&refs).unwrap().fit(16144 << 20, &Wishes { pass: Some(Rows(16)), ..Default::default() }).unwrap();
    let part4 = &fit4.parts[0];
    for (rows, last, save) in [(1, false, false), (4, false, true), (8, true, false), (8, true, true)] {
        let batch = qwen4::Batch(vec![qwen4::Shape::new(rows, End::Prompt { last, save })]);
        let steps = part4.steps(&batch);
        part4.plan().audit(&steps).unwrap();
        let count = |name: &str| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();
        assert_eq!(count("state_qwen_delta"), 30, "4c {rows}r last={last} save={save}");
        assert_eq!(count("attention_qwen_heads"), 10, "4c {rows}r last={last} save={save}");
        assert_eq!(count("experts_qwen_moe"), 39 + usize::from(last), "4c {rows}r last={last} save={save}");
        assert_eq!(count("state_qwen_settle"), usize::from(save), "4c {rows}r last={last} save={save}");
        assert_eq!(count("state_delta_part"), 0, "4c short prompt must not use unjoined state_delta_part");
    }
    let long4 = part4.steps(&qwen4::Batch(vec![qwen4::Shape::new(9, End::Prompt { last: true, save: true })]));
    part4.plan().audit(&long4).unwrap();
    assert_eq!(long4.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == "state_delta_part")).count(), 30);
}

#[test]
fn prexon_v15_plans_for_one_and_four_cards() {
    use pack::qwen4::draft::{PREXON, planes_of};
    use qwen4::{Batch, Drafter, Shape};

    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let prexon_cfg = root.parent().unwrap().join("prexon-v15/config.json");
    if !prexon_cfg.exists() {
        return;
    }
    let cfg_val = json::parse(&std::fs::read(&prexon_cfg).unwrap()).unwrap();
    let json::Value::Object(drafter_obj) = cfg_val else { panic!("expected object config") };

    let append_drafter = |head: &mut Head| {
        let cards = head.rank.count();
        head.drafter = Some(drafter_obj.clone());
        let mut off = head.tensors.last().map_or(0, |t| t.offset + t.bytes);
        planes_of(PREXON, |name, dims, split| {
            let mut shape = dims.to_vec();
            if split {
                shape[0] /= cards;
            }
            let elems: usize = shape.iter().product();
            let bytes = elems * 2;
            off = off.next_multiple_of(pack::ALIGN);
            head.tensors.push(pack::Weight {
                name: format!("dflash2.{name}"),
                layout: pack::Layout::Fp16,
                shape,
                offset: off,
                bytes,
            });
            off += bytes;
            Ok::<_, std::io::Error>(())
        })
        .unwrap();
        head.data_bytes = off.next_multiple_of(pack::STEP);
    };

    // 1. One-card Prexon v15 pack
    let mut head1 = real();
    append_drafter(&mut head1);
    let fam1 = Qwen4::read(&[&head1]).unwrap();
    let fit1 = fam1
        .fit(32 << 30, &Wishes { chats: Some(4), pass: Some(Rows(4096)), drafts: Some(Rows(7)), ..Default::default() })
        .unwrap();
    let part1 = &fit1.parts[0];
    assert!(part1.plan().here < 32 << 30);

    // 1c Verify (5 rows): 10 taps (including layer 39), past_ten_one, block_four_one, pick_one (steps=4)
    let v5 = part1.steps(&Batch(vec![Shape::new(5, End::Verify)]));
    part1.plan().audit(&v5).unwrap();
    let count = |steps: &[Step], name: &str| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();
    assert_eq!(count(&v5, "draft_sized_tap_ten"), 10);
    assert_eq!(count(&v5, "draft_sized_tap"), 0);
    assert_eq!(count(&v5, "draft_qwen_past_ten_one"), 1);
    assert_eq!(count(&v5, "draft_qwen_block_four_one"), 1);
    assert_eq!(count(&v5, "draft_qwen_pick_one"), 1);
    assert_eq!(count(&v5, "experts_qwen_moe_one"), 40);
    let pick1 = v5.iter().find_map(|s| if let Step::Run(model::Launch::DraftQwenPickOne(d)) = s { Some(d) } else { None }).unwrap();
    assert_eq!(pick1.steps, 4, "Prexon v15 block-5 drafter clamps requested 7 steps to 4");

    // 1c Short prompt (5 rows, last=false, save=true): Guesses runs layer 39 + 10 taps; Rests skips layer 39!
    let p5_keep = part1.steps(&Batch(vec![Shape::new(5, End::Prompt { last: false, save: true })]));
    part1.plan().audit(&p5_keep).unwrap();
    assert_eq!(count(&p5_keep, "experts_qwen_moe_one"), 40);
    assert_eq!(count(&p5_keep, "draft_sized_tap_ten"), 10);
    assert_eq!(count(&p5_keep, "draft_qwen_past_ten_one"), 1);
    assert_eq!(count(&p5_keep, "draft_qwen_block_four_one"), 0);

    let mut s5_rest = Shape::new(5, End::Prompt { last: false, save: true });
    s5_rest.drafter = Drafter::Rests;
    let p5_rest = part1.steps(&Batch(vec![s5_rest]));
    part1.plan().audit(&p5_rest).unwrap();
    assert_eq!(count(&p5_rest, "experts_qwen_moe_one"), 39);
    assert_eq!(count(&p5_rest, "draft_sized_tap_ten"), 0);
    assert_eq!(count(&p5_rest, "draft_qwen_past_ten_one"), 0);

    // 1c Long prompt (4096 rows, last=false): Rests skips layer 39 tail; Guesses runs layer 39 + half_features_ten + dense_keep_four
    let mut s4096_rest = Shape::new(4096, End::Prompt { last: false, save: false });
    s4096_rest.drafter = Drafter::Rests;
    let p4096_rest = part1.steps(&Batch(vec![s4096_rest]));
    part1.plan().audit(&p4096_rest).unwrap();
    assert_eq!(count(&p4096_rest, "experts_qwen_rows_one"), 39);
    assert_eq!(count(&p4096_rest, "draft_sized_tap_ten"), 0);
    assert_eq!(count(&p4096_rest, "draft_half_features_ten"), 0);
    assert_eq!(count(&p4096_rest, "draft_dense_keep_four"), 0);

    let p4096_keep = part1.steps(&Batch(vec![Shape::new(4096, End::Prompt { last: false, save: false })]));
    part1.plan().audit(&p4096_keep).unwrap();
    assert_eq!(count(&p4096_keep, "experts_qwen_rows_one"), 40);
    assert_eq!(count(&p4096_keep, "draft_sized_tap_ten"), 10);
    assert_eq!(count(&p4096_keep, "draft_half_features_ten"), 1);
    assert_eq!(count(&p4096_keep, "draft_dense_keep_four"), 5);

    // 2. Four-card Prexon v15 pack
    let tp1 = real();
    let mut heads4 = Vec::with_capacity(4);
    for rank in 0..4 {
        let mut h = tp1.clone();
        h.rank = pack::Rank::new(rank, 4).unwrap();
        let (mut off, mut prev_end) = (0usize, 0usize);
        for t in &mut h.tensors {
            let gap = t.offset - prev_end;
            prev_end = t.offset + t.bytes;
            let n = t.name.as_str();
            if n == "lm_head.weight" {
                t.shape[0] /= 4;
                t.bytes /= 4;
            } else if n.contains(".mlp.experts.") {
                if n.ends_with(".down_proj.weight") || n.ends_with(".down_proj.weight_scale") {
                    t.shape[1] /= 4;
                    t.bytes /= 4;
                } else if n.ends_with(".gate_proj.weight")
                    || n.ends_with(".gate_proj.weight_scale")
                    || n.ends_with(".up_proj.weight")
                    || n.ends_with(".up_proj.weight_scale")
                {
                    t.shape[0] /= 4;
                    t.bytes /= 4;
                }
            }
            off += gap;
            t.offset = off;
            off += t.bytes;
        }
        h.data_bytes = off.next_multiple_of(pack::STEP);
        append_drafter(&mut h);
        heads4.push(h);
    }
    let refs4: Vec<_> = heads4.iter().collect();
    let fam4 = Qwen4::read(&refs4).unwrap();
    let fit4 = fam4
        .fit(32 << 30, &Wishes { chats: Some(4), pass: Some(Rows(4096)), drafts: Some(Rows(7)), ..Default::default() })
        .unwrap();
    let part4 = &fit4.parts[0];
    let v5_4 = part4.steps(&Batch(vec![Shape::new(5, End::Verify)]));
    part4.plan().audit(&v5_4).unwrap();
    assert_eq!(count(&v5_4, "draft_sized_tap_ten"), 10);
    assert_eq!(count(&v5_4, "draft_qwen_past_ten"), 1);
    assert_eq!(count(&v5_4, "draft_qwen_block_four"), 1);
    assert_eq!(count(&v5_4, "draft_qwen_pick"), 1);
    assert_eq!(count(&v5_4, "experts_qwen_moe"), 40);
    for step in &v5_4 {
        if let Step::Run(d) = step {
            assert!(!d.name().ends_with("_one"), "4-card Prexon emitted one-card door {}", d.name());
        }
    }
    let p4096_4_keep = part4.steps(&Batch(vec![Shape::new(4096, End::Prompt { last: false, save: false })]));
    part4.plan().audit(&p4096_4_keep).unwrap();
    assert_eq!(count(&p4096_4_keep, "draft_sized_tap_ten"), 10);
    assert_eq!(count(&p4096_4_keep, "draft_half_features_ten"), 1);
    assert_eq!(count(&p4096_4_keep, "draft_dense_keep_four"), 5);
    assert_eq!(count(&p4096_4_keep, "links_qwen_share_experts"), 40);

    let p4096_4_rest = part4.steps(&Batch(vec![s4096_rest]));
    part4.plan().audit(&p4096_4_rest).unwrap();
    assert_eq!(count(&p4096_4_rest, "links_qwen_share_experts"), 39);
    assert_eq!(count(&p4096_4_rest, "draft_sized_tap_ten"), 0);
}

#[test]
fn wide_written_rounds_on_one_card_and_four_card_unchanged() {
    let tp1 = real();
    let fit1 = Qwen4::read(&[&tp1]).unwrap().fit(32 << 30, &Wishes { chats: Some(8), pass: Some(Rows(64)), ..Default::default() }).unwrap();
    let part1 = &fit1.parts[0];
    let twelve = std::env::var_os("HONEYPOT_QWEN_TWELVE").as_deref().and_then(|v| v.to_str()) != Some("0");
    let moe_door = if twelve { "experts_qwen_moe_twelve_one" } else { "experts_qwen_moe_one" };
    let wide_door = if twelve { "experts_qwen_wide_twelve_one" } else { "experts_qwen_wide_one" };
    let delta_door = if twelve { "state_qwen_delta_twelve_one" } else { "state_qwen_delta_one" };
    let heads_door = if twelve { "attention_qwen_heads_twelve_one" } else { "attention_qwen_heads_one" };
    let wide_heads_door = if twelve { "attention_qwen_heads_wide_twelve_one" } else { "attention_qwen_heads_wide_one" };
    let mixer_door = if twelve { "state_qwen_mixer_twelve_one" } else { "state_qwen_mixer_one" };
    let make_batch = |counts: &[usize]| {
        qwen4::Batch(
            counts
                .iter()
                .enumerate()
                .map(|(slot, &n)| {
                    let mut s = qwen4::Shape::new(n, End::Verify);
                    s.slot = slot;
                    s
                })
                .collect(),
        )
    };
    let count = |steps: &[Step], name: &str| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();

    // <= 8 rows stay on narrow experts and narrow heads doors.
    for counts in [&[8][..], &[4, 4][..], &[1; 8][..]] {
        let steps = part1.steps(&make_batch(counts));
        part1.plan().audit(&steps).unwrap();
        assert_eq!(count(&steps, moe_door), 40, "narrow {counts:?}");
        assert_eq!(count(&steps, wide_door), 0, "narrow {counts:?}");
        for door in [wide_heads_door, "state_qwen_delta_wide_twelve_one"] {
            assert_eq!(count(&steps, door), 0, "narrow {counts:?} {door}");
        }
        assert_eq!(count(&steps, "experts_qwen_post_one"), 0, "narrow {counts:?}");
    }

    // 9..=64 rows use wide experts once per layer. From 17 rows on the heads (up to 8 chats) have one launch too, and in twelve bits the state layers. The wide heads have
    // scores for 1,048,576 pages times rows (kernels/links/qwen_heads_wide.cuh, PageRows): 64 rows over a cache of 262,144 words, 32 over one of 524,288. So both a
    // cache that fills the card and a small one (8 chats of 4,096 words and a page each).
    let small = Qwen4::read(&[&tp1])
        .unwrap()
        .fit(32 << 30, &Wishes { chats: Some(8), pass: Some(Rows(64)), longest: Some(Pos(4096)), ..Default::default() })
        .unwrap();
    let all = [
        (&[8, 1][..], 1usize),
        (&[4, 4, 4][..], 1),
        (&[8, 8][..], 1),
        (&[8, 8, 8][..], 2),
        (&[8, 8, 8, 8][..], 2),
        (&[4; 8][..], 2),
        (&[8; 6][..], 3),
        (&[8; 8][..], 4),
    ];
    let caches = [(part1, fit1.settings.longest.0 as usize / 16), (&small.parts[0], 8 * (4096 / 16 + 1))];
    for (part1, pages, counts, comps) in caches.iter().flat_map(|&(part, pages)| all.iter().map(move |&(counts, comps)| (part, pages, counts, comps))) {
        let rows: usize = counts.iter().sum();
        let many = rows >= 17;
        let (one_of_states, one_of_heads) = (twelve && many, many && pages * rows <= 1_048_576);
        let steps = part1.steps(&make_batch(counts));
        part1.plan().audit(&steps).unwrap();
        assert_eq!(count(&steps, wide_door), 40, "wide {counts:?}");
        assert_eq!(count(&steps, moe_door), 0, "wide {counts:?}");
        assert_eq!(count(&steps, "experts_qwen_post_one"), comps, "wide {counts:?}");
        assert_eq!(count(&steps, delta_door), if one_of_states { 0 } else { 30 * comps }, "wide {counts:?}");
        assert_eq!(count(&steps, "state_qwen_delta_wide_twelve_one"), if one_of_states { 30 } else { 0 }, "wide {counts:?}");
        assert_eq!(count(&steps, heads_door), if one_of_heads { 0 } else { 10 * comps }, "wide {counts:?}, {pages} pages");
        assert_eq!(count(&steps, wide_heads_door), if one_of_heads { 10 } else { 0 }, "wide {counts:?}, {pages} pages");
        assert_eq!(count(&steps, "head_qwen_sift_one"), if many { 0 } else { 1 }, "wide {counts:?}");
        assert_eq!(count(&steps, "head_qwen_sift_wide_one"), usize::from(many), "wide {counts:?}");
        assert_eq!(count(&steps, "state_qwen_features_one"), comps, "wide {counts:?}");
        assert_eq!(count(&steps, mixer_door), comps, "wide {counts:?}");
        assert_eq!(count(&steps, "state_qwen_lexed_one"), comps, "wide {counts:?}");
    }

    // Startup warmup shapes (`others`) cover wide experts, wide heads, wide sift, and experts_qwen_post_one and pass audit.
    let mut saw_wide = false;
    let mut saw_wide_heads = false;
    let mut saw_wide_sift = false;
    let mut saw_post = false;
    for b in part1.others() {
        let steps = part1.steps(&b);
        part1.plan().audit(&steps).unwrap();
        saw_wide |= count(&steps, wide_door) > 0;
        saw_wide_heads |= count(&steps, wide_heads_door) > 0;
        saw_wide_sift |= count(&steps, "head_qwen_sift_wide_one") > 0;
        saw_post |= count(&steps, "experts_qwen_post_one") > 0;
    }
    assert!(
        saw_wide && saw_wide_heads && saw_wide_sift && saw_post,
        "others() must warm {wide_door}, {wide_heads_door}, head_qwen_sift_wide_one, and experts_qwen_post_one"
    );

    // Four-card 64-row batch stays untouched on 160 x experts_qwen_moe.
    let mut heads = Vec::with_capacity(4);
    for rank in 0..4 {
        let mut h = tp1.clone();
        h.rank = pack::Rank::new(rank, 4).unwrap();
        let (mut off, mut prev_end) = (0usize, 0usize);
        for t in &mut h.tensors {
            let gap = t.offset - prev_end;
            prev_end = t.offset + t.bytes;
            let n = t.name.as_str();
            if n == "lm_head.weight" {
                t.shape[0] /= 4;
                t.bytes /= 4;
            } else if n.contains(".mlp.experts.") {
                if n.ends_with(".down_proj.weight") || n.ends_with(".down_proj.weight_scale") {
                    t.shape[1] /= 4;
                    t.bytes /= 4;
                } else if n.ends_with(".gate_proj.weight")
                    || n.ends_with(".gate_proj.weight_scale")
                    || n.ends_with(".up_proj.weight")
                    || n.ends_with(".up_proj.weight_scale")
                {
                    t.shape[0] /= 4;
                    t.bytes /= 4;
                }
            }
            off += gap;
            t.offset = off;
            off += t.bytes;
        }
        h.data_bytes = off.next_multiple_of(pack::STEP);
        heads.push(h);
    }
    let refs: Vec<_> = heads.iter().collect();
    let fit4 = Qwen4::read(&refs).unwrap().fit(16144 << 20, &Wishes { chats: Some(8), pass: Some(Rows(64)), ..Default::default() }).unwrap();
    let steps4 = fit4.parts[0].steps(&make_batch(&[8; 8]));
    fit4.parts[0].plan().audit(&steps4).unwrap();
    assert_eq!(count(&steps4, "experts_qwen_moe"), 160);
    assert_eq!(count(&steps4, "experts_qwen_wide_one"), 0);
    assert_eq!(count(&steps4, "experts_qwen_post_one"), 0);
}
