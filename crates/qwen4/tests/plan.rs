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
    for (door, key, count) in [
        ("state_delta", "matrices", 240),
        ("attention_indexed", "history", 80),
        ("state_lexical", "history", 8),
    ] {
        let mut spots: Vec<_> = steps
            .iter()
            .filter_map(|step| match step {
                Step::Run(d) if d.name() == door => Some(d.touches().into_iter().find(|(_, k, _)| *k == key).unwrap().2),
                _ => None,
            })
            .collect();
        assert_eq!(spots.len(), count);
        spots.sort_by_key(|s| s.at);
        assert!(spots.windows(2).all(|w| w[0].end() <= w[1].at), "{door} overlaps");
    }
    let heads: Vec<_> = steps.iter().filter_map(|step| match step {
        Step::Run(model::Launch::HeadGreedyHalf(d)) => Some(d),
        _ => None,
    }).collect();
    assert_eq!(heads.len(), 1);
    assert_eq!(heads[0].rows, 8);
    let answer = part.plan().answer;
    let replies: Vec<_> = steps.iter().filter_map(|step| match step {
        Step::Copy { to, from } if to.meets(answer) => Some((*to, *from)),
        _ => None,
    }).collect();
    assert_eq!(replies.len(), 8);
    for (i, &(to, from)) in replies.iter().enumerate() {
        assert_eq!(from, heads[0].best.part(i as u64 * 4, 4));
        assert_eq!(to, answer.part(i as u64 * (answer.bytes / 8), 4));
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
    assert_eq!(fit.batching.common * 16, 445360);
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
        // An unfinished prompt has no final read or vocabulary projection.
        let final_read = usize::from(!matches!(shape.0[0].end, End::Prompt { last: false, .. }));
        let saves = usize::from(matches!(shape.0[0].end, End::Prompt { save: true, .. }));
        assert_eq!(steps.len() - launches.len(), saves * (30 * 2 + 10 + 1));
        for (name, expected) in [
            ("state_lexical", 1),
            ("state_delta", 30),
            ("attention_indexed", 10),
            ("experts_direct", 40),
            ("experts_skinny", 40),
            ("experts_shared", 40),
            ("state_mix", 2),
            ("state_add_mix", 78 + final_read),
            ("head_greedy_half", final_read),
            ("state_inject", 2 - final_read),
        ] {
            assert_eq!(launches.iter().filter(|s| **s == name).count(), expected, "{shape:?} {name}");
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
fn an_immediate_repeat_needs_only_the_last_pass() {
    let prompt = fixed_words("words.json", "prompt");
    let first = fixed_words("expected.json", "ids")[0];
    let family = Qwen4::read(&[&real()]).unwrap();
    let fit = family.fit(32 << 30, &Wishes { pass: Some(Rows(64)), drafts: Some(Rows(0)), ..Default::default() }).unwrap();
    let mut desk = Desk::new(Policy(fit.batching), fit.settings);
    let ask = Ask {
        question: Question { more: None, prompt: prompt.clone().into(), most: Rows(1), ends: vec![Word(248046)].into(), draw: Draw::Greedy },
        alone: false, every_row: false,
    };
    let last = Pos::of((prompt.len() - 1) / 64 * 64);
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
                assert_eq!(p.start, Some(Start::Slot { at, from_copy: false }));
                assert!(p.pages.common.read_only >= at);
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
    assert_eq!(policy.pick_up(&state, Some(&record), &prompt), None);
    policy.begin(&mut state, Start::Empty, None);
    policy.ordered(&mut state, Pos(2), &record.prompt);
    policy.ordered(&mut state, Pos(3), &record.prompt);
    assert_eq!(policy.pick_up(&state, Some(&record), &prompt), Some(Start::Slot { at: Pos(2), from_copy: false }));
    let mut changed = prompt;
    changed.swap(0, 1);
    assert_eq!(policy.pick_up(&state, Some(&record), &changed), None);
    // A write can run before cancellation, even if none of its rows were kept.
    policy.ordered(&mut state, Pos(4), &record.prompt);
    assert_eq!(policy.pick_up(&state, Some(&record), &prompt), None);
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
    let mut total = [0; 3];
    for step in steps {
        if let Step::Run(d) = step {
            match d.name() {
                "state_delta" => {
                    let (_, _, matrices) = d.touches().into_iter().find(|(_, name, _)| *name == "matrices").unwrap();
                    assert_eq!(matrices.bytes, 32 * 128 * 128 * 4);
                    total[0] += 1;
                }
                "experts_skinny" => total[1] += 1,
                "attention_indexed" => total[2] += 1,
                _ => (),
            }
        }
    }
    assert_eq!(total, [30, 40, 10]);
    assert!(family.fit(34_089_730_048, &Wishes { pass: Some(Rows(4097)), ..Wishes::default() }).is_err());
}
