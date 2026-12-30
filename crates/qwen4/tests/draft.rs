// SPDX-License-Identifier: Apache-2.0
//! QWEN4_DRAFT_PACK=.../tp1, with tp2, tp4 and the Transformers hf-cases alongside.
#![cfg(feature = "registered-draft")]

use desk::{Pos, Rows};
use model::{Family, Part, Wishes};
use pack::Pack;
use qwen4::{Batch, End, Qwen4, Shape};
use std::path::PathBuf;

#[test]
fn compact_proposals_fit_each_rank_and_writer() {
    use model::{Launch, Step};
    let root = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").unwrap());
    for cards in [2, 4] {
        let packs = (0..cards)
            .map(|i| Pack::open(root.with_file_name(format!("tp{cards}")).join(format!("rank{i}.hpk"))).unwrap())
            .collect::<Vec<_>>();
        let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
        let fit = family
            .fit(
                if cards == 4 { 16928210944 } else { 32 << 30 },
                &Wishes { chats: Some(2), pass: Some(Rows(256)), longest: Some(Pos(65536)), drafts: Some(Rows(7)), ..Default::default() },
            )
            .unwrap();
        for (rank, part) in fit.parts.iter().enumerate() {
            let mut a = Shape::new(8, End::Verify);
            a.slot = 1;
            a.route = layers::dice::Route::Full;
            let batch = Batch(vec![a, Shape::new(1, End::Verify)]);
            let steps = part.steps(&batch);
            part.plan().audit(&steps).unwrap();
            let proposals = steps
                .iter()
                .filter_map(|s| match s {
                    Step::Run(Launch::LinksPropose(p)) => Some(p),
                    _ => None,
                })
                .collect::<Vec<_>>();
            let mut fused = steps.iter().filter_map(|s| match s {
                Step::Run(Launch::DraftQwenPick(p)) => Some(p),
                _ => None,
            });
            if cards == 4 {
                assert!(proposals.is_empty());
                let p = fused.next().unwrap();
                assert!(fused.next().is_none());
                assert_eq!((p.rank as usize, p.slots, p.chats, p.steps), (rank, 2, 2, 7));
                assert_eq!(p.which[..2], [1, 0]);
                assert_eq!(p.guessed[..2], [1, 0]);
                let mut follows = steps.iter().filter_map(|s| match s {
                    Step::Run(Launch::DraftFollow(f)) => Some(f),
                    _ => None,
                });
                let f = follows.next().unwrap();
                assert!(follows.next().is_none());
                assert_eq!(f.picks, 8);
                assert_eq!(f.anchor.at, p.sheets.at + (p.stride + p.anchor) as u64);
                assert_eq!(f.extra.at, p.sheets.at + (p.stride + p.extra) as u64);
                assert_eq!(f.best.at, p.answers.at + p.answered as u64);
                assert_eq!(p.answers, part.plan().answer.part(0, 2 * p.answered as u64));
                let dice = |slot| p.letters.part((slot * p.pitch + p.dice) as u64, 32);
                let reply = |slot| p.answers.part((slot * p.answered + 32) as u64, (2 + 3 * 7) * 4);
                assert!(dice(0).end() <= dice(1).at);
                assert!(reply(0).end() <= reply(1).at);
                continue;
            }
            assert!(fused.next().is_none());
            assert_eq!(proposals.len(), 2);
            assert_eq!(proposals[0].picks, 8);
            assert_eq!(proposals[1].picks, 1);
            assert_ne!(proposals[0].dice, proposals[1].dice);
            assert_ne!(proposals[0].answer, proposals[1].answer);
            for p in proposals {
                assert!(!p.tree);
                assert_eq!(p.answer.bytes, (2 + 3 * 7) * 4);
            }
        }
    }
}

#[test]
fn learned_writers_of_different_widths() {
    let root = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").unwrap());
    let pack = Pack::open(root.join("rank0.hpk")).unwrap();
    assert!(pack.head().drafter.is_some());
    let family = Qwen4::read(&[pack.head()]).unwrap();
    let fit = family
        .fit(
            32 << 30,
            &Wishes { chats: Some(8), pass: Some(Rows(256)), longest: Some(Pos(65536)), drafts: Some(Rows(7)), ..Default::default() },
        )
        .unwrap();
    let part = &fit.parts[0];
    let mut single = Shape::new(8, End::Verify);
    single.slot = 1; // a new request after the warm-up writer in slot zero
    for route in [layers::dice::Route::Greedy, layers::dice::Route::Full, layers::dice::Route::Bounded] {
        single.route = route;
        assert!(part.comes_again(&Batch(vec![single])));
    }
    for n in 2..=8 {
        for width in 1..=8 {
            let batch = Batch(
                (0..n)
                    .map(|i| {
                        let mut g = Shape::new(1 + (width + i - 1) % 8, End::Verify);
                        g.slot = 7 - i;
                        g
                    })
                    .collect(),
            );
            let steps = part.steps(&batch);
            assert!(part.comes_again(&batch));
            part.plan().audit(&steps).unwrap();
            check_taps(&batch, &steps);
        }
    }
}

#[test]
fn each_prompt_keeps_its_own_window_before_a_writer_finishes() {
    let root = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").unwrap());
    let pack = Pack::open(root.join("rank0.hpk")).unwrap();
    let family = Qwen4::read(&[pack.head()]).unwrap();
    let fit =
        family.fit(32 << 30, &Wishes { chats: Some(4), longest: Some(Pos(65536)), drafts: Some(Rows(7)), ..Default::default() }).unwrap();
    let part = &fit.parts[0];
    for widths in [&[3071, 1025][..], &[2048, 2048], &[1, 4095], &[4096], &[15, 17, 2049, 2015]] {
        let batch = Batch(
            widths
                .iter()
                .enumerate()
                .map(|(slot, &rows)| {
                    let mut g = Shape::new(rows, End::Prompt { save: true, last: true });
                    g.slot = slot;
                    g
                })
                .collect(),
        );
        let steps = part.steps(&batch);
        assert!(!part.comes_again(&batch));
        part.plan().audit(&steps).unwrap();
        check_taps(&batch, &steps);
    }
}

fn check_taps(batch: &Batch, steps: &[model::Step]) {
    use model::{Launch, Step};
    let inputs: Vec<_> = steps
        .iter()
        .filter_map(|s| match s {
            Step::Run(Launch::DraftHalfFeatures(g)) => Some(g),
            _ => None,
        })
        .collect();
    let taps: Vec<_> = steps
        .iter()
        .filter_map(|s| match s {
            Step::Run(Launch::DraftSizedTap(g)) => Some(g),
            _ => None,
        })
        .collect();
    assert_eq!(inputs.len(), batch.0.len());
    assert_eq!(taps.len(), 5);
    for tap in taps {
        let mut end = 0;
        for (shape, input) in batch.0.iter().zip(&inputs) {
            end += shape.rows();
            let kept = shape.rows().min(2048);
            assert_eq!(input.rows as usize, kept);
            let first = end - kept - (batch.rows() - tap.rows as usize);
            assert_eq!(input.taps.at, tap.taps.at + (first * 5 * 4096) as u64);
            assert!(input.taps.at + (kept * 5 * 4096) as u64 <= tap.taps.end());
        }
    }
}

// A short and a long answer to the Transformers trial, with the long one
// relying on the desk's exact copy of the passage in the prompt.
#[test]
fn copied_and_learned_chains_cross_a_page_and_one_writer_ends() {
    use desk::{Ask, Desk, Drafts, Draw, Order, Question, Said, Time, Word};
    use model::Letter;
    use qwen4::Policy;
    let root = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").unwrap());
    let read = |file: &str, key: &str| {
        let bytes = std::fs::read(root.parent().unwrap().join("hf-cases").join(file)).unwrap();
        json::parse(&bytes)
            .unwrap()
            .at("")
            .field(key)
            .unwrap()
            .list()
            .unwrap()
            .into_iter()
            .map(|x| Word(x.whole().unwrap()))
            .collect::<Vec<_>>()
    };
    let prompt = read("words.json", "prompt");
    let answer = read("expected.json", "ids");
    let pack = Pack::open(root.join("rank0.hpk")).unwrap();
    let family = Qwen4::read(&[pack.head()]).unwrap();
    let mut fit = family
        .fit(
            32 << 30,
            &Wishes { chats: Some(2), pass: Some(Rows(512)), longest: Some(Pos(65536)), drafts: Some(Rows(7)), ..Default::default() },
        )
        .unwrap();
    let part = &mut fit.parts[0];
    part.bind(&root).unwrap();
    let mut bytes = vec![0; part.plan().letter as usize];
    // MEASURED 2026-12-29, V100 at 185 W, one honeypot time run
    // (1x8 and 2x8 behind 1000). Exercise the desk's priced choice here
    // without changing any of the prices used for serving.
    fit.batching.company = vec![Time(3126), Time(6120)];
    let mut desk = Desk::new(Policy(fit.batching), fit.settings);
    let mut ask = |most| {
        desk.arrive(
            Ask {
                question: Question {
                    more: None,
                    prompt: prompt.clone().into(),
                    most: Rows(most),
                    ends: vec![Word(248046)].into(),
                    draw: Draw::Greedy,
                },
                alone: false,
                every_row: false,
            },
            Time(0),
        )
        .unwrap()
    };
    let copy = ask(32);
    let learned = ask(22);
    let mut done = std::collections::BTreeMap::from([(copy, 0usize), (learned, 0)]);
    let (mut mixed, mut edge, mut left) = (false, false, false);
    while done[&copy] < 32 || done[&learned] < 22 {
        let order = desk.next(Time((done[&copy] + done[&learned]) as u64)).unwrap();
        let batch = part.letter(&order, &mut Letter::new(&mut bytes));
        let steps = part.steps(&batch);
        part.plan().audit(&steps).unwrap();
        check_taps(&batch, &steps);
        if let Order::Write { rounds, .. } = &order {
            mixed |= rounds.len() == 2 && rounds.iter().all(|r| r.words.len() > 1);
            left |= rounds.len() == 1 && done[&learned] == 22 && rounds[0].chat == copy;
            for r in rounds {
                let from = done[&r.chat] - 1;
                assert_eq!(r.from, Pos::of(prompt.len() + from));
                assert_eq!(r.words, answer[from..from + r.words.len()]);
                edge |= r.from.0 % 16 + r.rows.0 > 16;
            }
        }
        let said = order
            .answers()
            .iter()
            .zip(&batch.0)
            .map(|(&chat, g)| {
                let start = done[&chat];
                let end = start + g.asking();
                let mut drafts = Drafts::default();
                if chat == learned {
                    drafts.words = answer[end..(end + 2).min(22)].to_vec();
                    // These guesses are taken directly from the Transformers answer.
                    drafts.chances = vec![desk::Chance::SURE; drafts.words.len()];
                }
                Said { words: answer[start..end].to_vec(), logs: None, drafts }
            })
            .collect();
        for got in desk.done(order.piece(), said) {
            *done.get_mut(&got.chat).unwrap() += got.words.len();
        }
    }
    assert!(mixed && edge && left, "mixed {mixed}, page crossing {edge}, remaining writer {left}");
}
