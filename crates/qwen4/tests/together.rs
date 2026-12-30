// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "registered")]

use desk::{Pos, Rows};
use layers::dice::Route;
use model::{Family, Launch, Part, Spot, Step, Wishes};
use pack::Pack;
use qwen4::{Batch, End, Qwen4, Shape};
use std::path::PathBuf;

fn writers(widths: &[(usize, usize)]) -> Batch {
    Batch(
        widths
            .iter()
            .map(|&(slot, rows)| {
                let mut g = Shape::new(rows, End::Verify);
                g.slot = slot;
                g
            })
            .collect(),
    )
}

/// What a launch for several chats says of these.
struct Company {
    which: [i32; 8],
    counts: [i32; 8],
    rows: i32,
    hidden: Spot,
    wide: Spot,
}

/// The launches of a round by what they have in common, a layer's weights or caches: companies go through the layers beside each other, so a layer's launches need not
/// stand together, but they stand in the order of the chats.
fn by_layer<T, K: PartialEq>(launches: Vec<T>, of: impl Fn(&T) -> K) -> Vec<Vec<T>> {
    let mut layers: Vec<Vec<T>> = vec![];
    for launch in launches {
        match layers.iter_mut().find(|layer| of(&layer[0]) == of(&launch)) {
            Some(layer) => layer.push(launch),
            None => layers.push(vec![launch]),
        }
    }
    layers
}

#[test]
fn one_trunk_even_when_slots_change() {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let packs: Vec<_> = (0..4).map(|i| Pack::open(root.parent().unwrap().join(format!("tp4/rank{i}.hpk"))).unwrap()).collect();
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let fit =
        family.fit(16144 << 20, &Wishes { chats: Some(8), pass: Some(Rows(8)), longest: Some(Pos(8192)), ..Default::default() }).unwrap();
    for part in fit.parts {
        let mut kept = None;
        for batch in [
            writers(&[(7, 1), (3, 7)]),
            writers(&[(3, 2), (0, 7)]),
            writers(&[(0, 8), (1, 8), (2, 8), (3, 8), (4, 8), (5, 8), (6, 8), (7, 8)]),
        ] {
            let steps = part.steps(&batch);
            part.plan().audit(&steps).unwrap();
            let rows = batch.rows() as i32;
            let mut sends = Vec::new();
            let mut greedy = Vec::new();
            let mut deltas = Vec::new();
            let mut heads = Vec::new();
            let mut firsts = Vec::new();
            let mut updates = Vec::new();
            for step in &steps {
                match step {
                    Step::Run(Launch::StateExpand(d)) => assert_eq!(d.rows, rows),
                    Step::Run(
                        Launch::LinksQwenSum(_)
                        | Launch::LinksTable(_)
                        | Launch::StateDeltaPart(_)
                        | Launch::StateDelta(_)
                        | Launch::StateMix(_)
                        | Launch::StateQwenLexical(_)
                        | Launch::ExpertsQwenRoute(_)
                        | Launch::ExpertsSkinny(_)
                        | Launch::ExpertsQwenSend(_)
                        | Launch::AttentionIndexedProject(_)
                        | Launch::AttentionIndexedPart(_)
                        | Launch::AttentionIndexed(_)
                        | Launch::HeadGreedyHalf(_)
                        | Launch::LinksQwenBest(_),
                    ) => panic!("a written round has these within its launches"),
                    Step::Run(Launch::ExpertsQwenMoe(d)) => sends.push(d),
                    Step::Run(Launch::StateQwenDelta(d)) => deltas.push(d),
                    Step::Run(Launch::StateQwenMixer(d)) => firsts.push(d),
                    Step::Run(Launch::StateQwenLexed(d)) => updates.push(d),
                    Step::Run(Launch::AttentionQwenHeads(d)) => heads.push(d),
                    Step::Run(Launch::HeadQwenSift(d)) => greedy.push(d),
                    _ => {}
                }
            }
            // The words of all rows, sixteen rows a launch, one launch's rows and words behind the other's.
            assert_eq!(greedy.iter().map(|d| d.rows).sum::<i32>(), rows);
            assert!(greedy.windows(2).all(|w| w[0].rows == 16 && w[0].input.end() == w[1].input.at && w[0].best.end() == w[1].best.at));
            // Only the first mixer of all is a launch of its own: no half layer comes before it.
            assert!(firsts.len() == (rows as usize).div_ceil(16) && firsts.iter().all(|d| d.incoming == 0));
            assert_eq!(firsts.iter().map(|d| d.rows).sum::<i32>(), rows);
            // Every layer's experts take all rows, sixteen at a time, whosever they are.
            let sends = by_layer(sends, |d| d.router.at);
            assert!(sends.len() == 40 && sends.iter().all(|layer| layer.len() == (rows as usize).div_ceil(16)));
            for layer in &sends {
                assert_eq!(layer.iter().map(|d| d.rows).sum::<i32>(), rows);
                assert!(layer.windows(2).all(|w| w[0].rows == 16 && w[0].hidden.end() == w[1].hidden.at));
            }
            // A state layer, one of heads and the n-gram update take the chats in their order, each with its own slot, and as many a launch as have room in it.
            let company = |which, counts, rows, hidden, wide| Company { which, counts, rows, hidden, wide };
            let states = by_layer(deltas.iter().map(|d| (d.before, company(d.which, d.counts, d.rows, d.hidden, d.wide))).collect(), |d| d.0);
            let reads = by_layer(heads.iter().map(|d| (d.keys, company(d.which, d.counts, d.rows, d.hidden, d.wide))).collect(), |d| d.0);
            assert_eq!((states.len(), reads.len()), (30, 10));
            let update = by_layer(updates.iter().map(|d| (d.past, company(d.which, d.counts, d.rows, d.hidden, d.wide))).collect(), |d| d.0);
            assert_eq!(update.len(), 1);
            for launches in states.iter().chain(&reads).chain(&update).map(|layer| layer.iter().map(|d| &d.1).collect::<Vec<_>>()) {
                let whose = launches.iter().flat_map(|d| d.which.iter().zip(&d.counts).filter(|(_, n)| **n > 0));
                assert!(whose.map(|(&slot, &n)| (slot as usize, n as usize)).eq(batch.0.iter().map(|s| (s.slot, s.rows()))));
                assert!(launches.iter().all(|d| d.rows <= 16 && d.rows == d.counts.iter().sum::<i32>()));
                assert!(launches.windows(2).all(|two| two[0].rows + two[1].counts[0] > 16));
                assert!(launches.windows(2).all(|two| two[0].hidden.end() == two[1].hidden.at && two[0].wide.end() == two[1].wide.at));
            }
            // What a launch gets of a slot does not hang on who is there: it is slot 0's place, from which each chat's follows by its slot.
            let h = heads[0];
            let places = (deltas[0].before, h.letters, (h.stride, h.first, h.places, h.angles, h.table), h.past, h.history);
            assert!(heads.iter().all(|d| (d.letters, d.stride, d.table, d.slots) == (h.letters, h.stride, h.table, 8)));
            assert_eq!(h.letters.bytes, 8 * h.stride as u64);
            assert_eq!(*kept.get_or_insert(places), places);
        }
        let mut mixed = writers(&[(4, 2), (2, 8), (7, 3)]);
        mixed.0[0].route = Route::Full;
        mixed.0[0].logs = 2;
        mixed.0[2].route = Route::Bounded;
        mixed.0[2].changes = 1;
        mixed.0[2].masks = 1;
        let steps = part.steps(&mixed);
        part.plan().audit(&steps).unwrap();
        let heads: Vec<_> = steps
            .iter()
            .filter_map(|s| match s {
                Step::Run(Launch::MultiplyHalfRows(d)) if d.columns == 62080 => Some(d.rows),
                _ => None,
            })
            .collect();
        assert_eq!(heads, [5]);
    }
}

#[test]
fn join_leave_and_reuse_while_an_answer_is_in_flight() {
    use desk::{Ask, Desk, Draw, Order, Question, Time, Word};
    use model::Letter;
    use qwen4::Policy;

    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let ids = |file: &str, key: &str| {
        let bytes = std::fs::read(root.parent().unwrap().join("hf-cases").join(file)).unwrap();
        json::parse(&bytes)
            .unwrap()
            .at("")
            .field(key)
            .unwrap()
            .list()
            .unwrap()
            .into_iter()
            .map(|id| Word(id.whole().unwrap()))
            .collect::<Vec<_>>()
    };
    let prompt = ids("words.json", "prompt");
    let expected = ids("expected.json", "ids");
    let question = Ask {
        question: Question {
            more: None,
            prompt: prompt.clone().into(),
            most: Rows(32),
            ends: vec![Word(248046)].into(),
            draw: Draw::Greedy,
        },
        alone: false,
        every_row: false,
    };
    let pack = Pack::open(root.join("rank0.hpk")).unwrap();
    let family = Qwen4::read(&[pack.head()]).unwrap();
    let mut fit = family
        .fit(32 << 30, &Wishes { chats: Some(2), drafts: Some(Rows(0)), pass: Some(Rows(prompt.len() as u32)), ..Default::default() })
        .unwrap();
    let part = &mut fit.parts[0];
    part.bind(&root).unwrap();
    let mut bytes = vec![0; part.plan().letter as usize];
    let mut desk = Desk::new(Policy(fit.batching), fit.settings);
    let a = desk.arrive(question.clone(), Time(0)).unwrap();
    let mut offset = std::collections::BTreeMap::from([(a, 0usize)]);
    let mut now = 1;
    let mut turn = |desk: &mut Desk<Policy>, cancel| {
        now += 1;
        let order = desk.next(Time(now)).unwrap();
        let shape = part.letter(&order, &mut Letter::new(&mut bytes));
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();
        let mut answer = vec![0xff; part.answer_bytes(&shape) as usize];
        for (chat, g) in order.answers().iter().zip(&shape.0) {
            let i = *offset.entry(*chat).or_default();
            let slot = g.slot * part.plan().answer.bytes as usize / 2;
            answer[slot..slot + 4].copy_from_slice(&expected[i].0.to_le_bytes());
            if let Order::Write { rounds, .. } = &order {
                let r = rounds.iter().find(|r| r.chat == *chat).unwrap();
                assert_eq!(r.words, [expected[i - 1]]);
                assert_eq!(r.from, Pos::of(prompt.len() + i - 1));
            }
        }
        if let Some(chat) = cancel {
            assert!(order.answers().contains(&chat));
            assert!(desk.leave(chat));
        }
        let got = desk.done(order.piece(), part.said(&order, &answer).unwrap());
        for item in &got {
            let i = offset.get_mut(&item.chat).unwrap();
            assert_eq!(item.words, [expected[*i]]);
            *i += 1;
        }
        (order, got.into_iter().map(|item| item.chat).collect::<Vec<_>>())
    };
    assert_eq!(turn(&mut desk, None).1, [a]);
    assert_eq!(turn(&mut desk, None).1, [a]);
    let b = desk.arrive(question.clone(), Time(3)).unwrap();
    assert_eq!(turn(&mut desk, None).1, [b]);
    let (both, got) = turn(&mut desk, Some(a));
    assert_eq!(both.answers().len(), 2);
    assert_eq!(got, [b]);
    assert_eq!(turn(&mut desk, None).1, [b]);
    let c = desk.arrive(question, Time(6)).unwrap();
    assert_eq!(turn(&mut desk, None).1, [c]);
    let (_, got) = turn(&mut desk, None);
    assert!(got.len() == 2 && got.contains(&b) && got.contains(&c));
}

#[test]
fn all_sixty_four_sampled_rows_and_per_slot_scores_fit_one_card() {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let pack = Pack::open(root.join("rank0.hpk")).unwrap();
    let family = Qwen4::read(&[pack.head()]).unwrap();
    let fit =
        family.fit(32 << 30, &Wishes { chats: Some(8), pass: Some(Rows(8)), longest: Some(Pos(8192)), ..Default::default() }).unwrap();
    // MEASURED 2026-12-28 on one 200 W V100. Compare the two copy
    // settings over full HTTP replies, then audit the maximum possible order.
    assert_eq!(fit.batching.drafts, [0, 0, 7, 7, 7, 7, 7, 7].map(Rows));
    assert_eq!(fit.batching.write.last().unwrap().cost.0, 81_000);
    let part = &fit.parts[0];
    let mut batch = writers(&[(7, 8), (1, 8), (2, 8), (6, 8), (4, 8), (0, 8), (5, 8), (3, 8)]);
    for g in &mut batch.0 {
        g.route = if g.slot % 2 == 0 { Route::Full } else { Route::Bounded };
        g.logs = 8;
        g.masks = 8;
        g.changes = 8;
    }
    let steps = part.steps(&batch);
    part.plan().audit(&steps).unwrap();
    let mut heads = Vec::new();
    let mut masks = Vec::new();
    let mut changes = Vec::new();
    let mut replies = Vec::new();
    let mut choices = (0, 0);
    for step in steps {
        match step {
            Step::Run(Launch::MultiplyHalfRows(d)) if d.columns == 248320 => {
                assert_eq!(d.rows, 64);
                heads.push(d.output);
            }
            Step::Run(Launch::DrawMask(d)) => masks.push(d.scores),
            Step::Run(Launch::DrawAdjust(d)) => changes.push(d.scores),
            Step::Run(Launch::DrawPick(_)) => choices.0 += 1,
            Step::Run(Launch::DrawChoose(_)) => choices.1 += 1,
            Step::Run(Launch::DrawLogprobs(d)) => replies.push((d.drawn, d.scores)),
            _ => {}
        }
    }
    assert_eq!(heads.len(), 1);
    assert_eq!(choices, (4, 4));
    assert_eq!((changes.len(), masks.len(), replies.len()), (8, 8, 8));
    let answer = part.plan().answer;
    for (i, g) in batch.0.iter().enumerate() {
        let bytes = 8 * 248320 * 2;
        let scores = heads[0].part(i as u64 * bytes, bytes);
        assert_eq!((changes[i], masks[i], replies[i].1), (scores, scores, scores));
        assert_eq!(replies[i].0.at, answer.at + g.slot as u64 * (answer.bytes / 8));
    }
}

#[test]
fn desk_charges_one_pass_for_all_writers() {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let packs: Vec<_> = (0..4).map(|i| Pack::open(root.parent().unwrap().join(format!("tp4/rank{i}.hpk"))).unwrap()).collect();
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    // MEASURED 2026-12-28 on four 200 W V100s, 21 laps, behind 1000.
    // The three shorter groups had more states than full eight-row writers.
    let measured = [(8, 23_915), (9, 19_914), (28, 34_765), (32, 31_779), (64, 54_300)];
    for cap in [None, Some(Rows(0)), Some(Rows(2)), Some(Rows(7))] {
        let wishes = Wishes { chats: Some(8), drafts: cap, pass: Some(Rows(64)), longest: Some(Pos(8192)), ..Default::default() };
        let b = family.fit(16144 << 20, &wishes).unwrap().batching;
        let full = b.write.last().unwrap();
        assert_eq!(full.rows, Rows(64));
        assert!(full.cost.0 <= 55_000, "charged {} us for one parallel pass", full.cost.0);
        for (rows, micros) in measured {
            let bound = b.write.iter().find(|pass| pass.rows >= Rows(rows)).unwrap();
            assert!(bound.cost.0 >= micros, "{rows} rows took {micros} us");
        }
        assert_eq!(b.max_wait.0 - full.cost.0, 170_000);
        assert_eq!(b.drafts.len(), 8);
        if let Some(limit) = cap {
            assert_eq!(b.drafts, vec![limit; 8]);
        } else {
            // MEASURED one full 400-word HTTP answer per writer on four linked V100s.
            // Highest summed rates with caps 0/1/3/7. Three tied seven at six writers.
            assert_eq!(b.drafts, [7, 7, 7, 3, 3, 3, 7, 7].map(Rows));
        }
    }
}

/// Priced like a card alone (227 ms for 256 rows) a prompt went in passes of 64 rows as long as somebody wrote: 20,000 words took 300 of them.
#[test]
fn a_prompt_beside_writers_goes_in_passes_as_long_as_they_can_wait() {
    let root = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let packs: Vec<_> = (0..4).map(|i| Pack::open(root.parent().unwrap().join(format!("tp4/rank{i}.hpk"))).unwrap()).collect();
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { chats: Some(8), longest: Some(Pos(65536)), ..Default::default() };
    let b = family.fit(30_000 << 20, &wishes).unwrap().batching;
    // Nobody waits longer for the readers than he did before. 2,048 rows take 121 ms behind 30,000 words, and 4,096 take 219.
    let left = b.max_wait.0 - b.write.last().unwrap().cost.0;
    assert_eq!(left, 170_000);
    assert_eq!(b.read.iter().rfind(|pass| pass.cost.0 <= left).unwrap().rows, Rows(2048));
}
