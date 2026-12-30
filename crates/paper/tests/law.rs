// SPDX-License-Identifier: Apache-2.0
//! A proposal can know the target's noise. It still cannot choose the served word.
use desk::{Draw, Order, Round};
use doors::draw;
use layers::dice::{self, Batch, Penalties, Route};
use model::{Family, Lay, Part, Plan, Wishes};
use muse::Muse;
use pack::Pack;
use paper::Card;
use units::{ChatNo, PieceNo, Pos, RoundNo, Rows, SlotNo, Word};

const TRIALS: u64 = 100_000;

fn chi_square(counts: [u64; 5], kept: usize) -> f64 {
    // Scores after penalties are 1, 1/2, 0, -1/2, -1 at temperature 3/4.
    let weights = [0., -0.5, -1., -1.5, -2.].map(|s: f64| (s / 0.75).exp());
    let total: f64 = weights[..kept].iter().sum();
    assert_eq!(counts.iter().sum::<u64>(), TRIALS);
    if counts[kept..].iter().any(|&n| n != 0) {
        return f64::INFINITY;
    }
    (0..kept).map(|i| {
        let expected = TRIALS as f64 * weights[i] / total;
        (counts[i] as f64 - expected).powi(2) / expected
    }).sum()
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn same_dice() -> Result<(), String> {
    let pack = Pack::open(concat!(env!("PACKS"), "/tp1/rank0.hpk")).unwrap();
    let muse = Muse::read(&[pack.head()])?;
    let wishes = Wishes { chats: Some(1), drafts: Some(Rows(1)), ..Wishes::default() };
    let part = muse.fit(32 << 30, &wishes)?.parts.remove(0);
    let mut order = Order::Write { piece: PieceNo(1), rounds: vec![Round {
        words: vec![Word(4), Word(0)], parents: vec![], no: RoundNo(1), chat: ChatNo(1),
        slot: SlotNo(0), from: Pos(40), rows: Rows(2), draw: Draw::Greedy,
        scores: vec![], pages: Default::default(), beside_prompt: false, copies_on: false,
    }] };
    // Two target rows verify and continue. A third proposes with different scores.
    let mut lay = Lay::default();
    let scores = lay.take(30);
    let changes = lay.take(40);
    let dice = lay.take(96);
    let best = lay.fit(draw::Tiles::best_bytes(3, 5));
    let board = lay.fit(draw::Pick::board_bytes(3));
    let drawn = lay.take(12);
    let mut card = Card::empty(&Plan {
        here: lay.used(), weights: scores.part(0, 0), fixed: vec![], kept: vec![], letter: 1024, answer: drawn,
    })?;
    let batch = Batch::new(3, 5)?;
    // (3 / 2) - (1/4 + 2 * 1/8) = 1.
    let penalties = Penalties::new(0.25, 0.125, 2.)?;
    let adjustments = [0, 1].map(|row| penalties.change(row, Word(0), 0., false, 2).unwrap());
    card.letter(|l| {
        let guess = [0u16, 0x4000, 0x3800, 0xb800, 0xbc00];
        let target = [0x4200, 0x3800, 0, 0xb800, 0xbc00];
        l.put(scores).copy_from_slice(&[target, target, guess].into_iter().flatten().flat_map(u16::to_le_bytes).collect::<Vec<_>>());
        batch.changes(l, changes, &adjustments)
    })??;
    card.run(&[
        draw::Adjust { rows: 3, words: 5, columns: 5, first: 0, count: 2, changes, scores }.into(),
        draw::Tiles { rows: 3, words: 5, columns: 5, first: 0, scores, best }.into(),
    ])?;
    let pick = |rows| draw::Pick { rows, words: 5, columns: 5, parts: 1, scores, dice, board, drawn }.into();
    let choose = draw::Choose { rows: 3, words: 5, columns: 5, parts: 1, best, dice, drawn }.into();
    // Relative masses 1, .513, .264, .135, .069. After min_p=.2 the first two cover .852.
    for (k, p, min, kept) in [(0, 1., 0., 5), (4, 1., 0., 4), (0, 1., 0.2, 3), (4, 0.8, 0.2, 2)] {
        let [mut alone, mut served, mut spoiled] = [[0u64; 5]; 3];
        let mut hits = 0;
        for trial in 0..TRIALS {
            let seed = 0x1234_5678_0000_0000 + trial;
            let target = Draw::new(0.75, p, k, min, seed).unwrap();
            let guess = Draw::new(0.75, 1., 5, 0., seed).unwrap();
            let route = card.letter(|l| dice::put(l, dice, &[(target, Pos(41)), (target, Pos(42)), (guess, Pos(41))]))??;
            let plain = Batch::new(2, 5)?.words(card.run(&[pick(2)])?)?;
            let words = batch.words(card.run(&[if route == Route::Bounded { choose } else { pick(3) }])?)?;
            let Order::Write { rounds, .. } = &mut order else { unreachable!() };
            rounds[0].words[1] = words[2];
            rounds[0].draw = target;
            let hit = words[2] == words[0];
            let anchor = words[usize::from(hit)];
            let mut answer = vec![0; part.memory().best.bytes as usize];
            answer[..4].copy_from_slice(&words[0].0.to_le_bytes());
            answer[4..8].copy_from_slice(&words[1].0.to_le_bytes());
            answer.extend([1, anchor.0, 0, 0, 0.5f32.to_bits()].into_iter().flat_map(u32::to_le_bytes));
            let said = part.said(&order, &answer)?;
            assert_eq!(said[0].words, plain[..=usize::from(hit)]);
            hits += u64::from(hit);
            alone[plain[0].0 as usize] += 1;
            served[said[0].words[0].0 as usize] += 1;
            // Deliberately take even a wrong guess once every sixteen trials.
            let biased = if trial % 16 == 0 { words[2] } else { said[0].words[0] };
            spoiled[biased.0 as usize] += 1;
        }
        let values = [alone, served, spoiled].map(|counts| chi_square(counts, kept));
        println!("kept {kept}, hits {hits}, served {served:?}, chi-square {values:?}");
        assert!(hits > 0 && hits < TRIALS);
        assert!(values[0] < 32. && values[1] < 32. && values[2] > 32.);
    }
    Ok(())
}
