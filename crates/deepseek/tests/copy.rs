// SPDX-License-Identifier: Apache-2.0
//! The same Policy, orders and receipts as the twelve-card engine.
use deepseek::Policy;
use desk::*;

// First passage of record.py's preamble.bin, encoded by the publisher.
const TEXT: &[u32] = &[
    2581, 270, 9637, 294, 270, 3702, 4106, 14, 295, 13966, 304, 1179, 260, 850, 5732, 9829,
    14, 7445, 15748, 14, 91671, 12541, 65959, 403, 1235, 14, 3052, 362, 270, 2953, 27628, 14,
    11280, 270, 3810, 52907, 14, 305, 10920, 270, 51050, 1045, 294, 45608, 304, 13325, 305,
    1132, 78862, 481, 14, 696, 6782, 499, 305, 7445, 566, 16962, 362, 270, 3702, 4106,
];

fn words(ids: &[u32]) -> Vec<Word> {
    ids.iter().copied().map(Word).collect()
}

fn said(ids: &[u32], guesses: &[u32]) -> Vec<Said> {
    vec![Said {
        words: words(ids),
        drafts: Drafts { words: words(guesses), ..Drafts::default() },
        logs: None,
    }]
}

fn start_on(cards: usize, prefix: usize, most: u32, draw: Draw) -> (Desk<Policy>, ChatNo) {
    with_end_on(cards, prefix, most, draw, Word(1))
}

fn start(prefix: usize, most: u32, draw: Draw) -> (Desk<Policy>, ChatNo) {
    start_on(12, prefix, most, draw)
}

fn with_end(prefix: usize, most: u32, draw: Draw, end: Word) -> (Desk<Policy>, ChatNo) {
    with_end_on(12, prefix, most, draw, end)
}

fn with_end_on(cards: usize, prefix: usize, most: u32, draw: Draw, end: Word) -> (Desk<Policy>, ChatNo) {
    let mut desk = Desk::new(Policy::new(cards).unwrap(), Settings { slots: 2, longest: Pos(512), company_us: 0 });
    let prompt = words(&[TEXT, &TEXT[..prefix]].concat()).into();
    let question = Question { prompt, most: Rows(most), ends: [end].into(), draw, more: None };
    let chat = desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let Some(Command::Pass(read @ Order::Read { .. })) = desk.next_pipeline(Time(1)) else { panic!("first read") };
    let first = desk.done(read.piece(), said(&TEXT[prefix..=prefix], &[734, 270, 4087, 16, 1]));
    assert_eq!(first[0].words, [Word(TEXT[prefix])]);
    assert_eq!(first[0].finish, None);
    (desk, chat)
}

/// The next round. Before one with five guesses the last board may be asked what comes behind them: no word of an answer hangs on that order.
fn write(desk: &mut Desk<Policy>) -> (PieceNo, Round) {
    let mut next = desk.next_pipeline(Time(2));
    if let Some(Command::Pass(Order::Guess { words, .. })) = &next {
        let asked = words.to_vec();
        next = desk.next_pipeline(Time(2));
        assert!(matches!(&next, Some(Command::Pass(Order::Write { rounds, .. })) if rounds[0].words == asked), "its own round goes out right behind it");
    }
    let Some(Command::Pass(Order::Write { piece, mut rounds })) = next else {
        panic!("expected a writing round");
    };
    assert_eq!(rounds.len(), 1);
    (piece, rounds.pop().unwrap())
}

#[test]
fn ordinary_copy_in_place_of_bad_drafts() {
    let (mut desk, chat) = start(7, 7, Draw::Greedy);
    let (piece, round) = write(&mut desk);
    assert_eq!(round.chat, chat);
    assert_eq!(round.words, words(&TEXT[7..13]));
    assert_eq!(round.rows, Rows(6));
    assert!(desk.next_pipeline(Time(2)).is_none());
    let answer = desk.done(piece, said(&TEXT[8..14], &[]));
    assert_eq!(answer[0].words, words(&TEXT[8..14]));
    assert_eq!(answer[0].finish, Some(Finish::Length));
    assert!(desk.is_idle());
}

#[test]
fn a_wrong_bonus_voids_both_followers_and_restores_the_drafter() {
    for (cards, width, depth) in [(8usize, 6usize, 2usize), (12, 8, 3)] {
        for draw in [Draw::Greedy, Draw::new(0.7, 1., 0, 0., 73).unwrap()] {
            let (mut desk, _) = start_on(cards, 7, 80, draw);
            let mut rounds = Vec::new();
            for i in 0..depth {
                let (piece, r) = write(&mut desk);
                assert_eq!(r.words, words(&TEXT[7 + width * i..7 + width * (i + 1)]));
                assert_eq!(r.from, Pos((TEXT.len() + 7 + width * i) as u32));
                assert_eq!(r.draw, draw);
                assert_eq!(r.no, RoundNo(i as u32 + 1));
                rounds.push((piece, r));
            }
            assert!(desk.next_pipeline(Time(2)).is_none());
            let changed = [&TEXT[8..7 + width], &[734]].concat();
            let got = desk.done(rounds[0].0, said(&changed, &TEXT[30..35]));
            assert_eq!(got[0].words, words(&changed));
            for (piece, _) in &rounds[1..] {
                assert!(desk.next_pipeline(Time(3)).is_none());
                assert!(desk.done(*piece, said(&[1], &[2581])).is_empty());
            }
            let (_, again) = write(&mut desk);
            assert_eq!(again.from, rounds[1].1.from);
            assert_eq!(again.words, words(&[&[734][..], &TEXT[30..35]].concat()));
        }
    }
}

#[test]
fn only_a_match_of_eight_confirmed_words_starts_a_flight() {
    for (cards, width) in [(8usize, 6usize), (12, 8)] {
        let (mut desk, _) = start_on(cards, 6, 80, Draw::Greedy);
        let (first, r0) = write(&mut desk);
        assert_eq!(r0.rows, Rows(width as u32));
        assert!(desk.next_pipeline(Time(2)).is_none());
        desk.done(first, said(&TEXT[7..7 + width], &[]));
        let (_, a) = write(&mut desk);
        assert_eq!(a.words, words(&TEXT[6 + width..6 + 2 * width]));
        let (_, b) = write(&mut desk);
        assert_eq!(b.words, words(&TEXT[6 + 2 * width..6 + 3 * width]));
    }
}

#[test]
fn no_early_order_across_an_end_or_without_restart_room() {
    // Twelve cards (width 8, 32-row reserve): bonuses at 16 and 24.
    for (end, most, depth) in [
        (16, 80, 1), (17, 80, 1), (24, 80, 2), (27, 80, 2),
        (35, 39, 1), (35, 40, 2), (35, 47, 2), (35, 48, 3),
    ] {
        assert!(!TEXT[8..end].contains(&TEXT[end]));
        let (mut desk, _) = with_end(8, most, Draw::Greedy, Word(TEXT[end]));
        for i in 0..depth {
            let (_, r) = write(&mut desk);
            assert_eq!(r.words, words(&TEXT[8 + i * 8..16 + i * 8]));
        }
        assert!(desk.next_pipeline(Time(3)).is_none(), "12c end {end}, budget {most}");
    }
    // Eight cards (width 6, 24-row reserve, 2 stages): bonus at 14.
    for (end, most, depth) in [(14, 80, 1), (15, 80, 1), (30, 29, 1), (30, 30, 2)] {
        assert!(!TEXT[8..end].contains(&TEXT[end]));
        let (mut desk, _) = with_end_on(8, 8, most, Draw::Greedy, Word(TEXT[end]));
        for i in 0..depth {
            let (_, r) = write(&mut desk);
            assert_eq!(r.words, words(&TEXT[8 + i * 6..14 + i * 6]));
        }
        assert!(desk.next_pipeline(Time(3)).is_none(), "8c end {end}, budget {most}");
    }
}

#[test]
fn a_new_reader_can_use_a_spare_slot_after_the_last_outstanding_copy() {
    for (cards, width, max_depth) in [(8usize, 6usize, 2usize), (12, 8, 3)] {
        for depth in 1..=max_depth {
            let (mut desk, first) = start_on(cards, 7, 80, Draw::Greedy);
            let orders: Vec<_> = (0..depth).map(|_| write(&mut desk).0).collect();
            let question = Question {
                prompt: words(&TEXT[33..]).into(), most: Rows(1), ends: [Word(1)].into(), draw: Draw::Greedy, more: None,
            };
            let second = desk.arrive(Ask { question, alone: false, every_row: false }, Time(3)).unwrap();
            for (i, piece) in orders.into_iter().enumerate() {
                assert!(desk.next_pipeline(Time(4)).is_none(), "started behind a waiting reader");
                let got = desk.done(piece, said(&TEXT[8 + i * width..8 + (i + 1) * width], &[734]));
                assert_eq!(got[0].chat, first);
            }
            // The first writer gets its ordinary turn beside the new reader.
            let Some(Command::Pass(Order::Write { piece, rounds })) = desk.next_pipeline(Time(5)) else { panic!("writer turn") };
            assert_eq!(rounds[0].words, [Word(TEXT[7 + depth * width]), Word(734)]);
            // A short question is read at once, all its rows in one chunk (RULES.md, section 5).
            let entered = match desk.next_pipeline(Time(6)) {
                Some(Command::Pass(Order::Read { chunks, .. })) => match &chunks[..] {
                    [Chunk::Read(p)] => p.clone(),
                    _ => panic!("one chunk of the new reader alone"),
                },
                Some(Command::Pass(Order::Part { work, .. })) if cards == 8 => work[0].as_ref().expect("8c reader enters stage 0").chunk.clone(),
                other => panic!("prompt turn on {cards}c: {other:?}"),
            };
            assert_eq!((entered.chat, entered.from, entered.rows), (second, Pos(0), Rows(29)));
            assert!(entered.last.is_some());
            assert_ne!(entered.slot, rounds[0].slot);
            assert_eq!(desk.done(piece, said(&[1], &[]))[0].finish, Some(Finish::EndWord(Word(1))));
        }
    }
}

#[test]
fn edited_passage_crosses_a_ring_without_changing_the_answer() {
    use std::collections::VecDeque;
    // Replay the recorded passage with deliberate edits at every position
    // in an eight-row group (12c) and six-row group (8c). The target tape determines every ID.
    for (cards, width, stages) in [(12usize, 8usize, 3usize), (8, 6, 2)] {
        for draw in [Draw::Greedy, Draw::new(0.7, 1., 0, 0., 73).unwrap()] {
            for edit in 0..width {
                let mut target: Vec<u32> = TEXT.iter().copied().cycle().skip(7).take(320).collect();
                for i in (1 + edit..target.len()).step_by(41) {
                    target[i] = 734;
                }
                for ahead in [false, true] {
                    let (mut desk, _) = start_on(cards, 7, target.len() as u32, draw);
                    let mut pending = VecDeque::new();
                    let mut delivered = vec![Word(TEXT[7])];
                    let mut high = 0;
                    let mut void = 0;
                    loop {
                        while let Some(command) = if ahead { desk.next_pipeline(Time(3)) } else { desk.next_command(Time(3)) } {
                            let Command::Pass(Order::Write { piece, mut rounds }) = command else { panic!("write") };
                            assert_eq!(rounds.len(), 1);
                            pending.push_back((piece, rounds.pop().unwrap()));
                            high = high.max(pending.len());
                            assert!(high <= stages);
                        }
                        let Some((piece, r)) = pending.pop_front() else { break };
                        let at = r.from.0 as usize - TEXT.len() - 7;
                        assert_eq!(r.draw, draw);
                        let valid = at + 1 == delivered.len() && r.words[0] == delivered[at];
                        let receipt = if valid {
                            let rest = &target[at + 1..];
                            let hits = r.words[1..].iter().zip(rest).take_while(|(a, b)| a.0 == **b).count();
                            said(&rest[..=hits], &[])
                        } else {
                            void += 1;
                            said(&[1], &[734])
                        };
                        let got = desk.done(piece, receipt);
                        assert_eq!(got.len(), usize::from(valid));
                        if let Some(g) = got.first() {
                            delivered.extend(&g.words);
                            assert_eq!(g.finish, (delivered.len() == target.len()).then_some(Finish::Length));
                        }
                    }
                    assert!(desk.is_idle());
                    assert_eq!(delivered, words(&target));
                    assert_eq!(high, if ahead { stages } else { 1 });
                    assert_eq!(void > 0, ahead);
                }
            }
        }
    }
}
