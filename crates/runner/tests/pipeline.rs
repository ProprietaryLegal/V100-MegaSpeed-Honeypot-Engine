// SPDX-License-Identifier: Apache-2.0
//! Put the real desk through the two cuts. A writer can interrupt any part.
//! A departed reader's already issued chunks must still reach the exit.
use desk::{Ask, DeepSeekV41, Desk, Draw, Layers, Order, Pos, Question, Rows, Said, Settings, Time, Word};
use runner::pipeline::Pipeline;

fn ask(repeats: usize) -> Ask {
    Ask {
        question: Question {
            prompt: [Word(2581), Word(270), Word(9637)].repeat(repeats).into(),
            most: Rows(32),
            ends: [Word(1)].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    }
}

/// Each cut leaves at most the last question pending. Check every interval
/// between two cuts, so arbitrary partitions compose at the same boundary.
#[test]
fn every_cut_of_a_turn_keeps_one_question_at_most() {
    assert_eq!(turns(false), [0, 1, 3, 4, 6, 7].into());
    assert_eq!(turns(true), [0, 1, 2, 4].into());
}

fn turns(cancel: bool) -> std::collections::BTreeSet<usize> {
    use desk::{Command, Overlap};
    let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: 1, longest: Pos(524288), company_us: 0 });
    let chat = desk.arrive(ask(10923), Time(0)).unwrap();
    let mut masks = std::collections::BTreeSet::new();
    let mut flight = Pipeline::new(3).unwrap();
    while let Some(Command::Pass(order)) = desk.next_pipeline(Time(1)) {
        let Some(step) = Overlap::of(&order) else { break };
        let mask = (0..3).filter(|&age| step.0[age].is_some()).fold(0, |bits, age| bits | 1 << age);
        if masks.insert(mask) {
            let all: Vec<_> = step.turns().map(|(p, k)| (p.no, k)).collect();
            for (age, range) in [0..5, 5..10, 10..16].into_iter().enumerate() {
                if let Some(w) = &step.0[age] {
                    assert!(all.iter().filter(|(no, _)| *no == w.chunk.no).map(|(_, k)| *k).eq(range));
                }
            }
            let cut = |from, to| {
                let mut work = step.0.clone();
                for w in work[..3].iter_mut().flatten() {
                    let count = |end| all[..end].iter().filter(|(no, _)| *no == w.chunk.no).count() as u8;
                    w.end = w.first + count(to);
                    w.first += count(from);
                }
                if from > 0 { work[3..].fill(None); }
                work
            };
            for from in 0..all.len() {
                let mut start = flight.clone();
                if from > 0 { start.advance(&cut(0, from)).unwrap(); }
                for to in from + 1..=all.len() {
                    let work = cut(from, to);
                    let run = Overlap(&work);
                    assert!(run.turns().map(|(p, k)| (p.no, k)).eq(all[from..to].iter().copied()));
                    let due = all.iter().enumerate().filter_map(|(i, &(no, k))| {
                        let answer = (i + 1).min(all.len() - 1);
                        ((from..to).contains(&answer) && (1..=13).contains(&k)).then_some((no, k))
                    });
                    assert!(run.replies().map(|(p, k)| (p.no, k)).eq(due), "ages {mask}, {from}..{to}");
                    let mut after = start.clone();
                    after.advance(&work).unwrap();
                    if to < all.len() { after.advance(&cut(to, all.len())).unwrap(); }
                }
            }
        }
        flight.advance(step.0).unwrap();
        if cancel && mask == 1 { assert!(desk.leave(chat)); }
        desk.done(order.piece(), vec![]);
    }
    masks
}

#[test]
fn interruptions_and_departure() {
    for n in [2, 3] {
        let model = if n == 3 {
            DeepSeekV41::three_stages()
        } else {
            DeepSeekV41 { stages: vec![Layers { count: 20, full_ms: 30.0 }, Layers { count: 20, full_ms: 34.0 }], lag: vec![2], ending: desk::Ending::Exact, lends: false }
        };
        let mut desk = Desk::new(model, Settings { slots: 3, longest: Pos(524288), company_us: 60_000_000 });
        let mut flight = Pipeline::new(n).unwrap();
        let writer = desk.arrive(ask(1), Time(0)).unwrap();
        let first = desk.next(Time(0)).unwrap();
        desk.done(first.piece(), vec![Said { words: vec![Word(734)], logs: None, drafts: Rows(5) }]);
        let reader = desk.arrive(ask(6820), Time(1)).unwrap();
        let mut left = false;
        let mut overlap = false;
        let mut held = false;
        let mut moves = 0;
        while let Some(order) = desk.next(Time(2)) {
            match &order {
                Order::Write { rounds, .. } => {
                    assert_eq!(rounds[0].rows, Rows(6));
                    assert!(desk.leave(writer));
                    assert!(desk.done(order.piece(), vec![Said { words: vec![Word(33)], logs: None, drafts: Rows(5) }]).is_empty());
                }
                Order::Part { work, .. } => {
                    if let [Some(x), Some(y), ..] = &work[..]
                        && y.first == 0 && x.end < x.of
                    {
                        // A landing still belongs to the previous chunk at
                        // entry. The one behind it cannot finish on this tick.
                        let mut bad = work.clone();
                        bad[0].as_mut().unwrap().end = x.of;
                        assert!(flight.clone().advance(&bad).is_err(), "reused a live landing");
                        held = true;
                    }
                    if !left && work.iter().flatten().count() >= 2 {
                        let mut bad = work.clone();
                        bad.swap(0, 1);
                        assert!(flight.clone().advance(&bad).is_err());
                        overlap = true;
                        assert!(desk.leave(reader));
                        left = true;
                    }
                    moves += flight.advance(work).unwrap();
                    assert!(order.answers().is_empty());
                    assert!(desk.done(order.piece(), vec![]).is_empty());
                }
                _ => panic!("expected one part per stage"),
            }
        }
        assert!(left && overlap && held && moves >= 2 * (n - 1));
        assert!(flight.empty() && desk.is_idle());
    }
}

#[test]
fn three_chunks_feed_two_stages_in_order() {
    for stop in [false, true] {
        let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: 3, longest: Pos(524288), company_us: 0 });
        let mut pipeline = Pipeline::new(3).unwrap();
        let chat = desk.arrive(ask(42667), Time(0)).unwrap();
        let mut counts = [0; 5];
        let mut tick = 0;
        while let Some(desk::Command::Pass(order)) = desk.next_pipeline(Time(1)) {
            match &order {
                Order::Part { work, out, .. } => {
                    assert_eq!(work.len(), 5);
                    assert_eq!(*out, work[4].as_ref().map(|w| w.chunk.no));
                    for (age, w) in work.iter().enumerate() {
                        if let Some(w) = w {
                            assert_eq!(w.chunk.from.0, (tick - age as u32) * 4092);
                            assert_eq!((w.first, w.end), [(0,5),(5,10),(10,16),(0,7),(0,1)][age]);
                            counts[age] += 1;
                            let mut spoiled = work.clone();
                            spoiled[age].as_mut().unwrap().first += 1;
                            assert!(pipeline.clone().advance(&spoiled).is_err());
                        }
                    }
                    if tick == 1 {
                        // A5 must precede B0. Both chunks still start at the right
                        // piece, but P would answer A5 before X had asked it.
                        let mut skipped = work.clone();
                        skipped[1].as_mut().unwrap().end = 5;
                        skipped[0].as_mut().unwrap().end = 1;
                        assert!(pipeline.clone().advance(&skipped).is_err(), "answered a skipped question");
                    }
                    if tick == 4 {
                        let mut missing = work.clone();
                        missing[3] = None;
                        assert!(pipeline.clone().advance(&missing).is_err());
                        if stop { assert!(desk.leave(chat)); }
                    }
                    pipeline.advance(work).unwrap();
                    tick += 1;
                }
                Order::Read { .. } => {
                    assert!(pipeline.empty());
                    if !order.answers().is_empty() { break; }
                }
                _ => panic!("unexpected write"),
            }
            desk.done(order.piece(), vec![]);
        }
        let served = if stop { 5 } else { 30 };
        assert_eq!(counts, [served; 5]);
        assert_eq!(tick, served + 4);
        assert!(pipeline.empty());
        if stop { assert!(desk.is_idle()); }
    }
}

/// One chat writes while another one's long prompt is read. The shared run goes on: one piece on the first board, then the writer's round. When the writer has gone the
/// boards take whole turns again, from the piece on at which they were.
#[test]
fn a_writer_goes_between_the_pieces_of_a_shared_run() {
    use std::collections::{BTreeMap, VecDeque};
    // 32,769 words are seven chunks of 4,092 and the end.
    let (words, shared) = (32_769, 7);
    for rounds in [usize::MAX, 20, 40, 60, 75] {
        let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: 3, longest: Pos(524288), company_us: 60_000_000 });
        let mut pipeline = Pipeline::new(3).unwrap();
        let said = |word| Said { words: vec![Word(word)], logs: None, drafts: Rows(5) };
        let mut question = ask(1);
        question.question.most = Rows(20_000);
        let writer = desk.arrive(question, Time(0)).unwrap();
        let Some(desk::Command::Pass(first)) = desk.next_pipeline(Time(0)) else { panic!("no first word") };
        desk.done(first.piece(), vec![said(734)]);
        let reader = desk.arrive(ask(words / 3), Time(1)).unwrap();

        // Of each chunk the parts that each board did, in their sequence.
        let mut done: BTreeMap<u64, [Vec<u8>; 3]> = BTreeMap::new();
        let mut depths = BTreeMap::new();
        let (mut line, mut written, mut last_was_part, mut in_run, mut wrong) = (VecDeque::<Order>::new(), 0, false, 0, 0);
        let (mut reading, mut beside) = (false, 0);
        let (mut asked, mut replied, mut waits, mut late) = (VecDeque::new(), std::collections::BTreeSet::new(), 0, 0);
        let mut answered = false;
        while !answered {
            while let Some(desk::Command::Pass(order)) = desk.next_pipeline(Time(2)) {
                if let Order::Part { work, out, .. } = &order {
                    reading = !work.iter().flatten().any(|w| *out == Some(w.chunk.no) && w.chunk.last.is_some());
                    let writes = written < rounds;
                    assert!(!writes || order.is_short(), "a writer waits for more than one piece");
                    assert!(!(writes && last_was_part), "two parts without a round between them");
                    let first = if work.len() == 5 { 3 } else { 1 };
                    if work.len() == 5 {
                        in_run += 1;
                        let busy = |w: &Option<desk::Work>| w.as_ref().is_some_and(|w| w.first < w.end);
                        assert!(!writes || work[..3].iter().any(busy), "the first board stands idle in a shared run");
                        // The last board answers every question once, in the sequence in which they are asked, and before the first board needs the answer: for a chunk's next piece. The first piece
                        // and the last two ask nothing.
                        let step = desk::Overlap::of(&order).unwrap();
                        asked.extend(step.turns().map(|(p, piece)| (p.no.0, piece)).filter(|&(_, piece)| piece != 0 && piece < 14));
                        let replies: Vec<_> = step.replies().map(|(p, piece)| (p.no.0, piece)).collect();
                        for (no, piece) in step.turns().map(|(p, piece)| (p.no.0, piece)).filter(|&(_, piece)| piece > 1 && piece < 15) {
                            let before = (no, piece - 1);
                            assert!(replied.contains(&before) || replies.contains(&before), "chunk {no} goes on with piece {piece} and nobody answers for it");
                            waits += usize::from(!replied.contains(&before) && order.is_short());
                        }
                        // A writer's round behind this piece finds the last board free: it does not wait for a question of the piece itself.
                        let of_this = step.turns().map(|(p, piece)| (p.no.0, piece)).filter(|one| replies.contains(one)).count();
                        late += usize::from(writes && of_this > 0);
                        for one in replies {
                            assert_eq!(asked.pop_front(), Some(one), "an answer out of turn");
                            replied.insert(one);
                        }
                        for age in 0..3 {
                            let Some(w) = &work[age] else { continue };
                            let (mut lost, mut moved) = (work.clone(), work.clone());
                            lost[age] = None;
                            let one = moved[age].as_mut().unwrap();
                            (one.first, one.end) = if w.first < w.end { (w.first + 1, w.end.max(w.first + 1)) } else { (w.first.wrapping_sub(1), w.end) };
                            // Of a chunk that comes in with this order nobody knows yet.
                            for bad in [Some(moved), depths.contains_key(&w.chunk.no.0).then_some(lost)].into_iter().flatten() {
                                assert!(pipeline.clone().advance(&bad).is_err(), "took {bad:?}");
                                wrong += 1;
                            }
                        }
                    }
                    pipeline.advance(work).unwrap();
                    for (at, w) in work.iter().enumerate().filter_map(|(at, w)| Some((at, w.as_ref()?))) {
                        assert_eq!(w.chunk.chat, reader);
                        depths.insert(w.chunk.no.0, w.chunk.depth);
                        done.entry(w.chunk.no.0).or_default()[(at + 1).saturating_sub(first)].extend(w.first..w.end);
                    }
                    last_was_part = true;
                } else {
                    if let Order::Write { rounds, .. } = &order {
                        assert_eq!(rounds[0].beside_prompt, reading, "a round knows whether pieces go beside it");
                        beside += usize::from(reading);
                    }
                    last_was_part = false;
                }
                line.push_back(order);
            }
            let order = line.pop_front().expect("the desk stands still");
            let answers = order.answers().iter().map(|_| said(33)).collect();
            for got in desk.done(order.piece(), answers) {
                answered |= got.chat == reader;
                if got.chat == writer && matches!(order, Order::Write { .. }) {
                    written += 1;
                    if written == rounds {
                        assert!(desk.leave(writer));
                    }
                }
            }
        }
        for (at, (no, boards)) in done.iter().enumerate() {
            if at < shared {
                assert_eq!(depths[no], desk::Depth::First { layers: 21 });
                let all = |n: u8| (0..n).collect::<Vec<_>>();
                assert_eq!(*boards, [all(16), all(7), all(1)], "chunk {no} at {rounds}");
            }
        }
        assert!(done.len() >= shared && wrong > 20);
        assert!(asked.is_empty(), "questions that nobody answers: {asked:?}");
        // Only while one chunk is alone on the first board, at the two ends of the run, does it need an answer in the very next piece: 3 and 4 of them. And only the first two
        // turns end with a question that has to be answered at once.
        assert!(waits <= 7 && late <= 2, "{waits} pieces wait for an answer of their own order, {late} rounds for a question");
        // The writer's first round went out before the prompt came in.
        assert!(beside + 1 >= rounds.min(shared * 16), "{beside} of {rounds}");
        if rounds == usize::MAX {
            assert_eq!(in_run, shared * 16, "a piece an order");
        } else {
            assert!(in_run < shared * 16, "whole turns once nobody writes");
        }
        assert!(pipeline.empty());
    }
}
