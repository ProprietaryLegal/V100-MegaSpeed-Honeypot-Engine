// SPDX-License-Identifier: Apache-2.0
//! DeepSeek's staged desk with public inputs, including the two publisher cut cases.
use desk::*;

const WE: [Word; 3] = [Word(2581), Word(270), Word(9637)];

fn ask(words: &[Word], most: u32) -> Ask {
    let question = Question {
        prompt: words.into(),
        most: Rows(most),
        ends: [].into(),
        draw: Draw::Greedy,
        more: None,
    };
    Ask {
        question,
        alone: false,
        every_row: false,
    }
}

fn desk() -> Desk<DeepSeekV41> {
    Desk::new(
        DeepSeekV41::three_stages(),
        Settings {
            slots: 4,
            longest: Pos(524288),
            company_us: 60_000_000,
        },
    )
}

fn word(id: u32) -> Said<Rows> {
    Said {
        words: vec![Word(id)],
        logs: None,
        drafts: Rows(0),
    }
}

#[test]
fn the_short_kernel_fits_one_part_on_each_board() {
    let model = DeepSeekV41::three_stages();
    let parts = |n| {
        model
            .next_chunk(&Reading {
                at: Pos::ZERO,
                began: Pos::ZERO,
                end: Pos(n),
                every_row: false,
                from_edge: true,
            })
            .parts
    };
    // Even all three stages of a six-row round take 14.32 ms, within one 30 ms part.
    for n in 1..=6 {
        assert_eq!(parts(n), [1, 1, 1]);
    }
    // At seven the large kernel still pays its 4 ms per layer. 56, 56, 48 ms.
    assert_eq!(parts(7), [2, 2, 2]);
}

#[test]
fn three_words_next_to_a_writer_take_four_ticks_including_the_transfer() {
    let mut desk = desk();
    let writer = desk.arrive(ask(&WE[..2], 64), Time(0)).unwrap();
    let initial = desk.next(Time(0)).unwrap();
    assert_eq!(initial.answers(), [writer]);
    desk.done(initial.piece(), vec![word(124138)]);
    let short = desk.arrive(ask(&WE, 1), Time(1)).unwrap();
    let mut path = Vec::new();
    let mut writes = 0;
    // From the two link lags. X at 0, Y at 1, P at 1 + 2. Nothing may be
    // given to P in tick 2. RULES section 5 also owes the already-ready
    // writer one turn at the start, then one between each pair of ticks.
    loop {
        let order = desk
            .next(Time(1))
            .expect("writer or short read must advance");
        let answers = order.answers();
        match &order {
            Order::Part { work, .. } => {
                assert_eq!(writes, path.len() + 1);
                let active: Vec<_> = work
                    .iter()
                    .enumerate()
                    .filter_map(|(b, p)| {
                        let w = p.as_ref()?;
                        assert_eq!(w.chunk.chat, short);
                        Some(b)
                    })
                    .collect();
                path.push(active);
            }
            Order::Write { .. } => {
                assert_eq!(answers, [writer]);
                writes += 1;
            }
            _ => panic!("short reader bypassed the writer"),
        }
        let replies = answers
            .iter()
            .map(|&chat| {
                if chat == short {
                    word(107300)
                } else {
                    word(124138)
                }
            })
            .collect();
        let got = desk.done(order.piece(), replies);
        if answers.contains(&short) {
            assert_eq!(got[0].words, [Word(107300)]);
            assert_eq!(got[0].finish, Some(Finish::Length));
            break;
        }
    }
    assert_eq!(path, [vec![0], vec![1], vec![], vec![2]]);
    assert_eq!(writes, 4);
}

// The public "We the People", as twelve V100s wrote it on 29 December 2026.
// Replay one token per receipt to check the desk's boundaries, not inference.
const FULL: [u32; 24] = [
    16, 1350, 477, 260, 8589, 294, 30894, 14, 790, 579, 477, 990, 260, 8589, 294, 8384, 16, 1350,
    1309, 304, 10920, 1132, 29703, 305,
];

#[test]
fn four_slots_really_fill_and_the_other_four_wait() {
    use std::collections::{BTreeMap, VecDeque};
    let mut desk = desk();
    for n in 1..=8 {
        let mut q = ask(&WE, 24);
        if n == 3 {
            q.question.ends = [Word(477)].into();
        }
        assert_eq!(desk.arrive(q, Time(0)).unwrap(), ChatNo(n));
    }
    let mut live = BTreeMap::new();
    let mut peak = 0;
    let mut counts = [0; 8];
    let mut next = ChatNo(1);
    let mut queue = VecDeque::new();
    let mut finished = Vec::new();
    loop {
        while let Some(Command::Pass(o)) = desk.next_pipeline(Time(1)) {
            let entering = match &o {
                Order::Read { chunks, .. } => match &chunks[..] {
                    [Chunk::Read(p)] => Some(p),
                    _ => panic!("one reader"),
                },
                Order::Part { work, .. } => {
                    work[0].as_ref().filter(|w| w.first == 0).map(|w| &w.chunk)
                }
                Order::Write { rounds, .. } => {
                    let r = &rounds[0];
                    assert_eq!(live[&r.slot], r.chat);
                    assert_eq!(
                        r.from.0 as usize,
                        WE.len() + counts[r.chat.0 as usize - 1] - 1
                    );
                    None
                }
                Order::Guess { .. } | Order::See { .. } => panic!("only a writer alone is guessed on for, and nobody shows a picture"),
            };
            if let Some(p) = entering {
                assert_eq!(p.chat, next);
                assert_eq!(p.start, Some(Start::Empty));
                assert!(p.slot.0 < 4 && live.insert(p.slot, p.chat).is_none());
                peak = peak.max(live.len());
                next.0 += 1;
            }
            queue.push_back(o);
        }
        let Some(o) = queue.pop_front() else { break };
        let replies = o
            .answers()
            .iter()
            .map(|n| word(FULL[counts[n.0 as usize - 1]]))
            .collect();
        for got in desk.done(o.piece(), replies) {
            let n = &mut counts[got.chat.0 as usize - 1];
            assert_eq!(got.words, [Word(FULL[*n])]);
            *n += 1;
            if let Some(end) = got.finish {
                assert_eq!(
                    end,
                    if got.chat == ChatNo(3) {
                        Finish::EndWord(Word(477))
                    } else {
                        Finish::Length
                    }
                );
                live.retain(|_, owner| *owner != got.chat);
                finished.push(got.chat);
            }
        }
    }
    assert_eq!(peak, 4);
    assert_eq!(counts, [24, 24, 3, 24, 24, 24, 24, 24]);
    assert_eq!(finished.len(), 8);
    assert!(live.is_empty() && desk.is_idle());
}

#[test]
fn a_fourth_can_start_while_three_write_on_the_two_cut_stages() {
    use std::collections::VecDeque;
    let policy = DeepSeekV41 {
        stages: vec![
            Layers {
                count: 2,
                full_ms: 29.,
            },
            Layers {
                count: 1,
                full_ms: 30.,
            },
        ],
        lag: vec![1],
        ending: desk::Ending::Exact,
        lends: false,
    };
    let mut d = Desk::new(
        policy,
        Settings {
            slots: 4,
            longest: Pos(256),
            company_us: 60_000_000,
        },
    );
    let mut queue = VecDeque::new();
    let mut count = [0; 4];
    for n in 1..=3 {
        assert_eq!(d.arrive(ask(&WE, 4), Time(0)).unwrap(), ChatNo(n));
    }
    let mut fourth = None;
    let mut now = Time(1);
    loop {
        while let Some(o) = d.next(now) {
            queue.push_back(o);
        }
        let Some(o) = queue.pop_front() else { break };
        let words = o
            .answers()
            .iter()
            .map(|n| word(FULL[count[n.0 as usize - 1]]))
            .collect();
        for got in d.done(o.piece(), words) {
            count[got.chat.0 as usize - 1] += 1;
        }
        now.0 += 1;
        if fourth.is_none() && count[..3].iter().all(|&n| n > 0) {
            assert!(count[..3].iter().all(|&n| n < 4), "{count:?}");
            fourth = Some(d.arrive(ask(&WE, 1), now).unwrap());
        }
    }
    assert_eq!(fourth, Some(ChatNo(4)));
    assert_eq!(count, [4, 4, 4, 1]);
    assert!(d.is_idle());
}

// An admission, one contiguous assisted run, and the hand-priced
// remainder. Every slot gets its own view of the public cut words.
fn long_question(n: usize, most: u32) -> Ask {
    let mut q = ask(&WE, most);
    q.question.prompt = WE.into_iter().cycle().take(n).collect();
    q
}

fn admission(order: &Order) -> Option<&Prompt> {
    match order {
        Order::Read { chunks, .. } => match &chunks[..] {
            [Chunk::Read(p)] => Some(p),
            _ => panic!("expected a staged read"),
        },
        Order::Part { work, .. } => work[0].as_ref().filter(|w| w.first == 0).map(|w| &w.chunk),
        Order::Write { .. } | Order::Guess { .. } | Order::See { .. } => None,
    }
}

#[test]
fn simultaneous_long_reads_keep_the_assist_and_finish_in_order() {
    use std::collections::VecDeque;

    for (len, full, rest) in [
        (8192, 1, &[2244, 1280, 576][..]),
        (32768, 7, &[1564, 1216, 896, 448]),
        (131072, 31, &[1660, 1216, 896, 448]),
    ] {
        for count in [2, 3, 4, 8] {
            let mut d = Desk::new(
                DeepSeekV41::three_stages(),
                Settings {
                    slots: 8,
                    longest: Pos(270336),
                    company_us: 60_000_000,
                },
            );
            let ids: Vec<_> = (0..count)
                .map(|k| {
                    let mut q = long_question(len, 1024);
                    if k == 1 {
                        q.question.ends = [Word(124138)].into();
                    }
                    d.arrive(q, Time(k as u64)).unwrap()
                })
                .collect();
            let mut flights: VecDeque<Order> = VecDeque::new();
            let mut next = 0;
            let mut starts = Vec::new();
            let mut mixed = 0;
            let mut assists = vec![0; count];
            let mut cuts = vec![vec![]; count];
            let mut written = vec![0; count];
            let mut first = Vec::new();
            let mut waiting_for_round = Vec::new();
            let mut now = Time(10);
            loop {
                while let Some(Command::Pass(o)) = d.next_pipeline(now) {
                    if let Some(p) = admission(&o) {
                        let k = p.chat.0 as usize - 1;
                        assert_eq!(p.slot, SlotNo(k as u8));
                        assert_eq!(p.no, ChunkNo(next + 1));
                        next += 1;
                        assert_eq!(p.from.0, cuts[k].iter().sum::<u32>());
                        cuts[k].push(p.rows.0);
                        if p.from == Pos::ZERO {
                            if k > 0 {
                                assert!(
                                    flights
                                        .iter()
                                        .filter_map(admission)
                                        .any(|old| old.chat == ids[k - 1]),
                                    "X waited for all prior boards at {len}/{k}"
                                );
                            }
                            assert_eq!(p.start, Some(Start::Empty));
                            starts.push(p.chat);
                        }
                    }
                    if let Some(step) = Overlap::of(&o) {
                        assert!(first.is_empty());
                        let mut chats = step.0.iter().flatten().map(|w| w.chunk.chat);
                        let owner = chats.next().unwrap();
                        assert!(chats.all(|chat| chat == owner));
                        if step.0[0].is_some() {
                            assists[owner.0 as usize - 1] += 1;
                        }
                    }
                    if let Order::Part { work, .. } = &o
                        && work.len() == 3
                    {
                        let active: Vec<_> = work.iter().flatten().map(|w| &w.chunk).collect();
                        if active.len() > 1 {
                            mixed += 1;
                            for pair in active.windows(2) {
                                assert_ne!(pair[0].slot, pair[1].slot);
                                assert_ne!(pair[0].no.0 % 3, pair[1].no.0 % 3);
                            }
                        }
                        assert!(
                            waiting_for_round.is_empty(),
                            "missed a writer before the next pass"
                        );
                    }
                    if let Order::Write { rounds, .. } = &o {
                        let round = &rounds[0];
                        let k = round.chat.0 as usize - 1;
                        assert_eq!(round.slot, SlotNo(k as u8));
                        assert_eq!(round.from, Pos(len as u32 + written[k]));
                        written[k] += 1;
                        waiting_for_round.retain(|&chat| chat != round.chat);
                    }
                    flights.push_back(o);
                }
                let Some(o) = flights.pop_front() else { break };
                let replies = o
                    .answers()
                    .iter()
                    .map(|&chat| {
                        if chat == ids[1] {
                            word(124138)
                        } else {
                            word(107300)
                        }
                    })
                    .collect();
                for got in d.done(o.piece(), replies) {
                    if !matches!(o, Order::Write { .. }) {
                        first.push(got.chat);
                        if got.chat == ids[1] {
                            assert_eq!(got.finish, Some(Finish::EndWord(Word(124138))));
                        } else {
                            waiting_for_round.push(got.chat);
                        }
                    } else if first.len() == count {
                        assert!(d.leave(got.chat));
                    }
                }
                now.0 += 10_000;
            }
            assert_eq!(starts, ids);
            assert_eq!(first, ids);
            // The boards are free for the first chat's first chunk. Those of the others go over X beside the end of the chat before.
            let first = if full >= 5 { full } else { full - 1 };
            assert_eq!(assists, [vec![first], vec![full - 1; count - 1]].concat());
            assert!(mixed >= count - 1, "the last pieces missed each other");
            for seen in cuts {
                assert_eq!(seen, [vec![4092; full], rest.to_vec()].concat());
            }
            assert!(d.is_idle());
        }
    }
}

#[test]
fn a_short_waiter_precedes_a_long_prompt_even_in_an_open_run() {
    for late in [false, true] {
        let mut d = desk();
        let first = d.arrive(long_question(32768, 1), Time(0)).unwrap();
        let second = d.arrive(long_question(32768, 1), Time(1)).unwrap();
        if late {
            for tick in 0..4 {
                let Some(Command::Pass(o)) = d.next_pipeline(Time(2)) else {
                    panic!("stalled")
                };
                assert_eq!(admission(&o).unwrap().chat, first);
                assert!(Overlap::of(&o).is_some(), "chunk {tick} without board P's help");
                d.done(o.piece(), vec![]);
            }
        }
        let short = d.arrive(ask(&WE, 1), Time(3)).unwrap();
        let mut replies = Vec::new();
        let mut drained = 0;
        let mut short_entered = false;
        while let Some(Command::Pass(o)) = d.next_pipeline(Time(4)) {
            if replies.is_empty()
                && let Some(step) = Overlap::of(&o)
            {
                assert!(step.0[0].is_none());
                drained += 1;
            }
            if !short_entered
                && let Some(p) = admission(&o)
            {
                assert_eq!(p.chat, short);
                short_entered = true;
            }
            let said = o.answers().iter().map(|_| word(107300)).collect();
            replies.extend(d.done(o.piece(), said).into_iter().map(|g| g.chat));
        }
        assert!(short_entered);
        assert_eq!(replies, [short, first, second]);
        // Only the two non-empty Board-X Overlap turns drain; Board X does not sit idle for Y and P.
        assert_eq!(drained, if late { 2 } else { 0 });
        assert!(d.is_idle());
    }
}

#[test]
fn the_minute_never_slows_a_new_solitary_read() {
    let mut d = desk();
    d.arrive(ask(&WE, 1), Time(0)).unwrap();
    d.arrive(ask(&WE[..2], 1), Time(0)).unwrap();
    while let Some(Command::Pass(o)) = d.next_pipeline(Time(0)) {
        d.done(
            o.piece(),
            o.answers().iter().map(|_| word(107300)).collect(),
        );
    }
    assert!(d.is_idle());
    d.arrive(long_question(131072, 1), Time(2_000_000)).unwrap();
    let mut shared = 0;
    while let Some(Command::Pass(o)) = d.next_pipeline(Time(2_000_001)) {
        if let Some(step) = Overlap::of(&o) {
            shared += usize::from(step.0[0].is_some());
        } else {
            assert!(matches!(o, Order::Read { .. }), "company had already left");
        }
        d.done(
            o.piece(),
            o.answers().iter().map(|_| word(107300)).collect(),
        );
    }
    assert_eq!(shared, 31);
    assert!(d.is_idle());
}

#[test]
fn a_later_reader_enters_during_the_older_ending() {
    for most in [1, 64] {
        let mut d = desk();
        let a = d.arrive(long_question(32768, most), Time(0)).unwrap();
        let b = d.arrive(long_question(65536, 1), Time(2_000_000)).unwrap();
        let mut first = None;
        let mut crossed = false;
        let mut shared = [0, 0];
        let mut writer = false;
        let mut writer_owed = false;
        while let Some(Command::Pass(o)) = d.next_pipeline(Time(2_000_001)) {
            if let Some(step) = Overlap::of(&o) {
                assert!(!writer || o.is_short(), "writer behind a full shared tick");
                if let Some(w) = &step.0[0] {
                    shared[w.chunk.chat.0 as usize - 1] += 1;
                }
            }
            if let Some(p) = admission(&o)
                && p.chat == b
                && p.start.is_some()
            {
                let Order::Part { work, .. } = &o else {
                    panic!("next X missed older Y")
                };
                assert_eq!(work[1].as_ref().unwrap().chunk.chat, a);
                assert_ne!(work[1].as_ref().unwrap().chunk.no.0 % 3, p.no.0 % 3);
                crossed = true;
            }
            if matches!(o, Order::Write { .. }) {
                writer_owed = false;
            } else if writer {
                assert!(!writer_owed);
                writer_owed = true;
            }
            let got = d.done(
                o.piece(),
                o.answers().iter().map(|_| word(107300)).collect(),
            );
            if let Some(g) = got.first() {
                if first.is_none() {
                    first = Some(g.chat);
                    writer = most > 1;
                    writer_owed = writer;
                }
                if g.chat == a && g.finish.is_some() {
                    writer = false;
                }
            }
        }
        assert_eq!(first, Some(a));
        assert!(crossed && d.is_idle());
        assert_eq!(shared[0], 7);
        if most == 1 {
            assert_eq!(shared[1], 14);
        }
    }
}

#[test]
fn waiting_short_question_takes_the_next_slot_beside_a_writer() {
    let mut d = desk();
    d.arrive(ask(&WE, 16), Time(0)).unwrap();
    let Some(Command::Pass(o)) = d.next_pipeline(Time(0)) else {
        panic!("no first word")
    };
    d.done(o.piece(), vec![word(107300)]);
    d.arrive(long_question(32768, 1), Time(1)).unwrap();
    let short = d.arrive(ask(&WE[..2], 1), Time(1)).unwrap();
    let Some(Command::Pass(write @ Order::Write { .. })) = d.next_pipeline(Time(1)) else {
        panic!("round owed")
    };
    d.done(write.piece(), vec![word(124138)]);
    // It is read in one go, before the long one begins.
    let Some(Command::Pass(read @ Order::Read { .. })) = d.next_pipeline(Time(2)) else {
        panic!("a short question waits")
    };
    assert_eq!(read.answers(), [short]);
}

#[test]
fn a_departing_prefix_must_clear_all_four_ages_before_another_import() {
    let mut d = desk();
    let a = d.arrive(long_question(32768, 1), Time(0)).unwrap();
    let b = d.arrive(long_question(32768, 1), Time(1)).unwrap();
    for id in 1..=5 {
        let Some(Command::Pass(o)) = d.next_pipeline(Time(2)) else {
            panic!("missing prefix")
        };
        let p = admission(&o).unwrap();
        assert_eq!((p.chat, p.slot, p.no), (a, SlotNo(0), ChunkNo(id)));
        assert!(Overlap::of(&o).is_some());
        d.done(o.piece(), vec![]);
    }
    assert!(d.leave(a));
    // Chunk 1 left with the fifth turn. Chunks 2..5 still need their fifth age.
    for id in 2..=5 {
        let Some(Command::Pass(o)) = d.next_pipeline(Time(3)) else {
            panic!("lost an age")
        };
        let step = Overlap::of(&o).expect("started another prefix before P finished");
        assert!(step.0[0].is_none());
        let last = &step.0[4].as_ref().unwrap().chunk;
        assert_eq!((last.chat, last.slot, last.no), (a, SlotNo(0), ChunkNo(id)));
        d.done(o.piece(), vec![]);
    }
    let mut shared = 0;
    let mut got = Vec::new();
    let mut starts = Vec::new();
    while let Some(Command::Pass(o)) = d.next_pipeline(Time(4)) {
        if let Some(p) = admission(&o) {
            assert_eq!(p.chat, b);
            if let Some(start) = p.start {
                starts.push((start, p.from, p.slot));
            }
            shared += usize::from(Overlap::of(&o).is_some());
        }
        got.extend(d.done(
            o.piece(),
            o.answers().iter().map(|_| word(107300)).collect(),
        ));
    }
    assert_eq!(starts, [(Start::Empty, Pos::ZERO, SlotNo(0))]);
    assert_eq!(shared, 7);
    assert_eq!(got.len(), 1);
    assert_eq!((got[0].chat, got[0].finish), (b, Some(Finish::Length)));
    assert!(d.is_idle());
}

#[test]
fn every_row_keeps_its_own_long_final_pass_in_fifo_order() {
    let mut d = desk();
    let first = d.arrive(long_question(32768, 64), Time(0)).unwrap();
    let mut full = long_question(32768, 64);
    full.every_row = true;
    let second = d.arrive(full, Time(1)).unwrap();
    let mut first_words = Vec::new();
    while let Some(Command::Pass(o)) = d.next_pipeline(Time(2)) {
        if let Some(p) = admission(&o)
            && p.chat == second
        {
            assert_eq!(p.depth, Depth::All);
            if p.last.is_some() {
                assert_eq!(p.rows, Rows(1024));
            }
        }
        if !matches!(o, Order::Write { .. }) {
            first_words.extend(o.answers());
        }
        d.done(
            o.piece(),
            o.answers().iter().map(|_| word(107300)).collect(),
        );
    }
    assert_eq!(first_words, [first, second]);
    assert!(d.is_idle());
}

#[test]
fn pending_restore_or_alone_at_head_keeps_its_offer_and_order() {
    for with_short in [false, true] {
        let mut d = desk();
        let long = d.arrive(long_question(32768, 1), Time(0)).unwrap();
        let offer = Offer {
            entry: EntryNo(7),
            at: Pos(8184),
            of: Save::Place,
            memory: Memory::saved(Ring { from: Pos(8184 - 256), end: Pos(8184) }),
        };
        d.offer(long, Some(offer));
        let short = with_short.then(|| d.arrive(ask(&WE, 1), Time(1)).unwrap());
        let Some(Command::Pass(first)) = d.next_pipeline(Time(2)) else {
            panic!("expected restored long prompt");
        };
        let p = admission(&first).expect("first order admits a prompt");
        assert_eq!(p.chat, long, "with_short={with_short}: short must not pass a pending restore");
        assert_eq!(
            p.start,
            Some(Start::Store { at: Pos(8184), entry: EntryNo(7), of: Save::Place }),
            "with_short={with_short}: pending restore offer was dropped",
        );
        assert_eq!(p.from, Pos(8184));
        if let Some(short) = short {
            // Confirm both chats still finish cleanly.
            d.done(first.piece(), vec![]);
            let mut finished = vec![];
            while let Some(Command::Pass(o)) = d.next_pipeline(Time(3)) {
                let said = o.answers().iter().map(|_| word(107300)).collect();
                finished.extend(d.done(o.piece(), said).into_iter().map(|g| g.chat));
            }
            assert!(finished.contains(&long) && finished.contains(&short));
            assert!(d.is_idle());
        }
    }

    // An exclusive (`alone`) request at the head is also refused by `staged_entry`
    // and handed off to `next_command`, never passed by a short waiter behind it.
    let mut d = desk();
    let mut exclusive = long_question(32768, 1);
    exclusive.alone = true;
    let alone = d.arrive(exclusive, Time(0)).unwrap();
    let short = d.arrive(ask(&WE, 1), Time(1)).unwrap();
    let Some(Command::Pass(first)) = d.next_pipeline(Time(2)) else {
        panic!("expected exclusive prompt");
    };
    let p = admission(&first).expect("first order admits alone prompt");
    assert_eq!(p.chat, alone, "short question must not pass an exclusive request");
    assert!(Overlap::of(&first).is_none(), "alone prompt must go through next_command, not Overlap");
    d.done(first.piece(), vec![]);
    let mut finished = vec![];
    while let Some(Command::Pass(o)) = d.next_pipeline(Time(3)) {
        if let Some(p) = admission(&o) && !finished.contains(&alone) {
            assert_eq!(p.chat, alone, "short must not enter while alone prompt is still running");
        }
        let said = o.answers().iter().map(|_| word(107300)).collect();
        finished.extend(d.done(o.piece(), said).into_iter().map(|g| g.chat));
    }
    assert_eq!(finished, [alone, short]);
    assert!(d.is_idle());
}

#[test]
fn shared_run_keeps_overlap_when_no_slot_is_free_for_short_waiter() {
    let mut d = Desk::new(
        DeepSeekV41::three_stages(),
        Settings { slots: 2, longest: Pos(524288), company_us: 60_000_000 },
    );
    let long = d.arrive(long_question(40_960, 1), Time(0)).unwrap();
    // `blocker` is short admission #1 and stays writing in slot 0.
    let blocker = d.arrive(ask(&WE, 2000), Time(0)).unwrap();
    let mut blocker_writes = false;
    while !blocker_writes {
        let Some(Command::Pass(o)) = d.next_pipeline(Time(1)) else { panic!("stalled") };
        let said = o.answers().iter().map(|_| word(107300)).collect();
        for got in d.done(o.piece(), said) {
            if got.chat == blocker {
                blocker_writes = true;
            }
        }
    }
    // Seven more short questions (total 8) hit the fairness bound so `long` is due for slot 1.
    for k in 0..7u64 {
        let s = d.arrive(ask(&WE, 1), Time(2 + k)).unwrap();
        let mut s_done = false;
        while !s_done {
            let Some(Command::Pass(o)) = d.next_pipeline(Time(10 + k)) else { panic!("stalled") };
            let said = o.answers().iter().map(|_| word(107300)).collect();
            for got in d.done(o.piece(), said) {
                if got.chat == s {
                    s_done = true;
                }
            }
        }
    }
    // Queue a short question at the door; once `long` takes slot 1, all 2 slots are occupied
    // and `queued_short` cannot enter, so `long` must still use Overlap.
    let queued_short = d.arrive(ask(&WE, 1), Time(30)).unwrap();
    let mut saw_overlap = false;
    let mut long_done = false;
    let mut short_done = false;
    while !long_done {
        let Some(Command::Pass(o)) = d.next_pipeline(Time(31)) else { panic!("stalled") };
        if Overlap::of(&o).is_some() {
            saw_overlap = true;
        }
        let said = o.answers().iter().map(|_| word(107300)).collect();
        for got in d.done(o.piece(), said) {
            if got.chat == long && got.finish.is_some() {
                long_done = true;
            } else if got.chat == queued_short && got.finish.is_some() {
                short_done = true;
            }
        }
    }
    assert!(
        saw_overlap,
        "long reader lost Overlap even though all slots were occupied and queued short could not enter",
    );
    assert!(!short_done, "queued short should not have entered while both slots were occupied");
    assert!(d.leave(blocker));
    while !d.is_idle() {
        let Some(Command::Pass(o)) = d.next_pipeline(Time(32)) else { panic!("stalled draining") };
        let said = o.answers().iter().map(|_| word(107300)).collect();
        for got in d.done(o.piece(), said) {
            if got.chat == queued_short && got.finish.is_some() {
                short_done = true;
            }
        }
    }
    assert!(short_done);
}
