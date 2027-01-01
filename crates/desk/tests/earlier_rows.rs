// SPDX-License-Identifier: Apache-2.0
//! Exactness and desk-thread speed of `Desk::earlier_rows`.

use desk::*;
use std::sync::Arc;
use std::time::Instant;

fn words(len: usize, seed: u32) -> Vec<Word> {
    (0..len as u32)
        .map(|i| Word(100 + i.wrapping_mul(2654435761).wrapping_add(seed) % 100_000))
        .collect()
}

fn first_start(cmd: Command, chat: ChatNo) -> Option<(SlotNo, Start)> {
    let Command::Pass(order) = cmd else { panic!("expected Pass") };
    match &order {
        Order::Read { chunks, .. } => match &chunks[0] {
            Chunk::Read(p) => {
                assert_eq!(p.chat, chat);
                p.start.map(|s| (p.slot, s))
            }
            _ => panic!("expected Read"),
        },
        Order::Part { work, .. } => {
            let w = work[0].as_ref().unwrap();
            assert_eq!(w.chunk.chat, chat);
            w.chunk.start.map(|s| (w.chunk.slot, s))
        }
        other => panic!("unexpected order: {other:?}"),
    }
}

fn fill_eight_kept_slots(len: usize) -> (Desk<DeepSeekV41>, Vec<Vec<Word>>) {
    let mut desk = Desk::new(
        DeepSeekV41::three_stages(),
        Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 },
    );
    let base = words(len, 1);
    let mut prompts = Vec::with_capacity(8);
    let mut now = Time(0);
    for slot in 0..8u32 {
        let mut p = base.clone();
        p[len - 200] = Word(50_000 + slot);
        prompts.push(p.clone());
        let ask = Ask {
            question: Question {
                prompt: p.into(),
                most: Rows(1),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        desk.arrive(ask, now).unwrap();
        let mut flight = std::collections::VecDeque::new();
        loop {
            while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                flight.push_back(o);
            }
            let Some(o) = flight.pop_front() else { break };
            now.0 += 1_000;
            let said = o
                .answers()
                .iter()
                .map(|_| Said { words: vec![Word(7)], logs: None, drafts: Rows(0) })
                .collect();
            desk.done(o.piece(), said);
        }
    }
    assert!(desk.is_idle());
    (desk, prompts)
}

#[test]
fn pick_up_with_prefix_matches_naive_across_all_edge_cases() {
    let model = DeepSeekV41::three_stages();
    for prompt_len in [1, 15, 16, 17, 31, 32, 33, 64, 255, 256, 257, 1024, 4096] {
        let prompt: Arc<[Word]> = words(prompt_len, 7).into();
        for answer_len in [0, 1, 16, 120, 200] {
            let answer = words(answer_len, 99);
            let mut memory = model.unused();
            model.begin(&mut memory, Start::Empty, None);
            model.ordered(&mut memory, Pos::of(prompt_len), &prompt);
            let done = Pos::of(prompt_len + answer_len);
            if answer_len > 0 {
                model.ordered(&mut memory, done, &prompt);
            }
            let record = Record {
                prompt: prompt.clone(),
                pictures: Default::default(),
                answer: answer.clone(),
                done,
            };
            let copy_prefix = Prefix::of(&prompt);
            let record_prefix = copy_prefix.extend(&prompt, &answer);

            let mut full = prompt.to_vec();
            full.extend_from_slice(&answer);

            // Build diverse candidate queries: exact, extended, truncated, single-word flips.
            let mut queries: Vec<Vec<Word>> = vec![full.clone()];
            let mut ext = full.clone();
            ext.extend_from_slice(&words(40, 3));
            queries.push(ext);
            let mut from_prompt = prompt.to_vec();
            from_prompt.extend_from_slice(&words(40, 5));
            queries.push(from_prompt);
            if full.len() > 20 {
                queries.push(full[..full.len() - 20].to_vec());
            }
            for &pos in &[0, 1, 15, 16, 127, 255, 256, 257, full.len().saturating_sub(200), full.len().saturating_sub(125), full.len().saturating_sub(64), full.len().saturating_sub(1)] {
                if pos < full.len() {
                    let mut flipped = full.clone();
                    flipped[pos] = Word(flipped[pos].0 ^ 1);
                    queries.push(flipped);
                }
            }

            for q in &queries {
                let qp = Prefix::of(q);
                for rec in [Some(&record), None] {
                    let naive = model.pick_up(&memory, rec, q);
                    let fast = model.pick_up_with_prefix(
                        &memory,
                        rec,
                        q,
                        rec.map(|_| &record_prefix),
                        Some(&copy_prefix),
                        &|| Some(&qp),
                    );
                    assert_eq!(
                        fast, naive,
                        "mismatch for prompt_len={prompt_len}, answer_len={answer_len}, rec={}, q.len()={}",
                        rec.is_some(),
                        q.len(),
                    );
                }
            }
        }
    }
}

#[test]
fn earlier_rows_eight_500k_slots_under_100us() {
    let len = 500_000;
    let (mut desk, prompts) = fill_eight_kept_slots(len);

    // 1. Direct Desk::arrive (no off-thread verify): diverges at len - 200.
    {
        let mut query = prompts[0].clone();
        query[len - 200] = Word(99_999);
        let ask = Ask {
            question: Question {
                prompt: query.into(),
                most: Rows(4),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        let t0 = Instant::now();
        let chat = desk.arrive(ask, Time(1_000_000)).unwrap();
        let t_arrive = t0.elapsed().as_micros();
        // Hold a snapshot so `let_in` does not munmap the evicted 2 MB prompt during the timing window.
        let _hold = desk.snapshot(None);
        let t_n0 = Instant::now();
        let first = desk.next_pipeline(Time(1_000_000)).unwrap();
        let t_next = t_n0.elapsed().as_micros();
        let elapsed_us = t_arrive + t_next;
        eprintln!("direct arrive={t_arrive} us, next_pipeline={t_next} us (total {elapsed_us} us)");
        assert_eq!(first_start(first, chat).map(|(_, s)| s), Some(Start::Empty));
        assert!(elapsed_us < 100, "direct arrive+next_pipeline took {elapsed_us} us (limit 100 us)");
        assert!(desk.leave(chat));
        // Drain the leaving slot cleanly before next checks.
        let mut desk_copy = fill_eight_kept_slots(len).0;
        let snap = desk_copy.snapshot(None);

        // 2. Off-thread Snapshot::verify + Desk::arrive_verified: diverges at len / 2 (word 250,000).
        let mut mid = prompts[0].clone();
        mid[len / 2] = Word(88_888);
        let t_ver = Instant::now();
        let verified = snap.verify(&mid);
        let ver_us = t_ver.elapsed().as_micros();
        let ask = Ask {
            question: Question {
                prompt: mid.into(),
                most: Rows(4),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        let t1 = Instant::now();
        let chat = desk_copy.arrive_verified(ask, Time(1_000_000), verified).unwrap();
        let t1_a = t1.elapsed().as_micros();
        let first = desk_copy.next_pipeline(Time(1_000_000)).unwrap();
        let t1_n = t1.elapsed().as_micros() - t1_a;
        let elapsed_mid_us = t1.elapsed().as_micros();
        eprintln!("verified (diff len/2): off-thread={ver_us} us, desk arrive={t1_a} us, next_pipeline={t1_n} us (total {elapsed_mid_us} us)");
        assert_eq!(first_start(first, chat).map(|(_, s)| s), Some(Start::Empty));
        assert!(elapsed_mid_us < 100, "verified non-match took {elapsed_mid_us} us (limit 100 us)");
    }

    // 3. Off-thread Snapshot::verify + Desk::arrive_verified: EXACT 500,000-word continuation of slot 5!
    {
        let (mut desk, prompts) = fill_eight_kept_slots(len);
        let snap = desk.snapshot(None);
        let mut next_turn = prompts[5].clone();
        next_turn.push(Word(7)); // previous answer word
        next_turn.extend_from_slice(&words(1_024, 42));
        let t_ver = Instant::now();
        let verified = snap.verify(&next_turn);
        let ver_us = t_ver.elapsed().as_micros();
        let ask = Ask {
            question: Question {
                prompt: next_turn.into(),
                most: Rows(4),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        let t2 = Instant::now();
        let chat = desk.arrive_verified(ask, Time(1_000_000), verified).unwrap();
        let t2_a = t2.elapsed().as_micros();
        let first = desk.next_pipeline(Time(1_000_000)).unwrap();
        let t2_n = t2.elapsed().as_micros() - t2_a;
        let elapsed_hit_us = t2.elapsed().as_micros();
        eprintln!("verified (exact match slot 5): off-thread={ver_us} us, desk arrive={t2_a} us, next_pipeline={t2_n} us (total {elapsed_hit_us} us)");
        let (slot, start) = first_start(first, chat).unwrap();
        assert_eq!(slot, SlotNo(5));
        assert_eq!(start, Start::Slot { at: Pos(499_984), from_copy: false });
        assert!(elapsed_hit_us < 100, "verified exact match took {elapsed_hit_us} us (limit 100 us)");
    }
}

/// `Desk::round`, non-final `Desk::read_rows`, and early write rounds mutate `slot.memory` via
/// `Model::ordered` and must advance that slot's `cache.version` (and `Desk::slot_version()`)
/// without invalidating `Verified` hits on untouched free slots.
#[test]
fn serving_3_ordered_mutations_invalidate_slot_version_and_snapshot() {
    #[derive(Clone, Debug)]
    struct MidCheckpointModel;

    impl Model for MidCheckpointModel {
        type Memory = Option<(Pos, Arc<[Word]>)>;
        type Proposal = Rows;

        fn sizes(&self) -> Sizes {
            Sizes { chunk: Rows(64), tail: Rows(64), tail_chunks: 1 }
        }
        fn lag(&self) -> &[u8] {
            &[1]
        }
        fn next_chunk(&self, r: &Reading) -> Cut {
            Cut { rows: Rows(r.end.since(r.at).0.min(64)), depth: Depth::All, parts: vec![1, 1], save: None }
        }
        fn unused(&self) -> Self::Memory {
            None
        }
        fn begin(&self, memory: &mut Self::Memory, start: Start, _: Option<Self::Memory>) {
            if matches!(start, Start::Empty) {
                *memory = None;
            }
        }
        fn ordered(&self, memory: &mut Self::Memory, to: Pos, prompt: &Arc<[Word]>) {
            // Checkpoint exists while `64 <= to <= 192` and expires once writing passes row 192.
            *memory = (64..=192).contains(&to.0).then(|| (Pos(64), prompt.clone()));
        }
        fn pick_up(&self, memory: &Self::Memory, _record: Option<&Record>, words: &[Word]) -> Option<Start> {
            let (at, saved) = memory.as_ref()?;
            let n = at.0 as usize;
            (words.len() > n && saved.len() >= n && words[..n] == saved[..n])
                .then_some(Start::Slot { at: *at, from_copy: true })
        }
        fn reach(&self) -> Rows {
            Rows(0)
        }
    }

    let settings = Settings { slots: 2, longest: Pos(4096), company_us: 0 };
    let mut d_ref = Desk::new(MidCheckpointModel, settings);
    let mut d_ver = Desk::new(MidCheckpointModel, settings);

    let prompt1: Arc<[Word]> = (0..128u32).map(Word).collect();
    let ask1 = Ask {
        question: Question { prompt: prompt1.clone(), most: Rows(200), ends: [].into(), draw: Draw::Greedy, more: None },
        alone: false,
        every_row: false,
    };
    d_ref.arrive(ask1.clone(), Time(0)).unwrap();
    d_ver.arrive(ask1, Time(0)).unwrap();

    let o1_ref = d_ref.next(Time(0)).unwrap();
    let o1_ver = d_ver.next(Time(0)).unwrap();
    let v_after_first_chunk = d_ver.slot_version();
    let o2_ref = d_ref.next(Time(1)).unwrap();
    let o2_ver = d_ver.next(Time(1)).unwrap();
    // Prompt finished: memory holds checkpoint at Pos(64); snapshot captures this slot version.
    let snap = d_ver.snapshot(None);
    let v_at_end = d_ver.slot_version();
    assert_ne!(v_after_first_chunk, 0, "non-final read_rows must advance slot_version");

    d_ref.done(o1_ref.piece(), vec![]);
    d_ver.done(o1_ver.piece(), vec![]);
    d_ref.done(o2_ref.piece(), vec![Said { words: vec![Word(999)], logs: None, drafts: Rows(0) }]);
    d_ver.done(o2_ver.piece(), vec![Said { words: vec![Word(999)], logs: None, drafts: Rows(0) }]);

    // Write 70 words so `r.done > 192` and `ordered()` clears the checkpoint in `slot.memory`.
    for t in 2..72u64 {
        let o_ref = d_ref.next(Time(t)).unwrap();
        let o_ver = d_ver.next(Time(t)).unwrap();
        d_ref.done(o_ref.piece(), vec![Said { words: vec![Word(999)], logs: None, drafts: Rows(0) }]);
        d_ver.done(o_ver.piece(), vec![Said { words: vec![Word(999)], logs: None, drafts: Rows(0) }]);
    }

    // Incremental snapshot must see the slot mutation; `to_read` must match the uncached desk.
    let snap2 = d_ver.snapshot(Some(&snap));
    let mut prompt2 = prompt1[..64].to_vec();
    prompt2.extend((0..30u32).map(|i| Word(5000 + i)));
    let verified = snap2.verify(&prompt2);
    let ask2 = Ask {
        question: Question { prompt: prompt2.into(), most: Rows(1), ends: [].into(), draw: Draw::Greedy, more: None },
        alone: false,
        every_row: false,
    };
    d_ref.arrive(ask2.clone(), Time(100)).unwrap();
    d_ver.arrive_verified(ask2, Time(100), verified).unwrap();

    let probe = Question { prompt: [Word(1)].into(), most: Rows(1), ends: [].into(), draw: Draw::Greedy, more: None };
    assert_eq!(
        d_ver.look(&probe).to_read,
        d_ref.look(&probe).to_read,
        "arrive_verified used stale Verified hit and cached wrong to_read (slot_version stayed {v_at_end})",
    );
    assert_ne!(
        d_ver.slot_version(),
        v_at_end,
        "Desk::round mutated slot.memory without advancing slot_version",
    );
}

/// While slot 0 actively writes (advancing slot 0's `cache.version` on every `ordered`),
/// free kept slots retain their versions so an off-thread `Verified` lookup still hits in microseconds.
#[test]
fn active_slot_writes_preserve_free_slot_verified_lookup() {
    let len = 500_000usize;
    let (mut desk, prompts) = fill_eight_kept_slots(len);
    // Start an active writer in slot 0 (short prompt so it reaches Writing quickly).
    let writer = desk
        .arrive(
            Ask {
                question: Question {
                    prompt: words(64, 999).into(),
                    most: Rows(50),
                    ends: [].into(),
                    draw: Draw::Greedy,
                    more: None,
                },
                alone: false,
                every_row: false,
            },
            Time(100_000),
        )
        .unwrap();
    // Read slot 0's prompt and finish its first word so it is writing.
    let mut now = Time(100_000);
    loop {
        let Some(Command::Pass(o)) = desk.next_pipeline(now) else { panic!("writer stalled") };
        now.0 += 20_000;
        let said = o.answers().iter().map(|_| Said { words: vec![Word(7)], logs: None, drafts: Rows(0) }).collect();
        let got = desk.done(o.piece(), said);
        if got.iter().any(|g| g.chat == writer) {
            break;
        }
    }
    // Capture a snapshot BEFORE slot 0 runs several more write rounds.
    let snap = desk.snapshot(None);
    let mut next_turn = prompts[5].clone();
    next_turn.push(Word(7));
    next_turn.extend_from_slice(&words(1_024, 42));
    let verified = snap.verify(&next_turn);
    // Slot 0 writes 10 more rounds (bumping slot 0's version each time).
    let v_before = desk.slot_version();
    for _ in 0..10 {
        let Some(Command::Pass(o)) = desk.next_pipeline(now) else { panic!("writer round stalled") };
        now.0 += 20_000;
        let said = o.answers().iter().map(|_| Said { words: vec![Word(7)], logs: None, drafts: Rows(0) }).collect();
        desk.done(o.piece(), said);
    }
    assert!(desk.slot_version() > v_before, "active writer rounds must advance slot_version");
    // Now the continuation of free slot 5 arrives using the earlier Verified result: free slots'
    // versions did not change, so arrive_verified + next_pipeline still completes in microseconds.
    let ask = Ask {
        question: Question {
            prompt: next_turn.into(),
            most: Rows(4),
            ends: [].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    };
    let t0 = Instant::now();
    let chat = desk.arrive_verified(ask, now, verified).unwrap();
    let elapsed_us = t0.elapsed().as_micros();
    eprintln!("verified free-slot lookup behind active writer rounds: {elapsed_us} us");
    assert!(elapsed_us < 100, "free-slot lookup was invalidated by active writer: {elapsed_us} us");
    // Verify slot 5 is actually reused when admitted.
    let mut admitted = None;
    for _ in 0..20 {
        let Some(Command::Pass(o)) = desk.next_pipeline(now) else { break };
        if matches!(o, Order::Read { .. } | Order::Part { .. })
            && let Some(found) = first_start(Command::Pass(o.clone()), chat)
        {
            admitted = Some(found);
            break;
        }
        now.0 += 20_000;
        let said = o.answers().iter().map(|_| Said { words: vec![Word(7)], logs: None, drafts: Rows(0) }).collect();
        desk.done(o.piece(), said);
    }
    assert_eq!(admitted, Some((SlotNo(5), Start::Slot { at: Pos(499_984), from_copy: false })));
}
