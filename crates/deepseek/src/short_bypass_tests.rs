// SPDX-License-Identifier: Apache-2.0
//! Paper-card timing and invariant tests for short questions behind a long read on eight cards
//! (EXL3 resident and host-memory experts) and four cards (host-memory experts).
//! All printed times are ESTIMATES, never a server measurement.

use crate::strangers::{KNOWN, packets, strangers};
use crate::{Policy, one_board_tests, two_board_tests};
use desk::*;
use std::collections::{BTreeMap, VecDeque};

// Eight-card EXL3 per-board write costs in microseconds (ESTIMATE from notes/budget-x8.txt, 2026-12-31).
fn exl3_write_time(rows: Rows) -> [Time; 2] {
    let boards = [
        [4900, 6700],
        [5442, 7124],
        [5991, 7557],
        [6500, 8000],
        [7000, 8500],
        [7500, 9000],
    ];
    boards[rows.0.clamp(1, 6) as usize - 1].map(Time)
}

// Eight-card EXL3 per-board read cost in microseconds (ESTIMATE from Policy layers: 20 x 30 ms X, 20 x 34 ms P).
fn exl3_read_time(p: &Prompt, b: usize, first: u8, end: u8, of: u8) -> Time {
    let layers: u64 = match p.depth {
        Depth::All => [20, 20][b],
        Depth::First { layers: 21 } => [20, 1][b],
        Depth::Alone { from: 20 } => [0, 20][b],
        _ => panic!("unknown depth {:?}", p.depth),
    };
    if layers == 0 {
        return Time(0);
    }
    let at = |i: u8| layers * u64::from(i) / u64::from(of);
    let count = at(end) - at(first);
    if p.rows.0 <= 6 {
        return Time(exl3_write_time(p.rows)[b].0 * count / layers);
    }
    let full = [30_000u64, 34_000u64][b];
    Time(count * (4_000 + (full - 4_000) * u64::from(p.rows.0.min(4092)) / 4092))
}

// Eight-card EXL3 OverlapTwo piece cost (ESTIMATE: ~18 ms/piece on X, ~9 ms attention answer on P).
const TWO_HELPED: u64 = 18_000;
const TWO_ANSWER: u64 = 9_000;

// Eight-card host-experts per-board cost (ESTIMATE: ~7,500 words/s grouped on 2 boards; ~14 ms write).
fn host8_read_time(p: &Prompt, b: usize, first: u8, end: u8, of: u8) -> Time {
    let frac = u64::from(end - first);
    let of = u64::from(of).max(1);
    if p.rows.0 > 4092 {
        // Grouped prompt: X sweeps 20 layers across all pieces (~150 us/row), P does layer 20 keys (18 ms) or 20 end layers (~25 ms/layer).
        let total = if b == 0 { u64::from(p.rows.0) * 150 } else if of == 1 { 18_000 } else { 500_000 };
        Time(total * frac / of)
    } else {
        let layers: u64 = match p.depth {
            Depth::All => 20,
            Depth::First { layers: 21 } => [20, 1][b],
            Depth::Alone { from: 20 } => [0, 20][b],
            _ => panic!("unknown depth {:?}", p.depth),
        };
        if layers == 0 {
            return Time(0);
        }
        let full = [38_000u64, 42_000u64][b];
        let total = layers * (6_000 + (full - 6_000) * u64::from(p.rows.0) / 4092);
        Time(total * frac / of)
    }
}

// Four-card host-experts cost (ESTIMATE from docs/STATE.md: 6,771-7,357 words/s grouped; ~20 ms write).
fn host4_read_time(p: &Prompt, first: u8, end: u8, of: u8) -> Time {
    let frac = u64::from(end - first);
    let of = u64::from(of).max(1);
    let total = if p.rows.0 > 4092 {
        u64::from(p.rows.0) * 143 + if matches!(p.depth, Depth::Alone { .. }) { 450_000 } else { 18_000 }
    } else {
        let layers: u64 = match p.depth {
            Depth::All => 40,
            Depth::First { layers: 21 } => 21,
            Depth::Alone { from: 20 } => 20,
            _ => panic!("unknown depth {:?}", p.depth),
        };
        layers * (6_000 + 34_000 * u64::from(p.rows.0) / 4092)
    };
    Time(total * frac / of)
}

#[derive(Clone, Copy)]
enum Mode {
    Exl3,
    Host8,
    Host4,
}

struct PaperCards {
    mode: Mode,
    free: [Time; 2],
    asked: Time,
    sent: BTreeMap<ChunkNo, Time>,
}

impl PaperCards {
    fn new(mode: Mode) -> Self {
        Self { mode, free: [Time(0); 2], asked: Time(0), sent: BTreeMap::new() }
    }

    fn use_board(&mut self, b: usize, ready: Time, dur: Time) -> Time {
        self.free[b] = Time(ready.max(self.free[b]).0 + dur.0);
        self.free[b]
    }

    fn submit(&mut self, now: Time, order: &Order) -> Time {
        match self.mode {
            Mode::Host4 => {
                let dur = match order {
                    Order::Write { rounds, .. } => Time(16_000 + u64::from(rounds[0].rows.0) * 1_000),
                    Order::Read { chunks, .. } => {
                        let [Chunk::Read(p)] = chunks.as_slice() else { panic!("one read") };
                        host4_read_time(p, 0, 1, 1)
                    }
                    Order::Part { work, .. } => {
                        let Some(w) = &work[0] else { return now };
                        host4_read_time(&w.chunk, w.first, w.end, w.of)
                    }
                    Order::Guess { .. } | Order::See { .. } => Time(1_000),
                };
                self.use_board(0, now, dur)
            }
            Mode::Exl3 | Mode::Host8 => match order {
                Order::Write { rounds, .. } => {
                    let [tx, tp] = match self.mode {
                        Mode::Exl3 => exl3_write_time(rounds[0].rows),
                        Mode::Host8 => [Time(7_000 + u64::from(rounds[0].rows.0) * 400), Time(8_000 + u64::from(rounds[0].rows.0) * 400)],
                        Mode::Host4 => unreachable!(),
                    };
                    let dx = self.use_board(0, now, tx);
                    self.use_board(1, dx, tp)
                }
                Order::Read { chunks, .. } => {
                    let [Chunk::Read(p)] = chunks.as_slice() else { panic!("one read") };
                    let (tx, tp) = match self.mode {
                        Mode::Exl3 => (exl3_read_time(p, 0, 0, 1, 1), exl3_read_time(p, 1, 0, 1, 1)),
                        Mode::Host8 => (host8_read_time(p, 0, 0, 1, 1), host8_read_time(p, 1, 0, 1, 1)),
                        Mode::Host4 => unreachable!(),
                    };
                    let dx = self.use_board(0, now, tx);
                    self.use_board(1, dx, tp)
                }
                Order::Part { work, out, told_by, .. } => {
                    if let Some(ov) = OverlapTwo::of(order) {
                        let pieces = ov.turns().count() as u64;
                        let done_x = work[2].as_ref().filter(|w| w.first < w.end && w.end == w.of).map(|w| w.chunk.no);
                        let dx = self.use_board(0, now, Time(pieces * TWO_HELPED));
                        if let Some(id) = done_x {
                            self.sent.insert(id, dx);
                        }
                        let mut dp = self.free[1].max(now);
                        if let Some(w) = &work[3] {
                            let ready = if w.first == 0 {
                                self.sent.remove(&w.chunk.no).expect("missing chunk from X")
                            } else {
                                now
                            };
                            dp = self.use_board(1, ready.max(now), exl3_read_time(&w.chunk, 1, w.first, w.end, w.of));
                        }
                        if pieces > 0 {
                            let ask_t = if pieces == 1 { std::mem::replace(&mut self.asked, dx) } else { dx };
                            dp = self.use_board(1, ask_t, Time(TWO_ANSWER));
                        }
                        return if out.is_some() { dp } else { [dx, dp][told_by.0 as usize] };
                    }
                    let mut done = [now; 2];
                    for (b, w) in work.iter().enumerate() {
                        let Some(w) = w else { continue };
                        let mut ready = now;
                        if b == 1 && w.first == 0 {
                            ready = ready.max(self.sent.remove(&w.chunk.no).expect("missing chunk from X"));
                        }
                        let dur = match self.mode {
                            Mode::Exl3 => exl3_read_time(&w.chunk, b, w.first, w.end, w.of),
                            Mode::Host8 => host8_read_time(&w.chunk, b, w.first, w.end, w.of),
                            Mode::Host4 => unreachable!(),
                        };
                        done[b] = self.use_board(b, ready, dur);
                        if b == 0 && w.end == w.of {
                            self.sent.insert(w.chunk.no, done[0]);
                        }
                    }
                    if out.is_some() { done[1] } else { done[told_by.0 as usize] }
                }
                Order::Guess { .. } | Order::See { .. } => now,
            },
        }
    }
}

struct Event {
    at: Time,
    rows: u32,
    most: u32,
}

struct RunResult {
    first_word: BTreeMap<ChatNo, Time>,
    write_times: BTreeMap<ChatNo, Vec<Time>>,
    orders: Vec<Order>,
    /// Number of long-reader chunk/group starts issued after `short` arrived and before `short` entered.
    long_starts_before_short: usize,
}

fn make_ask(rows: u32, salt: u32, most: u32) -> Ask {
    Ask {
        question: Question {
            prompt: (0..rows).map(|i| Word(1000 + (i * 7919 + salt * 997) % 90_000)).collect(),
            most: Rows(most),
            ends: [].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    }
}

fn run_scene(policy: Policy, mode: Mode, events: &[Event], watch_short: Option<ChatNo>, use_pipeline: bool) -> RunResult {
    let mut desk = Desk::new(
        policy,
        Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 },
    );
    let mut cards = PaperCards::new(mode);
    let mut now = Time(0);
    let mut flight: VecDeque<(Time, Order)> = VecDeque::new();
    let mut orders = Vec::new();
    let mut first_word = BTreeMap::new();
    let mut write_times: BTreeMap<ChatNo, Vec<Time>> = BTreeMap::new();
    let mut next_ev = 0usize;
    let mut short_arrived = false;
    let mut short_entered = false;
    let mut long_starts_before_short = 0usize;

    let mut pipeline = match mode {
        Mode::Exl3 | Mode::Host8 => Some(runner::pipeline::Pipeline::new(2).unwrap()),
        Mode::Host4 => None,
    };

    loop {
        while next_ev < events.len() && events[next_ev].at <= now {
            let e = &events[next_ev];
            let no = desk.arrive(make_ask(e.rows, next_ev as u32 + 1, e.most), now).unwrap();
            if Some(no) == watch_short {
                short_arrived = true;
            }
            next_ev += 1;
        }
        while let Some(Command::Pass(order)) = if use_pipeline {
            desk.next_pipeline(now)
        } else {
            desk.next_command(now)
        } {
            if let Some(p) = &mut pipeline {
                if let Order::Part { work, .. } = &order {
                    p.advance(work).unwrap();
                } else if matches!(order, Order::Read { .. }) {
                    assert!(p.empty(), "Order::Read issued while pipeline non-empty");
                }
            }
            if short_arrived && !short_entered {
                let entering = match &order {
                    Order::Read { chunks, .. } => match &chunks[0] {
                        Chunk::Read(p) => Some((p.chat, p.words.len())),
                        Chunk::Write(_) => None,
                    },
                    Order::Part { work, .. } => work[0]
                        .as_ref()
                        .filter(|w| w.first == 0 && w.end > 0)
                        .map(|w| (w.chunk.chat, w.chunk.words.len())),
                    _ => None,
                };
                if let Some((chat, len)) = entering {
                    if Some(chat) == watch_short {
                        short_entered = true;
                    } else if len >= 4092 {
                        long_starts_before_short += 1;
                    }
                }
            }
            let done = cards.submit(now, &order);
            orders.push(order.clone());
            flight.push_back((done, order));
        }

        let next_done = flight.iter().map(|(t, _)| *t).min();
        let next_arrival = events.get(next_ev).map(|e| e.at);
        let Some(step_to) = [next_done, next_arrival].into_iter().flatten().min() else {
            break;
        };
        now = now.max(step_to);

        while next_ev < events.len() && events[next_ev].at <= now {
            let e = &events[next_ev];
            let no = desk.arrive(make_ask(e.rows, next_ev as u32 + 1, e.most), now).unwrap();
            if Some(no) == watch_short {
                short_arrived = true;
            }
            next_ev += 1;
        }

        while let Some(pos) = flight.iter().position(|(t, _)| *t <= now) {
            let (_, order) = flight.remove(pos).unwrap();
            let said = order
                .answers()
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let words = match &order {
                        Order::Write { rounds, .. } => vec![Word(9); rounds[i].rows.0 as usize],
                        _ => vec![Word(9)],
                    };
                    Said {
                        words,
                        logs: None,
                        drafts: Drafts { words: vec![Word(9); 5], parents: vec![], chances: vec![] },
                    }
                })
                .collect();
            for got in desk.done(order.piece(), said) {
                first_word.entry(got.chat).or_insert(now);
                write_times.entry(got.chat).or_default().push(now);
            }
        }
    }
    assert!(desk.is_idle());
    if let Some(p) = &pipeline {
        assert!(p.empty());
    }
    RunResult { first_word, write_times, orders, long_starts_before_short }
}

/// 8-card EXL3: 45 words behind 65,536, 1,594 words behind 65,536, three short ones in a row,
/// and 45 words arriving while OverlapTwo begins, runs, and ends.
#[test]
fn eight_card_exl3_short_questions_pass_long_read() {
    let policy = Policy::with_pass_for(8, Rows(4092), false).unwrap().lending_two(true);

    // 1) 45 words behind 65,536 (arrives at +3 s)
    let solo = run_scene(policy.clone(), Mode::Exl3, &[Event { at: Time(0), rows: 65_536, most: 1 }], None, true);
    let solo_long_s = solo.first_word[&ChatNo(1)].0 as f64 / 1e6;
    let r45 = run_scene(
        policy.clone(),
        Mode::Exl3,
        &[Event { at: Time(0), rows: 65_536, most: 1 }, Event { at: Time(3_000_000), rows: 45, most: 24 }],
        Some(ChatNo(2)),
        true,
    );
    let fw45 = (r45.first_word[&ChatNo(2)].0 - 3_000_000) as f64 / 1e6;
    let long45 = r45.first_word[&ChatNo(1)].0 as f64 / 1e6;
    eprintln!(
        "ESTIMATE DS8-EXL3 45w behind 65K: short_first={fw45:.3}s long_first={long45:.3}s (solo {solo_long_s:.3}s) extra_long_chunks={}",
        r45.long_starts_before_short
    );
    assert_eq!(r45.long_starts_before_short, 0, "45w waited behind {} new long chunks after arrival", r45.long_starts_before_short);
    assert!(r45.first_word[&ChatNo(2)] < r45.first_word[&ChatNo(1)], "45w must get first word before 65K finishes");
    assert!(r45.write_times[&ChatNo(2)].len() >= 2 && r45.write_times[&ChatNo(2)][1] < r45.first_word[&ChatNo(1)], "45w must start writing during 65K");
    assert!(fw45 < 1.5, "45w first word too slow: {fw45:.3}s");

    // 2) 1,594 words behind 65,536 (arrives at +3 s)
    let r1594 = run_scene(
        policy.clone(),
        Mode::Exl3,
        &[Event { at: Time(0), rows: 65_536, most: 1 }, Event { at: Time(3_000_000), rows: 1_594, most: 24 }],
        Some(ChatNo(2)),
        true,
    );
    let fw1594 = (r1594.first_word[&ChatNo(2)].0 - 3_000_000) as f64 / 1e6;
    let long1594 = r1594.first_word[&ChatNo(1)].0 as f64 / 1e6;
    eprintln!(
        "ESTIMATE DS8-EXL3 1594w behind 65K: short_first={fw1594:.3}s long_first={long1594:.3}s extra_long_chunks={}",
        r1594.long_starts_before_short
    );
    assert_eq!(r1594.long_starts_before_short, 0, "1594w waited behind {} new long chunks", r1594.long_starts_before_short);
    assert!(r1594.first_word[&ChatNo(2)] < r1594.first_word[&ChatNo(1)]);
    assert!(fw1594 < 2.0, "1594w first word too slow: {fw1594:.3}s");

    // 3) Three short ones in a row behind 65,536 (arrive at +3 s)
    let r3 = run_scene(
        policy.clone(),
        Mode::Exl3,
        &[
            Event { at: Time(0), rows: 65_536, most: 1 },
            Event { at: Time(3_000_000), rows: 45, most: 12 },
            Event { at: Time(3_000_000), rows: 45, most: 12 },
            Event { at: Time(3_000_000), rows: 45, most: 12 },
        ],
        Some(ChatNo(4)),
        true,
    );
    let fws: Vec<f64> = [2, 3, 4].iter().map(|&c| (r3.first_word[&ChatNo(c)].0 - 3_000_000) as f64 / 1e6).collect();
    eprintln!(
        "ESTIMATE DS8-EXL3 3x45w behind 65K: first_words={fws:.3?}s long_first={:.3}s extra_long_chunks_before_3rd={}",
        r3.first_word[&ChatNo(1)].0 as f64 / 1e6,
        r3.long_starts_before_short
    );
    assert_eq!(r3.long_starts_before_short, 0, "3rd short waited behind {} long chunks", r3.long_starts_before_short);
    for &c in &[2u64, 3, 4] {
        assert!(r3.first_word[&ChatNo(c)] < r3.first_word[&ChatNo(1)]);
    }

    // 4) Short question while OverlapTwo begins (~100 ms), runs (~2.5 s), and ends (~5.5 s)
    for (phase, at_us) in [("begins", 100_000u64), ("runs", 2_500_000), ("ends", 5_500_000)] {
        let r = run_scene(
            policy.clone(),
            Mode::Exl3,
            &[Event { at: Time(0), rows: 65_536, most: 1 }, Event { at: Time(at_us), rows: 45, most: 12 }],
            Some(ChatNo(2)),
            true,
        );
        let fw = (r.first_word[&ChatNo(2)].0 - at_us) as f64 / 1e6;
        eprintln!(
            "ESTIMATE DS8-EXL3 OverlapTwo {phase} (at {:.2}s): short_first={fw:.3}s long_first={:.3}s extra_long_chunks={}",
            at_us as f64 / 1e6,
            r.first_word[&ChatNo(1)].0 as f64 / 1e6,
            r.long_starts_before_short
        );
        assert_eq!(r.long_starts_before_short, 0, "OverlapTwo {phase}: waited behind {} new long chunks", r.long_starts_before_short);
        assert!(r.first_word[&ChatNo(2)] < r.first_word[&ChatNo(1)], "OverlapTwo {phase}: short finished after long");
    }

    // 5) Long read without OverlapTwo (e.g. resident without lends, or beside 1 existing writer):
    //    check that long read loses no more than the short one's own time when short asks 1 word.
    let no_lends = Policy::with_pass_for(8, Rows(4092), false).unwrap().lending_two(false);
    let solo_nl = run_scene(no_lends.clone(), Mode::Exl3, &[Event { at: Time(0), rows: 65_536, most: 1 }], None, true);
    let solo_short = run_scene(no_lends.clone(), Mode::Exl3, &[Event { at: Time(0), rows: 45, most: 1 }], None, true);
    let both_nl = run_scene(
        no_lends,
        Mode::Exl3,
        &[Event { at: Time(0), rows: 65_536, most: 1 }, Event { at: Time(3_000_000), rows: 45, most: 1 }],
        Some(ChatNo(2)),
        true,
    );
    let long_loss_ms = (both_nl.first_word[&ChatNo(1)].0.saturating_sub(solo_nl.first_word[&ChatNo(1)].0)) as f64 / 1000.0;
    let short_own_ms = solo_short.first_word[&ChatNo(1)].0 as f64 / 1000.0;
    eprintln!("ESTIMATE DS8-EXL3 (plain) long_loss={long_loss_ms:.1}ms vs short_own={short_own_ms:.1}ms");
    assert!(long_loss_ms <= short_own_ms + 50.0, "long read lost {long_loss_ms:.1}ms > short own {short_own_ms:.1}ms");

    // 6) A scene another server's users reported on 8-card EXL3: 4 writers + cold 65,536 + at +3s 45w + at +4s 1,594w.
    let s1762 = [
        Event { at: Time(0), rows: 64, most: 4_000 },
        Event { at: Time(0), rows: 64, most: 4_000 },
        Event { at: Time(0), rows: 64, most: 4_000 },
        Event { at: Time(0), rows: 64, most: 4_000 },
        Event { at: Time(1_000_000), rows: 65_536, most: 1 },
        Event { at: Time(4_000_000), rows: 45, most: 16 },
        Event { at: Time(5_000_000), rows: 1_594, most: 16 },
    ];
    let b1762 = run_scene(policy.clone(), Mode::Exl3, &s1762, Some(ChatNo(6)), false);
    let p1762 = run_scene(policy, Mode::Exl3, &s1762, Some(ChatNo(6)), true);
    let fmt = |r: &RunResult| {
        (
            (r.first_word[&ChatNo(5)].0 - 1_000_000) as f64 / 1e6,
            (r.first_word[&ChatNo(6)].0 - 4_000_000) as f64 / 1e6,
            (r.first_word[&ChatNo(7)].0 - 5_000_000) as f64 / 1e6,
        )
    };
    let (bl, b45, b1594) = fmt(&b1762);
    let (pl, p45, p1594) = fmt(&p1762);
    eprintln!(
        "ESTIMATE DS8-EXL3 #1762 (4 writers + 65K + 45w + 1594w): BEFORE 65K={bl:.3}s 45w={b45:.3}s 1594w={b1594:.3}s | AFTER 65K={pl:.3}s 45w={p45:.3}s 1594w={p1594:.3}s"
    );
    assert!(p45 < 2.5 && p1594 < 3.5, "DS8-EXL3 #1762 short questions too slow: 45w={p45:.3}s 1594w={p1594:.3}s");
}

/// 8-card and 4-card with experts in host memory (grouped pass=32,736 and ungrouped pass=4,092):
/// 45 words, 1,594 words, and three short ones in a row enter between Group 1 and Group 2 of 65,536.
#[test]
fn eight_and_four_card_host_experts_short_questions_pass_long_read() {
    for (label, cards, mode, pass) in [
        ("DS8-host-grouped", 8usize, Mode::Host8, 32_736u32),
        ("DS8-host-4092", 8, Mode::Host8, 4_092),
        ("DS4-host-grouped", 4, Mode::Host4, 32_736),
        ("DS4-host-4092", 4, Mode::Host4, 4_092),
    ] {
        let policy = Policy::with_pass_for(cards, Rows(pass), true).unwrap();
        let solo = run_scene(policy.clone(), mode, &[Event { at: Time(0), rows: 65_536, most: 1 }], None, true);
        let solo_s = solo.first_word[&ChatNo(1)].0 as f64 / 1e6;

        for (name, rows) in [("45w", 45u32), ("1594w", 1_594)] {
            let solo_short = run_scene(policy.clone(), mode, &[Event { at: Time(0), rows, most: 1 }], None, true);
            let r = run_scene(
                policy.clone(),
                mode,
                &[Event { at: Time(0), rows: 65_536, most: 1 }, Event { at: Time(3_000_000), rows, most: 12 }],
                Some(ChatNo(2)),
                true,
            );
            let fw = (r.first_word[&ChatNo(2)].0 - 3_000_000) as f64 / 1e6;
            let long_s = r.first_word[&ChatNo(1)].0 as f64 / 1e6;
            eprintln!(
                "ESTIMATE {label} {name} behind 65K: short_first={fw:.3}s long_first={long_s:.3}s (solo {solo_s:.3}s) extra_long_pieces={}",
                r.long_starts_before_short
            );
            assert_eq!(
                r.long_starts_before_short, 0,
                "{label} {name}: waited behind {} new long pieces (Group 2 entered first!)",
                r.long_starts_before_short
            );
            assert!(r.first_word[&ChatNo(2)] < r.first_word[&ChatNo(1)], "{label} {name}: did not beat 65K");
            assert!(r.write_times[&ChatNo(2)][1] < r.first_word[&ChatNo(1)], "{label} {name}: did not start writing during 65K");

            // With most=1, long read loses no more than short's own time.
            let r1 = run_scene(
                policy.clone(),
                mode,
                &[Event { at: Time(0), rows: 65_536, most: 1 }, Event { at: Time(3_000_000), rows, most: 1 }],
                Some(ChatNo(2)),
                true,
            );
            let loss_ms = (r1.first_word[&ChatNo(1)].0.saturating_sub(solo.first_word[&ChatNo(1)].0)) as f64 / 1000.0;
            let own_ms = solo_short.first_word[&ChatNo(1)].0 as f64 / 1000.0;
            assert!(loss_ms <= own_ms + 80.0, "{label} {name}: long lost {loss_ms:.1}ms > short own {own_ms:.1}ms");
        }

        // Three short ones in a row
        let r3 = run_scene(
            policy,
            mode,
            &[
                Event { at: Time(0), rows: 65_536, most: 1 },
                Event { at: Time(3_000_000), rows: 45, most: 12 },
                Event { at: Time(3_000_000), rows: 45, most: 12 },
                Event { at: Time(3_000_000), rows: 45, most: 12 },
            ],
            Some(ChatNo(4)),
            true,
        );
        let fws: Vec<f64> = [2, 3, 4].iter().map(|&c| (r3.first_word[&ChatNo(c)].0 - 3_000_000) as f64 / 1e6).collect();
        eprintln!(
            "ESTIMATE {label} 3x45w behind 65K: first_words={fws:.3?}s long_first={:.3}s extra_long_pieces_before_3rd={}",
            r3.first_word[&ChatNo(1)].0 as f64 / 1e6,
            r3.long_starts_before_short
        );
        assert_eq!(r3.long_starts_before_short, 0, "{label} 3x45w: 3rd short waited behind {} long pieces", r3.long_starts_before_short);
        for &c in &[2u64, 3, 4] {
            assert!(r3.first_word[&ChatNo(c)] < r3.first_word[&ChatNo(1)]);
        }
    }
}

/// Nobody starves: a continuous stream of short questions cannot stop a long read on 8 cards (EXL3 & host)
/// or 4 cards, and a long read never makes a writer wait longer than today.
#[test]
fn no_starvation_and_writer_bound_on_eight_and_four_cards() {
    for (label, policy, mode) in [
        ("DS8-EXL3", Policy::with_pass_for(8, Rows(4092), false).unwrap().lending_two(true), Mode::Exl3),
        ("DS8-host", Policy::with_pass_for(8, Rows(32_736), true).unwrap(), Mode::Host8),
        ("DS4-host", Policy::with_pass_for(4, Rows(32_736), true).unwrap(), Mode::Host4),
    ] {
        // Stream of 24 short questions arriving continuously while a 131,072-word prompt reads.
        let mut desk = Desk::new(
            policy.clone(),
            Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 },
        );
        let mut now = Time(0);
        let long = desk.arrive(make_ask(131_072, 1, 1), now).unwrap();
        let mut line = VecDeque::new();
        let mut short_seq = 0u32;
        let mut live_shorts = 0usize;
        let mut long_finished = false;
        let mut max_shorts_between_long = 0usize;
        let mut shorts_since_long = 0usize;
        while !long_finished {
            while live_shorts < 4 && short_seq < 120 {
                short_seq += 1;
                desk.arrive(make_ask(200, 100 + short_seq, 1), now).unwrap();
                live_shorts += 1;
            }
            while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                let entering = match &o {
                    Order::Read { chunks, .. } => match &chunks[0] {
                        Chunk::Read(p) => Some((p.chat, p.start.is_some())),
                        Chunk::Write(_) => None,
                    },
                    Order::Part { work, .. } => work[0]
                        .as_ref()
                        .filter(|w| w.first == 0 && w.end > 0)
                        .map(|w| (w.chunk.chat, w.chunk.start.is_some())),
                    _ => None,
                };
                if let Some((chat, is_new)) = entering {
                    if chat == long {
                        shorts_since_long = 0;
                    } else if is_new {
                        shorts_since_long += 1;
                        max_shorts_between_long = max_shorts_between_long.max(shorts_since_long);
                    }
                }
                line.push_back(o);
            }
            let o = line.pop_front().expect("desk stalled");
            now.0 += 30_000;
            let said = o
                .answers()
                .iter()
                .map(|_| Said { words: vec![Word(9)], logs: None, drafts: Drafts::default() })
                .collect();
            for got in desk.done(o.piece(), said) {
                if got.chat == long && got.finish.is_some() {
                    long_finished = true;
                } else if got.chat != long && got.finish.is_some() {
                    live_shorts -= 1;
                }
            }
        }
        assert!(
            max_shorts_between_long <= 8,
            "{label}: {max_shorts_between_long} short questions jumped ahead of long read without a fairness turn (max 8)"
        );

        // Writer beside a 65,536-word read: max writer gap must not exceed baseline next_command.
        let scene = [Event { at: Time(0), rows: 64, most: 400 }, Event { at: Time(500_000), rows: 65_536, most: 1 }];
        let base = run_scene(policy.clone(), mode, &scene, None, false);
        let pipe = run_scene(policy, mode, &scene, None, true);
        let max_gap = |times: &[Time]| times.windows(2).map(|w| w[1].0 - w[0].0).max().unwrap_or(0);
        let base_gap = max_gap(&base.write_times[&ChatNo(1)]);
        let pipe_gap = max_gap(&pipe.write_times[&ChatNo(1)]);
        assert!(
            pipe_gap <= base_gap + 5_000,
            "{label}: writer max gap grew from {:.1}ms to {:.1}ms",
            base_gap as f64 / 1000.0,
            pipe_gap as f64 / 1000.0
        );
    }
}

/// Every chat's words stay the same bits: zero cross-chat memory taint on 8-card EXL3,
/// 8-card host-experts, and 4-card host-experts when short questions interrupt a 65,536-word read.
#[test]
fn short_bypass_leaves_every_chat_isolated_on_eight_and_four_cards() {
    let benign = |takes: &str, wrote: &str| {
        let experts = |f: &str| f.starts_with("experts_") && [".cache", ".places", ".history"].iter().any(|s| f.ends_with(s));
        let times = |f: &str| f.starts_with("experts_split_") && [".processor", ".links"].iter().any(|s| f.ends_with(s));
        let left = takes == "copy.from" && !wrote.ends_with(".cache");
        (experts(takes) || left) && experts(wrote)
            || times(takes) && wrote.starts_with("experts_") && wrote.ends_with(".mail")
            || KNOWN.contains(&(takes, wrote))
            || (takes, wrote) == ("attention_latent_seek_mixed.blocks", "attention_latent_short.blocks")
    };

    // 8-card EXL3 (OverlapTwo -> short 45w + 1594w -> resume 32K)
    {
        let fit = two_board_tests::exl3_fit(4, 65_536);
        let r = run_scene(
            fit.batching.clone(),
            Mode::Exl3,
            &[
                Event { at: Time(0), rows: 32_768, most: 2 },
                Event { at: Time(1_000_000), rows: 45, most: 8 },
                Event { at: Time(1_000_000), rows: 1_594, most: 8 },
            ],
            Some(ChatNo(2)),
            true,
        );
        assert_eq!(r.long_starts_before_short, 0);
        assert!(packets(&fit.parts, &r.orders) > 0);
        let bad: Vec<_> = strangers(&fit.parts, &r.orders, |_| true)
            .into_iter()
            .filter(|((_, t, w), _)| !benign(t, w))
            .collect();
        assert!(bad.is_empty(), "DS8-EXL3 cross-chat taint: {bad:?}");
    }

    // 8-card host-experts and 4-card host-experts (grouped 65K -> short 45w + 1594w between Group 1 and Group 2)
    for (cards, mode) in [(8usize, Mode::Host8), (4, Mode::Host4)] {
        let fit = one_board_tests::fit(cards, 4, 131_072);
        let r = run_scene(
            fit.batching.clone(),
            mode,
            &[
                Event { at: Time(0), rows: 65_536, most: 2 },
                Event { at: Time(2_000_000), rows: 45, most: 8 },
                Event { at: Time(2_000_000), rows: 1_594, most: 8 },
            ],
            Some(ChatNo(2)),
            true,
        );
        assert_eq!(r.long_starts_before_short, 0, "{cards} cards: short waited for Group 2");
        let bad: Vec<_> = strangers(&fit.parts, &r.orders, |_| true)
            .into_iter()
            .filter(|((_, t, w), _)| !benign(t, w))
            .collect();
        assert!(bad.is_empty(), "DS{cards}-host cross-chat taint: {bad:?}");
    }
}

/// Every `return None` path in `next_short_stages` holds at least one order in `flight`, so a
/// subsequent `done()` always wakes the desk again — including when a `FirstWord` chat leaves
/// mid-pass or when every chat stops.
#[test]
fn next_short_stages_none_paths_always_wake_on_leave_and_stop() {
    let settings = Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 };
    let reply = |o: &Order| -> Vec<Said<Drafts>> {
        o.answers()
            .iter()
            .map(|_| Said { words: vec![Word(9)], logs: None, drafts: Drafts::default() })
            .collect()
    };

    // Path 1: stages == 1, `in_line() >= 1` while a short question waits (`read_short` returns `Turn::Whole`,
    // then `next_short_stages` returns `None`).
    {
        let mut d = Desk::new(Policy::with_pass_for(4, Rows(4092), true).unwrap(), settings);
        let long = d.arrive(make_ask(16_384, 1, 1), Time(0)).unwrap();
        let Some(Command::Pass(o1)) = d.next_pipeline(Time(0)) else { panic!("expected first long chunk") };
        let short = d.arrive(make_ask(45, 2, 1), Time(1_000)).unwrap();
        assert!(d.next_pipeline(Time(1_000)).is_none(), "4-card must return None with 1 order in flight");
        // Completion of `o1` wakes the desk and admits `short`.
        assert!(d.done(o1.piece(), reply(&o1)).is_empty());
        let Some(Command::Pass(o2)) = d.next_pipeline(Time(2_000)) else { panic!("expected short after done") };
        assert_eq!(o2.answers(), vec![short]);
        // Stop both chats mid-flight: draining `o2` reaches `is_idle()`.
        assert!(d.leave(short) && d.leave(long));
        assert!(d.next_pipeline(Time(3_000)).is_none());
        assert!(d.done(o2.piece(), reply(&o2)).is_empty());
        assert!(d.next_pipeline(Time(4_000)).is_none());
        assert!(d.is_idle());
    }

    // Paths 2 & 3: stages == 2, `!writes && has_short` with (a) `in_line() >= 2` and (b) a `FirstWord`
    // order in flight while a 2,500-word (< 4092, >= 2048) short question waits, including `leave` during `FirstWord`.
    for leave_first in [false, true] {
        let mut d = Desk::new(Policy::with_pass_for(8, Rows(4092), false).unwrap().lending_two(false), settings);
        let s1 = d.arrive(make_ask(45, 10, 4), Time(0)).unwrap();
        let s2 = d.arrive(make_ask(45, 11, 4), Time(0)).unwrap();
        let mid = d.arrive(make_ask(2_500, 12, 1), Time(0)).unwrap();
        let Some(Command::Pass(o1)) = d.next_pipeline(Time(0)) else { panic!("o1") };
        let Some(Command::Pass(o2)) = d.next_pipeline(Time(0)) else { panic!("o2") };
        assert_eq!((o1.answers(), o2.answers()), (vec![s1], vec![s2]));
        // Path 2: `in_line() == 2 >= stages()` with `mid` (2,500w) waiting -> returns `None`.
        assert!(d.next_pipeline(Time(1_000)).is_none(), "must wait at in_line == 2");
        if leave_first {
            assert!(d.leave(s1));
        }
        // Complete `o1`: if `s1` left, `!writes` still holds and `o2` has `!answers.is_empty()` -> Path 3 returns `None`.
        let got1 = d.done(o1.piece(), reply(&o1));
        assert_eq!(got1.is_empty(), leave_first);
        if leave_first {
            assert!(d.next_pipeline(Time(2_000)).is_none(), "Path 3 must wait for o2's FirstWord");
            // Even if `s2` ALSO leaves while its FirstWord is in flight, `o2`'s `done` wakes `mid`.
            assert!(d.leave(s2));
            assert!(d.next_pipeline(Time(2_500)).is_none());
            assert!(d.done(o2.piece(), reply(&o2)).is_empty());
            let Some(Command::Pass(o3)) = d.next_pipeline(Time(3_000)) else { panic!("mid must start after o2 done") };
            assert_eq!(o3.answers(), Vec::<ChatNo>::new());
            // Stop `mid` and drain any remaining parts (if `had_company` started `mid` in parts).
            assert!(d.leave(mid));
            assert!(d.done(o3.piece(), reply(&o3)).is_empty());
            while let Some(Command::Pass(drain)) = d.next_pipeline(Time(4_000)) {
                assert!(d.done(drain.piece(), reply(&drain)).is_empty());
            }
            assert!(d.is_idle());
        } else {
            // `s1` started writing -> `o2` finishes -> drain all to idle.
            assert!(d.leave(s1) && d.leave(s2) && d.leave(mid));
            assert!(d.done(o2.piece(), reply(&o2)).is_empty());
            assert!(d.next_pipeline(Time(3_000)).is_none());
            assert!(d.is_idle());
        }
    }

    // Path 4: stages == 2, `!writes && running.any(FirstWord) && flight.any(|f| !f.answers.is_empty())`
    // while a 65,536-word reader is active; test both `leave(short)` mid-FirstWord (long resumes) and full stop.
    for stop_all in [false, true] {
        let mut d = Desk::new(Policy::with_pass_for(8, Rows(4092), false).unwrap().lending_two(false), settings);
        let long = d.arrive(make_ask(65_536, 20, 1), Time(0)).unwrap();
        let Some(Command::Pass(c1)) = d.next_pipeline(Time(0)) else { panic!("c1") };
        let short = d.arrive(make_ask(45, 21, 8), Time(1_000)).unwrap();
        let Some(Command::Pass(os)) = d.next_pipeline(Time(1_000)) else { panic!("short must enter behind c1") };
        assert_eq!(os.answers(), vec![short]);
        // Complete `c1` so `in_line() == 1 < 2`, leaving only `os` (`FirstWord`) in flight while `long` reads.
        assert!(d.done(c1.piece(), vec![]).is_empty());
        // Path 4 returns `None` to hold off `long`'s next full chunk until `short`'s FirstWord lands.
        assert!(d.next_pipeline(Time(2_000)).is_none(), "Path 4 must hold off long chunk behind FirstWord");
        // `short` leaves while its `FirstWord` is still in flight (and in `stop_all`, `long` leaves too).
        assert!(d.leave(short));
        if stop_all {
            assert!(d.leave(long));
        }
        // Still waiting for `os` (which has not returned yet) or resuming once `os` returns.
        assert!(d.done(os.piece(), reply(&os)).is_empty());
        if stop_all {
            assert!(d.next_pipeline(Time(3_000)).is_none());
            assert!(d.is_idle());
        } else {
            // `long` resumes immediately on the wakeup from `os`'s `done`.
            let Some(Command::Pass(c2)) = d.next_pipeline(Time(3_000)) else { panic!("long must resume after short left") };
            let touches_long = match &c2 {
                Order::Read { chunks, .. } => chunks[0].chat() == long,
                Order::Part { work, .. } => work[0].as_ref().is_some_and(|w| w.chunk.chat == long),
                _ => false,
            };
            assert!(touches_long, "expected long to resume, got {c2:?}");
            assert!(d.leave(long));
            assert!(d.done(c2.piece(), reply(&c2)).is_empty());
            // If `c2` entered `lanes` (because `had_company` was true), drain its remaining parts to `is_idle()`.
            while let Some(Command::Pass(drain)) = d.next_pipeline(Time(4_000)) {
                assert!(d.done(drain.piece(), reply(&drain)).is_empty());
            }
            assert!(d.is_idle());
        }
    }
}

/// On 8 cards (`stages() == 2`), `next_short_stages` must not run whole `read_short()` passes
/// while a writer is active; short questions must go in parts so active writers keep interleaving.
#[test]
fn serving_1_eight_card_short_questions_do_not_stall_active_writer() {
    let max_gap = |times: &[Time]| times.windows(2).map(|w| w[1].0 - w[0].0).max().unwrap_or(0);
    let cases = [
        (
            "DS8-EXL3 1x2000w",
            Policy::with_pass_for(8, Rows(4092), false).unwrap(),
            Mode::Exl3,
            vec![
                Event { at: Time(0), rows: 45, most: 400 },
                Event { at: Time(500_000), rows: 2_000, most: 4 },
            ],
        ),
        (
            "DS8-EXL3 4x2000w",
            Policy::with_pass_for(8, Rows(4092), false).unwrap(),
            Mode::Exl3,
            vec![
                Event { at: Time(0), rows: 45, most: 400 },
                Event { at: Time(500_000), rows: 2_000, most: 4 },
                Event { at: Time(500_000), rows: 2_000, most: 4 },
                Event { at: Time(500_000), rows: 2_000, most: 4 },
                Event { at: Time(500_000), rows: 2_000, most: 4 },
            ],
        ),
        (
            "DS8-host 1x767w",
            Policy::with_pass_for(8, Rows(32_736), true).unwrap(),
            Mode::Host8,
            vec![
                Event { at: Time(0), rows: 45, most: 400 },
                Event { at: Time(500_000), rows: 767, most: 4 },
            ],
        ),
        (
            "DS8-host 4x767w",
            Policy::with_pass_for(8, Rows(32_736), true).unwrap(),
            Mode::Host8,
            vec![
                Event { at: Time(0), rows: 45, most: 400 },
                Event { at: Time(500_000), rows: 767, most: 4 },
                Event { at: Time(500_000), rows: 767, most: 4 },
                Event { at: Time(500_000), rows: 767, most: 4 },
                Event { at: Time(500_000), rows: 767, most: 4 },
            ],
        ),
    ];
    let mut violations = Vec::new();
    for (label, policy, mode, scene) in cases {
        let base = run_scene(policy.clone(), mode, &scene, None, false);
        let pipe = run_scene(policy, mode, &scene, None, true);
        let base_gap = max_gap(&base.write_times[&ChatNo(1)]);
        let pipe_gap = max_gap(&pipe.write_times[&ChatNo(1)]);
        eprintln!(
            "{label}: writer max gap before={:.1} ms after={:.1} ms",
            base_gap as f64 / 1000.0,
            pipe_gap as f64 / 1000.0,
        );
        if pipe_gap > base_gap + 5_000 {
            violations.push(format!(
                "{label}: {:.1} ms -> {:.1} ms",
                base_gap as f64 / 1000.0,
                pipe_gap as f64 / 1000.0,
            ));
        }
    }
    assert!(violations.is_empty(), "short questions stalled active writer on 8 cards: {violations:?}");
}
