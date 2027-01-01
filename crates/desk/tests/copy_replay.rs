// SPDX-License-Identifier: Apache-2.0
//! Replay real public texts from this repository through the real Desk with paper cards
//! and our time model, checking copy-continuation estimation and 3-/5-row round choices.
use desk::*;
use std::collections::{BTreeMap, HashMap};

fn encode(text: &str, vocab: &mut HashMap<String, Word>) -> Vec<Word> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        if b.is_ascii_alphabetic() || b == b'_' {
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
        } else if b.is_ascii_digit() {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else {
            i += text[i..].chars().next().unwrap().len_utf8();
        }
        let tok = &text[start..i];
        let next = Word(10 + vocab.len() as u32);
        let word = *vocab.entry(tok.to_owned()).or_insert(next);
        out.push(word);
    }
    out
}

/// Deterministic paper drafter with realistic code/prose acceptance and calibrated chances.
struct PaperDrafter {
    seed: u32,
    base: f32,
}

impl PaperDrafter {
    fn new(code: bool) -> Self {
        Self { seed: 0x1234_5679, base: if code { 0.80 } else { 0.56 } }
    }

    fn next_u32(&mut self) -> u32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.seed
    }

    fn offer(&mut self, answer: &[Word], at: usize, count: usize) -> Drafts {
        let var = ((self.next_u32() >> 16) % 100) as f32 / 100.0;
        let p = (self.base + (var - 0.5) * 0.35).clamp(0.20, 0.96);
        let mut words = Vec::with_capacity(count);
        let mut chances = Vec::with_capacity(count);
        let mut matched = true;
        for i in 0..count {
            let u = ((self.next_u32() >> 16) & 0xffff) as f32 / 65536.0;
            matched &= u < p && at + i < answer.len();
            let w = if matched { answer[at + i] } else { Word(99_000 + i as u32) };
            words.push(w);
            chances.push(Chance::of(p.powi(i as i32 + 1)).unwrap());
        }
        Drafts { words, chances, parents: vec![] }
    }
}

struct Stats {
    words: usize,
    rounds: usize,
    elapsed_us: u64,
    widths: BTreeMap<u32, usize>,
}

impl Stats {
    fn wpr(&self) -> f64 {
        self.words as f64 / self.rounds as f64
    }
    fn wps(&self) -> f64 {
        self.words as f64 / (self.elapsed_us as f64 / 1e6)
    }
}

/// Replay one `(prompt, answer)` through the real `Desk<Batching>` with measured/estimated
/// round times (`times_us[rows - 1]`). Returns exact words/round, words/sec, and width histogram.
fn replay_batched(prompt: &[Word], answer: &[Word], code: bool, times_us: &[u64]) -> Stats {
    let max_rows = times_us.len() as u32;
    let limit = (prompt.len() + answer.len() + 32) as u32;
    let plan = Batching {
        common: limit.div_ceil(16) + 8,
        window: Window::Paged { pages: 386, rows: Rows(2048) },
        drafts: vec![Rows(max_rows - 1)],
        read: vec![Pass::new(4096, 200_000)],
        write: vec![Pass::new(max_rows, *times_us.last().unwrap())],
        mixed: false,
        max_wait: Time(500_000),
        company: vec![],
    }
    .with_times(vec![times_us.iter().copied().map(Time).collect()])
    .unwrap();

    let mut desk = Desk::new(plan, Settings { slots: 1, longest: Pos(limit), company_us: 0 });
    let question = Question {
        more: None,
        prompt: prompt.into(),
        most: Rows(answer.len() as u32),
        ends: Default::default(),
        draw: Draw::Greedy,
    };
    desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();

    let mut drafter = PaperDrafter::new(code);
    let mut at = 0usize;
    let mut rounds = 0usize;
    let mut elapsed_us = 0u64;
    let mut widths = BTreeMap::new();

    while !desk.is_idle() {
        let order = desk.next(Time(elapsed_us)).unwrap();
        desk.tidy();
        let take = match &order {
            Order::Read { .. } => order.answers().len(),
            Order::Write { rounds: group, .. } => {
                let [r] = &group[..] else { panic!("one writer") };
                assert_eq!(r.words[0], answer[at - 1]);
                assert_eq!(r.from.0 as usize, prompt.len() + at - 1);
                rounds += 1;
                *widths.entry(r.rows.0).or_default() += 1;
                elapsed_us += times_us[r.rows.0 as usize - 1];
                1 + r.words[1..].iter().zip(&answer[at..]).take_while(|(a, b)| a == b).count()
            }
            other => panic!("unexpected order {other:?}"),
        };
        let replies = if take == 0 {
            vec![]
        } else {
            let next_at = at + take;
            let drafts = if next_at < answer.len() {
                drafter.offer(answer, next_at, 5.min(answer.len() - next_at))
            } else {
                Drafts::default()
            };
            vec![Said { logs: None, words: answer[at..next_at].to_vec(), drafts }]
        };
        let got = desk.done(order.piece(), replies);
        let delivered: Vec<Word> = got.into_iter().flat_map(|g| g.words).collect();
        assert_eq!(delivered, answer[at..at + take]);
        at += take;
    }
    assert_eq!(at, answer.len());
    Stats { words: answer.len() - 1, rounds, elapsed_us, widths }
}

#[test]
fn public_text_replay_picks_short_rounds_on_prose_and_recovers_after_edits() {
    let desk_rs = include_str!("../src/desk.rs");
    let design_md = include_str!("../../../docs/DESIGN.md");
    let v100_arch = include_str!("../../../docs/v100/architecture.md");
    let v100_kern = include_str!("../../../docs/v100/kernels.md");
    let drafts_md = include_str!("../../../docs/drafts.md");

    let mut vocab = HashMap::new();
    let lines: Vec<&str> = desk_rs.lines().take(250).collect();
    let src1 = lines.join("\n");
    let ans1 = lines
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let mut s = l.replace("flight", "in_flight");
            if [25, 60, 95, 130, 170, 210].contains(&i) {
                s.push_str(" // checked");
            }
            s
        })
        .collect::<Vec<_>>()
        .join("\n");
    let ans2 = lines
        .iter()
        .take(140)
        .enumerate()
        .map(|(i, l)| if i % 4 == 0 { format!("{l} // ok") } else { (*l).to_owned() })
        .collect::<Vec<_>>()
        .join("\n");
    let d_w: Vec<&str> = design_md.split_whitespace().collect();
    let c_w: Vec<&str> = v100_arch.split_whitespace().collect();
    let src3 = format!("{design_md}\n\n{v100_arch}");
    let mut ans3_words = vec!["The", "engine", "states:"];
    ans3_words.extend_from_slice(&d_w[40..70]);
    ans3_words.extend(["On", "rounds", "and", "memory:"]);
    ans3_words.extend_from_slice(&d_w[350..450]);
    ans3_words.extend(["On", "Volta", "hardware:"]);
    ans3_words.extend_from_slice(&c_w[120..420]);
    ans3_words.extend(["On", "determinism:"]);
    ans3_words.extend_from_slice(&d_w[700..760]);
    let ans3 = ans3_words.join(" ");
    let ans4 = (0..15)
        .map(|k| {
            format!(
                "Step {}: inspect and update:\n{}\n{}\nThis preserves slot ordering before the next order.\n",
                k + 1,
                lines[k * 45 % 240 + 5],
                lines[k * 45 % 240 + 6]
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let kern_cut = v100_kern.char_indices().nth(4000).map_or(v100_kern.len(), |(i, _)| i);
    let ans5 = format!("{drafts_md}\n{}", &v100_kern[..kern_cut]);
    // Ten deceptive 6-word overlaps from DESIGN.md (breaking immediately) followed by a 300-word verbatim quote.
    let mut poisoned_words: Vec<&str> = Vec::new();
    for k in 0..10 {
        let at = 20 + k * 25;
        poisoned_words.extend_from_slice(&d_w[at..at + 6]);
        poisoned_words.extend(["diverges", "completely", "from", "the", "original", "text", "here", "and", "moves", "on", "to", "another", "unrelated", "sentence", "before", "trying", "again", "now."]);
    }
    poisoned_words.extend_from_slice(&c_w[100..400]);
    let ans6 = poisoned_words.join(" ");

    let workloads = [
        ("rewrite", encode(&src1, &mut vocab), encode(&ans1, &mut vocab), true),
        ("edits", encode(&src1, &mut vocab), encode(&ans2, &mut vocab), true),
        ("cite", encode(&src3, &mut vocab), encode(&ans3, &mut vocab), false),
        ("agent", encode(&src1, &mut vocab), encode(&ans4, &mut vocab), false),
        ("essay", encode(v100_arch, &mut vocab), encode(&ans5, &mut vocab), false),
        ("recover", encode(&src3, &mut vocab), encode(&ans6, &mut vocab), false),
    ];

    // DeepSeek 12c measured (1..=6 from budget-w12.txt) + estimated (7..=16 from notes/copies.md), us.
    let t12: [u64; 16] = [
        10600, 11199, 11627, 12476, 13125, 14092, 15000, 15940,
        16900, 17850, 18800, 19730, 20500, 21250, 22000, 22700,
    ];
    for (name, prompt, answer, code) in &workloads {
        let s6 = replay_batched(prompt, answer, *code, &t12[..6]);
        let s8 = replay_batched(prompt, answer, *code, &t12[..8]);
        let s16 = replay_batched(prompt, answer, *code, &t12);
        println!(
            "{name:8} | 6r: {:.2} w/r {:5.0} w/s {:?} | 8r: {:.2} w/r {:5.0} w/s | 16r: {:.2} w/r {:5.0} w/s {:?}",
            s6.wpr(), s6.wps(), s6.widths, s8.wpr(), s8.wps(), s16.wpr(), s16.wps(), s16.widths
        );
        if *name == "essay" {
            // Confirm the desk already picks 3- and 5-row rounds on prose without any new kernel.
            assert!(s6.widths.get(&3).copied().unwrap_or(0) > 50, "expected 3-row rounds on essay: {:?}", s6.widths);
            assert!(s6.widths.get(&5).copied().unwrap_or(0) > 50, "expected 5-row rounds on essay: {:?}", s6.widths);
        }
        if *name == "rewrite" || *name == "cite" {
            assert!(s16.wps() > s6.wps() * 1.25, "{name}: 16r should beat 6r by >25%");
        }
    }
}

/// One-board (four-card) staged DeepSeek uses `Copies` via `prepare_writer` without pipelining ahead.
#[test]
fn single_stage_deepseek_uses_prompt_copies() {
    #[derive(Clone)]
    struct OneBoard(DeepSeekV41);
    impl Model for OneBoard {
        type Memory = Memory;
        type Proposal = Drafts;
        fn sizes(&self) -> Sizes { self.0.sizes() }
        fn lag(&self) -> &[u8] { &[] }
        fn next_chunk(&self, r: &Reading) -> Cut { self.0.next_chunk(r) }
        fn unused(&self) -> Memory { self.0.unused() }
        fn begin(&self, m: &mut Memory, start: Start, saved: Option<Memory>) { self.0.begin(m, start, saved) }
        fn ordered(&self, m: &mut Memory, to: Pos, p: &std::sync::Arc<[Word]>) { self.0.ordered(m, to, p) }
        fn pick_up(&self, m: &Memory, r: Option<&Record>, words: &[Word]) -> Option<Start> { self.0.pick_up(m, r, words) }
        fn reach(&self) -> Rows { self.0.reach() }
    }
    let model = OneBoard(DeepSeekV41 {
        stages: vec![Layers { count: 40, full_ms: 34. }],
        lag: vec![],
        ending: Ending::Alone,
        lends: false,
    });
    let mut desk = Desk::new(model, Settings { slots: 2, longest: Pos(512), company_us: 0 });
    let passage: Vec<Word> = (100..160).map(Word).collect();
    let mut prompt = passage.clone();
    prompt.extend_from_slice(&passage[..8]);
    let question = Question { prompt: prompt.into(), most: Rows(30), ends: [Word(1)].into(), draw: Draw::Greedy, more: None };
    desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let Some(Command::Pass(read @ Order::Read { .. })) = desk.next_pipeline(Time(1)) else { panic!("first read") };
    desk.tidy();
    desk.done(read.piece(), vec![Said { words: vec![passage[8]], drafts: Drafts { words: vec![Word(999); 5], ..Default::default() }, logs: None }]);
    let Some(Command::Pass(Order::Write { piece, rounds })) = desk.next_pipeline(Time(2)) else { panic!("first write") };
    // Replaced the bad neural drafts with the 6-row prompt copy, and issued no follower ahead.
    assert_eq!(rounds[0].words, passage[8..14]);
    assert!(desk.next_pipeline(Time(2)).is_none());
    desk.done(piece, vec![Said { words: passage[9..15].to_vec(), drafts: Drafts::default(), logs: None }]);
}

/// Regression from `1 - 1.2 / n` ignoring copy miss history in `propose()`, `chances()`, and `pays()`:
/// on a 40-row table whose rows share a 20-word prefix before 10 differing words, `67f655e8` achieves
/// 354.9 w/s under `T12` (16r). Blended length + history must stay within 1% of old pricing.
#[test]
fn copies_2_length_price_regresses_table_throughput_over_three_percent() {
    let t12: [u64; 16] = [
        10600, 11199, 11627, 12476, 13125, 14092, 15000, 15940,
        16900, 17850, 18800, 19730, 20500, 21250, 22000, 22700,
    ];
    let mut prompt = Vec::new();
    let mut answer = Vec::new();
    for row in 0..40u32 {
        let shared: Vec<Word> = (0..20u32).map(|j| Word(200 + row * 200 + j)).collect();
        prompt.extend_from_slice(&shared);
        for j in 0..10u32 {
            prompt.push(Word(30_000 + row * 30 + j));
        }
        prompt.extend_from_slice(&shared);
        for j in 0..10u32 {
            prompt.push(Word(40_000 + row * 30 + j));
        }
        answer.extend_from_slice(&shared);
        for j in 0..10u32 {
            answer.push(Word(50_000 + row * 30 + j));
        }
    }
    let limit = (prompt.len() + answer.len() + 64) as u32;
    let plan = Batching {
        common: limit.div_ceil(16) + 8,
        window: Window::Paged { pages: 386, rows: Rows(2048) },
        drafts: vec![Rows(15)],
        read: vec![Pass::new(4096, 200_000)],
        write: vec![Pass::new(16, t12[15])],
        mixed: false,
        max_wait: Time(500_000),
        company: vec![],
    }
    .with_times(vec![t12.iter().copied().map(Time).collect()])
    .unwrap();
    let mut desk = Desk::new(plan, Settings { slots: 1, longest: Pos(limit), company_us: 0 });
    let q = Question {
        more: None,
        prompt: prompt.into(),
        most: Rows(answer.len() as u32),
        ends: Default::default(),
        draw: Draw::Greedy,
    };
    desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
    let mut seed = 0x1234_5679u32;
    let mut next_u32 = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed
    };
    let mut at = 0usize;
    let mut elapsed_us = 0u64;
    while !desk.is_idle() {
        let order = desk.next(Time(elapsed_us)).unwrap();
        desk.tidy();
        let take = match &order {
            Order::Read { .. } => order.answers().len(),
            Order::Write { rounds: group, .. } => {
                let [r] = &group[..] else { panic!("one writer") };
                elapsed_us += t12[r.rows.0 as usize - 1];
                1 + r.words[1..].iter().zip(&answer[at..]).take_while(|(a, b)| a == b).count()
            }
            other => panic!("unexpected {other:?}"),
        };
        let replies = if take == 0 {
            vec![]
        } else {
            let next_at = at + take;
            let count = 5.min(answer.len() - next_at);
            let mut words = Vec::with_capacity(count);
            let mut chances = Vec::with_capacity(count);
            let mut matched = true;
            for i in 0..count {
                let u = ((next_u32() >> 16) & 0xffff) as f32 / 65536.0;
                matched &= u < 0.90 && next_at + i < answer.len();
                words.push(if matched { answer[next_at + i] } else { Word(99_000 + i as u32) });
                chances.push(Chance::of(0.90f32.powi(i as i32 + 1)).unwrap());
            }
            vec![Said { logs: None, words: answer[at..next_at].to_vec(), drafts: Drafts { words, chances, parents: vec![] } }]
        };
        desk.done(order.piece(), replies);
        at += take;
    }
    let wps = (answer.len() - 1) as f64 / (elapsed_us as f64 / 1e6);
    // Old pricing (67f655e8) achieves 354.9 w/s on this exact trace.
    let old_wps = 354.9;
    eprintln!("copies_2 table replay: {wps:.1} w/s vs old {old_wps:.1} w/s ({:+.2}%)", (wps / old_wps - 1.0) * 100.0);
    assert!(
        wps >= old_wps * 0.99,
        "new copy pricing wrote {wps:.1} w/s vs old {old_wps:.1} w/s ({:+.2}%, worse than -1%)",
        (wps / old_wps - 1.0) * 100.0
    );
}
