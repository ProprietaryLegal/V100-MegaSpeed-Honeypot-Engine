// SPDX-License-Identifier: Apache-2.0
use desk::*;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

#[derive(Clone, Debug)]
struct MultiStaged {
    inner: DeepSeekV41,
    max_rows: usize,
}

impl Model for MultiStaged {
    type Memory = Memory;
    type Proposal = Drafts;
    fn multi_write_rows(&self) -> usize {
        self.max_rows
    }
    fn sizes(&self) -> Sizes {
        self.inner.sizes()
    }
    fn lag(&self) -> &[u8] {
        self.inner.lag()
    }
    fn lends(&self) -> bool {
        self.inner.lends()
    }
    fn next_chunk(&self, reading: &Reading) -> Cut {
        self.inner.next_chunk(reading)
    }
    fn unused(&self) -> Self::Memory {
        self.inner.unused()
    }
    fn begin(&self, m: &mut Self::Memory, s: Start, saved: Option<Self::Memory>) {
        self.inner.begin(m, s, saved)
    }
    fn ordered(&self, m: &mut Self::Memory, to: Pos, p: &Arc<[Word]>) {
        self.inner.ordered(m, to, p)
    }
    fn pick_up(&self, m: &Self::Memory, r: Option<&Record>, w: &[Word]) -> Option<Start> {
        self.inner.pick_up(m, r, w)
    }
    fn reach(&self) -> Rows {
        self.inner.reach()
    }
}

fn ask(prompt_len: u32, salt: u32, most: u32, end_word: Option<Word>) -> Ask {
    let prompt: Arc<[Word]> = (0..prompt_len).map(|i| Word(100 + salt * 500 + i)).collect();
    let ends: Arc<[Word]> = end_word.into_iter().collect();
    Ask {
        question: Question { prompt, most: Rows(most), ends, draw: Draw::Greedy, more: None },
        alone: false,
        every_row: false,
    }
}

#[test]
fn one_to_three_writers_never_pack_multi_chat_rounds() {
    let model = MultiStaged { inner: DeepSeekV41::three_stages(), max_rows: 8 };
    let settings = Settings { slots: 8, longest: Pos(4096), company_us: 0 };
    for count in 1..=3u32 {
        let mut desk = Desk::new(model.clone(), settings);
        for k in 0..count {
            desk.arrive(ask(32, k, 20, None), Time(0)).unwrap();
        }
        let mut line = VecDeque::new();
        for _ in 0..40 {
            while let Some(order) = desk.next(Time(0)) {
                if let Order::Write { rounds, .. } = &order {
                    assert_eq!(rounds.len(), 1, "count={count} must keep solo rounds");
                }
                line.push_back(order);
            }
            let Some(order) = line.pop_front() else { break };
            let said = order
                .answers()
                .iter()
                .map(|_| Said {
                    words: vec![Word(42)],
                    logs: None,
                    drafts: Drafts { words: vec![Word(43), Word(44)], parents: vec![], chances: vec![] },
                })
                .collect();
            desk.done(order.piece(), said);
        }
    }
}

#[test]
fn six_writers_pack_rich_and_weak_drafts_and_isolate_finish_and_departure() {
    let model = MultiStaged { inner: DeepSeekV41::three_stages(), max_rows: 8 };
    let settings = Settings { slots: 8, longest: Pos(4096), company_us: 0 };

    // 1. Rich drafts (5 drafts -> 6 rows wanted each, 6 writers): pairs 2 chats at 4 + 4 = 8 rows across 3 boards.
    // 2. Weak drafts (1 draft -> 2 rows wanted each, 8 writers): packs up to 4 chats at 2+2+2+2 = 8 rows.
    for (num_chats, draft_count, want_max_chats) in [(6u32, 5usize, 2usize), (8u32, 1usize, 3usize)] {
        let mut desk = Desk::new(model.clone(), settings);
        let mut chats = Vec::new();
        for k in 0..num_chats {
            // Chat 0 ends early on EOS Word(999), Chat 1 ends on length=3, others write 15 words.
            let end_w = (k == 0).then_some(Word(999));
            let most = if k == 1 { 3 } else { 30 };
            chats.push(desk.arrive(ask(32, k, most, end_w), Time(0)).unwrap());
        }
        let mut line = VecDeque::new();
        let mut max_packed = 0usize;
        let mut finished: BTreeMap<ChatNo, Finish> = BTreeMap::new();
        let mut departed: Option<ChatNo> = None;
        let mut step = 0u32;
        while finished.len() < (num_chats as usize - usize::from(departed.is_some())) && step < 400 {
            while let Some(order) = desk.next(Time(0)) {
                if let Order::Write { rounds, .. } = &order {
                    let sum: u32 = rounds.iter().map(|r| r.rows.0).sum();
                    assert!(sum <= 8, "packed round exceeded 8 rows: {sum}");
                    max_packed = max_packed.max(rounds.len());
                    // Leave a sibling chat mid-flight while it is inside a multi-chat round.
                    if departed.is_none() && rounds.len() >= 2
                        && let Some(victim) = rounds.iter().map(|r| r.chat).find(|&c| c != chats[0] && c != chats[1])
                    {
                        assert!(desk.leave(victim));
                        departed = Some(victim);
                    }
                }
                line.push_back(order);
            }
            let Some(order) = line.pop_front() else { break };
            step += 1;
            let said = order
                .answers()
                .iter()
                .map(|&chat| {
                    let w = if chat == chats[0] && step > 10 { Word(999) } else { Word(500 + step) };
                    Said {
                        words: vec![w],
                        logs: None,
                        drafts: Drafts {
                            words: (0..draft_count).map(|j| Word(700 + j as u32)).collect(),
                            parents: vec![],
                            chances: vec![],
                        },
                    }
                })
                .collect();
            for got in desk.done(order.piece(), said) {
                assert_ne!(Some(got.chat), departed, "departed chat must not receive words after leave");
                if let Some(f) = got.finish {
                    finished.insert(got.chat, f);
                }
            }
        }
        assert!(max_packed >= want_max_chats, "chats={num_chats} drafts={draft_count}: max_packed={max_packed} < {want_max_chats}");
        let victim = departed.expect("never exercised mid-flight departure inside a multi-chat round");
        assert_eq!(finished.get(&chats[0]), Some(&Finish::EndWord(Word(999))));
        assert_eq!(finished.get(&chats[1]), Some(&Finish::Length));
        for &c in &chats[2..] {
            if c != victim {
                assert_eq!(finished.get(&c), Some(&Finish::Length), "sibling chat {c:?} disturbed");
            }
        }
    }
}

#[test]
fn writers_beside_long_read_stay_single_chat_during_cutting() {
    let model = MultiStaged { inner: DeepSeekV41::three_stages(), max_rows: 8 };
    let settings = Settings { slots: 8, longest: Pos(32768), company_us: 0 };
    let mut desk = Desk::new(model, settings);
    for k in 0..4u32 {
        desk.arrive(ask(32, k, 50, None), Time(0)).unwrap();
    }
    let mut line = VecDeque::new();
    let mut added_reader = false;
    let mut saw_part = false;
    let mut write_after_part = 0usize;
    for step in 0..80u32 {
        while let Some(order) = desk.next(Time(0)) {
            if matches!(order, Order::Part { .. }) {
                saw_part = true;
            }
            if saw_part && let Order::Write { rounds, .. } = &order {
                assert_eq!(rounds.len(), 1, "cutting beside a long read must emit single-chat rounds");
                write_after_part += 1;
            }
            line.push_back(order);
        }
        let Some(order) = line.pop_front() else { break };
        if !added_reader && step == 12 {
            desk.arrive(ask(8192, 99, 5, None), Time(100)).unwrap();
            added_reader = true;
        }
        let said = order
            .answers()
            .iter()
            .map(|_| Said {
                words: vec![Word(42)],
                logs: None,
                drafts: Drafts { words: vec![Word(43), Word(44)], parents: vec![], chances: vec![] },
            })
            .collect();
        desk.done(order.piece(), said);
    }
    assert!(saw_part && write_after_part > 0, "expected single-chat writes interleaved with long-read parts");
}

#[test]
fn balanced_boards_pack_without_idle_stage_and_queue_fourth_when_busy() {
    let model = MultiStaged { inner: DeepSeekV41::three_stages(), max_rows: 8 };
    let settings = Settings { slots: 8, longest: Pos(4096), company_us: 0 };
    // Expected wave of chat counts in flight across 3 boards (rich 5-draft chats, 6 rows wanted each):
    // 1..3: single rounds, <=3 in line;
    // 4: (2, 1, 1); 5: (2, 2, 1); 6: (2, 2, 2) (all <=3 in line);
    // 7: (2, 2, 2, 1); 8: (2, 2, 2, 2) (4 in line so X never waits for P).
    let expected: &[(u32, &[usize])] = &[
        (1, &[1]),
        (2, &[1, 1]),
        (3, &[1, 1, 1]),
        (4, &[2, 1, 1]),
        (5, &[2, 2, 1]),
        (6, &[2, 2, 2]),
        (7, &[2, 2, 2, 1]),
        (8, &[2, 2, 2, 2]),
    ];
    for &(n, want_wave) in expected {
        let mut desk = Desk::new(model.clone(), settings);
        let mut chat_ids = Vec::new();
        for k in 0..n {
            chat_ids.push(desk.arrive(ask(32, k, 200, None), Time(0)).unwrap());
        }
        // Finish all prompt reads so every chat is ready to write at once with an empty line.
        let mut line = VecDeque::new();
        let mut ready_chats = vec![false; n as usize];
        let rich = |order: &Order| -> Vec<Said> {
            order
                .answers()
                .iter()
                .map(|_| Said {
                    words: vec![Word(10)],
                    logs: None,
                    drafts: Drafts { words: (0..5).map(|j| Word(20 + j)).collect(), parents: vec![], chances: vec![] },
                })
                .collect()
        };
        while ready_chats.iter().any(|&r| !r) {
            while let Some(order) = desk.next(Time(0)) {
                line.push_back(order);
            }
            let done = line.pop_front().unwrap();
            for c in done.answers() {
                ready_chats[chat_ids.iter().position(|&id| id == c).unwrap()] = true;
            }
            desk.done(done.piece(), rich(&done));
        }
        while let Some(done) = line.pop_front() {
            desk.done(done.piece(), rich(&done));
        }
        // Now all `n` chats are ready writers; drain all orders the desk launches simultaneously.
        let mut wave = Vec::new();
        while let Some(order) = desk.next(Time(0)) {
            let Order::Write { rounds, .. } = order else { panic!("expected Write, got {order:?}") };
            let sum: u32 = rounds.iter().map(|r| r.rows.0).sum();
            assert!(sum <= 8, "n={n}: round exceeded 8 rows ({sum})");
            wave.push(rounds.len());
        }
        assert_eq!(wave, want_wave, "n={n} writers on 3 boards");
    }
}

#[test]
fn leaving_chats_fall_back_from_four_in_line_to_solo_rounds() {
    let model = MultiStaged { inner: DeepSeekV41::three_stages(), max_rows: 8 };
    let settings = Settings { slots: 8, longest: Pos(4096), company_us: 0 };
    let mut desk = Desk::new(model, settings);
    let chats: Vec<ChatNo> = (0..8u32).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
    let mut line = VecDeque::new();
    let rich = |order: &Order| -> Vec<Said> {
        order
            .answers()
            .iter()
            .map(|_| Said {
                words: vec![Word(42)],
                logs: None,
                drafts: Drafts { words: (0..5).map(|j| Word(50 + j)).collect(), parents: vec![], chances: vec![] },
            })
            .collect()
    };
    // Drive until all 8 chats are writing and 4 rounds are in flight simultaneously.
    let mut saw_four_in_line = false;
    for _ in 0..120 {
        while let Some(order) = desk.next(Time(0)) {
            line.push_back(order);
        }
        if line.len() == 4 && line.iter().all(|o| matches!(o, Order::Write { .. })) {
            saw_four_in_line = true;
            break;
        }
        let done = line.pop_front().unwrap();
        desk.done(done.piece(), rich(&done));
    }
    assert!(saw_four_in_line, "8 writers should queue 4 rounds in line");

    // Five chats leave, leaving 3 writers: pipeline must drop back to <=3 in line and solo rounds only.
    for &c in &chats[3..] {
        assert!(desk.leave(c));
    }
    // Drain the in-flight orders that already contained the departed chats.
    while let Some(done) = line.pop_front() {
        desk.done(done.piece(), rich(&done));
    }
    for _ in 0..20 {
        while let Some(order) = desk.next(Time(0)) {
            if let Order::Write { rounds, .. } = &order {
                assert_eq!(rounds.len(), 1, "3 remaining writers must fall back to single-chat rounds");
            }
            line.push_back(order);
        }
        assert!(line.len() <= 3, "3 writers must not exceed 3 in line, got {}", line.len());
        let done = line.pop_front().unwrap();
        desk.done(done.piece(), rich(&done));
    }
}

#[test]
fn solo_round_keeps_cards_worth_count_when_all_five_chances_are_reported() {
    let model = MultiStaged { inner: DeepSeekV41::three_stages(), max_rows: 8 };
    let settings = Settings { slots: 4, longest: Pos(4096), company_us: 0 };
    for kept in 0..=5usize {
        let mut desk = Desk::new(model.clone(), settings);
        desk.arrive(ask(32, kept as u32, 20, None), Time(0)).unwrap();
        let read = desk.next(Time(0)).unwrap();
        let probs = [0.85f32, 0.70, 0.45, 0.25, 0.10];
        let chances: Vec<Chance> = probs
            .iter()
            .enumerate()
            .map(|(i, &p)| Chance::of_worth(p, i < kept).unwrap())
            .collect();
        let drafts = Drafts {
            words: (0..5).map(|j| Word(900 + j)).collect(),
            parents: vec![],
            chances,
        };
        desk.done(read.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts }]);
        let Order::Write { rounds, .. } = desk.next(Time(0)).unwrap() else { panic!("expected solo Write") };
        assert_eq!(rounds.len(), 1);
        assert_eq!(rounds[0].rows, Rows(1 + kept as u32), "kept={kept} must keep exact solo row count");
        assert_eq!(rounds[0].words.len(), 1 + kept);
    }
}

#[test]
fn solo_guesses_on_only_fires_when_all_five_were_kept_by_worth() {
    #[derive(Clone, Debug)]
    struct GuessModel(DeepSeekV41);
    impl Model for GuessModel {
        type Memory = Memory;
        type Proposal = Drafts;
        fn multi_write_rows(&self) -> usize { 8 }
        fn guesses_on(&self) -> bool { true }
        fn sizes(&self) -> Sizes { self.0.sizes() }
        fn lag(&self) -> &[u8] { self.0.lag() }
        fn lends(&self) -> bool { self.0.lends() }
        fn next_chunk(&self, reading: &Reading) -> Cut { self.0.next_chunk(reading) }
        fn unused(&self) -> Self::Memory { self.0.unused() }
        fn begin(&self, m: &mut Self::Memory, s: Start, saved: Option<Self::Memory>) { self.0.begin(m, s, saved) }
        fn ordered(&self, m: &mut Self::Memory, to: Pos, p: &Arc<[Word]>) { self.0.ordered(m, to, p) }
        fn pick_up(&self, m: &Self::Memory, r: Option<&Record>, w: &[Word]) -> Option<Start> { self.0.pick_up(m, r, w) }
        fn reach(&self) -> Rows { self.0.reach() }
    }

    for (kept, expect_guess) in [(2usize, false), (5usize, true)] {
        let mut desk = Desk::new(
            GuessModel(DeepSeekV41::three_stages()),
            Settings { slots: 4, longest: Pos(4096), company_us: 0 },
        );
        desk.arrive(ask(32, kept as u32, 40, None), Time(0)).unwrap();
        let Command::Pass(read) = desk.next_pipeline(Time(0)).unwrap() else { panic!("expected read") };
        let probs = [0.95f32, 0.90, 0.85, 0.80, 0.75];
        let chances: Vec<Chance> = probs
            .iter()
            .enumerate()
            .map(|(i, &p)| Chance::of_worth(p, i < kept).unwrap())
            .collect();
        desk.done(
            read.piece(),
            vec![Said {
                words: vec![Word(42)],
                logs: None,
                drafts: Drafts { words: (0..5).map(|j| Word(800 + j)).collect(), parents: vec![], chances },
            }],
        );
        let Command::Pass(next) = desk.next_pipeline(Time(0)).unwrap() else { panic!("expected next order") };
        assert_eq!(matches!(next, Order::Guess { .. }), expect_guess, "kept={kept}");
    }
}

#[derive(Clone, Debug)]
struct TimedStaged {
    inner: DeepSeekV41,
    times: WriteTimes,
}

impl Model for TimedStaged {
    type Memory = Memory;
    type Proposal = Drafts;
    fn multi_write_rows(&self) -> usize { 8 }
    fn write_times(&self) -> Option<&WriteTimes> { Some(&self.times) }
    fn sizes(&self) -> Sizes { self.inner.sizes() }
    fn lag(&self) -> &[u8] { self.inner.lag() }
    fn lends(&self) -> bool { self.inner.lends() }
    fn next_chunk(&self, reading: &Reading) -> Cut { self.inner.next_chunk(reading) }
    fn unused(&self) -> Self::Memory { self.inner.unused() }
    fn begin(&self, m: &mut Self::Memory, s: Start, saved: Option<Self::Memory>) { self.inner.begin(m, s, saved) }
    fn ordered(&self, m: &mut Self::Memory, to: Pos, p: &Arc<[Word]>) { self.inner.ordered(m, to, p) }
    fn pick_up(&self, m: &Self::Memory, r: Option<&Record>, w: &[Word]) -> Option<Start> { self.inner.pick_up(m, r, w) }
    fn reach(&self) -> Rows { self.inner.reach() }
}

fn drafts_with_prob(p: f32, kept: usize) -> Drafts {
    let mut all = 1.0f32;
    let chances = (0..5)
        .map(|i| {
            all *= p;
            Chance::of_worth(all, i < kept).unwrap()
        })
        .collect();
    Drafts { words: (0..5).map(|j| Word(600 + j)).collect(), parents: vec![], chances }
}

fn warm_all_writers<M: Model<Proposal = Drafts>>(
    desk: &mut Desk<M>,
    chat_ids: &[ChatNo],
    mut make_drafts: impl FnMut(usize) -> Drafts,
) {
    let mut line = VecDeque::new();
    let mut ready = vec![false; chat_ids.len()];
    while ready.iter().any(|&r| !r) {
        while let Some(order) = desk.next(Time(0)) {
            line.push_back(order);
        }
        let done = line.pop_front().expect("desk stalled during warmup");
        let said = done
            .answers()
            .iter()
            .map(|c| {
                let idx = chat_ids.iter().position(|id| id == c).unwrap();
                ready[idx] = true;
                Said { words: vec![Word(42)], logs: None, drafts: make_drafts(idx) }
            })
            .collect();
        desk.done(done.piece(), said);
    }
    while let Some(done) = line.pop_front() {
        let said = done
            .answers()
            .iter()
            .map(|c| {
                let idx = chat_ids.iter().position(|id| id == c).unwrap();
                Said { words: vec![Word(42)], logs: None, drafts: make_drafts(idx) }
            })
            .collect();
        desk.done(done.piece(), said);
    }
}

/// Cheaper per-chat table (ESTIMATE after `ds12-round` + `old-decode` fuse per-chat attention and drafter
/// into one launch: -0.5 to -1.0 ms/board and recorded multi-chat put_x=0.25 ms).
const CHEAPER_THREE_BOARD_TIMES: WriteTimes = WriteTimes {
    beat: [
        [2740, 3020, 3300, 3600, 3950, 4280,    0,    0],
        [   0, 3450, 3650, 3850, 4050, 4250, 4450, 4650],
        [   0,    0, 3800, 4000, 4200, 4400, 4600, 4800],
        [   0,    0,    0, 4200, 4400, 4600, 4800, 5000],
    ],
    way: [
        [8100,  8800,  9500, 10300, 11100, 12000,     0,     0],
        [   0, 10000, 10600, 11200, 11800, 12400, 13000, 13600],
        [   0,     0, 11000, 11600, 12200, 12800, 13400, 14000],
        [   0,     0,     0, 12200, 12800, 13400, 14000, 14600],
    ],
    part_us: 16_800,
};

/// Regression test for `answers/many2.txt` & `answers/many2-trace.txt`:
/// On today's measured 12-card table (way 2c 8r = 17.8 ms, beat 1c 6r = 4.28 ms), 4 chats of code
/// (4.50 w solo, 3.44 w @ 4r) or prose (2.19 w @ 3.3r) MUST stay solo (1,1,1,1) instead of (2,1,1),
/// because (2,1,1) stalls X behind the 17.8 ms pair (893 w/s vs 1,040 solo).
/// On the cheaper post-join8 table (way 2c 8r = 13.6 ms), 4 chats automatically switch to (2,1,1)
/// purely from the table, with no code change.
#[test]
fn four_chats_stay_solo_on_today_twelve_card_table_and_pack_on_cheaper_table() {
    let settings = Settings { slots: 8, longest: Pos(4096), company_us: 0 };

    // Today's measured 12-card table: 4 chats stay solo (1 chat/round, <= 3 in line) for both code and prose.
    for (label, p, kept) in [("code 4c today", 0.895f32, 5usize), ("prose 4c today", 0.61f32, 3usize)] {
        let model = TimedStaged { inner: DeepSeekV41::three_stages(), times: DeepSeekV41::THREE_BOARD_TIMES };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..4u32).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
        warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(p, kept));
        let mut wave = Vec::new();
        while let Some(order) = desk.next(Time(0)) {
            let Order::Write { rounds, .. } = order else { panic!("expected Write") };
            wave.push(rounds.len());
        }
        assert_eq!(wave, vec![1, 1, 1], "{label}: 4 chats must run solo on today's table");
    }

    // Cheaper post-join8 table: the exact same rule automatically packs 4 chats as (2, 1, 1).
    for (label, p, kept) in [("code 4c cheap", 0.895f32, 5usize), ("prose 4c cheap", 0.61f32, 3usize)] {
        let model = TimedStaged { inner: DeepSeekV41::three_stages(), times: CHEAPER_THREE_BOARD_TIMES };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..4u32).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
        warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(p, kept));
        let mut wave = Vec::new();
        while let Some(order) = desk.next(Time(0)) {
            let Order::Write { rounds, .. } = order else { panic!("expected Write") };
            wave.push(rounds.len());
        }
        assert_eq!(wave, vec![2, 1, 1], "{label}: 4 chats must switch to (2,1,1) on cheaper table");
    }

    // 5 code chats on today's measured table: (2, 1, 1, 1) beats both (2, 2, 1) and solo!
    let model = TimedStaged { inner: DeepSeekV41::three_stages(), times: DeepSeekV41::THREE_BOARD_TIMES };
    let mut desk = Desk::new(model, settings);
    let ids: Vec<ChatNo> = (0..5u32).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
    warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(0.895, 5));
    let mut wave = Vec::new();
    while let Some(order) = desk.next(Time(0)) {
        let Order::Write { rounds, .. } = order else { panic!("expected Write") };
        wave.push(rounds.len());
    }
    assert_eq!(wave, vec![2, 1, 1, 1], "5 code chats on today's table should pack (2,1,1,1)");
}

#[test]
fn prose_chooses_more_chats_and_code_more_rows_and_cheaper_table_packs_three_and_four() {
    let settings = Settings { slots: 8, longest: Pos(4096), company_us: 0 };

    // 1. Today's measured 12-card table with 8 chats:
    //    code (p=0.895) picks (2,2,2,2) -> 2 chats x (4,4) (board-bound 4 pairs in line);
    //    weak prose (p=0.45) picks (3,3,2) -> 3 chats x (2,2,2) (drops low-value 3rd rows: 6 rows total).
    for (p, kept, want_chats, want_rows) in [
        (0.895f32, 5usize, 2usize, vec![4u32, 4]),
        (0.45f32, 2usize, 3usize, vec![2u32, 2, 2]),
    ] {
        let model = TimedStaged { inner: DeepSeekV41::three_stages(), times: DeepSeekV41::THREE_BOARD_TIMES };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..8u32).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
        warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(p, kept));
        let Order::Write { rounds, .. } = desk.next(Time(0)).unwrap() else { panic!("expected Write") };
        let rows: Vec<u32> = rounds.iter().map(|r| r.rows.0).collect();
        assert_eq!(rounds.len(), want_chats, "p={p} today's table");
        assert_eq!(rows, want_rows, "p={p} today's table");
    }

    // 2. Cheaper per-chat table: 8 chats prose (p=0.61) and code (p=0.895) pack 3 chats x (3,3,2)
    //    into 3 rounds; 12 chats prose packs 4 chats x (2,2,2,2) into 3 rounds.
    for (n, p, kept, want_chats, want_rows) in [
        (8u32, 0.61f32, 3usize, 3usize, vec![3u32, 3, 2]),
        (8u32, 0.895f32, 5usize, 3usize, vec![3u32, 3, 2]),
        (12u32, 0.61f32, 3usize, 4usize, vec![2u32, 2, 2, 2]),
    ] {
        let model = TimedStaged { inner: DeepSeekV41::three_stages(), times: CHEAPER_THREE_BOARD_TIMES };
        let mut desk = Desk::new(model, Settings { slots: n as u8, longest: Pos(4096), company_us: 0 });
        let ids: Vec<ChatNo> = (0..n).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
        warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(p, kept));
        let Order::Write { rounds, .. } = desk.next(Time(0)).unwrap() else { panic!("expected Write") };
        let rows: Vec<u32> = rounds.iter().map(|r| r.rows.0).collect();
        assert_eq!(rounds.len(), want_chats, "n={n} p={p} cheaper table");
        assert_eq!(rows, want_rows, "n={n} p={p} cheaper table");
    }
}

#[test]
fn no_ready_chat_waits_more_than_two_rounds_of_others_even_under_mixed_chances() {
    let settings = Settings { slots: 8, longest: Pos(16_384), company_us: 0 };
    for times in [DeepSeekV41::THREE_BOARD_TIMES, CHEAPER_THREE_BOARD_TIMES] {
        let model = TimedStaged { inner: DeepSeekV41::three_stages(), times };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..8u32).map(|k| desk.arrive(ask(32, k, 10_000, None), Time(0)).unwrap()).collect();
        // Half code (high chance), half weak prose (low chance).
        let prob = |i: usize| if i % 2 == 0 { 0.943f32 } else { 0.45f32 };
        warm_all_writers(&mut desk, &ids, |i| drafts_with_prob(prob(i), 5));

        let mut ready = [true; 8];
        let mut waited = [0u32; 8];
        let mut max_waited = 0u32;
        let mut line = VecDeque::new();
        for _ in 0..240 {
            while let Some(order) = desk.next(Time(0)) {
                let Order::Write { rounds, .. } = &order else { panic!("expected Write") };
                let picked: Vec<usize> = rounds
                    .iter()
                    .map(|r| ids.iter().position(|&id| id == r.chat).unwrap())
                    .collect();
                for i in 0..8 {
                    if picked.contains(&i) {
                        ready[i] = false;
                        waited[i] = 0;
                    } else if ready[i] {
                        waited[i] += 1;
                        max_waited = max_waited.max(waited[i]);
                    }
                }
                line.push_back(order);
            }
            let done = line.pop_front().unwrap();
            let said = done
                .answers()
                .iter()
                .map(|c| {
                    let i = ids.iter().position(|id| id == c).unwrap();
                    ready[i] = true;
                    Said { words: vec![Word(42)], logs: None, drafts: drafts_with_prob(prob(i), 5) }
                })
                .collect();
            desk.done(done.piece(), said);
        }
        assert!(max_waited <= 2, "a ready chat waited {max_waited} rounds of others (limit 2)");
    }
}

#[test]
fn equal_chats_stay_within_fifteen_percent_speed_over_two_hundred_rounds() {
    let settings = Settings { slots: 8, longest: Pos(32_768), company_us: 0 };
    let expected_w = |p: f64, rows: usize| -> f64 {
        let (mut chain, mut sum) = (1.0, 1.0);
        for _ in 1..rows {
            chain *= p;
            sum += chain;
        }
        sum
    };
    for times in [DeepSeekV41::THREE_BOARD_TIMES, CHEAPER_THREE_BOARD_TIMES] {
        for (p, kept) in [(0.943f32, 5usize), (0.677f32, 4usize)] {
            for n in 4..=8usize {
                let model = TimedStaged { inner: DeepSeekV41::three_stages(), times };
                let mut desk = Desk::new(model, settings);
                let ids: Vec<ChatNo> = (0..n as u32).map(|k| desk.arrive(ask(32, k, 20_000, None), Time(0)).unwrap()).collect();
                warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(p, kept));
                let mut line = VecDeque::new();
                let mut words = vec![0.0f64; n];
                let mut rounds_done = 0usize;
                while rounds_done < 200 {
                    while let Some(order) = desk.next(Time(0)) {
                        line.push_back(order);
                    }
                    let done = line.pop_front().unwrap();
                    rounds_done += 1;
                    let Order::Write { piece, rounds } = done else { panic!("expected Write") };
                    let mut said = Vec::with_capacity(rounds.len());
                    for r in &rounds {
                        let i = ids.iter().position(|&id| id == r.chat).unwrap();
                        words[i] += expected_w(f64::from(p), r.rows.0 as usize);
                        said.push(Said { words: vec![Word(42)], logs: None, drafts: drafts_with_prob(p, kept) });
                    }
                    desk.done(piece, said);
                }
                let lo = words.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = words.iter().copied().fold(0.0f64, f64::max);
                let spread = (hi - lo) / lo;
                assert!(
                    spread <= 0.15,
                    "n={n} p={p}: spread {:.1}% > 15% (words={words:?})",
                    spread * 100.0
                );
            }
        }
    }
}

#[test]
fn timed_decision_with_eight_chats_costs_under_twenty_microseconds() {
    let settings = Settings { slots: 8, longest: Pos(4096), company_us: 0 };
    let model = TimedStaged { inner: DeepSeekV41::three_stages(), times: DeepSeekV41::THREE_BOARD_TIMES };
    let mut desk = Desk::new(model, settings);
    let ids: Vec<ChatNo> = (0..8u32).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
    let probs = [0.94f32, 0.68, 0.88, 0.55, 0.91, 0.72, 0.62, 0.85];
    warm_all_writers(&mut desk, &ids, |i| drafts_with_prob(probs[i], 5));

    // Benchmark pure decision + round creation on a cloned desk 2,000 times (first order with all 8 ready).
    let iters = 2_000u32;
    let mut probes: Vec<_> = (0..iters).map(|_| desk.clone()).collect();
    let start = std::time::Instant::now();
    for d in &mut probes {
        let order = d.next(Time(0)).unwrap();
        std::hint::black_box(order);
    }
    let avg_us = start.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
    assert!(avg_us < 20.0, "decision with 8 ready chats took {avg_us:.2} us (limit 20 us)");
}

#[test]
fn beside_long_prompt_packs_prose_writers_and_keeps_high_confidence_code_solo() {
    let settings = Settings { slots: 8, longest: Pos(32_768), company_us: 0 };
    for (p, kept, expect_packed) in [(0.55f32, 3usize, true), (0.943f32, 5usize, false)] {
        let model = TimedStaged { inner: DeepSeekV41::three_stages(), times: DeepSeekV41::THREE_BOARD_TIMES };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..6u32).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
        warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(p, kept));
        // Arrive a long 16K prompt while all 6 writers are active.
        desk.arrive(ask(16_384, 99, 10, None), Time(100)).unwrap();

        let mut line = VecDeque::new();
        let mut saw_part = false;
        let mut max_beside_chats = 0usize;
        let mut beside_writes = 0usize;
        for _ in 0..80 {
            while let Some(order) = desk.next(Time(200)) {
                if matches!(order, Order::Part { .. }) {
                    saw_part = true;
                }
                if saw_part && let Order::Write { rounds, .. } = &order {
                    assert!(rounds.iter().all(|r| r.beside_prompt), "expected beside_prompt=true");
                    let sum: u32 = rounds.iter().map(|r| r.rows.0).sum();
                    assert!(sum <= 8);
                    max_beside_chats = max_beside_chats.max(rounds.len());
                    beside_writes += 1;
                }
                line.push_back(order);
            }
            let Some(done) = line.pop_front() else { break };
            let said = done
                .answers()
                .iter()
                .map(|_| Said { words: vec![Word(42)], logs: None, drafts: drafts_with_prob(p, kept) })
                .collect();
            desk.done(done.piece(), said);
        }
        assert!(saw_part && beside_writes > 0);
        if expect_packed {
            assert!(max_beside_chats >= 2, "p={p}: expected packed writers beside long prompt");
        } else {
            assert_eq!(max_beside_chats, 1, "p={p}: high-confidence code writers should stay solo beside long prompt");
        }
    }
}

/// Cheaper 2-board EXL3 table (ESTIMATE after `ds12-round` + `old-decode` batch per-chat attention
/// and drafter into one launch: +300 us per extra chat instead of +1.95 ms, put_x = 0.25 ms).
const CHEAPER_TWO_BOARD_EXL3_TIMES: WriteTimes = WriteTimes {
    beat: [
        [6690, 7124, 7557, 7901,  8382,  8428,     0,     0],
        [   0, 7300, 7720, 8140,  8680,  9220,  9760, 10300],
        [   0,    0, 8020, 8440,  8980,  9520, 10060, 10600],
        [   0,    0,    0, 8740,  9280,  9820, 10360, 10900],
    ],
    way: [
        [11840, 12766, 13748, 14532, 15563, 15839,     0,     0],
        [    0, 12870, 13710, 14550, 15630, 16710, 17790, 18870],
        [    0,     0, 14260, 15100, 16180, 17260, 18340, 19420],
        [    0,     0,     0, 15650, 16730, 17810, 18890, 19970],
    ],
    part_us: 25_000,
};

fn two_stages_exl3() -> DeepSeekV41 {
    DeepSeekV41 {
        stages: vec![Layers { count: 20, full_ms: 30.0 }, Layers { count: 20, full_ms: 34.0 }],
        lag: vec![2],
        ending: Ending::Exact,
        lends: false,
    }
}

#[test]
fn two_board_exl3_solo_wave_shapes_choices_fairness_and_wait_bounds() {
    let settings = Settings { slots: 8, longest: Pos(32_768), company_us: 0 };

    // 1. On today's 8-card EXL3 table:
    //    - 1 and 2 writers stay single-chat solo;
    //    - 3 CODE writers stay SOLO (1, 1) because (2, 1) loses -5.2% (620 -> 588 MEASURED);
    //    - 3 PROSE writers pack (2, 1) (+3% MEASURED);
    //    - 4 writers pack (2, 2); 5 -> (2, 2, 1); 6 -> (2, 2, 2).
    for (label, n, p, kept, want_wave) in [
        ("1c code", 1usize, 0.895f32, 5usize, vec![1usize]),
        ("2c code", 2, 0.895, 5, vec![1, 1]),
        ("3c code stays solo", 3, 0.895, 5, vec![1, 1]),
        ("3c prose packs (2,1)", 3, 0.61, 3, vec![2, 1]),
        ("4c code packs (2,2)", 4, 0.895, 5, vec![2, 2]),
        ("5c code packs (2,2,1)", 5, 0.895, 5, vec![2, 2, 1]),
        ("6c code packs (2,2,2)", 6, 0.895, 5, vec![2, 2, 2]),
    ] {
        let model = TimedStaged { inner: two_stages_exl3(), times: DeepSeekV41::TWO_BOARD_EXL3_TIMES };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..n as u32).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
        warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(p, kept));
        let mut wave = Vec::new();
        while let Some(order) = desk.next(Time(0)) {
            let Order::Write { rounds, .. } = order else { panic!("expected Write") };
            let sum: u32 = rounds.iter().map(|r| r.rows.0).sum();
            assert!(sum <= 8);
            wave.push(rounds.len());
        }
        assert_eq!(wave, want_wave, "2-board EXL3 wave for {label}");
    }

    // 2. On cheaper 2-board table: 3 code writers automatically switch to (2, 1), and 8 writers pack 4 chats (2,2,2,2).
    for (label, n, times, p, kept, want_chats, want_rows) in [
        ("cheap 3c code packs (2,1)", 3u32, CHEAPER_TWO_BOARD_EXL3_TIMES, 0.895f32, 5usize, 2usize, vec![4u32, 4]),
        ("today 6c code (2,2,2)", 6, DeepSeekV41::TWO_BOARD_EXL3_TIMES, 0.895, 5, 2, vec![4, 4]),
        ("today 6c prose (3,3)", 6, DeepSeekV41::TWO_BOARD_EXL3_TIMES, 0.55, 3, 3, vec![3, 3, 2]),
        ("cheap 8c prose (4,4)", 8, CHEAPER_TWO_BOARD_EXL3_TIMES, 0.61, 3, 4, vec![2, 2, 2, 2]),
        ("cheap 8c code (4,4)", 8, CHEAPER_TWO_BOARD_EXL3_TIMES, 0.895, 5, 4, vec![2, 2, 2, 2]),
    ] {
        let model = TimedStaged { inner: two_stages_exl3(), times };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..n).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
        warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(p, kept));
        let Order::Write { rounds, .. } = desk.next(Time(0)).unwrap() else { panic!("expected Write") };
        let rows: Vec<u32> = rounds.iter().map(|r| r.rows.0).collect();
        assert_eq!(rounds.len(), want_chats, "{label}");
        assert_eq!(rows, want_rows, "{label}");
    }

    // 3. No ready chat waits more than 2 rounds of others under mixed workloads, and equal chats
    //    stay within 15% speed over 200 rounds across n = 3..=8 on both tables.
    let expected_w = |p: f64, rows: usize| -> f64 {
        let (mut chain, mut sum) = (1.0, 1.0);
        for _ in 1..rows {
            chain *= p;
            sum += chain;
        }
        sum
    };
    for times in [DeepSeekV41::TWO_BOARD_EXL3_TIMES, CHEAPER_TWO_BOARD_EXL3_TIMES] {
        // Mixed wait bound
        let model = TimedStaged { inner: two_stages_exl3(), times };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..8u32).map(|k| desk.arrive(ask(32, k, 10_000, None), Time(0)).unwrap()).collect();
        let prob = |i: usize| if i % 2 == 0 { 0.943f32 } else { 0.45f32 };
        warm_all_writers(&mut desk, &ids, |i| drafts_with_prob(prob(i), 5));
        let mut ready = [true; 8];
        let mut waited = [0u32; 8];
        let mut max_waited = 0u32;
        let mut line = VecDeque::new();
        for _ in 0..200 {
            while let Some(order) = desk.next(Time(0)) {
                let Order::Write { rounds, .. } = &order else { panic!("expected Write") };
                let picked: Vec<usize> = rounds.iter().map(|r| ids.iter().position(|&id| id == r.chat).unwrap()).collect();
                for i in 0..8 {
                    if picked.contains(&i) {
                        ready[i] = false;
                        waited[i] = 0;
                    } else if ready[i] {
                        waited[i] += 1;
                        max_waited = max_waited.max(waited[i]);
                    }
                }
                line.push_back(order);
            }
            let done = line.pop_front().unwrap();
            let said = done
                .answers()
                .iter()
                .map(|c| {
                    let i = ids.iter().position(|id| id == c).unwrap();
                    ready[i] = true;
                    Said { words: vec![Word(42)], logs: None, drafts: drafts_with_prob(prob(i), 5) }
                })
                .collect();
            desk.done(done.piece(), said);
        }
        assert!(max_waited <= 2, "2-board EXL3 ready chat waited {max_waited} rounds (limit 2)");

        // Fairness over 200 rounds for n = 3..=8
        for (p, kept) in [(0.943f32, 5usize), (0.677f32, 4usize)] {
            for n in 3..=8usize {
                let model = TimedStaged { inner: two_stages_exl3(), times };
                let mut desk = Desk::new(model, settings);
                let ids: Vec<ChatNo> = (0..n as u32).map(|k| desk.arrive(ask(32, k, 20_000, None), Time(0)).unwrap()).collect();
                warm_all_writers(&mut desk, &ids, |_| drafts_with_prob(p, kept));
                let mut line = VecDeque::new();
                let mut words = vec![0.0f64; n];
                for _ in 0..200 {
                    while let Some(order) = desk.next(Time(0)) {
                        line.push_back(order);
                    }
                    let done = line.pop_front().unwrap();
                    let Order::Write { piece, rounds } = done else { panic!("expected Write") };
                    let mut said = Vec::with_capacity(rounds.len());
                    for r in &rounds {
                        let i = ids.iter().position(|&id| id == r.chat).unwrap();
                        words[i] += expected_w(f64::from(p), r.rows.0 as usize);
                        said.push(Said { words: vec![Word(42)], logs: None, drafts: drafts_with_prob(p, kept) });
                    }
                    desk.done(piece, said);
                }
                let lo = words.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = words.iter().copied().fold(0.0f64, f64::max);
                let spread = (hi - lo) / lo;
                assert!(spread <= 0.15, "2-board n={n} p={p}: spread {:.1}% > 15% ({words:?})", spread * 100.0);
            }
        }
    }
}

#[test]
fn chance_ord_keeps_muse_nano_qwen4_ordering_unchanged() {
    // Muse, Nano, and Qwen4 only construct `Chance::of` and `Chance::SURE` (all `kept = true`),
    // so equal probabilities compare Equal and never perturb tie-breaking in `surest.rs` / `batching.rs`.
    let a = Chance::of(0.5).unwrap();
    let b = Chance::of(0.5).unwrap();
    let c = Chance::of(0.75).unwrap();
    assert_eq!(a, Chance::of_worth(0.5, true).unwrap());
    assert_eq!(Chance::SURE, Chance::of_worth(1.0, true).unwrap());
    assert_eq!(a.cmp(&b), std::cmp::Ordering::Equal);
    assert!(a < c && c < Chance::SURE);
    // `of_worth` orders strictly by `parts` first; `kept` only breaks ties on identical parts.
    let lo_kept = Chance::of_worth(0.4, true).unwrap();
    let hi_cut = Chance::of_worth(0.6, false).unwrap();
    assert!(lo_kept < hi_cut);
}

/// Point 6 (`answers/many2-trace.txt`): on a full line (`writers >= B`), a solo round prices every
/// extra row against its marginal busiest-board time in `WriteTimes::beat(1, r)` (~0.35 words for
/// a 5th/6th row on twelve cards) and drops low-chance trailing rows; below `B` writers (including
/// one chat alone), keeps the card's exact `worth` count untouched.
#[test]
fn full_line_solo_round_drops_low_chance_rows_while_unfilled_line_keeps_card_worth() {
    let settings = Settings { slots: 4, longest: Pos(4096), company_us: 0 };
    // Cumulative probabilities: drafts 1..3 strong (0.95, 0.90, 0.85), draft 4 = 0.45, draft 5 = 0.25.
    // Card's `worth` (row_cost = 0.05) keeps all 5 drafts (6 rows), while on a full 3-board line
    // row 6 costs +330 us on X (~0.35 words) so 5 rows (4.15 / 3.95 = 1.051 w/ms) beats 6 rows (4.40 / 4.28 = 1.028 w/ms).
    let make = || {
        let probs = [0.95f32, 0.90, 0.85, 0.45, 0.25];
        Drafts {
            words: (0..5).map(|j| Word(700 + j)).collect(),
            parents: vec![],
            chances: probs.iter().map(|&p| Chance::of_worth(p, true).unwrap()).collect(),
        }
    };

    // 1 and 2 writers (< 3 boards): unfilled line keeps the card's exact `worth` count (6 rows).
    for n in [1u32, 2u32] {
        let model = TimedStaged { inner: DeepSeekV41::three_stages(), times: DeepSeekV41::THREE_BOARD_TIMES };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..n).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
        warm_all_writers(&mut desk, &ids, |_| make());
        let Order::Write { rounds, .. } = desk.next(Time(0)).unwrap() else { panic!("expected Write") };
        assert_eq!(rounds.len(), 1);
        assert_eq!(rounds[0].rows, Rows(6), "n={n} (< B) must keep card worth's 6 rows");
    }

    // 3 writers (== 3 boards, full line): drops the 0.25 5th draft and runs 5 rows!
    {
        let model = TimedStaged { inner: DeepSeekV41::three_stages(), times: DeepSeekV41::THREE_BOARD_TIMES };
        let mut desk = Desk::new(model, settings);
        let ids: Vec<ChatNo> = (0..3u32).map(|k| desk.arrive(ask(32, k, 200, None), Time(0)).unwrap()).collect();
        warm_all_writers(&mut desk, &ids, |_| make());
        let Order::Write { rounds, .. } = desk.next(Time(0)).unwrap() else { panic!("expected Write") };
        assert_eq!(rounds.len(), 1);
        assert_eq!(rounds[0].rows, Rows(5), "n=3 (full line) must drop 0.25 6th row");
    }
}
