// SPDX-License-Identifier: Apache-2.0
//! A page hit without the corresponding state is only useful during replay.
use desk::{Batching, Cut, Drafts, Model, Reading, Record, Sizes, Start};
use std::sync::Arc;
use units::{Pos, Rows, Time, Word};

#[derive(Clone)]
pub struct Policy(pub Batching);

/// A slot keeps its saved prompt snapshot at `end` (together with the 4 KB final head-input
/// row and drafter ring) and the input to the most recent pass. A write replaces that live
/// input, leaving the saved prompt snapshot alone until another prompt overwrites the slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Progress {
    Reading(Pos),
    Read { from: Pos, end: Pos },
    Writing { end: Pos },
}

impl Progress {
    fn prompt_end(self) -> Option<Pos> {
        match self {
            Self::Reading(_) => None,
            Self::Read { end, .. } | Self::Writing { end } => Some(end),
        }
    }
}

impl Model for Policy {
    type Memory = Progress;
    type Proposal = Drafts;

    fn batching(&self) -> Option<&Batching> {
        Some(&self.0)
    }
    fn writer_share_after(&self) -> Option<Time> {
        Some(Time(1_000_000))
    }
    fn needs_slot(&self) -> bool {
        true
    }
    fn waypoints(&self) -> u8 {
        crate::memory::waypoint_banks(self.0.drafts.len() as u8)
    }
    fn replay_needs_last(&self) -> bool {
        true
    }
    fn tower(&self) -> Option<desk::Tower> {
        // At most a full pass, the two pictures cut by its ends, and the gap
        // where one picture did not fit at the end of the ring.
        Some(crate::tower::TURNS)
    }
    fn sizes(&self) -> Sizes {
        self.0.sizes()
    }
    fn lag(&self) -> &[u8] {
        &[]
    }
    fn next_chunk(&self, reading: &Reading) -> Cut {
        self.0.next_chunk(reading)
    }
    fn unused(&self) -> Self::Memory {
        Progress::Reading(Pos::ZERO)
    }
    fn reach(&self) -> Rows {
        Rows(0)
    }

    fn begin(&self, memory: &mut Self::Memory, start: Start, saved: Option<Self::Memory>) {
        assert!(
            saved.is_none() && matches!(start, Start::Empty | Start::Slot { .. } | Start::Fork { .. } | Start::Waypoint { .. }),
            "Qwen4 requires a live, copied or waypoint slot, got {start:?}"
        );
        *memory = Progress::Reading(start.at());
    }

    fn ordered(&self, memory: &mut Self::Memory, to: Pos, prompt: &Arc<[Word]>) {
        let end = Pos::of(prompt.len());
        *memory = match *memory {
            Progress::Reading(from) if to == end => Progress::Read { from, end },
            Progress::Reading(_) => Progress::Reading(to),
            Progress::Read { .. } | Progress::Writing { .. } => Progress::Writing { end },
        };
    }

    fn fork(&self, memory: &Self::Memory, prompt: &[Word], words: &[Word]) -> Option<Pos> {
        let at = memory.prompt_end()?;
        let n = at.0 as usize;
        if n == 0 || n != prompt.len() || !words.starts_with(prompt) {
            return None;
        }
        if words.len() > n {
            Some(at)
        } else {
            Some(Pos(at.0 - 1))
        }
    }

    fn pick_up(&self, memory: &Self::Memory, record: Option<&Record>, words: &[Word]) -> Option<Start> {
        let record = record?;
        let n = record.done.0 as usize;
        let old = record.prompt.iter().chain(&record.answer);
        if n > record.prompt.len() && n < words.len() && old.take(n).eq(&words[..n]) {
            return Some(Start::Slot { at: record.done, from_copy: false });
        }
        let end = memory.prompt_end()?;
        let k = end.0 as usize;
        if k == 0 || k != record.prompt.len() || record.done < end || !words.starts_with(&record.prompt) {
            return None;
        }
        if words.len() > k {
            Some(Start::Slot { at: end, from_copy: true })
        } else {
            Some(Start::Slot { at: Pos(end.0 - 1), from_copy: true })
        }
    }
}

#[cfg(test)]
mod repeat_tests {
    use super::*;
    use desk::{Ask, Chunk, Desk, Drafts, Draw, Order, Pass, Question, Said, Save, Settings, Window};
    use std::collections::BTreeMap;
    use units::{ChatNo, Time};

    fn test_batching(slots: u8) -> Batching {
        Batching {
            company: vec![],
            common: 4096,
            window: Window::None,
            drafts: vec![Rows(0); usize::from(slots)],
            read: vec![
                Pass::new(8, 11_300),
                Pass::new(64, 42_700),
                Pass::new(256, 60_600),
                Pass::new(1024, 149_300),
                Pass::new(2048, 271_400),
                Pass::new(4096, 520_000),
            ],
            write: vec![Pass::new(8 * u32::from(slots), 72_000)],
            mixed: false,
            max_wait: Time(242_000),
        }
    }

    fn oracle(words: &[Word], pos: usize) -> Word {
        let mut h = 0x517c_c1b7_2722_0a95u64 ^ (pos as u64);
        for &w in &words[..pos] {
            h = h.wrapping_mul(6364136223846793005).wrapping_add(u64::from(w.0) + 1);
        }
        Word(100 + ((h >> 32) as u32 % 50_000))
    }

    #[test]
    fn repeated_long_prompt_reads_only_last_row_and_emits_same_words() {
        for prompt_len in [1000usize, 8000usize] {
            let prompt: Arc<[Word]> = (0..prompt_len).map(|i| Word(500 + (i as u32 * 31) % 40_000)).collect();
            let mut desk = Desk::new(Policy(test_batching(4)), Settings { slots: 4, longest: Pos(16_384), company_us: 0 });
            let ask = |p: Arc<[Word]>, most: u32| Ask {
                question: Question { prompt: p, most: Rows(most), ends: Arc::from([]), draw: Draw::Greedy, more: None },
                alone: false,
                every_row: false,
            };

            let run_one = |desk: &mut Desk<Policy>, p: Arc<[Word]>, most: u32| -> (Vec<Word>, u32, Option<Start>) {
                let chat = desk.arrive(ask(p.clone(), most), Time(0)).unwrap();
                let mut history = p.to_vec();
                let mut out = Vec::new();
                let mut read_rows = 0u32;
                let mut first_start = None;
                while let Some(order) = desk.next(Time(0)) {
                    let piece = order.piece();
                    let said = match &order {
                        Order::Read { chunks, .. } => {
                            let mut s = Vec::new();
                            for c in chunks {
                                if let Chunk::Read(pr) = c && pr.chat == chat {
                                    if first_start.is_none() {
                                        first_start = pr.start;
                                    }
                                    read_rows += pr.rows.0;
                                    if pr.last.is_some() {
                                        let next = oracle(&history, history.len());
                                        history.push(next);
                                        s.push(Said { words: vec![next], logs: None, drafts: Drafts::default() });
                                    }
                                }
                            }
                            s
                        }
                        Order::Write { rounds, .. } => rounds
                            .iter()
                            .map(|_| {
                                let next = oracle(&history, history.len());
                                history.push(next);
                                Said { words: vec![next], logs: None, drafts: Drafts::default() }
                            })
                            .collect(),
                        _ => panic!("unexpected order"),
                    };
                    for got in desk.done(piece, said) {
                        if got.chat == chat {
                            out.extend(got.words);
                        }
                    }
                    desk.tidy();
                }
                (out, read_rows, first_start)
            };

            // 1. Fresh run: reads all `prompt_len` rows, saves at `prompt_len - 1`.
            let (first_words, first_rows, start1) = run_one(&mut desk, prompt.clone(), 24);
            assert_eq!(first_rows, prompt_len as u32);
            assert_eq!(start1, Some(Start::Empty));
            assert_eq!(first_words.len(), 24);

            // 2. First repeat after a full 24-word answer: resumes from saved snapshot at `end - 1`, reads 1 row, exact same words!
            let (rep1_words, rep1_rows, start2) = run_one(&mut desk, prompt.clone(), 24);
            assert_eq!(rep1_rows, 1, "repeat of {prompt_len}-word prompt must read only 1 row");
            assert_eq!(start2, Some(Start::Slot { at: Pos(prompt_len as u32 - 1), from_copy: true }));
            assert_eq!(rep1_words, first_words, "repeated prompt must emit identical words");

            // 3. Second repeat in the same slot: snapshot is preserved across repeats -> still 1 row and identical words!
            let (rep2_words, rep2_rows, start3) = run_one(&mut desk, prompt.clone(), 24);
            assert_eq!(rep2_rows, 1);
            assert_eq!(start3, Some(Start::Slot { at: Pos(prompt_len as u32 - 1), from_copy: true }));
            assert_eq!(rep2_words, first_words);

            // 4. Unrelated prompt overwrites the slot cleanly and starts from Empty.
            let other: Arc<[Word]> = (0..prompt_len).map(|i| Word(90_000 + i as u32)).collect();
            let (_, other_rows, start4) = run_one(&mut desk, other, 4);
            assert_eq!(other_rows, prompt_len as u32);
            assert_eq!(start4, Some(Start::Empty));
        }
    }

    #[test]
    fn live_fork_of_identical_long_prompt_reads_only_last_row() {
        let prompt: Arc<[Word]> = (0..1000).map(|i| Word(700 + i)).collect();
        let mut desk = Desk::new(Policy(test_batching(4)), Settings { slots: 4, longest: Pos(8192), company_us: 0 });
        let ask = Ask {
            question: Question { prompt: prompt.clone(), most: Rows(16), ends: Arc::from([]), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };
        let c1 = desk.arrive(ask.clone(), Time(0)).unwrap();
        // Read 0..1000 in one pass (saving at end) so c1 is actively writing.
        let p1 = desk.next(Time(0)).unwrap();
        desk.done(p1.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);
        // Arrive an identical prompt while c1 is still writing: must fork c1 at 999 and read only 1 row!
        let c2 = desk.arrive(ask, Time(1)).unwrap();
        let mut c2_start = None;
        let mut c2_rows = 0u32;
        while c2_start.is_none() {
            let order = desk.next(Time(1)).unwrap();
            let piece = order.piece();
            let said = match &order {
                Order::Read { chunks, .. } => {
                    let mut out = Vec::new();
                    for ch in chunks {
                        if let Chunk::Read(pr) = ch && pr.chat == c2 {
                            c2_start = pr.start;
                            c2_rows += pr.rows.0;
                            if pr.last.is_some() {
                                out.push(Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() });
                            }
                        }
                    }
                    out
                }
                Order::Write { rounds, .. } => rounds.iter().map(|_| Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }).collect(),
                _ => panic!("unexpected"),
            };
            desk.done(piece, said);
        }
        assert_eq!(c1, ChatNo(1));
        assert_eq!(c2_start, Some(Start::Fork { from: units::SlotNo(0), at: Pos(999) }));
        assert_eq!(c2_rows, 1);
    }

    #[test]
    fn four_short_1000_word_prompts_pack_prefixes_into_one_pass_and_repeat_in_one_row_each() {
        let mut desk = Desk::new(Policy(test_batching(4)), Settings { slots: 4, longest: Pos(8192), company_us: 0 });
        let prompts: Vec<Arc<[Word]>> = (0..4).map(|i| (0..1000).map(|k| Word(2000 + i * 2000 + k)).collect()).collect();
        for p in &prompts {
            let q = Question { prompt: p.clone(), most: Rows(8), ends: Arc::from([]), draw: Draw::Greedy, more: None };
            desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
        }
        // Fresh: all four 1,000-word prompts pack into ONE 4,000-row pass (saving at end)!
        let pass1 = desk.next(Time(0)).unwrap();
        let Order::Read { chunks, .. } = &pass1 else { panic!("expected packed read") };
        assert_eq!(chunks.len(), 4, "all four 1,000-word prompts should pack into one pass");
        let total1: u32 = chunks.iter().map(|c| match c { Chunk::Read(p) => p.rows.0, _ => 0 }).sum();
        assert_eq!(total1, 4000);
        desk.done(pass1.piece(), vec![Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() }; 4]);
        // Drain writes to completion.
        while let Some(order) = desk.next(Time(0)) {
            let piece = order.piece();
            let Order::Write { rounds, .. } = &order else { panic!("expected writes") };
            desk.done(piece, vec![Said { words: vec![Word(100)], logs: None, drafts: Drafts::default() }; rounds.len()]);
            desk.tidy();
        }
        // Repeat all four prompts: all four resume at 999 and pack into ONE 4-row read pass!
        let mut seen = BTreeMap::<ChatNo, u32>::new();
        for p in &prompts {
            let q = Question { prompt: p.clone(), most: Rows(2), ends: Arc::from([]), draw: Draw::Greedy, more: None };
            desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(1)).unwrap();
        }
        let rep = desk.next(Time(1)).unwrap();
        let Order::Read { chunks, .. } = &rep else { panic!("expected single packed repeat read") };
        assert_eq!(chunks.len(), 4);
        for c in chunks {
            if let Chunk::Read(pr) = c {
                assert_eq!(pr.start, Some(Start::Slot { at: Pos(999), from_copy: true }));
                assert_eq!(pr.rows, Rows(1));
                seen.insert(pr.chat, pr.rows.0);
            }
        }
        assert_eq!(seen.len(), 4);
    }

    #[test]
    fn fresh_prompts_match_release_51_passes() {
        // Release 5.1 (b66586d6): 1,000 words -> one pass [0..1000] saving at end;
        // 8,000 words -> two passes [0..4096 (no save), 4096..8000 (save at end)].
        for (len, want) in [
            (1000usize, vec![(Pos(0), Rows(1000), true, true)]),
            (8000usize, vec![(Pos(0), Rows(4096), false, false), (Pos(4096), Rows(3904), true, true)]),
        ] {
            let mut desk = Desk::new(Policy(test_batching(4)), Settings { slots: 4, longest: Pos(16_384), company_us: 0 });
            let prompt: Arc<[Word]> = (0..len).map(|i| Word(100 + (i as u32 * 17) % 40_000)).collect();
            let q = Question { prompt, most: Rows(2), ends: Arc::from([]), draw: Draw::Greedy, more: None };
            desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
            let mut got = Vec::new();
            while let Some(order) = desk.next(Time(0)) {
                let piece = order.piece();
                match &order {
                    Order::Read { chunks, .. } => {
                        let Chunk::Read(p) = &chunks[0] else { panic!("expected Read") };
                        got.push((p.from, p.rows, p.save == Some(Save::Prompt), p.last.is_some()));
                        let said = if p.last.is_some() { vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }] } else { vec![] };
                        desk.done(piece, said);
                    }
                    Order::Write { .. } => {
                        desk.done(piece, vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }]);
                        break;
                    }
                    _ => panic!("unexpected"),
                }
            }
            assert_eq!(got, want, "fresh {len}-word prompt passes diverged from release 5.1");
        }
    }

    #[test]
    fn repeat_100_words_one_longer_one_shorter_overwrite_and_fork_pages() {
        let mut desk = Desk::new(Policy(test_batching(4)), Settings { slots: 4, longest: Pos(16_384), company_us: 0 });
        let ask = |p: Arc<[Word]>, most: u32, every_row: bool| Ask {
            question: Question { prompt: p, most: Rows(most), ends: Arc::from([]), draw: Draw::Greedy, more: None },
            alone: false,
            every_row,
        };
        let drain_one = |desk: &mut Desk<Policy>, p: Arc<[Word]>, most: u32, every_row: bool| -> (Option<Start>, u32, Pos) {
            let chat = desk.arrive(ask(p, most, every_row), Time(0)).unwrap();
            let mut first_start = None;
            let mut read_rows = 0u32;
            let mut read_only = Pos::ZERO;
            while let Some(order) = desk.next(Time(0)) {
                let piece = order.piece();
                let said = match &order {
                    Order::Read { chunks, .. } => {
                        let mut out = Vec::new();
                        for c in chunks {
                            if let Chunk::Read(pr) = c && pr.chat == chat {
                                if first_start.is_none() {
                                    first_start = pr.start;
                                    read_only = pr.pages.common.read_only;
                                }
                                read_rows += pr.rows.0;
                                if pr.last.is_some() {
                                    out.push(Said { words: vec![Word(77)], logs: None, drafts: Drafts::default() });
                                }
                            }
                        }
                        out
                    }
                    Order::Write { rounds, .. } => rounds.iter().map(|_| Said { words: vec![Word(78)], logs: None, drafts: Drafts::default() }).collect(),
                    _ => panic!("unexpected"),
                };
                desk.done(piece, said);
                desk.tidy();
            }
            (first_start, read_rows, read_only)
        };

        // 1. Prompt of 100 words: fresh (100 rows), then repeat after full answer (at 99, 1 row), twice in a row.
        let p100: Arc<[Word]> = (0..100).map(|i| Word(3000 + i)).collect();
        assert_eq!(drain_one(&mut desk, p100.clone(), 12, false).1, 100);
        for _ in 0..2 {
            let (st, rows, ro) = drain_one(&mut desk, p100.clone(), 12, false);
            assert_eq!(st, Some(Start::Slot { at: Pos(99), from_copy: true }), "100-word repeat must resume at 99");
            assert_eq!(rows, 1);
            assert!(ro >= Pos(100), "KV pages must copy token 99 (read_only={ro:?})");
        }
        // 2. Prompt one word longer (101 words): resumes at `end` (100), NOT 99, reading 1 row (release 5.1!).
        let mut p101_vec = p100.to_vec();
        p101_vec.push(Word(9999));
        let p101: Arc<[Word]> = p101_vec.into();
        let (st, rows, _) = drain_one(&mut desk, p101.clone(), 4, false);
        assert_eq!(st, Some(Start::Slot { at: Pos(100), from_copy: true }), "one word longer must resume at end=100");
        assert_eq!(rows, 1);

        // 3. Prompt one word shorter than kept (100 words < kept 101): starts fresh from Empty.
        let (st, rows, _) = drain_one(&mut desk, p100.clone(), 4, false);
        assert_eq!(st, Some(Start::Empty), "one word shorter than kept 101 must not use 101 snapshot");
        assert_eq!(rows, 100);

        // 4. Another prompt in between overwrites the slot (slots=1 desk), then original prompt starts fresh.
        let mut solo = Desk::new(Policy(test_batching(1)), Settings { slots: 1, longest: Pos(8192), company_us: 0 });
        assert_eq!(drain_one(&mut solo, p100.clone(), 4, false).0, Some(Start::Empty));
        assert_eq!(drain_one(&mut solo, p100.clone(), 4, false).0, Some(Start::Slot { at: Pos(99), from_copy: true }));
        let other: Arc<[Word]> = (0..100).map(|i| Word(8000 + i)).collect();
        assert_eq!(drain_one(&mut solo, other, 4, false).0, Some(Start::Empty));
        assert_eq!(drain_one(&mut solo, p100.clone(), 4, false).0, Some(Start::Empty));

        // 5. every_row on an identical prompt never replays from copy (starts from Empty and reads all 100 rows).
        let (st, rows, _) = drain_one(&mut solo, p100.clone(), 1, true);
        assert_eq!((st, rows), (Some(Start::Empty), 100));

        // 6. Live fork of an identical 1,000-word prompt (1000 % 16 == 8, partial page!) must copy all 8 rows (read_only >= 1000).
        let mut fork_desk = Desk::new(Policy(test_batching(4)), Settings { slots: 4, longest: Pos(8192), company_us: 0 });
        let p1000: Arc<[Word]> = (0..1000).map(|i| Word(5000 + i)).collect();
        fork_desk.arrive(ask(p1000.clone(), 16, false), Time(0)).unwrap();
        let first = fork_desk.next(Time(0)).unwrap();
        fork_desk.done(first.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);
        let c2 = fork_desk.arrive(ask(p1000, 16, false), Time(1)).unwrap();
        let mut fork_ro = None;
        while fork_ro.is_none() {
            let order = fork_desk.next(Time(1)).unwrap();
            let piece = order.piece();
            let said = match &order {
                Order::Read { chunks, .. } => {
                    let mut out = Vec::new();
                    for ch in chunks {
                        if let Chunk::Read(pr) = ch && pr.chat == c2 {
                            assert_eq!(pr.start, Some(Start::Fork { from: units::SlotNo(0), at: Pos(999) }));
                            assert_eq!(pr.rows, Rows(1));
                            fork_ro = Some(pr.pages.common.read_only);
                            out.push(Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() });
                        }
                    }
                    out
                }
                Order::Write { rounds, .. } => rounds.iter().map(|_| Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }).collect(),
                _ => panic!("unexpected"),
            };
            fork_desk.done(piece, said);
        }
        assert!(fork_ro.unwrap() >= Pos(1000), "live fork of 1000-word prompt must copy token 999 (read_only={:?})", fork_ro);
    }
}

#[cfg(test)]
mod waypoint_tests {
    use super::*;
    use desk::{Ask, Chunk, Desk, Drafts, Draw, Order, Pass, Question, Said, Settings, Window};
    use std::collections::BTreeMap;
    use units::{ChatNo, SlotNo, Time};

    fn batching_1c(slots: u8, pages: u32, max_pass: u32) -> Batching {
        let read: Vec<Pass> = [(8, 11_300), (64, 42_700), (256, 60_600), (1024, 149_300), (2048, 271_400), (4096, 520_000)]
            .into_iter()
            .filter(|&(r, _)| r < max_pass)
            .chain([(max_pass, 520_000u64 * u64::from(max_pass) / 4096)])
            .map(|(r, c)| Pass::new(r, c.max(11_300)))
            .collect();
        Batching {
            company: vec![],
            common: pages,
            window: Window::None,
            drafts: vec![Rows(0); usize::from(slots)],
            read,
            write: vec![Pass::new(8 * u32::from(slots), 72_000)],
            mixed: false,
            max_wait: Time(242_000),
        }
    }

    fn make_ask(prompt: Vec<Word>, most: u32) -> Ask {
        Ask {
            question: Question { prompt: prompt.into(), most: Rows(most), ends: Arc::from([]), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        }
    }

    #[derive(Debug, Default)]
    struct Stats {
        start: Option<Start>,
        slot: Option<SlotNo>,
        read_rows: u32,
        read_passes: u32,
        first_from: Option<Pos>,
        first_read_only: Option<Pos>,
    }

    fn drain(desk: &mut Desk<Policy>) -> BTreeMap<ChatNo, Stats> {
        let mut stats = BTreeMap::<ChatNo, Stats>::new();
        while let Some(order) = desk.next(Time(0)) {
            let piece = order.piece();
            let said = match &order {
                Order::Read { chunks, .. } => {
                    let mut out = Vec::new();
                    for ch in chunks {
                        if let Chunk::Read(pr) = ch {
                            let st = stats.entry(pr.chat).or_default();
                            if st.start.is_none() {
                                st.start = pr.start;
                                st.slot = Some(pr.slot);
                                st.first_from = Some(pr.from);
                                st.first_read_only = Some(pr.pages.common.read_only);
                            }
                            st.read_rows += pr.rows.0;
                            st.read_passes += 1;
                            if pr.last.is_some() {
                                out.push(Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() });
                            }
                        }
                    }
                    out
                }
                Order::Write { rounds, .. } => {
                    rounds.iter().map(|_| Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }).collect()
                }
                _ => panic!("unexpected order"),
            };
            desk.done(piece, said);
            desk.tidy();
        }
        stats
    }

    /// Requirement 1 + 2 + 3: eight prompts sharing a long document (16,000 words: 3 whole 4,096-row passes
    /// + 3,712-row remainder, or 140,000 words: 34 passes + 736) arriving sequentially and together.
    #[test]
    fn eight_prompts_same_doc_sequential_and_together() {
        let doc_len = 139_970usize;
        let q_len = 30usize;
        let doc: Vec<Word> = (0..doc_len).map(|i| Word(1000 + (i as u32 * 13) % 50_000)).collect();
        let prompts: Vec<Vec<Word>> = (0..8)
            .map(|k| {
                let mut p = doc.clone();
                p.extend((0..q_len).map(|j| Word(60_000 + k as u32 * 100 + j as u32)));
                p
            })
            .collect();

        // 1. Sequential: Q1 reads all 140,000 words (waypoint at 34 * 4096 = 139,264);
        //    Q2..Q8 each resume from 139,264 and read only 736 words!
        let mut seq = Desk::new(Policy(batching_1c(8, 12_000, 4096)), Settings { slots: 8, longest: Pos(150_000), company_us: 0 });
        let c1 = seq.arrive(make_ask(prompts[0].clone(), 4), Time(0)).unwrap();
        let s1 = drain(&mut seq);
        assert_eq!(s1[&c1].read_rows, 140_000);
        assert_eq!(s1[&c1].slot, Some(SlotNo(0)));

        for (k, p) in prompts.iter().enumerate().skip(1) {
            let ck = seq.arrive(make_ask(p.clone(), 4), Time(k as u64)).unwrap();
            let sk = drain(&mut seq);
            assert_eq!(sk[&ck].read_rows, 736, "sequential Q{} should read only 736 words behind 139,264", k + 1);
            assert_eq!(sk[&ck].first_from, Some(Pos(139_264)));
            assert_ne!(sk[&ck].slot, Some(SlotNo(0)), "Q{} must leave Q1's slot 0 intact for continuation", k + 1);
        }
        // Q1's owner continues in slot 0 after Q2..Q8 forked its waypoint!
        let mut turn2 = prompts[0].clone();
        turn2.extend([Word(42), Word(43), Word(43), Word(43), Word(9999)]);
        let c1_t2 = seq.arrive(make_ask(turn2, 2), Time(20)).unwrap();
        let s1_t2 = drain(&mut seq);
        assert_eq!(s1_t2[&c1_t2].slot, Some(SlotNo(0)), "Q1 continuation must reuse slot 0");
        assert_eq!(s1_t2[&c1_t2].read_rows, 2, "Q1 continuation reads only the last answer word + new word");

        // 2. Together (all 8 arrive at t=0): Q1 cuts its last pass at page-aligned divergence 139,968;
        //    all 8 chats read only 32 rows each behind 139,968 in one packed pass!
        let mut tog = Desk::new(Policy(batching_1c(8, 12_000, 4096)), Settings { slots: 8, longest: Pos(150_000), company_us: 0 });
        let chats: Vec<ChatNo> = prompts.iter().map(|p| tog.arrive(make_ask(p.clone(), 4), Time(0)).unwrap()).collect();
        let st = drain(&mut tog);
        assert_eq!(st[&chats[0]].read_rows, 140_000);
        for (k, &ck) in chats.iter().enumerate().skip(1) {
            assert_eq!(st[&ck].first_from, Some(Pos(139_968)), "together Q{} must start at page-aligned divergence 139,968", k + 1);
            assert_eq!(st[&ck].read_rows, 32, "together Q{} must read only 32 words", k + 1);
        }
    }

    /// Requirement 2: free slot choice gives up longest unused, and NOT the copied slot unless no other exists.
    #[test]
    fn slot_choice_preserves_copied_slot_unless_only_one() {
        let doc: Vec<Word> = (0..4500).map(|i| Word(2000 + i)).collect();
        let mut p1 = doc.clone();
        p1.extend((0..30).map(|i| Word(70_000 + i)));
        let mut p2 = doc.clone();
        p2.extend((0..30).map(|i| Word(80_000 + i)));

        // Fill all 3 slots so Slot 0 is the oldest (since=1), Slot 1 (since=2), Slot 2 (since=3).
        let mut desk = Desk::new(Policy(batching_1c(3, 2048, 4096)), Settings { slots: 3, longest: Pos(8192), company_us: 0 });
        let c0 = desk.arrive(make_ask(p1, 2), Time(0)).unwrap();
        assert_eq!(drain(&mut desk)[&c0].slot, Some(SlotNo(0)));
        for k in 1..3u32 {
            let short: Vec<Word> = (0..64).map(|i| Word(10_000 * k + i)).collect();
            let ck = desk.arrive(make_ask(short, 2), Time(k as u64)).unwrap();
            assert_eq!(drain(&mut desk)[&ck].slot, Some(SlotNo(k as u8)));
        }
        // Now Slot 0 is longest unused (since=1), yet p2 copies from Slot 0's waypoint (4096) ->
        // MUST evict Slot 1 (since=2), NOT Slot 0!
        let c_fork = desk.arrive(make_ask(p2.clone(), 2), Time(10)).unwrap();
        let sf = drain(&mut desk);
        assert_eq!(sf[&c_fork].first_from, Some(Pos(4096)));
        assert_eq!(sf[&c_fork].slot, Some(SlotNo(1)), "must evict longest unused other than copied Slot 0");

        // On a 1-slot desk, no other free slot exists -> must reuse Slot 0 itself!
        let mut solo = Desk::new(Policy(batching_1c(1, 2048, 4096)), Settings { slots: 1, longest: Pos(8192), company_us: 0 });
        let mut p1_solo = doc.clone();
        p1_solo.extend((0..30).map(|i| Word(70_000 + i)));
        solo.arrive(make_ask(p1_solo, 2), Time(0)).unwrap();
        let _ = drain(&mut solo);
        let c2 = solo.arrive(make_ask(p2, 2), Time(1)).unwrap();
        let s2 = drain(&mut solo);
        assert_eq!(s2[&c2].slot, Some(SlotNo(0)));
        assert_eq!(s2[&c2].first_from, Some(Pos(4096)));
        assert_eq!(s2[&c2].read_rows, 434);
    }

    /// Requirement 4: full cache evicting pages invalidates any waypoint whose pages are gone.
    #[test]
    fn evicted_pages_invalidate_waypoint_no_wrong_start() {
        // Small cache: 400 pages = 6,400 tokens. Prompt 1 is 4,500 tokens (282 pages, waypoint at 4096).
        let doc: Vec<Word> = (0..4500).map(|i| Word(3000 + i)).collect();
        let mut p1 = doc.clone();
        p1.push(Word(90_001));
        let mut p2 = doc.clone();
        p2.push(Word(90_002));
        let filler: Vec<Word> = (0..5000).map(|i| Word(100_000 + i)).collect();

        let mut desk = Desk::new(Policy(batching_1c(2, 400, 4096)), Settings { slots: 2, longest: Pos(6400), company_us: 0 });
        desk.arrive(make_ask(p1, 2), Time(0)).unwrap();
        let _ = drain(&mut desk);
        // Filler needs 313 pages -> evicts pages of doc (since 282 + 313 > 400)!
        desk.arrive(make_ask(filler, 2), Time(1)).unwrap();
        let _ = drain(&mut desk);
        // p2 must NOT start at 4096 because doc's pages were evicted!
        let c2 = desk.arrive(make_ask(p2, 2), Time(2)).unwrap();
        let s2 = drain(&mut desk);
        assert_eq!(s2[&c2].first_from, Some(Pos(0)), "evicted pages must prevent waypoint start");
        assert_eq!(s2[&c2].read_rows, 4501);
    }

    #[test]
    fn exact_orders_for_eight_together_and_sequential_plus_ttft_model() {
        let doc_len = 139_970usize;
        let q_len = 30usize;
        let doc: Vec<Word> = (0..doc_len).map(|i| Word(2000 + (i as u32 * 19) % 50_000)).collect();
        let prompts: Vec<Vec<Word>> = (0..8)
            .map(|k| {
                let mut p = doc.clone();
                p.extend((0..q_len).map(|j| Word(70_000 + k as u32 * 100 + j as u32)));
                p
            })
            .collect();

        let mut tog = Desk::new(Policy(batching_1c(8, 12_000, 4096)), Settings { slots: 8, longest: Pos(150_000), company_us: 0 });
        for p in &prompts {
            tog.arrive(make_ask(p.clone(), 2), Time(0)).unwrap();
        }
        let mut read_orders = Vec::new();
        while let Some(order) = tog.next(Time(0)) {
            let piece = order.piece();
            let said = match &order {
                Order::Read { chunks, .. } => {
                    let summary: Vec<_> = chunks
                        .iter()
                        .map(|c| {
                            let Chunk::Read(pr) = c else { panic!("expected read") };
                            (pr.chat, pr.from, pr.rows, pr.start, pr.save, pr.last.is_some())
                        })
                        .collect();
                    read_orders.push(summary);
                    let answers = order.answers().len();
                    vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }; answers]
                }
                Order::Write { rounds, .. } => {
                    vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }; rounds.len()]
                }
                _ => panic!("unexpected order"),
            };
            tog.done(piece, said);
            tog.tidy();
        }
        // Expect 34 full 4096-row passes (pass 34 saves waypoint 0 at 139,264), pass 35 cuts at 139,968
        // (704 rows, saves waypoint 0 at 139,968), and pass 36 packs ALL 8 chats (32 rows each = 256 rows)!
        assert_eq!(read_orders.len(), 36, "expected 34 full + 1 divergence cut + 1 packed tail pass");
        for (i, order) in read_orders.iter().enumerate().take(33) {
            assert_eq!(order.len(), 1);
            assert_eq!(order[0].1, Pos(i as u32 * 4096));
            assert_eq!(order[0].2, Rows(4096));
            assert_eq!(order[0].4, None);
        }
        assert_eq!(read_orders[33][0].1, Pos(33 * 4096));
        assert_eq!(read_orders[33][0].2, Rows(4096));
        assert_eq!(read_orders[33][0].4, Some(desk::Save::Waypoint(0)));
        assert_eq!(read_orders[34].len(), 1);
        assert_eq!(read_orders[34][0].1, Pos(139_264));
        assert_eq!(read_orders[34][0].2, Rows(704));
        assert_eq!(read_orders[34][0].4, Some(desk::Save::Waypoint(0)));
        assert_eq!(read_orders[35].len(), 8, "all 8 chats pack into pass 36");
        for &(chat, from, rows, start, save, last) in &read_orders[35] {
            assert_eq!((from, rows, save, last), (Pos(139_968), Rows(32), Some(desk::Save::Prompt), true));
            if chat == ChatNo(1) {
                assert_eq!(start, None);
            } else {
                assert_eq!(start, Some(Start::Waypoint { bank: 0, at: Pos(139_968) }));
            }
        }
    }

    #[test]
    fn third_chat_from_second_waypoint_and_lru_bank_eviction() {
        let mut desk = Desk::new(Policy(batching_1c(4, 4096, 4096)), Settings { slots: 4, longest: Pos(16_384), company_us: 0 });
        let base: Vec<Word> = (0..10_000).map(|i| Word(500 + i)).collect();

        // Chat 1: 0..6000 -> saves waypoint bank 0 at 4096.
        let mut p1 = base[..5900].to_vec();
        p1.extend((0..100).map(|i| Word(60_000 + i)));
        let c1 = desk.arrive(make_ask(p1, 2), Time(0)).unwrap();
        assert_eq!(drain(&mut desk)[&c1].read_rows, 6000);

        // Chat 2: starts from bank 0 (4096), reads 4096..10000 -> saves waypoint bank 1 at 8192.
        let mut p2 = base[..9900].to_vec();
        p2.extend((0..100).map(|i| Word(61_000 + i)));
        let c2 = desk.arrive(make_ask(p2, 2), Time(1)).unwrap();
        let s2 = drain(&mut desk);
        assert_eq!(s2[&c2].start, Some(Start::Waypoint { bank: 0, at: Pos(4096) }));
        assert_eq!(s2[&c2].read_rows, 10_000 - 4096);

        // Chat 3: shares 0..8500 with Chat 2 -> must pick bank 1 (8192) over bank 0 (4096)!
        let mut p3 = base[..8500].to_vec();
        p3.extend((0..50).map(|i| Word(62_000 + i)));
        let c3 = desk.arrive(make_ask(p3.clone(), 2), Time(2)).unwrap();
        let s3 = drain(&mut desk);
        assert_eq!(s3[&c3].start, Some(Start::Waypoint { bank: 1, at: Pos(8192) }));
        assert_eq!(s3[&c3].read_rows, 8550 - 8192);

        // Chat 4: unrelated 6000-word doc -> evicts LRU bank 0 (bank 1 was just touched by Chat 3!).
        let other: Vec<Word> = (0..6000).map(|i| Word(90_000 + i)).collect();
        let c4 = desk.arrive(make_ask(other, 2), Time(3)).unwrap();
        assert_eq!(drain(&mut desk)[&c4].read_rows, 6000);

        // Chat 5: shares 0..8500 with Chat 2 (bank 1 is still alive!) -> starts from bank 1 at 8192!
        let mut p5 = base[..8500].to_vec();
        p5.extend((0..20).map(|i| Word(64_000 + i)));
        let c5 = desk.arrive(make_ask(p5, 2), Time(4)).unwrap();
        let s5 = drain(&mut desk);
        assert_eq!(s5[&c5].start, Some(Start::Waypoint { bank: 1, at: Pos(8192) }));
        assert_eq!(s5[&c5].read_rows, 8520 - 8192);

        // Chat 6: shares 0..4200 with Chat 1 (bank 0 was evicted by Chat 4!) -> starts from Empty, never wrong bank!
        let mut p6 = base[..4200].to_vec();
        p6.extend((0..20).map(|i| Word(63_000 + i)));
        let c6 = desk.arrive(make_ask(p6, 2), Time(5)).unwrap();
        let s6 = drain(&mut desk);
        assert_eq!(s6[&c6].start, Some(Start::Empty));
        assert_eq!(s6[&c6].read_rows, 4220);
    }

    #[test]
    fn boundary_4097_exact_repeat_vs_last_token_diff() {
        let mut desk = Desk::new(Policy(batching_1c(2, 2048, 4096)), Settings { slots: 2, longest: Pos(8192), company_us: 0 });
        let prefix: Vec<Word> = (0..4096).map(|i| Word(1000 + i)).collect();
        let mut p_a = prefix.clone();
        p_a.push(Word(55_555));
        let mut p_b = prefix;
        p_b.push(Word(66_666));

        // Fresh Prompt A (4097 words): pass 1 saves waypoint at 4096, pass 2 saves prompt snapshot at 4097.
        let c1 = desk.arrive(make_ask(p_a.clone(), 2), Time(0)).unwrap();
        assert_eq!(drain(&mut desk)[&c1].read_rows, 4097);

        // Exact repeat of Prompt A -> Start::Slot { at: 4096, from_copy: true } (End::Replay, NOT Start::Waypoint!).
        let c2 = desk.arrive(make_ask(p_a, 2), Time(1)).unwrap();
        let s2 = drain(&mut desk);
        assert_eq!(s2[&c2].start, Some(Start::Slot { at: Pos(4096), from_copy: true }));
        assert_eq!(s2[&c2].read_rows, 1);

        // Prompt B (same first 4096 words, different token 4096!) -> Start::Waypoint { bank: 0, at: 4096 } (runs layers!).
        let c3 = desk.arrive(make_ask(p_b, 2), Time(2)).unwrap();
        let s3 = drain(&mut desk);
        assert_eq!(s3[&c3].start, Some(Start::Waypoint { bank: 0, at: Pos(4096) }));
        assert_eq!(s3[&c3].read_rows, 1);
    }

    #[test]
    fn cancelled_prompts_mid_pass_between_passes_and_mid_write() {
        let doc: Vec<Word> = (0..4500).map(|i| Word(4000 + i)).collect();
        let mut p1 = doc.clone();
        p1.push(Word(77_001));
        let mut p2 = doc;
        p2.push(Word(77_002));

        // 1. Cancel MID-PASS while Save::Waypoint(0) is in flight -> waypoint MUST NOT be committed!
        let mut d1 = Desk::new(Policy(batching_1c(2, 2048, 4096)), Settings { slots: 2, longest: Pos(8192), company_us: 0 });
        let c1 = d1.arrive(make_ask(p1.clone(), 4), Time(0)).unwrap();
        let o1 = d1.next(Time(0)).unwrap();
        assert!(d1.leave(c1));
        d1.done(o1.piece(), vec![]);
        let c2 = d1.arrive(make_ask(p2.clone(), 4), Time(1)).unwrap();
        let s2 = drain(&mut d1);
        assert_eq!(s2[&c2].start, Some(Start::Empty), "mid-pass cancelled waypoint must never be used");
        assert_eq!(s2[&c2].read_rows, 4501);

        // 2. Cancel BETWEEN PASSES after Save::Waypoint(0) committed -> pages and waypoint ARE committed!
        let mut d2 = Desk::new(Policy(batching_1c(2, 2048, 4096)), Settings { slots: 2, longest: Pos(8192), company_us: 0 });
        let c1 = d2.arrive(make_ask(p1.clone(), 4), Time(0)).unwrap();
        let o1 = d2.next(Time(0)).unwrap();
        d2.done(o1.piece(), vec![]);
        assert!(d2.leave(c1));
        let c2 = d2.arrive(make_ask(p2.clone(), 4), Time(1)).unwrap();
        let s2 = drain(&mut d2);
        assert_eq!(s2[&c2].start, Some(Start::Waypoint { bank: 0, at: Pos(4096) }));
        assert_eq!(s2[&c2].read_rows, 405);

        // 3a. Cancel MID-WRITE while w1 is in flight -> final partial page (4496..4501) is unpublished;
        //     waypoint survives, and c3 (p1) must NOT take a layer-free replay missing pos 4500 in KV!
        let mut d3 = Desk::new(Policy(batching_1c(2, 2048, 4096)), Settings { slots: 2, longest: Pos(8192), company_us: 0 });
        let c1 = d3.arrive(make_ask(p1.clone(), 16), Time(0)).unwrap();
        let o1 = d3.next(Time(0)).unwrap();
        d3.done(o1.piece(), vec![]);
        let o2 = d3.next(Time(0)).unwrap();
        d3.done(o2.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);
        let w1 = d3.next(Time(0)).unwrap();
        assert!(d3.leave(c1));
        d3.done(w1.piece(), vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }]);
        let c2 = d3.arrive(make_ask(p2.clone(), 4), Time(1)).unwrap();
        let s2 = drain(&mut d3);
        assert_eq!(s2[&c2].start, Some(Start::Waypoint { bank: 0, at: Pos(4096) }));
        let c3 = d3.arrive(make_ask(p1.clone(), 4), Time(2)).unwrap();
        let s3 = drain(&mut d3);
        assert_eq!(s3[&c3].start, Some(Start::Waypoint { bank: 0, at: Pos(4096) }));

        // 3b. Cancel BETWEEN WRITES -> partial page IS published, so both saved prompt replay and waypoint survive!
        let mut d4 = Desk::new(Policy(batching_1c(2, 2048, 4096)), Settings { slots: 2, longest: Pos(8192), company_us: 0 });
        let c1 = d4.arrive(make_ask(p1.clone(), 16), Time(0)).unwrap();
        let o1 = d4.next(Time(0)).unwrap();
        d4.done(o1.piece(), vec![]);
        let o2 = d4.next(Time(0)).unwrap();
        d4.done(o2.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);
        let w1 = d4.next(Time(0)).unwrap();
        d4.done(w1.piece(), vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }]);
        assert!(d4.leave(c1));
        let c2 = d4.arrive(make_ask(p2, 4), Time(1)).unwrap();
        let s2 = drain(&mut d4);
        assert_eq!(s2[&c2].start, Some(Start::Waypoint { bank: 0, at: Pos(4096) }));
        let c3 = d4.arrive(make_ask(p1, 4), Time(2)).unwrap();
        let s3 = drain(&mut d4);
        assert_eq!(s3[&c3].start, Some(Start::Slot { at: Pos(4500), from_copy: true }));
    }

    #[test]
    fn live_fork_prompt_and_waypoint_while_writing() {
        let doc: Vec<Word> = (0..4500).map(|i| Word(5000 + i)).collect();
        let mut p1 = doc.clone();
        p1.push(Word(88_001));
        let mut p1_ext = p1.clone();
        p1_ext.push(Word(88_009));
        let mut p2 = doc;
        p2.push(Word(88_002));

        let mut desk = Desk::new(Policy(batching_1c(4, 4096, 4096)), Settings { slots: 4, longest: Pos(8192), company_us: 0 });
        let _c1 = desk.arrive(make_ask(p1.clone(), 16), Time(0)).unwrap();
        let o1 = desk.next(Time(0)).unwrap();
        desk.done(o1.piece(), vec![]);
        let o2 = desk.next(Time(0)).unwrap();
        desk.done(o2.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);
        // Chat 1 is now actively writing in Slot 0. Arrive identical, extended, and diverged prompts!
        let c_same = desk.arrive(make_ask(p1, 4), Time(1)).unwrap();
        let c_ext = desk.arrive(make_ask(p1_ext, 4), Time(1)).unwrap();
        let c_div = desk.arrive(make_ask(p2, 4), Time(1)).unwrap();
        let st = drain(&mut desk);
        assert_eq!(st[&c_same].start, Some(Start::Fork { from: SlotNo(0), at: Pos(4500) }));
        assert_eq!(st[&c_same].read_rows, 1);
        assert_eq!(st[&c_ext].start, Some(Start::Fork { from: SlotNo(0), at: Pos(4501) }));
        assert_eq!(st[&c_ext].read_rows, 1);
        assert_eq!(st[&c_div].start, Some(Start::Waypoint { bank: 0, at: Pos(4096) }));
        assert_eq!(st[&c_div].read_rows, 405);
    }

    #[test]
    fn divergence_cut_skips_when_extra_pass_costs_more() {
        // 1-card desk with an active writer (beside_cap = 1024). Two prompts sharing 16 words + 800-word tails:
        // Without cut: 2 passes of 816 rows (~250.4 ms).
        // With cut at 16: 16-row pass + 800-row pass + 800-row pass (~262.4 ms, cannot pack 800+800 into 1024) -> NO CUT!
        let mut desk = Desk::new(Policy(batching_1c(3, 2048, 4096)), Settings { slots: 3, longest: Pos(8192), company_us: 0 });
        let writer_prompt: Vec<Word> = (0..16).map(|i| Word(10 + i)).collect();
        desk.arrive(make_ask(writer_prompt, 32), Time(0)).unwrap();
        let o0 = desk.next(Time(0)).unwrap();
        desk.done(o0.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);

        let shared_head: Vec<Word> = (0..16).map(|i| Word(500 + i)).collect();
        let mut p1 = shared_head.clone();
        p1.extend((0..800).map(|i| Word(10_000 + i)));
        let mut p2 = shared_head;
        p2.extend((0..800).map(|i| Word(20_000 + i)));
        let c1 = desk.arrive(make_ask(p1, 2), Time(1)).unwrap();
        let _c2 = desk.arrive(make_ask(p2, 2), Time(1)).unwrap();

        let next_read = loop {
            let o = desk.next(Time(1)).unwrap();
            let piece = o.piece();
            if let Order::Read { chunks, .. } = &o {
                let Chunk::Read(pr) = &chunks[0] else { panic!() };
                if pr.chat == c1 {
                    break (pr.from, pr.rows, pr.save);
                }
            }
            let n = o.answers().len();
            desk.done(piece, vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }; n]);
        };
        assert_eq!(next_read, (Pos(0), Rows(816), Some(desk::Save::Prompt)), "must not cut when extra pass costs more");
    }

    #[test]
    fn pictures_in_prompt_waypoint_reuse_and_mismatch() {
        use desk::pictures::{Id, Named, Picture};
        let make_pic = |byte: u8| {
            let mut id = [0u8; 32];
            id[0] = byte;
            Named::new(Picture::new(Id(id), 8, 8, &vec![[-1.0f32; 1176]; 8 * 8 * 4]).unwrap()).unwrap()
        };
        let pic_a = make_pic(1);
        let pic_b = make_pic(2);
        let build = |pic: &Named, tail_base: u32| -> Ask {
            let mut words: Vec<Word> = (0..50).map(|i| Word(100 + i)).collect();
            words.extend(pic.words());
            words.extend((0..4400).map(|i| Word(1000 + i)));
            words.extend((0..30).map(|i| Word(tail_base + i)));
            let more = desk::More::with_pictures(None, vec![pic.clone()]);
            Ask {
                question: Question { prompt: words.into(), most: Rows(2), ends: Arc::from([]), draw: Draw::Greedy, more },
                alone: false,
                every_row: false,
            }
        };

        let mut desk = Desk::new(Policy(batching_1c(3, 4096, 4096)), Settings { slots: 3, longest: Pos(8192), company_us: 0 });
        let run = |desk: &mut Desk<Policy>, ask: Ask| -> (Option<Start>, u32, u32) {
            let chat = desk.arrive(ask, Time(0)).unwrap();
            let mut first_start = None;
            let mut read_rows = 0u32;
            let mut see_orders = 0u32;
            while let Some(order) = desk.next(Time(0)) {
                let piece = order.piece();
                let said = match &order {
                    Order::See { .. } => {
                        see_orders += 1;
                        vec![]
                    }
                    Order::Read { chunks, .. } => {
                        let mut out = Vec::new();
                        for c in chunks {
                            if let Chunk::Read(pr) = c && pr.chat == chat {
                                if first_start.is_none() {
                                    first_start = pr.start;
                                }
                                read_rows += pr.rows.0;
                                if pr.last.is_some() {
                                    out.push(Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() });
                                }
                            }
                        }
                        out
                    }
                    Order::Write { rounds, .. } => {
                        vec![Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }; rounds.len()]
                    }
                    _ => panic!("unexpected"),
                };
                desk.done(piece, said);
                desk.tidy();
            }
            (first_start, read_rows, see_orders)
        };

        // 1. Fresh prompt with pic_a (len = 50 + 64 + 4400 + 30 = 4544):
        //    Pass 1: 0..50 (text before pic), Pass 2: 50..4144 (page-aligned waypoint at 4144!), Pass 3: 4144..4544.
        let (st1, r1, see1) = run(&mut desk, build(&pic_a, 70_000));
        assert_eq!((st1, r1), (Some(Start::Empty), 4544));
        assert!(see1 > 0);

        // 2. Second prompt with SAME pic_a + different question: starts at waypoint 4144, ZERO Order::See!
        let (st2, r2, see2) = run(&mut desk, build(&pic_a, 80_000));
        assert_eq!(st2, Some(Start::Waypoint { bank: 0, at: Pos(4144) }));
        assert_eq!(r2, 4544 - 4144);
        assert_eq!(see2, 0);

        // 3. Third prompt with DIFFERENT pic_b: must NOT match pic_a's waypoint!
        let (st3, r3, see3) = run(&mut desk, build(&pic_b, 90_000));
        assert_eq!((st3, r3), (Some(Start::Empty), 4544));
        assert!(see3 > 0);
    }

    #[test]
    fn pending_waypoint_pins_owner_slot_and_bank_across_order_see() {
        use desk::pictures::{Id, Named, Picture};
        let pic = {
            let mut id = [0u8; 32];
            id[0] = 7;
            Named::new(Picture::new(Id(id), 8, 8, &vec![[-1.0f32; 1176]; 8 * 8 * 4]).unwrap()).unwrap()
        };
        let plain = |p: &[Word], most: u32| Ask {
            question: Question { prompt: p.into(), most: Rows(most), ends: Arc::from([]), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };

        // 2 slots. Chat 1 finishes in Slot 0 (owning Waypoint Bank 0 at 4096).
        // Chat 2 shares 0..4096 and has a picture behind 4096 -> enters Slot 1, issues Order::See first.
        // Chat 3 arrives before Chat 2's first Order::Read -> Slot 0 must stay pinned until Chat 2 reads!
        let mut desk = Desk::new(Policy(batching_1c(2, 4096, 4096)), Settings { slots: 2, longest: Pos(8192), company_us: 0 });
        let prefix: Vec<Word> = (0..4096).map(|i| Word(1000 + i)).collect();
        let mut p1 = prefix.clone();
        p1.extend((0..100).map(|i| Word(50_000 + i)));
        let c1 = desk.arrive(plain(&p1, 1), Time(0)).unwrap();
        let mut slot1 = None;
        while let Some(o) = desk.next(Time(0)) {
            let piece = o.piece();
            let said = match &o {
                Order::Read { chunks, .. } => {
                    let mut out = Vec::new();
                    for c in chunks {
                        if let Chunk::Read(pr) = c {
                            assert_eq!(pr.chat, c1);
                            slot1 = Some(pr.slot);
                            if pr.last.is_some() {
                                out.push(Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() });
                            }
                        }
                    }
                    out
                }
                _ => panic!("unexpected order for c1: {o:?}"),
            };
            desk.done(piece, said);
            desk.tidy();
        }
        let owner_slot = slot1.unwrap();

        let mut p2 = prefix;
        p2.extend((0..20).map(|i| Word(60_000 + i)));
        p2.extend(pic.words());
        p2.extend((0..20).map(|i| Word(61_000 + i)));
        let ask2 = Ask {
            question: Question {
                prompt: p2.into(),
                most: Rows(1),
                ends: Arc::from([]),
                draw: Draw::Greedy,
                more: desk::More::with_pictures(None, vec![pic]),
            },
            alone: false,
            every_row: false,
        };
        let c2 = desk.arrive(ask2, Time(1)).unwrap();
        let o_see = desk.next(Time(1)).unwrap();
        assert!(matches!(o_see, Order::See { .. }), "expected Order::See before Chat 2's first read");
        desk.done(o_see.piece(), vec![]);

        // Chat 3 arrives while Chat 2 is still awaiting its first Order::Read (r.last == PieceNo(0)).
        let p3: Vec<Word> = (0..100).map(|i| Word(90_000 + i)).collect();
        let c3 = desk.arrive(plain(&p3, 1), Time(1)).unwrap();

        let o_next = desk.next(Time(1)).unwrap();
        let Order::Read { chunks, .. } = &o_next else { panic!("expected read order") };
        assert!(
            chunks.iter().all(|c| !matches!(c, Chunk::Read(pr) if pr.chat == c3 && pr.slot == owner_slot)),
            "owner slot {owner_slot:?} must stay pinned while Chat 2 awaits its first waypoint read"
        );
        assert!(
            chunks.iter().any(|c| matches!(c, Chunk::Read(pr) if pr.chat == c2 && pr.start == Some(Start::Waypoint { bank: 0, at: Pos(4096) }))),
            "Chat 2 must issue its waypoint read before Chat 3 can take owner_slot"
        );
        let n = o_next.answers().len();
        desk.done(o_next.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }; n]);
        desk.tidy();

        // Now Chat 2 has read and finished -> Chat 3 can enter and finish cleanly.
        let o_c3 = desk.next(Time(2)).unwrap();
        let Order::Read { chunks, .. } = &o_c3 else { panic!("expected Chat 3 read") };
        assert!(chunks.iter().any(|c| matches!(c, Chunk::Read(pr) if pr.chat == c3)));
    }
}
