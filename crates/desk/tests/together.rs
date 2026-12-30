// SPDX-License-Identifier: Apache-2.0
//! Drive the public interface. page_capacity counts physical pages, not references.
use desk::*;

fn ask(first: u32, count: u32, most: u32) -> Ask {
    Ask {
        question: Question {
            more: None,
            prompt: (first..first + count).map(Word).collect(),
            most: Rows(most),
            ends: [Word(0)].into(),
            draw: Draw::Greedy,
        },
        alone: false,
        every_row: false,
    }
}

fn model(pages: u32) -> Batching {
    Batching {
        company: vec![],
        common: pages,
        window: Window::None,
        mixed: false,
        read: vec![Pass::new(16, 8), Pass::new(32, 16), Pass::new(64, 32)],
        write: vec![Pass::new(4, 4)],
        max_wait: Time(20),
        drafts: vec![Rows(3), Rows(1), Rows(0), Rows(0)],
    }
}

fn desk(m: Batching) -> Desk<Batching> {
    Desk::new(m, Settings { slots: 4, longest: Pos(1024), company_us: 0 })
}

fn read(d: &mut Desk<Batching>) -> (PieceNo, Vec<Prompt>) {
    let Order::Read { piece, chunks } = d.next(Time(0)).expect("reader stalled") else { panic!("expected prompt") };
    (
        piece,
        chunks
            .into_iter()
            .map(|c| match c {
                Chunk::Read(p) => p,
                _ => panic!("unexpected writer"),
            })
            .collect(),
    )
}

fn said(_chat: ChatNo, words: &[u32]) -> Said {
    Said {
        logs: None,
        words: words.iter().copied().map(Word).collect(),
        drafts: Drafts { chances: vec![], words: (50..55).map(Word).collect(), parents: vec![0, 0, 1, 2, 3] },
    }
}

#[test]
fn different_answers_and_rejected_drafts_keep_row_order() {
    let mut d = desk(model(6));
    let a = d.arrive(ask(10, 16, 8), Time(0)).unwrap();
    let b = d.arrive(ask(50, 15, 8), Time(0)).unwrap();
    let (p, prompts) = read(&mut d);
    assert_eq!(
        prompts.iter().map(|r| (r.chat, r.from, r.rows, r.pages.common.add.len())).collect::<Vec<_>>(),
        // The shorter one is due first.
        [(b, Pos(0), Rows(15), 1), (a, Pos(0), Rows(16), 1)]
    );
    assert_ne!(prompts[0].slot, prompts[1].slot);
    assert!(d.next(Time(1)).is_none());
    d.done(p, vec![said(b, &[9]), said(a, &[5])]);
    let order = d.next(Time(2)).unwrap();
    let Order::Write { piece, rounds } = order else { panic!() };
    assert_eq!(rounds.iter().map(|r| (r.chat, r.rows, r.pages.common.add.len())).collect::<Vec<_>>(), [(a, Rows(2), 1), (b, Rows(2), 1)]);
    let got = d.done(piece, vec![said(a, &[6]), said(b, &[0, 99])]);
    assert_eq!(got[1], Got { logs: None, chat: b, words: vec![Word(0)], finish: Some(Finish::EndWord(Word(0))) });
    let Order::Write { rounds, .. } = d.next(Time(7)).unwrap() else { panic!() };
    assert_eq!((rounds[0].chat, rounds[0].from, rounds[0].rows, rounds[0].pages.common.add.len()), (a, Pos(17), Rows(4), 0));
}

#[test]
fn simultaneous_fork_has_one_producer_and_reserves_the_rest() {
    let mut d = desk(model(3));
    let a = d.arrive(ask(100, 17, 3), Time(0)).unwrap();
    let b = d.arrive(ask(100, 18, 3), Time(0)).unwrap();
    let c = d.arrive(ask(200, 1, 1), Time(0)).unwrap();
    let (p, first) = read(&mut d);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].chat, a);
    d.done(p, vec![said(a, &[8])]);
    let (p, second) = read(&mut d);
    assert_eq!(second.len(), 1);
    let fork = &second[0];
    assert_eq!((fork.chat, fork.from, fork.rows, fork.pages.common.read_only), (b, Pos(16), Rows(2), Pos(16)));
    assert_eq!(first[0].pages.common.add[0], fork.pages.common.add[0]);
    assert_ne!(first[0].pages.common.add[1], fork.pages.common.add[1]);
    d.done(p, vec![said(b, &[9])]);
    let Order::Write { piece, rounds } = d.next(Time(0)).unwrap() else { panic!() };
    assert_eq!(rounds.len(), 2);
    assert!(d.leave(a));
    let got = d.done(piece, vec![said(a, &[12]), said(b, &[8, 7])]);
    assert_eq!(got.len(), 1);
    assert_eq!((got[0].chat, got[0].finish), (b, Some(Finish::Length)));
    let (p, last) = read(&mut d);
    assert_eq!(last[0].chat, c);
    d.done(p, vec![said(c, &[8])]);
    assert!(d.is_idle());
}

#[test]
fn a_waiting_chat_can_share_a_page_completed_by_a_writer() {
    // Three pages fit two two-page reservations only after the first page is shared.
    let mut plan = model(3);
    plan.drafts.fill(Rows(0));
    let mut d = Desk::new(plan, Settings { slots: 2, longest: Pos(32), company_us: 0 });
    let writer = d.arrive(ask(1, 15, 16), Time(0)).unwrap();
    let (piece, start) = read(&mut d);
    d.done(piece, vec![said(writer, &[16])]);
    let reader = d.arrive(ask(1, 17, 1), Time(0)).unwrap();
    let round = d.next(Time(0)).unwrap();
    assert_eq!(round.answers(), [writer]);
    d.done(round.piece(), vec![said(writer, &[17])]);
    let (piece, prompts) = read(&mut d);
    assert_eq!(prompts.len(), 1);
    let p = &prompts[0];
    assert_eq!((p.chat, p.from, p.rows), (reader, Pos(16), Rows(1)));
    assert_eq!(p.pages.common.add[0], start[0].pages.common.add[0]);
    assert_eq!(d.done(piece, vec![said(reader, &[18])])[0].finish, Some(Finish::Length));
}

#[test]
fn omitted_limit_reserves_only_the_prompt_and_1024_rows() {
    // Two independent 16-row prompts and 1,024 rows each fill 130 pages.
    let mut d = Desk::new(model(130), Settings { slots: 4, longest: Pos(2080), company_us: 0 });
    for i in 1..=3 {
        d.arrive(ask(i * 100, 16, u32::MAX), Time(0)).unwrap();
    }
    let (p, ps) = read(&mut d);
    assert_eq!(ps.iter().map(|p| p.chat).collect::<Vec<_>>(), [ChatNo(1), ChatNo(2)]);
    assert!(ps.iter().all(|p| p.pages.common.add.len() == 1));
    d.done(p, vec![said(ChatNo(1), &[0]), said(ChatNo(2), &[0])]);
    assert_eq!(read(&mut d).1[0].chat, ChatNo(3));
}

#[test]
fn the_newest_writer_resumes_at_the_next_word_before_a_later_arrival() {
    for mixed in [false, true] {
        let mut plan = model(2);
        plan.window = Window::Paged { pages: 4, rows: Rows(16) };
        plan.mixed = mixed;
        plan.drafts.fill(Rows(0));
        let settings = Settings { slots: 2, longest: Pos(32), company_us: 0 };
        let mut d = Desk::new(plan, settings.with_ahead(Rows(1)));
        let a = d.arrive(ask(1, 15, 5), Time(0)).unwrap();
        let draw = Draw::new(0.7, 0.85, 11, 0.05, 391).unwrap();
        let mut q = ask(40, 15, 5);
        q.question.draw = draw;
        let b = d.arrive(q.clone(), Time(0)).unwrap();
        let c = d.arrive(ask(90, 1, 1), Time(0)).unwrap();
        let (p, ps) = read(&mut d);
        assert_eq!(ps.iter().map(|p| p.chat).collect::<Vec<_>>(), [a, b]);
        let mut news = d.done(p, vec![said(a, &[10]), said(b, &[20])]);
        let order = d.next(Time(0)).unwrap();
        assert_eq!(order.answers(), [a, b]);
        news.extend(d.done(order.piece(), vec![said(a, &[11]), said(b, &[21])]));
        // Both writers need a second page. Only the older one remains.
        for n in 12..15 {
            let order = d.next(Time(0)).unwrap();
            assert_eq!(order.answers(), [a]);
            news.extend(d.done(order.piece(), vec![said(a, &[n])]));
        }
        let (p, ps) = read(&mut d);
        assert_eq!(ps.len(), 1);
        let first = &ps[0];
        assert_eq!((first.chat, first.last), (b, Some(draw)));
        assert_eq!(&first.words[..15], &*q.question.prompt);
        assert_eq!(&first.words[15..], &[Word(20), Word(21)]);
        news.extend(d.done(p, vec![said(b, &[22])]));
        for n in 23..25 {
            let Order::Write { piece, rounds } = d.next(Time(0)).unwrap() else { panic!() };
            assert_eq!((rounds[0].chat, rounds[0].draw, rounds[0].from), (b, draw, Pos(n - 6)));
            news.extend(d.done(piece, vec![said(b, &[n])]));
        }
        for (chat, first) in [(a, 10), (b, 20)] {
            let got: Vec<_> = news.iter().filter(|g| g.chat == chat).collect();
            assert_eq!(got.iter().flat_map(|g| g.words.iter().copied()).collect::<Vec<_>>(), (first..first + 5).map(Word).collect::<Vec<_>>());
            assert_eq!(got.iter().filter_map(|g| g.finish).collect::<Vec<_>>(), [Finish::Length]);
        }
        let (p, ps) = read(&mut d);
        assert_eq!(ps[0].chat, c);
        d.done(p, vec![said(c, &[30])]);
        assert!(d.is_idle());
    }
}

#[test]
fn a_longer_resumed_prompt_still_fits_a_narrow_window() {
    let mut m = model(6);
    m.drafts.fill(Rows(0));
    m.window = Window::Paged { pages: 4, rows: Rows(2) };
    let settings = Settings { slots: 2, longest: Pos(96), company_us: 0 };
    let mut d = Desk::new(m, settings.with_ahead(Rows(1)));
    let a = d.arrive(ask(1, 15, 65), Time(0)).unwrap();
    let b = d.arrive(ask(40, 15, 65), Time(0)).unwrap();
    let mut starts = vec![];
    let mut counts = [0; 2];
    while !d.is_idle() {
        let order = d.next(Time(0)).unwrap();
        if let Order::Read { chunks, .. } = &order {
            for chunk in chunks {
                let Chunk::Read(p) = chunk else { panic!() };
                if p.start.is_some() {
                    starts.push((p.chat, p.words.len()));
                }
                let lo = p.from.0.saturating_sub(2) / 16;
                assert!((p.from.0 + p.rows.0).div_ceil(16) - lo <= 4);
            }
        }
        let replies = order.answers().into_iter().map(|chat| said(chat, &[9])).collect();
        for g in d.done(order.piece(), replies) {
            counts[usize::from(g.chat == b)] += g.words.len();
        }
    }
    // At the boundary of page 3, one more word has already been
    // delivered than has an input row. Its prompt is now 48 + 1.
    assert_eq!(starts, [(a, 15), (b, 15), (b, 49)]);
    assert_eq!(counts, [65, 65]);
}

#[test]
fn only_an_impossible_request_is_refused() {
    let mut d = desk(model(2));
    assert_eq!(d.arrive(ask(3, 32, 2), Time(0)), Err(Refusal::Pages { pool: Pool::Common, needed: 3, available: 2 }));
    let a = d.arrive(ask(4, 16, 17), Time(0)).unwrap();
    let b = d.arrive(ask(80, 1, 1), Time(0)).unwrap();
    let (p, prompts) = read(&mut d);
    assert_eq!(prompts.len(), 1);
    d.done(p, vec![said(a, &[3])]);
    let Order::Write { piece, rounds } = d.next(Time(0)).unwrap() else { panic!() };
    assert_eq!(rounds[0].pages.common.add.len(), 1);
    d.done(piece, vec![said(a, &[0])]);
    assert_eq!(read(&mut d).1[0].chat, b);
}

#[test]
fn a_writer_and_long_reader_share_a_bounded_pass_only_when_allowed() {
    for mixed in [false, true] {
        let mut m = model(12);
        m.mixed = mixed;
        let mut d = desk(m);
        let a = d.arrive(ask(3, 9, 10), Time(0)).unwrap();
        let (p, _) = read(&mut d);
        d.done(p, vec![said(a, &[7])]);
        let b = d.arrive(ask(40, 100, 2), Time(0)).unwrap();
        let Order::Read { piece, chunks } = d.next(Time(10)).unwrap() else { panic!() };
        let Chunk::Read(prompt) = &chunks[0] else { panic!() };
        assert_eq!((prompt.chat, prompt.rows), (b, Rows(if mixed { 28 } else { 32 })));
        if mixed {
            assert!(matches!(&chunks[1],Chunk::Write(r) if r.chat==a && r.rows==Rows(4)));
            d.done(piece, vec![said(a, &[8])]);
        } else {
            assert_eq!(chunks.len(), 1);
            d.done(piece, vec![]);
            let Order::Write { rounds, .. } = d.next(Time(26)).unwrap() else { panic!() };
            assert_eq!(rounds[0].chat, a);
        }
    }
}

fn two_pools(common: u32, window: u32) -> Desk<Batching> {
    let mut m = model(common);
    m.window = Window::Paged { pages: window, rows: Rows(16) };
    desk(m)
}

fn short(d: &mut Desk<Batching>, first: u32, n: u32) -> Prompt {
    let chat = d.arrive(ask(first, n, 1), Time(0)).unwrap();
    let (p, mut chunks) = read(d);
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].chat, chat);
    assert_eq!(d.done(p, vec![said(chat, &[9])])[0].finish, Some(Finish::Length));
    chunks.pop().unwrap()
}

#[test]
fn edited_tail_copies_only_the_leading_rows_in_each_pool() {
    let mut d = two_pools(8, 8);
    let p = short(&mut d, 100, 40);
    let mut edit = ask(100, 45, 2);
    std::sync::Arc::make_mut(&mut edit.question.prompt)[35] = Word(1000);
    let words = edit.question.prompt.clone();
    let chat = d.arrive(edit, Time(0)).unwrap();
    let (piece, mut prompts) = read(&mut d);
    let q = prompts.pop().unwrap();
    assert_eq!(q.start, Some(Start::Pages { at: Pos(35) }));
    assert!(std::sync::Arc::ptr_eq(&q.words, &words));
    assert_eq!((q.from, q.rows, q.words[35]), (Pos(35), Rows(10), Word(1000)));
    for (old, new, first) in [(&p.pages.common, &q.pages.common, 0), (&p.pages.window, &q.pages.window, 1)] {
        assert_eq!(new.first, Pos(first as u32 * 16));
        assert_eq!(new.read_only, Pos(35));
        assert_eq!(new.fork, Some((old.add[2], Rows(3))));
        assert_eq!(&new.add[..2 - first], &old.add[first..2]);
        assert_ne!(new.add[2 - first], old.add[2]);
    }
    d.done(piece, vec![said(chat, &[0])]);
    let again = short(&mut d, 100, 41);
    assert_eq!(again.from, Pos(40), "the original tail was overwritten");
}

#[test]
fn the_next_turn_contains_the_accepted_tree_path_only() {
    let mut d = two_pools(8, 8);
    let a = d.arrive(ask(1, 14, 5), Time(0)).unwrap();
    let (p, _) = read(&mut d);
    d.done(p, vec![said(a, &[77])]);
    let Order::Write { piece, rounds } = d.next(Time(0)).unwrap() else { panic!() };
    assert_eq!(rounds[0].words, [Word(77), Word(50), Word(51), Word(52)]);
    assert_eq!(rounds[0].parents, [0, 0, 1]);
    d.done(piece, vec![said(a, &[50, 52, 0])]);
    let mut next = ask(1, 14, 1);
    next.question.prompt = next.question.prompt.iter().copied().chain([Word(77), Word(50), Word(52), Word(99)]).collect();
    d.arrive(next, Time(0)).unwrap();
    let (_, prompts) = read(&mut d);
    assert_eq!((prompts[0].from, prompts[0].rows), (Pos(17), Rows(1)));
    assert_eq!(prompts[0].pages.common.fork.unwrap().1, Rows(1));
    assert_eq!(prompts[0].pages.window.fork.unwrap().1, Rows(1));
}

#[test]
fn the_middle_of_a_text_goes_before_any_end() {
    let mut m = model(20);
    m.window = Window::Paged { pages: 6, rows: Rows(32) };
    let mut d = desk(m);
    // Four pages and two: the pool is full. A start in A's last page needs that and up to 31 rows before it, two pages more.
    let a = short(&mut d, 10, 64);
    let b = short(&mut d, 200, 32);
    // One page: A's first is the only one that no end needs.
    let c = short(&mut d, 400, 16);
    assert_eq!(c.pages.window.add, a.pages.window.add[..1]);
    assert_eq!((short(&mut d, 10, 64).from, short(&mut d, 200, 32).from, short(&mut d, 400, 16).from), (Pos(63), Pos(31), Pos(15)));
    // Now all are ends, and A rests longest. With one page of its window it has lost all.
    let e = short(&mut d, 600, 32);
    assert!(e.pages.window.add.iter().all(|page| a.pages.window.add[1..].contains(page)));
    assert_eq!((short(&mut d, 200, 32).pages.window.add, short(&mut d, 400, 16).from), (b.pages.window.add, Pos(15)));
    assert_eq!(short(&mut d, 10, 64).from, Pos(0));
}

#[test]
fn a_window_page_without_its_common_row_goes_before_a_useful_page() {
    let mut m = model(4);
    m.window = Window::Paged { pages: 4, rows: Rows(32) };
    let mut d = desk(m);
    let a = short(&mut d, 10, 32);
    short(&mut d, 200, 32);
    let c = short(&mut d, 400, 16);
    // The common LRU loses the second page of A, but its first page
    // can still supply n=15 and must survive the window eviction.
    assert_eq!(c.pages.common.add, a.pages.common.add[1..]);
    assert_eq!(c.pages.window.add, a.pages.window.add[1..]);
    assert_eq!(short(&mut d, 10, 16).from, Pos(15));
}

#[test]
fn a_missing_window_restarts_at_zero_and_protects_common_rows() {
    let mut d = two_pools(20, 4);
    let old = short(&mut d, 20, 64);
    short(&mut d, 200, 64);
    let q = short(&mut d, 20, 64);
    assert_eq!((q.from, q.rows), (Pos(0), Rows(64)));
    assert_eq!(q.pages.common.read_only, Pos(64));
    assert_eq!(q.pages.window.first, Pos(0));
    assert_eq!(q.pages.window.read_only, Pos(0));
    assert_eq!(q.pages.common.add[..4], old.pages.common.add);
    assert_eq!(q.pages.window.add.len(), 4);
}

#[test]
fn store_restore_and_every_row_use_the_same_tables() {
    let mut d = two_pools(14, 12);
    let a = d.arrive(ask(30, 77, 1), Time(0)).unwrap();
    d.offer(a, Some(Offer { entry: EntryNo(42), at: Pos(50), of: Save::Place, memory: () }));
    let (p, ps) = read(&mut d);
    assert_eq!(ps[0].start, Some(Start::Store { at: Pos(50), entry: EntryNo(42), of: Save::Place }));
    assert_eq!((ps[0].pages.common.add.len(), ps[0].pages.window.first), (5, Pos(32)));
    d.done(p, vec![said(a, &[7])]);
    let mut ask = ask(30, 77, 1);
    ask.every_row = true;
    let b = d.arrive(ask, Time(0)).unwrap();
    let (p, ps) = read(&mut d);
    assert_eq!(ps[0].start, Some(Start::Empty));
    assert_eq!((ps[0].from, ps[0].rows), (Pos(0), Rows(64)));
    d.done(p, vec![]);
    let (p, ps) = read(&mut d);
    assert_eq!((ps[0].from, ps[0].rows), (Pos(64), Rows(13)));
    d.done(p, vec![said(b, &[9])]);
    assert!(d.is_idle());
}

#[test]
fn pages_survive_slot_reuse_and_the_oldest_idle_page_goes_first() {
    let mut d = Desk::new(model(3), Settings { slots: 1, longest: Pos(64), company_us: 0 });
    let a = short(&mut d, 10, 16);
    let b = short(&mut d, 30, 16);
    short(&mut d, 50, 16);
    let touched = short(&mut d, 10, 16);
    assert_eq!((touched.from, touched.pages.common.add), (Pos(15), a.pages.common.add));
    let cold = short(&mut d, 70, 16);
    assert_eq!(cold.pages.common.add, b.pages.common.add);
    assert_eq!(short(&mut d, 30, 16).from, Pos(0));
}

#[test]
#[should_panic(expected = "a draft precedes its parent")]
fn a_cycle_in_a_draft_tree_is_a_fault() {
    let mut d = desk(model(5));
    d.arrive(ask(1, 14, 2), Time(0)).unwrap();
    let (p, _) = read(&mut d);
    d.done(p, vec![Said { logs: None, words: vec![Word(9)], drafts: Drafts { chances: vec![], words: vec![Word(5)], parents: vec![1] } }]);
}

#[test]
#[should_panic(expected = "expected [ChatNo(1), ChatNo(2)] in order")]
fn a_missing_reply_is_a_fault() {
    let mut d = desk(model(5));
    let a = d.arrive(ask(1, 14, 2), Time(0)).unwrap();
    d.arrive(ask(20, 14, 2), Time(0)).unwrap();
    let (p, _) = read(&mut d);
    d.done(p, vec![said(a, &[1])]);
}

#[test]
fn the_runner_sees_every_sampler_setting_and_can_construct_an_order() {
    let mut d = desk(model(2));
    let mut a = ask(7, 10, 2);
    let draw = talk::Draw::new(0.65, 0.94, 63, 0.03, 11).unwrap();
    a.question.draw = draw;
    let chat = d.arrive(a, Time(0)).unwrap();
    let (piece, ps) = read(&mut d);
    assert_eq!(ps[0].last, Some(draw));
    d.done(piece, vec![Said { logs: None, words: vec![Word(17)], drafts: Drafts::default() }]);
    let order = Order::Write {
        piece: PieceNo(2),
        rounds: vec![Round {
            scores: vec![],
            chat,
            slot: SlotNo(0),
            no: RoundNo(1),
            from: Pos(10),
            rows: Rows(1),
            draw,
            words: vec![Word(17)],
            parents: vec![],
            pages: Tables { common: Pages { first: Pos(16), read_only: Pos(10), ..Pages::default() }, window: Pages::default() },
            beside_prompt: false, copies_on: false,
        }],
    };
    assert_eq!(d.next(Time(1)), Some(order));
}

#[test]
fn a_verified_copy_can_replace_a_tree_without_publishing_its_misses() {
    let mut plan = model(32);
    plan.write = vec![Pass::new(16, 4)];
    let mut d = desk(plan.with_copy_rows(Rows(16), Rows(8)));
    let a = d.arrive(ask(1, 64, 80), Time(0)).unwrap();
    let (p, _) = read(&mut d);
    d.done(p, vec![said(a, &[1])]);
    let card = |first: u32| Said {
        logs: None,
        words: vec![Word(first)],
        drafts: Drafts { chances: vec![], words: (first+1..first+8).map(Word).collect(), parents: vec![] },
    };
    let Order::Write { piece, rounds } = d.next(Time(0)).unwrap() else { panic!() };
    assert_eq!(rounds[0].parents, [0, 0, 1, 2, 3]);
    d.done(piece, vec![card(2)]);
    let Order::Write { piece, .. } = d.next(Time(0)).unwrap() else { panic!() };
    d.done(piece, vec![said(a, &[3, 4, 5, 6, 7, 8, 9, 10])]);
    let Order::Write { piece, rounds } = d.next(Time(0)).unwrap() else { panic!() };
    assert_eq!(rounds[0].words, (10..18).map(Word).collect::<Vec<_>>());
    assert!(rounds[0].parents.is_empty());
    d.done(piece, vec![said(a, &[11, 12, 13, 14, 15, 16, 17, 18])]);
    let Order::Write { piece, rounds } = d.next(Time(0)).unwrap() else { panic!() };
    assert_eq!(rounds[0].words, (18..34).map(Word).collect::<Vec<_>>());
    d.done(piece, vec![said(a, &[99])]);
    let Order::Write { rounds, .. } = d.next(Time(0)).unwrap() else { panic!() };
    assert_eq!(rounds[0].from, Pos(82));
    assert_eq!(rounds[0].words[0], Word(99));
    assert_eq!(rounds[0].parents, [0, 0, 1, 2, 3]);
}

/// Rounds of up to eight rows take 10, of up to sixteen 14. `company`: what two chats take on top.
fn timed(company: u64) -> Desk<Batching> {
    let mut m = model(32);
    m.write = vec![Pass::new(8, 10), Pass::new(16, 14)];
    m.max_wait = Time(60);
    m.drafts = vec![Rows(7); 4];
    m.company = vec![Time(0), Time(company), Time(company), Time(company)];
    desk(m)
}

fn sure(word: u32, chances: [f32; 7]) -> Said {
    let drafts = Drafts { words: (50..57).map(Word).collect(), parents: vec![0, 0, 1, 2, 3, 4, 5], chances: chances.map(|c| Chance::of(c).unwrap()).to_vec() };
    Said { logs: None, words: vec![Word(word)], drafts }
}

#[test]
fn a_writer_recovers_its_drafts_when_fifteen_neighbours_leave() {
    let mut plan = model(64);
    plan.write = vec![Pass::new(16, 10), Pass::new(64, 14)];
    plan.max_wait = Time(60);
    plan.drafts = vec![Rows(7); 16];
    plan.drafts[15] = Rows(0);
    plan.company = vec![Time(1); 16];
    let mut d = Desk::new(plan, Settings { slots: 16, longest: Pos(64), company_us: 0 });
    let chats: Vec<_> = (1..=16).map(|n| d.arrive(ask(n, 1, 32), Time(0)).unwrap()).collect();
    let (piece, prompts) = read(&mut d);
    assert_eq!(prompts.len(), 16);
    let answers = || chats.iter().map(|_| Said {
        words: vec![Word(13796)], logs: None, drafts: Drafts::default(),
    }).collect();
    d.done(piece, answers());
    let Order::Write { piece, rounds } = d.next(Time(1)).unwrap() else { panic!() };
    assert_eq!(rounds.iter().map(|r| (r.chat, r.rows)).collect::<Vec<_>>(),
        chats.iter().map(|&chat| (chat, Rows(1))).collect::<Vec<_>>());
    for &chat in &chats[..15] {
        assert!(d.leave(chat));
    }
    let delivered = d.done(piece, answers());
    assert_eq!(delivered.len(), 1);
    let Order::Write { piece, rounds } = d.next(Time(2)).unwrap() else { panic!() };
    assert_eq!((rounds.len(), rounds[0].chat, rounds[0].rows), (1, chats[15], Rows(1)));
    d.done(piece, vec![sure(26, [1., 1., 1., 0., 0., 0., 0.])]);
    let Order::Write { rounds, .. } = d.next(Time(3)).unwrap() else { panic!() };
    // At equal cost take all three certain guesses and none of the four impossible ones.
    assert_eq!((rounds[0].chat, rounds[0].rows), (chats[15], Rows(4)));
}

#[test]
fn a_round_checks_the_surest_drafts_of_all_its_writers() {
    // With .9 .8 .7 .6 .5 of one chat and .6 of the other: 2 + 4.1 = 6.1 words with eight rows. With all fourteen drafts: 2 + 5.95 = 7.95 with sixteen.
    // 6.1 / 11 is more than 7.95 / 15; but where two chats alone take 10, 6.1 / 20 is less than 7.95 / 24.
    for (company, rows) in [(1, [6, 2]), (10, [8, 8])] {
        let mut d = timed(company);
        let a = d.arrive(ask(100, 16, 20), Time(0)).unwrap();
        let b = d.arrive(ask(200, 16, 20), Time(0)).unwrap();
        let (p, _) = read(&mut d);
        d.done(p, vec![sure(5, [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]), sure(9, [0.6, 0.3, 0.3, 0.2, 0.15, 0.1, 0.1])]);
        let Order::Write { rounds, .. } = d.next(Time(0)).unwrap() else { panic!() };
        assert_eq!(rounds.iter().map(|r| (r.chat, r.rows.0)).collect::<Vec<_>>(), [(a, rows[0]), (b, rows[1])]);
        for (r, root) in rounds.iter().zip([5, 9]) {
            let n = r.rows.0 as usize - 1;
            assert_eq!(r.words, [root].into_iter().chain(50..50 + n as u32).map(Word).collect::<Vec<_>>());
            assert_eq!(r.parents, [0, 0, 1, 2, 3, 4, 5][..n]);
        }
    }
}

#[test]
fn a_copy_is_cut_where_its_words_no_longer_pay() {
    // A chat writes 1 to 6 of its own prompt again: a copy can go on with 7 to 13. A copy starts with 7 right words to half a miss, so each counts 7 / 7.5 of the
    // one before it: .93, .87, .81, .76, .71, .66, .62, far more than the card's own drafts. Beside it is a chat whose drafts count next to nothing.
    // All seven make nine rows, 7.4 words in 15; six of them fill eight rows, 6.7 words in 11.
    let mut d = timed(1);
    let a = d.arrive(ask(1, 16, 40), Time(0)).unwrap();
    let b = d.arrive(ask(200, 16, 40), Time(0)).unwrap();
    let (p, _) = read(&mut d);
    let some = [0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1];
    let few = [0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01];
    d.done(p, vec![sure(1, some), sure(301, few)]);
    for next in 2..=6 {
        let Order::Write { piece, rounds } = d.next(Time(0)).unwrap() else { panic!() };
        assert_eq!(rounds[0].words[..2], [Word(next - 1), Word(50)], "the card's own draft, before there is a copy");
        d.done(piece, vec![sure(next, some), sure(300 + next, few)]);
    }
    let Order::Write { rounds, .. } = d.next(Time(0)).unwrap() else { panic!() };
    assert_eq!((rounds[0].chat, &rounds[0].words[..]), (a, &(6..13).map(Word).collect::<Vec<_>>()[..]));
    assert!(rounds[0].parents.is_empty(), "a copy is a chain");
    assert_eq!((rounds[1].chat, rounds[1].rows), (b, Rows(1)));
}

#[test]
fn a_chat_that_has_copied_twice_without_a_miss_needs_no_other_guesses() {
    // It writes 1 to 6 of its prompt again and goes on with it. A copy of seven words holds with (7 / 7.5)^7 = .62 at first, with (14 / 14.5)^7 = .78 behind one that was
    // right to its end and with (21 / 21.5)^7 = .85 behind two. Four in five is the mark.
    let mut d = timed(1);
    d.arrive(ask(1, 60, 60), Time(0)).unwrap();
    let (p, _) = read(&mut d);
    let some = [0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1];
    let mut said = sure(1, some);
    let round = |d: &mut Desk<Batching>, said: Said, piece: &mut PieceNo| {
        d.done(*piece, vec![said]);
        let Order::Write { piece: next, rounds } = d.next(Time(0)).unwrap() else { panic!() };
        *piece = next;
        (rounds[0].words.iter().map(|w| w.0).collect::<Vec<_>>(), rounds[0].copies_on)
    };
    let mut piece = p;
    for last in 1..6 {
        assert_eq!(round(&mut d, said, &mut piece).0[..2], [last, 50], "the card's own guesses, before there is a copy");
        said = sure(last + 1, some);
    }
    for (last, on) in [(6, false), (14, false), (22, true), (30, true)] {
        assert_eq!(round(&mut d, said, &mut piece), ((last..last + 8).collect(), on));
        // All right. Where the desk needs no guesses none come.
        said = Said { words: (last + 1..last + 9).map(Word).collect(), drafts: if on { Drafts::default() } else { sure(0, some).drafts }, logs: None };
    }
    assert_eq!(round(&mut d, said, &mut piece), ((38..46).collect(), true));
    // The copy breaks off behind its first word: one row without anything to check, and behind it the card guesses again.
    let broken = Said { words: vec![Word(39), Word(900)], drafts: Drafts::default(), logs: None };
    assert_eq!(round(&mut d, broken, &mut piece), (vec![900], false));
    assert_eq!(round(&mut d, sure(901, some), &mut piece).0[..2], [901, 50]);
}

/// The order goes out, and each chat gets the words that `right` says stand behind its own, as far as the round checked them. Returns what every round checked.
fn write(d: &mut Desk<Batching>, right: impl Fn(ChatNo, usize) -> u32, told: &mut [Vec<u32>]) -> Vec<Vec<u32>> {
    let Order::Write { piece, rounds } = d.next(Time(0)).expect("nobody writes") else { panic!("a round was expected") };
    let words = |r: &Round| r.words.iter().map(|w| w.0).collect::<Vec<_>>();
    let said = rounds.iter().map(|r| {
        assert!(r.parents.is_empty(), "a passage is a chain");
        let own = &mut told[r.chat.0 as usize - 1];
        let next: Vec<_> = (0..r.words.len()).map(|i| right(r.chat, own.len() + i)).collect();
        let taken = words(r)[1..].iter().zip(&next).take_while(|(a, b)| a == b).count();
        own.extend(&next[..=taken]);
        Said { logs: None, words: next[..=taken].iter().copied().map(Word).collect(), drafts: Drafts::default() }
    }).collect();
    d.done(piece, said);
    rounds.iter().map(words).collect()
}

#[test]
fn a_passage_that_the_model_always_writes_takes_one_round() {
    // The prompt ends with 80 and 81 and the answer goes on with 82 to 84. Between its two parts stand 90 to 95. The other chat writes 85 behind 82, and 90, 91 and then what it likes.
    let passages = [vec![80, 81, 82, 83, 84], vec![90, 91, 92, 93, 94, 95]].map(|p| p.into_iter().map(Word).collect());
    let mut d = timed(1).with_phrases(Phrases::new(passages));
    let mut told = vec![vec![82], vec![82]];
    for first in [1, 200] {
        let mut ask = ask(first, 16, 40);
        ask.question.prompt = (first..first + 14).chain([80, 81]).map(Word).collect();
        d.arrive(ask, Time(0)).unwrap();
    }
    let (p, _) = read(&mut d);
    d.done(p, [82, 82].map(|w| Said { logs: None, words: vec![Word(w)], drafts: Drafts::default() }).into());
    let answers = [[82, 83, 84, 7, 90, 91, 92, 93, 94, 95, 8, 9], [82, 85, 5, 90, 91, 6, 7, 8, 9, 10, 11, 12]];
    let right = |chat: ChatNo, at: usize| answers[chat.0 as usize - 1][at];
    let rounds: Vec<_> = (0..4).map(|_| write(&mut d, right, &mut told)).collect();
    assert_eq!(rounds, [
        // Six rows take no longer than two would.
        [vec![82, 83, 84], vec![82, 83, 84]],
        [vec![7], vec![85]],
        [vec![90, 91, 92, 93, 94, 95], vec![5]],
        [vec![8], vec![90, 91, 92, 93, 94, 95]],
    ]);
    // Eleven words behind the first one in four rounds, and the text is what the model says in either chat.
    assert_eq!((&told[0][..], &told[1][..]), (&answers[0][..], &answers[1][..6]));
}

#[test]
fn a_passage_is_checked_whole_only_where_each_round_waits_for_a_pass() {
    // Two chats write, and seven words are certain in one of them. All seven make nine rows, 9 words in 15; six fill the eight rows, 8 words in 11.
    let checked = |more: Option<u32>| {
        let mut d = timed(1).with_phrases(Phrases::new([(90..98).map(Word).collect()]));
        d.arrive(ask(1, 16, 40), Time(0)).unwrap();
        d.arrive(ask(200, 16, 40), Time(0)).unwrap();
        let (p, _) = read(&mut d);
        d.done(p, [90, 5].map(|w| Said { logs: None, words: vec![Word(w)], drafts: Drafts::default() }).into());
        if let Some(rows) = more {
            d.arrive(ask(400, rows, 40), Time(0)).unwrap();
            let (p, _) = read(&mut d);
            d.done(p, vec![]);
        }
        let Order::Write { rounds, .. } = d.next(Time(0)).unwrap() else { panic!() };
        rounds.iter().map(|r| r.rows.0).collect::<Vec<_>>()
    };
    assert_eq!(checked(None), [7, 1]);
    // A third one has 64 of its 128 rows read, so the next pass comes before the next round.
    assert_eq!(checked(Some(128)), [8, 1]);
}

#[test]
fn a_passage_goes_before_guesses_that_promise_less() {
    let passage = || Phrases::new([(90..94).map(Word).collect()]);
    let checked = |guesses: [f32; 7]| {
        let mut d = timed(1).with_phrases(passage());
        d.arrive(ask(1, 16, 40), Time(0)).unwrap();
        let (p, _) = read(&mut d);
        d.done(p, vec![sure(90, guesses)]);
        let Order::Write { rounds, .. } = d.next(Time(0)).unwrap() else { panic!() };
        rounds[0].words[1].0
    };
    // Three known words against 2.9 and 3.1 that the card promises.
    assert_eq!(checked([0.9, 0.8, 0.7, 0.2, 0.1, 0.1, 0.1]), 91);
    assert_eq!(checked([0.9, 0.8, 0.7, 0.3, 0.2, 0.1, 0.1]), 50);
}

#[test]
fn the_model_sets_both_verification_limits() {
    let mut m = model(12);
    m.write = vec![Pass::new(64, 4)];
    let m = m.with_copy_rows(Rows(16), Rows(8));
    assert_eq!((m.drafts(1), m.drafts(2), m.drafts(4)), (Rows(15), Rows(7), Rows(7)));
}

#[test]
fn the_whole_write_pass_is_not_charged_to_each_window() {
    // A 16-row window, 15 rows of alignment and a 16-row read occupy
    // at most three pages. Each writer can add just one row at a time.
    let mut m = model(12);
    m.window = Window::Paged { pages: 6, rows: Rows(16) };
    m.write = vec![Pass::new(64, 4)];
    m.drafts.fill(Rows(0));
    let mut d = desk(m);
    let a = d.arrive(ask(1, 16, 66), Time(0)).unwrap();
    let b = d.arrive(ask(300, 16, 66), Time(0)).unwrap();
    let (_, ps) = read(&mut d);
    assert_eq!(ps.iter().map(|p| p.chat).collect::<Vec<_>>(), [a, b]);
}

#[test]
fn two_long_readers_share_one_pass_of_window_headroom() {
    // At most one pass of 64 rows: four extra pages for the pair.
    // Each also needs three for its window and unaligned edges.
    let mut d = two_pools(20, 10);
    let a = d.arrive(ask(0, 192, 1), Time(0)).unwrap();
    let pass = |d: &mut Desk<Batching>, chat, from, last| {
        let (p, ps) = read(d);
        assert_eq!((ps[0].chat, ps[0].from), (chat, Pos(from)));
        d.done(p, if last { vec![said(chat, &[7])] } else { vec![] });
    };
    pass(&mut d, a, 0, false);
    // It is due after 128 us, the first one after 192: it is read while the first one stands in the middle of its prompt.
    let b = d.arrive(ask(300, 128, 1), Time(0)).unwrap();
    for (chat, from, last) in [(b, 0, false), (b, 64, true), (a, 64, false), (a, 128, true)] { pass(&mut d, chat, from, last) }
    assert!(d.is_idle());
}

#[test]
fn a_short_prompt_arriving_late_finishes_while_the_long_one_is_read() {
    let mut d = desk(model(20));
    let a = d.arrive(ask(0, 200, 1), Time(0)).unwrap();
    let (p, _) = read(&mut d);
    d.done(p, vec![]);
    let b = d.arrive(ask(300, 16, 1), Time(0)).unwrap();
    let (p, ps) = read(&mut d);
    // It has a pass of its own. Filled up with 48 rows of the long one it would take four times as long.
    assert_eq!(ps.iter().map(|p| (p.chat, p.from, p.rows)).collect::<Vec<_>>(), [(b, Pos(0), Rows(16))]);
    assert_eq!(d.done(p, vec![said(b, &[9])])[0].chat, b);
    let (_, ps) = read(&mut d);
    assert_eq!(ps.iter().map(|p| (p.chat, p.from, p.rows)).collect::<Vec<_>>(), [(a, Pos(64), Rows(64))]);
}

/// Plays the desk's reads one after the other, each for as long as its pass takes, while others come: when each prompt was through.
fn read_out(come: &[(u64, u32)]) -> Vec<u64> {
    let plan = Batching { drafts: vec![Rows(0); 16], write: vec![Pass::new(16, 4)], ..model(1024) };
    let mut d = Desk::new(plan, Settings { slots: 16, longest: Pos(4096), company_us: 0 });
    let (mut now, mut there, mut through) = (0, 0, vec![0; come.len()]);
    while there < come.len() || !d.is_idle() {
        while there < come.len() && come[there].0 <= now {
            assert_eq!(d.arrive(ask(there as u32 * 10_000, come[there].1, 1), Time(come[there].0)).unwrap(), ChatNo(there as u64 + 1));
            there += 1;
        }
        let Some(order) = d.next(Time(now)) else { now = come[there].0; continue };
        let Order::Read { piece, chunks } = &order else { panic!("one word each: nobody writes") };
        now += u64::from(chunks.iter().map(|c| c.rows().0).sum::<u32>()) / 2;
        for got in d.done(*piece, order.answers().into_iter().map(|chat| said(chat, &[9])).collect()) { through[got.chat.0 as usize - 1] = now }
    }
    through
}

#[test]
fn a_short_question_beside_a_long_read_waits_for_one_pass_and_its_own() {
    // The long one is read in passes of 64 rows and 32 us. Three questions of 16 rows come together while the first pass runs: behind it one pass of 48 rows and 24 us
    // brings all of them their word, and the long one is through that much later.
    assert_eq!(read_out(&[(0, 640), (1, 16), (2, 16), (3, 16)]), [320 + 24, 56, 56, 56]);
}

#[test]
fn a_short_question_does_not_wait_for_the_end_of_a_long_text() {
    // Ten passes of 64 rows are through at 320, and 48 rows of the long one are left. The question came at 300. Alone it takes 8 us, and with these rows it would take 32.
    assert_eq!(read_out(&[(0, 688), (300, 16)]), [352, 328]);
    // Two of the same length still share a pass: neither waits more than twice as long as alone.
    assert_eq!(read_out(&[(0, 32), (0, 32)]), [32, 32]);
}

#[test]
fn equal_long_prompts_are_read_one_after_the_other() {
    // Ten passes of 32 us each. By turns the first would take nineteen, and the second its twenty all the same.
    assert_eq!(read_out(&[(0, 640), (0, 640)]), [10 * 32, 20 * 32]);
}

#[test]
fn a_short_question_does_not_stand_in_line_behind_long_ones() {
    // Four prompts of ten passes are there before it, and only the first of them has begun. It gets the next pass: 32 us of the first one's and 8 of its own.
    assert_eq!(read_out(&[(0, 640), (0, 640), (0, 640), (0, 640), (1, 16)]), [320 + 8, 640 + 8, 960 + 8, 1280 + 8, 40]);
}

#[test]
fn every_other_pass_begins_with_the_prompt_that_is_due_first() {
    // Beside a writer a pass has 32 rows. A prompt of 192 rows came at 0 and was due at 192. From 200 on others of 32 rows keep coming, and each of them ends in its pass.
    let mut d = desk(Batching { drafts: vec![Rows(0); 4], ..model(64) });
    let writer = d.arrive(ask(9_000, 1, 100), Time(0)).unwrap();
    let (p, _) = read(&mut d);
    d.done(p, vec![said(writer, &[7])]);
    let long = d.arrive(ask(0, 192, 1), Time(0)).unwrap();
    let mut passes = vec![];
    while passes.iter().filter(|chat| **chat == long).count() < 6 {
        let now = Time(200 + 20 * passes.len() as u64);
        d.arrive(ask(1_000 + 100 * passes.len() as u32, 32, 1), now).unwrap();
        let mut order = d.next(now).unwrap();
        if let Order::Write { piece, .. } = order {
            d.done(piece, vec![said(writer, &[7])]);
            order = d.next(now).unwrap();
        }
        let Order::Read { piece, chunks } = order else { panic!("a pass goes between two rounds") };
        let [Chunk::Read(p)] = &chunks[..] else { panic!("32 rows of one prompt fill the pass") };
        passes.push(p.chat);
        d.done(piece, p.last.map(|_| said(p.chat, &[9])).into_iter().collect());
    }
    // The writer's own prompt had the first such turn. With its sixth pass the long one ends, so it goes at once.
    let long: Vec<_> = passes.iter().map(|chat| *chat == long).collect();
    assert_eq!(long, [false, true, false, true, false, true, false, true, false, true, true]);
}

#[test]
fn a_short_prompt_passes_a_long_one_but_not_for_ever() {
    // The long one takes 320 us alone and is due at 640. Every 64 us comes one that takes 64 us, so they alone would fill the cards: each is due 128 us after it came.
    let come: Vec<_> = [(0, 640)].into_iter().chain((0..20).map(|k| (k * 64, 128))).collect();
    let through = read_out(&come);
    // Whoever is due before the long one waits for one pass of its and for the one that was there before: 32 + 64 us beside its own 64.
    for k in 1..=8 { assert!(through[k] - come[k].0 <= 160, "the {k}th was through after {} us", through[k] - come[k].0) }
    // From 512 us on nobody who comes is due before it. It has nine passes left and gets every other one: 18 x 32 us, and one more that was under way.
    assert!(through[0] <= 512 + 19 * 32, "the long prompt was through at {} us", through[0]);
}

#[test]
fn a_change_in_draft_width_cannot_put_two_reads_before_the_same_writer() {
    let mut m = model(8);
    m.read = vec![Pass::new(4, 16)];
    m.mixed = true;
    let mut d = desk(m);
    let a = d.arrive(ask(10, 1, 8), Time(0)).unwrap();
    let (p, _) = read(&mut d);
    d.done(p, vec![said(a, &[9])]);
    let b = d.arrive(ask(20, 2, 8), Time(0)).unwrap();
    let c = d.arrive(ask(30, 2, 8), Time(0)).unwrap();
    d.arrive(ask(40, 8, 1), Time(0)).unwrap();
    let (p, ps) = read(&mut d);
    assert_eq!(ps.len(), 2);
    d.done(p, vec![said(b, &[1]), said(c, &[1])]);
    // After a 16 us read the 20 us bound permits only a 4 us write,
    // even though a mixed pass now fits in four rows.
    let order = d.next(Time(16)).unwrap();
    assert!(matches!(&order, Order::Write { .. }), "{order:?}");
    assert_eq!(order.answers(), [a, b, c]);
}

#[test]
#[should_panic(expected = "no pages or slot state")]
fn a_plan_cannot_reuse_rows_without_storage() {
    desk(model(0));
}

#[test]
fn a_window_alone_can_resume_after_its_early_pages_are_evicted() {
    let mut m = model(0);
    m.window = Window::Paged { pages: 6, rows: Rows(16) };
    let mut d = desk(m);
    let start = short(&mut d, 10, 64);
    let old = &start.pages.window.add;
    let unrelated = short(&mut d, 200, 48);
    let other = short(&mut d, 300, 32);
    // Force out both pages that no start near the end needs, regardless of their tie order.
    let new: Vec<_> = unrelated.pages.window.add.into_iter().chain(other.pages.window.add).collect();
    assert!(old[..2].iter().all(|page| new.contains(page)));
    let next = short(&mut d, 10, 66);
    assert_eq!((next.from, next.rows), (Pos(64), Rows(2)));
    assert_eq!(next.pages.window.first, Pos(48));
    assert_eq!(next.pages.window.add[0], old[3]);
    assert_eq!(next.pages.common, Pages::default());
}

#[test]
fn every_writer_gets_a_turn_across_two_waves_and_repeated_arrivals() {
    for mixed in [false, true] {
        let mut m = model(64);
        m.write = vec![Pass::new(2, 4)];
        m.max_wait = Time(24);
        m.mixed = mixed;
        let mut d = desk(m);
        let mut now = 0;
        let mut last = std::collections::BTreeMap::new();
        for i in 1..=3 {
            d.arrive(ask(100 * i, 2, 24), Time(0)).unwrap();
        }
        // Three writers fit in two waves. Each wave has time for at most
        // 16 read rows at 8 us and one 4 us write, even as other chats arrive.
        let mut late = 0;
        let mut finished = 0;
        while !d.is_idle() {
            let order = d.next(Time(now)).expect("stalled");
            now += match &order {
                Order::Read { chunks, .. } => {
                    let n = chunks.iter().map(|c| c.rows().0).sum::<u32>();
                    assert!(n <= 16);
                    8
                }
                Order::Write { rounds, .. } => {
                    assert!(rounds.iter().map(|r| r.rows.0).sum::<u32>() <= 2);
                    4
                }
                _ => panic!(),
            };
            let returns = order.answers().into_iter().map(|chat| said(chat, &[9])).collect();
            for g in d.done(order.piece(), returns) {
                if let Some(prev) = last.insert(g.chat, now) {
                    assert!(now - prev <= 24, "writer {:?} waited {} us", g.chat, now - prev);
                }
                finished += usize::from(g.finish.is_some());
            }
            if late < 6 {
                d.arrive(ask(1000 + 100 * late, 28, 1), Time(now)).unwrap();
                late += 1;
            }
        }
        assert_eq!(finished, 9);
    }
}

#[test]
fn repetition_budget_across_prompt_ends_and_drafts() {
    let mut plan = model(100_000);
    plan.drafts = vec![Rows(4); 12];
    plan.read = vec![Pass::new(1_300_000, 8)];
    plan.write = vec![Pass::new(64, 4)];
    let mut d = Desk::new(plan, Settings { slots: 12, longest: Pos(100_100), company_us: 0 });
    for i in 0..12 {
        let mut q = ask(i * 1000 + 1, 100_000, 4);
        q.question.more = talk::More::new([0., 0., 1.1], vec![], 202_048, None, None).unwrap();
        d.arrive(q, Time(0)).unwrap();
    }
    let mut finished = 0;
    let mut prompts = 0;
    let mut trimmed = false;
    while let Some(order) = d.next(Time(0)) {
        let count: usize = match &order {
            Order::Read { chunks, .. } => chunks.iter().map(|c| {
                let Chunk::Read(p) = c else { panic!() };
                prompts += 1;
                p.scores.as_ref().unwrap().changes.len()
            }).sum(),
            Order::Write { rounds, .. } => {
                trimmed |= rounds.len() >= 5 && rounds.iter().any(|r| r.rows == Rows(1));
                rounds.iter().flat_map(|r| &r.scores).map(|s| s.changes.len()).sum()
            }
            _ => panic!(),
        };
        assert!(count <= 1_048_576, "sent {count} changes");
        let answers = order.answers().into_iter().map(|_| Said {
            words: vec![Word(200_000)], logs: None,
            drafts: Drafts { chances: vec![], words: vec![Word(200_001); 4], parents: vec![] },
        }).collect();
        finished += d.done(order.piece(), answers).iter().filter(|g| g.finish.is_some()).count();
    }
    assert_eq!((prompts, finished, trimmed), (12, 12, true));
}
