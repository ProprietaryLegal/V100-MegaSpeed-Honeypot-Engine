// SPDX-License-Identifier: Apache-2.0
use desk::*;

fn desk() -> Desk<Batching> {
    configured(4, 10)
}

#[test]
fn restart_needs_all_ranks_and_complete_sets() {
    let mut old = desk();
    let t = save(&mut old, 1);
    old.copied(t.piece, CardNo(0));
    assert!(old.checkpoint().is_err());
    old.copied(t.piece, CardNo(1));
    let image = old.checkpoint().unwrap();
    let mut bad = image.clone();
    bad[0].window.pop();
    assert!(desk().restore(&bad).is_err());
    let mut new = desk().restore(&image).unwrap();
    arrive(&mut new, 1, 63);
    let Some(Command::LoadPages(t)) = new.next_command(Time(0)) else { panic!() };
    assert_eq!(t.pages.len(), 6);
    assert!(t.pages.iter().all(|p| p.generation == PieceNo(0)));
    finish(&mut new, &t);
    read(&mut new, 62);
}

fn configured(common: u32, setup: u64) -> Desk<Batching> {
    capacity(common, 3, setup)
}

fn capacity(common: u32, windows: u32, setup: u64) -> Desk<Batching> {
    with_slots(common, windows, setup, 1)
}

#[test]
fn only_new_pages_are_sorted_after_a_cancelled_pass() {
    let plan = Batching {
        company: vec![], common: 3, window: Window::None,
        read: vec![Pass::new(48, 1000)], write: vec![Pass::new(1, 10)],
        max_wait: Time(2000), mixed: false, drafts: vec![Rows(0)],
    };
    let mut d = Desk::new(plan, Settings { slots: 1, longest: Pos(48), company_us: 0 }).with_store(StorePlan {
        cards: 1, common: HostPool { pages: 3, copy: Time(10) }, window: HostPool { pages: 0, copy: Time(10) }, setup: Time(10),
    });
    // Cancelling the first pass puts 0, 1 and 2 back on the free stack in that order.
    let gone = arrive(&mut d, 100, 47);
    let (piece, _) = reads(&mut d);
    assert!(d.leave(gone));
    ended(&mut d, piece);
    arrive(&mut d, 1, 16);
    read(&mut d, 0);
    arrive(&mut d, 1, 47);
    let Some(Command::Pass(Order::Read { piece, chunks })) = d.next_command(Time(0)) else { panic!() };
    let [Chunk::Read(p)] = chunks.as_slice() else { panic!() };
    assert_eq!((p.from, p.pages.common.read_only), (Pos(16), Pos(16)));
    // Page 2 already holds the prefix. The two empty pages can be copied together.
    assert_eq!(p.pages.common.add, [PageNo(2), PageNo(0), PageNo(1)]);
    // All three pages are in use. Saving the read-only prefix needs no fourth page.
    let Some(Command::SavePages(save)) = d.next_command(Time(0)) else { panic!("the prefix is already pinned") };
    assert_eq!(save.pages.len(), 1);
    assert_eq!(save.pages[0].rows, Rows(16));
    d.copied(save.piece, CardNo(0));
    ended(&mut d, piece);
}

#[test]
fn a_second_host_hit_does_not_start_cold_in_a_spare_slot() {
    let make = || with_slots(8, 6, 10, 2);
    let mut old = make();
    for first in [1, 100] {
        let t = save(&mut old, first);
        finish(&mut old, &t);
    }
    assert!(old.next_command(Time(0)).is_none());
    // Three counts, 63 words, four common pages and two window pages.
    let bytes = 4 * (3 + 63 + 4 + 2);
    let image = old.checkpoint_up_to(2 * bytes - 1).unwrap();
    assert_eq!(image.len(), 1);
    assert_eq!(image[0].words[0], Word(100));
    assert!(old.checkpoint_up_to(bytes - 1).unwrap().is_empty());
    let mut d = make().restore(&old.checkpoint().unwrap()).unwrap();
    for first in [1, 100] {
        arrive(&mut d, first, 63);
    }
    for _ in 0..2 {
        let Some(Command::LoadPages(t)) = d.next_command(Time(0)) else { panic!("both prompts have a cheaper load") };
        finish(&mut d, &t);
        read(&mut d, 62);
    }
    assert!(d.next_command(Time(0)).is_none());
    assert!(d.is_idle());
}

fn with_slots(common: u32, windows: u32, setup: u64, slots: u8) -> Desk<Batching> {
    with_host([8, 4], common, windows, setup, slots)
}

fn with_host(host: [u32; 2], common: u32, windows: u32, setup: u64, slots: u8) -> Desk<Batching> {
    let plan = Batching {
        company: vec![],
        common,
        window: Window::Paged { pages: windows, rows: Rows(16) },
        read: vec![Pass::new(16, 1000)],
        write: vec![Pass::new(u32::from(slots), 10)],
        max_wait: Time(2000),
        mixed: false,
        drafts: vec![Rows(0); slots as usize],
    };
    Desk::new(plan, Settings { slots, longest: Pos(64), company_us: 0 }).with_store(StorePlan {
        cards: 2,
        common: HostPool { pages: host[0], copy: Time(10) },
        window: HostPool { pages: host[1], copy: Time(30) },
        setup: Time(setup),
    })
}

fn arrive(d: &mut Desk<Batching>, first: u32, len: u32) -> ChatNo {
    let question = Question {
        more: None,
        prompt: (first..first + len).map(Word).collect(),
        most: Rows(1),
        ends: Default::default(),
        draw: Draw::Greedy,
    };
    d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap()
}

fn read(d: &mut Desk<Batching>, expected: u32) {
    let Some(Command::Pass(Order::Read { piece, chunks })) = d.next_command(Time(0)) else { panic!("expected a read at {expected}") };
    let [Chunk::Read(p)] = chunks.as_slice() else { panic!() };
    assert_eq!(p.from, Pos(expected));
    let reply = p.last.map(|_| Said { logs: None, words: vec![Word(1)], drafts: Drafts::default() });
    d.done(piece, reply.into_iter().collect());
}

fn save(d: &mut Desk<Batching>, first: u32) -> Transfer {
    arrive(d, first, 63);
    for pos in [0, 16, 32, 48] {
        read(d, pos);
    }
    let Some(Command::SavePages(s)) = d.next_command(Time(0)) else { panic!("no save") };
    assert_eq!(s.pages.iter().filter(|p| p.pool == Pool::Common).count(), 4);
    assert_eq!(s.pages.iter().filter(|p| p.pool == Pool::Window).count(), 2);
    assert_eq!(s.pages.iter().filter(|p| p.rows == Rows(15)).count(), 2);
    s
}

fn finish(d: &mut Desk<Batching>, s: &Transfer) {
    d.copied(s.piece, CardNo(1));
    d.copied(s.piece, CardNo(0));
}

#[test]
fn both_cards_must_finish_before_reuse_and_restore() {
    let mut d = desk();
    let one = save(&mut d, 1);
    d.copied(one.piece, CardNo(1));
    arrive(&mut d, 100, 63);
    assert!(d.next_command(Time(0)).is_none());
    d.copied(one.piece, CardNo(0));
    for pos in [0, 16, 32, 48] {
        read(&mut d, pos);
    }
    let Some(Command::SavePages(two)) = d.next_command(Time(0)) else { panic!() };
    finish(&mut d, &two);
    arrive(&mut d, 1, 63);
    let Some(Command::LoadPages(load)) = d.next_command(Time(0)) else { panic!("missing host load") };
    assert!(load.pages.iter().all(|p| p.generation == one.piece));
    assert_eq!(load.pages.len(), 6);
    d.copied(load.piece, CardNo(0));
    assert!(d.next_command(Time(0)).is_none());
    d.copied(load.piece, CardNo(1));
    read(&mut d, 62);
    assert!(d.next_command(Time(0)).is_none());
    assert!(d.is_idle());
}

#[test]
fn fill_only_the_window_holes() {
    let mut d = configured(8, 10);
    let one = save(&mut d, 1);
    finish(&mut d, &one);
    let two = save(&mut d, 100);
    finish(&mut d, &two);
    arrive(&mut d, 1, 63);
    let Some(Command::LoadPages(load)) = d.next_command(Time(0)) else { panic!() };
    assert_eq!(load.pages.len(), 2);
    assert!(load.pages.iter().all(|p| p.pool == Pool::Window && p.generation == one.piece));
    finish(&mut d, &load);
    read(&mut d, 62);
}

#[test]
fn prefer_a_cheaper_read_and_reclaim_whole_host_sets() {
    for (setup, arrivals) in [(4000, &[1, 100][..]), (10, &[1, 100, 200][..])] {
        let mut d = configured(4, setup);
        for &first in arrivals {
            let s = save(&mut d, first);
            finish(&mut d, &s);
        }
        arrive(&mut d, 1, 63);
        read(&mut d, 0);
    }
}

#[test]
#[should_panic(expected = "duplicate transfer receipt")]
fn duplicate_rank() {
    let mut d = desk();
    let s = save(&mut d, 1);
    for _ in 0..2 {
        d.copied(s.piece, CardNo(0));
    }
}

#[test]
#[should_panic(expected = "unknown transfer receipt")]
fn stale_save() {
    let mut d = desk();
    let s = save(&mut d, 1);
    finish(&mut d, &s);
    save(&mut d, 100);
    d.copied(s.piece, CardNo(0));
}

#[test]
fn a_save_goes_behind_the_order_of_the_next_pass_and_beside_it() {
    let mut d = with_slots(8, 6, 10, 2);
    let [one, two] = [1, 100].map(|first| arrive(&mut d, first, 63));
    for pos in [0, 16, 32, 48] {
        read(&mut d, pos);
    }
    // The first one is through. The cards do not wait until it is known what is to be saved.
    let (piece, rows) = reads(&mut d);
    assert_eq!(rows, [(two, 0, 16)], "{one:?} has its word");
    let Some(Command::SavePages(s)) = d.next_command(Time(0)) else { panic!("nothing is saved in the middle of a prompt") };
    assert!(d.next_command(Time(0)).is_none());
    ended(&mut d, piece);
    read(&mut d, 16);
    finish(&mut d, &s);
    for pos in [32, 48] {
        read(&mut d, pos);
    }
    let Some(Command::SavePages(s)) = d.next_command(Time(0)) else { panic!("and then the second one's") };
    finish(&mut d, &s);
    assert!(d.next_command(Time(0)).is_none() && d.is_idle());
}

/// Room for three chats on the cards (for their windows, so many pages), and nothing of the text that begins with 1 but on the host.
fn back_from_the_host(windows: u32, read: Vec<Pass>, setup: u64) -> Desk<Batching> {
    let make = || {
        let plan = Batching {
            company: vec![],
            common: 16,
            window: Window::Paged { pages: windows, rows: Rows(16) },
            read: read.clone(),
            write: vec![Pass::new(3, 10)],
            max_wait: Time(1010),
            mixed: false,
            drafts: vec![Rows(0); 3],
        };
        Desk::new(plan, Settings { slots: 3, longest: Pos(64), company_us: 0 }).with_store(StorePlan {
            cards: 2,
            common: HostPool { pages: 8, copy: Time(10) },
            window: HostPool { pages: 4, copy: Time(30) },
            setup: Time(setup),
        })
    };
    let mut old = make();
    arrive(&mut old, 1, 63);
    let save = loop {
        match old.next_command(Time(0)).expect("it is read, and then kept") {
            Command::Pass(order) => ended(&mut old, order.piece()),
            Command::SavePages(save) => break save,
            Command::LoadPages(_) => panic!("nothing is there yet"),
        }
    };
    finish(&mut old, &save);
    make().restore(&old.checkpoint().unwrap()).unwrap()
}

/// The next order must be a pass that reads: from where on and how many rows, chunk by chunk.
fn reads(d: &mut Desk<Batching>) -> (PieceNo, Vec<(ChatNo, u32, u32)>) {
    let Some(Command::Pass(Order::Read { piece, chunks })) = d.next_command(Time(0)) else { panic!("expected a pass that reads") };
    let chunks = chunks.iter().map(|c| if let Chunk::Read(p) = c { (p.chat, p.from.0, p.rows.0) } else { panic!("a round") });
    (piece, chunks.collect())
}

/// Every chat that waits for a word of this piece gets one.
fn ended(d: &mut Desk<Batching>, piece: PieceNo) {
    let said = d.expected(piece).iter().map(|_| Said { logs: None, words: vec![Word(1)], drafts: Drafts::default() }).collect();
    d.done(piece, said);
}

fn host_hit_beside_a_writer(second: u32, most: u32) -> Desk<Batching> {
    let mut d = back_from_the_host(14, vec![Pass::new(16, 1000)], 10);
    let question = Question {
        more: None, prompt: std::iter::once(1).chain(second..second + 14).map(Word).collect(),
        most: Rows(most), draw: Draw::Greedy, ends: Default::default(),
    };
    d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    read(&mut d, 0);
    arrive(&mut d, 1, 63);
    d
}

#[test]
fn a_writer_finishing_a_different_page_does_not_turn_a_host_hit_into_a_cold_read() {
    let mut d = host_hit_beside_a_writer(101, 4);
    let write = d.next_command(Time(0));
    let Some(Command::Pass(Order::Write { piece, .. })) = write else { panic!("the writer must finish its page first: {write:?}") };
    ended(&mut d, piece);
    let Some(Command::LoadPages(load)) = d.next_command(Time(0)) else { panic!("a cheaper host copy is now safe") };
    finish(&mut d, &load);
    read(&mut d, 62);
}

#[test]
fn no_wait_for_a_writer_that_cannot_clear_the_path_before_its_end() {
    // The same prompt prefix, or a different one whose sixteenth row is the last.
    for (second, most) in [(2, 4), (101, 2)] {
        let mut d = host_hit_beside_a_writer(second, most);
        read(&mut d, 0);
    }
}

#[test]
fn the_last_receipt_releases_the_next_fetch_during_the_same_read() {
    let make = || with_slots(16, 12, 10, 3);
    let mut old = make();
    for first in [1, 100] {
        let t = save(&mut old, first);
        finish(&mut old, &t);
    }
    let mut d = make().restore(&old.checkpoint().unwrap()).unwrap();
    let long = arrive(&mut d, 200, 63);
    let (piece, rows) = reads(&mut d);
    assert_eq!(rows, [(long, 0, 16)]);
    let left = arrive(&mut d, 1, 63);
    let Some(Command::LoadPages(first)) = d.next_command(Time(0)) else { panic!("first fetch") };
    let next = arrive(&mut d, 100, 63);
    assert!(d.leave(left));
    assert!(d.next_command(Time(0)).is_none());
    d.copied(first.piece, CardNo(1));
    assert!(d.next_command(Time(0)).is_none());
    d.copied(first.piece, CardNo(0));
    let Some(Command::LoadPages(second)) = d.next_command(Time(0)) else { panic!("second fetch must not wait for the reader") };
    assert_eq!(second.pages.len(), 6);
    finish(&mut d, &second);
    ended(&mut d, piece);
    assert_eq!(reads(&mut d).1, [(next, 62, 1)]);
}

#[test]
fn a_text_is_fetched_beside_a_pass_of_somebody_elses_long_prompt() {
    let mut d = back_from_the_host(14, vec![Pass::new(16, 1000)], 10);
    let long = arrive(&mut d, 200, 63);
    let (first, rows) = reads(&mut d);
    assert_eq!(rows, [(long, 0, 16)]);
    // Now a conversation comes back, and a short question behind it. The long prompt has three passes to go.
    let (back, short) = (arrive(&mut d, 1, 63), arrive(&mut d, 100, 5));
    let Some(Command::LoadPages(t)) = d.next_command(Time(0)) else { panic!("its pages could come at once") };
    assert_eq!(t.pages.len(), 6);
    assert!(d.next_command(Time(0)).is_none(), "the pass is still under way");
    finish(&mut d, &t);
    ended(&mut d, first);
    let (second, rows) = reads(&mut d);
    assert_eq!(rows.into_iter().collect::<std::collections::BTreeSet<_>>(), [(back, 62, 1), (short, 0, 5)].into());
    ended(&mut d, second);
    assert_eq!(reads(&mut d).1, [(long, 16, 16)]);
}

#[test]
fn no_page_is_fetched_to_where_the_pass_of_a_chat_that_left_still_writes() {
    let mut d = back_from_the_host(14, vec![Pass::new(16, 1000)], 10);
    let long = arrive(&mut d, 200, 63);
    let (first, _) = reads(&mut d);
    assert!(d.leave(long));
    arrive(&mut d, 1, 63);
    assert!(d.next_command(Time(0)).is_none());
    ended(&mut d, first);
    let Some(Command::LoadPages(t)) = d.next_command(Time(0)) else { panic!("now they can come") };
    finish(&mut d, &t);
    read(&mut d, 62);
}

#[test]
fn who_would_be_read_sooner_than_fetched_keeps_nobody_waiting() {
    // To read 63 words takes 4,000, the fetch 4,000 and more.
    let mut d = back_from_the_host(14, vec![Pass::new(16, 1000)], 4000);
    arrive(&mut d, 200, 63);
    let (first, _) = reads(&mut d);
    arrive(&mut d, 1, 63);
    let short = arrive(&mut d, 100, 5);
    ended(&mut d, first);
    assert_eq!(reads(&mut d).1, [(short, 0, 5)]);
}

#[test]
fn a_pass_beside_a_fetch_is_no_longer_than_beside_a_writer() {
    let mut d = back_from_the_host(14, vec![Pass::new(16, 1000), Pass::new(32, 2000)], 10);
    let long = arrive(&mut d, 200, 63);
    let (first, rows) = reads(&mut d);
    assert_eq!(rows, [(long, 0, 32)], "nobody else is there");
    ended(&mut d, first);
    arrive(&mut d, 1, 63);
    let Some(Command::LoadPages(t)) = d.next_command(Time(0)) else { panic!("a fetch") };
    let (second, rows) = reads(&mut d);
    assert_eq!(rows, [(long, 32, 16)]);
    finish(&mut d, &t);
    ended(&mut d, second);
}

#[test]
fn what_was_fetched_is_not_given_up_before_its_chat_comes_in() {
    // The pool of windows is just large enough for the reader, who is in the third pass and holds three pages, and for the two that come from the host.
    let mut d = back_from_the_host(5, vec![Pass::new(16, 1000)], 10);
    arrive(&mut d, 200, 63);
    let (first, _) = reads(&mut d);
    ended(&mut d, first);
    let (second, _) = reads(&mut d);
    ended(&mut d, second);
    let (third, rows) = reads(&mut d);
    assert_eq!(rows[0].1, 32);
    arrive(&mut d, 1, 63);
    let Some(Command::LoadPages(t)) = d.next_command(Time(0)) else { panic!("a fetch") };
    assert_eq!(t.pages.iter().filter(|p| p.pool == Pool::Window).count(), 2);
    finish(&mut d, &t);
    assert!(d.next_command(Time(0)).is_none());
    d.tidy(); // as the engine does while the cards work
    ended(&mut d, third);
    // There is no room for both of them. Behind the reader's end it goes on from what was fetched.
    read(&mut d, 48);
    read(&mut d, 62);
}

#[test]
fn a_newcomer_need_not_wait_for_somebody_elses_save() {
    // Two write, one of them ends, and its pages go to the host. Somebody new comes in meanwhile, if there is room for all of its text.
    for (pages, comes) in [(8, true), (7, false)] {
        let mut d = with_slots(pages, 14, 10, 3);
        let ask = |first: u32, words: u32, most: u32| Ask {
            question: Question { more: None, prompt: (first..first + words).map(Word).collect(), most: Rows(most), draw: Draw::Greedy, ends: Default::default() },
            alone: false,
            every_row: false,
        };
        let writer = d.arrive(ask(200, 10, 40), Time(0)).unwrap(); // 49 rows: four pages
        let one = d.arrive(ask(300, 6, 1), Time(0)).unwrap(); // one page, and it ends with its first word
        let (first, rows) = reads(&mut d);
        assert_eq!(rows.into_iter().collect::<std::collections::BTreeSet<_>>(), [(writer, 0, 10), (one, 0, 6)].into());
        ended(&mut d, first);
        let Some(Command::Pass(Order::Write { piece, .. })) = d.next_command(Time(0)) else { panic!("the writer goes on") };
        let Some(Command::SavePages(save)) = d.next_command(Time(0)) else { panic!("and a save goes beside it") };
        ended(&mut d, piece);
        let new = d.arrive(ask(400, 5, 44), Time(0)).unwrap(); // 48 rows: three pages; one is held by the save
        let came = |d: &mut Desk<Batching>| match d.next_command(Time(0)) {
            Some(Command::Pass(Order::Read { piece, chunks })) => {
                assert!(matches!(&chunks[..], [Chunk::Read(p)] if p.chat == new));
                ended(d, piece);
                true
            }
            Some(Command::Pass(Order::Write { piece, .. })) => {
                ended(d, piece);
                false
            }
            other => panic!("{other:?}"),
        };
        assert_eq!(came(&mut d), comes, "{pages} pages");
        finish(&mut d, &save);
        if !comes {
            assert!(came(&mut d), "the save is through");
        }
    }
}

#[test]
fn a_writer_uses_its_reservation_during_a_save() {
    let mut d = configured(6, 10);
    let prior = save(&mut d, 1);
    let question =
        Question { more: None, prompt: (200..215).map(Word).collect(), most: Rows(2), draw: Draw::Greedy, ends: Default::default() };
    d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    read(&mut d, 0);
    let Some(Command::Pass(Order::Write { piece, rounds })) = d.next_command(Time(0)) else { panic!("writer stalled on unrelated save") };
    assert_eq!(rounds[0].from, Pos(15));
    d.done(piece, vec![Said { logs: None, words: vec![Word(2)], drafts: Drafts::default() }]);
    finish(&mut d, &prior);
}

#[test]
fn one_restore_serves_two_waiters() {
    let mut d = desk();
    for first in [1, 100] {
        let t = save(&mut d, first);
        finish(&mut d, &t);
    }
    arrive(&mut d, 1, 63);
    arrive(&mut d, 1, 63);
    let Some(Command::LoadPages(t)) = d.next_command(Time(0)) else { panic!() };
    finish(&mut d, &t);
    read(&mut d, 62);
    read(&mut d, 62);
    assert!(d.next_command(Time(0)).is_none());
    assert!(d.is_idle());
}

#[test]
fn edit_a_restored_tail_without_overwriting_the_original() {
    let mut d = capacity(5, 4, 10);
    let original = save(&mut d, 1);
    finish(&mut d, &original);
    let other = save(&mut d, 100);
    finish(&mut d, &other);
    let prompt = (1..=61).chain([800, 801]).map(Word).collect();
    let question = Question { more: None, prompt, most: Rows(1), draw: Draw::Greedy, ends: Default::default() };
    d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let Some(Command::LoadPages(t)) = d.next_command(Time(0)) else { panic!("missing branch restore") };
    finish(&mut d, &t);
    let Some(Command::Pass(Order::Read { piece, chunks })) = d.next_command(Time(0)) else { panic!() };
    let [Chunk::Read(p)] = chunks.as_slice() else { panic!() };
    assert_eq!(p.from, Pos(61));
    for pages in [&p.pages.common, &p.pages.window] {
        let (old, rows) = pages.fork.unwrap();
        assert_eq!(rows, Rows(13));
        assert_eq!(pages.read_only, Pos(61));
        assert_ne!(pages.add.last().unwrap(), &old);
    }
    d.done(piece, vec![Said { logs: None, words: vec![Word(0)], drafts: Drafts::default() }]);
    let Some(Command::SavePages(branch)) = d.next_command(Time(0)) else { panic!("missing branch save") };
    assert_eq!(branch.pages.len(), 2, "already saved prefix copied twice");
    assert!(branch.pages.iter().all(|p| original.pages.iter().all(|q| (p.pool, p.host) != (q.pool, q.host))));
    finish(&mut d, &branch);
    arrive(&mut d, 1, 63);
    read(&mut d, 62);
}

/// Everything a chat of so many words and so long an answer asks of the cards, to its end. True if something came from the host.
fn whole(d: &mut Desk<Batching>, prompt: Vec<Word>, most: u32) -> (bool, Pos) {
    let question = Question { more: None, prompt: prompt.into(), most: Rows(most), draw: Draw::Greedy, ends: Default::default() };
    d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let (mut fetched, mut from, mut drawn) = (false, None, 0);
    while let Some(command) = d.next_command(Time(0)) {
        match command {
            Command::LoadPages(t) => {
                fetched = true;
                finish(d, &t);
            }
            Command::SavePages(t) => finish(d, &t),
            Command::Pass(order) => {
                let last = match &order {
                    Order::Read { chunks, .. } => {
                        let [Chunk::Read(p)] = chunks.as_slice() else { panic!("one chat, one chunk") };
                        from.get_or_insert(p.from);
                        p.last.is_some()
                    }
                    Order::Write { .. } => true,
                    other => panic!("{other:?}"),
                };
                drawn += u32::from(last);
                d.done(order.piece(), last.then(|| Said { logs: None, words: vec![Word(1000 + drawn)], drafts: Drafts::default() }).into_iter().collect());
            }
        }
    }
    assert!(d.is_idle() && drawn == most);
    (fetched, from.expect("something is always read"))
}

/// The next turn mostly leaves out what was thought before the answer, and who asks again leaves out all of it: such a text goes on where the question ended.
#[test]
fn a_chat_comes_back_from_the_host_where_its_question_ended() {
    // The answer ends within the question's window, and far behind it: then only whole pages of the question are left.
    for (asked, answered, back) in [(47, 17, 47), (31, 33, 16)] {
        // One page more than a chat needs: the source of the page in which the question ends and the next one goes another way.
        let mut d = with_host([8, 6], 5, 4, 10, 1);
        let question = || (1..=asked).map(Word);
        assert_eq!(whole(&mut d, question().collect(), answered), (false, Pos(0)));
        assert_eq!(whole(&mut d, (100..163).map(Word).collect(), 1), (false, Pos(0)), "it takes the pages of the first");
        let next = question().chain((0..5).map(|i| Word(500 + i))).collect();
        assert_eq!(whole(&mut d, next, 1), (true, Pos(back)), "a question of {asked} words");
    }
}

#[test]
fn save_and_load_never_own_an_active_writers_turn() {
    let mut d = capacity(6, 6, 10);
    // A real saved set, no surviving card copy after restart.
    let s = save(&mut d, 1);
    finish(&mut d, &s);
    let mut d = capacity(6, 6, 10).restore(&d.checkpoint().unwrap()).unwrap();
    let question =
        Question { more: None, prompt: (201..215).map(Word).collect(), most: Rows(4), draw: Draw::Greedy, ends: Default::default() };
    d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    read(&mut d, 0);
    arrive(&mut d, 1, 63);
    let Some(Command::LoadPages(t)) = d.next_command(Time(0)) else { panic!("no background load") };
    for i in 0..3 {
        let Some(Command::Pass(Order::Write { piece, rounds })) = d.next_command(Time(0)) else { panic!("blocked writer") };
        assert_eq!(rounds[0].from, Pos(14 + i));
        d.done(piece, vec![Said { logs: None, words: vec![Word(12)], drafts: Drafts::default() }]);
    }
    finish(&mut d, &t);
    read(&mut d, 62);
    let Some(Command::SavePages(s)) = d.next_command(Time(0)) else { panic!("no save") };
    finish(&mut d, &s);
}

/// The first in line waits for room, and a chat writes on. The desk looks the long text up once, not before every round, for the cards wait meanwhile.
#[test]
fn no_round_waits_until_a_text_without_room_is_looked_up_again() {
    const TEXT: u32 = 100_000;
    for host in [0, 2 * TEXT / 16] {
        let model = Batching {
            company: vec![],
            common: TEXT / 16 + 100,
            window: Window::Paged { pages: 400, rows: Rows(512) },
            drafts: vec![Rows(0); 2],
            read: vec![Pass::new(4096, 1000)],
            write: vec![Pass::new(2, 50)],
            max_wait: Time(1100),
            mixed: false,
        };
        let mut d = Desk::new(model, Settings { slots: 2, longest: Pos(2 * TEXT), company_us: 0 });
        if host > 0 {
            d = d.with_store(StorePlan { cards: 1, common: HostPool { pages: host, copy: Time(1) }, window: HostPool { pages: 400, copy: Time(1) }, setup: Time(1) });
        }
        let ask = |d: &mut Desk<Batching>, first: u32, words: u32, most: u32| {
            let question = Question { more: None, prompt: (first..first + words).map(Word).collect(), most: Rows(most), draw: Draw::Greedy, ends: Default::default() };
            d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        };
        // How long the desk took before each order. A copy is done at once.
        let play = |d: &mut Desk<Batching>, orders: usize| {
            let mut took = vec![];
            while took.len() < orders {
                let began = std::time::Instant::now();
                let Some(command) = d.next_command(Time(0)) else { break };
                match command {
                    Command::Pass(order) => {
                        took.push(began.elapsed());
                        ended(d, order.piece());
                    }
                    Command::SavePages(t) | Command::LoadPages(t) => d.copied(t.piece, CardNo(0)),
                }
            }
            took
        };
        ask(&mut d, 1, TEXT, 1);
        play(&mut d, usize::MAX);
        // Somebody takes more room than is left beside that text, and writes.
        ask(&mut d, 1_000_000, 3200, 1000);
        play(&mut d, 10);
        ask(&mut d, 1, TEXT, 1);
        let mut took = play(&mut d, 41);
        let looked_up = took.remove(0);
        took.sort();
        assert!(took[20] * 10 < looked_up, "with {host} pages on the host: {looked_up:?} for the first round and {:?} for the later ones", took[20]);
    }
}
