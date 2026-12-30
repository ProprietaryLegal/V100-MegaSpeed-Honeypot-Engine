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
        common: HostPool { pages: 8, copy: Time(10) },
        window: HostPool { pages: 4, copy: Time(30) },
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
fn a_save_goes_before_the_first_rows_of_somebody_who_is_in_already() {
    // Both came in before the first pass, and one is read after the other. Between them nobody is in the middle of a prompt.
    let mut d = with_slots(8, 6, 10, 2);
    for first in [1, 100] {
        arrive(&mut d, first, 63);
    }
    for pos in [0, 16, 32, 48] {
        read(&mut d, pos);
    }
    let Some(Command::SavePages(s)) = d.next_command(Time(0)) else { panic!("the second one has not begun") };
    read(&mut d, 0);
    finish(&mut d, &s);
    for pos in [16, 32, 48] {
        read(&mut d, pos);
    }
    let Some(Command::SavePages(s)) = d.next_command(Time(0)) else { panic!("and then the second one's") };
    finish(&mut d, &s);
    assert!(d.next_command(Time(0)).is_none() && d.is_idle());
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
    let Some(Command::SavePages(s)) = d.next_command(Time(0)) else { panic!("no save") };
    finish(&mut d, &s);
    read(&mut d, 62);
}
