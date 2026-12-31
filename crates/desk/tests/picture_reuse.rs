// SPDX-License-Identifier: Apache-2.0
//! Picture numbers return as soon as nothing in the desk, tree, store or saved
//! starts refers to them, and never while a cached page still holds their rows.
use desk::pictures::{Id, Named, Picture};
use desk::*;
use std::sync::Mutex;

/// Tests that assert exact reuse of a freed number coordinate on the process table.
static TABLE: Mutex<()> = Mutex::new(());

fn id_of(n: u64) -> Id {
    let mut bytes = [0u8; 32];
    bytes[..8].copy_from_slice(&n.to_le_bytes());
    Id(bytes)
}

fn picture(n: u64, rows: usize) -> Named {
    Named::new(Picture::with_rows(id_of(n), 1, 1, rows, &[[(n & 0xff) as u8; 588]]).unwrap()).unwrap()
}

fn number_of(named: &Named) -> u32 {
    (named.words().next().unwrap().0 & !(1 << 31)) >> 12
}

fn batching(common: u32) -> Batching {
    Batching {
        company: vec![],
        common,
        window: Window::None,
        drafts: vec![Rows(0); 2],
        read: vec![Pass::new(64, 1000)],
        write: vec![Pass::new(2, 50)],
        max_wait: Time(2000),
        mixed: false,
    }
}

fn store_plan(pages: u32) -> StorePlan {
    StorePlan {
        cards: 1,
        common: HostPool { pages, copy: Time(10) },
        window: HostPool { pages: 0, copy: Time(0) },
        setup: Time(5),
    }
}

fn question(prompt: Vec<Word>, pictures: Vec<Named>) -> Question {
    Question {
        prompt: prompt.into(),
        most: Rows(1),
        ends: [Word(1)].into(),
        draw: Draw::Greedy,
        more: talk::More::with_pictures(None, pictures),
    }
}

/// Runs one chat to completion through a desk with or without a host store,
/// finishing any pending page saves and returning the first read chunk's `from` and `rows`.
fn run_chat(desk: &mut Desk<Batching>, q: Question) -> (Pos, Rows, usize) {
    desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
    let (mut first, mut loads) = (None, 0);
    while let Some(command) = desk.next_command(Time(0)) {
        match command {
            Command::Pass(order) => {
                if first.is_none()
                    && let Order::Read { chunks, .. } = &order
                    && let [Chunk::Read(p)] = &chunks[..]
                {
                    first = Some((p.from, p.rows));
                }
                let said = order.answers().iter().map(|_| Said { words: vec![Word(1)], logs: None, drafts: Drafts::default() }).collect();
                desk.done(order.piece(), said);
            }
            Command::SavePages(t) => desk.copied(t.piece, CardNo(0)),
            Command::LoadPages(t) => {
                loads += 1;
                desk.copied(t.piece, CardNo(0));
            }
        }
    }
    assert!(desk.is_idle());
    let (from, rows) = first.expect("every chat reads at least one row");
    (from, rows, loads)
}

fn prompt_with(named: &Named) -> Vec<Word> {
    let mut words = vec![Word(200080)];
    words.extend(named.words());
    words.push(Word(200081));
    words
}

/// Evict pages from card and (if configured) host store with distinct text-only chats.
fn evict_with_text(desk: &mut Desk<Batching>, chats: u32, base: u32) {
    for k in 0..chats {
        let start = base + k * 64;
        let words: Vec<_> = (0..32).map(|i| Word(start + i)).collect();
        run_chat(desk, question(words, vec![]));
    }
}

/// Test 1: More than 524,288 distinct pictures, one chat after another, through the desk with
/// page tables and a store in ordinary memory. All are taken, within 20 seconds.
#[test]
fn more_than_524288_distinct_pictures_through_stored_desk() {
    let _guard = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    let mut desk = Desk::new(batching(4), Settings { slots: 1, longest: Pos(64), company_us: 0 }).with_store(store_plan(4));
    let total: u64 = (1 << 19) + 1000;
    for n in 0..total {
        let pic = picture(1_000_000 + n, 1);
        let words = vec![pic.words().next().unwrap(), Word(100), Word(101)];
        let (from, rows, _) = run_chat(&mut desk, question(words, vec![pic]));
        assert_eq!((from, rows), (Pos(0), Rows(3)));
    }
    assert!(started.elapsed().as_secs() < 20, "took {:?}", started.elapsed());
}

/// Test 2a: While a page with rows of picture A is in the tree, no other picture gets A's number.
/// When the last such page is gone, B gets it, and a question with B finds nothing of A.
#[test]
fn tree_holds_number_until_last_page_is_evicted() {
    let _guard = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let mut desk = Desk::new(batching(4), Settings { slots: 2, longest: Pos(64), company_us: 0 });
    let a = picture(10, 24);
    let a_num = number_of(&a);
    let a_words = prompt_with(&a);
    let (from, rows, _) = run_chat(&mut desk, question(a_words.clone(), vec![a]));
    assert_eq!((from, rows), (Pos(0), Rows(26)));

    // A is still in the tree (2 pages of 16 and 10 rows). No other picture may take its number.
    for k in 0..200 {
        let other = picture(1000 + k, 1);
        assert_ne!(number_of(&other), a_num, "picture {k} stole A's number while A is in the tree");
    }

    // Evict all 4 card pages with text-only chats so A's last page leaves the tree.
    evict_with_text(&mut desk, 4, 10_000);

    let b = picture(20, 24);
    assert_eq!(number_of(&b), a_num, "B should reuse A's freed number once A leaves the tree");
    let b_words = prompt_with(&b);
    assert_eq!(b_words, a_words);
    let q = question(b_words, vec![b]);
    assert_eq!(desk.look(&q).known, Pos::ZERO, "B must find no cached rows of A");
    let (from, rows, _) = run_chat(&mut desk, q);
    assert_eq!((from, rows), (Pos(0), Rows(26)));
}

/// Test 2b: Same when A's pages have left the card but remain in the host store.
#[test]
fn store_holds_number_until_saved_pages_are_evicted() {
    let _guard = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    // 2 card pages, 6 host pages: one text chat evicts A from card pages while A stays in host store.
    let mut desk = Desk::new(batching(2), Settings { slots: 2, longest: Pos(64), company_us: 0 }).with_store(store_plan(6));
    let a = picture(30, 24);
    let a_num = number_of(&a);
    let a_words = prompt_with(&a);
    let (from, rows, _) = run_chat(&mut desk, question(a_words.clone(), vec![a]));
    assert_eq!((from, rows), (Pos(0), Rows(26)));

    // One 32-word text chat (2 pages) evicts A from the 2 card pages, leaving A in the 6-page host store.
    evict_with_text(&mut desk, 1, 20_000);
    for k in 0..200 {
        let other = picture(2000 + k, 1);
        assert_ne!(number_of(&other), a_num, "picture {k} stole A's number while A is in the store");
    }

    // Three more 2-page text chats fill all 6 host pages and evict A's saved set from the store.
    evict_with_text(&mut desk, 3, 30_000);

    let b = picture(40, 24);
    assert_eq!(number_of(&b), a_num, "B should reuse A's freed number once A leaves the store");
    let b_words = prompt_with(&b);
    assert_eq!(b_words, a_words);
    let q = question(b_words, vec![b]);
    assert_eq!(desk.look(&q).known, Pos::ZERO, "B must find no cached rows of A");
    let (from, rows, loads) = run_chat(&mut desk, q);
    assert_eq!((from, rows, loads), (Pos(0), Rows(26), 0));
}

/// Test 3a: Saving with `checkpoint` and reading back with `restore` keeps A's number until evicted.
#[test]
fn checkpoint_and_restore_hold_number_until_evicted() {
    let _guard = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let fresh = || Desk::new(batching(4), Settings { slots: 1, longest: Pos(64), company_us: 0 }).with_store(store_plan(4));
    let mut desk = fresh();
    let a = picture(50, 24);
    let a_num = number_of(&a);
    let a_words = prompt_with(&a);
    run_chat(&mut desk, question(a_words.clone(), vec![a]));
    let image = desk.checkpoint().unwrap();
    drop(desk);

    // Only the checkpoint image holds A now.
    for k in 0..200 {
        assert_ne!(number_of(&picture(3000 + k, 1)), a_num, "checkpoint failed to hold A's number");
    }

    let mut restored = fresh().restore(&image).unwrap();
    drop(image);

    // Only the restored desk holds A now.
    for k in 0..200 {
        assert_ne!(number_of(&picture(4000 + k, 1)), a_num, "restored desk failed to hold A's number");
    }

    // Evict A from the restored desk's card and host store.
    evict_with_text(&mut restored, 4, 40_000);

    let b = picture(60, 24);
    assert_eq!(number_of(&b), a_num, "B should reuse A's number after eviction from restored desk");
    let b_words = prompt_with(&b);
    assert_eq!(b_words, a_words);
    let q = question(b_words, vec![b]);
    assert_eq!(restored.look(&q).known, Pos::ZERO);
    let (from, rows, loads) = run_chat(&mut restored, q);
    assert_eq!((from, rows, loads), (Pos(0), Rows(26), 0));
}

/// Slot-based model (DeepSeek): while a finished chat's record and ring copy stay in a slot,
/// its picture number stays held; once another chat takes the slot, the number returns and a
/// new picture reusing it finds nothing of the old slot.
#[test]
fn slot_record_and_copy_hold_number_until_overwritten() {
    let _guard = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: 1, longest: Pos(4096), company_us: 0 });
    let run_slot = |desk: &mut Desk<DeepSeekV41>, q: Question| -> Pos {
        desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).unwrap();
        let mut first_from = None;
        while let Some(order) = desk.next(Time(0)) {
            if first_from.is_none()
                && let Order::Read { chunks, .. } = &order
                && let [Chunk::Read(p)] = &chunks[..]
            {
                first_from = Some(p.from);
            }
            let said = order.answers().iter().map(|_| Said { words: vec![Word(1)], logs: None, drafts: Rows(0) }).collect();
            desk.done(order.piece(), said);
        }
        assert!(desk.is_idle());
        first_from.unwrap()
    };

    let a = picture(70, 24);
    let a_num = number_of(&a);
    let mut a_words: Vec<_> = (0..200).map(|i| Word(500 + i)).collect();
    a_words.extend(a.words());
    a_words.extend([Word(3), Word(4)]);
    assert_eq!(run_slot(&mut desk, question(a_words.clone(), vec![a])), Pos(0));

    // Slot 0 now keeps Record and Memory::copy of chat A. No other picture may take A's number.
    for k in 0..200 {
        assert_ne!(number_of(&picture(5000 + k, 1)), a_num, "slot record/copy failed to hold A's number");
    }

    // Overwrite slot 0 with an unrelated text-only chat.
    let text: Vec<_> = (0..200).map(|i| Word(9000 + i)).collect();
    assert_eq!(run_slot(&mut desk, question(text, vec![])), Pos(0));

    let b = picture(80, 24);
    assert_eq!(number_of(&b), a_num, "B should reuse A's number once slot 0 is overwritten");
    let mut b_words: Vec<_> = (0..200).map(|i| Word(500 + i)).collect();
    b_words.extend(b.words());
    b_words.extend([Word(3), Word(4)]);
    assert_eq!(b_words, a_words);
    let q = question(b_words, vec![b]);
    assert_eq!(desk.look(&q).known, Pos::ZERO);
    assert_eq!(run_slot(&mut desk, q), Pos(0));
}
