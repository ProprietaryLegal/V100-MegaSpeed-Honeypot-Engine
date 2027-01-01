// SPDX-License-Identifier: Apache-2.0
//! All interleavings for finite casts. The pipeline's repeating casts live in walk.rs.
use super::*;
use crate::chat::{Doing, Holds, Next};
use crate::walk::Wide;
use std::collections::HashSet;
use std::hash::Hash;

type State = Desk<Batching>;

#[derive(Default, Debug)]
struct Seen {
    states: usize,
    edges: usize,
    ends: usize,
    shared: [usize; 2],
    forks: [usize; 2],
    reads: usize,
    writes: usize,
    mixed: usize,
    rolled_back: usize,
    pressure: usize,
    put_back: usize,
    put_back_reader: usize,
    oldest_advanced: usize,
    /// Somebody was not asked again.
    vain: usize,
}

/// Derive the reference counts from all the live page tables independently.
/// A fork source is an extra reader until its pass has finished.
fn check(d: &State, seen: &mut Seen) {
    let books = d.books.as_ref().unwrap();
    let arrival = d.running.iter().map(|r| r.chat.no).chain(d.waiting.iter().map(|w| w.chat.no));
    assert!(arrival.is_sorted_by(|a, b| a < b), "a younger chat passed a waiting predecessor");
    assert_eq!(d.running.len(), books.active.len());
    assert_eq!(d.running.len(), d.slots.iter().filter(|s| !s.is_free()).count());
    for r in &d.running {
        assert_eq!(d.slots[r.slot.0 as usize].holds, Holds::Chat(r.chat.no));
        assert!(!r.chat.ask.alone || d.running.len() == 1);
        let b = &books.active[&r.chat.no];
        assert!(b.through <= r.done && r.done <= b.need.end);
        if !d.flight.iter().any(|f| f.piece == r.last) {
            assert_eq!(b.through, r.done);
        }
        if let Doing::Writing { answer, next, .. } = &r.doing {
            let committed = r.chat.ask.question.prompt.len() + answer.len() - 1;
            assert_eq!(b.through, Pos::of(committed));
            if let Next::UnderWay { rows } = next {
                assert_eq!(r.done, Pos::of(committed + rows.0 as usize));
            }
        }
        if b.through > Pos::ZERO {
            assert_eq!(b.lines[WINDOW].first, b.through.0.saturating_sub(books.back) as usize / 16);
        }
    }
    for (k, s) in books.shelves.iter().enumerate() {
        let free: HashSet<_> = s.free.iter().copied().collect();
        let idle: HashSet<_> = s.idle.iter().map(|p| p.2).collect();
        assert_eq!((free.len(), idle.len()), (s.free.len(), s.idle.len()));
        let mut users = vec![0; s.cells.len()];
        let mut mutable = vec![false; users.len()];
        for b in books.active.values() {
            let l = &b.lines[k];
            assert!(l.pages.len() <= b.need.total[k]);
            assert_eq!(l.pages.iter().collect::<HashSet<_>>().len(), l.pages.len());
            for (i, p) in l.pages.iter().enumerate() {
                users[p.0 as usize] += 1;
                if ((l.first + i + 1) * 16).min(b.need.end.0 as usize) > l.read_only.0 as usize {
                    mutable[p.0 as usize] = true;
                }
            }
            if let Some(no) = l.fork {
                seen.forks[k] += 1;
                users[no.0 as usize] += 1;
                assert!(!l.pages.contains(&no));
            }
        }
        for (i, cell) in s.cells.iter().enumerate() {
            let no = PageNo(i as u32);
            assert_eq!(cell.users, users[i], "wrong reference count for pool {k} {no:?}");
            assert_eq!(
                usize::from(free.contains(&no)) + usize::from(idle.contains(&no)) + usize::from(users[i] > 0),
                1,
                "page lost or counted twice"
            );
            assert_eq!(idle.contains(&no), cell.users == 0 && cell.node.is_some());
            if users[i] > 1 {
                seen.shared[k] += 1;
                assert!(!mutable[i] && cell.node.is_some(), "writable shared page {no:?} in {k}, books {:#?}", books.active);
            }
            if let Some(id) = cell.node {
                assert_eq!(books.tree[&id].pages[k], Some(no));
            }
        }
        for (id, node) in books.tree.all() {
            if let Some(no) = node.pages[k] {
                assert_eq!(s.cell(no).node, Some(id));
            }
            if id != ROOT {
                assert_eq!(books.tree.child(node.parent, &node.words), Some(id));
                assert_eq!(usize::from(node.tips), books.active.values().filter(|b| b.tip == id).count());
            }
        }
        let _room = books.spare(k);
    }
}

fn ask(first: u32, rows: u32, most: u32) -> Ask {
    let question =
        Question { more: None, prompt: (first..first + rows).map(Word).collect(), most: Rows(most), ends: [Word(0)].into(), draw: Draw::Greedy };
    Ask { question, alone: false, every_row: false }
}

// Count one unit for each prompt row and requested word, ignoring speculation.
// A chat remains one or more units from zero until the reply that ends it.
pub(super) fn work(d: &State) -> BTreeMap<ChatNo, u32> {
    let work = |q: &Question| (q.prompt.len() as u32 + q.most.0).min(d.settings.longest.0);
    let queued = d.waiting.iter().map(|w| (w.chat.no, work(&w.chat.ask.question)));
    let active = d.running.iter().map(|r| {
        let committed = d.books.as_ref().unwrap().active[&r.chat.no].through;
        (r.chat.no, work(&r.chat.ask.question) - committed.0)
    });
    queued.chain(active).collect()
}

fn remaining(d: &State) -> u32 {
    work(d).values().sum()
}

fn requeued(before: &State, after: &State, seen: &mut Seen) {
    let mut expected = work(before);
    let (&oldest, &left) = expected.first_key_value().unwrap();
    let mut returned = false;
    for r in &before.running {
        let Some(w) = after.waiting.iter().find(|w| w.chat.no == r.chat.no) else { continue };
        returned = true;
        seen.put_back += 1;
        seen.put_back_reader += usize::from(r.reads());
        assert_ne!(oldest, r.chat.no, "put back the oldest chat");
        let mut q = r.chat.ask.question.clone();
        if let Doing::Writing { answer, .. } = &r.doing {
            let mut prompt = q.prompt.to_vec();
            prompt.extend_from_slice(answer);
            q.prompt = prompt.into();
            q.most.0 -= answer.len() as u32;
        }
        assert_eq!(q, w.chat.ask.question);
        *expected.get_mut(&r.chat.no).unwrap() += before.books.as_ref().unwrap().active[&r.chat.no].through.0;
    }
    // Issuing an order never counts speculative rows as progress. After
    // a put-back in these two-slot casts the survivor must be served now.
    assert_eq!(expected[&oldest], left);
    assert_eq!(work(after), expected);
    if returned {
        assert!(after.running.iter().any(|r| r.chat.no == oldest && r.last == after.flight[0].piece));
    }
}

fn replies(d: &State, due: &[ChatNo], said: &mut Vec<Said>, visit: &mut impl FnMut(Vec<Said>)) {
    let Some((&chat, later)) = due.split_first() else {
        visit(said.clone());
        return;
    };
    let r = d.running.iter().find(|r| r.chat.no == chat);
    let rows = match r.map(|r| &r.doing) {
        Some(Doing::Writing { next: Next::UnderWay { rows }, .. }) => rows.0,
        Some(Doing::FirstWord) => 1,
        None => 0, // an answer to a departed client is discarded
        _ => panic!("reply without an order"),
    };
    for kept in 0..=rows {
        let words = if kept == 0 { vec![Word(0)] } else { vec![Word(9); kept as usize] };
        said.push(Said { logs: None, words, drafts: Drafts { chances: vec![], words: vec![Word(9)], parents: vec![] } });
        replies(d, later, said, visit);
        said.pop();
    }
}

// Reconstruct what the runner knows from the prior live table and this
// order's additions. An old entry in a reused slot supplies no valid row.
pub(super) fn tables(before: &State, after: &State, chat: ChatNo, from: Pos, rows: Rows, pages: &Tables) {
    let old = before.books.as_ref().unwrap().active.get(&chat);
    let b = &after.books.as_ref().unwrap().active[&chat];
    let low = from.0.saturating_sub(before.model.window.size().1);
    for (k, delta, first) in [(COMMON, &pages.common, 0), (WINDOW, &pages.window, low)] {
        if b.need.total[k] == 0 {
            continue;
        }
        assert!(delta.first.0.is_multiple_of(16));
        assert!(delta.read_only >= from, "row {from:?} follows an uninitialized prefix in pool {k}");
        let base = delta.first.0 / 16;
        let mut live = HashSet::new();
        for page in first / 16..(from.0 + rows.0).div_ceil(16) {
            let no = if page >= base {
                delta.add.get((page - base) as usize).copied()
            } else {
                old.and_then(|b| b.lines[k].at(page as usize))
            };
            assert!(no.is_some(), "row {from:?} needs absent page {page} in pool {k}");
            assert_eq!(no, b.lines[k].at(page as usize));
            assert!(live.insert(no));
        }
    }
}

fn inspect(before: &State, after: &State, order: &Order, seen: &mut Seen) {
    let mut replies = vec![];
    let mut rows = 0;
    let mut chats = HashSet::new();
    let writing = |r: &Round| {
        let old = before.running.iter().find(|c| c.chat.no == r.chat).unwrap();
        tables(before, after, r.chat, r.from, r.rows, &r.pages);
        assert_eq!(old.done, r.from);
        assert_eq!(r.rows.0 as usize, r.words.len());
        assert_eq!(r.words, vec![Word(9); r.words.len()]);
        r.chat
    };
    match order {
        Order::Read { chunks, .. } => {
            seen.reads += usize::from(chunks.len() > 1);
            for c in chunks {
                assert!(chats.insert(c.chat()));
                rows += c.rows().0;
                match c {
                    Chunk::Read(p) => {
                        tables(before, after, p.chat, p.from, p.rows, &p.pages);
                        let begin =
                            p.start.map(Start::at).unwrap_or_else(|| before.running.iter().find(|r| r.chat.no == p.chat).unwrap().done);
                        assert_eq!(p.from, begin);
                        assert!(p.rows.0 > 0);
                        let end = p.from.0 + p.rows.0;
                        assert!(end <= p.words.len() as u32);
                        assert_eq!(p.last.is_some(), end as usize == p.words.len());
                        if p.last.is_some() {
                            replies.push(p.chat);
                        }
                    }
                    Chunk::Write(r) => {
                        seen.mixed += 1;
                        replies.push(writing(r));
                    }
                }
            }
            assert!(rows <= 32);
        }
        Order::Write { rounds, .. } => {
            seen.writes += usize::from(rounds.len() > 1);
            for r in rounds {
                assert!(chats.insert(r.chat));
                rows += r.rows.0;
                replies.push(writing(r));
            }
            assert!(rows <= 4);
        }
        Order::Part { .. } | Order::Guess { .. } | Order::See { .. } => panic!("stages in a single pass"),
    }
    assert!(rows > 0);
    assert_eq!(order.answers(), replies);
}

fn cast(asks: &[Ask], common: u32, mixed: bool, seen: &mut Seen) {
    let plan = Batching {
        company: vec![],
        common,
        window: Window::Paged { pages: 5, rows: Rows(8) },
        mixed,
        read: vec![Pass::new(16, 8), Pass::new(32, 16)],
        write: vec![Pass::new(4, 4)],
        max_wait: Time(12),
        drafts: vec![Rows(1); 2],
    };
    walk(asks, plan, Settings::DEFAULT_AHEAD, seen);
}

fn walk(asks: &[Ask], plan: Batching, ahead: Rows, seen: &mut Seen) {
    let settings = Settings { slots: 2, longest: Pos(64), company_us: 0 };
    let first = Desk::new(plan, settings.with_ahead(ahead));
    let mut todo = vec![(first, 0u8)];
    let mut visited = HashSet::new();
    while let Some((d, arrived)) = todo.pop() {
        let mut h = Wide(1);
        (arrived, &d.waiting, &d.running, &d.slots, &d.flight, d.reader_was_last, d.given, &d.books, d.vain).hash(&mut h);
        if !visited.insert(h.0) {
            continue;
        }
        seen.states += 1;
        check(&d, seen);
        let mut moves = 0;
        let mut push = |state, mask| {
            moves += 1;
            todo.push((state, mask));
        };
        for (i, ask) in asks.iter().enumerate() {
            if arrived & (1 << i) == 0 {
                let mut then = d.clone();
                then.arrive(ask.clone(), Time(0)).unwrap();
                push(then, arrived | (1 << i));
            }
        }
        let live: Vec<_> = d.waiting.iter().map(|w| w.chat.no).chain(d.running.iter().map(|r| r.chat.no)).collect();
        assert_eq!(d.clone().fault(), live);
        for chat in live {
            let mut then = d.clone();
            assert!(then.leave(chat));
            assert!(remaining(&then) < remaining(&d));
            assert!(!then.leave(chat));
            push(then, arrived);
        }
        let mut then = d.clone();
        if let Some(f) = d.flight.first() {
            assert!(then.next(Time(0)).is_none());
            replies(&d, &f.answers, &mut vec![], &mut |said| {
                let mut then = d.clone();
                let expected: Vec<_> = f.answers.iter().copied().filter(|c| d.running.iter().any(|r| r.chat.no == *c)).collect();
                let got = then.done(f.piece, said);
                let served = d.running.iter().any(|r| r.last == f.piece);
                assert_eq!(remaining(&then) < remaining(&d), served, "a live pass must reduce the work left");
                assert!(remaining(&then) <= remaining(&d));
                if let Some((&oldest, &prior)) = work(&d).first_key_value() {
                    let new = work(&then).get(&oldest).copied().unwrap_or(0);
                    if d.running.iter().any(|r| r.chat.no == oldest && r.last == f.piece) {
                        assert!(new < prior, "oldest chat did not advance");
                        seen.oldest_advanced += 1;
                    } else {
                        assert_eq!(new, prior);
                    }
                }
                assert_eq!(got.iter().map(|g| g.chat).collect::<Vec<_>>(), expected);
                for g in got {
                    if let Some(r) = then.running.iter().find(|r| r.chat.no == g.chat) {
                        let old = d.running.iter().find(|r| r.chat.no == g.chat).unwrap();
                        seen.rolled_back += usize::from(r.done < old.done);
                    }
                }
                push(then, arrived);
            });
        } else if d.is_idle() {
            assert!(then.next(Time(0)).is_none());
            assert_eq!(remaining(&d), 0);
            seen.ends += 1;
        } else {
            let order = then.next(Time(0)).expect("stalled with no outstanding order");
            // Whoever found no way in is not asked again while the chats only write. Asked all the same it would hear the same.
            let mut anew = d.clone();
            anew.vain = Default::default();
            assert_eq!(anew.next(Time(0)).as_ref(), Some(&order), "{:?} was not asked again", d.vain);
            seen.vain += usize::from(d.vain != Default::default());
            requeued(&d, &then, seen);
            inspect(&d, &then, &order, seen);
            seen.pressure += usize::from(!then.waiting.is_empty() && then.running.len() < 2);
            push(then, arrived);
        }
        seen.edges += moves;
    }
}

#[test]
fn deepest_complete_window_after_any_loss() {
    let plan = Batching {
        company: vec![],
        common: 8,
        window: Window::Paged { pages: 8, rows: Rows(24) },
        mixed: false,
        read: vec![Pass::new(64, 16)],
        write: vec![Pass::new(4, 4)],
        max_wait: Time(20),
        drafts: vec![Rows(0)],
    };
    let mut d = Desk::new(plan, Settings { slots: 1, longest: Pos(128), company_us: 0 });
    let same = ask(1, 64, 1);
    d.arrive(same.clone(), Time(0)).unwrap();
    let p = d.next(Time(0)).unwrap();
    d.done(p.piece(), vec![Said { logs: None, words: vec![Word(90)], drafts: Drafts::default() }]);
    // Remove every subset of this real pass's two tables. The oracle
    // checks individual rows for every possible start, including edits.
    for missing in 0..256 {
        let mut books = d.books.clone().unwrap();
        let has = |k: usize, row: u32| missing & (1 << (k * 4 + row as usize / 16)) == 0;
        for (i, node) in books.tree.all_mut().skip(1).enumerate() {
            for (k, p) in node.pages.iter_mut().enumerate() {
                if !has(k, i as u32 * 16) {
                    *p = None;
                }
            }
        }
        for length in 1..=65 {
            let a = ask(1, length, 1);
            let need = Need::of(&a, &d).unwrap();
            let hit = books.find(&a.question.prompt, need);
            let n = (0..length).rev().find(|&n| {
                (0..n).all(|r| has(COMMON, r)) && (n.saturating_sub(24)..n).all(|r| has(WINDOW, r))
            }).unwrap();
            assert_eq!(hit.at, Pos(n), "mask {missing:08b}, length {length}");
        }
    }
}

#[test]
fn every_small_batch() {
    let mut seen = Seen::default();
    walk(&[ask(1, 49, 1), ask(60, 49, 1), ask(1, 49, 1)], Batching {
        company: vec![],
        common: 8,
        window: Window::Paged { pages: 4, rows: Rows(24) },
        mixed: false,
        read: vec![Pass::new(32, 16)],
        write: vec![Pass::new(4, 4)],
        max_wait: Time(20),
        drafts: vec![Rows(0); 2],
    }, Settings::DEFAULT_AHEAD, &mut seen);
    for mixed in [false, true] {
        let pressure = |common| Batching {
            company: vec![],
            common,
            window: Window::Paged { pages: 5, rows: Rows(8) },
            mixed,
            read: vec![Pass::new(8, 4), Pass::new(32, 16)],
            write: vec![Pass::new(4, 4)],
            max_wait: Time(8),
            drafts: vec![Rows(1); 2],
        };
        walk(&[ask(1, 15, 4), ask(25, 15, 4), ask(45, 1, 1)], pressure(2), Rows(1), &mut seen);
        walk(&[ask(1, 15, 4), ask(25, 47, 1)], pressure(4), Rows(1), &mut seen);
        // The first writes across the end of its second page while the second is still read.
        let roomy = Batching { window: Window::Paged { pages: 8, rows: Rows(8) }, ..pressure(5) };
        walk(&[ask(1, 29, 6), ask(60, 47, 1)], roomy, Rows(1), &mut seen);
        walk(&[ask(1, 31, 4), ask(1, 31, 4)], pressure(3), Rows(1), &mut seen);
        cast(&[ask(1, 17, 3), ask(1, 18, 3)], 3, mixed, &mut seen);
        cast(&[ask(2, 15, 3), ask(24, 16, 3)], 4, mixed, &mut seen);
        cast(&[ask(1, 17, 2), ask(1, 19, 1), ask(24, 16, 1)], 3, mixed, &mut seen);
        cast(&[ask(1, 35, 2), ask(1, 16, 2)], 4, mixed, &mut seen);
    }
    println!("{seen:?}");
    assert!(seen.reads > 0 && seen.writes > 0 && seen.mixed > 0 && seen.pressure > 0 && seen.ends > 0 && seen.rolled_back > 0 && seen.vain > 0);
    assert!(seen.shared.into_iter().chain(seen.forks).all(|n| n > 0));
    assert!(seen.put_back > seen.put_back_reader && seen.put_back_reader > 0 && seen.oldest_advanced > 0);
}

#[derive(Clone)]
struct WaypointModel(Batching, u8);

impl Model for WaypointModel {
    type Memory = Option<Pos>;
    type Proposal = Drafts;

    fn batching(&self) -> Option<&Batching> { Some(&self.0) }
    fn needs_slot(&self) -> bool { true }
    fn waypoints(&self) -> u8 { self.1 }
    fn sizes(&self) -> Sizes { self.0.sizes() }
    fn lag(&self) -> &[u8] { &[] }
    fn next_chunk(&self, reading: &Reading) -> Cut { self.0.next_chunk(reading) }
    fn unused(&self) -> Option<Pos> { None }
    fn begin(&self, memory: &mut Option<Pos>, start: Start, _: Option<Option<Pos>>) {
        if matches!(start, Start::Empty | Start::Waypoint { .. }) {
            *memory = None;
        }
    }
    fn ordered(&self, memory: &mut Option<Pos>, to: Pos, prompt: &std::sync::Arc<[Word]>) {
        if to == Pos::of(prompt.len()) {
            *memory = Some(to);
        }
    }
    fn fork(&self, memory: &Option<Pos>, prompt: &[Word], words: &[Word]) -> Option<Pos> {
        let end = (*memory)?;
        let n = end.0 as usize;
        (n > 0 && n == prompt.len() && words.starts_with(prompt))
            .then_some(if words.len() > n { end } else { Pos(end.0 - 1) })
    }
    fn pick_up(&self, memory: &Option<Pos>, record: Option<&Record>, words: &[Word]) -> Option<Start> {
        let record = record?;
        let n = record.done.0 as usize;
        let old = record.prompt.iter().chain(&record.answer);
        if n > record.prompt.len() && n < words.len() && old.take(n).eq(&words[..n]) {
            return Some(Start::Slot { at: record.done, from_copy: false });
        }
        let end = (*memory)?;
        let k = end.0 as usize;
        if k == 0 || k != record.prompt.len() || record.done < end || !words.starts_with(&record.prompt) {
            return None;
        }
        Some(Start::Slot { at: if words.len() > k { end } else { Pos(end.0 - 1) }, from_copy: true })
    }
    fn reach(&self) -> Rows { Rows(0) }
}

/// Exhaustive state-space walk for a slot-and-waypoint model under tight cache pressure,
/// shared prefixes, cancellations, put-backs, and page evictions.
#[test]
fn every_waypoint_batch() {
    let make = |prefix: u32, plen: u32, tail: u32, tlen: u32, most: u32| {
        let mut prompt: Vec<Word> = (prefix..prefix + plen).map(Word).collect();
        prompt.extend((tail..tail + tlen).map(Word));
        let question = Question { more: None, prompt: prompt.into(), most: Rows(most), ends: [Word(0)].into(), draw: Draw::Greedy };
        Ask { question, alone: false, every_row: false }
    };
    let casts: Vec<(Vec<Ask>, u32, u8)> = vec![
        // Two prompts sharing 24 words (div=16) + unrelated prompt under tight 4-page cache (forces eviction!).
        (vec![make(1, 24, 100, 10, 2), make(1, 24, 200, 10, 2), make(500, 34, 600, 1, 1)], 4, 2),
        // Same shared prefix with 1 waypoint bank and 1 slot, plus identical repeat!
        (vec![make(1, 32, 100, 4, 2), make(1, 32, 200, 4, 2), make(1, 32, 100, 4, 1)], 5, 1),
        // 33-word boundary (len = pass + 1 = 33 -> waypoint=32 and end-1=32 coincide!): exact repeat vs last-word diff!
        (vec![make(1, 32, 100, 1, 2), make(1, 32, 200, 1, 2), make(1, 32, 100, 1, 1)], 5, 2),
    ];
    let mut wp_saves = 0usize;
    let mut wp_starts = 0usize;
    let mut ends = 0usize;
    let mut states = 0usize;

    for (asks, common, banks) in casts {
        let plan = Batching {
            company: vec![],
            common,
            window: Window::None,
            mixed: false,
            read: vec![Pass::new(16, 8), Pass::new(32, 16)],
            write: vec![Pass::new(4, 4)],
            max_wait: Time(12),
            drafts: vec![Rows(0); 2],
        };
        let settings = Settings { slots: 2, longest: Pos(64), company_us: 0 };
        let first = Desk::new(WaypointModel(plan, banks), settings.with_ahead(Rows(1)));
        let mut todo = vec![(first, 0u8)];
        let mut visited = HashSet::new();
        while let Some((d, arrived)) = todo.pop() {
            let mut h = Wide(1);
            (arrived, &d.waiting, &d.running, &d.slots, &d.flight, d.reader_was_last, d.given, &d.books, &d.waypoints, d.vain).hash(&mut h);
            if !visited.insert(h.0) {
                continue;
            }
            states += 1;
            let books = d.books.as_ref().unwrap();
            assert_eq!(d.running.len(), books.active.len());
            for (i, ask) in asks.iter().enumerate() {
                if arrived & (1 << i) == 0 {
                    let mut then = d.clone();
                    then.arrive(ask.clone(), Time(0)).unwrap();
                    todo.push((then, arrived | (1 << i)));
                }
            }
            for chat in d.waiting.iter().map(|w| w.chat.no).chain(d.running.iter().map(|r| r.chat.no)) {
                let mut then = d.clone();
                assert!(then.leave(chat));
                todo.push((then, arrived));
            }
            if let Some(f) = d.flight.first() {
                let mut then = d.clone();
                let said: Vec<Said> = f
                    .answers
                    .iter()
                    .map(|_| Said { logs: None, words: vec![Word(9)], drafts: Drafts::default() })
                    .collect();
                let _ = then.done(f.piece, said);
                todo.push((then, arrived));
            } else if d.is_idle() {
                ends += 1;
            } else {
                let mut then = d.clone();
                let order = then.next(Time(0)).expect("stalled waypoint walk");
                if let Order::Read { chunks, .. } = &order {
                    for c in chunks {
                        let Chunk::Read(p) = c else { panic!("no mixed chunks") };
                        if let Some(Save::Waypoint(bank)) = p.save {
                            wp_saves += 1;
                            assert!(bank < banks);
                            assert!(p.last.is_none());
                            let end = p.from.plus(p.rows);
                            assert!(end.0.is_multiple_of(PAGE) && (end.0 as usize) < p.words.len());
                        }
                        if let Some(Start::Waypoint { bank, at }) = p.start {
                            wp_starts += 1;
                            assert!(bank < banks);
                            assert!(at.0.is_multiple_of(PAGE) && (at.0 as usize) < p.words.len());
                            assert!(p.pages.common.read_only >= at, "waypoint start {at:?} exceeds read_only {:?}", p.pages.common.read_only);
                            // Verify the bank held a committed matching prefix in `d`!
                            let found = d.waypoints.best(&p.words, p.pages.common.read_only);
                            assert!(found.is_some_and(|(b, pos, _)| b == bank && pos == at), "invalid waypoint start {bank}/{at:?}");
                        }
                    }
                }
                todo.push((then, arrived));
            }
        }
    }
    assert!(states > 500 && ends > 0 && wp_saves > 0 && wp_starts > 0, "states={states} ends={ends} wp_saves={wp_saves} wp_starts={wp_starts}");
}
