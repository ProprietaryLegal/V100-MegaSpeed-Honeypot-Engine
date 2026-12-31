// SPDX-License-Identifier: Apache-2.0
//! Enumerate client arrivals and departures, pass results and each rank's
//! receipts. Keep the outstanding tickets outside the desk as the oracle.
use super::*;
use std::collections::BTreeSet;
use std::collections::HashSet;
use std::hash::Hash;

#[derive(Clone, Hash)]
struct Ticket {
    save: bool,
    order: Transfer,
    left: u8,
}

#[derive(Clone)]
struct State {
    desk: Desk<Batching>,
    next: usize,
    tickets: Vec<Ticket>,
    /// Where the pass under way writes: the pool, the page, and from which of its rows on.
    writes: Vec<(usize, PageNo, u32)>,
}

fn writes(d: &Desk<Batching>, order: &Order) -> Vec<(usize, PageNo, u32)> {
    let mut all = vec![];
    let mut one = |chat, from: Pos, rows: Rows| {
        let book = &d.books.as_ref().unwrap().active[&chat];
        for (k, line) in book.lines.iter().enumerate().filter(|(k, _)| book.need.total[*k] > 0) {
            if line.fork.is_some() {
                let target = line.at((line.read_only.0 / PAGE) as usize).expect("missing fork destination");
                all.push((k, target, 0));
            }
            let first = from.max(line.read_only).0;
            let end = from.0 + rows.0;
            if first >= end { continue }
            for page in first / PAGE..end.div_ceil(PAGE) {
                all.push((k, line.at(page as usize).expect("a row without a page"), first.saturating_sub(page * PAGE)));
            }
        }
    };
    match order {
        Order::Read { chunks, .. } => chunks.iter().for_each(|c| match c {
            Chunk::Read(p) => one(p.chat, p.from, p.rows),
            Chunk::Write(r) => one(r.chat, r.from, r.rows),
        }),
        Order::Write { rounds, .. } => rounds.iter().for_each(|r| one(r.chat, r.from, r.rows)),
        Order::See { .. } => panic!("picture order for text-only requests"),
        Order::Part { .. } | Order::Guess { .. } => panic!("single stage"),
    }
    all
}

#[derive(Default, Debug)]
struct Seen {
    states: usize,
    edges: usize,
    ends: usize,
    loads: usize,
    /// A copy that begins while a pass is under way, and one that begins while somebody is in the middle of a prompt.
    beside: [usize; 2],
    amid: [usize; 2],
    parallel: usize,
    opposite: usize,
    /// Rounds ordered while something is copied.
    writers: usize,
    /// Somebody comes in beside others while something is saved.
    newcomers: usize,
    /// Nobody writes, for the pages are held by a copy.
    held: usize,
    /// Somebody was not asked again.
    vain: usize,
}

fn check(state: &State) {
    let b = state.desk.books.as_ref().unwrap();
    let s = b.store.as_ref().unwrap();
    assert_eq!(state.tickets.len(), usize::from(s.saving.is_some()) + usize::from(s.loading.is_some()), "early publication");
    for k in [COMMON, WINDOW] {
        let shelf = &b.shelves[k];
        let mut host = BTreeSet::new();
        let mut refs = vec![0; shelf.cells.len()];
        for book in b.active.values() {
            for p in book.lines[k].pages.iter().copied().chain(book.lines[k].fork) {
                refs[p.0 as usize] += 1;
            }
        }
        for h in &s.free[k] {
            assert!(host.insert(*h));
        }
        for (&key, block) in s.blocks.iter().filter(|(key, _)| key.0 == k) {
            assert!(host.insert(block.host));
            assert!(b.tree.contains_key(&key.1));
            let pending = state.tickets.iter().any(|t| t.save && t.order.piece == block.generation);
            assert_eq!(b.saved(k, key.1), !pending, "pending save visible");
            assert_eq!(block.users, s.sets.iter().filter(|set| set.keys.contains(&key)).count());
            assert!(block.users > 0);
        }
        let cap = [s.plan.common.pages, s.plan.window.pages][k];
        assert!(host.into_iter().eq((0..cap).map(HostPage)));
        let mut busy = BTreeSet::new();
        for t in &state.tickets {
            let movement = if t.save { &s.saving } else { &s.loading };
            let m = movement.as_ref().unwrap();
            assert_eq!(m.order, t.order);
            assert_eq!(m.heard.len(), 2);
            for (i, &heard) in m.heard.iter().enumerate() {
                assert_eq!(heard, t.left & (1 << i) == 0);
            }
            for (p, &node) in t.order.pages.iter().zip(&m.nodes) {
                if usize::from(p.pool == Pool::Window) != k {
                    continue;
                }
                if let Some(first) = state.writes.iter().filter(|w| (w.0, w.1) == (k, p.card)).map(|w| w.2).min() {
                    assert!(t.save && p.rows.0 <= first, "{p:?} is copied while a pass writes to it from row {first} on");
                }
                assert!(busy.insert(p.host), "load racing save");
                assert_eq!(p.rows.0 as usize, b.tree[&node].words.len());
                let slot = &s.blocks[&(k, node)];
                assert_eq!((p.generation, p.host), (slot.generation, slot.host));
                assert_eq!(p.generation == t.order.piece, t.save);
                assert_eq!(shelf.cell(p.card).node, t.save.then_some(node));
                let n = &mut refs[p.card.0 as usize];
                if !t.save {
                    assert_eq!(*n, 0, "pass uses a pending load");
                }
                *n += 1;
            }
        }
        for (i, cell) in shelf.cells.iter().enumerate() {
            assert_eq!(cell.users, refs[i], "missing transfer pin");
            let p = PageNo(i as u32);
            let free = shelf.free.iter().filter(|&&x| x == p).count();
            let idle = shelf.idle.iter().filter(|x| x.2 == p).count();
            assert_eq!(free + idle + usize::from(cell.users > 0), 1);
        }
    }
}

/// The first word of a prompt (the others count up from it), its length, how many are to be written, and whether every row is to be read, whatever is there.
type Comes = (u32, u32, u32, bool);

fn arrive(d: &mut Desk<Batching>, (first, n, most, every_row): Comes) {
    let question = Question { more: None, prompt: (first..first + n).map(Word).collect(), most: Rows(most), draw: Draw::Greedy, ends: Default::default() };
    d.arrive(Ask { question, alone: false, every_row }, Time(0)).unwrap();
}

fn answers(d: &Desk<Batching>) -> Vec<Said> {
    d.flight[0].answers.iter().map(|_| Said { logs: None, words: vec![Word(0)], drafts: Drafts::default() }).collect()
}

/// Every order in which the cast can come and go, the passes end and either card ends its copies.
fn walk(desk: Desk<Batching>, cast: &[Comes], seen: &mut Seen) {
    let mut todo = vec![State { desk, next: 0, tickets: vec![], writes: vec![] }];
    let mut known = HashSet::new();
    while let Some(st) = todo.pop() {
        let d = &st.desk;
        let mut h = crate::walk::Wide(1);
        (st.next, &st.tickets, &d.waiting, &d.running, &d.slots, &d.flight, d.given, &d.books, d.reader_was_last, d.copied_beside, d.fetched, d.vain).hash(&mut h);
        if !known.insert(h.0) {
            continue;
        }
        check(&st);
        seen.states += 1;
        let mut after = st.clone();
        let command = after.desk.next_command(Time(0));
        // Forgetting both failed lookups must leave the next order unchanged.
        let mut anew = d.clone();
        anew.vain = Default::default();
        anew.copied_beside = (0, None);
        assert_eq!(anew.next_command(Time(0)), command, "{:?} was not asked again", d.vain);
        seen.vain += usize::from(d.vain != Default::default());
        let writer = d.flight.is_empty() && d.running.iter().any(Running::can_write);
        if command.is_none() && after.desk.copied_beside != d.copied_beside {
            // Whoever has asked goes on from there. While the cards work the engine has the desk tidy up.
            after.desk.tidy();
            todo.push(after);
            continue;
        }
        seen.opposite += usize::from(st.tickets.len() == 2);
        seen.parallel += usize::from(!st.tickets.is_empty() && !d.flight.is_empty());
        let before = todo.len();
        if let Some(&one) = cast.get(st.next) {
            let mut after = st.clone();
            after.next += 1;
            arrive(&mut after.desk, one);
            todo.push(after);
        }
        let open = d.waiting.iter().map(|w| w.chat.no).chain(d.running.iter().map(|r| r.chat.no)).collect::<Vec<_>>();
        assert_eq!(d.clone().fault(), open);
        for chat in open {
            let mut after = st.clone();
            assert!(after.desk.leave(chat));
            todo.push(after);
        }
        for (i, ticket) in st.tickets.iter().enumerate() {
            for rank in 0..2 {
                if ticket.left & (1 << rank) == 0 {
                    continue;
                }
                let mut after = st.clone();
                after.desk.copied(ticket.order.piece, CardNo(rank));
                after.tickets[i].left &= !(1 << rank);
                if after.tickets[i].left == 0 {
                    after.tickets.remove(i);
                }
                todo.push(after);
            }
        }
        if let Some(f) = d.flight.first() {
            let mut after = st.clone();
            after.desk.done(f.piece, answers(d));
            after.writes.clear();
            use super::super::page_walk::work;
            if let Some((&oldest, &prior)) = work(d).first_key_value() {
                let left = work(&after.desk).get(&oldest).copied().unwrap_or(0);
                if d.running.iter().any(|r| r.chat.no == oldest && r.last == f.piece) {
                    assert!(left < prior);
                } else {
                    assert_eq!(left, prior);
                }
            }
            todo.push(after);
        }
        match command {
            Some(Command::LoadPages(order)) => {
                seen.loads += 1;
                copy(&st, after, false, order, &mut todo, seen);
            }
            Some(Command::SavePages(order)) => copy(&st, after, true, order, &mut todo, seen),
            Some(Command::Pass(order)) => {
                assert!(d.flight.is_empty(), "two passes at once");
                let one = |chat, from, rows, pages: &Tables| super::super::page_walk::tables(d, &after.desk, chat, from, rows, pages);
                match &order {
                    Order::Read { chunks, .. } => {
                        for c in chunks {
                            let Chunk::Read(p) = c else { panic!("not mixed") };
                            one(p.chat, p.from, p.rows, &p.pages);
                            seen.newcomers += usize::from(p.start.is_some() && !st.tickets.is_empty() && !d.running.is_empty());
                        }
                        seen.held += usize::from(writer && after.desk.running.iter().all(|r| !r.writes() || r.can_write()) && !after.desk.reader_was_last);
                    }
                    Order::Write { rounds, .. } => {
                        rounds.iter().for_each(|r| one(r.chat, r.from, r.rows, &r.pages));
                        seen.writers += usize::from(!st.tickets.is_empty());
                    }
                    _ => panic!("single stage"),
                }
                after.writes = writes(&after.desk, &order);
                todo.push(after);
            }
            None if st.tickets.is_empty() && d.flight.is_empty() => {
                assert!(after.desk.is_idle(), "no progress possible");
                seen.ends += usize::from(st.next == cast.len());
            }
            None => seen.held += usize::from(writer),
        }
        seen.edges += todo.len() - before;
    }
}

fn copy(before: &State, mut after: State, save: bool, order: Transfer, todo: &mut Vec<State>, seen: &mut Seen) {
    let d = &before.desk;
    seen.beside[usize::from(save)] += usize::from(!d.flight.is_empty());
    seen.amid[usize::from(save)] += usize::from(d.running.iter().any(|r| r.reads() && !r.is_new()));
    after.tickets.push(Ticket { save, order, left: 3 });
    todo.push(after);
}

fn plan(common: u32, windows: u32, slots: u8) -> Batching {
    Batching {
        company: vec![],
        common,
        window: Window::Paged { pages: windows, rows: Rows(16) },
        drafts: vec![Rows(0); slots.into()],
        read: vec![Pass::new(16, 1000)],
        write: vec![Pass::new(slots.into(), 50)],
        max_wait: Time(1100),
        mixed: false,
    }
}

fn stored(plan: Batching, slots: u8, ahead: Rows, host: [u32; 2]) -> Desk<Batching> {
    Desk::new(plan, Settings { slots, longest: Pos(64), company_us: 0 }.with_ahead(ahead)).with_store(StorePlan {
        cards: 2,
        common: HostPool { pages: host[0], copy: Time(10) },
        window: HostPool { pages: host[1], copy: Time(30) },
        setup: Time(5),
    })
}

#[test]
fn a_shared_tail_is_read_only_and_a_fork_writes_from_row_zero() {
    let mut d = Desk::new(plan(4, 4, 1), Settings { slots: 1, longest: Pos(64), company_us: 0 });
    for (len, from) in [(15, 0), (15, 14), (16, 15)] {
        arrive(&mut d, (1, len, 1, false));
        let order = d.next(Time(0)).unwrap();
        let Order::Read { chunks, .. } = &order else { panic!() };
        let [Chunk::Read(p)] = chunks.as_slice() else { panic!() };
        assert_eq!(p.from, Pos(from));
        let touched = writes(&d, &order);
        if from == 14 {
            assert_eq!(p.pages.common.read_only, Pos(15));
            assert!(touched.is_empty(), "read-only prefix counted as a write: {touched:?}");
        } else {
            for (pool, pages) in [(COMMON, &p.pages.common), (WINDOW, &p.pages.window)] {
                if len == 16 {
                    let (source, rows) = pages.fork.unwrap();
                    assert_eq!(rows, Rows(15));
                    assert_ne!(source, pages.add[0]);
                }
                assert!(touched.contains(&(pool, pages.add[0], 0)));
            }
        }
        d.done(order.piece(), answers(&d));
    }
}

#[test]
fn every_transfer_event() {
    let mut seen = Seen::default();
    walk(stored(plan(4, 4, 1), 1, Settings::DEFAULT_AHEAD, [7, 5]), &[(1, 47, 1, false), (100, 47, 1, false), (200, 15, 2, false), (1, 47, 1, false)], &mut seen);
    eprintln!("{seen:?}");
    assert!(seen.ends > 0 && seen.loads > 0 && seen.parallel > 0 && seen.opposite > 0 && seen.writers > 0);
}

/// A question is saved while its answer is still being written, and who asks it again gets it back, whatever becomes of the answer.
#[test]
fn every_transfer_event_of_a_question_and_its_answer() {
    let mut seen = Seen::default();
    let mut desk = stored(plan(4, 4, 1), 1, Settings::DEFAULT_AHEAD, [7, 6]);
    arrive(&mut desk, (1, 31, 18, false));
    // The two rounds with which the answer completes a page are still to come.
    let mut saves = 0;
    while desk.running.first().is_none_or(|r| r.done < Pos(46)) {
        while let Some(command) = desk.next_command(Time(0)) {
            if let Command::SavePages(order) = command {
                saves += 1;
                (0..2).for_each(|card| desk.copied(order.piece, CardNo(card)));
            }
        }
        let said = answers(&desk);
        desk.done(desk.flight[0].piece, said);
    }
    assert_eq!(saves, 1, "the question alone");
    walk(desk, &[(100, 47, 1, false), (1, 31, 1, false)], &mut seen);
    eprintln!("{seen:?}");
    assert!(seen.ends > 0 && seen.loads > 0 && seen.beside[1] > 0);
}

/// A text lies on the host and nowhere else, and others are here when it comes back.
#[test]
fn every_transfer_event_beside_others() {
    let mut seen = Seen::default();
    for (common, windows, ahead, cast) in [
        (8, 9, Settings::DEFAULT_AHEAD, &[(100, 33, 1, false), (300, 5, 1, false), (1, 33, 1, false)][..]),
        // Somebody writes several rounds meanwhile, and there is room for both.
        (8, 9, Settings::DEFAULT_AHEAD, &[(300, 5, 4, false), (1, 33, 1, false)][..]),
        // The question of somebody who writes is saved meanwhile.
        (8, 9, Settings::DEFAULT_AHEAD, &[(300, 17, 3, false), (1, 33, 1, false)][..]),
        // The copy takes the page into which the writer grows.
        (3, 9, Rows(0), &[(300, 15, 4, false), (1, 33, 1, false)][..]),
        // Somebody reads the very text from its beginning.
        (8, 9, Settings::DEFAULT_AHEAD, &[(1, 33, 1, true), (1, 33, 1, false)][..]),
    ] {
        let desk = || stored(plan(common, windows, 2), 2, ahead, [7, 5]);
        let mut old = desk();
        arrive(&mut old, (1, 33, 1, false));
        let kept = loop {
            match old.next_command(Time(0)).expect("it is read, and then kept") {
                Command::Pass(order) => {
                    let said = answers(&old);
                    old.done(order.piece(), said);
                }
                Command::SavePages(order) => break order,
                Command::LoadPages(_) => panic!("nothing is there yet"),
            }
        };
        (0..2).for_each(|card| old.copied(kept.piece, CardNo(card)));
        walk(desk().restore(&old.checkpoint().unwrap()).unwrap(), cast, &mut seen);
        eprintln!("{seen:?}");
    }
    assert!(seen.ends > 0 && seen.loads > 0 && seen.parallel > 0 && seen.opposite > 0 && seen.writers > 0);
    assert!(seen.beside.into_iter().chain(seen.amid).all(|n| n > 0) && seen.newcomers > 0 && seen.held > 0 && seen.vain > 0);
}
