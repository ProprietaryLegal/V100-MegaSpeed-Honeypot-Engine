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

#[test]
fn every_transfer_event() {
    let model = Batching {
        company: vec![],
        common: 4,
        window: Window::Paged { pages: 4, rows: Rows(16) },
        drafts: vec![Rows(0)],
        read: vec![Pass::new(16, 1000)],
        write: vec![Pass::new(1, 50)],
        max_wait: Time(1100),
        mixed: false,
    };
    let desk = Desk::new(model, Settings { slots: 1, longest: Pos(64), company_us: 0 }).with_store(StorePlan {
        cards: 2,
        common: HostPool { pages: 7, copy: Time(10) },
        window: HostPool { pages: 5, copy: Time(30) },
        setup: Time(5),
    });
    let cast = [(1, 47, 1), (100, 47, 1), (200, 15, 2), (1, 47, 1)];
    let mut todo = vec![State { desk, next: 0, tickets: vec![] }];
    let mut seen = HashSet::new();
    let (mut edges, mut ends, mut parallel, mut opposite, mut loads) = (0, 0, 0, 0, 0);
    let mut writers = 0;
    while let Some(st) = todo.pop() {
        let d = &st.desk;
        let mut h = crate::walk::Wide(1);
        (st.next, &st.tickets, &d.waiting, &d.running, &d.slots, &d.flight, d.given, &d.books).hash(&mut h);
        if !seen.insert(h.0) {
            continue;
        }
        check(&st);
        opposite += usize::from(st.tickets.len() == 2);
        parallel += usize::from(!st.tickets.is_empty() && !d.flight.is_empty());
        let before = todo.len();
        if let Some(&(first, n, most)) = cast.get(st.next) {
            let mut after = st.clone();
            after.next += 1;
            let question =
                Question { more: None, prompt: (first..first + n).map(Word).collect(), most: Rows(most), draw: Draw::Greedy, ends: Default::default() };
            after.desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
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
            let answers = f.answers.iter().map(|_| Said { logs: None, words: vec![Word(0)], drafts: Drafts::default() }).collect();
            after.desk.done(f.piece, answers);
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
        let mut after = st.clone();
        match after.desk.next_command(Time(0)) {
            Some(cmd) => {
                let save = matches!(cmd, Command::SavePages(_));
                match cmd {
                    Command::LoadPages(order) | Command::SavePages(order) => {
                        loads += usize::from(!save);
                        after.tickets.push(Ticket { save, order, left: 3 });
                    }
                    Command::Pass(Order::Read { chunks, .. }) => {
                        let [Chunk::Read(p)] = &chunks[..] else { panic!() };
                        super::super::page_walk::tables(d, &after.desk, p.chat, p.from, p.rows, &p.pages);
                    }
                    Command::Pass(Order::Write { rounds, .. }) => {
                        let [r] = &rounds[..] else { panic!() };
                        super::super::page_walk::tables(d, &after.desk, r.chat, r.from, r.rows, &r.pages);
                        writers += usize::from(!st.tickets.is_empty());
                    }
                    _ => panic!("single stage"),
                }
                todo.push(after);
            }
            None if st.tickets.is_empty() && d.flight.is_empty() => {
                assert!(after.desk.is_idle(), "no progress possible");
                ends += usize::from(st.next == cast.len());
            }
            None => {}
        }
        edges += todo.len() - before;
    }
    eprintln!("{} states, {edges} edges, {ends} ends, {loads} loads, {parallel} pass overlaps, {opposite} opposite overlaps", seen.len());
    eprintln!("{writers} writes issued during a save");
    assert!(ends > 0 && loads > 0 && parallel > 0 && opposite > 0 && writers > 0);
}
