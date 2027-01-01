// SPDX-License-Identifier: Apache-2.0
//! Replays the orders of a real desk on paper, one chat writing beside one that reads, and finds every place that a step takes in and a step of the other chat wrote last.
use crate::{Policy, share::Share};
use desk::{Ask, Command, Desk, Draw, Drafts, Order, Pos, Question, Rows, Said, Time, Word};
use doors::{On, Spot, Use};
use model::{Family, Part, Step, Wishes};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Writer {
    pub chat: u32,
    pub piece: u64,
    pub door: &'static str,
    pub field: &'static str,
    pub rows: u32,
}

/// Of one card's memory: who wrote each byte last.
#[derive(Default)]
pub(crate) struct Who(BTreeMap<u64, (u64, Writer)>);

impl Who {
    pub(crate) fn write(&mut self, at: u64, end: u64, by: Writer) {
        let cut: Vec<_> = self.0.range(..end).rev().take_while(|(_, (e, _))| *e > at).map(|(&a, &(e, w))| (a, e, w)).collect();
        for (a, e, w) in cut {
            self.0.remove(&a);
            if a < at { self.0.insert(a, (at, w)); }
            if e > end { self.0.insert(end, (e, w)); }
        }
        self.0.insert(at, (end, by));
    }
    pub(crate) fn read(&self, at: u64, end: u64) -> impl Iterator<Item = (u64, u64, Writer)> {
        self.0.range(..end).rev().take_while(move |(_, (e, _))| *e > at).map(move |(&a, &(e, w))| (a.max(at), e.min(end), w))
    }
}

/// Whoever shows a picture, the tower looks at it for all: its steps are no chat's.
const TOWER: u32 = 1 << 20;

fn chat_of(order: &Order, board: usize, boards: usize) -> Option<(u32, u32)> {
    match order {
        Order::See { picture, .. } => (board == 0).then_some((TOWER, picture.picture.cells() as u32)),
        Order::Write { rounds, .. } => Some((rounds[0].chat.0 as u32, rounds[0].rows.0)),
        Order::Read { chunks, .. } => Some((chunks[0].chat().0 as u32, chunks[0].rows().0)),
        Order::Guess { chat, .. } => (board + 1 == boards).then_some((chat.0 as u32, 5)),
        // The last board answers for the first one's chunks beside its own.
        Order::Part { work, .. } if work.len() == 5 => {
            let mut chats = work[..3].iter().filter(|_| board != 1).chain([&work[board + 2]]).flatten().filter(|w| w.first < w.end).map(|w| (w.chunk.chat.0 as u32, w.chunk.rows.0));
            let one = chats.next();
            assert!(chats.all(|other| Some(other) == one), "two chats on one board in one order");
            one
        }
        Order::Part { work, .. } if work.len() == 4 => {
            let mut chats = work[..3].iter().chain(if board == 1 { Some(&work[3]) } else { None }).flatten().filter(|w| w.first < w.end).map(|w| (w.chunk.chat.0 as u32, w.chunk.rows.0));
            let one = chats.next();
            assert!(chats.all(|other| Some(other) == one), "two chats on one board in one order");
            one
        }
        Order::Part { work, .. } => work[board].as_ref().map(|w| (w.chunk.chat.0 as u32, w.chunk.rows.0)),
    }
}

pub(crate) fn touches(step: &Step) -> (&'static str, Vec<(Use, &'static str, Spot)>) {
    match step {
        Step::Run(launch) => {
            let mut all = launch.touches();
            // The board calibrates words 20..32 once at startup. Requests
            // use the flags before them and the routes from Picks onward
            // (kernels/experts/host.cuh). Track both sides of that gap.
            use doors::Launch;
            if matches!(launch, Launch::ExpertsHostPost(_) | Launch::ExpertsHostSum(_)
                | Launch::ExpertsHostSix(_) | Launch::LinksHostSettle(_) | Launch::LinksHostSettleTap(_) | Launch::ExpertsSweepSend(_))
                && let Some(i) = all.iter().position(|(_, field, _)| matches!(*field, "mail" | "reply"))
            {
                let (how, field, mail) = all[i];
                all[i].2 = mail.part(0, 20 * 4);
                all.push((how, field, mail.from(32 * 4)));
            }
            // Frame::field reads this rank's byte quarter. The receiver
            // writes it and gathers the other three. Neither side touches
            // the unused end of the ordinary pass buffer.
            if let Some((rows, rank, send)) = match launch {
                doors::Launch::LinksStage(d) => Some((d.rows, d.rank, d.send)),
                doors::Launch::LinksStageEight(d) => Some((d.rows, d.rank, d.send)),
                _ => None,
            } {
                for (how, field, spot) in &mut all {
                    let stripe = rows as u64 * match *field {
                        "wide" => 20480,
                        "pre" => 4,
                        _ => continue,
                    };
                    (*how, *spot) = match send {
                        1 => (Use::In, spot.part(rank as u64 * stripe, stripe)),
                        0 => (Use::Out, spot.part(0, 4 * stripe)),
                        _ => panic!("invalid stage direction"),
                    };
                }
            }
            if let doors::Launch::ExpertsBankChoose(d) = launch && d.first == d.routed {
                all.retain(|(_, field, _)| *field != "ids");
            }
            (launch.name(), all)
        }
        Step::Copy { to, from } => ("copy", vec![(Use::In, "from", *from), (Use::Out, "to", *to)]),
    }
}

/// As `touches`, with the experts in the places that only they have. The pool's span goes over the arrays of prompts, too: what lies there between two prompts comes by the
/// host's copies, and keeper/tests.rs follows those.
pub(super) fn touches_on(part: &Share, step: &Step) -> (&'static str, Vec<(Use, &'static str, Spot)>) {
    let (door, mut all) = touches(step);
    if let Some([whole, own]) = part.m.pool.map(crate::places::Pool::records) {
        all.iter_mut().filter(|(_, _, spot)| *spot == whole).for_each(|(_, _, spot)| *spot = own);
    }
    (door, all)
}

/// On two boards, a group handing off to board 1 (`Turn::Send` or `Turn::First { send: Some(..) }`)
/// runs its send steps on board 0 ahead of `work[0]`'s own chat. Returns `(older_chat_and_rows,
/// per_rank_send_steps, aligned_send_steps)` so `strangers()` attributes each rank's exact handoff
/// prefix to `work[1]` after `abreast` alignment (including when `rows % 4 != 0` adds extra
/// `stage_edges` copies on ranks 1..=2).
fn handoff_prefix(parts: &[Share], board: usize, order: &Order) -> Option<((u32, u32), [usize; 4], usize)> {
    if board != 0 {
        return None;
    }
    let Order::Part { work, .. } = order else {
        return None;
    };
    let [_, Some(w1)] = &work[..] else {
        return None;
    };
    let older = (w1.chunk.chat.0 as u32, w1.chunk.rows.0);
    let turn0 = crate::read::sweep::Turn::of(&parts[0].m, order);
    let (g, trim) = match turn0 {
        crate::read::sweep::Turn::Send(g) => (g, 0usize),
        crate::read::sweep::Turn::First { send: Some(g), .. } => (g, 1usize),
        _ => return None,
    };
    let all_ranks_send: Vec<Vec<Step>> = (0..4)
        .map(|r| {
            let mut tmp = vec![];
            crate::read::sweep::Turn::Send(g).steps(&parts[r], crate::read::Traffic::Cards, &mut tmp);
            tmp
        })
        .collect();
    let per_rank = [
        all_ranks_send[0].len() - trim,
        all_ranks_send[1].len() - trim,
        all_ranks_send[2].len() - trim,
        all_ranks_send[3].len() - trim,
    ];
    let aligned = abreast(all_ranks_send)[0].len() - trim;
    Some((older, per_rank, aligned))
}

/// Who takes in what of whom, how often, and of the first time the piece, the place and how much. What a step both reads and writes (boxes, mails, counters) is not
/// among it: those have flags or numbers of their own. But the streams are, which many steps go on writing where they read them. `asks`: the chats whose steps are looked at.
pub(crate) fn strangers(parts: &[Share], orders: &[Order], asks: impl Fn(u32) -> bool) -> BTreeMap<(usize, String, String), (u64, String)> {
    let mut cards: BTreeMap<(usize, bool), Who> = BTreeMap::new();
    let mut found: BTreeMap<(usize, String, String), (u64, String)> = BTreeMap::new();
    for order in orders {
        for board in 0..parts.len() / 4 {
            let Some((chat, rows)) = chat_of(order, board, parts.len() / 4) else { continue };
            // The four ranks of a board meet after every exchange: their steps go side by side.
            let ranks = 4 * board..4 * board + 4;
            // Every letter begins with the numbers of its own order.
            if let Order::Write { rounds, .. } = order && rounds.len() >= 2 {
                for rank in ranks.clone() {
                    for (c, r) in rounds.iter().enumerate() {
                        let head = parts[rank].m.chat_head(c);
                        cards.entry((rank, true)).or_default().write(head.at, head.end(), Writer { chat: r.chat.0 as u32, piece: order.piece().0, door: "letter", field: "head", rows: r.rows.0 });
                    }
                }
            } else {
                for rank in ranks.clone() {
                    let head = parts[rank].m.head;
                    cards.entry((rank, true)).or_default().write(head.at, head.end(), Writer { chat, piece: order.piece().0, door: "letter", field: "head", rows });
                    if let Order::Write { rounds, .. } = order && rounds.len() == 1 && rounds[0].rows.0 > 6 {
                        for c in 1..=2 {
                            let h = parts[rank].m.chat_head(c);
                            cards.entry((rank, true)).or_default().write(h.at, h.end(), Writer { chat, piece: order.piece().0, door: "letter", field: "head", rows });
                        }
                    }
                }
            }
            let steps: Vec<Vec<Step>> = ranks.clone().map(|r| parts[r].steps(&parts[r].shape(order))).collect();
            let handoff = handoff_prefix(parts, board, order);
            let mut seen = [0usize; 4];
            // Between two meetings one rank may have more to do than another: up to a meeting the shorter list waits.
            let steps = abreast(steps);
            for n in 0..steps[0].len() {
                let now: Vec<_> = ranks
                    .clone()
                    .enumerate()
                    .zip(&steps)
                    .filter_map(|((local, rank), s)| {
                        let step = s[n].as_ref()?;
                        let idx = seen[local];
                        seen[local] += 1;
                        let (step_chat, step_rows) = match handoff {
                            Some((older, per_rank, _)) if idx < per_rank[local] => older,
                            _ => (chat, rows),
                        };
                        Some((rank, step_chat, step_rows, touches_on(&parts[rank], step)))
                    })
                    .collect();
                let place = |rank: usize, s: &Spot| match s.on {
                    On::Here => (rank, true),
                    On::Peer(p) => (p as usize, true),
                    On::Host => (rank, false),
                };
                let owner_of = |rank: usize, s: &Spot, fallback: u32| -> u32 {
                    if let Order::Write { rounds, .. } = order && rounds.len() >= 2 {
                        let m = &parts[rank].m;
                        for (c, r) in rounds.iter().enumerate() {
                            let head = m.chat_head(c);
                            if s.on == head.on && s.at >= head.at && s.end() <= head.end() {
                                return r.chat.0 as u32;
                            }
                            let slot = &m.slots[r.slot.0 as usize];
                            let in_slot = slot.rings.values().chain(slot.cache.values()).chain(slot.tails.values()).chain([&slot.history, &slot.saved])
                                .any(|spot| s.on == spot.on && s.at >= spot.at && s.end() <= spot.end());
                            if in_slot {
                                return r.chat.0 as u32;
                            }
                        }
                    }
                    fallback
                };
                for &(rank, step_chat, step_rows, (door, ref all)) in &now {
                    for (how, field, s) in all {
                        let takes = matches!(how, Use::In) || matches!(how, Use::InOut) && *field == "wide";
                        let reader_chat = owner_of(rank, s, step_chat);
                        if takes && s.bytes > 0 && asks(reader_chat)
                            && let Some(who) = cards.get(&place(rank, s))
                        {
                            for (a, e, w) in who.read(s.at, s.end()) {
                                if w.chat != reader_chat && w.piece != order.piece().0 {
                                    let key = (board, format!("{door}.{field}"), format!("{}.{}", w.door, w.field));
                                    let one = found.entry(key).or_insert_with(|| (0, format!("piece {} rank {rank} step {n}, {step_rows} rows, chat {reader_chat}: bytes {}..{} of {} at {:?} {}, of piece {} with {} rows, chat {}",
                                        order.piece().0, a - s.at, e - s.at, s.bytes, s.on, s.at, w.piece, w.rows, w.chat)));
                                    one.0 += 1;
                                }
                            }
                        }
                    }
                }
                for (rank, step_chat, step_rows, (door, all)) in now {
                    for (how, field, s) in all {
                        // Of a round's step between the boards the boxes hold only what the four ranks of a board tell each other.
                        if !matches!(how, Use::In) && s.bytes > 0 && !(matches!(door, "links_stage" | "links_stage_eight") && field.starts_with("box")) {
                            let writer_chat = owner_of(rank, &s, step_chat);
                            cards.entry(place(rank, &s)).or_default().write(s.at, s.end(), Writer { chat: writer_chat, piece: order.piece().0, door, field, rows: step_rows });
                        }
                    }
                }
            }
        }
    }
    found
}

/// The ranks' lists at one length, with gaps before a meeting that a rank reaches with fewer steps.
fn abreast(lists: Vec<Vec<Step>>) -> Vec<Vec<Option<Step>>> {
    let meets = |step: &Step| matches!(step, Step::Run(doors::Launch::AttentionLatentPromptMeet(_)));
    let mut parts: Vec<Vec<Vec<Step>>> = lists.iter().map(|list| list.split_inclusive(meets).map(<[Step]>::to_vec).collect()).collect();
    let count = parts[0].iter().filter(|part| part.last().is_some_and(meets)).count();
    assert!(parts.iter().all(|one| one.iter().filter(|part| part.last().is_some_and(meets)).count() == count), "ranks of a board meet a different number of times");
    let sections = parts.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = vec![vec![]; lists.len()];
    for k in 0..sections {
        let longest = parts.iter().map(|one| one.get(k).map_or(0, Vec::len)).max().unwrap();
        for (to, one) in out.iter_mut().zip(&mut parts) {
            let mut section: Vec<Option<Step>> = one.get_mut(k).map_or_else(Vec::new, |part| std::mem::take(part).into_iter().map(Some).collect());
            let meeting = if section.last().and_then(Option::as_ref).is_some_and(meets) { section.pop() } else { None };
            section.resize(longest - usize::from(meeting.is_some()), None);
            to.extend(section.into_iter().chain(meeting));
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hand {
    Put { to: usize, packet: (u64, i32, u64) },
    Take { from: usize, packet: (u64, i32, u64) },
    Meet,
}

// Many schedules use exactly the same steps. Only the steps are shared, never a packet or a wait.
type Plans = std::collections::HashMap<(usize, crate::Shape), VecDeque<Hand>>;

/// The threads of the cards hand packets on in the order of their steps. Whoever takes one waits until its partner has it in line; whoever fills a place again waits
/// until the partner has taken what lies there; at the receipts of a pass everybody waits for everybody (card::Crossings). The desk gives an order out only when it
/// knows the answers of those before it. So every order has to be carried out with nothing that any thread does in a later one: else all of them stand still.
fn carried_out(parts: &[Share], orders: &[Order], plans: &mut Plans) -> usize {
    use doors::Launch::*;
    // A writer can overtake a parked prompt. The two FIFOs still compete
    // for physical addresses in the same set of occupied places.
    let mut offers = BTreeMap::<(usize, usize, bool), VecDeque<(u64, i32, u64)>>::new();
    let mut full = std::collections::BTreeSet::new();
    let mut packets = 0;
    // What the last board guesses on it tells the host itself.
    for order in orders.iter().filter(|o| !matches!(o, Order::Guess { .. })) {
        let writing = matches!(order, Order::Write { .. });
        let mut todo: Vec<VecDeque<Hand>> = parts.iter().enumerate().map(|(rank, part)| {
            let shape = part.shape(order);
            let plan = plans.entry((rank, shape)).or_insert_with_key(|(_, shape)| {
                let mut met = false;
                part.steps(shape).iter().filter_map(|step| {
                    let hand = |send: bool, peer: i32, packet| if send { Hand::Put { to: peer as usize, packet } } else { Hand::Take { from: peer as usize, packet } };
                    match step {
                        Step::Run(LinksShuttle(d)) => Some(hand(d.send, d.peer, (d.rail.at, d.tag, u64::from(d.length as u32)))),
                        Step::Run(LinksStage(d)) => {
                            let width = 20484 * u64::from(d.wide.is_some()) + 89 * u64::from(d.mirror.is_some()) + 2048 * u64::from(d.blocks.is_some()) + 512 * u64::from(d.chosen.is_some());
                            Some(hand(d.send == 1, d.peer, (d.rail.at, -1, d.rows as u64 * width)))
                        }
                        Step::Run(LinksStageEight(d)) => {
                            let width = 20484 + 89 * u64::from(d.mirror0.is_some()) + 2048 * u64::from(d.blocks.is_some()) + 512 * u64::from(d.chosen.is_some());
                            Some(hand(d.send == 1, d.peer, (d.rail.at, -1, d.rows as u64 * width)))
                        }
                        Step::Run(LinksReceipt(_) | LinksReceiptMulti(_)) if !std::mem::replace(&mut met, true) => Some(Hand::Meet),
                        _ => None,
                    }
                }).collect()
            });
            plan.clone()
        }).collect();
        let mut met = vec![false; parts.len()];
        loop {
            let mut moved = false;
            for me in 0..parts.len() {
                while let Some(&hand) = todo[me].front() {
                    match hand {
                        Hand::Put { to, packet } => {
                            if !full.insert((me, packet.0)) { break; }
                            offers.entry((me, to, writing)).or_default().push_back(packet);
                            packets += 1;
                        }
                        Hand::Take { from, packet } => {
                            let Some(offer) = offers.get_mut(&(from, me, writing)).and_then(VecDeque::pop_front) else { break };
                            assert_eq!(offer, packet, "piece {}: card {me} takes from card {from} what it did not send", order.piece().0);
                            assert!(full.remove(&(from, packet.0)));
                        }
                        Hand::Meet => {
                            moved |= !std::mem::replace(&mut met[me], true);
                            if !met.iter().all(|&here| here) { break; }
                        }
                    }
                    todo[me].pop_front();
                    moved = true;
                }
            }
            if !moved { break; }
        }
        let stuck: Vec<_> = todo.iter().enumerate().filter_map(|(me, left)| left.front().map(|hand| (me, hand))).collect();
        assert!(stuck.is_empty(), "piece {} is never carried out, cards wait for what comes in a later one: {stuck:?}", order.piece().0);
        let receipt = !order.answers().is_empty();
        assert!(met.iter().all(|&m| m == receipt));
        if writing {
            assert!(offers.iter().all(|(&(_, _, writer), queue)| !writer || queue.is_empty()));
        }
        if matches!(order, Order::Read { .. }) {
            assert!(full.is_empty(), "through waits for a later order at {:?}: {full:?}", order.piece());
        }
    }
    assert!(full.is_empty(), "packets that nobody takes: {full:?}");
    packets
}

pub(crate) fn packets(parts: &[Share], orders: &[Order]) -> usize {
    carried_out(parts, orders, &mut Plans::new())
}

pub(crate) fn answer(order: &Order, turn: &mut u32) -> Vec<Said> {
    let mut one = |rows: &[Word]| {
        *turn += 1;
        let fresh = |n: u32| Word(1000 + (*turn * 7919 + n * 104_729) % 100_000);
        let kept = 1 + *turn as usize % rows.len();
        let mut words: Vec<Word> = rows[1..kept].to_vec();
        words.push(fresh(0));
        Said { words, drafts: Drafts { words: (1..=5.min(1 + *turn % 6)).map(fresh).collect(), ..Drafts::default() }, logs: None }
    };
    match order {
        Order::Write { rounds, .. } => rounds.iter().map(|r| one(&r.words)).collect(),
        Order::Guess { .. } => {
            let words = one(&[Word(2581); 5]).drafts.words;
            vec![Said { words: vec![], drafts: Drafts { chances: vec![desk::Chance::SURE; words.len()], words, parents: vec![] }, logs: None }]
        }
        _ => order.answers().iter().map(|_| one(&[Word(2581)])).collect(),
    }
}

#[derive(Clone, Copy, Debug)]
enum Exit {
    Readers(usize),
    Replace(usize),
    Writer,
    Reader,
    Both,
}

/// The desk may have issued several parts when a chat leaves. Keep every
/// issued order and let the ordinary desk drain it, just as on shutdown.
fn schedule(settings: desk::Settings, rows: usize, exit: Exit, cut: usize) -> Vec<Order> {
    let mut desk = Desk::new(Policy::new(12).unwrap(), settings);
    let ask = |n, most| Ask {
        question: Question {
            prompt: [Word(2581), Word(270), Word(9637)].into_iter().cycle().take(n).collect(),
            most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None,
        },
        alone: false, every_row: false,
    };
    let mut turn = 0;
    let mut writers = Vec::new();
    let count = if let Exit::Readers(n) = exit { n } else {
        let n = if let Exit::Replace(n) = exit { n } else { 1 };
        for _ in 0..n { writers.push(desk.arrive(ask(3, 20_000), Time(0)).unwrap()); }
        let mut started = std::collections::BTreeSet::new();
        while started.len() < n {
            let Some(Command::Pass(first)) = desk.next_pipeline(Time(0)) else { panic!("no first word") };
            for got in desk.done(first.piece(), answer(&first, &mut turn)) { started.insert(got.chat); }
        }
        1
    };
    let mut readers: Vec<_> = (0..count).map(|_| desk.arrive(ask(rows, 64), Time(1)).unwrap()).collect();
    let (mut orders, mut flight, mut parts, mut finished) = (vec![], VecDeque::new(), 0, 0);
    loop {
        while let Some(Command::Pass(order)) = desk.next_pipeline(Time(2)) {
            if matches!(order, Order::Part { .. }) {
                parts += 1;
                if parts == cut {
                    if matches!(exit, Exit::Writer | Exit::Both) { assert!(desk.leave(writers.pop().unwrap())); }
                    if matches!(exit, Exit::Reader | Exit::Both) { assert!(desk.leave(readers[0])); }
                    if matches!(exit, Exit::Replace(_)) {
                        assert!(desk.leave(readers[0]));
                        readers[0] = desk.arrive(ask(rows, 64), Time(2)).unwrap();
                    }
                }
            }
            orders.push(order.clone());
            flight.push_back(order);
        }
        let Some(order) = flight.pop_front() else { break };
        for got in desk.done(order.piece(), answer(&order, &mut turn)) {
            if readers.contains(&got.chat) {
                finished += 1;
                assert!(desk.leave(got.chat));
            }
        }
        let alone = matches!(&order, Order::Write { rounds, .. } if !rounds[0].beside_prompt);
        if finished == count || parts >= cut && matches!(exit, Exit::Reader) && alone {
            for chat in writers.drain(..) { assert!(desk.leave(chat)); }
        }
    }
    assert!(desk.is_idle() && parts >= cut, "{rows} rows, {exit:?}, split {cut}");
    assert_eq!(finished, count - usize::from(cut > 0 && matches!(exit, Exit::Reader | Exit::Both)));
    orders
}

#[test]
fn every_shared_tail_drains() {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
    let fit = family.fit(32 << 30, &Wishes { longest: Some(Pos(270_336)), chats: Some(8), ..Wishes::default() }).unwrap();
    let mut plans = Plans::new();
    let mut check = |rows, exit, cut| {
        let orders = schedule(fit.settings, rows, exit, cut);
        if let Exit::Replace(writers) = exit && cut == 0 {
            let mut turns = orders.iter().enumerate().filter(|(_, o)| desk::Overlap::of(o).is_some()).map(|(n, _)| n);
            let first = turns.next().unwrap();
            let second = turns.next().unwrap();
            assert!(orders[first + 1..second].iter().all(|o| matches!(o, Order::Write { .. })));
            let served: usize = orders[first + 1..second].iter().map(|o| o.answers().len()).sum();
            assert_eq!(served, writers);
        }
        let mut pipeline = runner::pipeline::Pipeline::new(3).unwrap();
        for order in &orders {
            match order {
                Order::Part { work, .. } => {
                    pipeline.advance(work).unwrap();
                    // A long turn must meet before any subsequent writing graph.
                    if let Some(step) = desk::Overlap::of(order) && step.turns().count() > 1 {
                        assert!(!order.is_short());
                    }
                }
                Order::Read { .. } => assert!(pipeline.empty() && !order.is_short()),
                Order::Write { .. } | Order::Guess { .. } | Order::See { .. } => (),
            }
        }
        assert!(pipeline.empty());
        assert!(carried_out(&fit.parts, &orders, &mut plans) > 0);
        orders.iter().filter(|o| matches!(o, Order::Part { .. })).count()
    };
    for rows in [32768, 120000, 128000, 131072, 262144] {
        for readers in 1..=3 { check(rows, Exit::Readers(readers), 0); }
    }
    let parts = check(32768, Exit::Writer, 0);
    assert!(parts > 7 * 16);
    for cut in 1..=parts {
        for exit in [Exit::Writer, Exit::Reader, Exit::Both] { check(32768, exit, cut); }
    }
    // Replace the reader after every issued part, including while Y and P
    // drain. Its successor gets the same text in a new allocation.
    for writers in 0..=4 {
        let exit = Exit::Replace(writers);
        let parts = check(32768, exit, 0);
        for cut in 1..=parts { check(32768, exit, cut); }
    }
    // All remainders, including 1..63 where the last full chunk lends a stripe.
    for extra in 0..4092 { check(7 * 4092 + 2560 + extra, Exit::Readers(1), 0); }
}

/// A stranger's bytes that a program takes in by right.
pub(crate) const KNOWN: &[(&str, &str)] = &[
    // The search of six rows reads six; what a shorter round has not got is thrown away.
    ("attention_latent_seek_mixed.blocks", "links_stage.blocks"),
    ("attention_latent_seek_mixed.blocks", "links_stage_eight.blocks"),
    ("attention_latent_seek_mixed.blocks", "attention_latent_short.blocks"),
    ("attention_latent_seek_mixed.blocks", "attention_eight_short.blocks"),
    // The door names all the rows of a pass. Its program takes the last 128, and the last 256 are what the ranks have shared.
    ("draft_spark_context.tap0", "copy.to"),
    ("draft_spark_context.tap1", "copy.to"),
    ("draft_spark_context.tap2", "copy.to"),
];

#[test]
fn a_writer_beside_a_long_read() {
    // Two whole chunks, and an end in every kind of piece.
    beside(12_800);
}

/// Seven whole chunks share board X, a piece at a time, while board P answers for it. A writer's round between the halves of the first layer's pieces and of the last one's must leave
/// everything that the second half needs.
#[test]
fn a_writer_between_the_pieces_of_a_shared_run() {
    let orders = beside(32_768);
    let single = orders.iter().filter(|o| desk::Overlap::of(o).is_some_and(|shared| shared.turns().count() == 1)).count();
    assert_eq!(single, 7 * 16);
}

/// Beside a writer the first board has a piece in hand and one round before the next: so little time is there for 26 MB of table rows. All of them but the first chunk's, which nobody
/// could foresee, are asked for a turn before: that is 17 pieces, at the beginning of a run 7 and then 12, and at its end 16. What was asked for since does not make them give up their
/// room.
#[test]
fn rows_of_a_shared_run_are_asked_for_a_turn_ahead() {
    let orders = beside(65_536);
    let mut asked = Vec::<(usize, crate::Wanted)>::new();
    let (mut pieces, mut needs, mut unforeseen) = (0, 0, 0);
    for run in orders.iter().filter_map(desk::Overlap::of) {
        for of in crate::share::needed(&run).into_iter().flatten() {
            needs += 1;
            match asked.iter().rposition(|(_, one)| *one == of) {
                None => unforeseen += 1,
                Some(n) => {
                    let least = [7, 12].get((of.from / of.rows).wrapping_sub(1)).filter(|_| of.table == crate::Table::BeforeOne).unwrap_or(&16);
                    assert!(pieces - asked[n].0 >= *least, "{of:?}: asked for only {} pieces before", pieces - asked[n].0);
                    assert!(asked.len() - n < crate::shelf::KEPT, "{} others were asked for since", asked.len() - n);
                }
            }
        }
        for of in crate::share::coming(&run) {
            if !asked.iter().any(|(_, one)| *one == of) {
                asked.push((pieces, of));
            }
        }
        pieces += run.turns().count();
    }
    // 65,536 words: fifteen full chunks with 3,072 words and more behind them, each needs both tables.
    assert_eq!((needs, unforeseen), (2 * 15, 1));
    // Nothing is gathered that no order takes.
    assert_eq!(asked.len(), needs - unforeseen);
}

/// A lone writer's rounds that were begun early on a wrong word, and what board P guessed on, are nobody's words. Here they get a chat of their own each: then the rounds behind them take
/// nothing in that they have left.
#[test]
fn a_round_begun_early_leaves_nothing_behind() {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
    let fit = family.fit(32 << 30, &Wishes { longest: Some(Pos(4096)), chats: Some(2), ..Wishes::default() }).unwrap();
    let mut desk = Desk::new(Policy::new(12).unwrap(), fit.settings);
    let prompt: Arc<[Word]> = (0..200).map(|i| Word(1000 + i * 31)).collect();
    let question = Question { prompt, most: Rows(3000), ends: [].into(), draw: Draw::Greedy, more: None };
    desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let (mut line, mut orders, mut turn) = (VecDeque::<Order>::new(), Vec::<Order>::new(), 0);
    while orders.len() < 400 {
        while let Some(Command::Pass(order)) = desk.next_pipeline(Time(0)) {
            orders.push(order.clone());
            line.push_back(order);
        }
        // Board P comes to a guess before the round behind it, and no other board has it.
        let at = line.iter().position(|o| matches!(o, Order::Guess { .. })).unwrap_or(0);
        let order = line.remove(at).expect("the desk stands still");
        desk.done(order.piece(), answer(&order, &mut turn));
    }
    // A round is wrong when a later one begins no further on.
    let (mut least, mut wrong, mut guessed) = (Pos(u32::MAX), 0, 0);
    for order in orders.iter_mut().rev() {
        match order {
            Order::Write { piece, rounds } if rounds[0].from >= least => {
                rounds[0].chat = desk::ChatNo(1000 + piece.0);
                wrong += 1;
            }
            Order::Write { rounds, .. } => least = rounds[0].from,
            Order::Guess { piece, chat, .. } => {
                *chat = desk::ChatNo(1000 + piece.0);
                guessed += 1;
            }
            _ => (),
        }
    }
    assert!(wrong > 20 && guessed >= wrong, "{wrong} wrong rounds and {guessed} guesses of {}", orders.len());
    let found = strangers(&fit.parts, &orders, |chat| chat < 1000);
    for ((board, takes, wrote), (times, first)) in &found {
        println!("board {} {takes} <- {wrote}  {times} times, first: {first}", ["X", "Y", "P"][*board]);
    }
    // The tails are kept by position, 256 of them, and a round looks at the one before its first row. A round begun early has no row before that.
    let tails = [
        ("attention_latent_reset.tails", "attention_latent_append.tails"),
        ("attention_latent_reset.tails", "attention_latent_compress_pair.tails"),
        ("attention_latent_compress_pair.tails", "attention_latent_append.tails"),
        ("attention_latent_compress_pair.tails", "attention_latent_compress_pair.tails"),
    ];
    let wrong: Vec<_> = found.keys().map(|(_, takes, wrote)| (takes.as_str(), wrote.as_str())).filter(|pair| !tails.contains(pair) && !KNOWN.contains(pair)).collect();
    assert!(wrong.is_empty(), "a round takes in what a wrong one has left: {wrong:?}");
}

/// Short questions are read in whole passes, right behind the rounds of those who write, and one behind the other. A pass over every length of prompt that has a cut of its own
/// must leave the rounds before and behind it alone, and they it. Nobody goes before the last one has come: in a slot that is given back lie the rows of whoever had it.
#[test]
fn short_questions_between_the_rounds_of_others() {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
    let fit = family.fit(32 << 30, &Wishes { longest: Some(Pos(8192)), chats: Some(8), ..Wishes::default() }).unwrap();
    let mut plans = Plans::new();
    for lengths in [[1024, 700, 3, 1, 6, 7, 64, 65], [1024, 1024, 300, 511, 512, 1023, 1026, 1343], [2047, 1984, 1344, 2, 128, 640, 1500, 2047]] {
        let mut desk = Desk::new(Policy::new(12).unwrap(), fit.settings);
        let mut questions = lengths.into_iter().enumerate();
        let mut come = |desk: &mut Desk<Policy>| {
            let Some((k, n)) = questions.next() else { return false };
            let prompt = (0..n).map(|i| Word(1000 + (i * 7919 + k as u32 * 31) % 100_000)).collect();
            let question = Question { prompt, most: Rows(6000), ends: [].into(), draw: Draw::Greedy, more: None };
            desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
            true
        };
        // Two come together, the others one by one while these write.
        assert!(come(&mut desk) && come(&mut desk));
        let (mut line, mut orders, mut turn, mut told, mut more) = (VecDeque::<Order>::new(), Vec::<Order>::new(), 0, 0, true);
        while more || !line.is_empty() {
            while more && let Some(Command::Pass(order)) = desk.next_pipeline(Time(0)) {
                orders.push(order.clone());
                line.push_back(order);
            }
            let Some(order) = line.pop_front() else { break };
            desk.done(order.piece(), answer(&order, &mut turn));
            told += 1;
            if told % 9 == 8 {
                more = come(&mut desk);
            }
        }
        let read: Vec<_> = orders.iter().map(|o| matches!(o, Order::Read { .. })).collect();
        let next_to = |pair: [bool; 2]| read.windows(2).filter(|two| *two == pair).count();
        assert!(next_to([false, true]) >= 6 && next_to([true, false]) >= 6, "{read:?}");
        assert!(orders.iter().all(|o| !matches!(o, Order::Part { .. })));
        assert!(carried_out(&fit.parts, &orders, &mut plans) > 0);
        let found = strangers(&fit.parts, &orders, |_| true);
        let wrong: Vec<_> = found.keys().filter(|(_, takes, wrote)| !KNOWN.contains(&(takes, wrote))).collect();
        assert!(wrong.is_empty(), "{lengths:?}: a chat's words would hang on another chat: {wrong:?}");
    }
}

/// One chat writes, a second one reads a long text with pictures of every size, and a third one asks about one of these and one of its own. The tower goes between the rounds of the first and
/// between the pieces of the second: neither takes in what it has left, but for the rows in the gallery, and it goes on where it stopped.
#[test]
fn pictures_between_the_rounds_and_the_chunks_of_others() {
    use crate::sight::tests::picture;
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap().planning_pictures();
    let fit = family.fit(32 << 30, &Wishes { longest: Some(Pos(65_536)), chats: Some(8), ..Wishes::default() }).unwrap();
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    // 994, 184, 444 and 604 rows: four parts, one, two and three. Then two more, so that the tower is wanted while each of the three places for chunks of a shared run is empty.
    let album = [picture(1, 31, 31), picture(2, 13, 13), picture(3, 17, 25), picture(4, 14, 42), picture(5, 13, 13), picture(6, 13, 13)];
    let ask = |words: u32, shown: &[(usize, usize)], most: u32| {
        let mut prompt: Vec<Word> = (0..words).map(|i| Word(1000 + (i * 7919 + words * 31) % 100_000)).collect();
        for &(n, at) in shown {
            prompt.splice(at..at + album[n].picture.cells(), album[n].words());
        }
        let more = desk::More::with_pictures(None, shown.iter().map(|&(n, _)| album[n].clone()).collect());
        Ask { question: Question { prompt: prompt.into(), most: Rows(most), ends: [].into(), draw: Draw::Greedy, more }, alone: false, every_row: false }
    };
    let mut now = Time(0);
    let (mut line, mut orders, mut turn) = (VecDeque::<Order>::new(), Vec::<Order>::new(), 0);
    let mut readers = std::collections::BTreeSet::new();
    desk.arrive(ask(1024, &[], 20_000), now).unwrap();
    while orders.len() < 40 || !readers.is_empty() {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            orders.push(order.clone());
            line.push_back(order);
        }
        let order = line.pop_front().expect("the desk stands still");
        now = Time(now.0 + if matches!(order, Order::Write { .. }) { 11_000 } else { 30_000 });
        for got in desk.done(order.piece(), answer(&order, &mut turn)) {
            if got.finish.is_some() { readers.remove(&got.chat); }
        }
        // Over the edge of two chunks, in a chunk of the shared run, and in the cuts of the end.
        if orders.len() > 20 && orders.len() < 40 && readers.is_empty() {
            readers.insert(desk.arrive(ask(36_000, &[(0, 3_600), (1, 9_000), (4, 13_000), (5, 17_000), (2, 34_000), (0, 34_600)], 300), now).unwrap());
            readers.insert(desk.arrive(ask(1_500, &[(2, 100), (3, 700)], 300), now).unwrap());
        }
    }
    let looks: Vec<_> = orders.windows(2).filter_map(|two| if let [Order::See { picture, .. }, next] = two { Some((picture.picture.cells(), matches!(next, Order::Write { .. }))) } else { None }).collect();
    let mut parts = BTreeMap::<usize, usize>::new();
    looks.iter().for_each(|(rows, _)| *parts.entry(*rows).or_default() += 1);
    assert_eq!(parts.into_iter().collect::<Vec<_>>(), [(184, 3), (444, 2), (604, 3), (994, 4)], "every picture once");
    assert!(looks.iter().filter(|(_, round)| *round).count() > 6, "the writer has no round behind a part: {looks:?}");
    assert!(orders.iter().any(|o| desk::Overlap::of(o).is_some()), "no shared run");
    assert!(carried_out(&fit.parts, &orders, &mut Plans::new()) > 0);
    let found = strangers(&fit.parts, &orders, |_| true);
    let hung = |(_, takes, wrote): &(usize, String, String)| takes == "vision_flash_over.kept" && ["vision_flash_rows.out", "vision_flash_frame.output"].iter().any(|own| wrote.starts_with(own));
    assert!(found.keys().any(hung), "nobody takes a row out of the gallery");
    let wrong: Vec<_> = found.iter().filter(|(key @ (_, takes, wrote), _)| !KNOWN.contains(&(takes, wrote)) && !hung(key)).collect();
    assert!(wrong.is_empty(), "a chat's words would hang on another chat: {wrong:?}");
}

fn beside(words: u32) -> Vec<Order> {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
    let fit = family.fit(32 << 30, &Wishes { longest: Some(Pos(270_336)), chats: Some(8), ..Wishes::default() }).unwrap();
    let mut desk = Desk::new(Policy::new(12).unwrap(), fit.settings);
    let text = |n: u32, k: u32| -> Arc<[Word]> { (0..n).map(|i| Word(1000 + (i * 7919 + k * 31) % 100_000)).collect() };
    let ask = |prompt: Arc<[Word]>, most: u32| Ask {
        question: Question { prompt, most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
        alone: false,
        every_row: false,
    };
    let mut now = Time(0);
    let (mut line, mut orders, mut turn) = (VecDeque::<Order>::new(), Vec::<Order>::new(), 0);
    desk.arrive(ask(text(1024, 1), 20_000), now).unwrap();
    let mut reader = None;
    let mut done = false;
    while !done {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            orders.push(order.clone());
            line.push_back(order);
        }
        let order = line.pop_front().expect("the desk stands still");
        now = Time(now.0 + if matches!(order, Order::Write { .. }) { 11_000 } else { 30_000 });
        for got in desk.done(order.piece(), answer(&order, &mut turn)) {
            done |= Some(got.chat) == reader && got.finish.is_some();
        }
        if orders.len() > 20 && reader.is_none() {
            reader = Some(desk.arrive(ask(text(words, 2), 8), now).unwrap());
        }
    }
    assert!(carried_out(&fit.parts, &orders, &mut Plans::new()) > 0);
    let beside = orders.windows(2).filter(|two| matches!(two, [Order::Part { .. }, Order::Write { .. }])).count();
    assert!(beside > 20, "only {beside} rounds behind a part of the read");
    let found = strangers(&fit.parts, &orders, |_| true);
    for ((board, takes, wrote), (times, first)) in &found {
        println!("board {} {takes} <- {wrote}  {times} times, first: {first}", ["X", "Y", "P"][*board]);
    }
    assert!(found.keys().any(|(_, takes, wrote)| (takes.as_str(), wrote.as_str()) == KNOWN[0]), "the replay sees nothing");
    let wrong: Vec<_> = found.keys().filter(|(_, takes, wrote)| !KNOWN.contains(&(takes, wrote))).collect();
    assert!(wrong.is_empty(), "a chat's words would hang on another chat: {wrong:?}");
    orders
}

/// On 8 cards with all experts on the cards (`Choices::mia`, `m.fast == None`), the plan must use
/// `Ending::Exact` (so prompts of 768+ words never skip layers 21..40 before an isolated tail),
/// and the published path must refuse any `Depth::Alone` shape or order.
#[test]
fn finding_1_eight_card_resident_reads_previous_chat_rings() {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let family = crate::DeepSeek::with_choices(root.at("config").object().unwrap(), 8, &pack::deepseek::Choices::mia()).unwrap();
    let fit = family.fit(44 << 30, &Wishes { longest: Some(Pos(16_384)), chats: Some(1), ..Wishes::default() }).unwrap();
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let ask = |salt: u32| Ask {
        question: Question {
            prompt: (0..1000u32).map(|i| Word(1000 + salt * 2000 + i)).collect(),
            most: Rows(1),
            ends: [].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    };
    let mut run_chat = |salt: u32| -> Vec<Order> {
        desk.arrive(ask(salt), Time(0)).unwrap();
        let mut line = VecDeque::new();
        let mut orders = vec![];
        let mut turn = 0;
        loop {
            while let Some(Command::Pass(order)) = desk.next_pipeline(Time(0)) {
                orders.push(order.clone());
                line.push_back(order);
            }
            let Some(order) = line.pop_front() else { break };
            desk.done(order.piece(), answer(&order, &mut turn));
        }
        orders
    };
    let _chat1 = run_chat(1);
    let chat2 = run_chat(2);
    let last_board = &fit.parts[4];
    assert!(last_board.m.fast.is_none(), "resident published path has no served planes");
    let mut chat2_written = std::collections::BTreeSet::new();
    let mut leaked_layers = vec![];
    for order in &chat2 {
        let shape = last_board.shape(order);
        let Some(run) = &shape.run else { continue };
        let from = crate::share::prompt(order, 1).map_or(0, |(p, ..)| p.from.0);
        if from > 0 {
            for step in last_board.steps(&shape) {
                if let model::Step::Run(doors::Launch::AttentionAttend(d)) = step {
                    for (&layer, &ring) in &last_board.m.slots[run.slot].rings {
                        if (21..40).contains(&layer) && d.ring == ring && !chat2_written.contains(&layer) {
                            leaked_layers.push(layer);
                        }
                    }
                }
            }
        }
        chat2_written.extend(run.layers.clone());
    }
    assert!(
        leaked_layers.is_empty(),
        "8-card resident path runs AttentionAttend (which ignores r.alone) on layers {leaked_layers:?} \
         whose slot.rings[21..40] were skipped on chat 2's prefix and still hold chat 1's keys",
    );
    // And the published path refuses any Depth::Alone order directly rather than ignoring it.
    let alone_order = Order::Read {
        piece: units::PieceNo(999),
        chunks: vec![desk::Chunk::Read(desk::Prompt {
            words: (0..1000u32).map(Word).collect(),
            no: units::ChunkNo(1),
            chat: units::ChatNo(9),
            slot: units::SlotNo(0),
            start: None,
            from: Pos(488),
            rows: Rows(512),
            depth: desk::Depth::Alone { from: 20 },
            last: Some(Draw::Greedy),
            scores: None,
            save: Some(desk::Save::Prompt),
            pages: Default::default(),
            pictures: vec![].into(),
            shown: vec![],
        })],
    };
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| last_board.shape(&alone_order))).is_err(),
        "published arrays must refuse Depth::Alone",
    );
    let mut bad_shape = last_board.shape(&chat2[0]);
    bad_shape.run.as_mut().unwrap().alone = true;
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| last_board.audit(&bad_shape))).is_err()
            || last_board.audit(&bad_shape).is_err(),
        "published arrays must reject r.alone during audit",
    );
}

/// Regression test for write 3: multi-chat rounds must never read stale rows of `multi.seen`
/// or `v.chosen` written by another chat.
#[test]
fn write_3_multi_chat_rounds_read_stranger_bytes() {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    for yp in [pack::deepseek::DEFAULT_YP, pack::deepseek::BALANCED_YP] {
        let family = crate::DeepSeek::with_planes_cut(root.at("config").object().unwrap(), yp).unwrap();
        let fit = family
            .fit(31_998 << 20, &Wishes { longest: Some(Pos(32_768)), chats: Some(8), ..Wishes::default() })
            .unwrap();
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let ask = |salt: u32| Ask {
            question: Question {
                prompt: (0..64u32).map(|i| Word(1000 + salt * 313 + i * 7)).collect(),
                most: Rows(30),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        for k in 0..6u32 {
            desk.arrive(ask(k + 1), Time(0)).unwrap();
        }
        let mut line = VecDeque::new();
        let mut orders = Vec::new();
        let mut turn = 0u32;
        while orders.len() < 40 {
            while let Some(Command::Pass(o)) = desk.next_pipeline(Time(0)) {
                orders.push(o.clone());
                line.push_back(o);
            }
            let Some(o) = line.pop_front() else { break };
            turn += 1;
            let ndrafts = if turn % 3 == 0 { 0 } else { 5 };
            let said: Vec<Said> = o
                .answers()
                .iter()
                .map(|_| Said {
                    words: vec![Word(5000 + turn)],
                    drafts: Drafts {
                        words: (0..ndrafts).map(|j| Word(6000 + turn * 10 + j)).collect(),
                        ..Default::default()
                    },
                    logs: None,
                })
                .collect();
            desk.done(o.piece(), said);
        }
        assert!(packets(&fit.parts, &orders) > 0);
        let found = strangers(&fit.parts, &orders, |_| true);
        let wrong: Vec<_> = found
            .keys()
            .filter(|(_, takes, wrote)| !KNOWN.contains(&(takes, wrote)))
            .collect();
        assert!(
            wrong.is_empty(),
            "yp={yp}: multi-chat round reads another chat's bytes: {wrong:?}",
        );
    }
}

/// On two boards, `strangers()` computes the board-0 handoff prefix across all four ranks after
/// `abreast` (and per-rank step ownership) so when the handing-off group's ending has `rows % 4 != 0`,
/// `Pass::stage_edges` and the older chat's final `LinksStage(send=1)` step on every rank stay
/// attributed to `work[1]` rather than `work[0]`.
#[test]
fn serving_4_strangers_handoff_prefix_matches_abreast_when_rows_not_multiple_of_four() {
    let fit = crate::one_board_tests::fit(8, 4, 131_072);
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let ask = |rows: u32, salt: u32, most: u32| Ask {
        question: Question {
            prompt: (0..rows)
                .map(|i| Word(1000 + (i.wrapping_mul(7919).wrapping_add(salt.wrapping_mul(997))) % 90_000))
                .collect(),
            most: Rows(most),
            ends: [].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    };
    let mut flight = VecDeque::new();
    let mut orders = Vec::new();
    let mut turn = 0u32;
    let mut now = Time(0);
    desk.arrive(ask(65_537, 1, 2), now).unwrap();
    let mut added = false;
    loop {
        while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
            orders.push(o.clone());
            flight.push_back(o);
        }
        let Some(o) = flight.pop_front() else { break };
        now.0 += 30_000;
        desk.done(o.piece(), answer(&o, &mut turn));
        if !added && orders.len() >= 100 {
            added = true;
            desk.arrive(ask(45, 2, 4), now).unwrap();
            desk.arrive(ask(1_594, 3, 4), now).unwrap();
        }
    }
    assert!(desk.is_idle());

    let mut checked = 0usize;
    for order in &orders {
        let Order::Part { work, .. } = order else { continue };
        let [_, Some(_)] = &work[..] else { continue };
        let turn0 = crate::read::sweep::Turn::of(&fit.parts[0].m, order);
        let Some((g, trim)) = (match turn0 {
            crate::read::sweep::Turn::Send(g) => Some((g, 0usize)),
            crate::read::sweep::Turn::First { send: Some(g), .. } => Some((g, 1usize)),
            _ => None,
        }) else {
            continue;
        };
        checked += 1;
        let (_, per_rank, strangers_send_steps) =
            handoff_prefix(&fit.parts, 0, order).expect("expected board-0 handoff");

        let all_ranks_send: Vec<Vec<Step>> = (0..4)
            .map(|r| {
                let mut tmp = vec![];
                crate::read::sweep::Turn::Send(g).steps(&fit.parts[r], crate::read::Traffic::Cards, &mut tmp);
                tmp
            })
            .collect();
        let aligned_send_steps = abreast(all_ranks_send)[0].len() - trim;

        let raw_steps: Vec<Vec<Step>> = (0..4).map(|r| fit.parts[r].steps(&fit.parts[r].shape(order))).collect();
        let order_steps = abreast(raw_steps.clone());
        let last_send_stage = order_steps[0]
            .iter()
            .enumerate()
            .rev()
            .find_map(|(n, s)| {
                matches!(s, Some(Step::Run(doors::Launch::LinksStage(d))) if d.send == 1).then_some(n)
            });
        assert_eq!(
            strangers_send_steps, aligned_send_steps,
            "piece {:?}: strangers() send_steps={strangers_send_steps} != abreast send_steps={aligned_send_steps} \
             (older chat's LinksStage(send=1) sits at step {last_send_stage:?})",
            order.piece(),
        );
        for (r, rank_steps) in raw_steps.iter().enumerate() {
            let last_raw_send = rank_steps
                .iter()
                .enumerate()
                .rev()
                .find_map(|(n, s)| matches!(s, Step::Run(doors::Launch::LinksStage(d)) if d.send == 1).then_some(n));
            if let Some(idx) = last_raw_send {
                assert!(
                    idx < per_rank[r],
                    "piece {:?} rank {r}: LinksStage(send=1) at raw step {idx} >= per_rank[r]={}",
                    order.piece(),
                    per_rank[r],
                );
            }
        }
    }
    assert!(checked > 0, "expected at least one board-0 grouped handoff");

    // Also run strangers() end-to-end on this rows % 4 != 0 schedule and verify zero unexpected taint.
    let benign = |takes: &str, wrote: &str| {
        let experts = |f: &str| f.starts_with("experts_") && [".cache", ".places", ".history"].iter().any(|s| f.ends_with(s));
        let times = |f: &str| f.starts_with("experts_split_") && [".processor", ".links"].iter().any(|s| f.ends_with(s));
        let left = takes == "copy.from" && !wrote.ends_with(".cache");
        (experts(takes) || left) && experts(wrote)
            || times(takes) && wrote.starts_with("experts_") && wrote.ends_with(".mail")
            || KNOWN.contains(&(takes, wrote))
            || (takes, wrote) == ("attention_latent_seek_mixed.blocks", "attention_latent_short.blocks")
    };
    let bad: Vec<_> = strangers(&fit.parts, &orders, |_| true)
        .into_iter()
        .filter(|((_, t, w), _)| !benign(t, w))
        .collect();
    assert!(bad.is_empty(), "65,537-row grouped handoff cross-chat taint: {bad:?}");
}

/// Every sorted layout of `2..=4` chats summing to `2..=8` rows (all 43 layouts) isolates each
/// chat's words, rings, keys, and receipts from every neighbour on both 12-card cuts.
#[test]
fn all_multi_chat_layouts_from_two_to_eight_rows_isolate_every_chat() {
    use desk::Round;
    use units::{ChatNo, PieceNo, RoundNo, SlotNo};

    let mut layouts = Vec::new();
    for total in 2..=8usize {
        for chats in 2..=4usize.min(total) {
            fn parts(rem: usize, left: usize, max_part: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
                if left == 0 {
                    if rem == 0 {
                        out.push(cur.clone());
                    }
                    return;
                }
                let hi = max_part.min(rem - (left - 1));
                let lo = rem.div_ceil(left);
                for p in lo..=hi {
                    cur.push(p);
                    parts(rem - p, left - 1, p, cur, out);
                    cur.pop();
                }
            }
            parts(total, chats, 6, &mut Vec::new(), &mut layouts);
        }
    }
    assert_eq!(layouts.len(), 43);

    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    for yp in [pack::deepseek::DEFAULT_YP, pack::deepseek::BALANCED_YP] {
        let family = crate::DeepSeek::with_planes_cut(root.at("config").object().unwrap(), yp).unwrap();
        let fit = family
            .fit(31_998 << 20, &Wishes { longest: Some(Pos(32_768)), chats: Some(8), ..Wishes::default() })
            .unwrap();
        // Seed 4 chats with a 64-row prompt each, then replay all 43 multi-chat layouts on those 4 chats.
        let mut orders = Vec::new();
        let mut piece = 1u64;
        for c in 0..4u32 {
            let prompt: std::sync::Arc<[Word]> = (0..64u32).map(|i| Word(1000 + c * 200 + i)).collect();
            orders.push(Order::Read {
                piece: PieceNo(piece),
                chunks: vec![desk::Chunk::Read(desk::Prompt {
                    pictures: Default::default(),
                    shown: vec![],
                    words: prompt,
                    no: units::ChunkNo(piece),
                    chat: ChatNo(1 + u64::from(c)),
                    slot: SlotNo(c as u8),
                    start: Some(desk::Start::Empty),
                    pages: Default::default(),
                    from: Pos::ZERO,
                    rows: Rows(64),
                    depth: desk::Depth::All,
                    last: Some(Draw::Greedy),
                    scores: None,
                    save: Some(desk::Save::Prompt),
                })],
            });
            piece += 1;
        }
        let mut pos = [64u32; 4];
        for (idx, layout) in layouts.iter().enumerate() {
            let rounds: Vec<Round> = layout
                .iter()
                .enumerate()
                .map(|(c, &r)| {
                    let from = Pos(pos[c]);
                    pos[c] += 1;
                    Round {
                        words: (0..r).map(|j| Word(500 + (c as u32) * 20 + j as u32)).collect(),
                        parents: vec![],
                        no: RoundNo(1 + idx as u32),
                        chat: ChatNo(1 + c as u64),
                        slot: SlotNo(c as u8),
                        from,
                        rows: Rows(r as u32),
                        draw: Draw::Greedy,
                        scores: vec![],
                        pages: Default::default(),
                        beside_prompt: false,
                        copies_on: false,
                    }
                })
                .collect();
            orders.push(Order::Write { piece: PieceNo(piece), rounds });
            piece += 1;
        }
        assert!(packets(&fit.parts, &orders) >= 43);
        let found = strangers(&fit.parts, &orders, |_| true);
        let wrong: Vec<_> = found
            .keys()
            .filter(|(_, takes, wrote)| !KNOWN.contains(&(takes, wrote)))
            .collect();
        assert!(
            wrong.is_empty(),
            "yp={yp}: layout among all 43 read another chat's bytes: {wrong:?}",
        );
    }

    // Same 43 layouts on 8-card resident EXL3 (2 boards, crew_eight).
    let specs_for = |rank: pack::Rank| -> BTreeMap<usize, pack::deepseek::LayerExl3> {
        pack::deepseek::Stage::of(rank)
            .unwrap()
            .layers()
            .map(|i| (i, pack::deepseek::LayerExl3 { native: 180, held: 204, tr_words: 130_000_000 }))
            .collect()
    };
    let exl3 = crate::DeepSeek::with_exl3(root.at("config").object().unwrap(), specs_for).unwrap();
    let fit8 = exl3
        .fit(32_290u64 << 20, &Wishes { longest: Some(Pos(32_768)), chats: Some(4), ..Wishes::default() })
        .unwrap();
    let mut orders = Vec::new();
    let mut piece = 1u64;
    for c in 0..4u32 {
        let prompt: std::sync::Arc<[Word]> = (0..64u32).map(|i| Word(1000 + c * 200 + i)).collect();
        orders.push(Order::Read {
            piece: PieceNo(piece),
            chunks: vec![desk::Chunk::Read(desk::Prompt {
                pictures: Default::default(),
                shown: vec![],
                words: prompt,
                no: units::ChunkNo(piece),
                chat: ChatNo(1 + u64::from(c)),
                slot: SlotNo(c as u8),
                start: Some(desk::Start::Empty),
                pages: Default::default(),
                from: Pos::ZERO,
                rows: Rows(64),
                depth: desk::Depth::All,
                last: Some(Draw::Greedy),
                scores: None,
                save: Some(desk::Save::Prompt),
            })],
        });
        piece += 1;
    }
    let mut pos8 = [64u32; 4];
    for (idx, layout) in layouts.iter().enumerate() {
        let rounds: Vec<Round> = layout
            .iter()
            .enumerate()
            .map(|(c, &r)| {
                let from = Pos(pos8[c]);
                pos8[c] += 1;
                Round {
                    words: (0..r).map(|j| Word(500 + (c as u32) * 20 + j as u32)).collect(),
                    parents: vec![],
                    no: RoundNo(1 + idx as u32),
                    chat: ChatNo(1 + c as u64),
                    slot: SlotNo(c as u8),
                    from,
                    rows: Rows(r as u32),
                    draw: Draw::Greedy,
                    scores: vec![],
                    pages: Default::default(),
                    beside_prompt: false,
                    copies_on: false,
                }
            })
            .collect();
        orders.push(Order::Write { piece: PieceNo(piece), rounds });
        piece += 1;
    }
    assert!(packets(&fit8.parts, &orders) >= 43);
    let found8 = strangers(&fit8.parts, &orders, |_| true);
    let wrong8: Vec<_> = found8
        .keys()
        .filter(|(_, takes, wrote)| !KNOWN.contains(&(takes, wrote)))
        .collect();
    assert!(wrong8.is_empty(), "8-card EXL3: layout among all 43 read another chat's bytes: {wrong8:?}");
}

/// Multi-chat rounds interleaved between parts of a long prompt (`beside_parts` packing) must
/// never read a neighbour writer's or the reader's live bytes on 12-card plans.
#[test]
fn multi_chat_rounds_beside_long_prompt_isolate_every_chat() {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let family = crate::DeepSeek::with_planes_cut(root.at("config").object().unwrap(), pack::deepseek::BALANCED_YP).unwrap();
    let fit = family
        .fit(31_998 << 20, &Wishes { longest: Some(Pos(32_768)), chats: Some(8), ..Wishes::default() })
        .unwrap();
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let ask = |len: u32, salt: u32, most: u32| Ask {
        question: Question {
            prompt: (0..len).map(|i| Word(1000 + salt * 313 + i * 7)).collect(),
            most: Rows(most),
            ends: [].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    };
    let prose_drafts = || {
        let mut all = 1.0f32;
        let chances = (0..5)
            .map(|i| {
                all *= 0.55;
                desk::Chance::of_worth(all, i < 3).unwrap()
            })
            .collect();
        Drafts { words: (0..5).map(|j| Word(6000 + j)).collect(), parents: vec![], chances }
    };
    for k in 0..4u32 {
        desk.arrive(ask(64, k + 1, 60), Time(0)).unwrap();
    }
    let mut line = VecDeque::new();
    let mut orders = Vec::new();
    let mut added_reader = false;
    let mut saw_packed_beside = false;
    for step in 0..60u32 {
        while let Some(Command::Pass(o)) = desk.next_pipeline(Time(u64::from(step) * 1000)) {
            if let Order::Write { rounds, .. } = &o && rounds.len() >= 2 && rounds[0].beside_prompt {
                saw_packed_beside = true;
            }
            orders.push(o.clone());
            line.push_back(o);
        }
        let Some(o) = line.pop_front() else { break };
        if !added_reader && step == 10 {
            desk.arrive(ask(12_288, 99, 8), Time(10_000)).unwrap();
            added_reader = true;
        }
        let said: Vec<Said> = o
            .answers()
            .iter()
            .map(|_| Said { words: vec![Word(5000 + step)], drafts: prose_drafts(), logs: None })
            .collect();
        desk.done(o.piece(), said);
    }
    assert!(saw_packed_beside, "expected packed multi-chat rounds beside long prompt");
    let found = strangers(&fit.parts, &orders, |_| true);
    let wrong: Vec<_> = found
        .keys()
        .filter(|(_, takes, wrote)| !KNOWN.contains(&(takes, wrote)))
        .collect();
    assert!(wrong.is_empty(), "packed beside_parts read stranger bytes: {wrong:?}");
}

/// Eight-card resident EXL3 with four concurrent writers emits multi-chat 8-row rounds across both boards;
/// every stage/receipt packet matches in order and no chat reads another chat's bytes.
#[test]
fn multi_chat_eight_card_exl3_drains_and_leaves_no_strangers() {
    use pack::{Rank, deepseek::{LayerExl3, Stage}};
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let specs_for = |rank: Rank| -> BTreeMap<usize, LayerExl3> {
        Stage::of(rank)
            .unwrap()
            .layers()
            .map(|i| (i, LayerExl3 { native: 180, held: 204, tr_words: 130_000_000 }))
            .collect()
    };
    let family = crate::DeepSeek::with_exl3(root.at("config").object().unwrap(), specs_for).unwrap();
    let fit = family
        .fit(32_290u64 << 20, &Wishes { longest: Some(Pos(4096)), chats: Some(4), ..Wishes::default() })
        .unwrap();
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    for k in 0..4u32 {
        let prompt: Arc<[Word]> = (0..32u32).map(|i| Word(1000 + k * 200 + i)).collect();
        desk.arrive(
            Ask {
                question: Question { prompt, most: Rows(120), ends: [].into(), draw: Draw::Greedy, more: None },
                alone: false,
                every_row: false,
            },
            Time(0),
        )
        .unwrap();
    }
    let (mut line, mut orders, mut turn) = (VecDeque::new(), Vec::new(), 0u32);
    for _ in 0..80 {
        while let Some(Command::Pass(order)) = desk.next_pipeline(Time(0)) {
            orders.push(order.clone());
            line.push_back(order);
        }
        let Some(order) = line.pop_front() else { break };
        desk.done(order.piece(), answer(&order, &mut turn));
    }
    let multi = orders.iter().filter(|o| matches!(o, Order::Write { rounds, .. } if rounds.len() >= 2)).count();
    assert!(multi >= 8, "expected multi-chat rounds on 8-card EXL3, got {multi}");
    assert!(carried_out(&fit.parts, &orders, &mut Plans::new()) > 0);
    let found = strangers(&fit.parts, &orders, |_| true);
    let wrong: Vec<_> = found
        .keys()
        .filter(|(_, takes, wrote)| !KNOWN.contains(&(takes, wrote)))
        .collect();
    assert!(wrong.is_empty(), "8-card EXL3 multi-chat leaked bytes across chats: {wrong:?}");
}
