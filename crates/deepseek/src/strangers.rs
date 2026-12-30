// SPDX-License-Identifier: Apache-2.0
//! Replays the orders of a real desk on paper, one chat writing beside one that reads, and finds every place that a step takes in and a step of the other chat wrote last.
use crate::{Policy, share::Share};
use desk::{Ask, Command, Desk, Draw, Drafts, Order, Pos, Question, Rows, Said, Time, Word};
use doors::{On, Spot, Use};
use model::{Family, Part, Step, Wishes};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Writer {
    chat: u32,
    piece: u64,
    door: &'static str,
    field: &'static str,
    rows: u32,
}

/// Of one card's memory: who wrote each byte last.
#[derive(Default)]
struct Who(BTreeMap<u64, (u64, Writer)>);

impl Who {
    fn write(&mut self, at: u64, end: u64, by: Writer) {
        let cut: Vec<_> = self.0.range(..end).rev().take_while(|(_, (e, _))| *e > at).map(|(&a, &(e, w))| (a, e, w)).collect();
        for (a, e, w) in cut {
            self.0.remove(&a);
            if a < at { self.0.insert(a, (at, w)); }
            if e > end { self.0.insert(end, (e, w)); }
        }
        self.0.insert(at, (end, by));
    }
    fn read(&self, at: u64, end: u64) -> impl Iterator<Item = (u64, u64, Writer)> {
        self.0.range(..end).rev().take_while(move |(_, (e, _))| *e > at).map(move |(&a, &(e, w))| (a.max(at), e.min(end), w))
    }
}

/// Whoever shows a picture, the tower looks at it for all: its steps are no chat's.
const TOWER: u32 = 1 << 20;

fn chat_of(order: &Order, board: usize) -> Option<(u32, u32)> {
    match order {
        Order::See { picture, .. } => (board == 0).then_some((TOWER, picture.picture.cells() as u32)),
        Order::Write { rounds, .. } => Some((rounds[0].chat.0 as u32, rounds[0].rows.0)),
        Order::Read { chunks, .. } => Some((chunks[0].chat().0 as u32, chunks[0].rows().0)),
        Order::Guess { chat, .. } => (board == 2).then_some((chat.0 as u32, 5)),
        // The last board answers for the first one's chunks beside its own.
        Order::Part { work, .. } if work.len() == 5 => {
            let mut chats = work[..3].iter().filter(|_| board != 1).chain([&work[board + 2]]).flatten().filter(|w| w.first < w.end).map(|w| (w.chunk.chat.0 as u32, w.chunk.rows.0));
            let one = chats.next();
            assert!(chats.all(|other| Some(other) == one), "two chats on one board in one order");
            one
        }
        Order::Part { work, .. } => work[board].as_ref().map(|w| (w.chunk.chat.0 as u32, w.chunk.rows.0)),
    }
}

pub(super) fn touches(step: &Step) -> (&'static str, Vec<(Use, &'static str, Spot)>) {
    match step {
        Step::Run(launch) => {
            let mut all = launch.touches();
            // The board calibrates words 20..32 once at startup. Requests
            // use the flags before them and the routes from Picks onward
            // (kernels/experts/host.cuh). Track both sides of that gap.
            use doors::Launch;
            if matches!(launch, Launch::ExpertsHostPost(_) | Launch::ExpertsHostSum(_)
                | Launch::ExpertsHostSix(_) | Launch::ExpertsSweepSend(_))
                && let Some(i) = all.iter().position(|(_, field, _)| *field == "mail")
            {
                let (how, field, mail) = all[i];
                all[i].2 = mail.part(0, 20 * 4);
                all.push((how, field, mail.from(32 * 4)));
            }
            // Frame::field reads this rank's byte quarter. The receiver
            // writes it and gathers the other three. Neither side touches
            // the unused end of the ordinary pass buffer.
            if let doors::Launch::LinksStage(d) = launch {
                for (how, field, spot) in &mut all {
                    let stripe = d.rows as u64 * match *field {
                        "wide" => 20480,
                        "pre" => 4,
                        _ => continue,
                    };
                    (*how, *spot) = match d.send {
                        1 => (Use::In, spot.part(d.rank as u64 * stripe, stripe)),
                        0 => (Use::Out, spot.part(0, 4 * stripe)),
                        _ => panic!("invalid stage direction"),
                    };
                }
            }
            (launch.name(), all)
        }
        Step::Copy { to, from } => ("copy", vec![(Use::In, "from", *from), (Use::Out, "to", *to)]),
    }
}

/// Who takes in what of whom, how often, and of the first time the piece, the place and how much. What a step both reads and writes (boxes, mails, counters) is not
/// among it: those have flags or numbers of their own. But the streams are, which many steps go on writing where they read them. `asks`: the chats whose steps are looked at.
pub(crate) fn strangers(parts: &[Share], orders: &[Order], asks: impl Fn(u32) -> bool) -> BTreeMap<(usize, String, String), (u64, String)> {
    let mut cards: BTreeMap<(usize, bool), Who> = BTreeMap::new();
    let mut found: BTreeMap<(usize, String, String), (u64, String)> = BTreeMap::new();
    for order in orders {
        for board in 0..parts.len() / 4 {
            let Some((chat, rows)) = chat_of(order, board) else { continue };
            // The four ranks of a board meet after every exchange: their steps go side by side.
            let ranks = 4 * board..4 * board + 4;
            // Every letter begins with the numbers of its own order.
            for rank in ranks.clone() {
                let head = parts[rank].m.head;
                cards.entry((rank, true)).or_default().write(head.at, head.end(), Writer { chat, piece: order.piece().0, door: "letter", field: "head", rows });
            }
            let steps: Vec<Vec<Step>> = ranks.clone().map(|r| parts[r].steps(&parts[r].shape(order))).collect();
            // Between two meetings one rank may have more to do than another: up to a meeting the shorter list waits.
            let steps = abreast(steps);
            for n in 0..steps[0].len() {
                let now: Vec<_> = ranks.clone().zip(&steps).filter_map(|(rank, s)| s[n].as_ref().map(|s| (rank, touches(s)))).collect();
                let place = |rank: usize, s: &Spot| match s.on {
                    On::Here => (rank, true),
                    On::Peer(p) => (p as usize, true),
                    On::Host => (rank, false),
                };
                for (rank, (door, all)) in &now {
                    for (how, field, s) in all {
                        let takes = matches!(how, Use::In) || matches!(how, Use::InOut) && *field == "wide";
                        if takes && s.bytes > 0 && asks(chat)
                            && let Some(who) = cards.get(&place(*rank, s))
                        {
                            for (a, e, w) in who.read(s.at, s.end()) {
                                if w.chat != chat && w.piece != order.piece().0 {
                                    let key = (board, format!("{door}.{field}"), format!("{}.{}", w.door, w.field));
                                    let one = found.entry(key).or_insert_with(|| (0, format!("piece {} rank {rank} step {n}, {rows} rows, chat {chat}: bytes {}..{} of {} at {:?} {}, of piece {} with {} rows, chat {}",
                                        order.piece().0, a - s.at, e - s.at, s.bytes, s.on, s.at, w.piece, w.rows, w.chat)));
                                    one.0 += 1;
                                }
                            }
                        }
                    }
                }
                for (rank, (door, all)) in now {
                    for (how, field, s) in all {
                        // Of a round's step between the boards the boxes hold only what the four ranks of a board tell each other.
                        if !matches!(how, Use::In) && s.bytes > 0 && !(door == "links_stage" && field.starts_with("box")) {
                            cards.entry(place(rank, &s)).or_default().write(s.at, s.end(), Writer { chat, piece: order.piece().0, door, field, rows });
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
                            let width = 20484 * u64::from(d.wide.is_some()) + 89 * u64::from(d.mirror.is_some()) + 2048 * u64::from(d.blocks.is_some());
                            Some(hand(d.send == 1, d.peer, (d.rail.at, -1, d.rows as u64 * width)))
                        }
                        Step::Run(LinksReceipt(_)) if !std::mem::replace(&mut met, true) => Some(Hand::Meet),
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
            assert_eq!(second - first - 1, writers);
            assert!(orders[first + 1..second].iter().all(|o| matches!(o, Order::Write { .. })));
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
    let tails = ("attention_latent_reset.tails", "attention_latent_append.tails");
    let wrong: Vec<_> = found.keys().map(|(_, takes, wrote)| (takes.as_str(), wrote.as_str())).filter(|pair| *pair != tails && !KNOWN.contains(pair)).collect();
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
