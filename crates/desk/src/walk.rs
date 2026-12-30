// SPDX-License-Identifier: Apache-2.0
//! The walk: every state that three chats and two slots can be in. The three clients come again and again and go at any moment,
//! the cards say "done" in any order, an answer ends early or late. Looked for in every state: no way on, a rule of the slots broken;
//! and in the whole graph: a chat that never gets on while others do.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::chat::*;
use crate::desk::{Desk, Kind, Said, Settings};
use crate::model::*;
use crate::order::*;
use ::units::*;

// Same-chat writes have FIFO receipts. Keep their order when walking
// them, unlike the interchangeable clients and pieces below.
mod copy;
mod early;

// In this walk all sampling settings are fixed except the seed (the client).
fn seed(draw: Draw) -> Option<u64> {
    match draw { Draw::Sampled(dice) => Some(dice.seed()), Draw::Greedy => None }
}

impl Hash for Ask {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let Question { prompt, most, ends, draw, .. } = &self.question;
        (prompt, most, ends, seed(*draw), self.alone, self.every_row).hash(state);
    }
}

impl Hash for Prompt {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.no, self.chat, self.slot, self.start, self.from, self.rows, self.depth, self.last.map(seed), self.save, &self.pages, &self.words).hash(state);
    }
}

/// A model small enough for all its states: chunks of 4 rows, the last 4 rows in two chunks, up to two parts a stage on three stages.
#[derive(Clone, Debug)]
struct Tiny;

impl Model for Tiny {
    type Memory = ();
    type Proposal = Rows;

    fn sizes(&self) -> Sizes {
        Sizes { chunk: Rows(4), tail: Rows(4), tail_chunks: 2 }
    }
    fn lag(&self) -> &[u8] {
        &[1, 2]
    }
    fn next_chunk(&self, r: &Reading) -> Cut {
        let (left, whole) = (r.end.since(r.at).0, r.end.since(r.began).0);
        let rows = if whole < 4 { left } else if left > 4 { (left - 4).min(4) } else { left.div_ceil(2) };
        let save = if rows == left { Some(Save::Prompt) } else { (r.from_edge && left > 4).then_some(Save::Place) };
        Cut { rows: Rows(rows), depth: Depth::All, parts: if rows > 1 { vec![2, 1, 1] } else { vec![1, 1, 1] }, save }
    }
    fn unused(&self) {}
    fn begin(&self, (): &mut (), _: Start, _: Option<()>) {}
    fn ordered(&self, (): &mut (), _: Pos, _: &Arc<[Word]>) {}
    fn pick_up(&self, (): &(), record: Option<&Record>, words: &[Word]) -> Option<Start> {
        let record = record.filter(|_| words[0] == COMMON)?;
        let at = record.shared(words).0.min(words.len() as u32 - 1).min(record.done.0);
        (at > 0 && at + self.reach().0 >= record.done.0).then_some(Start::Slot { at: Pos(at), from_copy: false })
    }
    fn reach(&self) -> Rows {
        Rows(2)
    }
}

/// What a client asks for each time it comes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Wish {
    /// One chunk of three rows, up to three words.
    Short,
    /// Eight rows, a long answer: is lined up with others of its kind.
    Long,
    /// Structured output.
    Alone,
    /// Eight rows that others begin with too, and the same with four more; the store has the first four.
    Common,
    CommonAndMore,
    /// Eight rows, and sixteen: two chunks before its end are for turns with others. Up to two words. Only where all three have a slot.
    Middle,
    Far,
}
const WISHES: [Wish; 5] = [Wish::Short, Wish::Long, Wish::Alone, Wish::Common, Wish::CommonAndMore];
/// The first word of a text that others begin with too. Every other text is new each time: nobody ever goes on with it.
const COMMON: Word = Word(1000);
const GOES_ON: Word = Word(1);
const ENDS: Word = Word(2);

fn ask(wish: Wish, client: usize) -> Ask {
    let (first, rows, most) = match wish {
        Wish::Short => (100, 3, 3),
        Wish::Long => (100, 8, 64),
        Wish::Alone => (100, 3, 2),
        Wish::Common => (COMMON.0, 8, 2),
        Wish::CommonAndMore => (COMMON.0, 12, 2),
        Wish::Middle => (100, 8, 2),
        Wish::Far => (100, 16, 2),
    };
    let prompt = (0..rows).map(|n| Word(first + n)).collect();
    let question = Question { more: None, prompt, most: Rows(most), ends: [ENDS].into(), draw: Draw::new(1.0, 1.0, 0, 0.0, client as u64).unwrap() };
    Ask { question, alone: wish == Wish::Alone, every_row: false }
}

type State = Desk<Tiny>;

/// Whose chat it is.
fn client(chat: &Chat) -> usize {
    seed(chat.ask.question.draw).unwrap() as usize
}

fn chats(d: &State) -> impl Iterator<Item = &Chat> {
    d.waiting.iter().map(|w| &w.chat).chain(d.running.iter().map(|r| &r.chat))
}

fn chat_of(d: &State, client_no: usize) -> Option<&Chat> {
    chats(d).find(|c| client(c) == client_no)
}

/// The same state under its own names: running numbers count from one, in the order things stand; clients with the same wish are named in the order
/// they stand in. Two states that differ only in names become one. Also: the new names of the clients.
fn tidy(mut d: State, wishes: &[Wish; 3]) -> (State, [u8; 3]) {
    fn ranks(mut numbers: Vec<&mut u64>) -> u64 {
        numbers.sort();
        let count = numbers.len() as u64;
        numbers.into_iter().zip(1..).for_each(|(n, rank)| *n = rank);
        count
    }
    // the clients
    let mut order: Vec<usize> = chats(&d).map(client).collect();
    order.extend((0..3).filter(|c| chat_of(&d, *c).is_none()));
    let mut called = [0u8; 3];
    for wish in wishes {
        let free = (0..3).filter(|c| wishes[*c] == *wish);
        order.iter().filter(|c| wishes[**c] == *wish).zip(free).for_each(|(c, name)| called[*c] = name as u8);
    }
    let rename = |chat: &mut Chat| chat.ask.question.draw = Draw::new(1.0, 1.0, 0, 0.0, called[client(chat)].into()).unwrap();
    d.waiting.iter_mut().for_each(|w| rename(&mut w.chat));
    d.running.iter_mut().for_each(|r| rename(&mut r.chat));
    // the chats
    let here: Vec<ChatNo> = d.running.iter().map(|r| r.chat.no).collect();
    let mut names = vec![];
    let mut name = |no: &mut ChatNo| {
        let at = names.iter().position(|n| n == no).unwrap_or_else(|| {
            names.push(*no);
            names.len() - 1
        });
        *no = ChatNo(at as u64 + 1);
    };
    d.waiting.iter_mut().for_each(|w| name(&mut w.chat.no));
    d.running.iter_mut().for_each(|r| name(&mut r.chat.no));
    d.leaving.iter_mut().for_each(|l| name(&mut l.chat));
    d.lanes.chunks_mut().for_each(|c| name(&mut c.chat));
    d.owed.iter_mut().chain(&mut d.had).chain(&mut d.crowd).for_each(&mut name);
    // what is under way: the desk takes it in any order; an answer to a chat that has gone is like any other of that kind
    for flight in &mut d.flight {
        for no in &mut flight.answers {
            if here.contains(no) { name(no) } else { *no = ChatNo(0) }
        }
    }
    d.flight.sort_by_key(|f| (f.kind, f.answers.first().copied()));
    d.flight.iter_mut().zip(1..).for_each(|(f, n)| f.piece = PieceNo(n));
    // Of what a chat leaves only a common prompt can be of use: nobody goes on with its answer, or with a text of its own.
    let forget = |record: &mut Record| {
        let whole = record.done.0 as usize >= record.prompt.len();
        record.answer.clear();
        if record.prompt[0] != COMMON {
            record.prompt = [GOES_ON].into();
        }
        record.done = if whole { Pos::of(record.prompt.len()) } else { Pos(0) };
    };
    d.leaving.iter_mut().for_each(|gone| forget(&mut gone.record));
    let common = wishes.iter().any(|w| matches!(w, Wish::Common | Wish::CommonAndMore));
    let mut since = vec![];
    for slot in &mut d.slots {
        if !common && slot.record().is_some() {
            slot.holds = Holds::Free;
        }
        match &mut slot.holds {
            Holds::Free => {}
            Holds::Chat(chat) => name(chat),
            Holds::Kept { record, since: s } => {
                forget(record);
                since.push(s);
            }
        }
    }
    d.given.releases = ranks(since);
    d.given.chats = names.len() as u64;
    d.given.chunks = ranks(d.lanes.chunks_mut().map(|c| &mut c.no.0).collect());
    d.given.pieces = ranks(d.running.iter_mut().map(|r| &mut r.last.0).collect()).max(d.flight.len() as u64);
    // what no decision asks for: the number of a round, how a chat that reads no longer has begun, which rows a chunk in the lanes has
    for r in &mut d.running {
        if let Doing::Writing { round, .. } = &mut r.doing {
            *round = RoundNo(0);
        }
        if !r.reads() {
            r.start = Start::Empty;
        }
    }
    d.lanes.chunks_mut().for_each(|c| (c.start, c.from, c.rows, c.save) = (None, Pos::ZERO, Rows(0), None));
    // when a chat came matters only for one with a long answer that waits or reads, and only if it was in the same second as another
    let mut came: Vec<&mut Time> = vec![];
    for r in &mut d.running {
        if r.reads() && r.chat.ask.question.most >= Rows(64) { came.push(&mut r.chat.came) } else { r.chat.came = NOW }
    }
    for w in &mut d.waiting {
        if w.chat.ask.question.most >= Rows(64) { came.push(&mut w.chat.came) } else { w.chat.came = NOW }
    }
    let mut seconds: Vec<Time> = came.iter().map(|c| **c).chain([NOW]).collect();
    seconds.sort();
    seconds.dedup();
    let ago = |time: Time| seconds.len() as u64 - 1 - seconds.iter().position(|s| *s == time).expect("in the list") as u64;
    came.into_iter().for_each(|c| *c = Time(NOW.0 - ago(*c) * MORE_THAN_A_SECOND));
    // the desk notes company the next time it is asked
    if d.open() > 1 {
        d.company = Some(NOW);
    }
    (d, called)
}

/// 128 bits for a state: two of a hundred million have the same with a chance of one in ten to the twenty-second.
pub(crate) struct Wide(pub(crate) u128);

impl Hasher for Wide {
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|b| self.write_u64(u64::from(*b)));
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ u128::from(n)).wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645);
        self.0 ^= self.0 >> 67;
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(n.into());
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    fn write_isize(&mut self, n: isize) {
        self.write_u64(n as u64);
    }
    fn finish(&self) -> u64 {
        self.0 as u64
    }
}

fn key(d: &State) -> u128 {
    let mut h = Wide(1);
    (&d.waiting, &d.running, &d.leaving, &d.slots, &d.lanes, &d.flight).hash(&mut h);
    (&d.owed, &d.had, &d.company, d.reader_was_last, d.chunks_in_a_row, &d.crowd, d.given).hash(&mut h);
    h.0
}

/// What happens in one step. Clients are bits: 1, 2, 4.
#[derive(Clone, Copy, Default)]
struct Event {
    /// Whose chat gets on, comes or goes.
    moves: u8,
    /// The desk was asked.
    asked: bool,
    /// Something was done: `NOBODY`, `GONE` or the client whose answer it was.
    done: u8,
    /// Time went by.
    second: bool,
}
const GONE: u8 = 8;
const NOBODY: u8 = 16;

struct Edge {
    to: u32,
    event: Event,
    /// What the clients are called there.
    called: [u8; 3],
}

/// It is always the same time; when a second goes by, everybody came earlier instead.
const NOW: Time = Time(100_000_000);
const MORE_THAN_A_SECOND: u64 = 2_000_000;

/// Whose answer comes back with this piece.
fn whose(d: &State, answers: &[ChatNo]) -> u8 {
    match answers {
        [] => NOBODY,
        [no] => d.running.iter().find(|r| r.chat.no == *no).map_or(GONE, |r| 1 << client(&r.chat)),
        _ => panic!("several answers from one pipeline piece"),
    }
}

/// Everything that can happen in this state.
fn steps(d: &State, wishes: &[Wish; 3], mut step: impl FnMut(State, Event)) {
    // the loop asks
    let mut next = d.clone();
    let order = next.next(NOW);
    let mover = |no: ChatNo| next.running.iter().find(|r| r.chat.no == no).map_or(0, |r| 1 << client(&r.chat));
    let moves = match &order {
        None => {
            let nobody = next.open() == 0 && next.leaving.is_empty() && next.lanes.is_empty();
            assert!(nobody || !next.flight.is_empty(), "no way on: {}", show(&next));
            0
        }
        Some(Order::Write { rounds, .. }) => rounds.iter().fold(0, |m, r| m | mover(r.chat)),
        Some(Order::Read { chunks, .. }) => chunks.iter().fold(0, |m, c| m | mover(c.chat())),
        Some(Order::Part { work, .. }) => work.iter().flatten().fold(0, |m, w| m | mover(w.chunk.chat)),
        Some(Order::Guess { .. } | Order::See { .. }) => panic!("nobody here guesses on, or sees"),
    };
    step(next, Event { moves, asked: true, ..Event::default() });
    // an order is done
    for (at, flight) in d.flight.iter().enumerate() {
        if at > 0 && d.flight[at - 1].kind == flight.kind && d.flight[at - 1].answers == flight.answers {
            continue;
        }
        let who = whose(d, &flight.answers);
        let mut done = |words: Option<&[Word]>| {
            let mut then = d.clone();
            then.done(flight.piece, words.into_iter().map(|words| Said { logs: None, words: words.to_vec(), drafts: Rows(1) }).collect());
            step(then, Event { moves: who & 7, done: who, ..Event::default() });
        };
        if who == NOBODY {
            done(None);
            continue;
        }
        done(Some(&[ENDS]));
        let Some(chat) = d.running.iter().find(|r| 1 << client(&r.chat) == who) else { continue };
        match &chat.doing {
            Doing::FirstWord => done(Some(&[GOES_ON])),
            // an answer has three words at most, a long one's second word ends it, or the states would never end
            Doing::Writing { answer, .. } if answer.len() == 1 && chat.chat.ask.question.most < Rows(64) => {
                done(Some(&[GOES_ON]));
                done(Some(&[GOES_ON, ENDS]));
            }
            _ => {}
        }
    }
    // the clients come and go; one of two with the same wish who are both away is as good as the other
    for (at, wish) in wishes.iter().enumerate() {
        let mut then = d.clone();
        if let Some(chat) = chat_of(d, at) {
            then.leave(chat.no);
        } else if (0..at).any(|other| wishes[other] == *wish && chat_of(d, other).is_none()) {
            continue;
        } else {
            then.arrive(ask(*wish, at), NOW).expect("refused");
        }
        step(then, Event { moves: 1 << at, ..Event::default() });
    }
    // the store has found something
    for w in d.waiting.iter().filter(|w| w.offer.is_none() && w.chat.ask.question.prompt[0] == COMMON) {
        let mut then = d.clone();
        then.offer(w.chat.no, Some(Offer { entry: EntryNo(1), at: Pos(4), of: Save::Place, memory: () }));
        step(then, Event::default());
    }
    // a second goes by
    let mut then = d.clone();
    then.waiting.iter_mut().map(|w| &mut w.chat).chain(then.running.iter_mut().map(|r| &mut r.chat)).for_each(|c| c.came.0 -= MORE_THAN_A_SECOND);
    step(then, Event { second: true, ..Event::default() });
    // a minute goes by
    if d.open() < 2 && d.company.is_some() {
        let mut then = d.clone();
        then.company = None;
        step(then, Event::default());
    }
}

/// What must hold in every state.
fn check(d: &State) {
    let mut held: Vec<_> = d.running.iter().map(|r| (r.slot, r.chat.no)).chain(d.leaving.iter().map(|l| (l.slot, l.chat))).collect();
    let slots = (0..).map(SlotNo).zip(&d.slots).filter_map(|(no, slot)| if let Holds::Chat(chat) = slot.holds { Some((no, chat)) } else { None });
    held.sort();
    assert!(held.iter().copied().eq(slots), "a slot is held by another chat than its own: {}", show(d));
    let holder = |slot: SlotNo| held.iter().find(|(no, _)| *no == slot).map(|(_, chat)| *chat);
    assert!(d.lanes.chunks().all(|c| holder(c.slot) == Some(c.chat)), "a chunk is in the lanes whose slot has gone to somebody else: {}", show(d));
    assert!(!d.running.iter().any(|r| r.chat.ask.alone) || d.running.len() == 1, "somebody is with one who wants to be alone: {}", show(d));
    let rounds = |no: ChatNo| d.flight.iter().filter(|f| f.kind == Kind::Round && f.answers.contains(&no)).count();
    let under_way = |r: &Running| usize::from(r.writes() && !r.can_write());
    assert!(d.running.iter().all(|r| rounds(r.chat.no) == under_way(r)), "the rounds under way are not those of the writers: {}", show(d));
}

/// The state in one line.
fn show(d: &State) -> String {
    let line: Vec<_> = d.waiting.iter().map(|w| client(&w.chat)).collect();
    let doing = |r: &Running| match &r.doing {
        Doing::Reading => format!("reads {}/{}", r.done.0, r.end().0),
        Doing::FirstWord => "awaits its first word".into(),
        Doing::Writing { answer, next: Next::Ready { .. }, .. } => format!("wrote {}, ready", answer.len()),
        Doing::Writing { answer, .. } => format!("wrote {}, round under way", answer.len()),
    };
    let here: Vec<_> = d.running.iter().map(|r| format!("{} {}", client(&r.chat), doing(r))).collect();
    let lanes = if d.lanes.is_empty() { "empty" } else { "busy" };
    let under_way: Vec<_> = d.flight.iter().map(|f| whose(d, &f.answers)).collect();
    format!("line {line:?}, here {here:?}, {} leaving, lanes {lanes}, under way {under_way:?}, owed {}, had {}, {}",
        d.leaving.len(), d.owed.len(), d.had.len(), if d.reader_was_last { "a reader was last" } else { "those who wait were last" })
}

struct Node {
    edges: Vec<Edge>,
    /// The clients that are here.
    open: u8,
    /// Whose answers are under way, `GONE` and `NOBODY` among them.
    under_way: u8,
}

fn walk(wishes: &[Wish; 3], slots: u8, mut look: impl FnMut(u32, &State)) -> Vec<Node> {
    let first = Desk::new(Tiny, Settings { slots, longest: Pos(100), company_us: 0 });
    let mut seen = HashMap::from([(key(&first), 0u32)]);
    let mut todo = vec![(0u32, first)];
    let mut graph: Vec<Option<Node>> = vec![None];
    while let Some((at, desk)) = todo.pop() {
        look(at, &desk);
        let mut edges = vec![];
        steps(&desk, wishes, |then, event| {
            let (then, called) = tidy(then, wishes);
            let new = seen.len() as u32;
            let to = *seen.entry(key(&then)).or_insert(new);
            if to == new {
                check(&then);
                graph.push(None);
                todo.push((to, then));
            }
            edges.push(Edge { to, event, called });
        });
        let open = chats(&desk).fold(0, |bits, c| bits | 1 << client(c));
        let under_way = desk.flight.iter().fold(0, |bits, f| bits | whose(&desk, &f.answers));
        graph[at as usize] = Some(Node { edges, open, under_way });
    }
    graph.into_iter().map(|node| node.expect("walked")).collect()
}

/// A client in a state: `3 * state + client`.
type Spot = u32;

/// Where this client can get to without getting on itself.
fn without_moving(graph: &[Node], spot: Spot) -> impl Iterator<Item = (Spot, &Event)> {
    let (state, client) = (spot as usize / 3, spot as usize % 3);
    let still = graph[state].edges.iter().filter(move |e| e.event.moves & 1 << client == 0);
    still.map(move |e| (3 * e.to + u32::from(e.called[client]), &e.event))
}

/// Spots that can be reached from one another without the client ever getting on, although the desk is asked and everything under way is done in the end.
fn waits_for_good(graph: &[Node]) -> Option<Vec<Spot>> {
    let here = |spot: Spot| graph[spot as usize / 3].open & 1 << (spot % 3) != 0;
    let mut index = vec![0u32; 3 * graph.len()];
    let mut low = index.clone();
    let mut on_stack = vec![false; index.len()];
    let (mut count, mut stack) = (0, vec![]);
    for root in (0..index.len() as Spot).filter(|spot| here(*spot)) {
        if index[root as usize] != 0 {
            continue;
        }
        // Tarjan's search for the parts of a graph in which every spot can be reached from every other, without recursion
        let mut path = vec![(root, 0)];
        while let Some((at, nth)) = path.pop() {
            let a = at as usize;
            if nth == 0 {
                count += 1;
                (index[a], low[a], on_stack[a]) = (count, count, true);
                stack.push(at);
            }
            if let Some((to, _)) = without_moving(graph, at).nth(nth) {
                path.push((at, nth + 1));
                if index[to as usize] == 0 {
                    path.push((to, 0));
                } else if on_stack[to as usize] {
                    low[a] = low[a].min(index[to as usize]);
                }
                continue;
            }
            if let Some((before, _)) = path.last() {
                low[*before as usize] = low[*before as usize].min(low[a]);
            }
            if low[a] == index[a] {
                let from = stack.iter().rposition(|n| *n == at).expect("on the stack");
                let part = stack.split_off(from);
                part.iter().for_each(|n| on_stack[*n as usize] = false);
                if can_go_on_for_ever(graph, &part) {
                    return Some(part);
                }
            }
        }
    }
    None
}

/// In these spots time goes by, the desk is asked, and each kind of piece under way is either done here or not under way everywhere.
fn can_go_on_for_ever(graph: &[Node], part: &[Spot]) -> bool {
    let inside: HashSet<Spot> = part.iter().copied().collect();
    let events = || part.iter().flat_map(|spot| without_moving(graph, *spot)).filter(|(to, _)| inside.contains(to)).map(|(_, event)| event);
    let kinds = |spot: Spot| [NOBODY, 1 << (spot % 3), !NOBODY & !(1 << (spot % 3))];
    let always = |kind: usize| part.iter().all(|spot| graph[*spot as usize / 3].under_way & kinds(*spot)[kind] != 0);
    let done_here = |kind: usize| {
        let mut all = part.iter().flat_map(|spot| without_moving(graph, *spot).map(|(to, event)| (*spot, to, event)));
        all.any(|(spot, to, event)| inside.contains(&to) && event.done & kinds(spot)[kind] != 0)
    };
    events().any(|e| e.asked) && events().any(|e| e.second) && (0..3).all(|kind| !always(kind) || done_here(kind))
}

/// A way round through these spots, in which the desk is asked and something is done, told line by line.
fn way_round(graph: &[Node], part: &[Spot], wishes: &[Wish; 3], slots: u8) -> String {
    let inside: HashSet<Spot> = part.iter().copied().collect();
    let path = |from: Spot, wanted: &dyn Fn(Spot, &Event) -> bool| {
        let (mut before, mut todo) = (HashMap::from([(from, from)]), VecDeque::from([from]));
        while let Some(at) = todo.pop_front() {
            for (to, event) in without_moving(graph, at).filter(|(to, _)| inside.contains(to)) {
                if wanted(to, event) {
                    let mut way = vec![to, at];
                    while *way.last().unwrap() != from {
                        way.push(before[way.last().unwrap()]);
                    }
                    way.reverse();
                    return way;
                }
                before.entry(to).or_insert_with(|| {
                    todo.push_back(to);
                    at
                });
            }
        }
        vec![from]
    };
    let mut way = path(part[0], &|_, e| e.asked);
    way.extend(path(*way.last().unwrap(), &|_, e| e.done != 0).into_iter().skip(1));
    way.extend(path(*way.last().unwrap(), &|to, _| to == part[0]).into_iter().skip(1));
    let mut lines = HashMap::new();
    walk(wishes, slots, |no, d| {
        if way.iter().any(|spot| spot / 3 == no) {
            lines.insert(no, show(d));
        }
    });
    way.iter().map(|spot| format!("  client {} waits: {}\n", spot % 3, lines[&(spot / 3)])).collect()
}

/// Walks this cast; how many states and steps.
fn cast(wishes: [Wish; 3], slots: u8) -> (usize, usize) {
    let graph = walk(&wishes, slots, |_, _| {});
    let steps = graph.iter().map(|node| node.edges.len()).sum();
    println!("{wishes:?} and {slots} slots: {} states, {steps} steps", graph.len());
    if let Some(part) = waits_for_good(&graph) {
        panic!("a {:?} of {wishes:?} can wait for good:\n{}", wishes[part[0] as usize % 3], way_round(&graph, &part, &wishes, slots));
    }
    (graph.len(), steps)
}

/// With three slots all three can be here at once: one reads far while the others come and go beside it.
const THREE_SLOTS: [[Wish; 3]; 4] = [
    [Wish::Middle, Wish::Middle, Wish::Far],
    [Wish::Short, Wish::Middle, Wish::Far],
    [Wish::Middle, Wish::Far, Wish::Far],
    [Wish::Alone, Wish::Middle, Wish::Far],
];

#[test]
fn every_state_has_a_way_on_and_nobody_waits_for_good() {
    cast([Wish::Short, Wish::Short, Wish::Alone], 2);
    cast([Wish::Short, Wish::Short, Wish::Short], 2);
}

/// Every cast with two slots, 0 to 34, and four with three. Too long for every day: `cargo test -- --ignored`, or one of them with CAST=n.
#[test]
#[ignore]
fn the_whole_walk() {
    let n = WISHES.len();
    let two = (0..n).flat_map(|a| (a..n).flat_map(move |b| (b..n).map(move |c| ([WISHES[a], WISHES[b], WISHES[c]], 2))));
    let casts = two.chain(THREE_SLOTS.map(|wishes| (wishes, 3)));
    let only: Option<usize> = std::env::var("CAST").ok().map(|n| n.parse().expect("CAST is a number"));
    let (states, steps) = casts.enumerate().filter(|(n, _)| only.is_none_or(|only| only == *n)).fold((0, 0), |(states, steps), (_, (wishes, slots))| {
        let more = cast(wishes, slots);
        (states + more.0, steps + more.1)
    });
    println!("{states} states, {steps} steps in all");
}
