// SPDX-License-Identifier: Apache-2.0
//! DeepSeek's server without its cards: the real door, engine, watch and desk, and in place of the twelve cards a clock that says after about the time of each order what a
//! text known beforehand says. `pretend TOKENIZER.json PORT [CHATS [LONGEST [FASTER [UNEVEN [DICE]]]]]`, then ask it over HTTP like any server. Pictures are taken, and nobody looks at them. Whatever comes over HTTP can be
//! counted, and what breaks off here is no card's fault. The times are ESTIMATES and no measurement of anything.
use desk::{Chance, Drafts, Order, Pos, Said, Settings, Word};
use runner::{Errand, Receipt};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::Arc;
use std::time::{Duration, Instant};
use units::CardNo;

const CARDS: usize = 12;
/// What a card says of a round that stands on wrong words.
const VOID: Word = Word(77);

/// The word at each place of every chat, whatever its question was.
fn text(at: u32) -> Word {
    Word(1000 + (u64::from(at) * 7919 % 100_003) as u32)
}

/// Five guesses behind `at`, right up to a place that hangs on `at` alone.
fn drafts(at: u32) -> Drafts {
    let right = at.wrapping_mul(2_654_435_761) >> 16;
    let words = (1..=5).map(|k| if k <= right % 6 { text(at + k) } else { Word(5) }).collect();
    Drafts { words, chances: [0.9, 0.8, 0.7, 0.6, 0.5].map(|c| Chance::of(c).expect("a chance")).to_vec(), parents: vec![] }
}

fn answer(order: &Order) -> Vec<Said> {
    let said = |words: Vec<Word>, drafts| Said { words, drafts, logs: None };
    match order {
        Order::Guess { from, .. } => vec![said(vec![], drafts(from.0 + 5))],
        Order::See { .. } => vec![],
        Order::Write { rounds, .. } => rounds.iter().map(|r| {
            if r.words[0] != text(r.from.0) {
                return said(vec![VOID], drafts(r.from.0));
            }
            let kept = r.words[1..].iter().enumerate().take_while(|(k, w)| **w == text(r.from.0 + 1 + *k as u32)).count() as u32;
            said((0..=kept).map(|k| text(r.from.0 + 1 + k)).collect(), drafts(r.from.0 + 1 + kept))
        }).collect(),
        Order::Read { chunks, .. } => chunks.iter().filter_map(|chunk| {
            let desk::Chunk::Read(p) = chunk else { panic!("one prompt a pass") };
            p.last.as_ref().map(|_| said(vec![text(p.words.len() as u32)], drafts(p.words.len() as u32)))
        }).collect(),
        Order::Part { work, .. } => {
            let ends = |chat| work.iter().flatten().find(|w| w.chunk.chat == chat).expect("who is answered has a chunk here").chunk.words.len() as u32;
            order.answers().into_iter().map(|chat| said(vec![text(ends(chat))], drafts(ends(chat)))).collect()
        }
    }
}

/// When each of the three boards is free, in seconds, and how uneven its work is.
struct Boards {
    free: [f64; 3],
    uneven: f64,
    dice: u64,
}

impl Boards {
    /// The same work takes up to `uneven` times longer, now one board and now another; one piece in a hundred hangs for up to thirty milliseconds.
    fn cost(&mut self, seconds: f64) -> f64 {
        let mut roll = || {
            self.dice = self.dice.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.dice >> 33) as f64 / f64::from(1u32 << 31)
        };
        let hangs = if self.uneven > 0. && roll() < 0.01 { 0.03 * roll() } else { 0. };
        seconds * (1. + self.uneven * roll()) + hangs
    }

    /// When each board is through with an order that comes now.
    fn done(&mut self, now: f64, order: &Order) -> [f64; 3] {
        let layer = |rows: u32| 0.0015 + 0.028 * f64::from(rows) / 4092.;
        let costs = match order {
            Order::Write { .. } => [0.0042, 0.0037, 0.0046],
            Order::Guess { .. } => [0., 0., 0.0015],
            Order::See { .. } => [0.03, 0., 0.],
            Order::Read { chunks, .. } => {
                let rows = chunks.iter().map(|c| c.rows().0).sum();
                [14., 14., 12.].map(|layers| layers * layer(rows))
            }
            Order::Part { work, .. } => {
                let mut costs = [0.; 3];
                for (at, w) in work.iter().enumerate() {
                    let Some(w) = w else { continue };
                    let layers = 14. * f64::from(w.end - w.first) / f64::from(w.of.max(1));
                    costs[if work.len() == 5 { at.saturating_sub(2) } else { at }] += layers * layer(w.chunk.rows.0);
                }
                costs
            }
        };
        // A board waits for the one before it, unless each has a chunk of its own.
        let in_turn = !matches!(order, Order::Part { .. } | Order::Guess { .. } | Order::See { .. });
        let mut ready = now;
        std::array::from_fn(|board| {
            let cost = if costs[board] > 0. { self.cost(costs[board]) } else { 0. };
            self.free[board] = self.free[board].max(ready) + cost;
            if in_turn { ready = self.free[board] }
            self.free[board]
        })
    }
}

/// Something a card says at its time. Of two things at one time the one that was ordered first comes first.
struct Due {
    when: u64,
    piece: u64,
    card: usize,
    order: Arc<Order>,
    round: watch::Round,
    /// The desk hears a quarter of a millisecond before that an answer is near, as from a card's thread.
    soon: Option<u64>,
}

/// Takes the orders of all twelve cards and says for each card, at its own time, that it is through. The first card says it when the last board does: the words come from there.
fn cards(orders: Vec<Receiver<Errand>>, teller: engine::Teller, faster: f64, mut boards: Boards) {
    let (line, due) = channel::<Vec<Due>>();
    let start = Instant::now();
    let micros = move || (start.elapsed().as_secs_f64() * faster * 1e6) as u64;
    std::thread::spawn(move || {
        let mut waiting: Vec<Due> = vec![];
        loop {
            let next = waiting.iter().enumerate().min_by_key(|(_, d)| (d.soon.unwrap_or(d.when), d.piece, d.card)).map(|(at, d)| (at, d.soon.unwrap_or(d.when)));
            let more = match next {
                Some((at, when)) if when <= micros() && waiting[at].soon.take().is_some() => {
                    teller.report(Receipt::Soon);
                    continue;
                }
                Some((at, when)) if when <= micros() => {
                    let Due { card, order, round, .. } = waiting.swap_remove(at);
                    round.done(CardNo(card as u8), round.number()).expect("in time");
                    teller.report(if card == order.teller(CARDS) { Receipt::Answer(order.piece(), answer(&order)) } else { Receipt::Checked(order.piece()) });
                    continue;
                }
                Some((_, when)) => due.recv_timeout(Duration::from_secs_f64((when - micros().min(when)) as f64 / 1e6 / faster)),
                None => due.recv().map_err(|_| RecvTimeoutError::Disconnected),
            };
            match more {
                Ok(more) => waiting.extend(more),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    });
    // A card is through with its orders in turn.
    let mut last = [0; CARDS];
    for errand in &orders[0] {
        for card in &orders[1..] {
            card.recv().expect("every card gets every errand");
        }
        match errand {
            Errand::Probe(round) => (0..CARDS).for_each(|card| round.done(CardNo(card as u8), round.number()).expect("in time")),
            Errand::Order(order, round) => {
                let done = boards.done(micros() as f64 / 1e6, &order).map(|when| (when * 1e6) as u64);
                let of = |card: usize| if card == order.teller(CARDS) { done[2] } else { done[card / 4] };
                let due = (0..CARDS).map(|card| {
                    last[card] = last[card].max(of(card));
                    let soon = (card == order.teller(CARDS)).then(|| last[card].saturating_sub((250. * faster) as u64));
                    Due { when: last[card], piece: order.piece().0, card, order: order.clone(), round: round.clone(), soon }
                });
                line.send(due.collect()).expect("the clock runs");
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |at: usize, else_: f64| args.get(at).map_or(else_, |a| a.parse().expect("a number"));
    let tokenizer = text::Tokenizer::load(args.first().expect("the tokenizer's file")).expect("a tokenizer");
    let (port, slots, longest, faster) = (number(1, 19180.) as u16, number(2, 8.) as u8, Pos(number(3, 270_336.) as u32), number(4, 1.));
    let facts = talk::Facts { name: "deepseek".into(), longest, words: tokenizer.vocab_size() as u32 };
    let form = Arc::new(text::form(pack::deepseek::FAMILY, tokenizer).expect("DeepSeek's form"));
    web::shutdown::install().expect("a hook at the end");
    watch::before_the_end(web::shutdown::finish);
    let watch = watch::Watch::start((CARDS as u8).try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap(), Duration::from_secs(10)).expect("a watch");
    let (send, take): (Vec<_>, Vec<_>) = (0..CARDS).map(|_| channel()).unzip();
    let settings = Settings { slots, longest, company_us: 60_000_000 };
    let (running, teller, work) = engine::open(facts, deepseek::Policy::new(CARDS).expect("twelve cards").seeing(true), settings, send, watch);
    std::thread::Builder::new().name("desk".into()).spawn(move || work.run()).expect("a thread");
    let boards = Boards { free: [0.; 3], uneven: number(5, 0.), dice: number(6, 1.) as u64 };
    std::thread::spawn(move || cards(take, teller, faster, boards));
    let listener = std::net::TcpListener::bind(("127.0.0.1", port)).expect("the port is free");
    eprintln!("pretend: answers on http://127.0.0.1:{port}, {} chats", settings.slots);
    let model = web::Model::new(Arc::new(running), form).with_deepseek_messages().with_pictures(pack::sha256, true);
    web::Door::new(vec![model]).expect("a door").serve(listener).expect("a listener");
}
