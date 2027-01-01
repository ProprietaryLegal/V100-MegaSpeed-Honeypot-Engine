// SPDX-License-Identifier: Apache-2.0
//! Four cards on paper. Each begins its orders, runs them and ends its copies whenever it likes, and no order ever finds anything else in a place than what the
//! directory says.
use super::*;
use crate::places::Keys;
use crate::processor::service::clock;
use desk::{ChatNo, ChunkNo, Depth, Draw, Pos, Prompt, Round, RoundNo, Rows, SlotNo, StageNo, Tables, Word, Work};
use model::{On, Plan};

/// Five of the forty layers, and places for a quarter of their experts.
const LAYERS: Range<usize> = 2..7;
const PLACES: usize = 480;
const LEAST: [u16; 5] = [80, 80, 80, 0, 0];
/// The bytes of a quarter's planes: 1,152 rows of 2,560 bytes and eight words for the first two matrices, 5,120 of 288 and one word for the last. The host has a layer's 384
/// experts plane by plane, a place has the four planes of one behind each other.
const PLANES: [u64; 4] = [2_949_120, 73_728, 1_474_560, 40_960];
const QUARTER: u64 = 4_538_368;
const PIECES: usize = 12;
/// The runner has no more orders in line, and no more copies.
const AHEAD: usize = runner::AHEAD;
/// Where prompts work, from the start of a card's memory. The pool begins behind 80 quarters, and its own places another 15,616 bytes behind that: five directories and
/// histories of 1,536 bytes and 256 for the table of shares. So a place can begin 15,616 bytes behind a whole number of quarters: 8 lie in the first loan, 40 in the second one, and
/// none in the third one, though it has nearly two quarters.
const LOANS: [(u64, u64); 3] = [(2 * QUARTER + 256, 8 * QUARTER + QUARTER / 2), (12 * QUARTER + 512, 41 * QUARTER - 4096), (56 * QUARTER + 20_480, 2 * QUARTER - 24_576)];
const LENT: usize = 8 + 40;
/// Behind them each of two chats has keys, 356 bytes for a word or for two.
const KEYS: [(u64, u64, u32); 2] = [(60 * QUARTER + 1024, 8 * QUARTER + QUARTER / 2, 1), (70 * QUARTER + 768, 6 * QUARTER, 2)];
const BEGIN: u64 = 80 * QUARTER;
/// In which of these, in their order, a prompt of up to so many rows works. A longer one works in all.
const SHORT: [(u32, &[usize]); 2] = [(12, &[1, 4, 30]), (40, &[1, 5, 9, 30, 31, 47])];
/// A prompt's last 512 rows and those before them, as a group. All others here are no group.
const GROUP: u32 = 600;

fn short(lent: &[u16]) -> [(u32, Vec<u16>); 2] {
    SHORT.map(|(rows, places)| (rows, places.iter().map(|&place| lent[place]).collect()))
}

/// Whether the second of two boards takes a group in this order, which the first one gives it out of what it has read.
fn takes(order: &Order) -> bool {
    matches!(order, Order::Part { work, .. } if work.len() == 2 && work[1].as_ref().is_some_and(|w| w.first == 0 && w.chunk.rows.0 == GROUP))
}

/// The lent places in which an order has a board work.
fn works(order: &Order, at: usize, lent: &[u16]) -> Vec<u16> {
    if at == 0 && takes(order) {
        return lent.to_vec();
    }
    let Some((p, ..)) = prompt(order, at) else { return vec![] };
    short(lent).into_iter().find(|(rows, _)| p.rows.0 <= *rows).map_or(lent.to_vec(), |(_, places)| places)
}

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

/// Which piece of which plane of an expert or of a place begins here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    of: usize,
    plane: usize,
    nth: usize,
    bytes: u64,
}

/// `each`: how far apart the same plane of two neighbours is, and where the planes of the first one begin.
fn piece(at: u64, bytes: u64, each: [(u64, u64); 4], count: u64) -> Piece {
    let plane = (0..4).rev().find(|&plane| at >= each[plane].1 && (at - each[plane].1) % each[plane].0 < PLANES[plane] && (at - each[plane].1) / each[plane].0 < count);
    let plane = plane.unwrap_or_else(|| panic!("nothing begins at {at}"));
    let (step, first) = each[plane];
    let within = (at - first) % step;
    assert!(within.is_multiple_of(256 << 10) && within + bytes <= PLANES[plane], "{bytes} bytes at {at} are no piece of plane {plane}");
    Piece { of: ((at - first) / step) as usize, plane, nth: (within >> 18) as usize, bytes }
}

fn before(plane: usize) -> u64 {
    PLANES[..plane].iter().sum()
}

/// An order of the runner's by its number, with what its letter says, and whether the card is to forget who lies in lent places.
type InLine = (usize, Vec<(usize, i32)>, bool);

struct Card {
    /// Its board.
    at: usize,
    hand: Hand,
    pool: Pool,
    panel: Spot,
    /// Whose piece lies there. None: half written, or nobody's.
    memory: Vec<[[Option<u16>; PIECES]; 4]>,
    directory: Vec<i32>,
    history: Vec<u32>,
    /// The first one may run.
    line: VecDeque<InLine>,
    lent: Vec<u16>,
    keys: Vec<Beyond>,
    /// By place: orders in line that work there, and one more as long as a group's rows wait there for the next board.
    works: Vec<usize>,
    /// So many words each chat has with the last order that is through, and with those in line.
    words: [u32; 2],
    grows: VecDeque<Option<(usize, u32)>>,
    /// So many experts have gone from there for one of them, and so many have stayed in the others beside one.
    gave_way: usize,
    stayed: usize,
    /// So many it had to find itself.
    forgot: usize,
    /// So many have gone because a chat became long.
    outgrown: usize,
    runs: bool,
    copies: VecDeque<(Spot, Spot)>,
    through: u64,
    begun: usize,
    ended: usize,
}

/// A card's plan as far as the pool goes, and how its places are numbered.
fn pool() -> (Pool, Places) {
    let nothing = Spot { on: On::Here, at: 0, bytes: 0 };
    let mut plan = Plan { here: BEGIN, weights: nothing, fixed: vec![], kept: vec![], letter: 0, answer: nothing };
    let loans = LOANS.map(|(at, bytes)| Spot { on: On::Here, at, bytes });
    let keys: Vec<_> = KEYS.iter().enumerate().map(|(slot, &(at, bytes, words))| Keys { slot, array: Spot { on: On::Here, at, bytes }, words }).collect();
    Pool::new(LAYERS, PLACES as u64, &loans, &keys, &mut plan)
}

impl Card {
    fn new(keeper: &Arc<Keeper>, at: usize, card: usize, here: &[Vec<u16>]) -> Self {
        let (pool, places) = pool();
        let own = usize::from(places.own.start);
        let panel = Spot { on: On::Host, at: 1 << 40, bytes: LAYERS.len() as u64 * 384 * QUARTER };
        let mut memory = vec![[[None; PIECES]; 4]; own + PLACES];
        let mut directory = vec![-1; LAYERS.len() * 384];
        let experts = here.iter().enumerate().flat_map(|(layer, here)| here.iter().map(move |&expert| (layer * 384) as u16 + expert));
        for (place, expert) in (own..).zip(experts) {
            directory[usize::from(expert)] = place as i32;
            memory[place] = [[Some(expert); PIECES]; 4];
        }
        let hand = Hand::new(keeper.clone(), card, pool, panel, None);
        Self {
            at, hand, pool, panel, lent: places.lent, keys: places.keys, words: [0; 2], grows: VecDeque::new(), works: vec![0; memory.len()], memory, directory, history: vec![0; LAYERS.len() * 384], line: VecDeque::new(), gave_way: 0, stayed: 0, forgot: 0, outgrown: 0, runs: false, copies: VecDeque::new(),
            through: 0, begun: 0, ended: 0,
        }
    }

    /// Whether a prompt works there.
    fn lent(&self, place: i32) -> bool {
        u16::try_from(place).is_ok_and(|place| self.lent.contains(&place))
    }

    /// So many experts lie where prompts work.
    fn in_lent(&self) -> usize {
        self.directory.iter().filter(|&&place| self.lent(place)).count()
    }

    /// The place that a longer chat needs for its keys, if this is one.
    fn beyond(&self, place: usize) -> Option<Beyond> {
        self.keys.iter().find(|keys| usize::from(keys.place) == place).copied()
    }

    /// A copy comes to this place, or is about to.
    fn may_come(&self, place: usize) {
        assert_eq!(self.works[place], 0, "a copy to place {place} where a prompt works or will work");
        if let Some(Beyond { slot, words, .. }) = self.beyond(place) {
            let longest = self.grows.iter().flatten().filter(|(chat, _)| *chat == slot).map(|(_, words)| *words).chain([self.words[slot]]).max().unwrap();
            assert!(words >= longest, "a copy to place {place}, where a chat of {longest} words has keys from word {words} on");
        }
    }

    fn letter(&mut self, number: usize, order: &Order) {
        let mut room = vec![0u8; 64 << 10];
        let mut letter = Letter::new(&mut room);
        let forgets = self.hand.letter(order, &mut letter);
        let parts = letter.parts().to_vec();
        let begin = self.pool.directory().at;
        let words = parts.iter().flat_map(|&(to, from)| {
            let first = ((to.at - begin) / 4) as usize;
            model::numbers(&room[from..from + to.bytes as usize]).enumerate().map(move |(k, word)| (first + k, word)).collect::<Vec<_>>()
        });
        self.line.push_back((number, words.collect(), forgets));
        self.begun += 1;
        if self.hand.clears() {
            while !self.copies.is_empty() {
                self.arrives();
            }
        }
        works(order, self.at, &self.lent).into_iter().for_each(|place| self.works[usize::from(place)] += 1);
        if self.parks(order) {
            self.lent.iter().for_each(|&place| self.works[usize::from(place)] += 1);
        }
        self.grows.push_back(reaches(order, self.at).map(|(slot, words, _)| (slot, words)));
    }

    /// Behind this order a group's rows stay where they are.
    fn parks(&self, order: &Order) -> bool {
        matches!(order, Order::Part { work, .. } if work.len() == 2 && self.at == 0 && work[0].as_ref().is_some_and(|w| w.end == w.of && w.chunk.rows.0 == GROUP))
    }

    /// Every expert that the directory names lies whole in its place, and no place has two.
    fn check(&self, when: &str) {
        let mut taken = vec![false; self.memory.len()];
        for (expert, &place) in self.directory.iter().enumerate().filter(|&(_, &place)| place != -1) {
            let place = place as usize;
            assert!(!std::mem::replace(&mut taken[place], true), "{when}: two experts in place {place}");
            for (plane, pieces) in self.memory[place].iter().enumerate() {
                let whole = pieces[..PLANES[plane].div_ceil(256 << 10) as usize].iter().all(|piece| *piece == Some(expert as u16));
                assert!(whole, "{when}: expert {expert} is to lie in place {place}, and plane {plane} there is of {pieces:?}");
            }
        }
        for (layer, &least) in LEAST.iter().enumerate() {
            let here = self.directory[layer * 384..][..384].iter().filter(|&&place| place != -1 && !self.lent(place) && self.beyond(place as usize).is_none()).count();
            assert!(here >= least.into(), "{when}: layer {layer} has {here} experts in places of their own");
        }
    }

    fn begins(&mut self, order: &Order) {
        let (works, own) = (works(order, self.at, &self.lent), (self.memory.len() - PLACES) as i32);
        self.gave_way += self.directory.iter().filter(|&&place| place != -1 && works.contains(&(place as u16))).count();
        let filled: Vec<_> = self.keys.iter().filter(|keys| self.grows[0].is_some_and(|(slot, words)| keys.slot == slot && keys.words < words)).map(|keys| i32::from(keys.place)).collect();
        self.outgrown += self.directory.iter().filter(|place| filled.contains(place)).count();
        let (number, words, forgets) = self.line.front_mut().map(|(number, words, forgets)| (*number, words, *forgets)).expect("an order in line");
        for (at, word) in std::mem::take(words) {
            match at.checked_sub(LAYERS.len() * 384) {
                None => self.directory[at] = word,
                // Behind the history comes the table of what the cards take of a missing expert.
                Some(at) if at < self.history.len() => self.history[at] = word as u32,
                Some(_) => (),
            }
        }
        if forgets {
            for place in self.directory.iter_mut().filter(|place| (0..own).contains(*place)) {
                *place = -1;
                self.forgot += 1;
            }
        }
        self.runs = true;
        // Its rows lie there now.
        works.iter().for_each(|&place| self.memory[usize::from(place)] = [[None; PIECES]; 4]);
        self.stayed += if works.is_empty() { 0 } else { self.in_lent() };
        // And here its chat's keys.
        filled.iter().for_each(|&place| self.memory[place as usize] = [[None; PIECES]; 4]);
        let when = format!("order {number} begins");
        self.check(&when);
    }

    /// `between`: a round has just ended there.
    fn carries(&mut self, between: bool) {
        while self.copies.len() < AHEAD {
            let Carry::Copy { to, from } = self.hand.carry(self.through, between).unwrap() else { return };
            let place = self.place(to);
            self.may_come(place.of);
            self.memory[place.of][place.plane][place.nth] = None;
            self.copies.push_back((to, from));
        }
    }

    fn place(&self, to: Spot) -> Piece {
        assert_eq!(to.on, On::Here);
        piece(to.at - self.pool.place(0).at, to.bytes, std::array::from_fn(|plane| (QUARTER, before(plane))), self.memory.len() as u64)
    }

    fn arrives(&mut self) {
        let Some((to, from)) = self.copies.pop_front() else { return };
        self.through += 1;
        let place = self.place(to);
        self.may_come(place.of);
        let (layer, at) = ((from.at - self.panel.at) / (384 * QUARTER), (from.at - self.panel.at) % (384 * QUARTER));
        let source = piece(at, from.bytes, std::array::from_fn(|plane| (PLANES[plane], 384 * before(plane))), 384);
        assert_eq!((from.on, place.plane, place.nth, place.bytes), (On::Host, source.plane, source.nth, source.bytes));
        self.memory[place.of][place.plane][place.nth] = Some((layer as usize * 384 + source.of) as u16);
    }
}

fn write(piece: u64, slot: u8, from: u32, rows: usize) -> Order {
    let round = Round {
        words: vec![Word(7); rows], parents: vec![], no: RoundNo(piece as u32), chat: ChatNo(slot.into()), slot: SlotNo(slot), from: Pos(from), rows: Rows(rows as u32), draw: Draw::Greedy,
        scores: vec![], pages: Tables::default(), beside_prompt: false, copies_on: false,
    };
    Order::Write { piece: PieceNo(piece), rounds: vec![round] }
}

/// The last `rows` words of a prompt of so many.
fn part(piece: u64, slot: u8, words: u32, rows: u32, start: Option<Start>, [first, end, of]: [u8; 3]) -> Work {
    let chunk = Prompt {
        pictures: [].into(), shown: vec![], words: vec![Word(7); words as usize].into(), no: ChunkNo(piece), chat: ChatNo(slot.into()), slot: SlotNo(slot), start, pages: Tables::default(), from: Pos(words - rows),
        rows: Rows(rows), depth: if rows == GROUP { Depth::Alone { from: 20 } } else { Depth::All }, last: None, scores: None, save: None,
    };
    Work { chunk, first, end, of, assisted: false }
}

/// So many experts in each layer.
type Likes = Arc<Vec<Vec<u16>>>;

fn likes(dice: &mut Dice) -> Likes {
    Arc::new(LAYERS.map(|_| (0..45).map(|_| dice.below(384) as u16).collect()).collect())
}

struct Board {
    /// Which one of how many.
    at: usize,
    of: usize,
    /// A group that this board has read and the next one has yet to take.
    parked: Option<Work>,
    /// So many orders came between the two, and so many had something to do for the other board alone.
    waited: usize,
    others: usize,
    dice: Dice,
    cards: Vec<Card>,
    mail: Mail,
    /// Each with what its chat likes just then.
    orders: Vec<(Order, Likes)>,
    likes: [Likes; 2],
    /// A prompt that has parts to come: its chat, its rows and the last part so far.
    prompt: Option<(u8, u32, [u8; 3])>,
    /// So many words each chat has.
    words: [u32; 2],
    /// The directory that each order begins with, the same on all cards.
    said: Vec<Option<Vec<i32>>>,
    /// Of each round, how often it asked for an expert that its chat likes and that was not here.
    missed: Vec<usize>,
    /// What the first card has yet to write of what its round chooses: where, and what.
    log: Vec<(usize, u32)>,
    /// So many rounds had been looked at before they were through.
    early: usize,
}

impl Board {
    fn new(seed: u64, at: usize, of: usize) -> Self {
        let here = first(LAYERS, &LEAST, PLACES as u64).unwrap();
        let keeper = Arc::new(Keeper::new(at, LAYERS, &here, pool().1, LEAST.to_vec(), 2));
        let mail: Mail = Box::leak((0..22_020_096).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice());
        keeper.bind(mail).unwrap();
        keeper.short(short(&keeper.places.lent).into()).unwrap();
        let mut dice = Dice(seed);
        let likes = [likes(&mut dice), likes(&mut dice)];
        Self {
            at, of, parked: None, waited: 0, others: 0, dice, cards: (0..CARDS).map(|card| Card::new(&keeper, at, card, &here)).collect(), mail, orders: vec![], likes, prompt: None, words: [0; 2], said: vec![], missed: vec![], log: vec![], early: 0,
        }
    }

    /// What the other board has to do in the same order. It may take a group that this one has read, and does so at once if this one begins with another prompt.
    fn beside(&mut self, piece: u64, ours: Option<Work>) -> Order {
        let mut work: Vec<_> = (0..self.of).map(|_| None).collect();
        if self.of > 1 {
            let begins = ours.as_ref().is_some_and(|w| w.first == 0);
            let parked = if begins || ours.is_none() || self.dice.below(3) == 0 { self.parked.take() } else { None };
            work[1 - self.at] = parked.map(|w| Work { chunk: w.chunk, first: 0, end: 1, of: 20, assisted: false }).or_else(|| (ours.is_none() || self.dice.below(3) == 0).then(|| {
                // Part of a prompt of any length, which is none of this board's business.
                let (rows, first) = ([5, 64, GROUP][self.dice.below(3)], 1 + self.dice.below(4) as u8);
                part(piece, self.dice.below(2) as u8, rows + 70_000, rows, None, [first, first + 1, 20])
            }));
        }
        if let Some(ours) = ours {
            if self.of == 2 && self.at == 0 && ours.end == ours.of && ours.chunk.rows.0 == GROUP {
                self.parked = Some(Work { chunk: ours.chunk.clone(), ..ours });
            }
            work[self.at] = Some(ours);
        }
        Order::Part { piece: PieceNo(piece), work, out: None, told_by: StageNo(0) }
    }

    fn orders(&mut self, prompts: bool) {
        let piece = self.orders.len() as u64;
        self.waited += usize::from(self.parked.is_some());
        let order = match self.prompt {
            Some((slot, rows, [_, end, of])) if self.dice.below(3) > 0 => {
                let next = [end, (end + 1 + self.dice.below(2) as u8).min(of), of];
                self.prompt = (next[1] < of).then_some((slot, rows, next));
                let ours = part(piece, slot, self.words[usize::from(slot)], rows, None, next);
                self.beside(piece, Some(ours))
            }
            _ if self.of > 1 && (prompts || self.parked.is_some()) && self.dice.below(8) == 0 => {
                self.others += 1;
                self.beside(piece, None)
            }
            // Often one comes right behind another.
            None if prompts && self.dice.below(if self.orders.last().is_some_and(|(last, _)| last.reads()) { 3 } else { 12 }) == 0 => {
                let (slot, of) = (self.dice.below(2) as u8, 1 + self.dice.below(6) as u8);
                let start = [Some(Start::Empty), Some(Start::Slot { at: Pos(64), from_copy: false }), None][self.dice.below(3)];
                let rows = [5, 12, 13, 40, 41, 64, GROUP][self.dice.below(7)];
                self.prompt = (of > 1).then_some((slot, rows, [0, 1, of]));
                // A new chat, one that goes on, or one that takes something back.
                let words = &mut self.words[usize::from(slot)];
                *words = match start {
                    Some(Start::Empty) => rows,
                    Some(_) => rows + self.dice.below(*words as usize + 1) as u32,
                    None => rows + *words,
                };
                // Another text, and other experts for it.
                self.likes[usize::from(slot)] = likes(&mut self.dice);
                let ours = part(piece, slot, self.words[usize::from(slot)], rows, start, [0, 1, of]);
                self.beside(piece, Some(ours))
            }
            prompt => {
                let reads = prompt.map(|(reads, ..)| reads).or(self.parked.as_ref().map(|w| w.chunk.slot.0));
                let slot = reads.map_or_else(|| self.dice.below(2) as u8, |reads| 1 - reads);
                // As if there had been many rounds in between.
                let from = self.words[usize::from(slot)] + if prompts { self.dice.below(2000) as u32 } else { 0 };
                self.words[usize::from(slot)] = from + 1;
                write(piece, slot, from, 1 + self.dice.below(6))
            }
        };
        let slot = match &order {
            Order::Write { rounds, .. } => rounds[0].slot,
            other => prompt(other, self.at).map_or(SlotNo(0), |(p, ..)| p.slot),
        };
        self.orders.push((order, self.likes[usize::from(slot.0)].clone()));
        self.said.push(None);
    }

    /// The first card is at an order: what its programs write into the exchange, in any order.
    fn writes(&mut self, number: usize) {
        assert!(self.log.is_empty());
        match &self.orders[number] {
            (Order::Write { rounds, .. }, likes) => {
                let rows = rounds[0].words.len();
                let mut missed = 0;
                for (layer, likes) in likes.iter().enumerate() {
                    for route in 0..36 {
                        // One in ten is none of those.
                        let any = self.dice.below(10) == 0;
                        let expert = if route >= 6 * rows { 384 } else if any { self.dice.below(384) } else { likes[self.dice.below(45)].into() };
                        let liked = likes.contains(&(expert as u16));
                        missed += usize::from(liked && self.cards[0].directory[layer * 384 + expert] == -1);
                        // Behind 4,092 rows of 5,120 half words, in and out, and 32 words and 4,092 rows of six routes and their weights.
                        let at = 32 + 4092 * 12 + 2 * 4092 * 2560 + ((number % 4) * 40 + LAYERS.start + layer) * 36 + route;
                        self.log.push((at, (expert + 512 * number) as u32));
                    }
                }
                self.missed.push(missed);
                for last in (1..self.log.len()).rev() {
                    let other = self.dice.below(last + 1);
                    self.log.swap(last, other);
                }
            }
            // Of an order in which this board had nothing to read it says nothing.
            (order, _) if prompt(order, self.at).is_none() => (),
            _ => {
                let at = 32 + 4092 * 12 + 2 * 4092 * 2560 + 4 * 40 * 36 + number % 4 * 2 * 40 * 384;
                let first = &self.cards[0];
                let left = first.directory.iter().map(|&place| place as u32).chain(first.history.iter().copied());
                self.mail[at..].iter().zip(left).for_each(|(word, now)| word.store(now, Relaxed));
            }
        }
    }

    /// The four cards read the same rows and exchange the same experts, each in the places of its layer, and count what the prompt uses.
    fn exchanges(&mut self, card: usize, number: usize) {
        let (order, likes) = &self.orders[number];
        if prompt(order, self.at).is_none() {
            return;
        }
        let mut dice = Dice(number as u64 * 7919 + 1);
        let card = &mut self.cards[card];
        for (layer, likes) in likes.iter().enumerate() {
            for _ in 0..dice.below(20) {
                let (new, old) = (layer * 384 + usize::from(likes[dice.below(45)]), layer * 384 + dice.below(384));
                card.history[new] += 65536;
                if card.directory[new] == -1 && card.directory[old] != -1 {
                    let place = std::mem::replace(&mut card.directory[old], -1);
                    card.directory[new] = place;
                    card.memory[place as usize] = [[Some(new as u16); PIECES]; 4];
                }
            }
        }
    }

    fn step(&mut self, prompts: bool) {
        let who = self.dice.below(CARDS);
        match self.dice.below(24) {
            0 if self.orders.len() - self.cards.iter().map(|card| card.ended).min().unwrap() < AHEAD => self.orders(prompts),
            1 | 2 if self.cards[who].begun < self.orders.len() => {
                let number = self.cards[who].begun;
                self.cards[who].letter(number, &self.orders[number].0);
            }
            3..=5 if !self.cards[who].line.is_empty() => {
                if !self.cards[who].runs {
                    let number = self.cards[who].line[0].0;
                    self.cards[who].begins(&self.orders[number].0);
                    let card = &self.cards[who];
                    let said = self.said[card.line[0].0].get_or_insert_with(|| card.directory.clone());
                    assert!(*said == card.directory, "two cards begin order {} with two directories", card.line[0].0);
                    let number = card.line[0].0;
                    if who == 0 && !self.orders[number].0.reads() {
                        self.writes(number);
                    }
                    return;
                }
                let number = self.cards[who].line[0].0;
                if who == 0 && self.dice.below(4) > 0 {
                    // Some of what a round chooses comes, or all of it, and the first card's thread looks for that long before the round is through.
                    let left = self.dice.below(3) * self.dice.below(self.log.len() + 1) / 2;
                    let all = !self.log.is_empty() && left == 0;
                    self.log.drain(left..).for_each(|(at, word)| self.mail[at].store(word, Relaxed));
                    self.cards[0].hand.thinks().unwrap();
                    self.early += usize::from(all);
                    return;
                }
                self.cards[who].check(&format!("card {who} ends order {number}"));
                if who == 0 {
                    self.log.drain(..).for_each(|(at, word)| self.mail[at].store(word, Relaxed));
                }
                self.exchanges(who, number);
                if who == 0 && self.orders[number].0.reads() {
                    self.writes(number);
                }
                let card = &mut self.cards[who];
                card.line.pop_front();
                works(&self.orders[number].0, card.at, &card.lent).into_iter().for_each(|place| card.works[usize::from(place)] -= 1);
                if card.at == 0 && takes(&self.orders[number].0) {
                    card.lent.iter().for_each(|&place| card.works[usize::from(place)] -= 1);
                }
                if let Some((slot, words)) = card.grows.pop_front().unwrap() {
                    card.words[slot] = words;
                }
                card.runs = false;
                card.ended += 1;
                card.hand.ended(&self.orders[number].0).unwrap();
                // Or the next letter comes first.
                if self.dice.below(4) > 0 {
                    card.hand.thinks().unwrap();
                }
            }
            6..=13 => {
                let before = self.cards[who].copies.len();
                let between = self.cards[who].line.is_empty() && self.dice.below(2) == 0;
                self.cards[who].carries(between);
                assert!(!between || self.cards[who].copies.len() == before, "a copy began where the next round is awaited");
            }
            // A round is long enough for some experts of twenty pieces each.
            14..=22 => (0..=self.dice.below(60)).for_each(|_| {
                self.cards[who].arrives();
                self.cards[who].carries(false);
            }),
            23 => {
                // The processor has long been through with a round's request, or will be at it for long, or is nearly through: a quarter of an hour is more than this test takes.
                let (works, end) = [(false, -900_000_000), (true, 900_000_000), (true, 0)][self.dice.below(3)];
                self.mail[room::LINK].store(Link::said(works, clock().wrapping_add_signed(end)), Release);
            }
            _ => (),
        }
    }
}

#[test]
fn a_place_is_a_whole_quarter_of_a_loan_in_line_with_the_others() {
    let (pool, places) = pool();
    assert_eq!((places.lent.len(), places.own.len()), (LENT, PLACES));
    // Of 8.5 quarters that begin at 1,024 the first whole one begins at 15,616, behind 40 rows of 356 bytes, and each of the others 4,538,368 bytes behind the one before it. Of six that begin
    // at 768 five are whole, the first behind 41 rows for two words each.
    let words = |slot| places.keys.iter().filter(|keys| keys.slot == slot).map(|keys| keys.words).collect::<Vec<_>>();
    assert_eq!(words(0), [40, 12_789, 25_537, 38_285, 51_033, 63_782, 76_530, 89_278]);
    assert_eq!(words(1), [82, 25_578, 51_076, 76_572, 102_068]);
    for at in places.lent.iter().chain(&[places.own.start, places.own.end - 1]).map(|&place| pool.place(place.into())) {
        assert_eq!((at.bytes, (at.at - pool.place(places.own.start.into()).at.min(at.at)) % QUARTER), (QUARTER, 0));
        let inside = LOANS.iter().any(|&(begin, bytes)| begin <= at.at && at.end() <= begin + bytes);
        assert!(inside || at.at >= BEGIN, "{at:?}");
    }
}

#[derive(Default)]
struct Seen {
    brought: u64,
    early: usize,
    gave_way: usize,
    stayed: usize,
    forgot: usize,
    outgrown: usize,
    others: usize,
    waited: usize,
    two_boards: usize,
    first_of_two: usize,
}

impl Seen {
    fn add(&mut self, other: Self) {
        self.brought += other.brought;
        self.early += other.early;
        self.gave_way += other.gave_way;
        self.stayed += other.stayed;
        self.forgot += other.forgot;
        self.outgrown += other.outgrown;
        self.others += other.others;
        self.waited += other.waited;
        self.two_boards += other.two_boards;
        self.first_of_two += other.first_of_two;
    }
}

#[test]
fn an_order_finds_every_expert_where_its_directory_says() {
    // MANY: so many sequences of orders instead, one in fifty of which had one that found an expert gone, before a place that is taken back rested until all orders before were through.
    let many = std::env::var("MANY").map_or(24u64, |many| many.parse().expect("a number"));
    let threads = std::thread::available_parallelism().map_or(6, |n| n.get().min(24)) as u64;
    let total = std::thread::scope(|all| {
        let handles: Vec<_> = (1..=threads)
            .map(|first| {
                all.spawn(move || {
                    let mut sum = Seen::default();
                    for seed in (first..=many).step_by(threads as usize) {
                        sum.add(orders_of(seed, [(0, 1), (0, 2), (1, 2)][seed as usize % 3]));
                    }
                    sum
                })
            })
            .collect();
        let mut total = Seen::default();
        for handle in handles {
            total.add(handle.join().unwrap());
        }
        total
    });
    let n = many as usize;
    assert!(total.brought > 100 * many, "{} experts came beside {} x 700 orders", total.brought, many);
    assert!(total.early > 100 * n, "{} rounds were looked at before they were through across {n} runs", total.early);
    assert!(
        total.gave_way > 100 * n && total.stayed > 100 * n && total.forgot > 20 * n,
        "{} experts gave way to {n} x 700 orders, {} of them on the card's own word, and {} stayed beside them",
        total.gave_way, total.forgot, total.stayed,
    );
    assert!(total.outgrown > 3 * n, "{} experts gave way to a chat's own keys across {n} runs", total.outgrown);
    assert!(total.others > 20 * total.two_boards || total.two_boards == 0, "{} orders for the other board alone across {} two-board runs", total.others, total.two_boards);
    assert!(total.waited > 10 * total.first_of_two || total.first_of_two == 0, "{} orders while a group waited across {} first-board runs", total.waited, total.first_of_two);
}

/// `at`: a single board, or the first or second of two.
fn orders_of(seed: u64, (at, of): (usize, usize)) -> Seen {
    let mut board = Board::new(0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(seed), at, of);
    while board.orders.len() < 700 {
        board.step(true);
    }
    let brought = board.cards[0].through / 20;
    let Card { gave_way, stayed, forgot, outgrown, .. } = board.cards[0];
    assert!(of == 2 || board.others == 0, "seed {seed}: {} orders for another board on a single board", board.others);
    assert!((at, of) == (0, 2) || board.waited == 0, "seed {seed}: {} orders waited for a parked group on ({at}, {of})", board.waited);
    let seen = Seen {
        brought,
        early: board.early,
        gave_way,
        stayed,
        forgot,
        outgrown,
        others: board.others,
        waited: board.waited,
        two_boards: usize::from(of == 2),
        first_of_two: usize::from((at, of) == (0, 2)),
    };
    // Two chats that read nothing more: what they like stays here.
    let long = board.missed.len();
    while board.missed.len() < long + 1500 || board.prompt.is_some() || board.parked.is_some() {
        board.step(false);
    }
    let last: usize = board.missed[board.missed.len() - 100..].iter().sum();
    assert_eq!(last, 0, "of what they always use the last hundred rounds missed so many");
    // Some experts are always on their way.
    let lent = board.cards[0].in_lent();
    assert!(lent > LENT * 3 / 4, "{lent} experts lie where no prompt works any more");
    let first = &board.cards[0];
    let beyond = |keys: &&Beyond| keys.words >= board.words[keys.slot] + 5;
    let missing = first.keys.iter().filter(beyond).filter(|keys| !first.directory.contains(&i32::from(keys.place))).count();
    assert!(missing <= 4, "{missing} places behind the chats' keys are empty, of {:?} beside {:?}", first.keys, board.words);
    seen
}

/// A writer may recall space lent from its own keys between pieces of a neighbour's
/// group. The next piece still needs the bank's tag (kernels/experts/bank.cuh, choose).
#[test]
fn a_writers_keys_leave_the_readers_bank_intact() {
    use crate::sweep_tests::{ask, desk_for, family_for, next};
    use model::{Family, Part, Wishes};

    let mut spoiled = vec![];
    for cards in [4, 8] {
        // g21: fixed, resident experts, directories and shares. Use the two-board test budget for eight.
        let bytes = if cards == 4 { 9_593_591_040 + 24_057_888_768 + 122_880 + 256 } else { 33_775_157_248 };
        let wishes = Wishes { chats: Some(3), longest: Some(Pos(524288)), pass: Some(Rows(32736)), ..Wishes::default() };
        let mut fit = family_for(cards).fit(bytes, &wishes).unwrap();
        let keeper = fit.parts.last().unwrap().keepers[0].clone();
        keeper.bind(Box::leak((0..22_020_096).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice())).unwrap();
        let mut desk = desk_for(cards, 3);
        desk.arrive(ask(32720, 1024), desk::Time(0)).unwrap();
        let first = next(&mut desk);
        let (reader, ..) = prompt(&first, 0).unwrap();
        assert_eq!(reader.rows, Rows(32720));
        let edge = *keeper.places.keys.iter().filter(|k| k.slot != usize::from(reader.slot.0)).min_by_key(|k| k.words.abs_diff(32721)).unwrap();
        eprintln!("{cards} cards, {} places, {} loanable keys, writer {edge:?}", keeper.places.own.len(), keeper.places.keys.len());
        {
            // Between prompts, the host can lend any storage beyond this prefix.
            let mut board = keeper.lock().unwrap();
            board.account = Account::Host;
            board.lent.words[edge.slot] = edge.words;
            board.lend();
        }
        let part = &mut fit.parts[2];
        let mut room = vec![0; part.plan().letter as usize];
        let hand = part.m.hand.as_mut().unwrap();
        let tags = hand.bank.unwrap().tags();
        let mut opening = Letter::new(&mut room);
        hand.letter(&first, &mut opening);
        assert!(hand.clears());
        assert!(tags.iter().all(|tag| opening.parts().iter().any(|(to, _)| to.meets(*tag))));

        let writer = write(first.piece().0 + 1, edge.slot as u8, edge.words, 1);
        let mut beside = Letter::new(&mut room);
        assert!(hand.letter(&writer, &mut beside));
        assert!(hand.clears());
        if beside.parts().iter().any(|(to, _)| tags.iter().any(|tag| to.meets(*tag))) {
            spoiled.push((cards, edge));
        }
    }
    assert!(spoiled.is_empty(), "writer overwrote the reader's live tags on {spoiled:?}");
}

/// Three orders are in line, of two chats, and what they choose comes in pieces. Each is counted once, for its own chat, with all its rows and in the order of the rounds.
#[test]
fn what_rounds_in_line_choose_counts_once_each() {
    let here = first(LAYERS, &LEAST, PLACES as u64).unwrap();
    let mut keeper = Keeper::new(0, LAYERS, &here, pool().1, LEAST.to_vec(), 2);
    let mail: Mail = Box::leak((0..22_020_096).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice());
    keeper.bind(mail).unwrap();
    let mut dice = Dice(0x9e37_79b9_7f4a_7c15);
    // The first and the last have one place in the exchange: their numbers are eight apart.
    let rounds: [(u64, u8, usize); 4] = [(1 << 23 | 5, 0, 2), (1 << 23 | 6, 1, 1), (1 << 23 | 7, 0, 6), (1 << 23 | 13, 1, 3)];
    let chosen = rounds.map(|(_, _, rows)| (0..LAYERS.len() * rows).map(|_| std::array::from_fn(|_| dice.below(384) as u16)).collect::<Vec<[u16; 6]>>());
    let words = |k: usize| {
        let (piece, _, rows) = rounds[k];
        let at = 32 + 4092 * 12 + 2 * 4092 * 2560 + (piece as usize % 4 * 40 + LAYERS.start) * 36;
        let of = move |layer: usize, route: usize, chosen: &[[u16; 6]]| if route < 6 * rows { chosen[layer * rows + route / 6][route % 6] } else { 384 };
        (0..LAYERS.len() * 36).map(|n| (at + n, u32::from(of(n / 36, n % 36, &chosen[k])) | (piece as u32) << 9)).collect::<Vec<_>>()
    };
    let puts = |words: &[(usize, u32)]| words.iter().for_each(|&(at, word)| mail[at].store(word, Relaxed));
    let mut expected = Rule::new(LAYERS, 2);
    let mut heard = |keeper: &mut Keeper, new: &[usize]| {
        keeper.thinks().unwrap();
        new.iter().for_each(|&k| expected.seen(rounds[k].1.into(), &chosen[k], rounds[k].2));
        assert_eq!(keeper.board.get_mut().unwrap().rule.worth(), expected.worth());
    };
    let begins = |keeper: &Keeper, k: usize| (0..CARDS).for_each(|card| { keeper.begin(card, &write(rounds[k].0, rounds[k].1, 100, rounds[k].2)).unwrap(); });
    (0..3).for_each(|k| begins(&keeper, k));
    heard(&mut keeper, &[]);
    // All of the second and the third, and of the first all but one word: nobody comes before it.
    puts(&words(1));
    puts(&words(2));
    puts(&words(0)[1..]);
    heard(&mut keeper, &[]);
    puts(&words(0)[..1]);
    heard(&mut keeper, &[0, 1, 2]);
    heard(&mut keeper, &[]);
    for &(piece, slot, rows) in &rounds[..3] {
        (0..CARDS).for_each(|card| keeper.ended(card, &write(piece, slot, 100, rows)).unwrap());
    }
    // In the last one's place lies what the first one chose.
    begins(&keeper, 3);
    heard(&mut keeper, &[]);
    puts(&words(3)[..100]);
    heard(&mut keeper, &[]);
    puts(&words(3)[100..]);
    heard(&mut keeper, &[3]);
}

#[test]
fn a_round_that_is_through_and_has_not_said_what_it_chose_is_a_fault() {
    let here = first(LAYERS, &LEAST, PLACES as u64).unwrap();
    let keeper = Keeper::new(0, LAYERS, &here, pool().1, LEAST.to_vec(), 2);
    keeper.bind(Box::leak((0..22_020_096).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice())).unwrap();
    let (one, next) = (write(5, 0, 100, 2), write(6, 0, 101, 2));
    (0..CARDS).for_each(|card| { keeper.begin(card, &one).unwrap(); });
    (0..CARDS).for_each(|card| keeper.ended(card, &one).unwrap());
    keeper.thinks().unwrap();
    let why = keeper.begin(0, &next).err().unwrap();
    assert!(why.contains("has not come"), "{why}");
}

#[test]
fn a_card_cannot_end_orders_out_of_sequence() {
    let here = first(LAYERS, &LEAST, PLACES as u64).unwrap();
    let keeper = Keeper::new(0, LAYERS, &here, pool().1, LEAST.to_vec(), 2);
    let mail: Mail = Box::leak((0..22_020_096).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice());
    keeper.bind(mail).unwrap();
    let (one, two, three) = (write(10, 0, 100, 1), write(11, 0, 101, 1), write(12, 0, 102, 1));
    let log_round = |order: &Order| {
        for (n, word) in mail[room::log(&LAYERS, order.piece())].iter().enumerate() {
            let expert = if n % 36 < 6 { (n % 36) as u32 } else { EXPERTS as u32 };
            word.store(expert | ((order.piece().0 as u32) << 9), Relaxed);
        }
    };
    for order in [&one, &two] {
        (0..CARDS).for_each(|card| { keeper.begin(card, order).unwrap(); });
        log_round(order);
    }
    // Card 1 tries to end PieceNo(11) while PieceNo(10) is next.
    let why = keeper.ended(1, &two).expect_err("out-of-sequence end must fail");
    assert!(why.contains("PieceNo(11)") && why.contains("PieceNo(10)"), "fault must name both pieces: {why}");
    assert_eq!(keeper.lock().unwrap().ended[1], 0, "failed end must not change ended");
    // Cards 0, 2, 3 end PieceNo(10): PieceNo(10) must remain in line for card 1.
    for card in [0, 2, 3] {
        keeper.ended(card, &one).unwrap();
    }
    assert_eq!(keeper.lock().unwrap().line.front().unwrap().piece, PieceNo(10));
    // Now card 1 ends PieceNo(10) in sequence.
    keeper.ended(1, &one).unwrap();
    assert_eq!(keeper.lock().unwrap().ended, [1, 1, 1, 1]);
    // Card 1 tries to end PieceNo(10) again while PieceNo(11) is next (cannot regress ended).
    let why = keeper.ended(1, &one).expect_err("duplicate older end must fail");
    assert!(why.contains("PieceNo(10)") && why.contains("PieceNo(11)"), "fault must name both pieces: {why}");
    assert_eq!(keeper.lock().unwrap().ended[1], 1);
    // Card 0 begins PieceNo(12), card 1 ends PieceNo(11), then card 1 tries to end PieceNo(12) before beginning it.
    keeper.begin(0, &three).unwrap();
    keeper.ended(1, &two).unwrap();
    let why = keeper.ended(1, &three).expect_err("ending an order this card has not begun must fail");
    assert!(why.contains("PieceNo(12)"), "fault must name piece: {why}");
    assert_eq!(keeper.lock().unwrap().ended[1], 2);
    // Repeating PieceNo(11) when card 1 has nothing further begun must also fail without touching ended.
    let why = keeper.ended(1, &two).expect_err("duplicate end past begun must fail");
    assert!(why.contains("PieceNo(11)"), "fault must name piece: {why}");
    assert_eq!(keeper.lock().unwrap().ended[1], 2);
}

#[test]
fn a_whole_layer_keeps_its_experts() {
    // The first of two layers has them all, the second one ten, and its chat uses seven others all the time.
    let here = vec![(0..384).collect(), (0..10).collect::<Vec<u16>>()];
    let mut keeper = Keeper::new(0, 0..2, &here, Places { lent: vec![], keys: vec![], own: 0..384 + 10 }, vec![0, 0], 1);
    let board = keeper.board.get_mut().unwrap();
    board.account = Account::Host;
    for round in 0..30 {
        board.rule.seen(0, &[[0, 1, 2, 3, 4, 5], std::array::from_fn(|k| 300 + (round + k as u16) % 7)], 1);
        board.decide();
        for card in 0..CARDS {
            while board.stock.take(card).is_some() {
                board.stock.landed(card);
            }
        }
        board.stock.ended(u64::MAX - 1);
    }
    board.decide();
    let directory = board.stock.directory();
    assert!(directory[..384].iter().all(|&place| place != -1));
    assert_eq!(directory[384..].iter().filter(|&&place| place != -1).count(), 10);
    assert!(directory[384 + 300..384 + 307].iter().all(|&place| place != -1));
}

/// What the first card's thread needs behind a round, with all forty layers, three chats and rounds of three rows. Of a chat's choices nine in ten are of its own 45 experts a layer, and those change slowly.
#[test]
#[ignore = "a time: run it alone on the machine that serves"]
fn how_long_the_account_takes_behind_a_round() {
    let least: Vec<u16> = (0..40).map(|layer| if layer < 20 { 121 } else { 0 }).collect();
    let here = first(0..40, &least, 5632).unwrap();
    let places = Places { lent: (0..741).collect(), keys: vec![], own: 741..741 + 5632 };
    let mut keeper = Keeper::new(0, 0..40, &here, places, least, 3);
    let board = keeper.board.get_mut().unwrap();
    board.account = Account::Host;
    board.stock.open(|_| false);
    let mut dice = Dice(0x9e37_79b9_7f4a_7c15);
    let mut likes: Vec<Vec<u16>> = (0..40).map(|_| (0..45).map(|_| dice.below(384) as u16).collect()).collect();
    let (mut seen, mut decided) = (vec![], vec![]);
    for round in 0..3000 {
        likes[round % 40][dice.below(45)] = dice.below(384) as u16;
        let chosen: Vec<[u16; 6]> = likes.iter().flat_map(|likes| [likes; 3]).map(|likes| std::array::from_fn(|_| if dice.below(10) == 0 { dice.below(384) as u16 } else { likes[dice.below(45)] })).collect();
        let start = std::time::Instant::now();
        board.rule.seen(0, &chosen, 3);
        let middle = std::time::Instant::now();
        board.decide();
        decided.push(middle.elapsed());
        seen.push(middle - start);
        for card in 0..CARDS {
            for _ in 0..12 {
                if board.stock.take(card).is_some() {
                    board.stock.landed(card);
                }
            }
        }
        board.stock.ended(u64::MAX - 1);
    }
    for (what, mut times) in [("what it chose", seen), ("who comes and who goes", decided)] {
        times.sort_unstable();
        println!("{what}: {:?} in the middle, {:?} one in a hundred", times[1500], times[2970]);
    }
}

#[test]
fn round_log_stays_distinct_after_23_bit_wrap() {
    // 23-bit Log tag wraps to 0 at PieceNo(1 << 23) = 8,388,608 (~11.6-23.3 h at 100-200 orders/s),
    // which used to match zero-initialized or stale host mailbox words before the card wrote anything.
    let here = first(LAYERS, &LEAST, PLACES as u64).unwrap();
    let keeper = Keeper::new(0, LAYERS, &here, pool().1, LEAST.to_vec(), 2);
    let mail: Mail = Box::leak((0..22_020_096).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice());
    keeper.bind(mail).unwrap();

    // Only real experts (< EXPERTS) and the "no route" marker (EXPERTS) are accepted.
    assert_eq!(room::logged(0, PieceNo(0)), Some(0));
    assert_eq!(room::logged(EXPERTS as u32, PieceNo(0)), Some(EXPERTS as u16));
    assert_eq!(room::logged(EXPERTS as u32 + 1, PieceNo(0)), None);
    assert_eq!(room::logged(511, PieceNo(0)), None);

    let wrapped = write(1 << 23, 0, 100, 2);
    let before = keeper.lock().unwrap().rule.worth().to_vec();
    (0..CARDS).for_each(|card| {
        keeper.begin(card, &wrapped).unwrap();
    });
    keeper.thinks().unwrap();
    assert_eq!(keeper.lock().unwrap().rounds.len(), 1);
    assert_eq!(keeper.lock().unwrap().rule.worth(), before.as_slice());

    // Once card 0 writes the wrapped round's log, it is thought through and its lane is cleared to empty.
    for (n, word) in mail[room::log(&LAYERS, wrapped.piece())].iter().enumerate() {
        let expert = if n % 36 < 2 * PICKS { (n % EXPERTS) as u32 } else { EXPERTS as u32 };
        word.store(expert | ((wrapped.piece().0 as u32) << 9), Relaxed);
    }
    keeper.thinks().unwrap();
    (0..CARDS).for_each(|card| {
        keeper.ended(card, &wrapped).unwrap();
    });
    let after_first = keeper.lock().unwrap().rule.worth().to_vec();
    assert_eq!(keeper.lock().unwrap().rounds.len(), 0);
    assert_ne!(after_first, before);

    // Reusing the same lane with the same 23-bit tag must not read the previous round's log.
    let again = write(2 << 23, 0, 102, 2);
    (0..CARDS).for_each(|card| {
        keeper.begin(card, &again).unwrap();
    });
    keeper.thinks().unwrap();
    assert_eq!(keeper.lock().unwrap().rounds.len(), 1);
    assert_eq!(keeper.lock().unwrap().rule.worth(), after_first.as_slice());
}

/// `Runner::lay_with` calls `part.host_loaded` (`Keeper::bind`) before `Runner::warm` runs
/// `Part::blank` on every `recorded()` write shape, then `Part::warmed` clears all warm-up
/// tags from `room::log`, `Bells`, `Answered`, and `Here`. During serving, `Board::end`
/// clears each finished write round's 26-bit turn tag via CAS so later orders 2^26 rounds
/// ahead never collide with stale `Bells`/`Answered`/`Here`, while leaving newer in-flight
/// orders and `BROKEN` untouched.
#[test]
fn warm_blank_rounds_keep_log_and_mailbox_distinct_from_real_orders() {
    use model::{Part, numbers};

    let mut fit = crate::one_board_tests::fit(4, 1, 65_536);
    let keeper = fit.parts.last().unwrap().keepers[0].clone();
    let mail: Mail = Box::leak((0..22_020_096).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice());
    let mailbox_number = |turn: u32, layer: u32| turn.wrapping_mul(64).wrapping_add(layer).wrapping_add(1);
    let write_round_tags = |turn: u32, layer: u32| {
        let number = mailbox_number(turn, layer);
        for word in &mail[room::BELLS..room::BELLS + 4] {
            word.store(number, Relaxed);
        }
        for word in mail[room::ANSWERED..].iter().step_by(room::APART).take(room::WAITING) {
            word.store(number, Relaxed);
        }
        for word in &mail[4..8] {
            word.store(number, Relaxed);
        }
        number
    };

    // Step 1 of Runner::lay_with: host_loaded -> Keeper::bind clears all four log lanes to EMPTY.
    keeper.bind(mail).unwrap();

    // Step 2 of Runner::lay_with: Runner::warm runs Part::blank for every recorded() Job::Write shape.
    let mut blank_turns = Vec::new();
    for shape in fit.parts[0].recorded() {
        let mut room_buf = vec![0u8; fit.parts[0].plan().letter as usize];
        let mut letter = Letter::new(&mut room_buf);
        fit.parts[0].blank(&shape, &mut letter);
        let turn_spot = fit.parts[0].m.turn;
        let &(area, begin) = letter
            .parts()
            .iter()
            .find(|(s, _)| s.on == turn_spot.on && s.at <= turn_spot.at && turn_spot.end() <= s.end())
            .expect("Part::blank writes m.turn");
        let off = begin + (turn_spot.at - area.at) as usize;
        let turn = numbers(&room_buf[off..off + 4]).next().unwrap() as u32;
        blank_turns.push(turn);
        // Simulate Card 0's ExpertsHostSix log store and mailbox bells/answers during warm().
        for (n, word) in mail[room::log(&keeper.layers, PieceNo(u64::from(turn)))].iter().enumerate() {
            let expert = if n % 36 < 6 { (n % 6) as u32 } else { EXPERTS as u32 };
            word.store(expert | (turn << 9), Relaxed);
        }
        write_round_tags(turn, 0);
    }
    assert!(!blank_turns.is_empty());

    // Step 3 of Runner::warm: Part::warmed clears warm-up log and mailbox tags on every card.
    for part in &mut fit.parts {
        part.warmed().unwrap();
    }

    let k = (blank_turns.len() - 1) as u64;
    let log_piece = PieceNo((1u64 << 23) - 1 - k);
    assert!(
        room::logged(mail[room::log(&keeper.layers, log_piece)][0].load(Relaxed), log_piece).is_none(),
        "warm-up log tag survived Part::warmed"
    );
    let warm_bell_piece = ((1u64 << 26) - 1 - k) as u32;
    let warm_target = mailbox_number(warm_bell_piece, 0);
    assert!(mail[room::BELLS..room::BELLS + 4].iter().all(|w| w.load(Relaxed) == 0 && w.load(Relaxed) != warm_target));
    assert!(mail[room::ANSWERED..].iter().step_by(room::APART).take(room::WAITING).all(|w| w.load(Relaxed) == 0 && w.load(Relaxed) != warm_target));
    assert!(mail[4..8].iter().all(|w| w.load(Relaxed) == 0 && w.load(Relaxed) != warm_target));

    // Real order PieceNo(1) vs wrapped PieceNo(1 + 2^26): finishing PieceNo(1) clears its 26-bit tags.
    let first_order = write(1, 0, 100, 1);
    (0..CARDS).for_each(|card| {
        keeper.begin(card, &first_order).unwrap();
    });
    for (n, word) in mail[room::log(&keeper.layers, first_order.piece())].iter().enumerate() {
        let expert = if n % 36 < 6 { (n % 6) as u32 } else { EXPERTS as u32 };
        word.store(expert | ((first_order.piece().0 as u32) << 9), Relaxed);
    }
    let first_num = write_round_tags(1, 0);
    assert_eq!(first_num, mailbox_number(1u32.wrapping_add(1u32 << 26), 0));
    (0..CARDS).for_each(|card| keeper.ended(card, &first_order).unwrap());
    assert!(mail[room::BELLS..room::BELLS + 4].iter().all(|w| w.load(Relaxed) == 0));
    assert!(mail[room::ANSWERED..].iter().step_by(room::APART).take(room::WAITING).all(|w| w.load(Relaxed) == 0));
    assert!(mail[4..8].iter().all(|w| w.load(Relaxed) == 0));

    // Finishing an older in-flight round must not disturb a newer in-flight round's tags or BROKEN.
    let second = write(2, 0, 101, 1);
    let third = write(3, 0, 102, 1);
    for order in [&second, &third] {
        (0..CARDS).for_each(|card| {
            keeper.begin(card, order).unwrap();
        });
        for (n, word) in mail[room::log(&keeper.layers, order.piece())].iter().enumerate() {
            let expert = if n % 36 < 6 { (n % 6) as u32 } else { EXPERTS as u32 };
            word.store(expert | ((order.piece().0 as u32) << 9), Relaxed);
        }
    }
    let third_num = write_round_tags(3, 5);
    mail[room::ANSWERED].store(u32::MAX, Relaxed);
    (0..CARDS).for_each(|card| keeper.ended(card, &second).unwrap());
    assert!(mail[room::BELLS..room::BELLS + 4].iter().all(|w| w.load(Relaxed) == third_num));
    assert_eq!(mail[room::ANSWERED].load(Relaxed), u32::MAX);
    assert!(mail[room::ANSWERED..].iter().step_by(room::APART).skip(1).take(room::WAITING - 1).all(|w| w.load(Relaxed) == third_num));
    assert!(mail[4..8].iter().all(|w| w.load(Relaxed) == third_num));
    (0..CARDS).for_each(|card| keeper.ended(card, &third).unwrap());
    assert!(mail[room::BELLS..room::BELLS + 4].iter().all(|w| w.load(Relaxed) == 0));
    assert_eq!(mail[room::ANSWERED].load(Relaxed), u32::MAX);
    assert!(mail[room::ANSWERED..].iter().step_by(room::APART).skip(1).take(room::WAITING - 1).all(|w| w.load(Relaxed) == 0));
}

/// A short prompt (`Order::Read` or `Order::Part` with `rows <= 6`) dispatches through
/// `Pass::six_layers` -> `ExpertsHostSix` + `LinksHostSettle` with `m.turn = order.piece().0`,
/// writing `room::log`, `Bells`, `Answered`, and `Here`. After all four cards end the order,
/// `Keeper` must clear both its 26-bit mailbox tags and its `room::log` lane so later orders
/// at `+2^23` / `+2^26` cannot collide with them.
#[test]
fn short_prompt_six_layers_clears_log_and_mailbox_tags() {
    use desk::{Ask, Chunk, Command, Desk, Draw, Question, Work};
    use doors::Launch;
    use model::{Part, Step, numbers};
    use units::{Rows, Time, Word};

    let mailbox_number = |turn: u32, layer: u32| turn.wrapping_mul(64).wrapping_add(layer).wrapping_add(1);
    let mut dirty = Vec::new();

    for cards in [4usize, 8] {
        let mut fit = crate::one_board_tests::fit(cards, 2, 65_536);
        let keepers = fit.parts.last().unwrap().keepers.clone();
        let mails: Vec<Mail> = (0..keepers.len())
            .map(|_| Box::leak((0..22_020_096).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice()) as Mail)
            .collect();
        for (keeper, &mail) in keepers.iter().zip(&mails) {
            keeper.bind(mail).unwrap();
        }
        for part in &mut fit.parts {
            part.warmed().unwrap();
        }

        // Ask a 3-token prompt so the desk emits a <= 6-row prompt order (not Order::Write).
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        desk.arrive(
            Ask {
                question: Question {
                    prompt: [Word(2581), Word(270), Word(9637)].into(),
                    most: Rows(4),
                    ends: [].into(),
                    draw: Draw::Greedy,
                    more: None,
                },
                alone: false,
                every_row: false,
            },
            Time(0),
        )
        .unwrap();
        let Some(Command::Pass(read_order)) = desk.next_pipeline(Time(0)) else {
            panic!("{cards} cards: expected short prompt order");
        };
        assert!(matches!(read_order, Order::Read { .. }), "{cards} cards: expected Order::Read");

        // Also build a 3-row Order::Part (as emitted when a short prompt is split beside a writer).
        let Order::Read { chunks, .. } = &read_order else { unreachable!() };
        let [Chunk::Read(prompt)] = &chunks[..] else { unreachable!() };
        let mut part_work = vec![None; cards / 4];
        part_work[cards / 4 - 1] = Some(Work { chunk: prompt.clone(), first: 0, end: 1, of: 2, assisted: false });
        let part_order = Order::Part {
            piece: PieceNo(read_order.piece().0 + 1),
            work: part_work,
            out: None,
            told_by: units::StageNo(0),
        };

        let cases: Vec<(&str, usize, &Order)> = if cards == 4 {
            vec![("4-card Order::Read", 0, &read_order), ("4-card Order::Part", 0, &part_order)]
        } else {
            vec![
                ("8-card board 0 Order::Read", 0, &read_order),
                ("8-card board 1 Order::Read", 1, &read_order),
                ("8-card board 1 Order::Part", 1, &part_order),
            ]
        };

        for (label, board, order) in cases {
            let keeper = &keepers[board];
            let mail = mails[board];
            let lead = board * 4;
            let shape = fit.parts[lead].shape(order);
            let steps = fit.parts[lead].steps(&shape);
            let host_six = steps
                .iter()
                .filter(|s| matches!(s, Step::Run(Launch::ExpertsHostSix(_))))
                .count();
            let host_settle = steps
                .iter()
                .filter(|s| matches!(s, Step::Run(Launch::LinksHostSettle(_) | Launch::LinksHostSettleTap(_))))
                .count();
            assert!(
                host_six > 0 && host_settle == host_six,
                "{label}: short prompt must run ExpertsHostSix + LinksHostSettle (got {host_six}/{host_settle})"
            );

            // On board 1 (which has no Engram table binding), run Share::letter directly to verify m.turn.
            let turn = if board == 1 {
                let mut letter_buf = vec![0u8; fit.parts[lead].plan().letter as usize];
                let mut letter = Letter::new(&mut letter_buf);
                fit.parts[lead].letter(order, &mut letter);
                let turn_spot = fit.parts[lead].m.turn;
                let &(area, begin) = letter
                    .parts()
                    .iter()
                    .find(|(s, _)| s.on == turn_spot.on && s.at <= turn_spot.at && turn_spot.end() <= s.end())
                    .expect("Share::letter must write m.turn for short prompt");
                let off = begin + (turn_spot.at - area.at) as usize;
                let got = numbers(&letter_buf[off..off + 4]).next().unwrap() as u32;
                assert_eq!(got, order.piece().0 as u32);
                for card in 1..CARDS {
                    keeper.begin(card, order).unwrap();
                }
                got
            } else {
                for card in 0..CARDS {
                    keeper.begin(card, order).unwrap();
                }
                order.piece().0 as u32
            };

            // Simulate GPU writes during ExpertsHostSix / HostSettle and Card 0's prompt-end copy to LEFT.
            let last_layer = (keeper.layers.end - 1) as u32;
            let num = mailbox_number(turn, last_layer);
            for word in &mail[room::BELLS..room::BELLS + 4] {
                word.store(num, Relaxed);
            }
            for word in mail[room::ANSWERED..].iter().step_by(room::APART).take(room::WAITING) {
                word.store(num, Relaxed);
            }
            for word in &mail[4..8] {
                word.store(num, Relaxed);
            }
            for (n, word) in mail[room::log(&keeper.layers, order.piece())].iter().enumerate() {
                let expert = if n % 36 < 3 * PICKS { (n % 6) as u32 } else { EXPERTS as u32 };
                word.store(expert | (turn << 9), Relaxed);
            }
            let current_dir = keeper.lock().unwrap().stock.directory().to_vec();
            let [dir_slot, hist_slot] = room::left(&keeper.layers, order.piece());
            for (word, &place) in mail[dir_slot].iter().zip(&current_dir) {
                word.store(place as u32, Relaxed);
            }
            for word in &mail[hist_slot] {
                word.store(0, Relaxed);
            }

            // All four cards finish the short prompt order.
            for card in 0..CARDS {
                keeper.ended(card, order).unwrap();
            }
            keeper.thinks().unwrap();

            let bells_left = mail[room::BELLS..room::BELLS + 4].iter().any(|w| w.load(Relaxed) == num);
            let answered_left = mail[room::ANSWERED..]
                .iter()
                .step_by(room::APART)
                .take(room::WAITING)
                .any(|w| w.load(Relaxed) == num);
            let here_left = mail[4..8].iter().any(|w| w.load(Relaxed) == num);
            let wrapped_log = PieceNo(order.piece().0 + (1u64 << 23));
            let stale_log = room::logged(mail[room::log(&keeper.layers, wrapped_log)][0].load(Relaxed), wrapped_log);
            let wrapped_bell_collides = num == mailbox_number(turn.wrapping_add(1u32 << 26), last_layer);

            if bells_left || answered_left || here_left || stale_log.is_some() {
                dirty.push(format!(
                    "{label} ({:?}): bells_left={bells_left}, answered_left={answered_left}, here_left={here_left}, stale_log_at_+2^23={stale_log:?}, collides_at_+2^26={wrapped_bell_collides}",
                    order.piece(),
                ));
            }
        }
    }

    assert!(
        dirty.is_empty(),
        "short prompt (rows <= 6) ran ExpertsHostSix/HostSettle but Keeper left mailbox/log tags dirty:\n{}",
        dirty.join("\n")
    );
}

/// On eight cards with three orders in line (`Write`, short `Part`, `Write`) and a chat leaving
/// behind the first half of a split short prompt, each board clears only its own mail, never
/// disturbs a newer in-flight order's tags or log lane, and `round::order_runs_six` matches the
/// actual emission of `ExpertsHostSix`.
#[test]
fn eight_card_three_in_line_and_mid_prompt_departure_clear_own_board_only() {
    use desk::{Ask, Chunk, Command, Desk, Draw, Question, Work};
    use doors::Launch;
    use model::{Part, Step};
    use units::{Rows, Time, Word};

    let mailbox_number = |turn: u32, layer: u32| turn.wrapping_mul(64).wrapping_add(layer).wrapping_add(1);
    let mut fit = crate::one_board_tests::fit(8, 2, 65_536);
    let keepers = fit.parts.last().unwrap().keepers.clone();
    let mails: Vec<Mail> = (0..2)
        .map(|_| Box::leak((0..22_020_096).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice()) as Mail)
        .collect();
    for (keeper, &mail) in keepers.iter().zip(&mails) {
        keeper.bind(mail).unwrap();
    }
    for part in &mut fit.parts {
        part.warmed().unwrap();
    }

    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    desk.arrive(
        Ask {
            question: Question {
                prompt: [Word(2581), Word(270), Word(9637)].into(),
                most: Rows(4),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        },
        Time(0),
    )
    .unwrap();
    let Some(Command::Pass(Order::Read { chunks, .. })) = desk.next_pipeline(Time(0)) else {
        panic!("expected short prompt");
    };
    let [Chunk::Read(short_prompt)] = &chunks[..] else { unreachable!() };
    let mut long_prompt = short_prompt.clone();
    long_prompt.words = [Word(2581); 16].into();
    long_prompt.rows = Rows(16);

    // Three orders in line: Write (piece 10), split short Part on board 0 only (piece 11, chat leaves before part 2),
    // and Write (piece 12). Also check agreement with ExpertsHostSix for a >6-row prompt on board 0.
    let w1 = write(10, 0, 100, 2);
    let p_half = Order::Part {
        piece: PieceNo(11),
        work: vec![Some(Work { chunk: short_prompt.clone(), first: 0, end: 1, of: 2, assisted: false }), None],
        out: None,
        told_by: units::StageNo(0),
    };
    let w2 = write(12, 0, 102, 2);
    let p_long = Order::Read { piece: PieceNo(13), chunks: vec![Chunk::Read(long_prompt)] };

    for order in [&w1, &p_half, &w2, &p_long] {
        for board in 0..2 {
            let lead = &fit.parts[board * 4];
            let shape = lead.shape(order);
            let steps = lead.steps(&shape);
            let has_host_six = steps.iter().any(|s| matches!(s, Step::Run(Launch::ExpertsHostSix(_))));
            assert_eq!(
                crate::round::order_runs_six(order, board, &keepers[board].layers),
                has_host_six,
                "board {board} {:?}: order_runs_six disagreed with ExpertsHostSix emission",
                order.piece()
            );
        }
    }

    // Begin all three orders in line on both boards.
    for order in [&w1, &p_half, &w2] {
        for keeper in &keepers {
            for card in 0..CARDS {
                keeper.begin(card, order).unwrap();
            }
        }
    }

    // Simulate GPU writes for all three orders in line:
    // Board 0 ran w1 (10), p_half (11), w2 (12); Board 1 ran w1 (10) and w2 (12), NOT p_half (11).
    let write_log = |board: usize, piece: PieceNo, rows: usize| {
        let turn = piece.0 as u32;
        for (n, word) in mails[board][room::log(&keepers[board].layers, piece)].iter().enumerate() {
            let expert = if n % 36 < rows * PICKS { (n % 6) as u32 } else { EXPERTS as u32 };
            word.store(expert | (turn << 9), Relaxed);
        }
    };
    let write_tags = |board: usize, piece: PieceNo| {
        let num = mailbox_number(piece.0 as u32, (keepers[board].layers.end - 1) as u32);
        for word in &mails[board][room::BELLS..room::BELLS + 4] {
            word.store(num, Relaxed);
        }
        for word in mails[board][room::ANSWERED..].iter().step_by(room::APART).take(room::WAITING) {
            word.store(num, Relaxed);
        }
        for word in &mails[board][4..8] {
            word.store(num, Relaxed);
        }
        num
    };

    // Write logs for all three in-flight orders on their lanes (10%4=2, 11%4=3, 12%4=0).
    write_log(0, w1.piece(), 2);
    write_log(0, p_half.piece(), 3);
    write_log(0, w2.piece(), 2);
    write_log(1, w1.piece(), 2);
    write_log(1, w2.piece(), 2);
    // Board 0's mailbox currently holds w2 (12); Board 1's currently holds w2 (12) as well.
    let b0_w2 = write_tags(0, w2.piece());
    let b1_w2 = write_tags(1, w2.piece());
    // Populate Board 0's LEFT slot for p_half's Card 0 copy.
    let b0_dir = keepers[0].lock().unwrap().stock.directory().to_vec();
    let [dir_slot, hist_slot] = room::left(&keepers[0].layers, p_half.piece());
    for (word, &place) in mails[0][dir_slot].iter().zip(&b0_dir) {
        word.store(place as u32, Relaxed);
    }
    for word in &mails[0][hist_slot] {
        word.store(0, Relaxed);
    }

    // Finish w1 (10) and p_half (11) while w2 (12) is still in flight; chat leaves so p_half's part 2 never comes.
    for order in [&w1, &p_half] {
        for keeper in &keepers {
            for card in 0..CARDS {
                keeper.ended(card, order).unwrap();
            }
        }
    }

    // Board 0's p_half log lane (piece 11) must be EMPTY, while w2's mailbox tags and log lane stay intact on both boards.
    assert!(room::logged(mails[0][room::log(&keepers[0].layers, p_half.piece())][0].load(Relaxed), p_half.piece()).is_none());
    assert!(mails[0][room::BELLS..room::BELLS + 4].iter().all(|w| w.load(Relaxed) == b0_w2));
    assert!(mails[1][room::BELLS..room::BELLS + 4].iter().all(|w| w.load(Relaxed) == b1_w2));
    assert!(room::logged(mails[0][room::log(&keepers[0].layers, w2.piece())][0].load(Relaxed), w2.piece()).is_some());
    assert!(room::logged(mails[1][room::log(&keepers[1].layers, w2.piece())][0].load(Relaxed), w2.piece()).is_some());

    // Now finish w2 (12) and let keepers think: all mailbox tags and all log lanes on both boards must be clear.
    for keeper in &keepers {
        for card in 0..CARDS {
            keeper.ended(card, &w2).unwrap();
        }
        keeper.thinks().unwrap();
    }
    for board in 0..2 {
        assert!(mails[board][room::BELLS..room::BELLS + 4].iter().all(|w| w.load(Relaxed) == 0));
        assert!(mails[board][room::ANSWERED..].iter().step_by(room::APART).take(room::WAITING).all(|w| w.load(Relaxed) == 0));
        assert!(mails[board][4..8].iter().all(|w| w.load(Relaxed) == 0));
        for piece in [w1.piece(), p_half.piece(), w2.piece()] {
            assert!(room::logged(mails[board][room::log(&keepers[board].layers, piece)][0].load(Relaxed), piece).is_none());
        }
    }
}
