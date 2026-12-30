// SPDX-License-Identifier: Apache-2.0
//! Chats with pictures at DeepSeek's desk, whose first board has a tower of its own. The cards are played here by three things that a tower and a gallery do on paper: a picture is made part
//! by part, its rows lie where the order says, and the first layer of a chunk takes them from there.
use desk::pictures::{Id, Named, Picture, is_cell};
use desk::*;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

const TOWER: Tower = Tower { gallery: Rows(16_384), part: Rows(222) };
/// The smallest gallery with which a chat can get on: a chunk has rows of pictures with 4,092 + 2 x 1,023 at most, and in front of the ring's end 1,023 can stay free.
const SMALL: Tower = Tower { gallery: Rows(7168), part: Rows(222) };

/// The desk that serves, with a tower or without.
#[derive(Clone, Debug)]
struct Seeing(DeepSeekV41, Option<Tower>);

impl Model for Seeing {
    type Memory = Memory;
    type Proposal = Drafts;
    fn sizes(&self) -> Sizes { self.0.sizes() }
    fn lag(&self) -> &[u8] { self.0.lag() }
    fn guesses_on(&self) -> bool { true }
    fn lends(&self) -> bool { self.0.lends() }
    fn tower(&self) -> Option<Tower> { self.1 }
    fn next_chunk(&self, reading: &Reading) -> Cut { Cut { save: None, ..self.0.next_chunk(reading) } }
    fn unused(&self) -> Memory { self.0.unused() }
    fn begin(&self, memory: &mut Memory, start: Start, saved: Option<Memory>) { self.0.begin(memory, start, saved) }
    fn ordered(&self, memory: &mut Memory, to: Pos, prompt: &Arc<[Word]>) { self.0.ordered(memory, to, prompt) }
    fn pick_up(&self, memory: &Memory, record: Option<&Record>, words: &[Word]) -> Option<Start> { self.0.pick_up(memory, record, words) }
    fn reach(&self) -> Rows { self.0.reach() }
}

struct Dice(u64);
impl Dice {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (((self.0 >> 32) * u64::from(n)) >> 32) as u32
    }
}

/// A picture of so many rows. What it shows is nothing to a desk.
fn picture(of: u8, rows: usize) -> Named {
    Named::new(Picture::with_rows(Id([of; 32]), 1, 1, rows, &[[of; 588]]).unwrap()).unwrap()
}

fn ask(prompt: Vec<Word>, pictures: Vec<Named>, most: u32) -> Ask {
    let more = talk::More::with_pictures(None, pictures);
    Ask { question: Question { prompt: prompt.into(), most: Rows(most), ends: [Word(1)].into(), draw: Draw::Greedy, more }, alone: false, every_row: false }
}

/// The first board on paper: whose row lies in each place of the gallery, and what the tower is at.
struct Board {
    gallery: Vec<Option<(Id, usize)>>,
    tower: Option<(Id, u8)>,
    looked: BTreeMap<Id, usize>,
}

impl Board {
    fn new(tower: Tower) -> Self {
        Self { gallery: vec![None; tower.gallery.0 as usize], tower: None, looked: BTreeMap::new() }
    }

    /// Carries out an order, and gives the pictures' rows of the chunk whose first layer it does.
    fn does(&mut self, order: &Order) -> usize {
        let entering = match order {
            Order::See { picture, place, part, of, .. } => {
                let id = picture.picture.id();
                if *part > 0 { assert_eq!(self.tower, Some((id, *part)), "the tower goes on with another picture") }
                assert!(part < of && u32::from(*of) <= 5);
                self.tower = (part + 1 < *of).then_some((id, part + 1));
                if self.tower.is_none() {
                    let place = *place as usize;
                    self.gallery[place..place + picture.picture.cells()].iter_mut().enumerate().for_each(|(row, at)| *at = Some((id, row)));
                    *self.looked.entry(id).or_default() += 1;
                }
                None
            }
            Order::Read { chunks, .. } => match &chunks[..] { [Chunk::Read(p)] => Some(p), _ => panic!("one prompt a pass") },
            Order::Part { work, .. } => work[0].as_ref().filter(|w| w.first == 0 && w.end > 0).map(|w| &w.chunk),
            Order::Write { .. } | Order::Guess { .. } => None,
        };
        entering.map_or(0, |p| self.reads(p))
    }

    fn reads(&self, p: &Prompt) -> usize {
        let mut rows = 0;
        for at in p.from.0..p.from.0 + p.rows.0 {
            let word = p.words[at as usize];
            let shown: Vec<_> = p.shown.iter().filter(|one| (one.at.0..one.at.0 + one.rows.0).contains(&at)).collect();
            assert_eq!(shown.len(), usize::from(is_cell(word)), "row {at}");
            let [one] = shown[..] else { continue };
            let (named, row) = p.pictures.iter().find_map(|named| Some((named, named.cell(word)?))).expect("a picture's row");
            assert_eq!((one.at.0 as usize + row, one.rows.0 as usize), (at as usize, named.picture.cells()));
            assert_eq!(self.gallery[one.place as usize + row], Some((named.picture.id(), row)), "row {at} of the prompt takes another row from the gallery");
            rows += 1;
        }
        // The programs of a round read up to six rows, and they know words alone.
        assert!(rows == 0 || p.rows.0 > 6);
        rows
    }
}

/// What comes of an order: words that go on for ever, and guesses that are right now and then.
fn said(order: &Order, dice: &mut Dice) -> Vec<Said<Drafts>> {
    let drafts = |dice: &mut Dice| {
        let words: Vec<_> = (0..5).map(|_| Word(1000 + dice.below(4))).collect();
        Drafts { chances: vec![Chance::of(0.9).unwrap(); 5], words, parents: vec![] }
    };
    match order {
        Order::Guess { .. } => vec![Said { words: vec![], drafts: drafts(dice), logs: None }],
        Order::Write { rounds, .. } => rounds.iter().map(|r| {
            assert!(r.words.iter().all(|word| !is_cell(*word)), "a guess that is a row of a picture");
            let kept = 1 + dice.below(r.rows.0) as usize;
            let words = r.words[1..kept].iter().copied().chain([Word(1000 + dice.below(4))]).collect();
            Said { words, drafts: drafts(dice), logs: None }
        }).collect(),
        _ => order.answers().iter().map(|_| Said { words: vec![Word(1000 + dice.below(4))], drafts: drafts(dice), logs: None }).collect(),
    }
}

/// Chats come, go on, share pictures and go, at any moment. Every row of a picture is taken from where it lies, every chat gets its answer, and nobody who writes waits for more than two
/// parts of anything.
#[test]
fn every_row_of_a_picture_comes_from_its_place() {
    let (mut again, mut over, mut beside, mut inside) = (0, 0, 0, 0);
    for seed in 1..=400u64 {
        let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let slots = 1 + dice.below(8) as u8;
        let tower = if seed % 2 == 0 { TOWER } else { SMALL };
        let mut desk = Desk::new(Seeing(DeepSeekV41::three_stages(), Some(tower)), Settings { slots, longest: Pos(60_000), company_us: 60_000_000 });
        let album: Vec<_> = (0..40).map(|n| picture(n + 1, [172, 184, 444, 602, 994, 1024][dice.below(6) as usize])).collect();
        let mut board = Board::new(tower);
        // Who is here: the prompt, its pictures and the words of the answer so far.
        let mut chats = BTreeMap::<ChatNo, (Vec<Word>, Vec<Named>, Vec<Word>)>::new();
        let mut ended = Vec::<(Vec<Word>, Vec<Named>)>::new();
        let mut line = VecDeque::<Order>::new();
        let mut parts = BTreeMap::<ChatNo, usize>::new();
        let (mut now, mut to_come) = (Time(0), 4 + dice.below(12));
        loop {
            while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
                let rows = board.does(&order);
                beside += usize::from(rows > 0 && !parts.is_empty());
                if let Order::Read { chunks, .. } = &order && let [Chunk::Read(p)] = &chunks[..] {
                    over += usize::from(p.shown.iter().any(|one| one.at < p.from));
                    inside += usize::from(p.start.is_some_and(|start| start.at() > Pos(0)) && p.shown.first().is_some_and(|one| one.at < p.from));
                }
                match &order {
                    Order::Write { rounds, .. } => drop(parts.insert(rounds[0].chat, 0)),
                    Order::See { .. } | Order::Part { .. } => for (chat, waits) in &mut parts {
                        *waits += 1;
                        assert!(*waits <= 2, "seed {seed}: {chat:?} waits for {waits} parts");
                    },
                    Order::Read { .. } | Order::Guess { .. } => {}
                }
                line.push_back(order);
            }
            now.0 += 1 + u64::from(dice.below(30_000));
            match dice.below(6) {
                0 if to_come > 0 => {
                    to_come -= 1;
                    let (mut prompt, mut pictures) = if !ended.is_empty() && dice.below(2) == 0 { ended[dice.below(ended.len() as u32) as usize].clone() } else { (vec![], vec![]) };
                    for _ in 0..1 + dice.below(4) {
                        let n = [3, 20, 300, 2500, 9000][dice.below(5) as usize];
                        let first = 2000 + dice.below(50_000);
                        prompt.extend((0..1 + dice.below(n)).map(|k| Word(first + k)));
                        if dice.below(3) > 0 {
                            let one = &album[dice.below(40) as usize];
                            prompt.extend(one.words());
                            if !pictures.contains(one) { pictures.push(one.clone()) }
                        }
                    }
                    prompt.extend([Word(3), Word(4)]);
                    if prompt.len() < 59_000 {
                        let no = desk.arrive(ask(prompt.clone(), pictures.clone(), 1 + dice.below(40)), now).unwrap();
                        chats.insert(no, (prompt, pictures, vec![]));
                    }
                }
                1 if dice.below(12) == 0 && !chats.is_empty() => {
                    let no = *chats.keys().nth(dice.below(chats.len() as u32) as usize).unwrap();
                    assert!(desk.leave(no));
                    chats.remove(&no);
                    parts.remove(&no);
                }
                _ => {
                    let Some(at) = line.iter().position(|o| matches!(o, Order::Guess { .. })).or((!line.is_empty()).then_some(0)) else {
                        if to_come == 0 { break }
                        continue;
                    };
                    let order = line.remove(at).unwrap();
                    for got in desk.done(order.piece(), said(&order, &mut dice)) {
                        let one = chats.get_mut(&got.chat).expect("words for who is not here");
                        one.2.extend(&got.words);
                        parts.entry(got.chat).or_insert(0);
                        if got.finish.is_some() {
                            let (mut prompt, pictures, answer) = chats.remove(&got.chat).unwrap();
                            parts.remove(&got.chat);
                            prompt.extend(answer);
                            ended.push((prompt, pictures));
                        }
                    }
                }
            }
        }
        assert!(chats.is_empty() && desk.is_idle(), "seed {seed}: {} chats wait for good", chats.len());
        again += board.looked.values().filter(|&&n| n > 1).count();
    }
    // All of it has happened: a picture that made room for others was looked at again, one lay over the edge of two passes, a chunk with pictures stood beside a writer, a chat went on inside
    // a picture.
    assert!(again > 50 && over > 50 && beside > 200 && inside > 5, "{again} {over} {beside} {inside}");
}

/// Two chats that show the same picture, and the first one's next question: the tower looks once.
#[test]
fn a_picture_that_is_there_is_not_looked_at_again() {
    let mut desk = Desk::new(Seeing(DeepSeekV41::three_stages(), Some(TOWER)), Settings { slots: 4, longest: Pos(8192), company_us: 0 });
    let (one, mut board, mut dice) = (picture(1, 994), Board::new(TOWER), Dice(7));
    let question = |first: u32| (0..100).map(|k| Word(first + k)).chain(one.words()).chain([Word(3), Word(4)]).collect::<Vec<_>>();
    let mut answered = |prompt: Vec<Word>| {
        desk.arrive(ask(prompt.clone(), vec![one.clone()], 5), Time(0)).unwrap();
        let (mut orders, mut whole) = (vec![], prompt);
        while let Some(Command::Pass(order)) = desk.next_pipeline(Time(0)) {
            board.does(&order);
            whole.extend(desk.done(order.piece(), said(&order, &mut dice)).into_iter().flat_map(|got| got.words));
            orders.push(order);
        }
        assert!(desk.is_idle());
        (orders, whole)
    };
    let looks = |orders: &[Order]| orders.iter().filter(|o| matches!(o, Order::See { .. })).count();
    let (orders, whole) = answered(question(5000));
    // Four parts in front of everything else, for one picture of 994 rows.
    assert!(looks(&orders) == 4 && orders[..4].iter().all(|o| matches!(o, Order::See { place: 0, of: 4, .. })));
    assert_eq!(looks(&answered(question(6000)).0), 0);
    let (orders, _) = answered(whole.into_iter().chain([Word(3), Word(9), Word(4)]).collect());
    assert_eq!(looks(&orders), 0);
    // It ends six words behind the picture, so it goes on a little before its end.
    let Order::Read { chunks, .. } = &orders[0] else { panic!("{:?}", orders[0]) };
    let Chunk::Read(p) = &chunks[0] else { panic!("a writer") };
    assert!(p.from > Pos(100) && p.rows < Rows(48), "{:?} {:?}", p.from, p.rows);
}

/// Without a picture the desk with a tower gives out the same orders as the one without, whatever happens.
#[test]
fn a_text_is_nothing_to_the_tower() {
    for seed in 1..=60u64 {
        let orders = |tower| {
            let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            let mut desk = Desk::new(Seeing(DeepSeekV41::three_stages(), tower), Settings { slots: 1 + dice.below(8) as u8, longest: Pos(60_000), company_us: 60_000_000 });
            let (mut now, mut all, mut line) = (Time(0), vec![], VecDeque::<Order>::new());
            for _ in 0..600 {
                while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
                    all.push(order.clone());
                    line.push_back(order);
                }
                now.0 += 1 + u64::from(dice.below(30_000));
                if dice.below(20) == 0 {
                    let first = 2000 + dice.below(50_000);
                    let n = [30, 1500, 9000, 40_000][dice.below(4) as usize];
                    let prompt = (0..1 + dice.below(n)).map(|k| Word(first + k)).collect();
                    desk.arrive(ask(prompt, vec![], 1 + dice.below(60)), now).unwrap();
                } else if let Some(order) = line.pop_front() {
                    desk.done(order.piece(), said(&order, &mut dice));
                }
            }
            all
        };
        let (with, without) = (orders(Some(TOWER)), orders(None));
        assert!(with.len() > 100 && with == without, "seed {seed}");
    }
}
