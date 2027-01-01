// SPDX-License-Identifier: Apache-2.0
//! A lone writer whose last stage guesses on. The text that comes out is known beforehand, so every word that reaches the chat can be compared with it, whatever
//! was guessed: rounds that keep any number of their guesses, a round begun early on a right or on a wrong word, a guess that comes too late, passages that say again
//! what stood before and whose rounds go out one behind the other, a second chat or a departure at any moment, and an end word anywhere.
use super::copy::Explicit;
use crate::*;
use std::collections::{BTreeMap, VecDeque};

const PROMPT: usize = 40;
const END: Word = Word(1);
/// What a card says of a round that stands on wrong words.
const VOID: Word = Word(77);
const WRONG: Word = Word(5);

/// What happened, and what the last stage was at then.
type Seen = BTreeMap<&'static str, u32>;

struct Dice(u64);
impl Dice {
    /// 0 to n - 1. Knuth's MMIX constants.
    fn roll(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

struct World<'a> {
    desk: Desk<Explicit>,
    dice: Dice,
    /// Prompt and answer, as they will have been written.
    tape: Vec<Word>,
    chat: ChatNo,
    open: bool,
    /// The second chat, while it is there.
    company: Option<ChatNo>,
    /// The words that the chat has got.
    got: Vec<Word>,
    /// What the first card has in line, and what the last stage's first card has. Each says what came of it in the order of its own line.
    line: VecDeque<Order>,
    guesses: VecDeque<Order>,
    /// Where the last round began on which the last stage was asked to guess on.
    asked: Option<usize>,
    /// The rounds in line that were begun early, and those that go on with a passage behind another of its rounds.
    early: Vec<PieceNo>,
    behind: Vec<PieceNo>,
    seen: &'a mut Seen,
}

impl World<'_> {
    fn text(&self, at: usize) -> Word {
        self.tape[at]
    }

    /// So many rows are right, and the next round begins behind them.
    fn rows(&self) -> usize {
        PROMPT + self.got.len() - 1
    }

    fn note(&mut self, what: &'static str) {
        *self.seen.entry(what).or_default() += 1;
    }

    /// Takes what the desk has to give out now.
    fn orders(&mut self, now: Time) {
        let alone = self.company.is_none();
        let mut before: Option<(Pos, [Word; 6])> = None;
        while let Some(Command::Pass(order)) = self.desk.next_pipeline(now) {
            match &order {
                Order::Guess { chat, from, words, .. } => {
                    assert!(alone && self.open && *chat == self.chat && before.is_none());
                    assert_eq!((from.0 as usize, words[0]), (self.rows(), self.text(self.rows())), "it guesses on behind words that are not the chat's");
                    before = Some((*from, *words));
                    self.asked = Some(from.0 as usize);
                    for pending in &self.line {
                        if let Order::Write { rounds, .. } = pending && rounds[0].chat == self.chat {
                            // spark_context and spark_attend replace the ring from the first input on.
                            // P needs all five draft keys immediately before the next guess.
                            assert!(rounds[0].from.0 >= from.0 + 5, "void round at {:?} replaced draft keys at {from:?}", rounds[0].from);
                        }
                    }
                    if self.line.iter().any(|o| o.answers() == [self.chat]) { self.note("asked while a wrong round is still on its way"); }
                    self.guesses.push_back(order);
                    continue;
                }
                Order::Write { rounds, .. } if rounds[0].chat == self.chat => {
                    let r = &rounds[0];
                    assert!(self.open);
                    if let Some((from, words)) = before.take() {
                        assert_eq!((from, &words[..]), (r.from, &r.words[..]), "the order behind a guess is its round");
                    }
                    let from = r.from.0 as usize;
                    // What the chat still has in line although nothing can come of it.
                    let void = self.line.iter().any(|o| matches!(o, Order::Write { rounds, .. } if rounds[0].chat == self.chat && rounds[0].words[0] != self.text(rounds[0].from.0 as usize)));
                    if from == self.rows() {
                        assert_eq!(r.words[0], self.text(from));
                    } else {
                        assert!(alone, "only a lone writer's round goes out before the one before it is back");
                        if self.asked == Some(self.rows()) {
                            assert_eq!(from, self.rows() + 6);
                            self.early.push(order.piece());
                            self.note("begun early");
                        } else {
                            assert!(from == self.rows() + 6 || from == self.rows() + 12);
                            self.behind.push(order.piece());
                            self.note(if void { "a passage goes on beside a wrong round" } else { "a passage goes on" });
                        }
                    }
                }
                _ => (),
            }
            assert!(before.is_none(), "a guess without its round");
            if self.open && Overlap::of(&order).is_some() {
                self.note("shared read beside writer");
            }
            self.line.push_back(order);
        }
        assert!(before.is_none(), "a guess without its round");
        assert!(self.line.len() <= 3 && self.guesses.len() <= 1, "{} orders in line, {} guesses", self.line.len(), self.guesses.len());
        if self.line.len() == 3 && !self.guesses.is_empty() { self.note("three orders and a guess"); }
        // Behind a passage that ended otherwise the chat waits until all of its rounds are back.
        if self.open && alone && !self.got.is_empty() && self.behind.is_empty() {
            let right = |o: &Order| matches!(o, Order::Write { rounds, .. } if rounds[0].from.0 as usize == self.rows() && rounds[0].words[0] == self.text(self.rows()));
            let at = self.line.iter().rposition(right).expect("the right round waits for something");
            assert!(self.line.len() - at <= 2, "more than one round behind the right one");
        }
    }

    /// Guesses for the places behind `at`: so many, and right up to some place.
    fn drafts(&mut self, at: usize, count: u64) -> Drafts {
        let right = self.dice.roll(7);
        let words: Vec<Word> = (0..count).map(|k| if k < right { self.text(at + 1 + k as usize) } else { WRONG }).collect();
        let low = self.dice.roll(8) == 0;
        let chances = words.iter().map(|_| Chance::of(if low { 0.1 } else { 0.9 }).unwrap()).collect();
        Drafts { words, chances, parents: vec![] }
    }

    /// The last stage's first card, or the first card, says what came of its oldest order.
    fn answer(&mut self, guess: bool) {
        let order = if guess { self.guesses.pop_front() } else { self.line.pop_front() }.unwrap();
        let said = match &order {
            Order::Guess { from, .. } => {
                let drafts = self.drafts(from.0 as usize + 5, 5);
                if self.rows() != from.0 as usize { self.note("guessed too late"); }
                vec![Said { words: vec![], drafts, logs: None }]
            }
            Order::Write { rounds, .. } if rounds[0].chat == self.chat => {
                let r = &rounds[0];
                let early = self.early.iter().position(|p| *p == order.piece()).map(|k| self.early.remove(k)).is_some();
                let behind = self.behind.iter().position(|p| *p == order.piece()).map(|k| self.behind.remove(k)).is_some();
                let right = self.open && r.from.0 as usize == self.rows() && r.words[0] == self.text(self.rows());
                let words = if right {
                    let next = |k: usize| self.text(r.from.0 as usize + 1 + k);
                    let kept = r.words[1..].iter().enumerate().take_while(|(k, w)| **w == next(*k)).count();
                    (0..=kept).map(next).collect()
                } else {
                    vec![VOID; 1 + self.dice.roll(r.rows.0.into()) as usize]
                };
                if early {
                    self.note(if !self.open { "early for a chat that has left" } else if right { "early and right" } else { "early and wrong" });
                }
                if behind {
                    self.note(if right { "a passage went on" } else { "a passage ended otherwise" });
                }
                let count = [5, 5, 5, 3, 0][self.dice.roll(5) as usize];
                let drafts = self.drafts(r.from.0 as usize + words.len(), count);
                vec![Said { words, drafts, logs: None }]
            }
            // The second chat, and the first word of the first one.
            _ => order.answers().iter().map(|chat| {
                let words = vec![if *chat == self.chat { self.text(PROMPT) } else { WRONG }];
                Said { words, drafts: self.drafts(PROMPT, 5), logs: None }
            }).collect(),
        };
        for got in self.desk.done(order.piece(), said) {
            if self.company == Some(got.chat) && got.finish.is_some() {
                self.company = None;
            }
            if got.chat == self.chat {
                assert!(self.open);
                for w in got.words {
                    assert_eq!(w, self.text(PROMPT + self.got.len()), "word {} of the answer", self.got.len());
                    self.got.push(w);
                }
                self.open = got.finish.is_none();
                if !self.open { self.note("ended"); }
            }
        }
    }
}

/// Words that come once each, and here and there a passage that stood before, with an end word at `end`.
fn tape(dice: &mut Dice, end: usize) -> Vec<Word> {
    let mut words: Vec<Word> = (0..PROMPT as u32).map(|at| Word(1000 + at)).collect();
    while words.len() < end + 40 {
        let at = words.len();
        if dice.roll(20) == 0 {
            let from = dice.roll(at as u64 - 8) as usize;
            // It may run into itself, as the lines of a table do.
            for k in from..from + 9 + dice.roll(45) as usize { words.push(words[k]); }
        } else {
            words.push(Word(1000 + at as u32));
        }
    }
    words[end] = END;
    words
}

fn ask(prompt: Vec<Word>, most: u32) -> Ask {
    Ask { question: Question { prompt: prompt.into(), most: Rows(most), ends: [END].into(), draw: Draw::Greedy, more: None }, alone: false, every_row: false }
}

#[test]
fn what_is_guessed_never_reaches_the_answer() {
    std::thread::scope(|all| {
        for (boards, guesses_on) in [(2, false), (2, true), (3, true)] {
            all.spawn(move || courses(boards, guesses_on));
        }
    });
}

fn courses(boards: usize, guesses_on: bool) {
    let mut seen = Seen::new();
    for seed in 0..21_000 {
        let mut dice = Dice(seed);
        let long = seed >= 20_000;
        let longest = if long { Pos(32768) } else { Pos(512) };
        let desk = Desk::new(Explicit::on(boards, guesses_on), Settings { slots: 2, longest, company_us: 0 });
        let end = PROMPT + 1 + dice.roll(120) as usize;
        let tape = tape(&mut dice, end);
        let mut w = World {
            desk, dice, tape, chat: ChatNo(1), open: true, company: None, got: vec![], line: VecDeque::new(), guesses: VecDeque::new(), asked: None, early: vec![], behind: vec![],
            seen: &mut seen,
        };
        let most = 1 + w.dice.roll(90) as u32;
        let prompt = (0..PROMPT).map(|i| w.text(i)).collect();
        assert_eq!(w.desk.arrive(ask(prompt, most), Time(0)), Ok(w.chat));
        let (second, departs) = (w.dice.roll(60), w.dice.roll(80));
        let mut step = 0;
        loop {
            let now = Time(1000 * step);
            w.orders(now);
            if step == second {
                if !w.early.is_empty() && w.open { w.note("a second chat beside an early round"); }
                w.company = Some(w.desk.arrive(ask(vec![Word(7); if long { 30000 } else { 9 }], 1 + w.dice.roll(3) as u32), now).unwrap());
                w.orders(now);
            }
            if long && seed % 2 == 0 && step == second + seed % 37 && let Some(chat) = w.company.take() {
                assert!(w.desk.leave(chat));
                w.orders(now);
            }
            if step == departs && w.open && !w.got.is_empty() {
                if !w.early.is_empty() { w.note("left beside an early round"); }
                assert!(w.desk.leave(w.chat));
                w.open = false;
                w.orders(now);
            }
            step += 1;
            match (w.guesses.is_empty(), w.line.is_empty()) {
                (true, true) if step > second.max(departs) => break,
                (true, true) => continue,
                (false, true) => w.answer(true),
                (true, false) => w.answer(false),
                // On the last stage a guess is always before its round. But two threads say so.
                (false, false) => {
                    let first = w.dice.roll(8) != 0;
                    w.answer(first);
                }
            }
        }
        assert!(!w.open, "seed {seed}: the writer stalled");
        assert!(w.desk.is_idle(), "seed {seed}: something is left over");
    }
    let of = |what| seen.get(what).copied().unwrap_or(0);
    // Two boards have two rounds in line, and one more only where that was begun early. And the last one never answers for the first.
    let three = ["shared read beside writer", "a passage goes on beside a wrong round"];
    let early = ["begun early", "early and right", "early and wrong", "guessed too late", "a second chat beside an early round", "left beside an early round", "early for a chat that has left",
        "asked while a wrong round is still on its way"];
    let always = ["a passage goes on", "a passage went on", "a passage ended otherwise", "ended"];
    let looked = three.map(|what| (what, boards == 3)).into_iter().chain(early.map(|what| (what, guesses_on))).chain(always.map(|what| (what, true)));
    for (what, happens) in looked {
        assert!(if happens { of(what) > 100 } else { of(what) == 0 }, "{boards} boards, guesses on: {guesses_on}: {what}: {} times, in {seen:?}", of(what));
    }
    assert_eq!(of("three orders and a guess") > 0, guesses_on);
}

// The prompt has wrapped the ring. Its last word and the checked prefix
// straddle the next multiple of sixteen where the slot can be picked up.
const WRAPPED: usize = 509;

fn pass(d: &mut Desk<Explicit>) -> Order {
    let Some(Command::Pass(order)) = d.next_pipeline(Time(3)) else { panic!("stalled") };
    order
}

fn told(words: &[Word]) -> Vec<Said> {
    vec![Said { words: words.to_vec(), drafts: Drafts::default(), logs: None }]
}

// Leave at this boundary, then queue a continuation containing even the
// unverified words. Only the confirmed text can be in the kept record.
fn resume(mut d: Desk<Explicit>, checked: &[Word], pending: &[PieceNo]) {
    let first = ChatNo(1);
    let mut prompt = d.running.first().map(|r| r.chat.ask.question.prompt.to_vec())
        .unwrap_or_else(|| d.slots[0].record().unwrap().prompt.to_vec());
    prompt.extend(checked);
    let shared = prompt.len();
    prompt.extend([VOID; 48]);
    let next = d.arrive(ask(prompt, 1), Time(3)).unwrap();
    assert_eq!(d.leave(first), checked.last() != Some(&END));
    let mut read = None;
    for &piece in pending {
        // Two boards have the continuation right behind what is in line, for each card takes its orders one after the other. Three wait with a short question.
        read = read.or_else(|| d.next_pipeline(Time(3)));
        assert!(read.is_none() || d.stages() == 2, "slot reused ahead of {piece:?}");
        let reply = if d.flight.iter().any(|f| f.piece == piece && f.kind == crate::desk::Kind::Guess) { told(&[]) } else { told(&[VOID]) };
        assert!(d.done(piece, reply).is_empty());
    }
    if read.is_none() {
        d.settle(Time(3));
        assert_eq!(d.slots[0].record().unwrap().answer, checked);
    }
    let Some(Command::Pass(Order::Read { piece, chunks })) = read.or_else(|| d.next_pipeline(Time(3))) else { panic!("no continuation") };
    let Chunk::Read(p) = &chunks[0] else { panic!("not reading") };
    assert_eq!((p.chat, p.slot, p.from), (next, SlotNo(0), Pos::of(shared / 16 * 16 - 16)));
    let got = d.done(piece, told(&[WRONG]));
    assert_eq!((got[0].chat, got[0].finish), (next, Some(Finish::Length)));
    assert!(d.is_idle());
}

#[test]
fn only_checked_words_survive_a_restart() {
    [2, 3].into_iter().for_each(restarts);
}

fn restarts(boards: usize) {
    let prompt = (0..WRAPPED as u32).map(|i| Word(1000 + i)).collect();
    let mut d = Desk::new(Explicit::on(boards, true), Settings { slots: 1, longest: Pos(600), company_us: 0 });
    d.arrive(ask(prompt, 31), Time(0)).unwrap();
    let read = pass(&mut d);
    let words = (0..12).map(|i| Word(2000 + i)).collect::<Vec<_>>();
    let drafts = Drafts { words: words[1..6].to_vec(), ..Drafts::default() };
    d.done(read.piece(), vec![Said { words: words[..1].to_vec(), drafts, logs: None }]);
    let Order::Guess { piece: guess, .. } = pass(&mut d) else { panic!("no guess") };
    let parent = pass(&mut d).piece();
    assert!(d.next_pipeline(Time(3)).is_none());
    resume(d.clone(), &words[..1], &[guess, parent]);
    resume(d.clone(), &words[..1], &[parent, guess]);
    for width in 2..=5 {
        let mut d = d.clone();
        let chances = (0..5).map(|k| Chance::of(if k < width { 1. } else { 0. }).unwrap()).collect();
        let drafts = Drafts { words: words[6..11].to_vec(), chances, parents: vec![] };
        assert!(d.done(guess, vec![Said { words: vec![], drafts, logs: None }]).is_empty());
        let Order::Write { piece: early, rounds } = pass(&mut d) else { panic!("no early round") };
        assert_eq!(rounds[0].words, words[6..6 + width]);
        assert!(d.next_pipeline(Time(3)).is_none());
        resume(d.clone(), &words[..1], &[parent, early]);
        for n in 1..=6 {
            for last in [WRONG, END, words[6]] {
                let mut d = d.clone();
                let mut checked = words[..=n].to_vec();
                checked[n] = last;
                let got = d.done(parent, told(&checked[1..]));
                assert_eq!(got[0].words, checked[1..]);
                if last == END || n == 6 && last == words[6] {
                    assert!(d.next_pipeline(Time(3)).is_none());
                    resume(d, &checked, &[early]);
                } else {
                    let Order::Write { piece, rounds } = pass(&mut d) else { panic!("no restart") };
                    assert_eq!((rounds[0].from, rounds[0].words[0]), (Pos::of(WRAPPED + n), last));
                    assert_eq!(d.expected(early), [ChatNo(0)]);
                    resume(d, &checked, &[early, piece]);
                }
            }
        }
    }
}
