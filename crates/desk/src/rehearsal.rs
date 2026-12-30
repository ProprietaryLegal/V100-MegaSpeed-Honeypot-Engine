// SPDX-License-Identifier: Apache-2.0
//! A round of another desk, just before a real one ends.
//!
//! The desk's thread sleeps through most of a round of the cards, and a processor that rests forgets. When the words come, neither the desk's code nor its tables are near, and the
//! cards wait three to five times as long for their next order as they would without the rest: MEASURED, 2026-12-29, 10 ms of sleep, from the words of a round to
//! the next order, 1, 4 and 16 chats: 8 to 11, 16 and 57 to 64 us, and without the sleep 2, 4 and 15. But the cards say a little before the end that it is near, and from then on
//! the thread is awake with nothing to do. In that time it takes a second desk, with chats that nobody asked for, through one round: 3 to 4, 11 and 31 to 34 us.

use crate::model::Model;
use crate::order::{Chance, Drafts, Draw, Order, Question};
use crate::{Ask, Desk, Said, Settings};
use ::units::*;

/// With fewer the tables of many real chats stay far; with more it gets no better.
const CHATS: u8 = 4;
/// A chat has so many words in its prompt and writes up to so many. Then it is asked again.
const PROMPT: u32 = 256;
const ANSWER: u32 = 4096;

/// What the guesses of the real rounds look like.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Like {
    guesses: usize,
    /// They say whose guess each goes on from.
    tree: bool,
    /// They say how sure they are.
    sure: bool,
}

pub struct Rehearsal<M: Model<Proposal = Drafts>> {
    desk: Desk<M>,
    chats: usize,
    most: Rows,
    like: Like,
    /// What the cards would be at now.
    order: Option<Order>,
    /// The last word that was drawn.
    word: u32,
}

impl<M: Model<Proposal = Drafts>> Rehearsal<M> {
    /// None: such a desk is not rehearsed. Not where rounds of several stages overlap, nor where two desks have a port in common, for this one would speak through it.
    pub fn new(model: M, settings: Settings) -> Option<Self> {
        if model.batching().is_none_or(|plan| plan.relay().is_some()) {
            return None;
        }
        let most = Rows((settings.longest.0 / 2).min(ANSWER));
        let mut own = Self { desk: Desk::new(model, settings), chats: settings.slots.min(CHATS).into(), most, like: Like::default(), order: None, word: 0 };
        own.ask().then_some(own)
    }

    /// What the cards said of a real round. The next one here is of the same kind.
    pub fn heard(&mut self, said: &[Said]) {
        if let Some(Said { drafts, .. }) = said.first() {
            self.like = Like { guesses: drafts.words.len(), tree: !drafts.parents.is_empty(), sure: !drafts.chances.is_empty() };
        }
    }

    /// The words of one round come in, and the next order goes out.
    pub fn round(&mut self) {
        if let Some(order) = self.order.take() {
            let said = self.said(&order);
            std::hint::black_box(self.desk.done(order.piece(), said));
        }
        self.ask();
        self.order = self.desk.next(Time(0));
        self.desk.tidy();
    }

    /// Every chat that has ended comes again. False: there is no room for them.
    fn ask(&mut self) -> bool {
        while self.desk.open() < self.chats {
            let prompt = (0..PROMPT.min(self.desk.settings.longest.0 / 4).max(1)).map(|_| self.draw()).collect();
            let question = Question { prompt, most: self.most, ends: [].into(), draw: Draw::Greedy, more: None };
            if self.desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).is_err() {
                return false;
            }
        }
        true
    }

    /// Any word. (The usual step of a linear congruence.)
    fn draw(&mut self) -> Word {
        self.word = self.word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        Word(self.word >> 20)
    }

    /// Of a round's guesses some hold, now more and now fewer.
    fn said(&mut self, order: &Order) -> Vec<Said> {
        let rounds: &[_] = if let Order::Write { rounds, .. } = order { rounds } else { &[] };
        let Like { guesses, tree, sure } = self.like;
        let asked = order.answers().len();
        (0..asked).map(|i| {
            let checked = rounds.get(i).map_or(&[][..], |round| &round.words[1..]);
            let held = self.draw().0 as usize % (checked.len() + 1);
            let words = checked[..held].iter().copied().chain([self.draw()]).collect();
            let drafts = Drafts {
                words: (0..guesses).map(|_| self.draw()).collect(),
                parents: if tree { (0..guesses as u8).collect() } else { vec![] },
                chances: if sure { (1..=guesses).map(|i| Chance::of(0.8f32.powi(i as i32)).expect("part of one")).collect() } else { vec![] },
            };
            Said { words, logs: None, drafts }
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Batching, Chunk, Pass, Window, relay::Port};

    fn plan(chats: u8, guesses: u32) -> Batching {
        Batching {
            company: vec![], common: 4096, window: Window::Paged { pages: 1024, rows: Rows(2048) }, mixed: false,
            read: vec![Pass::new(128, 4), Pass::new(2048, 32)], write: vec![Pass::new(32, 1)], max_wait: Time(1_000_000), drafts: vec![Rows(guesses); chats.into()],
        }
    }

    fn priced(chats: u8, guesses: u32) -> Batching {
        plan(chats, guesses).with_times(vec![(1..=32).map(|rows| Time(20_000 + 100 * rows)).collect(); chats.into()]).unwrap()
    }

    fn settings(chats: u8, longest: u32) -> Settings {
        Settings { slots: chats, longest: Pos(longest), company_us: 0 }
    }

    /// A real answer with such guesses.
    fn real(guesses: u32, tree: bool, sure: bool) -> Vec<Said> {
        let of = |yes, n| if yes { n } else { 0 };
        vec![Said { words: vec![Word(1)], logs: None, drafts: Drafts {
            words: (0..guesses).map(Word).collect(),
            parents: vec![0; of(tree, guesses as usize)],
            chances: vec![Chance::SURE; of(sure, guesses as usize)],
        } }]
    }

    /// It lasts as long as the engine does: a chat that has written its 4,096 words comes again. In ten thousand rounds each does so at least twice, whatever its guesses are.
    #[test]
    fn it_never_ends_and_never_rests() {
        for chats in [1, 2, 4, 16] {
            for (plan, guesses, tree, sure) in [
                (plan(chats, 0), 0, false, false), (plan(chats, 3), 3, false, false), (priced(chats, 7), 7, false, false),
                (priced(chats, 7), 7, false, true), (priced(chats, 7), 7, true, true), (priced(chats, 1), 1, false, true),
            ] {
                let mut own = Rehearsal::new(plan, settings(chats, 20_000)).expect("room for them");
                let (mut words, mut reads) = (0, 0);
                for _ in 0..10_000 {
                    own.heard(&real(guesses, tree, sure));
                    own.round();
                    match own.order.as_ref().expect("a round after every round") {
                        Order::Write { rounds, .. } => {
                            assert!(rounds.len() <= chats.min(CHATS).into() && !rounds.is_empty());
                            words += rounds.len();
                        }
                        Order::Read { chunks, .. } => reads += chunks.iter().filter(|c| matches!(c, Chunk::Read(p) if p.last.is_some())).count(),
                        other => panic!("{other:?}"),
                    }
                }
                let each = usize::from(chats.min(CHATS));
                assert!(reads >= 3 * each && words >= 9_000, "{chats} chats, {guesses} guesses: {reads} prompts, {words} rounds of a chat");
            }
        }
    }

    /// The guesses it makes up are checked as those of a real round are, so that the same ways through the desk are gone.
    #[test]
    fn its_rounds_check_guesses_like_those_of_the_real_ones() {
        let mut own = Rehearsal::new(priced(4, 7), settings(4, 20_000)).unwrap();
        let rows = |own: &mut Rehearsal<_>, said: &[Said]| {
            own.heard(said);
            (0..20).for_each(|_| own.round());
            let Some(Order::Write { rounds, .. }) = &own.order else { panic!("they write") };
            rounds.iter().map(|r| r.rows.0).collect::<Vec<_>>()
        };
        assert_eq!(rows(&mut own, &real(0, false, false)), [1; 4]);
        // One more row costs a two-hundredth of a round, and the seven guesses hold with .8, .64 ... .21: every one is worth it.
        assert_eq!(rows(&mut own, &real(7, true, true)), [8; 4]);
        assert_eq!(rows(&mut own, &real(0, false, false)), [1; 4]);
    }

    #[test]
    fn not_with_a_port_that_belongs_to_two_desks_and_not_without_room() {
        assert!(Rehearsal::new(plan(4, 0), settings(4, 20_000)).is_some());
        let lending = Batching { read: vec![Port::new(20, 48, Rows(81)).with(Pass::new(2048, 32))], ..plan(4, 0) };
        assert!(Rehearsal::new(lending, settings(4, 20_000)).is_none());
        let small = Batching { common: 4, window: Window::None, ..plan(4, 0) };
        assert!(Rehearsal::new(small, settings(4, 20_000)).is_none());
    }
}
