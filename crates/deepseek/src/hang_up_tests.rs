// SPDX-License-Identifier: Apache-2.0
//! Somebody hangs up while the cards still read their long question, and the one who writes beside them goes on. What is left of the reading comes back between the writer's rounds: a part is told
//! by the first board and a round by the last, so either may be the first of the two.
use crate::DeepSeek;
use desk::{Ask, Chance, ChatNo, Command, Desk, Drafts, Draw, Order, Pos, Question, Rows, Said, Time, Word};
use model::{Family, Wishes};
use std::collections::VecDeque;

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

fn ask(first: u32, rows: u32, most: u32) -> Ask {
    let question = Question { prompt: (first..first + rows).map(Word).collect(), most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None };
    Ask { question, alone: false, every_row: false }
}

/// So many words, none of them ever said before, and five guesses of which each is right half the time.
fn said(words: u32, next: &mut u32) -> Said<Drafts> {
    *next += 10;
    let chances = (1..=5).map(|k| Chance::of_worth(0.55f32.powi(k), k < 5).unwrap()).collect();
    Said { words: (*next..*next + words).map(Word).collect(), logs: None, drafts: Drafts { words: (0..5).map(|k| Word(900_000 + k)).collect(), parents: vec![], chances } }
}

#[test]
fn the_one_who_writes_goes_on_when_the_reader_beside_them_hangs_up() {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let twelve = DeepSeek::with_planes_cut(root.at("config").object().unwrap(), 29).unwrap();
    let fit = twelve.fit(31_998 << 20, &Wishes { chats: Some(8), longest: Some(Pos(270_336)), ..Wishes::default() }).unwrap();
    let mut parts_behind = 0;
    for seed in 1..=300u64 {
        let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let (mut now, mut next, mut words) = (Time(0), 200_000, 0);
        let writer = desk.arrive(ask(1_000, 64, 200), now).unwrap();
        let mut reader = None::<ChatNo>;
        let (comes, goes) = (1 + dice.below(4) as usize, 8 + dice.below(40) as usize);
        let mut line = VecDeque::<Order>::new();
        let mut rounds = 0;
        while !desk.is_idle() {
            while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
                line.push_back(order);
            }
            now.0 += 10_000;
            let swap = line.len() > 1 && matches!(line[0], Order::Write { .. }) && matches!(line[1], Order::Part { .. }) && dice.below(2) == 0;
            let order = line.remove(usize::from(swap)).expect("nothing is under way and somebody waits");
            let replies = match &order {
                Order::Write { rounds: who, .. } => who.iter().map(|r| said(1 + dice.below(r.rows.0.into()) as u32, &mut next)).collect(),
                // What the last board guesses on is no word of an answer.
                Order::Guess { .. } => vec![said(0, &mut next)],
                _ => order.answers().iter().map(|_| said(1, &mut next)).collect(),
            };
            rounds += usize::from(matches!(order, Order::Write { .. }));
            parts_behind += usize::from(matches!(order, Order::Part { .. }) && rounds > comes + goes);
            words += desk.done(order.piece(), replies).iter().filter(|got| got.chat == writer).map(|got| got.words.len()).sum::<usize>();
            if rounds == comes && reader.is_none() {
                reader = Some(desk.arrive(ask(300_000, 16_384, 4), now).unwrap());
            }
            if rounds == comes + goes && let Some(reader) = reader {
                desk.leave(reader);
            }
        }
        assert_eq!(words, 200, "seed {seed}");
    }
    assert!(parts_behind > 1_000, "only {parts_behind} parts came behind the one who left");
}
