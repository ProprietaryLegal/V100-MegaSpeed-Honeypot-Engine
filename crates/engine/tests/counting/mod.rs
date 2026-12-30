// SPDX-License-Identifier: Apache-2.0
//! An engine whose card counts: behind every word it says the next number. What must come out is known without any code.

use desk::{Batching, Chunk, Drafts, Order, Pass, Said, Settings, Window};
use runner::Errand;
use std::sync::mpsc::{Receiver, channel};
use talk::{Draw, End, Facts, News, Question};
use units::{CardNo, Pos, Rows, Time, Word};
use watch::Watch;

/// Does what a card with a counting model would do; says two drafts, the second one wrong.
fn counting(errands: Receiver<Errand>, teller: engine::Teller, step: u32, mut wait: Option<Receiver<()>>) {
    let next = |word: Word| Word(word.0 + step);
    let said = |words: Vec<Word>| {
        let last = *words.last().unwrap();
        Said { logs: None, words, drafts: Drafts { chances: vec![], words: vec![next(last), Word(9)], parents: vec![] } }
    };
    for errand in errands {
        let (order, round) = match errand {
            Errand::Order(order, round) => (order, round),
            Errand::Probe(round) => {
                round.done(CardNo(0), round.number()).unwrap();
                continue;
            }
        };
        if matches!(&*order, Order::Write { .. }) && let Some(release) = wait.take() {
            release.recv().unwrap();
        }
        let answers = match &*order {
            Order::Read { chunks, .. } => chunks.iter().filter_map(|chunk| {
                let Chunk::Read(prompt) = chunk else { panic!("a writer among readers") };
                let last = prompt.words[(prompt.from.0 + prompt.rows.0) as usize - 1];
                prompt.last.map(|_| said(vec![next(last)]))
            }).collect(),
            Order::Write { rounds, .. } => rounds.iter().map(|round| {
                let mut words = vec![next(round.words[0])];
                for draft in &round.words[1..] {
                    if draft != words.last().unwrap() {
                        break;
                    }
                    words.push(next(*draft));
                }
                said(words)
            }).collect(),
            Order::Part { .. } | Order::Guess { .. } | Order::See { .. } => panic!("no stages here"),
        };
        round.done(CardNo(0), round.number()).unwrap();
        teller.done(order.piece(), answers);
    }
}

/// The engine, its card's thread and its desk's. Its card counts in steps of so many.
pub fn begin(common: u32, step: u32) -> (engine::Running, [std::thread::JoinHandle<()>; 2]) {
    begin_waiting(common, step, None)
}

pub fn begin_waiting(common: u32, step: u32, wait: Option<Receiver<()>>) -> (engine::Running, [std::thread::JoinHandle<()>; 2]) {
    let model = Batching {
        company: vec![],
        common,
        window: Window::Paged { pages: 300, rows: Rows(2048) },
        drafts: vec![Rows(2); 4],
        read: vec![Pass::new(16, 10), Pass::new(64, 20)],
        write: vec![Pass::new(12, 10)],
        mixed: false,
        max_wait: Time(100_000),
    };
    let (orders, card) = channel();
    let facts = Facts { name: "counting".into(), longest: Pos(400), words: 1000 };
    let watch = Watch::without_end(1.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap());
    let (running, teller, work) = engine::open(facts, model, Settings { slots: 4, longest: Pos(400), company_us: 0 }, vec![orders], watch);
    (running, [std::thread::spawn(move || counting(card, teller, step, wait)), std::thread::spawn(move || work.run())])
}

pub fn question(first: u32, rows: u32, most: u32, end: u32) -> Question {
    Question { more: None, prompt: (first..first + rows).map(Word).collect(), most: Rows(most), ends: [Word(end)].into(), draw: Draw::Greedy }
}

pub fn hear(news: &Receiver<News>) -> (Rows, Vec<u32>, End) {
    let (mut known, mut words) = (None, vec![]);
    for news in news {
        match news {
            News::Read { known: rows } => assert!(known.replace(rows).is_none() && words.is_empty(), "the prompt is read once, before any word"),
            News::Words(new) => words.extend(new.iter().map(|word| word.0)),
            News::Scored(_) => unreachable!("no scores requested"),
            News::End(end) => return (known.expect("no word before the prompt is read"), words, end),
        }
    }
    panic!("the news stopped without an end")
}
