// SPDX-License-Identifier: Apache-2.0
//! Three boards have a round for every chat in line, and two orders more. The cards are slow here: they do the first order only when the desk has nothing more to give.
use deepseek::Policy;
use desk::{Drafts, Said, Settings};
use runner::{Errand, Receipt};
use std::collections::VecDeque;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;
use talk::{Draw, End, Engine, Facts, News, Question};
use units::{CardNo, Pos, Rows, Word};
use watch::Watch;

const CARDS: u8 = 12;
const CHATS: u8 = 24;
const WORDS: usize = 40;

#[test]
fn more_chats_than_sixteen_write_on_three_boards() {
    let watch = Watch::without_end(CARDS.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap());
    let settings = Settings { slots: CHATS, longest: Pos(32768), company_us: 60_000_000 };
    let facts = Facts { name: "deepseek".into(), longest: settings.longest, words: 129280 };
    let (send, cards): (Vec<_>, Vec<_>) = (0..CARDS).map(|_| channel()).unzip();
    let (engine, teller, work) = engine::open(facts, Policy::new(CARDS.into()).unwrap(), settings, send, watch.clone());
    let desk = std::thread::spawn(move || work.run());
    // Every card gets the same errands, so those of the first one stand for all.
    let boards = std::thread::spawn(move || {
        let done = |round: watch::Round| (0..CARDS).for_each(|card| round.done(CardNo(card), round.number()).unwrap());
        let (mut line, mut longest) = (VecDeque::new(), 0);
        loop {
            match cards[0].recv_timeout(Duration::from_millis(1)) {
                Ok(Errand::Probe(round)) => done(round),
                Ok(Errand::Order(order, round)) => line.push_back((order, round)),
                Err(RecvTimeoutError::Timeout) => {
                    longest = longest.max(line.len());
                    let Some((order, round)) = line.pop_front() else { continue };
                    done(round);
                    teller.done(order.piece(), order.answers().iter().map(|_| Said { words: vec![Word(7)], logs: None, drafts: Drafts::default() }).collect());
                    (1..CARDS).for_each(|_| teller.report(Receipt::Checked(order.piece())));
                }
                Err(RecvTimeoutError::Disconnected) => return longest,
            }
        }
    });
    let clients: Vec<_> = (0..u32::from(CHATS)).map(|chat| {
        let prompt = (0..1000).map(|at| Word(chat * 1000 + at)).collect();
        engine.ask(Question { prompt, most: Rows(WORDS as u32), ends: [].into(), draw: Draw::Greedy, more: None }).unwrap()
    }).collect();
    for client in clients {
        let mut words = 0;
        loop {
            match client.news.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|why| panic!("{why}: {:?}", watch.phase())) {
                News::Words(more) => words += more.len(),
                News::End(end) => break assert_eq!(end, End::Length),
                _ => (),
            }
        }
        assert_eq!(words, WORDS);
    }
    drop(engine);
    desk.join().unwrap();
    // the desk's own limit (desk/src/policy.rs, beside_parts), and more than the sixteen clocks that the watch once had
    assert!((17..=usize::from(CHATS) + 2).contains(&boards.join().unwrap()));
}
