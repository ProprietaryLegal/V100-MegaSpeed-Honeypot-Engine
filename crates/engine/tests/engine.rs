// SPDX-License-Identifier: Apache-2.0
//! The desk's thread with a card that counts.

mod counting;

use counting::{begin, hear, question};
use std::sync::Arc;
use talk::{End, Engine, News, Refusal};
use units::{Pos, Rows, Word};

#[test]
fn it_counts_for_many_at_once() {
    let engine = Arc::new(begin(1000, 1).0);
    std::thread::scope(|scope| {
        for client in 0..12u32 {
            let engine = engine.clone();
            scope.spawn(move || {
                let (first, rows, most) = (100 + 10 * client, 90 + client, 20 + client);
                let answer = engine.ask(question(first, rows, most, 100_000)).unwrap();
                let (_, words, end) = hear(&answer.news);
                assert_eq!((words, end), ((first + rows..first + rows + most).collect(), End::Length));
            });
        }
    });
}

#[test]
fn it_ends_in_order_while_answers_are_open() {
    // Keep a real write outstanding even if the client thread is descheduled for the entire answer.
    let (release, wait) = std::sync::mpsc::channel();
    let (running, threads) = counting::begin_waiting(1000, 1, Some(wait));
    let open: Vec<_> = (0..3).map(|client| running.ask(question(100 + client, 90, 250, 100_000)).unwrap()).collect();
    assert!(matches!(open[0].news.recv().unwrap(), News::Read { .. }));
    running.end();
    release.send(()).unwrap();
    for thread in threads {
        thread.join().unwrap();
    }
    for answer in open {
        assert!(!answer.news.iter().any(|news| matches!(news, News::End(_))), "an answer of 250 words cannot have had its end");
    }
    assert_eq!(running.ask(question(100, 90, 20, 100_000)).err(), Some(Refusal::Ending));
}

#[test]
fn clients_leave_before_during_and_after_answers() {
    let (running, threads) = begin(32, 1);
    std::thread::scope(|scope| {
        for client in 0..16 {
            let engine = &running;
            scope.spawn(move || {
                for turn in 0..128 {
                    // Repeat prefixes, change their lengths on both sides of a page boundary.
                    let first = 100 + 100 * (client % 4);
                    let rows = 95 + (turn + client) % 3;
                    let most = 32 + client;
                    let answer = engine.ask(question(first, rows, most, 0)).unwrap();
                    match (turn + client) % 4 {
                        0 => continue,
                        1 | 2 => {
                            assert!(matches!(answer.news.recv().unwrap(), News::Read { .. }));
                            let mut expected = first + rows;
                            for _ in 0..(turn % 8 + 1) {
                                let News::Words(words) = answer.news.recv().unwrap() else { panic!("early end") };
                                assert!(!words.is_empty());
                                for word in words {
                                    assert_eq!(word, Word(expected));
                                    expected += 1;
                                }
                            }
                        }
                        _ => {
                            let (_, words, end) = hear(&answer.news);
                            assert_eq!(words, (first + rows..first + rows + most).collect::<Vec<_>>());
                            assert_eq!(end, End::Length);
                        }
                    }
                }
            });
        }
    });
    drop(running);
    for thread in threads {
        thread.join().unwrap();
    }
}

#[test]
fn when_the_door_goes_the_open_answers_are_given_and_the_threads_end() {
    let (running, threads) = begin(10, 1);
    let first = running.ask(question(1, 100, 60, 0)).unwrap(); // takes all pages
    let second = running.ask(question(500, 100, 60, 0)).unwrap();
    drop(running);
    drop(first);
    assert_eq!(hear(&second.news).1, (600..660).collect::<Vec<_>>());
    for thread in threads {
        thread.join().unwrap();
    }
}

#[test]
fn an_answer_ends_at_its_end_word_and_the_next_turn_knows_the_chat() {
    let engine = begin(1000, 1).0;
    let first = engine.ask(question(100, 80, 300, 200)).unwrap();
    assert_eq!(hear(&first.news), (Rows(0), (180..=200).collect(), End::Word(Word(200))));
    // the same chat with its answer and 20 words more: the pages up to its last whole one are there, or all of its rows
    let second = engine.ask(question(100, 121, 5, 0)).unwrap();
    let (known, words, _) = hear(&second.news);
    assert!((96..=100).contains(&known.0), "{known:?} of 100 rows are known again");
    assert_eq!(words, [221, 222, 223, 224, 225]);
}

#[test]
fn what_cannot_be_answered_is_refused_and_a_client_that_goes_frees_its_place() {
    let engine = begin(10, 1).0; // room for 160 rows
    assert_eq!(engine.ask(question(1, 400, 5, 0)).err(), Some(Refusal::TooLong { asked: Pos(400), longest: Pos(400) }));
    assert_eq!(engine.ask(question(1, 0, 5, 0)).err(), Some(Refusal::NoPrompt));
    assert_eq!(engine.ask(question(1, 5, 0, 0)).err(), Some(Refusal::NoAnswerWanted));
    assert_eq!(engine.ask(question(1, 150, 200, 0)).err(), Some(Refusal::TooLong { asked: Pos(350), longest: Pos(160) }));
    let goes = engine.ask(question(1, 100, 60, 0)).unwrap(); // takes all pages
    let waits = engine.ask(question(500, 100, 60, 0)).unwrap();
    drop(goes);
    assert_eq!(hear(&waits.news).1.len(), 60);
}
