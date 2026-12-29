// SPDX-License-Identifier: Apache-2.0
//! Two teams behind one door. The first one's card counts in ones, the second one's in twos: an answer shows who gave it.

mod counting;

use counting::{begin, begin_waiting, hear, question};
use engine::Teams;
use talk::{End, Engine, News, Question, Refusal};
use units::{Rows, Word};

const NEVER: u32 = 100_000;

/// The next turn: what was asked, what was answered, and five words more.
fn turn(before: &Question, answer: &[u32]) -> Question {
    let new = [700, 710, 720, 730, 740];
    Question { prompt: before.prompt.iter().copied().chain(answer.iter().chain(&new).map(|word| Word(*word))).collect(), ..before.clone() }
}

#[test]
fn every_chat_goes_back_to_the_team_that_knows_it() {
    let (release, wait) = std::sync::mpsc::channel();
    let ((first, a), (second, b)) = (begin_waiting(1000, 1, Some(wait)), begin(1000, 2));
    let teams = Teams::new(vec![first, second]);
    let (one, two) = (question(100, 90, 200, NEVER), question(300, 80, 20, NEVER));

    let long = teams.ask(one.clone()).unwrap();
    assert!(matches!(long.news.recv().unwrap(), News::Read { known: Rows(0) }));
    // Keep the first team writing through the decision even if this
    // thread is descheduled long enough to finish all 200 words.
    let other = teams.ask(two.clone()).unwrap();
    release.send(()).unwrap();
    let (known, words, _) = hear(&other.news);
    assert_eq!((known, &words), (Rows(0), &(1..=20).map(|k| 379 + 2 * k).collect::<Vec<_>>()));
    let mut told = vec![];
    for news in long.news.iter() {
        match news {
            News::Words(words) => told.extend(words.iter().map(|word| word.0)),
            other => assert_eq!(other, News::End(End::Length)),
        }
    }
    assert_eq!(told, (190..390).collect::<Vec<_>>());

    // both are idle now, and each chat is known in one place: all of it but the last word, which was told and never read
    let (known, words, _) = hear(&teams.ask(turn(&two, &words)).unwrap().news);
    assert_eq!((known, words[0]), (Rows(80 + 19), 742));
    let (known, words, _) = hear(&teams.ask(turn(&one, &told)).unwrap().news);
    assert_eq!((known, words[0]), (Rows(90 + 199), 741));
    // a chat that nobody knows goes to the first of two that have nothing to do
    assert_eq!(hear(&teams.ask(question(500, 30, 3, NEVER)).unwrap().news), (Rows(0), vec![530, 531, 532], End::Length));

    teams.end();
    for thread in a.into_iter().chain(b) {
        thread.join().unwrap();
    }
    assert_eq!(teams.ask(one).err(), Some(Refusal::Ending));
}

#[test]
fn a_question_nobody_can_take_is_refused_as_by_one() {
    let teams = Teams::new(vec![begin(1000, 1).0, begin(1000, 2).0]);
    assert_eq!(teams.ask(question(1, 0, 5, NEVER)).err(), Some(Refusal::NoPrompt));
    assert!(matches!(teams.ask(question(1, 500, 5, NEVER)).err(), Some(Refusal::TooLong { .. })));
}
