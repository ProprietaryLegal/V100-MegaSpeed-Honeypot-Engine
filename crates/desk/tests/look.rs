// SPDX-License-Identifier: Apache-2.0
//! What a question would meet at a desk, before it is given there. The numbers are counted by hand: pages of 16 words, passes of 64.
use desk::*;

fn question(words: impl Iterator<Item = u32>, most: u32) -> Question {
    Question { more: None, prompt: words.map(Word).collect(), most: Rows(most), ends: [].into(), draw: Draw::Greedy }
}

fn desk() -> Desk<Batching> {
    let plan = Batching {
        company: vec![],
        common: 64,
        window: Window::None,
        mixed: false,
        read: vec![Pass::new(64, 32)],
        write: vec![Pass::new(4, 4)],
        max_wait: Time(1000),
        drafts: vec![Rows(0); 4],
    };
    Desk::new(plan, Settings { slots: 4, longest: Pos(1024), company_us: 0 })
}

fn ask(d: &mut Desk<Batching>, question: Question) -> ChatNo {
    d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap()
}

/// Gives the next order and says 7 for every row that asks.
fn step(d: &mut Desk<Batching>) {
    let order = d.next(Time(0)).expect("work");
    let rows = d.expected(order.piece()).len();
    d.done(order.piece(), vec![Said { words: vec![Word(7)], logs: None, drafts: Drafts::default() }; rows]);
}

#[test]
fn an_empty_desk_knows_nothing_and_does_nothing() {
    assert_eq!(desk().look(&question(1..100, 5)), Look { known: Pos(0), to_read: 0, open: 0 });
}

#[test]
fn a_finished_chat_is_known_up_to_its_last_word_but_one() {
    let mut d = desk();
    ask(&mut d, question(1..101, 3));
    while !d.is_idle() {
        step(&mut d);
    }
    // 100 words read, 7 and 7 fed back; the third 7 was told and never read
    let next = question((1..101).chain([7, 7, 7, 500, 501]), 3);
    assert_eq!(d.look(&next), Look { known: Pos(102), to_read: 0, open: 0 });
    // another turn from the 50th word on: three pages, and two words of the fourth
    assert_eq!(d.look(&question((1..51).chain(900..950), 3)).known, Pos(50));
    // the last word of a prompt is always read: from it comes the answer
    assert_eq!(d.look(&question(1..101, 3)).known, Pos(99));
}

#[test]
fn work_that_stands_before_a_question_is_counted_in_words() {
    let mut d = desk();
    ask(&mut d, question(1..201, 3));
    step(&mut d);
    ask(&mut d, question(1000..1030, 3));
    // 64 of 200 are read; the other chat has 30. What the first one still reads is known when the question's turn comes: 12 whole pages of 200 words.
    assert_eq!(d.look(&question((1..201).chain([9, 9]), 3)), Look { known: Pos(192), to_read: 136 + 30, open: 2 });
    assert_eq!(d.look(&question(5000..5010, 3)).known, Pos(0));
}

#[test]
fn a_question_that_is_refused_finds_nothing() {
    let mut d = desk();
    ask(&mut d, question(1..201, 3));
    assert_eq!(d.look(&question(0..0, 3)), Look { known: Pos(0), to_read: 200, open: 1 });
    assert_eq!(d.look(&question(1..2000, 3)).known, Pos(0));
}
