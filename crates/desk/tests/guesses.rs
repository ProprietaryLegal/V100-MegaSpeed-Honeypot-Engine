// SPDX-License-Identifier: Apache-2.0
//! A family that does not say how sure its guesses are, and rounds with a measured price: which guesses the desk checks. All numbers are worked out by hand.
//! A chat begins with one right guess and one wrong one, and a round weighs a sixteenth less than the one after it.
use desk::*;

const GUESSES: [Word; 3] = [Word(900), Word(901), Word(902)];

fn desk(chats: u8, guesses: u32, rows: u32, time: impl Fn(u32) -> u64) -> Desk<Batching> {
    let plan = Batching {
        company: vec![],
        common: 256,
        window: Window::None,
        mixed: false,
        read: vec![Pass::new(64, 32)],
        write: vec![Pass::new(rows, 1)],
        max_wait: Time(1_000_000),
        drafts: vec![Rows(guesses); chats.into()],
    };
    let line: Vec<_> = (1..=rows).map(|r| Time(time(r))).collect();
    let plan = plan.with_times(vec![line; chats.into()]).unwrap();
    let mut d = Desk::new(plan, Settings { slots: chats, longest: Pos(1024), company_us: 0 });
    for k in 0..u32::from(chats) {
        // no word twice: nothing can be copied
        let question = Question { more: None, prompt: (100 * k + 1000..100 * k + 1010).map(Word).collect(), most: Rows(500), ends: [].into(), draw: Draw::Greedy };
        d.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    }
    let Some(Order::Read { piece, chunks }) = d.next(Time(0)) else { panic!("the questions are read first") };
    assert_eq!(chunks.len(), usize::from(chats));
    d.done(piece, (0..u32::from(chats)).map(|k| said(5000 + k, 0)).collect());
    d
}

/// One word of the model's own, after so many of the last guesses.
fn said(own: u32, right: usize) -> Said {
    Said { words: GUESSES[..right].iter().copied().chain([Word(own)]).collect(), logs: None, drafts: Drafts { words: GUESSES.to_vec(), chances: vec![], parents: vec![] } }
}

/// How many rows each chat has in the next round. `right`: so many of its guesses hold, if so many are checked.
fn round(d: &mut Desk<Batching>, own: &mut u32, right: &[usize]) -> Vec<u32> {
    let Some(Order::Write { piece, rounds }) = d.next(Time(0)) else { panic!("everybody writes") };
    let rows: Vec<_> = rounds.iter().map(|r| r.rows.0).collect();
    let answers = rows.iter().zip(right).map(|(&rows, &right)| {
        *own += 1;
        said(*own, right.min(rows as usize - 1))
    }).collect();
    d.done(piece, answers);
    rows
}

#[test]
fn the_guesses_of_the_chat_that_has_been_right_are_checked() {
    // four rows cost as much as one, a fifth ten times that: two chats share two guesses
    let mut d = desk(2, 3, 8, |rows| if rows <= 4 { 10 } else { 100 });
    let mut own = 6000;
    // both 1/2 for the first guess, 1/4 for the second: one each
    assert_eq!(round(&mut d, &mut own, &[3, 0]), [2, 2]);
    // the first chat (1 + 1) / (1 + 2) = .67, then .44; the other 1 / (1 + 2) = .33
    assert_eq!(round(&mut d, &mut own, &[3, 0]), [3, 1]);
    // (.94 + 2 + 1) / (.94 + 2 + 2) = .80 and .64 against 1 / (.94 + 2) = .34
    assert_eq!(round(&mut d, &mut own, &[0, 0]), [3, 1]);
    // the first broke off at once: 3.75 / 5.75 = .65 and .43 against 1 / 2.88 = .35
    assert_eq!(round(&mut d, &mut own, &[0, 0]), [3, 1]);
    // and again: 3.58 / 6.52 = .55 and .30 against 1 / 2.82 = .35
    assert_eq!(round(&mut d, &mut own, &[0, 0]), [2, 2]);
}

#[test]
fn a_guess_that_costs_more_than_it_brings_is_not_checked() {
    // one chat, a guess more costs a third of a round: at 1/2 the first is worth it (1.5 words for 4/3 of the time), the second not (1.75 for 5/3)
    let mut d = desk(1, 3, 8, |rows| 200 + 100 * u64::from(rows));
    let mut own = 6000;
    assert_eq!(round(&mut d, &mut own, &[0]), [2]);
    // 1 / 3 is no better than what it costs
    assert_eq!(round(&mut d, &mut own, &[0]), [1]);
    // unchecked it drifts back to 1/2: 1 / (15/16 + 2) = .34 is worth it again
    assert_eq!(round(&mut d, &mut own, &[3]), [2]);
}

#[test]
fn more_chats_than_half_the_rows_share_what_is_left() {
    // six chats and eight rows at one price: two guesses for all, the first two chats' as long as nobody is known
    let mut d = desk(6, 1, 8, |_| 10);
    let mut own = 6000;
    assert_eq!(round(&mut d, &mut own, &[0; 6]), [2, 2, 1, 1, 1, 1]);
    // those two were wrong: the next two get their turn
    assert_eq!(round(&mut d, &mut own, &[1; 6]), [1, 1, 2, 2, 1, 1]);
    assert_eq!(round(&mut d, &mut own, &[1; 6]), [1, 1, 2, 2, 1, 1]);
}
