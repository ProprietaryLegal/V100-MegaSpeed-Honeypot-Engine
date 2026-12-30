// SPDX-License-Identifier: Apache-2.0
//! One chat beside clients who never stop asking, with the real model and eight slots: it must get on all the time.
//! The walk (src/walk.rs) goes through every state, but only of three small chats. This goes through few states of up to ten real ones.

use std::collections::{HashMap, VecDeque};

use desk::*;

const SLOTS: u8 = 8;

/// Words of the prompt, words of the answer.
type Kind = (u32, u32);

/// Every prompt is a text of its own: its words are counted on from `first`.
fn ask(first: u32, (words, answer): Kind) -> Ask {
    let prompt = (first..first + words).map(Word).collect();
    Ask { question: Question { more: None, prompt, most: Rows(answer), ends: [].into(), draw: Draw::Greedy }, alone: false, every_row: false }
}

/// Whose words come back with this order, and of how many rows.
fn answers(order: &Order) -> Option<(ChatNo, Rows)> {
    let chunk = match order {
        Order::Write { rounds, .. } => {
            let [round] = &rounds[..] else { panic!("not one pipeline writer") };
            return Some((round.chat, round.rows))
        }
        Order::Read { chunks, .. } => prompt(chunks),
        Order::Part { work, out, .. } => &work.iter().flatten().find(|w| Some(w.chunk.no) == *out)?.chunk,
        Order::Guess { .. } | Order::See { .. } => panic!("nobody here guesses on, or sees"),
    };
    chunk.last.map(|_| (chunk.chat, Rows(1)))
}

/// Whether this order gets the chat on.
fn moves(order: &Order, chat: ChatNo) -> bool {
    match order {
        Order::Write { rounds, .. } => rounds.iter().any(|r| r.chat == chat),
        Order::Read { chunks, .. } => prompt(chunks).chat == chat,
        Order::Part { work, .. } => work.iter().flatten().any(|w| w.chunk.chat == chat),
        Order::Guess { .. } | Order::See { .. } => panic!("nobody here guesses on, or sees"),
    }
}

fn prompt(chunks: &[Chunk]) -> &Prompt {
    let [Chunk::Read(p)] = chunks else { panic!("not one pipeline reader") };
    p
}

/// The chat that comes in with this order.
fn comes_in(order: &Order) -> Option<ChatNo> {
    let chunk = match order {
        Order::Read { chunks, .. } => prompt(chunks),
        Order::Part { work, .. } => &work[0].as_ref().filter(|w| w.first == 0)?.chunk,
        _ => return None,
    };
    chunk.start.map(|_| chunk.chat)
}

/// The clients ask, each again as soon as it has its answer. How many who came after this chat came in at most between two of its orders?
/// Everything is done in the order it was sent.
fn passed_by(own: Kind, clients: &[Kind]) -> usize {
    let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: SLOTS, longest: Pos(524_288), company_us: 60_000_000 });
    let mut texts = (1..).map(|n| n * 100_000);
    let mut asked = HashMap::new();
    for kind in clients {
        asked.insert(desk.arrive(ask(texts.next().unwrap(), *kind), Time(0)).unwrap(), *kind);
    }
    let chat = desk.arrive(ask(1, own), Time(0)).unwrap();
    let mut under_way = VecDeque::new();
    let (mut now, mut passed, mut most) = (Time(0), 0, 0);
    loop {
        while let Some(order) = desk.next(now) {
            passed = if moves(&order, chat) { 0 } else { passed + usize::from(comes_in(&order) > Some(chat)) };
            most = most.max(passed);
            assert!(most < 1000, "a thousand others came in while one with {own:?} stood still, beside {clients:?}");
            under_way.push_back((order.piece(), answers(&order)));
        }
        let (piece, answer) = under_way.pop_front().expect("nothing is under way and nothing goes");
        now = Time(now.0 + 10_000);
        // none to five of the drafts are kept
        let said = answer.map(|(_, rows)| Said { logs: None, words: vec![Word(0); 1 + piece.0 as usize % rows.0 as usize], drafts: Rows(5) });
        let Some(Got { chat: ended, finish: Some(_), .. }) = desk.done(piece, said.into_iter().collect()).pop() else { continue };
        if ended == chat {
            return most;
        }
        let kind = asked.remove(&ended).unwrap();
        asked.insert(desk.arrive(ask(texts.next().unwrap(), kind), now).unwrap(), kind);
    }
}

#[test]
fn nobody_stands_still() {
    let kinds: Vec<Kind> = [1, 300, 2047, 2048, 3000, 7164, 20_000].into_iter().flat_map(|words| [(words, 1), (words, 30)]).collect();
    let mut most = 0;
    for own in [(100_000, 1), (10, 500), (300, 1)] {
        for (n, a) in kinds.iter().enumerate() {
            for b in &kinds[n..] {
                for clients in [1, 2, 7, 9] {
                    let clients: Vec<Kind> = [*a, *b].into_iter().cycle().take(clients).collect();
                    let passed = passed_by(own, &clients);
                    assert!(passed < SLOTS.into(), "{passed} others came in while one with {own:?} stood still, beside {clients:?}");
                    most = most.max(passed);
                }
            }
        }
    }
    println!("at most {most} others came in between two orders of a chat");
}
