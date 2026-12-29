// SPDX-License-Identifier: Apache-2.0
//! desk-turn [WORDS [CHATS]]: what the desk itself costs a caller who goes on with a long conversation: `look`, `arrive` and the `next` that gives the first order. So many
//! conversations of so many words are known. Between two questions other memory is read, as in a server whose processor had something else to do; the middle of 25 laps, in
//! microseconds.
use desk::*;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn main() {
    let mut numbers = std::env::args().skip(1).map(|n| n.parse::<u32>().expect("a number"));
    let (words, chats) = (numbers.next().unwrap_or(128_000), numbers.next().unwrap_or(5));
    let plan = Batching {
        company: vec![],
        common: (words + 4096) / 16 * chats,
        // room for all of them, so that each is known to its end
        window: Window::Paged { pages: (words + 4096) / 16 * chats + 256, rows: Rows(2048) },
        mixed: false,
        read: vec![Pass::new(4096, 1_000)],
        write: vec![Pass::new(64, 40)],
        max_wait: Time(600_000),
        drafts: vec![Rows(7); 16],
    };
    let mut desk = Desk::new(plan, Settings { slots: 16, longest: Pos(words + 4096), company_us: 0 });
    let question = |prompt: &[Word]| Question { more: None, prompt: prompt.into(), most: Rows(1), ends: [Word(0)].into(), draw: Draw::Greedy };
    let mut talks: Vec<Vec<Word>> = (0..chats).map(|chat| (0..words).map(|i| Word(1 + (chat * 7919 + i * (chat % 97 + 1)) % 200_000)).collect()).collect();
    let junk = vec![1u8; 256 << 20];
    let mut times = [(); 4].map(|()| Vec::<Duration>::new());
    for lap in 0..25 + 2 * chats {
        let talk = &mut talks[(lap % chats) as usize];
        black_box(junk.iter().step_by(64).map(|b| u64::from(*b)).sum::<u64>());
        let mut lap_of = |k: usize, start: Instant| if lap >= 2 * chats { times[k].push(start.elapsed()) };
        let question = question(talk);
        let start = Instant::now();
        let look = desk.look(&question);
        lap_of(0, start);
        assert!(lap < chats || look.known.0 + 32 > question.prompt.len() as u32, "{} of {} words are known", look.known.0, question.prompt.len());
        let start = Instant::now();
        desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).expect("a chat that fits");
        lap_of(1, start);
        let mut first = true;
        while !desk.is_idle() {
            let start = Instant::now();
            let order = desk.next(Time(0)).expect("somebody can go on");
            if first { lap_of(2, start) }
            first = false;
            let said = (0..order.answers().len()).map(|_| Said { words: vec![Word(7)], logs: None, drafts: Drafts { chances: vec![], words: vec![], parents: vec![] } }).collect();
            let start = Instant::now();
            desk.done(order.piece(), said);
            lap_of(3, start);
        }
        // the answer, and what the caller says next
        talk.extend([7, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, lap].map(Word));
    }
    let middle = times.map(|mut times| {
        times.sort();
        times[times.len() / 2].as_secs_f64() * 1e6
    });
    println!("the next turn of one of {chats} conversations of {words} words: look {:.0} us, arrive {:.0} us, the first order {:.0} us, done {:.0} us", middle[0], middle[1], middle[2], middle[3]);
}
