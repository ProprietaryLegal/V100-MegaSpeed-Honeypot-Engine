// SPDX-License-Identifier: Apache-2.0
//! desk-cost [WINDOWS [WRITERS]]: what the desk itself costs the host, with every page in use. So many chats go through a pool that keeps so many windows, each reads
//! 2,500 words and writes 200; printed: the middle and the longest time of one `next`, one `done` and one `tidy`, in microseconds.
use desk::*;
use std::time::Instant;

fn main() {
    let mut numbers = std::env::args().skip(1).map(|n| n.parse::<u32>().expect("a number"));
    let (windows, writers) = (numbers.next().unwrap_or(115), numbers.next().unwrap_or(16));
    let plan = Batching {
        company: vec![],
        common: 200_000,
        window: Window::Paged { pages: windows * 131 + 256, rows: Rows(2048) },
        mixed: false,
        read: vec![Pass::new(4096, 1_000)],
        write: vec![Pass::new(64, 40)],
        max_wait: Time(600_000),
        drafts: vec![Rows(3); writers as usize],
    };
    let mut desk = Desk::new(plan, Settings { slots: writers as u8, longest: Pos(100_000), company_us: 0 });
    let ask = |chat: u32| Ask {
        question: Question {
            more: None,
            prompt: (0..2500).map(|i| Word(1 + (chat * 7919 + i * (chat % 97 + 1)) % 200_000)).collect(),
            most: Rows(200),
            ends: [Word(0)].into(),
            draw: Draw::Greedy,
        },
        alone: false,
        every_row: false,
    };
    let chats = 3 * windows + 2 * writers;
    let (mut came, mut nexts, mut dones, mut tidies) = (0, vec![], vec![], vec![]);
    let mut word = 0;
    while came < chats || !desk.is_idle() {
        while came < chats && desk.look(&ask(0).question).open < 2 * writers as usize {
            desk.arrive(ask(came), Time(0)).expect("a chat that fits");
            came += 1;
        }
        let start = Instant::now();
        let order = desk.next(Time(0)).expect("somebody can go on");
        nexts.push(start.elapsed());
        let start = Instant::now();
        desk.tidy();
        tidies.push(start.elapsed());
        let answers = order.answers().len();
        let said = (0..answers).map(|_| {
            word += 1;
            let own = Word(1 + word % 190_000);
            Said { words: vec![own], logs: None, drafts: Drafts { chances: vec![], words: (0..3).map(|k| Word(191_000 + k)).collect(), parents: vec![] } }
        });
        let said: Vec<_> = said.collect();
        let start = Instant::now();
        desk.done(order.piece(), said);
        dones.push(start.elapsed());
    }
    for (what, mut times) in [("next", nexts), ("done", dones), ("tidy", tidies)] {
        times.sort();
        let at = |part: f64| times[((times.len() - 1) as f64 * part) as usize].as_secs_f64() * 1e6;
        println!("{what}: {} times, middle {:.0} us, one in a hundred {:.0} us, longest {:.0} us", times.len(), at(0.5), at(0.99), at(1.0));
    }
}
