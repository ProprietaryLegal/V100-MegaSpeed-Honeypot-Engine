// SPDX-License-Identifier: Apache-2.0
//! What is left of the others' conversations after somebody reads a long one.
use desk::*;

fn main() {
    let numbers: Vec<u32> = std::env::args().skip(1).map(|n| n.parse().expect("a number")).collect();
    let [windows, short, long] = numbers[..] else { panic!("desk-keep WINDOWS SHORT LONG") };
    let plan = Batching {
        company: vec![], common: 49_511, window: Window::Paged { pages: windows * 130 + 256, rows: Rows(2048) }, mixed: false,
        read: vec![Pass::new(4096, 1_000)], write: vec![Pass::new(64, 40)], max_wait: Time(600_000), drafts: vec![Rows(7); 16],
    };
    let mut desk = Desk::new(plan, Settings { slots: 16, longest: Pos(700_000), company_us: 0 });
    let question = |chat: u32, words: u32| Question { more: None, prompt: (0..words).map(|i| Word(1 + (chat * 7919 + i * (chat % 97 + 1)) % 200_000)).collect(), most: Rows(1), ends: [Word(0)].into(), draw: Draw::Greedy };
    let read = |desk: &mut Desk<Batching>, q: Question| {
        desk.arrive(Ask { question: q, alone: false, every_row: false }, Time(0)).expect("a chat that fits");
        while !desk.is_idle() {
            let order = desk.next(Time(0)).expect("somebody can go on");
            desk.tidy();
            let said = (0..order.answers().len()).map(|_| Said { words: vec![Word(7)], logs: None, drafts: Drafts { chances: vec![], words: vec![], parents: vec![] } }).collect();
            desk.done(order.piece(), said);
        }
    };
    for chat in 0..10 { read(&mut desk, question(chat, short)); }
    let known = |desk: &Desk<Batching>| (0..10).map(|chat| {
        let mut prompt = question(chat, short).prompt.to_vec();
        prompt.extend([7, 11, 12, 13].map(Word));
        desk.look(&Question { prompt: prompt.into(), ..question(chat, short) }).known.0
    }).collect::<Vec<_>>();
    println!("ten conversations of {short} words, {windows} windows. Known of each at its next turn: {:?}", known(&desk));
    read(&mut desk, question(50, long));
    println!("after somebody read {long} words: {:?}", known(&desk));
}
