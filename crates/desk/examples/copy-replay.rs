// SPDX-License-Identifier: Apache-2.0
//! Replay real, fixed continuations with and without copying. The target
//! independently checks each proposal against the recorded next words.
use desk::*;
use std::collections::BTreeMap;
use std::io::BufRead;

fn replay(prompt: &[Word], answer: &[Word], copy: bool) -> (usize, usize) {
    let limit = (prompt.len() + answer.len()) as u32;
    let plan = Batching {
        company: vec![],
        common: limit.div_ceil(16),
        window: Window::Paged { pages: 386, rows: Rows(2048) },
        drafts: vec![Rows(0)],
        read: vec![Pass::new(4096, 1)],
        write: vec![Pass::new(16, 1)],
        mixed: false,
        max_wait: Time(3),
    };
    let plan = if copy { plan.with_copy_rows(Rows(16), Rows(8)) } else { plan };
    let mut desk = Desk::new(plan, Settings { slots: 1, longest: Pos(limit), company_us: 0 });
    let question = Question { more: None, prompt: prompt.into(), most: Rows(answer.len() as u32), ends: Default::default(), draw: Draw::Greedy };
    desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let (mut at, mut rounds, mut wide) = (0, 0, 0);
    while !desk.is_idle() {
        let order = desk.next(Time(0)).unwrap();
        let take = match &order {
            Order::Read { .. } => order.answers().len(),
            Order::Write { rounds: group, .. } => {
                let [r] = &group[..] else { panic!() };
                assert!(r.parents.is_empty());
                assert_eq!(r.words[0], answer[at - 1]);
                assert_eq!(r.from.0 as usize, prompt.len() + at - 1);
                rounds += 1;
                wide += usize::from(r.rows.0 > 8);
                1 + r.words[1..].iter().zip(&answer[at..]).take_while(|(a, b)| a == b).count()
            }
            _ => panic!(),
        };
        let replies = if take == 0 { vec![] } else { vec![Said { logs: None, words: answer[at..at + take].to_vec(), drafts: Drafts::default() }] };
        let got = desk.done(order.piece(), replies);
        assert_eq!(got.iter().flat_map(|g| g.words.iter().copied()).collect::<Vec<_>>(), answer[at..at + take]);
        at += take;
    }
    assert_eq!(at, answer.len());
    (rounds, wide)
}

fn main() {
    let mut totals = BTreeMap::new();
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let kind = fields.next().unwrap().to_owned();
        let length = fields.next().unwrap().parse().unwrap();
        let words = fields.map(|w| Word(w.parse().unwrap())).collect::<Vec<_>>();
        let (prompt, answer) = words.split_at(length);
        let (before, _) = replay(prompt, answer, false);
        let (after, wide) = replay(prompt, answer, true);
        assert_eq!(before, answer.len() - 1);
        assert!(after <= before);
        // Even at the more conservative 1.5x wide-pass price, charge
        // every wide round against the words it actually saved.
        assert!(2 * after + wide <= 2 * before, "higher estimated cost on {kind}");
        let t = totals.entry(kind).or_insert([0usize; 4]);
        t[0] += 1;
        t[1] += before;
        t[2] += after;
        t[3] += wide;
    }
    for kind in ["quote", "edit", "code", "prose"] {
        let [texts, before, after, wide] = totals[kind];
        println!(
            "{kind}: {texts} texts, {before} words, {before} -> {after} rounds, 1 -> {:.3} words/round, {wide} wide",
            before as f64 / after as f64
        );
        if kind == "quote" || kind == "edit" {
            assert!(wide > 0 && after < before);
        }
    }
}
