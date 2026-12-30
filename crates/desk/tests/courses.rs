// SPDX-License-Identifier: Apache-2.0
//! Random courses on DeepSeek's three boards: short questions and long ones come and go while others write. What holds for every order is checked at every order.
use desk::*;
use std::collections::{BTreeMap, VecDeque};

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

struct Chat {
    most: usize,
    got: usize,
    /// It has its first word and has not left.
    writes: bool,
    /// Whole passes over other prompts since its own last order.
    passes: usize,
}

#[test]
fn whatever_comes_nobody_is_shut_out() {
    let mut seen = BTreeMap::<&str, usize>::new();
    for seed in 1..=1500u64 {
        let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let slots = 1 + dice.below(8) as u8;
        let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots, longest: Pos(60_000), company_us: 60_000_000 });
        let mut chats = BTreeMap::<ChatNo, Chat>::new();
        let mut line = VecDeque::<Order>::new();
        let (mut now, mut left_to_come, mut came) = (Time(0), 3 + dice.below(14), 0u32);
        loop {
            while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
                match &order {
                    Order::Read { chunks, .. } => {
                        let [Chunk::Read(p)] = &chunks[..] else { panic!("one prompt a pass") };
                        // Three banks lie between two boards, and the chunks take them by turns.
                        let under_way: Vec<_> = line.iter().filter_map(|o| match o {
                            Order::Read { chunks, .. } => match &chunks[0] { Chunk::Read(q) => Some(q.no.0 % 3), Chunk::Write(_) => None },
                            _ => None,
                        }).collect();
                        assert!(under_way.len() < 3 && !under_way.contains(&(p.no.0 % 3)), "seed {seed}");
                        // What a chat that has gone still has under way is through before anybody takes its place.
                        assert!(p.start.is_none() || line.iter().flat_map(Order::answers).all(|c| chats.contains_key(&c)), "seed {seed}");
                        let mut beside = false;
                        for (_, one) in chats.iter_mut().filter(|(no, one)| **no != p.chat && one.writes) {
                            one.passes += 1;
                            assert!(one.passes <= 4 + 3, "seed {seed}: a writer waits for {} passes", one.passes);
                            beside = true;
                        }
                        if beside {
                            assert!(p.words.len() < 2048 + 16, "seed {seed}: a long prompt goes whole beside a writer");
                            *seen.entry("a short question beside a writer").or_default() += 1;
                        } else if chats.len() > 1 {
                            *seen.entry("a whole pass among readers").or_default() += 1;
                        }
                    }
                    Order::Part { .. } => *seen.entry("a part").or_default() += 1,
                    Order::Write { rounds, .. } => {
                        if let Some(one) = chats.get_mut(&rounds[0].chat) {
                            one.passes = 0;
                        }
                        *seen.entry("a round").or_default() += 1;
                    }
                    Order::Guess { .. } => *seen.entry("a guess").or_default() += 1,
                    Order::See { .. } => panic!("nobody shows a picture"),
                }
                line.push_back(order);
            }
            assert!(line.len() <= usize::from(slots) + 4, "seed {seed}: {} orders in line", line.len());
            now.0 += 1 + dice.below(30_000);
            // Somebody comes, somebody goes, or the oldest order is through.
            let event = dice.below(10);
            if left_to_come > 0 && (event < 3 || line.is_empty()) {
                left_to_come -= 1;
                came += 1;
                let rows = match dice.below(20) {
                    0..12 => 1 + dice.below(2047),
                    12..17 => 2048 + dice.below(7000),
                    _ => 9000 + dice.below(40_000),
                };
                let most = 1 + dice.below(60);
                let prompt = (0..rows as u32).map(|i| Word(1000 + (i * 7919 + came * 104_729) % 100_000)).collect();
                let question = Question { prompt, most: Rows(most as u32), draw: Draw::Greedy, ends: [].into(), more: None };
                let no = desk.arrive(Ask { question, alone: false, every_row: false }, now).unwrap();
                chats.insert(no, Chat { most: most as usize, got: 0, writes: false, passes: 0 });
                continue;
            }
            if event == 3 && !chats.is_empty() {
                let at = dice.below(chats.len() as u64) as usize;
                let no = *chats.keys().nth(at).unwrap();
                assert!(desk.leave(no));
                chats.remove(&no);
                *seen.entry("somebody left").or_default() += 1;
                continue;
            }
            let Some(order) = line.pop_front() else {
                assert!(chats.is_empty(), "seed {seed}: the desk stands still with {} chats", chats.len());
                if left_to_come == 0 { break }
                continue;
            };
            let mut say = |rows: usize| {
                let kept = 1 + dice.below(rows as u64) as usize;
                Said { words: (0..kept).map(|_| Word(7)).collect(), logs: None, drafts: Rows(dice.below(6) as u32) }
            };
            let said = match &order {
                Order::Write { rounds, .. } => rounds.iter().map(|r| say(r.rows.0 as usize)).collect(),
                _ => order.answers().iter().map(|_| say(1)).collect(),
            };
            for got in desk.done(order.piece(), said) {
                let one = chats.get_mut(&got.chat).expect("words for a chat that has gone");
                one.got += got.words.len();
                one.writes = true;
                if got.finish.is_some() {
                    assert_eq!(one.got, one.most, "seed {seed}");
                    chats.remove(&got.chat);
                }
            }
        }
        assert!(desk.is_idle(), "seed {seed}");
    }
    println!("{seen:?}");
    for what in ["a short question beside a writer", "a whole pass among readers", "a part", "a round", "somebody left"] {
        assert!(seen.get(what).is_some_and(|&n| n > 1000), "{what}: {seen:?}");
    }
}
