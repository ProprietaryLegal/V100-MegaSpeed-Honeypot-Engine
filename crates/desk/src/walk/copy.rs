// SPDX-License-Identifier: Apache-2.0
//! Every possible outcome of a six-row write, with zero, one or two
//! followers. Interrupt before issue, between orders or in either drain.
use crate::*;
use std::sync::Arc;

// DeepSeekV41 normally counts proposals. The engine sends the IDs.
#[derive(Clone)]
pub(super) struct Explicit {
    pub desk: DeepSeekV41,
    pub guesses_on: bool,
}
impl Explicit {
    /// Two boards or three.
    pub fn on(boards: usize, guesses_on: bool) -> Self {
        let three = DeepSeekV41::three_stages();
        let desk = match boards {
            2 => DeepSeekV41 { stages: three.stages[..2].to_vec(), lag: vec![1], ending: Ending::Alone, lends: false },
            3 => three,
            _ => panic!("{boards} boards"),
        };
        Self { desk, guesses_on }
    }
}
impl Model for Explicit {
    type Memory = Memory;
    type Proposal = Drafts;
    fn sizes(&self) -> Sizes { self.desk.sizes() }
    fn lag(&self) -> &[u8] { self.desk.lag() }
    fn guesses_on(&self) -> bool { self.guesses_on }
    fn lends(&self) -> bool { self.desk.lends() }
    fn next_chunk(&self, r: &Reading) -> Cut { self.desk.next_chunk(r) }
    fn unused(&self) -> Memory { self.desk.unused() }
    fn begin(&self, m: &mut Memory, start: Start, saved: Option<Memory>) { self.desk.begin(m, start, saved) }
    fn ordered(&self, m: &mut Memory, to: Pos, p: &Arc<[Word]>) { self.desk.ordered(m, to, p) }
    fn pick_up(&self, m: &Memory, r: Option<&Record>, words: &[Word]) -> Option<Start> { self.desk.pick_up(m, r, words) }
    fn reach(&self) -> Rows { self.desk.reach() }
}

// "We the People of the United States," from the publisher's tokenizer.
// The prompt has already wrapped a ring. The source repeats every eight IDs.
const PHRASE: [u32; 8] = [2581, 270, 9637, 294, 270, 3702, 4106, 14];
const PROMPT: usize = 327;
const END: Word = Word(1);
const CHANGED: Word = Word(734);

fn passage(at: usize, n: usize) -> Vec<Word> {
    (at..at + n).map(|i| Word(PHRASE[i % PHRASE.len()])).collect()
}

fn ask(draw: Draw, most: u32) -> Ask {
    let prompt = passage(0, PROMPT).into();
    let question = Question { draw, prompt, most: Rows(most), ends: [END].into(), more: None };
    Ask { question, alone: false, every_row: false }
}

fn reply(words: Vec<Word>) -> Vec<Said> {
    vec![Said { words, logs: None, drafts: Drafts::default() }]
}

fn scene(draw: Draw, depth: usize) -> (Desk<Explicit>, ChatNo, Vec<PieceNo>) {
    let model = Explicit { desk: DeepSeekV41::three_stages(), guesses_on: true };
    let mut d = Desk::new(model, Settings { slots: 1, longest: Pos(512), company_us: 0 });
    let id = d.arrive(ask(draw, 70), Time(0)).unwrap();
    let Some(Command::Pass(read)) = d.next_pipeline(Time(1)) else { panic!("read") };
    assert!(d.next_pipeline(Time(1)).is_none());
    d.done(read.piece(), reply(passage(PROMPT, 1)));
    let mut pieces = vec![];
    for i in 0..depth {
        let Some(Command::Pass(Order::Write { piece, rounds })) = d.next_pipeline(Time(2)) else { panic!("write {i}") };
        let start = PROMPT + i * 6;
        assert_eq!(rounds[0].words, passage(start, 6));
        assert_eq!(rounds[0].from, Pos::of(start));
        assert_eq!(rounds[0].draw, draw);
        pieces.push(piece);
    }
    let memory = &d.slots[0].memory;
    assert_eq!(memory.ring.from.0 as usize, PROMPT + depth * 6 - 256);
    (d, id, pieces)
}

#[derive(Clone, Copy, Debug)]
enum Event {
    Keep,
    Miss(usize),
    End(usize),
    Stop,
    Leave,
}

#[test]
fn every_copy_transition() {
    let mut cases = 0;
    for draw in [Draw::Greedy, Draw::new(0.8, 1., 0, 0., 731).unwrap()] {
        for depth in 1..=3 {
            let (desk, id, pieces) = scene(draw, depth);
            let events = [Event::Keep, Event::Leave, Event::Stop].into_iter().chain((0..6).flat_map(|i| [Event::Miss(i), Event::End(i)]));
            for event in events {
                // A new question before the first reply or at each point
                // in a broken line, even after its last void receipt.
                for arrival in 0..=depth {
                    let mut d = desk.clone();
                    let mut second = None;
                    let mut open = true;
                    let mut through = PROMPT;
                    let mut broken = false;
                    let mut pending = std::collections::VecDeque::from(pieces.clone());
                    let mut i = 0;
                    loop {
                        let now = Time(1000 * (1 + i as u64));
                        if i == arrival {
                            second = Some(d.arrive(ask(draw, 1), now).unwrap());
                        }
                        let Some(piece) = pending.pop_front() else { break };
                        if i == 0 && matches!(event, Event::Leave) {
                            assert!(d.leave(id));
                            open = false;
                        }
                        if i > 0 || second.is_some() || !open {
                            while let Some(command) = d.next_pipeline(now) {
                                assert!(second.is_none() && open && !broken);
                                let Command::Pass(Order::Write { piece, rounds }) = command else { panic!("not a refill") };
                                assert_eq!(rounds[0].from, Pos::of(through + 6 * (1 + pending.len())));
                                pending.push_back(piece);
                                assert!(pending.len() < 3);
                            }
                            assert!(d.next_pipeline(Time(now.0 + 500)).is_none(), "late board issued twice");
                        }
                        assert_eq!(d.clone().fault().contains(&id), open);
                        let mut target = passage(through + 1, 6);
                        if i == 0 {
                            match event {
                                Event::Miss(n) | Event::End(n) => {
                                    target.truncate(n + 1);
                                    target[n] = if matches!(event, Event::End(_)) { END } else { CHANGED };
                                }
                                _ => {}
                            }
                        }
                        let got = d.done(piece, reply(target.clone()));
                        if !open || broken {
                            assert!(got.is_empty(), "a void answer reached the client");
                        } else {
                            assert_eq!(got.len(), 1);
                            assert_eq!(got[0].words, target);
                            through += target.len();
                            open = !matches!(event, Event::End(_));
                            assert_eq!(got[0].finish, (!open).then_some(Finish::EndWord(END)));
                            broken = matches!(event, Event::Miss(_));
                            // A stop string closes the door's Answer after
                            // it has received words. It sends the same Gone.
                            if matches!(event, Event::Stop) {
                                assert!(d.leave(id));
                                open = false;
                            }
                        }
                        i += 1;
                    }
                    if open {
                        assert_eq!(d.running[0].done, Pos::of(through));
                        assert!(d.leave(id));
                    }
                    let other = second.unwrap();
                    let Some(Command::Pass(Order::Read { piece, chunks })) = d.next_pipeline(Time(10_000)) else { panic!("second blocked") };
                    let Chunk::Read(p) = &chunks[0] else { panic!("waiting reader") };
                    assert_eq!(p.chat, other);
                    let got = d.done(piece, reply(vec![CHANGED]));
                    assert_eq!(got[0].finish, Some(Finish::Length));
                    assert!(d.is_idle());
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 2 * (15 * (2 + 3 + 4)));
}
