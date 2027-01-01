// SPDX-License-Identifier: Apache-2.0
//! End-to-end check that `engine` verifies staged slot reuse off the desk's thread
//! and refreshes its snapshot whenever a slot changes.

use desk::{Chunk, Cut, DeepSeekV41, Drafts, Draw, Memory, Model, Order, Pos, Prefix, Question, Reading, Record, Rows, Said, Settings, Sizes, Start, Word};
use runner::Errand;
use std::num::{NonZeroU8, NonZeroUsize};
use std::sync::Arc;
use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;
use talk::{Engine, Facts, News};
use watch::Watch;

#[derive(Clone, Debug)]
struct Staged(DeepSeekV41);

impl Model for Staged {
    type Memory = Memory;
    type Proposal = Drafts;
    fn sizes(&self) -> Sizes { self.0.sizes() }
    fn lag(&self) -> &[u8] { self.0.lag() }
    fn lends(&self) -> bool { self.0.lends() }
    fn next_chunk(&self, r: &Reading) -> Cut { self.0.next_chunk(r) }
    fn unused(&self) -> Memory { self.0.unused() }
    fn begin(&self, m: &mut Memory, s: Start, saved: Option<Memory>) { self.0.begin(m, s, saved) }
    fn ordered(&self, m: &mut Memory, to: Pos, p: &Arc<[Word]>) { self.0.ordered(m, to, p) }
    fn pick_up(&self, m: &Memory, r: Option<&Record>, w: &[Word]) -> Option<Start> { self.0.pick_up(m, r, w) }
    fn pick_up_with_prefix<'a>(
        &self,
        m: &Memory,
        r: Option<&Record>,
        w: &[Word],
        rp: Option<&Prefix>,
        cp: Option<&Prefix>,
        qp: &dyn Fn() -> Option<&'a Prefix>,
    ) -> Option<Start> {
        self.0.pick_up_with_prefix(m, r, w, rp, cp, qp)
    }
    fn reach(&self) -> Rows { self.0.reach() }
}

fn words(len: usize, seed: u32) -> Vec<Word> {
    (0..len as u32)
        .map(|i| Word(100 + i.wrapping_mul(2654435761).wrapping_add(seed) % 100_000))
        .collect()
}

#[test]
fn engine_off_thread_verify_reuses_exact_slot_and_rejects_mismatch() {
    let model = Staged(DeepSeekV41::three_stages());
    let settings = Settings { slots: 4, longest: Pos(65_536), company_us: 60_000_000 };
    let facts = Facts { name: "test".into(), longest: settings.longest, words: 100_000 };
    let (tx, rx) = channel();
    let watch = Watch::start(NonZeroU8::new(1).unwrap(), NonZeroUsize::new(32).unwrap(), Duration::from_secs(10)).unwrap();
    let (running, teller, work) = engine::open(facts, model, settings, vec![tx], watch);

    let desk_thread = thread::spawn(move || work.run());
    let card_thread = thread::spawn(move || {
        let mut starts = Vec::new();
        while let Ok(errand) = rx.recv() {
            match errand {
                Errand::Probe(probe) => {
                    probe.done(units::CardNo(0), probe.number()).unwrap();
                }
                Errand::Order(order, round) => {
                    match &*order {
                        Order::Read { chunks, .. } => {
                            if let Chunk::Read(p) = &chunks[0]
                                && let Some(s) = p.start
                            {
                                starts.push((p.chat, p.slot, s));
                            }
                        }
                        Order::Part { work, .. } => {
                            if let Some(Some(w)) = work.first()
                                && w.first == 0
                                && let Some(s) = w.chunk.start
                            {
                                starts.push((w.chunk.chat, w.chunk.slot, s));
                            }
                        }
                        _ => {}
                    }
                    let said = order
                        .answers()
                        .iter()
                        .map(|_| Said { words: vec![Word(7)], logs: None, drafts: Drafts::default() })
                        .collect();
                    round.done(units::CardNo(0), round.number()).unwrap();
                    teller.done(order.piece(), said);
                }
            }
        }
        starts
    });

    let run_chat = |prompt: Vec<Word>| {
        let q = Question { prompt: prompt.into(), most: Rows(1), ends: [].into(), draw: Draw::Greedy, more: None };
        let ans = running.ask(q).unwrap();
        while let Ok(news) = ans.news.recv() {
            if matches!(news, News::End(_)) {
                break;
            }
        }
    };

    let p0 = words(2_048, 1);
    let p1 = words(2_048, 2);
    run_chat(p0.clone());
    run_chat(p1.clone());

    // Exact next turn behind p1: must reuse slot 1 at 2032.
    let mut cont = p1.clone();
    cont.push(Word(7));
    cont.extend_from_slice(&words(128, 9));
    run_chat(cont);

    // Non-matching prompt differing only at word 500: must start empty.
    let mut diff = p0.clone();
    diff[500] = Word(diff[500].0 ^ 1);
    run_chat(diff);

    running.end();
    desk_thread.join().unwrap();
    let starts = card_thread.join().unwrap();
    assert_eq!(starts.len(), 4);
    assert_eq!(starts[0].2, Start::Empty);
    assert_eq!(starts[1].2, Start::Empty);
    assert_eq!((starts[2].1, starts[2].2), (starts[1].1, Start::Slot { at: Pos(2032), from_copy: false }));
    assert_eq!(starts[3].2, Start::Empty);
}
