// SPDX-License-Identifier: Apache-2.0
//! Recorded round on one card. Run the binary with the folder of the built libraries.
//! Capped zeros, then the relative scores of the five leaders in the recorded Muse answers
//! question one, as logit biases. The mask makes that conditional distribution exact.

use card::{Done, Machine, Orders};
use desk::Draw;
use doors::{Ground, Kernels, draw, head};
use layers::dice::{self, Basis, Batch, Penalties, Request, Route};
use model::{Lay, Letter, Step};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Duration;
use units::{Pos, Word};

const WORDS: i32 = 202_048;
const TIME: Duration = Duration::from_secs(5);
static STOP: AtomicBool = AtomicBool::new(false);

fn main() -> Done {
    card::prepare(card::Layout::Usual)?;
    let path = PathBuf::from(std::env::args_os().nth(1).expect("kernel library folder"));
    let machine = Machine::start(&STOP)?;
    let devices = machine.cards()?;
    let [(bus, name)] = &devices[..] else { panic!("select one free test card") };
    machine.on(bus, 0, |card| {
        let kernels = Kernels::open(&path)?;
        let queue = card.queue(0, 0)?;
        kernels.prepare(&queue)?;
        let mut lay = Lay::default();
        let scores = lay.fit(head::Capped::scores_bytes(1, WORDS));
        let found = lay.fit(head::Capped::found_bytes());
        let best = lay.fit(draw::Tiles::best_bytes(1, WORDS));
        let dice = lay.take(dice::bytes(1));
        let changes = lay.fit(draw::Adjust::changes_bytes(4));
        let which = lay.fit(draw::Mask::which_bytes(1));
        let allowed = lay.fit(draw::Mask::allowed_bytes(1, WORDS));
        let requests = lay.fit(draw::Logprobs::requests_bytes(1));
        let drawn = lay.fit(draw::Choose::drawn_bytes(1));
        let other = lay.fit(draw::Pick::drawn_bytes(1));
        let logs = lay.fit(draw::Logprobs::logs_bytes(1));
        let (rows, words, columns, parts, first) = (1, WORDS, WORDS, 1, 0);
        let steps: [Step; 7] = [
            head::Capped { rows, columns, words, cap: 20., scores, found, best: drawn }.into(),
            draw::Adjust { rows, columns, words, first, count: 4, changes, scores }.into(),
            draw::Mask { rows, columns, words, first, count: 1, which, allowed, scores }.into(),
            draw::Tiles { rows, columns, words, first, scores, best }.into(),
            draw::Choose { rows, columns, words, parts, best, dice, drawn }.into(),
            draw::Pick { rows, columns, words, parts, scores, dice, drawn: other }.into(),
            draw::Logprobs { rows, columns, words, parts, count: 1, requests, scores, dice, drawn, logs }.into(),
        ];
        model::audit(&steps, &[scores, dice, changes, which, allowed, requests]).unwrap();
        let base = 0x1000_0000_0000;
        let size = lay.used().next_multiple_of(card::Sort::Card.page());
        let mut space = card.space(&[base..base + size])?;
        space.lay(base, &[&card.pages(size)?])?;
        let host = card.host_block(size as usize)?;
        let ground = Ground { here: space.place(base, size).unwrap(), host: host.place(), peers: vec![] };
        let round = card.record(0, |lane| {
            for step in &steps {
                let Step::Run(launch) = step else { unreachable!() };
                kernels.launch(&lane, &ground, launch)?;
            }
            Ok(())
        })?;

        let batch = Batch::new(1, WORDS as u32).unwrap();
        let request = [Request::new(0, 5, Basis::Drawn).unwrap()];
        let ask = Draw::new(1., 0.95, 64, 0., 7).unwrap();
        let penalties = Penalties::new(0., 0., 1.).unwrap();
        let edits = [(563, -1.1015625), (1154, -0.6328125), (3815, -0.28125), (64797, -1.9453125)]
            .map(|(id, bias)| penalties.change(0, Word(id), bias, false, 0).unwrap());
        let mut bits = vec![0u64; allowed.bytes as usize / 8];
        let leaders = [919, 3815, 1154, 563, 64797];
        for id in leaders {
            bits[id / 64] |= 1 << (id % 64);
        }
        let host_at = |spot: doors::Spot| ground.host.part(spot.at, spot.bytes).unwrap();
        // The full-ID NumPy oracle in reference.py, positions 70, 71 and 72.
        for (pos, expected) in [(70, 919), (71, 1154), (72, 3815), (70, 919)] {
            // SAFETY: this block is ours until we enqueue the letter. Each prior round finished.
            let mut letter = Letter::new(unsafe { ground.host.on_host() }.unwrap());
            letter.put(scores).fill(0);
            assert_eq!(dice::put(&mut letter, dice, &[(ask, Pos(pos))]).unwrap(), Route::Bounded);
            batch.changes(&mut letter, changes, &edits).unwrap();
            batch.masks(&mut letter, which, allowed, &[(0, &bits)]).unwrap();
            batch.requests(&mut letter, requests, &request).unwrap();
            let parts = letter.parts().to_vec();
            drop(letter);
            for (target, offset) in parts {
                queue.copy(ground.place(target)?, ground.host.part(offset as u64, target.bytes).unwrap())?;
            }
            queue.run(&round)?;
            for spot in [drawn, other, logs] {
                queue.copy(host_at(spot), ground.place(spot)?)?;
            }
            queue.finish(TIME)?;
            // SAFETY: the queue has finished and these three host regions are disjoint.
            let (compact, full, line) = (host_at(drawn), host_at(other), host_at(logs));
            let (a, b, c) = unsafe { (compact.on_host(), full.on_host(), line.on_host()) };
            let ids = batch.words(a.unwrap()).unwrap();
            assert_eq!(ids, [Word(expected)]);
            assert_eq!(batch.words(b.unwrap()).unwrap(), [Word(expected)]);
            let reply = batch.logprobs(c.unwrap(), &ids, &request).unwrap();
            let top = &reply[0].top;
            assert_eq!(top.iter().map(|l| l.word.0 as usize).collect::<Vec<_>>(), leaders);
            let z = [0., -0.28125, -0.6328125, -1.1015625, -1.9453125].map(f64::exp).iter().sum::<f64>().ln();
            assert!((f64::from(top[0].logprob) + z).abs() < 1e-7);
            println!("{name} position {pos} word {expected} log {}", reply[0].drawn.logprob);
        }
        Ok(())
    })
}
