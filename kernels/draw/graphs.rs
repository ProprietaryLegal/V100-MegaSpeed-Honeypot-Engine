// SPDX-License-Identifier: Apache-2.0
//! Host time for Runner::send, excluding the wait for the GPU. Use the real
//! 52-layer plan and its blank letters. All weight addresses read zeroes from
//! the same physical slab. This measures submission only, never model speed.
use card::{Done, Fill, Machine, Orders};
use doors::{Ground, Kernels};
use layers::dice::Route;
use model::{Family, Letter, Part, Wishes};
use muse::{Asks, Muse, Need, Pages, Proposal, Shape};
use pack::Pack;
use runner::graphs::{Graphs, put};
use std::{
    collections::HashMap,
    path::Path,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};
use units::{Pos, Rows};

fn main() -> Done {
    card::prepare(card::Layout::Usual)?;
    let args: Vec<_> = std::env::args().collect();
    let pack = Pack::open(Path::new(&args[1])).unwrap();
    let family = Muse::read(&[pack.head()]).unwrap();
    let part = family
        .share_with(
            Pages { common: 16, window: 16 },
            Need {
                longest: Pos(256),
                chats: 1,
                pass: 64,
            },
            &Wishes {
                drafts: Some(Rows(0)),
                ..Wishes::default()
            },
        )
        .unwrap();
    let kernels = Kernels::open(Path::new(&args[2]))?;
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = Machine::start(&STOP)?;
    let cards = machine.cards()?;
    assert!(cards.len() == 1 && cards[0].1.contains("RTX 3090"));
    machine.on(&cards[0].0, 0, move |card| {
        let plan = part.plan();
        const BASE: u64 = 0x1000_0000_0000;
        const SLAB: u64 = 256 << 20;
        let q = card.queue(0, 0)?;
        kernels.prepare(&q)?;
        let bytes = plan.here.next_multiple_of(card::Sort::Card.page());
        let prefix = plan.weights.end() / SLAB * SLAB;
        println!("physical {} bytes", SLAB + bytes - prefix);
        assert!(SLAB + bytes - prefix < 2 << 30);
        let mut space = card.space(std::slice::from_ref(&(BASE..BASE + bytes)))?;
        let slab = card.pages(SLAB)?;
        let rest = card.pages(bytes - prefix)?;
        let mut pages = vec![&slab; (prefix / SLAB) as usize];
        pages.push(&rest);
        space.lay(BASE, &pages)?;
        let here = space.place(BASE, bytes).unwrap();
        let letter = card.host_block(plan.letter as usize)?;
        let answer = card.host_block(plan.answer.bytes as usize)?;
        let ground = Ground {
            here,
            host: answer.place(),
            peers: vec![],
        };
        q.fill(here.part(0, SLAB).unwrap(), Fill::Bytes(0))?;
        q.fill(here.part(prefix, bytes - prefix).unwrap(), Fill::Bytes(0))?;
        let wait = || q.finish(Duration::from_secs(5));
        wait()?;
        let new = Graphs::record(card, &kernels, &ground, &part)?;
        let mut old = HashMap::new();
        for mut shape in part.recorded() {
            for route in [Route::Greedy, Route::Bounded] {
                if shape.asking().is_empty() && route == Route::Bounded {
                    continue;
                }
                if let Shape::Alone { route: r, .. } = &mut shape {
                    *r = route
                }
                let steps = part.steps(&shape);
                let graph = card.record(0, |lane| steps.iter().try_for_each(|s| put(&kernels, &ground, &lane, s)))?;
                old.insert(shape.clone(), graph);
            }
        }
        assert_eq!(old.len(), 38);
        let one = |route| Shape::Alone {
            rows: 1,
            asks: Asks::All,
            route,
            drafts: Proposal::None,
        };
        let mask = Shape::Scored {
            base: Box::new(one(Route::Bounded)),
            changes: 0,
            masks: 1,
            logs: 0,
        };
        let scored = Shape::Scored {
            base: Box::new(one(Route::Bounded)),
            changes: 1,
            masks: 1,
            logs: 1,
        };
        for (name, shape) in [
            ("plain", one(Route::Greedy)),
            ("drawn", one(Route::Bounded)),
            ("mask", mask),
            ("constrained", scored),
        ] {
            // SAFETY: the previous case's last submission has completed.
            let mut l = Letter::new(unsafe { letter.bytes() });
            part.blank(&shape, &mut l);
            let send = |split| -> Done {
                for &(spot, offset) in l.parts() {
                    q.copy(ground.place(spot)?, letter.place().part(offset as u64, spot.bytes).unwrap())?;
                }
                if split {
                    new.run(&part, &q, &kernels, &ground, &shape)?;
                } else if let Some(graph) = old.get(&shape) {
                    q.run(graph)?;
                } else {
                    for s in part.steps(&shape) {
                        put(&kernels, &ground, &q, &s)?
                    }
                }
                let n = part.answer_bytes(&shape);
                q.copy(answer.place().part(0, n).unwrap(), ground.place(plan.answer.part(0, n))?)?;
                q.tick()?;
                Ok(())
            };
            let mut samples = [vec![], vec![]];
            for i in 0..34 {
                for split in [i % 2 == 0, i % 2 != 0] {
                    let start = Instant::now();
                    send(split)?;
                    let ns = start.elapsed().as_nanos();
                    wait()?;
                    if i >= 2 {
                        samples[split as usize].push(ns)
                    }
                }
            }
            for (mode, mut ns) in ["before", "after"].into_iter().zip(samples) {
                ns.sort_unstable();
                println!(
                    "{name} {mode} host ns n={} median={} p90={} {:?}",
                    ns.len(),
                    ns[16],
                    ns[28],
                    ns
                );
            }
        }
        Ok(())
    })
}
