// SPDX-License-Identifier: Apache-2.0
//! Exercise the runner's fixed addresses, real card threads, startup checks and a recorded door.
use card::{Done, Fault, Fill, Layout, Machine, Orders, peers};
use doors::{Ground, Kernels, On, Spot, links};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

const LIMIT: Duration = Duration::from_secs(2);

fn main() -> Done {
    card::prepare(Layout::Usual)?;
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = Machine::start(&STOP)?;
    let cards = machine.cards()?;
    let mode = std::env::args().nth(1).expect("links_check map | LIBRARY_FOLDER");
    let count = cards.len();
    let ports = peers::ports(count)?;
    std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for (rank, ((bus, _), port)) in cards.iter().zip(ports).enumerate() {
            let (machine, mode) = (&machine, mode.as_str());
            jobs.push(scope.spawn(move || {
                machine.on(bus, rank as u32, move |card| {
                    let queue = card.queue(0, 0)?;
                    let base = 0x1000_0000_0000 + ((rank as u64) << 40);
                    let bytes = card::Sort::Card.page();
                    let mut space = card.space(std::slice::from_ref(&(base..base + bytes)))?;
                    space.lay(base, &[&card.pages(bytes)?])?;
                    let here = space.place(base, bytes).unwrap();
                    let (peers, ready) = port.open(card, &queue, here)?;
                    assert_eq!(peers.len(), count);
                    for (i, p) in peers.iter().enumerate() {
                        assert_eq!(p.address(), 0x1000_0000_0000 + ((i as u64) << 40));
                    }
                    if mode == "map" {
                        ready.wait()?;
                        println!("rank {rank} verified {} directed neighbours", count - 1);
                        return Ok(());
                    }
                    let kernels = Kernels::open(Path::new(mode))?;
                    kernels.prepare(&queue)?;
                    let host = card.host_block(16384)?;
                    let ground = Ground {
                        here,
                        host: host.place(),
                        peers,
                    };
                    let mailbox = |n| Spot {
                        on: if n as usize == rank { On::Here } else { On::Peer(n) },
                        at: 0,
                        bytes: 1 << 20,
                    };
                    let hidden = Spot {
                        on: On::Here,
                        at: 1 << 20,
                        bytes: 2 * 6656,
                    };
                    let sum = links::Sum {
                        rank: rank as i32,
                        cards: count as i32,
                        stride: 2 * 6656,
                        box0: mailbox(0),
                        box1: mailbox(1),
                        box2: (count == 4).then(|| mailbox(2)),
                        box3: (count == 4).then(|| mailbox(3)),
                        rows: 1,
                        width: 6656,
                        hidden,
                    };
                    let input = ground.place(hidden)?;
                    queue.fill(here, Fill::Bytes(0))?;
                    queue.finish(LIMIT)?;
                    let round = card.record(0, |lane| kernels.launch(&lane, &ground, &sum.into()))?;
                    assert!(round.nodes() > 0);
                    ready.wait()?;
                    for step in 1..=33 {
                        // Halves 1, 2, 4, 8, then their negatives, alternating on every replay.
                        let sign = if step % 2 == 0 { 0x8000 } else { 0 };
                        queue.fill(input, Fill::Pairs((0x3c00 + 1024 * rank as u16) | sign))?;
                        queue.run(&round)?;
                        queue.copy(host.place().part(0, 16).unwrap(), here.part(0, 16).unwrap())?;
                        queue.copy(host.place().part(16, hidden.bytes).unwrap(), input)?;
                        queue.finish(LIMIT)?;
                        // SAFETY: the only queue has finished the two copies.
                        let answer = unsafe { host.bytes() };
                        peers::check(rank, &answer[..16])?;
                        let generation = u64::from_le_bytes(answer[8..16].try_into().unwrap());
                        let expected = (if count == 2 { 0x4200u16 } else { 0x4b80u16 }) | sign;
                        if generation != step
                            || answer[16..16 + hidden.bytes as usize]
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .any(|x| *x != expected.to_le_bytes())
                        {
                            return Err(Fault::refused(format!(
                                "rank {rank}, replay {step}, generation {generation}, expected {expected:#x}"
                            )));
                        }
                    }
                    println!("rank {rank}, 33 recorded exchanges, all 6656 values each");
                    Ok(())
                })
            }));
        }
        jobs.into_iter().try_for_each(|job| job.join().unwrap())
    })
}
