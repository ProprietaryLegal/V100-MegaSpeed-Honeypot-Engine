// SPDX-License-Identifier: Apache-2.0
//! Replay the lender's entry to Spread, just after accepting each hand-off.
//! The desk ordering and cuts are from the 29 December V100 run. Only the
//! late arrival is forced. Two actual devices stand for the two exchanging ranks.
use super::*;
use card::Machine;
use std::sync::atomic::AtomicBool;
use units::Pos;

#[test]
#[ignore = "two reserved cards and the links library, kernel folder on stdin"]
fn a_late_rank_does_not_start_its_peers_device_deadline() {
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = &Machine::start(&STOP).unwrap();
    let cards = machine.cards().unwrap();
    assert_eq!(cards.len(), 2);
    let mut path = String::new();
    std::io::stdin().read_line(&mut path).unwrap();
    let kernels = &Kernels::open(std::path::Path::new(path.trim())).unwrap();
    let results = std::thread::scope(|scope| {
        let jobs: Vec<_> = peers::ports(2).unwrap().into_iter().enumerate().map(|(rank, port)| {
            let bus = &cards[rank].0;
            scope.spawn(move || machine.on(bus, rank as u32, |card| play(card, kernels, rank, port)))
        }).collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect::<Vec<_>>()
    });
    for result in &results { eprintln!("{result:?}") }
    for result in results { result.unwrap() }
}

fn play(card: &Card<'_>, kernels: &Kernels, rank: usize, port: peers::Port) -> Done {
    let q = card.queue(0, 0)?;
    kernels.prepare(&q)?;
    let bytes = 64 << 20;
    let (base, mut space) = card.trial_space(bytes)?;
    space.lay(base, &[&card.pages(bytes)?])?;
    let here = space.place(base, bytes).unwrap();
    let (peers, ready) = port.open(card, &q, here)?;
    let (host, _pair) = card.pair(1, rank, bytes)?;
    let ground = Ground { here, host, peers };
    let board = card.team_passes(1, rank, 2)?.connect(card)?;
    let link = Wire { board: &board, sample: None, ground: &ground, queue: &q, kernels, cut: 24 };
    let mailbox = |i| Spot { on: if i == rank { On::Here } else { On::Peer(i as u8) }, at: 0, bytes: 288 };
    let report = card.host_block(16)?.place().part(0, 16).unwrap();
    q.fill(here, Fill::Bytes(0))?;
    q.finish(START)?;
    ready.wait(|| Ok(()))?;
    let mut exchanges = 0u64;
    let mut piece = 2007;
    for (start, length, whole) in [(153, 7990, 8143), (154, 29920, 30074), (154, 7 * 8192, 119846)] {
        for at in (start..start + length).step_by(8192) {
            let mut from = Pos(at);
            let rows = Rows((start + length - at).min(8192));
            eprintln!("rank {rank} piece {piece} from {at} rows {}", rows.0);
            for cut in desk::relay::pieces(rows, Rows(whole)) {
                if rank == 0 && from == Pos(49306) {
                    assert_eq!(piece, 2018);
                    // The sender's checks can finish at very different times.
                    // Hold one rank beyond the patience of exchange.cuh::meet.
                    std::thread::sleep(Duration::from_millis(5_060));
                }
                let local = Spot { on: On::Here, at: 4096, bytes: u64::from(cut.0) * 6656 * 2 };
                let spread = doors::links::Spread {
                    rank: rank as i32, cards: 2, stride: 16, box0: mailbox(0), box1: mailbox(1),
                    box2: None, box3: None, rows: cut.0 as i32, first: 0, local,
                    peer0: Spot { on: On::Peer(1 - rank as u8), ..local }, peer1: None, peer2: None,
                };
                link.run(&[spread.into()])?;
                q.copy(report, here.part(0, 16).unwrap())?;
                q.finish(START)?;
                // SAFETY: the stream is dry and no other thread uses this report.
                let header = unsafe { report.on_host() }.unwrap();
                peers::check(rank, header)?;
                // own.cu::links_spread publishes before and after copying the rows.
                exchanges += 2;
                assert_eq!(u64::from_le_bytes(header[8..].try_into().unwrap()), exchanges);
                from = from.plus(cut);
            }
            assert_eq!(from, Pos(at).plus(rows));
            piece += 1;
        }
    }
    assert_eq!(piece, 2019);
    Ok(())
}
