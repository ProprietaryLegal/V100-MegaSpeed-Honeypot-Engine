// SPDX-License-Identifier: Apache-2.0
//! On one otherwise idle card, replace a recording while its last launch is still in line.
use card::{Done, Fill, Layout, Machine, Orders, Sort};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

fn resident_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|line| line.starts_with("VmRSS:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

fn main() -> Done {
    card::prepare(Layout::Usual)?;
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = Machine::start(&STOP)?;
    let cards = machine.cards()?;
    assert_eq!(cards.len(), 1, "select one card with CUDA_VISIBLE_DEVICES");
    machine.on(&cards[0].0, 0, |card| {
        let queue = card.queue(1, 0)?;
        let (base, bytes) = (0x1000_0000_0000, Sort::Card.page());
        let mut space = card.space(&[base..base + bytes])?;
        space.lay(base, &[&card.pages(bytes)?])?;
        let word = space.place(base, 4).unwrap();
        let answer = card.host_block(4)?;
        let replace = |turn: u32| -> Done {
            let round = card.record(0, |lane| {
                for i in 0..128 {
                    lane.fill(word, Fill::Words(turn * 128 + i))?;
                }
                Ok(())
            })?;
            queue.run(&round)?;
            card.forget(round)?;
            queue.copy(answer.place().part(0, 4).unwrap(), word)?;
            queue.finish(Duration::from_secs(1))?;
            assert_eq!(answer.word(0), (turn + 1) * 128 - 1);
            Ok(())
        };
        for turn in 0..32 {
            replace(turn)?;
        }
        let before = resident_kib();
        for turn in 32..544 {
            replace(turn)?;
        }
        let after = resident_kib();
        println!("512 replacements of 128 nodes, resident KiB {before} -> {after}");
        // Allow 16 MiB of allocator slack. A retained 256 bytes per node alone fills it.
        assert!(after < before + 16 * 1024, "recordings accumulate in host memory");
        Ok(())
    })
}
