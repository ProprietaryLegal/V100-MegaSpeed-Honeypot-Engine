// SPDX-License-Identifier: Apache-2.0
//! Check the real eight-rank headers with the same build choice as the server.
#![cfg(not(feature = "host-experts"))]

use deepseek::DeepSeek;
use doors::Launch;
use model::{Family, Part, Step, Wishes};
use std::{env, path::PathBuf};
use units::{Pos, Rows};

#[test]
#[ignore = "set HONEYPOT_EXPERT_PACK8 to a recut eight-rank pack"]
fn reader_keeps_the_card_writer() {
    let root = PathBuf::from(env::var_os("HONEYPOT_EXPERT_PACK8").unwrap());
    let packs: Vec<_> = (0..8)
        .map(|rank| pack::Pack::open(root.join(format!("rank{rank}.hpk"))).unwrap())
        .collect();
    let family = DeepSeek::read(&packs.iter().map(pack::Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes {
        longest: Some(Pos(524_288)),
        chats: Some(1),
        pass: Some(Rows(32_736)),
        ..Wishes::default()
    };
    let fit = family.fit(33_775_157_248, &wishes).unwrap();
    assert_eq!(fit.parts.len(), 8);
    for (rank, part) in fit.parts.iter().enumerate() {
        assert_eq!(part.host_exchange(), if rank == 7 { 2 * (84 << 20) } else { 0 });
        let mut counts = [0; 2];
        let mut pending = None;
        for step in part.steps(&part.recorded()[0]) {
            match step {
                Step::Run(Launch::ExpertsHostSix(_)) => panic!("host write on rank {rank}"),
                Step::Run(Launch::ExpertsPlacedSix(d)) => {
                    assert!(pending.replace((d.carried, d.places, d.cache)).is_none());
                    counts[0] += 1;
                }
                Step::Run(Launch::ExpertsKeepSix(d)) => {
                    assert_eq!(pending.take(), Some((d.carried, d.places, d.cache)));
                    counts[1] += 1;
                }
                _ => (),
            }
        }
        assert_eq!(counts, [20, 20], "rank {rank}");
    }
}
