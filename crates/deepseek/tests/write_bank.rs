// SPDX-License-Identifier: Apache-2.0
//! The idle probe replays the first recorded write after the two warm reads.
//! A copied read packet may still have a Ready header in the host mapping.
use deepseek::DeepSeek;
use doors::{Launch, Spot};
use model::{Family, Part, Step, Wishes};

fn banks(steps: Vec<Step>) -> Vec<Spot> {
    steps.into_iter().filter_map(|step| match step {
        Step::Run(Launch::LinksStage(d)) => Some(d.rail),
        _ => None,
    }).collect()
}

#[test]
fn warm_reads_leave_the_first_write_rail_empty() {
    let config = json::parse(include_bytes!("1214.json")).unwrap();
    for cards in [12, 8] {
        let choices = if cards == 12 { pack::deepseek::Choices::published() } else { pack::deepseek::Choices::mia() };
        let model = DeepSeek::with_choices(config.at("config").object().unwrap(), cards, &choices).unwrap();
        let fit = model.fit(31998 << 20, &Wishes::default()).unwrap();
        // Both ends of every link must keep the first write out of the
        // space occupied by a warm read, even on a shortened seven-row pass.
        for (rank, part) in fit.parts.into_iter().enumerate() {
            let probe = banks(part.steps(&part.recorded()[0]));
            // The rounds take turns between two places, and neither reaches into the other.
            let mut places: Vec<Spot> = part.recorded().iter().flat_map(|s| banks(part.steps(s))).map(|s| s.part(0, 64 + 6 * 23133)).collect();
            places.sort_by_key(|s| (format!("{:?}", s.on), s.at));
            places.dedup();
            // Two at each end of a link; board Y of three has two links.
            assert_eq!(places.len(), if cards == 12 && rank / 4 == 1 { 4 } else { 2 }, "rank {rank}: {places:?}");
            assert!(places.windows(2).all(|two| two[0].on != two[1].on || two[0].end() <= two[1].at), "rank {rank}: {places:?}");
            let reads: Vec<_> = part.others().iter().flat_map(|s| banks(part.steps(s))).collect();
            assert!(!probe.is_empty() && !reads.is_empty());
            for r in reads {
                for w in &probe {
                    assert!(r.on != w.on || r.end() <= w.at || w.end() <= r.at,
                        "rank {rank} warm read {r:?} overlaps first write {w:?}");
                }
            }
        }
    }
}
