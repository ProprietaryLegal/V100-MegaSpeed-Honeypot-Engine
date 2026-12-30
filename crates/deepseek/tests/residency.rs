// SPDX-License-Identifier: Apache-2.0
//! A TP4 lane keeps its quarter across the cut at layer 20.
use deepseek::{Image, Sizes};
use pack::Rank;

#[test]
fn only_target_experts_leave_the_rank_files() {
    let source = json::parse(include_bytes!("1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    // Independent sums of the published pack's stripes, padded to 256 and then 2 MiB per file.
    for (first, bytes) in [(0, 3_680_501_760usize), (4, 7_386_169_344)] {
        for lane in 0..4 {
            let rank = Rank::new(first + lane, 8).unwrap();
            let image = Image::with_planes(&sizes, rank).unwrap();
            assert_eq!(image.bytes(), bytes);
            assert!(image.planes && image.banks.is_empty());
            for layer in 0..40 {
                assert_eq!(
                    image.spans.contains_key(&format!("{layer}.six.shared")),
                    (layer < 20) == (first == 0)
                );
                assert!(!image.spans.contains_key(&format!("{layer}.up")));
                assert!(!image.spans.contains_key(&format!("{layer}.down")));
            }
            assert!(
                image
                    .stripes
                    .iter()
                    .all(|s| !s.name.starts_with("layers.") || !s.name.contains(".ffn.experts."))
            );
            for layer in 40..43 {
                if first == 4 {
                    let bytes = |k| image.spans[&format!("{layer}.{k}")].len();
                    assert_eq!(bytes("up") + bytes("down"), 128 * 3 * 5120 * 576 * 17 / 32);
                } else {
                    assert!(!image.spans.contains_key(&format!("{layer}.up")));
                }
            }
            let mut head = image
                .reserved_head(config.clone(), include_str!("index.sha256").trim())
                .unwrap();
            image.verify(&head).unwrap();
            let tables = head
                .sizes
                .get("host_tables")
                .unwrap()
                .at("tables")
                .object()
                .unwrap();
            let host = tables
                .get("routed")
                .unwrap()
                .at("routed")
                .whole::<u64>()
                .unwrap();
            assert_eq!(host, 40 * 384 * 3 * 5120 * 2304 * 17 / 32);
            head.tensors[0].name = "head.weight".into();
            assert!(image.verify(&head).is_err());
        }
    }
}

fn family(cards: usize) -> deepseek::DeepSeek {
    use model::Family;
    let source = json::parse(include_bytes!("1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = Sizes::read(config).unwrap();
    let heads = (0..cards)
        .map(|rank| {
            Image::with_planes(&sizes, Rank::new(rank, cards).unwrap())
                .unwrap()
                .reserved_head(config.clone(), include_str!("index.sha256").trim())
                .unwrap()
        })
        .collect::<Vec<_>>();
    deepseek::DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap()
}

#[test]
fn two_stages_use_the_same_tp4_doors_and_one_host_copy() {
    use doors::{Launch, On};
    use model::{Family, Part, Step, Wishes};
    let family = family(8);
    let wishes = Wishes {
        chats: Some(1),
        ..Wishes::default()
    };
    let room = 33_775_157_248;
    let fit = family.fit(room, &wishes).unwrap();
    let each = 20 * 384 * 3 * 5120 * 576 * 17u64 / 32;
    // "check" reports these separately from the shared routed table.
    assert_eq!(family.host_bytes(), 1_481_044_480);
    assert_eq!(fit.parts.len(), 8);
    let mut board = Vec::new();
    for (rank, p) in fit.parts.iter().enumerate() {
        let plan = p.plan();
        // The first real boot exhausted device memory before opening the
        // streams. Include a 64-bit address for each host page, in 64 MiB units.
        let maps = ((1_481_048_064 + 8 * each) / 4096 * 8).next_multiple_of(64 << 20);
        assert_eq!(maps, 576 << 20);
        assert!(plan.here + (256 << 20) + maps <= room);
        let mut used = vec![];
        let mut history = vec![];
        let steps = p.steps(&p.recorded()[0]);
        let mut transfers = 0;
        for step in steps {
            match step {
                Step::Run(Launch::ExpertsPlacedSix(d)) => {
                    assert_eq!(d.rows, 6);
                    assert_eq!(d.up.bytes, 384 * 1152 * 2560);
                    assert_eq!(d.up_scale.bytes, 384 * 1152 * 160);
                    assert_eq!(d.down.bytes, 384 * 5120 * 288);
                    assert_eq!(d.down_scale.bytes, 384 * 5120 * 18);
                    assert_eq!(d.cache.on, On::Here);
                    assert_eq!(d.cache.bytes, d.slots as u64 * 4_700_160);
                    assert_eq!(d.places.bytes, 384 * 4);
                    used.push(d);
                }
                Step::Run(Launch::ExpertsKeepSix(d)) => {
                    let written = used.last().unwrap();
                    assert_eq!(written.carried, d.carried);
                    assert_eq!(d.carried.on, On::Here);
                    assert_eq!(d.carried.bytes, 36 * 4_700_160);
                    assert_eq!((d.ids, d.rows), (written.ids, written.rows));
                    assert_eq!((d.cache, d.places), (written.cache, written.places));
                    assert_eq!(d.history.bytes, 384 * 4);
                    assert!(!history.contains(&d.history));
                    history.push(d.history);
                }
                Step::Run(Launch::LinksStage(d)) => {
                    assert_eq!(d.peer as usize, rank ^ 4);
                    assert!(d.mirror.is_none() && d.blocks.is_none());
                    transfers += 1;
                }
                _ => (),
            }
        }
        assert_eq!(transfers, 1);
        assert_eq!(used.len(), 20);
        assert_eq!(history.len(), 20);
        // Public c1 fit split. Count the distinct hits in each 16-place
        // band over 34,849 turns and take the highest prices on this board.
        let expected = if rank < 4 {
            [352, 352, 304, 280, 320, 320, 272, 256, 256, 256, 272, 272, 288, 320, 272, 320, 240, 288, 272, 336]
        } else {
            [224, 224, 240, 304, 224, 208, 240, 256, 240, 256, 256, 272, 256, 260, 272, 272, 256, 272, 272, 288]
        };
        assert_eq!(expected.iter().sum::<usize>(), if rank < 4 { 5848 } else { 5092 });
        let mut directories = Vec::new();
        for (i, d) in used.iter().enumerate() {
            let slots = expected[i];
            assert_eq!(d.slots as usize, slots);
            let (_, bytes) = plan.fixed.iter().find(|(s, _)| *s == d.places).unwrap();
            let ids: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect();
            assert_eq!(ids.len(), 384);
            let assigned = ids.iter().copied().filter(|v| *v != -1).collect::<Vec<_>>();
            assert_eq!(assigned, (0..slots as i32).collect::<Vec<_>>());
            directories.push(ids);
        }
        if rank.is_multiple_of(4) {
            board = directories;
        } else {
            assert_eq!(directories, board);
        }
        let start = 1_481_044_480u64.next_multiple_of(4096) + rank as u64 * each;
        assert_eq!(p.host_range(), Some(start..start + each));
        let extent = plan
            .kept
            .iter()
            .filter(|s| s.on == On::Host)
            .map(|s| s.end())
            .max()
            .unwrap();
        assert_eq!(extent, 1_481_044_480u64.next_multiple_of(4096) + 8 * each);
        let preload = p.begin();
        plan.audit(&preload).unwrap();
        let mut uploads = preload.iter().filter_map(|step| match step {
            Step::Copy { from, to } => Some((*from, *to)),
            _ => None,
        });
        for (i, d) in used.iter().enumerate() {
            let layer = start + i as u64 * (each / 20);
            assert_eq!((d.up.on, d.up.at), (On::Host, layer));
            let mut cursor = d.cache.at;
            for (source, size) in [
                (d.up, 1152 * 2560),
                (d.up_scale, 1152 * 160),
                (d.down, 5120 * 288),
                (d.down_scale, 5120 * 18),
            ] {
                let mut seen = 0;
                while seen < d.slots {
                    let (from, to) = uploads.next().unwrap();
                    assert_eq!((to.on, to.at, to.bytes), (On::Here, cursor, from.bytes));
                    assert_eq!(from.on, On::Host);
                    assert!(from.at >= source.at && from.end() <= source.end());
                    assert_eq!((from.at - source.at) % size, 0);
                    assert_eq!(from.bytes % size, 0);
                    for expert in (from.at - source.at) / size..(from.end() - source.at) / size {
                        assert_eq!(board[i][expert as usize], seen);
                        seen += 1;
                    }
                    cursor += to.bytes;
                }
                assert_eq!(seen, d.slots);
            }
            assert_eq!(cursor, d.cache.end());
        }
        assert!(uploads.next().is_none());
        let steps = p.steps(&p.others()[0]);
        let mut visited = 0;
        for step in steps {
            match step {
                Step::Run(Launch::ExpertsPrefetchRead(d)) => {
                    let round = &used[visited];
                    assert_eq!(d.rows, 7);
                    assert_eq!((d.slots, d.cache, d.places), (round.slots, round.cache, round.places));
                    assert_eq!(d.history, history[visited]);
                    assert_eq!((d.gate, d.gate_scale), (round.up, round.up_scale));
                    assert_eq!((d.down, d.down_scale), (round.down, round.down_scale));
                    visited += 1;
                }
                Step::Run(Launch::ExpertsPlacedRead(_) | Launch::ExpertsKeep(_)) => {
                    panic!("a single piece fetched separately from its resident gates")
                }
                _ => {}
            }
        }
        assert_eq!(visited, 20);
    }
    let Err(error) = family.fit(4 << 30, &wishes) else {
        panic!("four GiB cannot hold the last stage")
    };
    assert!(
        error.contains("short") && error.contains("bytes"),
        "{error}"
    );
}

#[test]
fn the_first_four_ranks_look_at_pictures_in_both_cuts() {
    use desk::Model;
    use doors::Launch;
    use model::{Family, Part, Step, Wishes};

    let wishes = Wishes { chats: Some(1), ..Wishes::default() };
    for cards in [4, 8] {
        let fit = family(cards).planning_pictures().fit(33_775_157_248, &wishes).unwrap();
        assert!(fit.batching.tower().is_some());
        for (rank, part) in fit.parts.iter().enumerate() {
            // The startup list contains one complete picture and one
            // short pass with picture rows. Only the first twenty layers
            // use experts in that pass. Layer 20 supplies keys alone.
            let mut cells = 0;
            let mut over = 0;
            let mut routed = 0;
            for shape in part.others() {
                for step in part.steps(&shape) {
                    match step {
                        Step::Run(Launch::VisionFlashCells(_)) => cells += 1,
                        Step::Run(Launch::VisionFlashOver(_)) => over += 1,
                        Step::Run(Launch::ExpertsFlashChoose(d)) if d.kinds.is_some() => {
                            assert_eq!(d.picture_bias.unwrap().bytes, 384 * 4);
                            routed += 1;
                        }
                        _ => (),
                    }
                }
            }
            let expected = if rank < 4 { (1, 1, 20) } else { (0, 0, 0) };
            assert_eq!((cells, over, routed), expected, "rank {rank} of {cards}");
        }
    }
}

#[test]
fn single_board_keeps_both_engrams_and_has_no_stage_transfers() {
    use doors::{Launch, On};
    use model::{Family, Part, Step, Wishes};
    let family = family(4);
    let wishes = Wishes {
        chats: Some(1),
        ..Wishes::default()
    };
    let fit = family.fit(33_775_157_248, &wishes).unwrap();
    let each = 40 * 384 * 3 * 5120 * 576 * 17u64 / 32;
    assert_eq!(family.host_bytes(), 0);
    assert_eq!(fit.parts.len(), 4);
    for (lane, part) in fit.parts.iter().enumerate() {
        let begin = each * lane as u64;
        assert_eq!(part.host_range(), Some(begin..begin + each));
        // X and P share the one embedding. Round their unpadded combined size to 2 MiB.
        assert_eq!(part.plan().weights.bytes, 9_743_368_192);
        // Runner::answer splits a non-staged reply at its last 16 bytes.
        // DeepSeek's decoder must receive all fourteen report words.
        let answer = part.plan().answer;
        assert_eq!(answer.bytes, 14 * 4 + 16);
        for shape in part.recorded().into_iter().chain(part.others()) {
            let ops = part.steps(&shape);
            let Some(Step::Copy { from, to }) = ops.last() else {
                panic!("missing local status on rank {lane}");
            };
            assert_eq!(*to, answer.part(56, 16));
            assert_eq!((from.on, from.at, from.bytes), (On::Here, 0, 16));
        }
        // One pool across all forty layers. Four places remain in
        // layer 15 after the last complete band.
        let slots = [
            176, 160, 128, 112, 128, 112, 96, 96, 96, 96, 96, 96, 112, 128, 112, 132, 96, 112, 112, 160,
            96, 96, 112, 144, 96, 80, 96, 112, 96, 96, 96, 96, 112, 112, 112, 112, 112, 112, 128, 128,
        ];
        assert_eq!(slots.iter().sum::<i32>(), 4500);
        let mut ranges = vec![];
        for step in part.steps(&part.recorded()[0]) {
            match step {
                Step::Run(Launch::LinksStage(_) | Launch::LinksReceipt(_)) => {
                    panic!("unexpected stage traffic")
                }
                Step::Run(Launch::ExpertsPlacedSix(d)) => {
                    assert_eq!(d.up.on, On::Host);
                    assert_eq!(d.slots, slots[ranges.len()]);
                    ranges.push(d.up.at..d.down_scale.end());
                }
                _ => (),
            }
        }
        assert_eq!(ranges.len(), 40);
        for (n, range) in ranges.iter().enumerate() {
            let lo = begin + n as u64 * (each / 40);
            assert_eq!(*range, lo..lo + each / 40);
        }
        for shape in part.others() {
            assert!(part.steps(&shape).iter().all(|step| !matches!(
                step,
                Step::Run(Launch::LinksStage(_) | Launch::LinksReceipt(_))
            )));
        }
    }
}
