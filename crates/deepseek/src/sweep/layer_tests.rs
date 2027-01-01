// SPDX-License-Identifier: Apache-2.0
//! Which layers served a real desk order, including the last group.
use super::*;
use model::{Launch, Step};

fn fit_paired(width: u32) -> model::Fit<crate::Share, Policy> {
    let wishes = Wishes {
        chats: Some(1),
        pass: Some(Rows(width * 4092)),
        ..Wishes::default()
    };
    family().using_paired(true).fit(33_775_157_248, &wishes).unwrap()
}

fn groups(rows: usize, leave: Option<usize>) -> Vec<Order> {
    let batch = fit_paired(8);
    let mut desk = Desk::new(batch.batching, batch.settings);
    let chat = desk.arrive(ask(rows, 1), Time(0)).unwrap();
    let mut line = Pipeline::new(2).unwrap();
    let mut orders = Vec::new();
    while !desk.is_idle() {
        let order = next(&mut desk);
        let Order::Part { work, .. } = &order else { panic!("whole grouped pass expected") };
        line.advance(work).unwrap();
        if leave == Some(orders.len()) {
            assert!(desk.leave(chat));
        }
        let got = accept(&mut desk, &order);
        assert_eq!(got.len(), usize::from(leave.is_none() && desk.is_idle()));
        orders.push(order);
    }
    assert!(line.empty());
    orders
}

#[test]
fn both_boards_multiply_each_layer_once_and_x_finishes_the_prompt() {
    let batch = fit_paired(8);
    for (rows, split, width) in [
        (32768, 0, 0), (65536, 1, 8), (66560, 2, 6), (80000, 2, 7),
        (128000, 3, 8), (131072, 3, 8), (262144, 7, 8),
    ] {
        let orders = groups(rows, None);
        for (rank, part) in batch.parts.iter().enumerate() {
            let mut actual = vec![];
            for o in &orders {
                for step in part.steps(&part.shape(o)) {
                    if let Step::Run(Launch::ExpertsBankRest(product)) = step {
                        actual.push((product.layer, product.rows));
                    }
                }
            }
            let mut want = vec![];
            for _ in 0..split {
                want.extend((if rank < 4 { 0..9 } else { 9..20 }).map(|i| (i, width * 4092)));
            }
            if rank < 4 {
                want.extend((0..20).map(|i| (i, rows as i32 - width * 4092 * split)));
            }
            assert_eq!(actual, want, "{rows} rows on {rank}");
        }
    }
}

#[test]
fn last_return_overlaps_the_final_group_on_x() {
    let batch = fit_paired(8);
    let x = &batch.parts[0];
    let space_meta = x.m.streams.as_ref().unwrap().meta;
    let rings: std::collections::BTreeMap<u64, i32> = x.m.slots[0]
        .rings
        .iter()
        .map(|(&layer, spot)| (spot.at, layer as i32))
        .collect();
    for (rows, ending) in [(66560, 5), (80000, 6), (94000, 7), (128000, 8), (131072, 9)] {
        let orders = groups(rows, None);
        let mut overlap = 0;
        let mut phases = vec![];
        let mut returned = vec![];
        for order in &orders {
            let Order::Part { work, .. } = order else { unreachable!() };
            if !work[0].as_ref().is_some_and(|w| w.chunk.last.is_some()) {
                continue;
            }
            assert!(work[1].is_some());
            overlap += 1;
            let mut count = 0;
            let mut piece = None;
            let mut recorded_ring = false;
            for step in x.steps(&x.shape(order)) {
                match step {
                    Step::Run(Launch::LinksShuttle(d)) if !d.send && (73..=83).contains(&d.tag) => {
                        returned.push(d.tag - 64);
                    }
                    Step::Copy { from, to }
                        if to == x.m.meta && from.on == space_meta.on
                            && from.at >= space_meta.at && from.end() <= space_meta.end() =>
                    {
                        piece = Some(((from.at - space_meta.at) / 32) as i32);
                        recorded_ring = false;
                    }
                    Step::Run(Launch::ExpertsBankRest(d)) => {
                        assert!(d.layer < 9 || returned.contains(&d.layer), "X multiplied a stale window in {rows}");
                        phases.push((d.layer, None));
                        count += 1;
                        piece = None;
                    }
                    Step::Run(launch) if !recorded_ring && piece.is_some() => {
                        if let Some(&layer) = launch.touches().iter().find_map(|(_, _, spot)| {
                            (spot.on == model::On::Here).then(|| rings.get(&spot.at)).flatten()
                        }) {
                            assert!(layer < 9 || returned.contains(&layer), "X used a stale window in {rows}");
                            phases.push((layer, piece));
                            count += 1;
                            recorded_ring = true;
                        }
                    }
                    _ => {}
                }
            }
            assert!((1..=2).contains(&count));
            if matches!(phases.last().unwrap().0, 0 | 1 | 13 | 14) {
                assert_eq!(count, 1, "ids and Engram require their own turn");
            }
        }
        let want: Vec<_> = (0..20).flat_map(|l| {
            (0..ending).map(move |i| (l, Some(i))).chain([(l, None)])
        }).collect();
        assert_eq!(phases, want);
        assert_eq!(overlap, 14 * (ending + 1), "{rows}");
    }
}

#[test]
fn all_loans_start_before_x_reads_the_first_layer() {
    let batch = fit_paired(8);
    let orders = groups(128000, None);
    for part in &batch.parts[4..] {
        let first = &orders[0];
        let layers = part.steps(&part.shape(first)).into_iter().map(|step| {
            let Step::Run(Launch::ExpertsRefill(d)) = step else { panic!("work before the handoff") };
            d.layer
        }).collect::<Vec<_>>();
        assert_eq!(layers, (9..20).collect::<Vec<_>>());
        for order in &orders[1..] {
            let Order::Part { work, .. } = order else { unreachable!() };
            if work[1].is_some() { break }
            assert!(part.steps(&part.shape(order)).is_empty(), "early join on P");
        }
    }
}

#[test]
fn leave_returns_each_block_before_the_next_reader() {
    let wishes = Wishes { chats: Some(3), ..Wishes::default() };
    let batch = family().using_paired(true).fit(33_775_157_248, &wishes).unwrap();
    // The third 101-part group meets the ending at part 303.
    // P gives back its last block at 303 + 11 * 9 and joins it at
    // 303 + 14 * 9 - 1. Leave on each side and while it is in flight.
    for cut in [0, 70, 100, 101, 156, 201, 302, 324, 401, 402, 403, 427, 428, 429] {
        let mut desk = Desk::new(batch.batching.clone(), batch.settings);
        let chat = desk.arrive(ask(128000, 1), Time(0)).unwrap();
        let mut orders = vec![];
        let mut other = None;
        let mut received = vec![];
        while !desk.is_idle() {
            let order = next(&mut desk);
            if orders.len() == cut {
                assert!(desk.leave(chat));
                other = Some(desk.arrive(ask(1024, 1), Time(1)).unwrap());
            }
            received.extend(accept(&mut desk, &order).into_iter().map(|g| g.chat));
            orders.push(order);
        }
        assert_eq!(received, vec![other.unwrap()]);
        assert!(crate::strangers::packets(&batch.parts, &orders) >= 4 * (8 + 8 + 1 + 11 + 2));
        for part in &batch.parts[4..] {
            let mut changes = vec![];
            let mut blocks = vec![];
            let mut last_release = None;
            let mut returned = None;
            for (at, order) in orders.iter().enumerate() {
                if let Order::Part { work, .. } = order
                    && work.iter().flatten().any(|w| w.chunk.chat != chat)
                {
                    assert_eq!(changes.len(), 22, "borrowed when the next reader entered at {cut}");
                    assert!(returned.is_some(), "next reader preceded join at {cut}");
                }
                if let Order::Part { work, .. } = order
                    && let Some(w) = &work[1]
                    && w.chunk.chat == chat && w.of > 20 && w.end == w.of
                    && last_release.is_some()
                {
                    assert!(!part.steps(&part.shape(order)).is_empty(), "join on an empty pass");
                    returned = Some(at);
                }
                for step in part.steps(&part.shape(order)) {
                    if let Step::Run(Launch::ExpertsRefill(d)) = step {
                        if d.layer < 20 {
                            blocks.push(d);
                        } else {
                            let first = blocks[d.layer as usize - 29];
                            assert_eq!((first.cache, first.slots), (d.cache, d.slots));
                            assert!(!first.places.meets(d.places));
                            // 20 scales/word reduced QUARTER from 4,700,160 to 4,538,368 (pack::deepseek::words::LAYER).
                            assert_eq!(d.source.at - first.source.at, 4 * 20 * pack::deepseek::words::LAYER as u64);
                        }
                        changes.push(d.layer);
                        if d.layer == 39 {
                            last_release = Some(at);
                        }
                    }
                }
            }
            assert_eq!(changes, (9..20).chain(29..40).collect::<Vec<_>>(), "left at {cut}");
            if cut >= 401 {
                assert_eq!((last_release, returned), (Some(402), Some(428)));
            }
        }
    }
}

#[test]
fn a_writer_keeps_every_turn_and_its_cache() {
    let wishes = Wishes { chats: Some(3), ..Wishes::default() };
    let batch = family().using_paired(true).fit(33_775_157_248, &wishes).unwrap();
    let mut desk = Desk::new(batch.batching, batch.settings);
    let writer = desk.arrive(ask(12, 1000), Time(0)).unwrap();
    let start = next(&mut desk);
    assert_eq!(accept(&mut desk, &start)[0].chat, writer);
    desk.arrive(ask(128000, 1), Time(1)).unwrap();
    for at in 12..212 {
        let turn = next(&mut desk);
        let Order::Write { rounds, .. } = &turn else { panic!("round owed at {at}") };
        assert_eq!((rounds[0].chat, rounds[0].from), (writer, Pos(at)));
        accept(&mut desk, &turn);
        let order = next(&mut desk);
        assert!(matches!(order, Order::Part { .. }));
        for part in &batch.parts[4..] {
            assert!(!part.steps(&part.shape(&order)).iter().any(|s| matches!(s, Step::Run(Launch::ExpertsRefill(_)))));
        }
        accept(&mut desk, &order);
    }
}

#[test]
fn only_new_layer_eight_keys_cross_on_a_continuation() {
    let batch = fit_paired(8);
    let orders = groups(128000, None);
    for part in &batch.parts[..4] {
        let mut sent = Vec::new();
        for order in &orders {
            for step in part.steps(&part.shape(order)) {
                if let Step::Run(Launch::LinksShuttle(d)) = step
                    && d.send && d.tag > 8
                {
                    sent.push((d.tag, d.length));
                }
            }
        }
        // Each of the three non-ending groups adds one key per
        // two prompt tokens. The fourth group stays on X.
        assert_eq!(sent, vec![(32, 32736 / 2 * 356); 3]);
    }
}

#[test]
fn smaller_card_memory_still_fits_without_a_loan() {
    let f = family().using_paired(true);
    let room = 10u64 << 30;
    // Unpaired grouped reads (as before way 3) fit on 10 GiB with hundreds of cached places on both boards.
    let unpaired = Wishes { longest: Some(Pos(60_000)), ..Wishes::default() };
    assert!(f.fit(room, &unpaired).is_ok());

    // Default 524,288-token wishes should fall back to unpaired reads instead of failing on P's loan overhead.
    let batch = f.fit(room, &Wishes::default()).expect("8-card 512K build fits on 10 GiB without a loan on P");
    let mut desk = Desk::new(batch.batching, batch.settings);
    let chat = desk.arrive(ask(70_000, 1), Time(0)).unwrap();
    let mut line = Pipeline::new(2).unwrap();
    let mut got = vec![];
    while !desk.is_idle() {
        let order = next(&mut desk);
        if let Order::Part { work, .. } = &order {
            line.advance(work).unwrap();
        }
        got.extend(accept(&mut desk, &order).into_iter().map(|g| g.chat));
    }
    assert!(line.empty() && got == [chat]);

    // On a 16 GiB V100 (16.9 GB free), a form-1 pack (planes = 1) with 20 chats also fails to start.
    let source = json::parse(include_bytes!("../../tests/1214.json")).unwrap();
    let config = source.at("config").object().unwrap();
    let sizes = crate::Sizes::read(config).unwrap();
    let index = include_str!("../../tests/index.sha256").trim();
    let published = pack::deepseek::Choices::published();
    let heads: Vec<_> = (0..8).map(|r| {
        let rank = pack::Rank::new(r, 8).unwrap();
        let mut h = crate::Image::with_planes(&sizes, rank).unwrap().reserved_head(config.clone(), index).unwrap();
        h.sizes.set("planes", 1);
        crate::Image::of_head(&sizes, &h, &published).unwrap().reserved_head(config.clone(), index).unwrap()
    }).collect();
    let form1 = crate::DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap();
    let v100_16 = 16_900_000_000u64;
    assert!(form1.fit(v100_16, &Wishes { chats: Some(20), longest: Some(Pos(60_000)), ..Wishes::default() }).is_ok());
    assert!(form1.fit(v100_16, &Wishes { chats: Some(20), ..Wishes::default() }).is_ok());
}
