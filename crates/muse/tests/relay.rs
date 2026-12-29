// SPDX-License-Identifier: Apache-2.0
//! Two real pack layouts. Count layers, check all door arguments and
//! compare both ends of every hand-off, including the last partial page.
use desk::{Ask, Chunk, Desk, Draw, Order, Question, Work};
use doors::{Launch, On};
use model::{Family, Letter, Part, Step, Wishes};
use muse::Muse;
use pack::Pack;
use units::*;

fn rails(steps: &[Step], send: bool) -> Vec<(u64, u64)> {
    let mut ranges: Vec<_> = steps.iter().filter_map(|s| match s {
        Step::Copy { to, from } => {
            let h = if send { to } else { from };
            (h.on == On::Host).then_some((h.at, h.end()))
        }
        _ => None,
    }).collect();
    ranges.sort();
    let mut runs: Vec<(u64, u64)> = vec![];
    for (start, end) in ranges {
        if let Some(last) = runs.last_mut() {
            assert!(last.1 <= start);
            if last.1 == start { last.1 = end; continue }
        }
        runs.push((start, end));
    }
    assert!(!runs.is_empty());
    runs
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn every_layer_runs_once_and_only_home_draws() {
    for (folder, cards, cut, layers, room) in [("muse-cut12", 1, 6, 12, 5_900_000_000), ("tp4", 4, 27, 52, 32 << 30)] {
        let packs: Vec<_> = (0..cards).map(|i| Pack::open(format!("{}/{folder}/rank{i}.hpk", env!("PACKS"))).unwrap()).collect();
        let model = Muse::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();

        if cards == 1 {
            let paired = Wishes { longest: Some(Pos(8192)), chats: Some(2), pass: Some(Rows(512)),
                windows: Some(4), drafts: Some(Rows(0)), ..Wishes::default() };
            let small = model.lending(5_700_000_000, &paired).unwrap();
            assert!(small.batching.common * PAGE >= 8192);
        }
        let wishes = Wishes { longest: Some(Pos(8192)), chats: Some(2), pass: Some(Rows(512)), windows: Some(4), ..Wishes::default() };
        let normal = model.fit(room, &wishes).unwrap();
        assert!(normal.parts[0].plan().kept.iter().all(|s| s.on != On::Host));
        let mut front = model.lending(room, &wishes).unwrap();
        let mut back = model.lending(room, &wishes).unwrap();
        assert!(normal.batching.relay().is_none());
        assert!(front.batching.relay().is_some() && back.batching.relay().is_some());

        for part in front.parts.iter().chain(&back.parts) {
            let plan = part.plan();
            let bytes = plan.kept.iter().find(|s| s.on == On::Host).unwrap().bytes;
            // Each direction needs its own packed packet and a flat copy
            // of the rows. Neither destination can alias the other queue.
            let buffers = plan.kept.last().unwrap();
            assert_eq!(buffers.on, On::Here);
            assert!(buffers.bytes >= bytes * 4 && buffers.end() == plan.here);
        }
        let mut desk = Desk::new(front.batching.clone(), front.settings);
        let question = Question { prompt: (0..479).map(Word).collect(), most: Rows(2), ends: [].into(), draw: Draw::Greedy, more: None };
        desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        let Order::Read { piece, chunks } = desk.next(Time(0)).unwrap() else { panic!() };
        let [Chunk::Read(p)] = chunks.as_slice() else { panic!() };
        for rank in 0..cards {
            let mut orders = vec![];
            for (stage, team, first, end) in [(0, &mut front, 0, cut), (1, &mut back, cut, layers)] {
                let part = &mut team.parts[rank];
                let mut work = vec![None; 2];
                work[stage] = Some(Work { chunk: p.clone(), first, end, of: layers });
                let order = Order::Part { piece, work, out: (stage == 0).then_some(p.no), told_by: StageNo(stage as u8) };
                let mut bytes = vec![0; part.plan().letter as usize];
                let shape = part.letter(&order, &mut Letter::new(&mut bytes));
                let steps = part.steps(&shape);
                part.plan().audit(&steps).unwrap();
                let count = steps.iter().filter(|s| matches!(s, Step::Run(Launch::AttentionKeepAll(_) | Launch::AttentionKeepWindow(_)))).count();
                assert_eq!(count, (end - first) as usize);
                assert_eq!(steps.iter().filter(|s| matches!(s, Step::Run(Launch::HeadCapped(_)))).count(), 1 - stage);
                assert!(!part.recorded().contains(&shape) && !part.comes_again(&shape));
                orders.push(steps);
            }
            assert_eq!(rails(&orders[0], true), rails(&orders[1], false));
            assert_eq!(rails(&orders[1], true), rails(&orders[0], false));
            // links/rows.cuh and links/features.cu give each 128-row
            // tile to its rank. Rank three has the last 95 rows.
            let owned = if cards == 1 { 479 } else { [128, 128, 128, 95][rank] };
            assert_eq!(rails(&orders[0], true), [(0, owned * 6656 * 2 * 2)]);
            if cards == 4 {
                assert!(orders[1].iter().any(|s| matches!(s,
                    Step::Run(Launch::LinksSpread(d)) if d.first == 0 && d.rows == 479)));
            }
        }
    }
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn the_long_pass_wraps_windows_and_takes_only_the_last_taps() {
    let packs: Vec<_> = (0..4).map(|i| Pack::open(format!("{}/tp4/rank{i}.hpk", env!("PACKS"))).unwrap()).collect();
    let model = Muse::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { longest: Some(Pos(131072)), pass: Some(Rows(4096)), ..Wishes::default() };
    let mut home = model.lending(32 << 30, &wishes).unwrap();
    let mut lender = model.lending(32 << 30, &wishes).unwrap();
    let mut desk = Desk::new(home.batching.clone(), home.settings);
    let question = Question { prompt: (0..119846).map(Word).collect(), most: Rows(2), ends: [].into(), draw: Draw::Greedy, more: None };
    desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let mut through = 0;
    while through < 119846 {
        let Order::Read { piece, chunks } = desk.next(Time(0)).unwrap() else { panic!() };
        let [Chunk::Read(p)] = chunks.as_slice() else { panic!() };
        assert_eq!(p.from.0, through);
        through += p.rows.0;
        let taps = through > 119846 - 2048;
        for rank in [0, 3] {
            let mut steps = vec![];
            for (stage, team, first, end) in [(0, &mut home, 0, 27), (1, &mut lender, 27, 52)] {
                let part = &mut team.parts[rank];
                let mut work = vec![None; 2];
                work[stage] = Some(Work { chunk: p.clone(), first, end, of: 52 });
                let order = Order::Part { piece, work, out: (stage == 0).then_some(p.no), told_by: StageNo(stage as u8) };
                let mut bytes = vec![0; part.plan().letter as usize];
                let shape = part.letter(&order, &mut Letter::new(&mut bytes));
                let run = part.steps(&shape);
                part.plan().audit(&run).unwrap();
                let count = run.iter().filter(|s| matches!(s, Step::Run(Launch::LinksTap(_)))).count();
                assert_eq!(count, if taps && stage == 0 { 5 } else { 0 });
                steps.push(run);
            }
            assert_eq!(rails(&steps[0], true), rails(&steps[1], false));
            assert_eq!(rails(&steps[1], true), rails(&steps[0], false));
            // 25 layers return K and V, each 128 half values per local head.
            // Of the taps at 1, 13, 25, 37 and 49, only 37 and 49 travel back.
            // 29 full passes, then two waves of 512 and 38 more rows on rank zero.
            let rows = u64::from(p.rows.0);
            let owned = match (rows, rank) {
                (4096, _) => 1024, (1062, 0) => 294, (1062, 3) => 256,
                other => panic!("unexpected cut and rank {other:?}"),
            };
            let forward = owned * 2 * 6656 * 2;
            let expected = rows * 25 * 2 * 128 * 2
                + if taps { 2 * owned * 6656 * 2 } else { 0 }
                + if p.last.is_some() { 6656 * 2 } else { 0 };
            assert_eq!(rails(&steps[0], true), [(0, forward)]);
            assert_eq!(rails(&steps[1], true), [(forward, forward + expected)]);
        }
        if p.last.is_some() { break }
        assert!(desk.done(piece, vec![]).is_empty());
    }
    assert_eq!(through, 119846);
}
