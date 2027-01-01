// SPDX-License-Identifier: Apache-2.0
//! Cardless end-to-end verification of every real-card check from `Order` to the last `memcpy`
//! on eight-card resident EXL3: host fabric (`check_span`, `check_blocks`, `pins`, `pin_ends`),
//! `peers::path` mapping boundaries, `Rails::new` room sizing (`rail_rooms`), `acquaint`,
//! `check_order` (`Pipeline(2)`), `peel_tables` (`Tables::post`), `plan_transfer` +
//! `check_transfer_bounds`, `BufferKind` ownership, `Crossings` 7-slot table + FIFO `offers` +
//! `through`/`drain` (`peers::Wire`), and `check_receipt` (`Rails::complete`).

use card::peers::{self, Block, Packet, Path};
use deepseek::{DeepSeek, Policy, Share};
use desk::{Ask, Command, Desk, Drafts, Draw, Model, Order, Pos, Question, Rows, Said, Time, Word};
use doors::{Launch, On, Spot};
use model::{Family, Fit, Letter, Part, Step, Wishes};
use pack::{Rank, deepseek::{LayerExl3, Stage}};
use runner::{
    BufferKind, TransferPlan, check_order, check_receipt, check_transfer_bounds, host_span,
    peel_tables, pipeline::Pipeline, plan_transfer, rail_rooms,
};
use std::cell::Cell;
use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

// Published V-8 40-layer partition (7,449 native / 7,911 EXL3).
const V8_LAYERS: [(usize, usize, [usize; 4]); 40] = [
    (79, 305, [191139840, 191139840, 192430080, 192430080]),
    (140, 244, [177192960, 177192960, 177070080, 177070080]),
    (131, 253, [181555200, 181555200, 181002240, 181002240]),
    (130, 254, [173035520, 173035520, 172933120, 172933120]),
    (147, 237, [168284160, 168284160, 170680320, 170680320]),
    (162, 222, [163450880, 163450880, 161873920, 161873920]),
    (146, 238, [169820160, 169820160, 170434560, 170434560]),
    (181, 203, [147066880, 147066880, 146186240, 146186240]),
    (177, 207, [151408640, 151408640, 151060480, 151060480]),
    (199, 185, [135659520, 135659520, 135290880, 135290880]),
    (225, 159, [115998720, 115998720, 115138560, 115138560]),
    (232, 152, [110223360, 110223360, 110776320, 110776320]),
    (254, 130, [99676160, 99676160, 96993280, 96993280]),
    (246, 138, [99328000, 99328000, 99368960, 99368960]),
    (262, 122, [87511040, 87511040, 84275200, 84275200]),
    (228, 156, [108236800, 108236800, 107970560, 107970560]),
    (264, 120, [81920000, 81920000, 82677760, 82677760]),
    (275, 109, [73277440, 73277440, 72151040, 72151040]),
    (251, 133, [90316800, 90316800, 89763840, 89763840]),
    (223, 161, [108441600, 108441600, 107950080, 107950080]),
    (131, 253, [175718400, 175718400, 174489600, 174489600]),
    (150, 234, [159027200, 159027200, 159109120, 159109120]),
    (152, 232, [152678400, 152678400, 152555520, 152555520]),
    (172, 212, [133222400, 133222400, 134778880, 134778880]),
    (175, 209, [134123520, 134123520, 133693440, 133693440]),
    (144, 240, [148275200, 148275200, 147189760, 147189760]),
    (188, 196, [120975360, 120975360, 122511360, 122511360]),
    (184, 200, [123453440, 123453440, 122060800, 122060800]),
    (206, 178, [110735360, 110735360, 110632960, 110632960]),
    (206, 178, [106004480, 106004480, 105041920, 105041920]),
    (189, 195, [114974720, 114974720, 116162560, 116162560]),
    (206, 178, [102891520, 102891520, 101888000, 101888000]),
    (204, 180, [105246720, 105246720, 103956480, 103956480]),
    (221, 163, [92241920, 92241920, 94658560, 94658560]),
    (230, 154, [86609920, 86609920, 88309760, 88309760]),
    (198, 186, [103464960, 103464960, 102973440, 102973440]),
    (205, 179, [101335040, 101335040, 100679680, 100679680]),
    (127, 257, [182456320, 182456320, 184340480, 184340480]),
    (120, 264, [178626560, 178626560, 176558080, 176558080]),
    (89, 295, [200867840, 200867840, 199106560, 199106560]),
];

const ROOM: u64 = 32_290 << 20;
const BLOCKS: u64 = 0x1000_0000_0000;
const APART: u64 = 1 << 40;
const HOST_BASE: u64 = 0x7000_0000_0000;

fn synthetic_engram() -> Arc<deepseek::Lexicon> {
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    const VOCAB: usize = 129_280;
    let base = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
    let folder = base.join(format!("real-rail-engram-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    let mut fields = json::Object::default();
    let mut end = 0usize;
    for (layer, rows) in [1, 14].into_iter().zip(pack::deepseek::TABLES) {
        for (tail, dtype, width) in [("weight", "F8_E4M3", 256), ("scale", "F8_E8M0", 8)] {
            let from = end;
            end += rows * width;
            fields.set(
                format!("layers.{layer}.engram.embed.{tail}"),
                json::object! { "dtype" => dtype, "shape" => vec![rows, width], "data_offsets" => vec![from, end] },
            );
        }
    }
    let head = json::Value::Object(fields).to_string();
    let file = File::create(folder.join("model.safetensors")).unwrap();
    file.write_all_at(&(head.len() as u64).to_le_bytes(), 0).unwrap();
    file.write_all_at(head.as_bytes(), 8).unwrap();
    file.set_len((8 + head.len() + end) as u64).unwrap();
    let map: Vec<u8> = (0..VOCAB as u32)
        .flat_map(|i| (if i < 99_092 { i } else { 2 }).to_le_bytes())
        .collect();
    let tables = deepseek::Lexicon::from_source(&map, pack::safetensors::Checkpoint::open(&folder).unwrap()).unwrap();
    let _ = std::fs::remove_dir_all(&folder);
    Arc::new(tables)
}

fn exl3_fit(chats: u8, longest: u32) -> Fit<Share, Policy> {
    let root = json::parse(include_bytes!("1214.json")).unwrap();
    let cfg = root.at("config").object().unwrap();
    let family = DeepSeek::with_exl3(cfg, |rank: Rank| {
        let lane = rank.index() % 4;
        let stage = Stage::of(rank).unwrap();
        stage
            .layers()
            .map(|i| {
                let (native, held, words) = V8_LAYERS[i];
                (i, LayerExl3 { native, held, tr_words: words[lane] })
            })
            .collect()
    })
    .unwrap();
    let mut fit = family
        .fit(ROOM, &Wishes { chats: Some(chats), longest: Some(Pos(longest)), ..Wishes::default() })
        .unwrap();
    let engram = synthetic_engram();
    for part in &mut fit.parts[..4] {
        part.bind_source(Arc::clone(&engram)).unwrap();
    }
    fit
}

fn make_ask(len: usize, salt: u32, most: u32) -> Ask {
    Ask {
        question: Question {
            prompt: (0..len).map(|i| Word(1000 + (i as u32 * 7919 + salt * 997) % 100_000)).collect(),
            most: Rows(most),
            ends: [].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    }
}

fn fake_answer(order: &Order, turn: &mut u32) -> Vec<Said> {
    order
        .answers()
        .iter()
        .map(|_| {
            *turn += 1;
            Said {
                words: vec![Word(2000 + (*turn % 5000))],
                logs: None,
                drafts: Drafts::default(),
            }
        })
        .collect()
}

fn drain_orders(desk: &mut Desk<Policy>, now: &mut Time, turn: &mut u32, out: &mut Vec<Order>) {
    let mut line = VecDeque::new();
    loop {
        while let Some(Command::Pass(o)) = desk.next_pipeline(*now) {
            out.push(o.clone());
            line.push_back(o);
        }
        let Some(o) = line.pop_front() else { break };
        *now = Time(now.0 + if matches!(o, Order::Write { .. }) { 12_000 } else { 360_000 });
        desk.done(o.piece(), fake_answer(&o, turn));
    }
    assert!(desk.is_idle());
}

#[test]
fn startup_fabric_peer_paths_and_rail_rooms_on_8_card_exl3() {
    let fit = exl3_fit(3, 524_288);
    assert!(fit.batching.lends());
    assert_eq!(fit.parts.len(), 8);

    // 1. Peer paths: on 8 cards only same-board NVLink is mapped; cross-board is always Closed.
    for a in 0..8 {
        for b in 0..8 {
            let expected = if a / 4 == b / 4 { Path::Local } else { Path::Closed };
            assert_eq!(peers::path(8, a, b), expected, "8-card path {a}->{b}");
        }
    }
    // 12-card switch edges stay intact for comparison.
    for a in 0..8 {
        assert_eq!(peers::path(12, a, a ^ 4), Path::Switch);
    }
    for a in 0..4 {
        assert_eq!(peers::path(12, a, a ^ 8), Path::Closed);
    }

    // 2. Host fabric: identical span across all 8 ranks, disjoint host load on rank 0, valid pins.
    let spans: Vec<u64> = fit.parts.iter().map(|p| host_span(p.plan()).unwrap()).collect();
    let span = spans[0];
    assert!(spans.iter().all(|&s| s == span), "host spans disagree: {spans:?}");
    let mut blocks = Vec::new();
    for (rank, part) in fit.parts.iter().enumerate() {
        let load = part.host_range();
        peers::check_span(true, span, load.is_some()).unwrap();
        let bytes = model::block_bytes(part, rank, 8).unwrap();
        assert!(bytes <= ROOM, "rank {rank} exceeds card room");
        assert!(bytes <= APART);
        let homes = part.host_homes().unwrap();
        if let Some(range) = &load {
            let sum: u64 = homes.iter().map(|(b, _)| *b).sum();
            assert_eq!(sum, range.end - range.start, "rank {rank} host_homes mismatch");
        }
        blocks.push(Block {
            device: rank as i32,
            base: BLOCKS + rank as u64 * APART,
            bytes,
            host: if rank == 0 { HOST_BASE } else { 0 },
            span,
            fill: load.map(|r| (r.start, r.end)),
            alone: part.host_alone().map(|r| (r.start, r.end)),
            partner: part.host_partner().map(|(r, peer)| (r.start, r.end, peer)),
        });
    }
    peers::check_blocks(&blocks, span, false).unwrap();
    let r0_pins = peers::pins(&blocks, 0);
    assert!(!r0_pins.is_empty());
    assert_eq!(r0_pins.first().unwrap().0.start, 0);
    assert_eq!(r0_pins.last().unwrap().0.end, span);
    assert!(r0_pins.iter().all(|(_, scope)| *scope == peers::Scope::All));
    for rank in 1..8 {
        assert!(peers::pins(&blocks, rank).is_empty());
    }
    let ends = peers::pin_ends(&blocks);
    assert_eq!(*ends.last().unwrap(), HOST_BASE + span);

    // 3. Rails::new room sizing (`rail_rooms`) & `acquaint` host rail checks on every rank.
    const WANT_STAGE: u64 = 64 + 4092 * 23_133;
    const WANT_SHUTTLE: u64 = 64 + 1023 * 5120 * 2;
    let one_table = doors::state::FlashReadRows::features_bytes(4092).unwrap();
    for (rank, part) in fit.parts.iter().enumerate() {
        let (status, spots) = rail_rooms(part, rank, 8).unwrap();
        assert_eq!(status.on, On::Here);
        assert_eq!(status.bytes, 16);
        assert_eq!(spots.stage.bytes, WANT_STAGE, "rank {rank} stage buffer size");
        assert_eq!(spots.question.bytes, WANT_SHUTTLE, "rank {rank} question buffer size");
        assert_eq!(spots.answer.bytes, WANT_SHUTTLE, "rank {rank} answer buffer size");
        // Verify tag 24 (4,980,800 B) and full replies (10,475,584 B) fit inside question/answer.
        assert!(4_980_800 <= spots.question.bytes);
        assert!(10_475_584 <= spots.answer.bytes);
        let want_tables = if rank < 4 { 4 * one_table.min(part.plan().letter).next_multiple_of(256) } else { 0 };
        assert_eq!(spots.tables.bytes, want_tables, "rank {rank} Engram table buffer size");
        // Non-overlapping device rail spots behind plan.here and before PROBE_TAIL.
        assert!(spots.stage.at >= part.plan().here);
        assert!(spots.answer.at >= spots.stage.end());
        assert!(spots.question.at >= spots.answer.end());
        assert!(spots.tables.at >= spots.question.end());
        assert!(spots.end() + model::PROBE_TAIL <= model::block_bytes(part, rank, 8).unwrap());

        // `acquaint`: every incoming host stage rail in `part.others()` lies within 0..span with >= 4 bytes.
        for shape in part.others() {
            for step in part.steps(&shape) {
                if let Step::Run(Launch::LinksStage(d)) = step && d.send == 0 && d.rail.on == On::Host {
                    assert!(d.rail.bytes >= 4 && d.rail.end() <= span, "rank {rank} acquaint rail {d:?}");
                }
            }
        }
    }
}

#[test]
fn full_8_card_exl3_real_wire_and_rails_replay() {
    let mut fit = exl3_fit(4, 131_072);
    assert!(fit.batching.lends());
    let span = host_span(fit.parts[0].plan()).unwrap();
    let block_sizes: Vec<u64> = fit
        .parts
        .iter()
        .enumerate()
        .map(|(r, p)| model::block_bytes(p, r, 8).unwrap())
        .collect();
    let rooms: Vec<model::BlockRails> = fit
        .parts
        .iter()
        .enumerate()
        .map(|(r, p)| rail_rooms(p, r, 8).unwrap().1)
        .collect();

    // Build a comprehensive real desk schedule covering:
    // 1) 8K prompt (Order::Read + Order::Write)
    // 2) Lone 32K prompt (OverlapTwo + tag 24 4,980,800 B + 19 layers + tail + writes)
    // 3) Lone 128K prompt (multi-strip source caches 2/8/14)
    // 4) Lone 32K prompt interrupted mid-OverlapTwo by a writing chat (Parts::One interleaving)
    // 5) Lone 32K prompt interrupted mid-OverlapTwo by a second prompt, then cancelled
    // 6) Final 8K Order::Read (through) before shutdown drain
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let (mut now, mut turn) = (Time(0), 0u32);
    let mut orders = Vec::new();

    // Scenario 1: 8K read + write
    desk.arrive(make_ask(8_192, 1, 3), now).unwrap();
    drain_orders(&mut desk, &mut now, &mut turn, &mut orders);

    // Scenario 2: lone 32K read (OverlapTwo)
    desk.arrive(make_ask(32_768, 2, 3), now).unwrap();
    drain_orders(&mut desk, &mut now, &mut turn, &mut orders);

    // Scenario 3: 64K prompt followed by a 98K prompt sharing its 64K prefix, so `open_prefix`
    // imports > 10.47 MB per source layer (2, 8, 14) across multiple full-size shuttle strips.
    let prefix64: Vec<Word> = (0..65_536)
        .map(|i| Word(1000 + (i as u32 * 7919 + 3 * 997) % 100_000))
        .collect();
    desk.arrive(
        Ask {
            question: Question {
                prompt: prefix64.clone().into(),
                most: Rows(2),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        },
        now,
    )
    .unwrap();
    drain_orders(&mut desk, &mut now, &mut turn, &mut orders);
    now = Time(now.0 + 20_000_000);
    let mut extended = prefix64;
    extended.extend((0..32_768).map(|i| Word(5000 + (i as u32 * 6151) % 90_000)));
    desk.arrive(
        Ask {
            question: Question {
                prompt: extended.into(),
                most: Rows(2),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        },
        now,
    )
    .unwrap();
    drain_orders(&mut desk, &mut now, &mut turn, &mut orders);

    // Scenario 4: lone 32K read interrupted mid-OverlapTwo by a short prompt that starts writing
    let mut line = VecDeque::new();
    desk.arrive(make_ask(32_768, 4, 3), now).unwrap();
    let mut arrived = false;
    loop {
        while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
            if !arrived && matches!(&o, Order::Part { work, .. } if work.len() == 4) {
                desk.arrive(make_ask(64, 5, 4), now).unwrap();
                arrived = true;
            }
            orders.push(o.clone());
            line.push_back(o);
        }
        let Some(o) = line.pop_front() else { break };
        now = Time(now.0 + if matches!(o, Order::Write { .. }) { 12_000 } else { 360_000 });
        desk.done(o.piece(), fake_answer(&o, &mut turn));
    }
    assert!(arrived && desk.is_idle());

    // Scenario 5: lone 32K read cancelled mid-OverlapTwo (after quiet period past cutting window)
    now = Time(now.0 + 20_000_000);
    let c = desk.arrive(make_ask(32_768, 6, 3), now).unwrap();
    let mut cancelled = false;
    loop {
        while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
            if !cancelled && matches!(&o, Order::Part { work, .. } if work.len() == 4) {
                desk.leave(c);
                cancelled = true;
            }
            orders.push(o.clone());
            line.push_back(o);
        }
        let Some(o) = line.pop_front() else { break };
        now = Time(now.0 + 100_000);
        desk.done(o.piece(), fake_answer(&o, &mut turn));
    }
    assert!(cancelled && desk.is_idle());

    // Scenario 6: final 8K Order::Read
    desk.arrive(make_ask(8_192, 7, 2), now).unwrap();
    drain_orders(&mut desk, &mut now, &mut turn, &mut orders);

    // Run all 8 ranks concurrently through the exact real Wire + Rails checks!
    let wires = peers::wires(8, Duration::from_secs(5));
    let parts = &mut fit.parts;
    let stats: Vec<(usize, usize, usize, BTreeSet<i32>, usize, usize)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for ((rank, part), mut wire) in parts.iter_mut().enumerate().zip(wires) {
            let orders = &orders;
            let block_sizes = &block_sizes;
            let spots = rooms[rank];
            handles.push(scope.spawn(move || {
                let mut stages = Pipeline::new(2).unwrap();
                let mut table_rooms = Vec::new();
                if spots.tables.bytes > 0 {
                    let one = spots.tables.bytes / 4;
                    for i in 0..4 {
                        table_rooms.push(spots.tables.part(i * one, one));
                    }
                }
                let table_next = Cell::new(0usize);
                let letter_cap = part.plan().letter.next_multiple_of(4096) + (runner::graphs::LISTS);
                let mut letter_buf = vec![0u8; letter_cap as usize];

                let mut stage_count = 0usize;
                let mut shuttle_count = 0usize;
                let mut receipt_count = 0usize;
                let mut tags = BTreeSet::new();

                let check_steps = |steps: &mut [Step],
                                   wire: &peers::Wire,
                                   parts_list: &mut Vec<(Spot, usize)>,
                                   pass: bool,
                                   stage_count: &mut usize,
                                   shuttle_count: &mut usize,
                                   receipt_count: &mut usize,
                                   tags: &mut BTreeSet<i32>| {
                    if pass && !table_rooms.is_empty() {
                        peel_tables(&table_rooms, &table_next, letter_cap, parts_list, steps)
                            .unwrap_or_else(|e| panic!("rank {rank} peel_tables: {e}"));
                    }
                    for step in steps.iter() {
                        // Verify no cross-board On::Peer access on 8 cards.
                        if let Step::Run(launch) = step {
                            for (_, field, spot) in launch.touches() {
                                if let On::Peer(p) = spot.on {
                                    assert_eq!(
                                        peers::path(8, rank, p as usize),
                                        Path::Local,
                                        "rank {rank} step {} field {field} touches closed peer {p}",
                                        launch.name()
                                    );
                                }
                            }
                        }
                        match step {
                            Step::Run(Launch::LinksStage(_) | Launch::LinksShuttle(_)) if pass => {
                                let TransferPlan { peer, packet, send, bank, bytes, buffer, packed } =
                                    plan_transfer(rank, step, &spots)
                                        .unwrap_or_else(|e| panic!("rank {rank} plan_transfer: {e}"));
                                let kind = buffer.expect("8-card staged transfer uses local buffer");
                                assert!(packed.is_some());
                                // Single-direction Buffer::lend invariant on 8 cards.
                                match (rank < 4, kind) {
                                    (true, BufferKind::Stage | BufferKind::Question) => assert!(send),
                                    (true, BufferKind::Answer) => assert!(!send),
                                    (false, BufferKind::Stage | BufferKind::Question) => assert!(!send),
                                    (false, BufferKind::Answer) => assert!(send),
                                }
                                let (remote_addr, remote_bytes) = match bank.on {
                                    On::Host => {
                                        assert!(bank.end() <= span, "rank {rank} host bank {bank:?} > span {span}");
                                        (HOST_BASE + bank.at, bank.bytes)
                                    }
                                    On::Peer(p) => {
                                        if peers::path(8, rank, p as usize) == Path::Closed {
                                            (0, 0)
                                        } else {
                                            (BLOCKS + p as u64 * APART + bank.at, bank.bytes.min(block_sizes[p as usize].saturating_sub(bank.at)))
                                        }
                                    }
                                    On::Here => (BLOCKS + rank as u64 * APART + bank.at, bank.bytes),
                                };
                                let local_bytes = match kind {
                                    BufferKind::Stage => spots.stage.bytes,
                                    BufferKind::Question => spots.question.bytes,
                                    BufferKind::Answer => spots.answer.bytes,
                                };
                                check_transfer_bounds(remote_addr, remote_bytes, local_bytes, packet, bytes)
                                    .unwrap_or_else(|e| panic!("rank {rank} bounds: {e}"));
                                match packet {
                                    Packet::Stage { .. } => *stage_count += 1,
                                    Packet::Shuttle { tag, bytes: b, .. } => {
                                        if tag == 24 {
                                            assert_eq!(b, 4_980_800, "tag 24 open_prefix 19-layer ring packet size");
                                        }
                                        if tag == 20 {
                                            assert_eq!(b, 10_475_584, "tag 20 folded layer-20 quarter hidden packet size");
                                        }
                                        tags.insert(tag);
                                        *shuttle_count += 1;
                                    }
                                }
                                if send {
                                    wire.put(peer, packet).unwrap_or_else(|e| panic!("rank {rank} put: {e}"));
                                } else {
                                    wire.take(peer, packet).unwrap_or_else(|e| panic!("rank {rank} take: {e}"));
                                }
                            }
                            Step::Run(Launch::StateFlashReadRows(d)) if pass => {
                                assert!(!table_rooms.is_empty(), "rank {rank} missing Engram rooms");
                                assert!(
                                    table_rooms.iter().any(|r| r.at == d.features.at),
                                    "rank {rank} Engram launch without posted room"
                                );
                            }
                            Step::Run(Launch::LinksReceipt(d)) if !pass && rank < 4 => {
                                check_receipt(rank, 8, d, span)
                                    .unwrap_or_else(|e| panic!("rank {rank} receipt: {e}"));
                                *receipt_count += 1;
                            }
                            _ => (),
                        }
                    }
                };

                // 1. Warmup: `part.others()` (pass = true, piece = 0).
                wire.begin(0);
                for shape in part.others() {
                    let mut letter = Letter::new(&mut letter_buf);
                    part.blank(&shape, &mut letter);
                    let mut parts_list = letter.parts().to_vec();
                    let mut steps = part.steps(&shape);
                    check_steps(
                        &mut steps, &wire, &mut parts_list, true,
                        &mut stage_count, &mut shuttle_count, &mut receipt_count, &mut tags,
                    );
                }

                // 2. Live orders from desk.
                for order in orders {
                    let pass = check_order(&mut stages, order)
                        .unwrap_or_else(|e| panic!("rank {rank} order {}: {e}", order.piece().0));
                    if pass {
                        wire.begin(order.piece().0);
                    }
                    if order.passes_by(rank, 8) {
                        continue;
                    }
                    let mut letter = Letter::new(&mut letter_buf);
                    let shape = part.letter(order, &mut letter);
                    let mut parts_list = letter.parts().to_vec();
                    let mut steps = part.steps(&shape);
                    check_steps(
                        &mut steps, &wire, &mut parts_list, pass,
                        &mut stage_count, &mut shuttle_count, &mut receipt_count, &mut tags,
                    );
                    if let Order::Read { piece, .. } = order {
                        wire.through(piece.0)
                            .unwrap_or_else(|e| panic!("rank {rank} through {}: {e}", piece.0));
                    }
                }

                // 3. Shutdown drain: empty pipeline + every published bank released.
                assert!(stages.empty(), "rank {rank} pipeline not empty at shutdown");
                wire.drain().unwrap_or_else(|e| panic!("rank {rank} drain: {e}"));
                (
                    stage_count,
                    shuttle_count,
                    receipt_count,
                    tags,
                    wire.used_slots(true),
                    wire.used_slots(false),
                )
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (rank, (stages, shuttles, receipts, tags, out_slots, in_slots)) in stats.iter().enumerate() {
        assert!(*stages > 0, "rank {rank} saw no stage passes");
        assert!(*shuttles > 0, "rank {rank} saw no shuttles");
        assert!(tags.contains(&24), "rank {rank} never saw tag 24 (19-layer open_prefix)");
        assert!(tags.contains(&20), "rank {rank} never saw tag 20 (folded layer-20 quarter hidden)");
        assert!(!tags.contains(&21), "rank {rank} must not emit layer 0 tag 21 on 8 cards");
        for layer in 1..=19 {
            assert!(tags.contains(&layer), "rank {rank} missing shuttle layer tag {layer}");
        }
        // Resumed 64K+32K read must produce multi-strip prefix transfers on sources 2, 8, 14.
        for src in [2, 8, 14] {
            assert!(tags.contains(&(32 * src)), "rank {rank} missing layer {src} source strip 0");
            assert!(tags.contains(&(32 * src + 1)), "rank {rank} missing layer {src} source strip 1");
        }
        if rank < 4 {
            assert!(*receipts > 0, "rank {rank} saw no write receipts");
            // X sends 3 stage banks (1..=3) + 3 shuttle question banks (0..=2) to the SAME peer rank+4.
            assert_eq!(*out_slots, 6, "rank {rank} X out slots (3 stage + 3 question <= 7)");
            assert_eq!(*in_slots, 3, "rank {rank} X in slots (3 answers)");
        } else {
            // P receives 3 stage banks + 3 shuttle question banks from the SAME peer rank-4.
            assert_eq!(*in_slots, 6, "rank {rank} P in slots (3 stage + 3 question <= 7)");
            assert_eq!(*out_slots, 3, "rank {rank} P out slots (3 answers)");
        }
    }
}

#[test]
fn real_checks_refuse_invalid_8_card_inputs() {
    // 1. Crossings 7-slot limit on 8 cards: 7 distinct banks to same peer rank+4 fit; 8th refuses.
    {
        let mut it = peers::wires(8, Duration::from_millis(50)).into_iter();
        let w0 = it.next().unwrap();
        let w4 = it.nth(3).unwrap();
        std::thread::scope(|scope| {
            let t0 = scope.spawn(move || {
                for b in 0..7u64 {
                    let pkt = if b < 4 {
                        Packet::Stage { bank: b * 4096, bytes: 128 }
                    } else {
                        Packet::Shuttle { bank: 0x1000_0000 + b * 4096, tag: 1, bytes: 128 }
                    };
                    w0.put(4, pkt).unwrap();
                }
                let err = w0
                    .put(4, Packet::Shuttle { bank: 0x2000_0000, tag: 1, bytes: 128 })
                    .unwrap_err()
                    .to_string();
                assert!(err.contains("too many banks"), "expected 7-slot overflow, got: {err}");
                w0.drain().unwrap();
            });
            let t4 = scope.spawn(move || {
                for b in 0..7u64 {
                    let pkt = if b < 4 {
                        Packet::Stage { bank: b * 4096, bytes: 128 }
                    } else {
                        Packet::Shuttle { bank: 0x1000_0000 + b * 4096, tag: 1, bytes: 128 }
                    };
                    w4.take(0, pkt).unwrap();
                }
            });
            t0.join().unwrap();
            t4.join().unwrap();
        });
    }

    // 2. FIFO offer mismatch: sending Stage when receiver expects Shuttle refuses.
    {
        let wires = peers::wires(8, Duration::from_millis(50));
        wires[0].put(4, Packet::Stage { bank: 4096, bytes: 128 }).unwrap();
        let err = wires[4]
            .take(0, Packet::Shuttle { bank: 4096, tag: 24, bytes: 128 })
            .unwrap_err()
            .to_string();
        assert!(err.contains("sent Stage"), "expected FIFO mismatch, got: {err}");
    }

    // 3. Unreleased bank on `through` and `drain` refuses instead of silently succeeding.
    {
        let mut wires = peers::wires(8, Duration::from_millis(30));
        wires[0].begin(5);
        wires[0].put(4, Packet::Shuttle { bank: 4096, tag: 24, bytes: 4_980_800 }).unwrap();
        let err = wires[0].through(5).unwrap_err().to_string();
        assert!(err.contains("never released bank"), "expected through failure, got: {err}");

        wires[0].begin(6);
        wires[0].put(4, Packet::Stage { bank: 8192, bytes: 128 }).unwrap();
        let err = wires[0].drain().unwrap_err().to_string();
        assert!(err.contains("never released bank"), "expected drain failure, got: {err}");
    }

    // 4. `plan_transfer` and `check_transfer_bounds` refusals on 8 cards.
    let fit = exl3_fit(4, 65_536);
    let (_, spots) = rail_rooms(&fit.parts[0], 0, 8).unwrap();
    let sample_shuttle = {
        let mut found = None;
        for shape in fit.parts[0].others() {
            for step in fit.parts[0].steps(&shape) {
                if let Step::Run(Launch::LinksStage(d)) = step {
                    found = Some(d);
                    break;
                }
            }
        }
        found.unwrap()
    };
    // Oversized shuttle length (> 10_475_520) and zero length.
    let bad_shuttle = doors::links::Shuttle {
        send: true,
        rank: 0,
        peer: 4,
        tag: 24,
        length: 10_475_524,
        meta: sample_shuttle.meta,
        status: sample_shuttle.box0.part(0, 16),
        rail: Spot { on: On::Host, at: 0, bytes: 10_475_588 },
        checks: sample_shuttle.checks,
        input: Some(sample_shuttle.meta),
        output: None,
    };
    assert!(plan_transfer(0, &Step::Run(Launch::LinksShuttle(bad_shuttle)), &spots).is_err());
    assert!(plan_transfer(0, &Step::Run(Launch::LinksShuttle(doors::links::Shuttle { length: 0, ..bad_shuttle })), &spots).is_err());
    assert!(plan_transfer(0, &Step::Run(Launch::LinksShuttle(doors::links::Shuttle {
        length: 4_980_736,
        rail: Spot { on: On::Here, at: 0, bytes: 4_980_800 },
        ..bad_shuttle
    })), &spots).is_err());
    // Unaligned remote address, oversized packet vs local room (e.g. missing shuttle buffer).
    let pkt = Packet::Shuttle { bank: 8, tag: 24, bytes: 4_980_800 };
    assert!(check_transfer_bounds(HOST_BASE + 8, 4_980_800, spots.question.bytes, pkt, 4_980_800).is_err());
    assert!(check_transfer_bounds(HOST_BASE, 4_980_800, 0, pkt, 4_980_800).is_err());
    // Stage with `turn = true`, `rows = 0`, `rows = 4093`, or closed peer mapping (`remote_bytes = 0`).
    assert!(plan_transfer(0, &Step::Run(Launch::LinksStage(doors::links::Stage { turn: true, ..sample_shuttle })), &spots).is_err());
    assert!(plan_transfer(0, &Step::Run(Launch::LinksStage(doors::links::Stage { rows: 0, ..sample_shuttle })), &spots).is_err());
    assert!(plan_transfer(0, &Step::Run(Launch::LinksStage(doors::links::Stage { rows: 4093, ..sample_shuttle })), &spots).is_err());
    assert!(check_transfer_bounds(0, 0, spots.stage.bytes, Packet::Stage { bank: 0, bytes: 64 + 20484 }, 64 + 20484).is_err());

    // 5. `peel_tables` refusals: >2 tables, short room, missing feature range, short letter.
    let one_table = doors::state::FlashReadRows::features_bytes(4092).unwrap();
    let engram_step = fit.parts[0]
        .others()
        .into_iter()
        .flat_map(|s| fit.parts[0].steps(&s))
        .find(|s| matches!(s, Step::Run(Launch::StateFlashReadRows(_))))
        .unwrap();
    let Step::Run(Launch::StateFlashReadRows(ed)) = engram_step else { unreachable!() };
    let feat_bytes = doors::state::FlashReadRows::features_bytes(ed.rows).unwrap();
    let feat_spot = ed.features.part(0, feat_bytes);
    let room_spots = [Spot { on: On::Here, at: 0, bytes: one_table }; 4];
    let next = Cell::new(0);
    // Missing in parts:
    assert!(peel_tables(&room_spots, &next, 1 << 30, &mut vec![], &mut [engram_step]).is_err());
    // Room too small:
    let tiny_rooms = [Spot { on: On::Here, at: 0, bytes: feat_bytes - 1 }; 4];
    assert!(peel_tables(&tiny_rooms, &next, 1 << 30, &mut vec![(feat_spot, 0)], &mut [engram_step]).is_err());
    // Short letter:
    assert!(peel_tables(&room_spots, &next, feat_bytes - 1, &mut vec![(feat_spot, 0)], &mut [engram_step]).is_err());
    // More than 2 tables in one order:
    let mut three = vec![engram_step, engram_step, engram_step];
    let mut parts_three = vec![(feat_spot, 0), (feat_spot, feat_bytes as usize), (feat_spot, 2 * feat_bytes as usize)];
    assert!(peel_tables(&room_spots, &next, 1 << 30, &mut parts_three, &mut three).is_err());

    // 6. `check_receipt` refusals: wrong peer, rank >= peer, non-host, unaligned, past span.
    let good_receipt = doors::links::Receipt {
        send: 0,
        peer: 4,
        meta: Spot { on: On::Here, at: 0, bytes: 32 },
        rail: Spot { on: On::Host, at: 64, bytes: 64 },
        report: Spot { on: On::Here, at: 32, bytes: 56 },
        status: Spot { on: On::Here, at: 96, bytes: 16 },
    };
    check_receipt(0, 8, &good_receipt, 4096).unwrap();
    assert!(check_receipt(0, 8, &doors::links::Receipt { peer: 5, ..good_receipt }, 4096).is_err());
    assert!(check_receipt(4, 8, &good_receipt, 4096).is_err());
    assert!(check_receipt(0, 8, &doors::links::Receipt { rail: Spot { on: On::Here, at: 64, bytes: 64 }, ..good_receipt }, 4096).is_err());
    assert!(check_receipt(0, 8, &doors::links::Receipt { rail: Spot { on: On::Host, at: 32, bytes: 64 }, ..good_receipt }, 4096).is_err());
    assert!(check_receipt(0, 8, &doors::links::Receipt { rail: Spot { on: On::Host, at: 64, bytes: 56 }, ..good_receipt }, 4096).is_err());
    assert!(check_receipt(0, 8, &good_receipt, 64).is_err());

    // 7. `peers::check_span` and `peers::check_blocks` refusals.
    assert!(peers::check_span(true, 0, false).is_err());
    assert!(peers::check_span(false, 4096, false).is_err());
    let b0 = Block { device: 0, base: BLOCKS, bytes: 4 << 20, host: HOST_BASE, span: 8192, fill: Some((0, 4096)), alone: None, partner: None };
    let b1 = Block { device: 1, base: BLOCKS + APART, bytes: 4 << 20, host: 0, span: 8192, fill: Some((2048, 6144)), alone: None, partner: None };
    assert!(peers::check_blocks(&[b0, b1], 8192, false).is_err(), "overlapping fills must refuse");
    let b1_span = Block { span: 16384, fill: None, ..b1 };
    assert!(peers::check_blocks(&[b0, b1_span], 8192, false).is_err(), "mismatched span must refuse");
    let b1_alone = Block { fill: Some((4096, 8192)), alone: Some((4096, 8192)), ..b1 };
    assert!(peers::check_blocks(&[b0, b1_alone], 8192, false).is_err(), "mismatched alone must refuse");
}

#[test]
fn full_12_card_real_wire_and_rails_replay() {
    // 1. Verify 12-card planes fits 8 chats x 524,288 words on V100 with layers 1..=13 on P.
    let root = json::parse(include_bytes!("1214.json")).unwrap();
    let cfg = root.at("config").object().unwrap();
    let family12 = DeepSeek::with_planes(cfg).unwrap();
    let v100 = 33_775_157_248u64;
    let fit8 = family12
        .fit(v100, &Wishes { chats: Some(8), longest: Some(Pos(524_288)), ..Wishes::default() })
        .expect("12-card planes must fit 8 chats x 524,288 words");
    assert!(fit8.batching.lends(), "12-card planes must enable P attention assist");
    model::check_room(&fit8.parts, v100).unwrap();

    // 2. Startup fabric & rail checks for all 12 ranks (Stage a -> a+4, Shuttle a <-> a^8 on X/P).
    let mut fit = family12
        .fit(32_290u64 << 20, &Wishes { chats: Some(4), longest: Some(Pos(131_072)), ..Wishes::default() })
        .unwrap();
    let engram = synthetic_engram();
    for part in &mut fit.parts[..4] {
        part.bind_source(Arc::clone(&engram)).unwrap();
    }
    let host_bytes = family12.host_bytes();
    let mut rail_spots = Vec::with_capacity(12);
    for (rank, part) in fit.parts.iter().enumerate() {
        let span = runner::host_span(part.plan()).unwrap();
        assert!(span <= host_bytes.next_multiple_of(4096), "rank {rank} host_span {span} > {}", host_bytes.next_multiple_of(4096));
        let spots = model::block_rails(part, rank, 12).unwrap();
        let has_shuttle = !(4..8).contains(&rank);
        assert_eq!(spots.question.bytes > 0, has_shuttle, "rank {rank} shuttle room");
        assert_eq!(spots.answer.bytes > 0, has_shuttle, "rank {rank} answer room");
        if has_shuttle {
            assert!(3_407_936 <= spots.question.bytes, "13-layer tag 16 open_prefix must fit");
        }
        rail_spots.push(spots);
    }

    // 3. Generate realistic 12-card orders: lone 32K, resumed 64K+32K, writer interruption.
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let mut now = Time(0);
    let mut orders = Vec::new();
    let mut run_to_idle = |desk: &mut Desk<deepseek::Policy>, now: &mut Time| {
        let mut line = VecDeque::new();
        let mut turn = 0u32;
        loop {
            while let Some(Command::Pass(order)) = desk.next_pipeline(*now) {
                orders.push(order.clone());
                line.push_back(order);
            }
            let Some(order) = line.pop_front() else { break };
            now.0 += 50_000;
            let replies: Vec<_> = order
                .answers()
                .into_iter()
                .map(|_| {
                    turn += 1;
                    Said { words: vec![Word(700 + turn)], logs: None, drafts: Default::default() }
                })
                .collect();
            desk.done(order.piece(), replies);
        }
        assert!(desk.is_idle());
    };
    desk.arrive(make_ask(32_768, 100, 2), now).unwrap();
    run_to_idle(&mut desk, &mut now);

    // Resumed 64K + 32K prompt so `open_prefix` transfers 13 rings (tag 16) + multi-strip sources 2 & 8.
    let base: Vec<Word> = (0..65_536).map(|i| Word(2000 + ((i * 37 + 13) % 997) as u32)).collect();
    desk.arrive(
        Ask {
            question: Question { prompt: base.clone().into(), most: Rows(1), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        },
        now,
    )
    .unwrap();
    run_to_idle(&mut desk, &mut now);
    let mut ext = base;
    ext.extend((0..32_768).map(|i| Word(3000 + ((i * 53 + 7) % 997) as u32)));
    desk.arrive(
        Ask {
            question: Question { prompt: ext.into(), most: Rows(2), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        },
        now,
    )
    .unwrap();
    run_to_idle(&mut desk, &mut now);

    // Lone 32K interrupted mid-Overlap by a writer, then drained.
    now.0 += 120_000_000;
    desk.arrive(make_ask(32_768, 200, 2), now).unwrap();
    let mut line = VecDeque::new();
    let mut injected = false;
    let mut turn = 0u32;
    loop {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            if !injected && desk::Overlap::of(&order).is_some() {
                injected = true;
                desk.arrive(make_ask(64, 201, 4), now).unwrap();
            }
            orders.push(order.clone());
            line.push_back(order);
        }
        let Some(order) = line.pop_front() else { break };
        now.0 += 50_000;
        let replies: Vec<_> = order
            .answers()
            .into_iter()
            .map(|_| {
                turn += 1;
                Said { words: vec![Word(800 + turn)], logs: None, drafts: Default::default() }
            })
            .collect();
        desk.done(order.piece(), replies);
    }
    assert!(injected && desk.is_idle());

    // 4. Replay every order across all 12 ranks through real Crossings + Rails + Pipeline(3).
    assert!(!desk::Overlap::asks(0), "12-card Overlap keeps layer 0 local on X");
    let wires = peers::wires(12, Duration::from_secs(10));
    let stats: Vec<(usize, usize, BTreeSet<i32>, usize)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(12);
        for ((rank, part), mut wire) in fit.parts.iter_mut().enumerate().zip(wires) {
            let spots = rail_spots[rank];
            let orders = &orders;
            handles.push(scope.spawn(move || {
                let mut stages = Pipeline::new(3).unwrap();
                let mut letter_buf = vec![0u8; part.plan().letter as usize];
                let span = runner::host_span(part.plan()).unwrap();
                let (mut stage_count, mut shuttle_count, mut x_local_attn) = (0usize, 0usize, 0usize);
                let mut tags = BTreeSet::new();

                for order in orders {
                    let pass = check_order(&mut stages, order)
                        .unwrap_or_else(|e| panic!("rank {rank} order {}: {e}", order.piece().0));
                    if pass {
                        wire.begin(order.piece().0);
                    }
                    if order.passes_by(rank, 12) {
                        continue;
                    }
                    let mut letter = Letter::new(&mut letter_buf);
                    let shape = part.letter(order, &mut letter);
                    let steps = part.steps(&shape);
                    let is_overlap = desk::Overlap::of(order).is_some();
                    for step in &steps {
                        if rank == 0 && is_overlap && matches!(step, Step::Run(Launch::AttentionLatentPromptRead(_))) {
                            x_local_attn += 1;
                        }
                        match step {
                            Step::Run(Launch::LinksStage(d)) if !d.turn => {
                                let plan = plan_transfer(rank, step, &spots).unwrap();
                                check_transfer_bounds(
                                    HOST_BASE + plan.bank.at,
                                    span,
                                    spots.stage.bytes,
                                    plan.packet,
                                    plan.bytes,
                                )
                                .unwrap();
                                stage_count += 1;
                                if plan.send {
                                    wire.put(plan.peer, plan.packet).unwrap();
                                } else {
                                    wire.take(plan.peer, plan.packet).unwrap();
                                }
                            }
                            Step::Run(Launch::LinksShuttle(_)) => {
                                let plan = plan_transfer(rank, step, &spots).unwrap();
                                let local_bytes = match plan.buffer.unwrap() {
                                    BufferKind::Stage => spots.stage.bytes,
                                    BufferKind::Question => spots.question.bytes,
                                    BufferKind::Answer => spots.answer.bytes,
                                };
                                check_transfer_bounds(
                                    HOST_BASE + plan.bank.at,
                                    span,
                                    local_bytes,
                                    plan.packet,
                                    plan.bytes,
                                )
                                .unwrap();
                                if let Packet::Shuttle { tag, bytes: b, .. } = plan.packet {
                                    if tag == 16 {
                                        assert_eq!(b, 3_407_936, "tag 16 open_prefix 13-layer ring packet size");
                                    }
                                    tags.insert(tag);
                                }
                                shuttle_count += 1;
                                if plan.send {
                                    wire.put(plan.peer, plan.packet).unwrap();
                                } else {
                                    wire.take(plan.peer, plan.packet).unwrap();
                                }
                            }
                            _ => (),
                        }
                    }
                    if let Order::Read { piece, .. } = order {
                        wire.through(piece.0).unwrap();
                    }
                }
                assert!(stages.empty());
                wire.drain().unwrap();
                (stage_count, shuttle_count, tags, x_local_attn)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    assert!(stats[0].3 > 0, "X must run layer 0 attention locally during 12-card Overlap");
    for (rank, (stages, shuttles, tags, _)) in stats.iter().enumerate() {
        assert!(*stages > 0, "rank {rank} saw no stage passes");
        if !(4..8).contains(&rank) {
            assert!(*shuttles > 0, "rank {rank} saw no shuttles");
            assert!(tags.contains(&16), "rank {rank} missing tag 16 (13-layer open_prefix)");
            assert!(!tags.contains(&21), "rank {rank} must not emit layer 0 tag 21 on 12 cards");
            for layer in 1..=13 {
                assert!(tags.contains(&layer), "rank {rank} missing shuttle layer tag {layer}");
            }
            for src in [2, 8] {
                assert!(tags.contains(&(32 * src)), "rank {rank} missing source {src} strip 0");
                assert!(tags.contains(&(32 * src + 1)), "rank {rank} missing source {src} strip 1");
            }
        } else {
            assert_eq!(*shuttles, 0, "Y rank {rank} must not emit shuttles");
        }
    }
}

/// Both assisted prompt reads (eight-card EXL3 `OverlapTwo` and twelve-card `Overlap`)
/// compute layer 0 locally on board X: board P answers layers 1..=19 (8c) or 1..=13 (12c)
/// only, never layer 0 (no tag 21 shuttle, `open_prefix` starts at layer 1).
#[test]
fn both_eight_and_twelve_card_assisted_reads_compute_layer_zero_on_x() {
    assert!(!desk::OverlapTwo::asks(0), "8-card OverlapTwo must keep layer 0 local on X");
    assert!(!desk::Overlap::asks(0), "12-card Overlap must keep layer 0 local on X");

    let root = json::parse(include_bytes!("1214.json")).unwrap();
    let cfg = root.at("config").object().unwrap();
    let f12 = DeepSeek::with_planes(cfg).unwrap();
    let fit12 = f12
        .fit(32_290u64 << 20, &Wishes { chats: Some(2), longest: Some(Pos(32_768)), ..Wishes::default() })
        .unwrap();
    let fit8 = exl3_fit(2, 32_768);

    for (label, fit, helper_rank, want_open_tag, want_open_bytes, want_last_layer) in [
        ("8-card EXL3", &fit8, 4usize, 24i32, 4_980_800u64, 19i32),
        ("12-card planes", &fit12, 8usize, 16i32, 3_407_936u64, 13i32),
    ] {
        assert!(fit.batching.lends(), "{label}: assist must be enabled");
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let (mut now, mut turn) = (Time(0), 0u32);
        let mut orders = Vec::new();
        desk.arrive(make_ask(24_576, 77, 1), now).unwrap();
        drain_orders(&mut desk, &mut now, &mut turn, &mut orders);

        let mut x_local_l0 = 0usize;
        let mut open_bytes = None;
        let mut helper_tags = BTreeSet::new();
        for order in &orders {
            let is_assisted = desk::OverlapTwo::of(order).is_some() || desk::Overlap::of(order).is_some();
            if !is_assisted {
                continue;
            }
            for step in fit.parts[0].steps(&fit.parts[0].shape(order)) {
                if matches!(step, Step::Run(Launch::AttentionLatentPromptRead(_))) {
                    x_local_l0 += 1;
                }
                if let Step::Run(Launch::LinksShuttle(d)) = step {
                    assert_ne!(d.tag, 21, "{label}: X emitted layer 0 tag 21");
                    if d.tag == want_open_tag {
                        open_bytes = Some(d.rail.bytes);
                    }
                }
            }
            for step in fit.parts[helper_rank].steps(&fit.parts[helper_rank].shape(order)) {
                if let Step::Run(Launch::LinksShuttle(d)) = step {
                    assert_ne!(d.tag, 21, "{label}: P received/sent layer 0 tag 21");
                    helper_tags.insert(d.tag);
                }
            }
        }
        assert!(x_local_l0 > 0, "{label}: X must run layer 0 attention locally during assisted turns");
        assert_eq!(open_bytes, Some(want_open_bytes), "{label}: open_prefix must transfer layers 1..={want_last_layer} only");
        for layer in 1..=want_last_layer {
            assert!(helper_tags.contains(&layer), "{label}: P missing layer {layer} shuttle");
        }
    }
}
