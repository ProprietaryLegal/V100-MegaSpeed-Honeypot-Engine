// SPDX-License-Identifier: Apache-2.0
//! Walk every cross-board transfer (`LinksStage` and `LinksShuttle`) of a whole long read
//! through the same wire-routing rule that `card::peers::Crossings::slot` enforces on real cards.
use card::peers::{Packet, check_pass};
use deepseek::{DeepSeek, Image, Policy, Share, Sizes, Stage};
use desk::{Ask, Command, Desk, Draw, Model, Order, Pos, Question, Rows, Said, Time, Word};
use doors::{Launch, On};
use model::{Family, Fit, Part, Step, Wishes};
use pack::{Rank, deepseek::LayerExl3};
use std::collections::{BTreeMap, VecDeque};

fn checkpoint() -> json::Object {
    json::parse(include_bytes!("1214.json"))
        .unwrap()
        .at("config")
        .object()
        .unwrap()
        .clone()
}

fn exl3_specs(rank: Rank) -> BTreeMap<usize, LayerExl3> {
    let stage = Stage::of(rank).unwrap();
    stage
        .layers()
        .map(|i| {
            let (native, held, tr_words) = if i < 20 {
                (198, 186, 130_000_000)
            } else {
                (175, 209, 135_000_000)
            };
            (i, LayerExl3 { native, held, tr_words })
        })
        .collect()
}

fn run_long_read(fit: &Fit<Share, Policy>, prompt_len: usize) -> Vec<Order> {
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let prompt: Vec<Word> = (0..prompt_len).map(|i| Word(1000 + (i % 97) as u32)).collect();
    desk.arrive(
        Ask {
            question: Question {
                prompt: prompt.into(),
                most: Rows(1),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        },
        Time(0),
    )
    .unwrap();
    let mut orders = Vec::new();
    let mut line = VecDeque::new();
    let (mut now, mut turn) = (Time(0), 0u32);
    loop {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            orders.push(order.clone());
            line.push_back(order);
        }
        let Some(order) = line.pop_front() else {
            break;
        };
        now.0 += 50_000;
        let replies: Vec<_> = order
            .answers()
            .into_iter()
            .map(|_| {
                turn += 1;
                Said { words: vec![Word(42 + turn)], logs: None, drafts: Default::default() }
            })
            .collect();
        desk.done(order.piece(), replies);
    }
    assert!(desk.is_idle());
    orders
}

/// Walk every `LinksStage` and `LinksShuttle` transfer emitted across all ranks for all `orders`
/// through `card::peers::check_pass`, returning `(stages_checked, shuttles_checked)`.
fn walk_transfers(fit: &Fit<Share, Policy>, orders: &[Order]) -> (usize, usize) {
    let cards = fit.parts.len();
    let (mut stages, mut shuttles) = (0usize, 0usize);
    for (o_idx, order) in orders.iter().enumerate() {
        for (rank, part) in fit.parts.iter().enumerate() {
            let steps = part.steps(&part.shape(order));
            for step in steps {
                match step {
                    Step::Run(Launch::LinksStage(d)) if !d.turn => {
                        let size = 20484 * u64::from(d.wide.is_some())
                            + 89 * u64::from(d.mirror.is_some())
                            + 2048 * u64::from(d.blocks.is_some());
                        let packet = Packet::Stage {
                            bank: d.rail.at,
                            bytes: 64 + d.rows as u64 * size,
                        };
                        let send = d.send == 1;
                        check_pass(cards, rank, d.peer as usize, packet, send).unwrap_or_else(|e| {
                            panic!(
                                "cards={cards} order={o_idx} rank={rank} send={send} stage to {}: {e}",
                                d.peer
                            )
                        });
                        stages += 1;
                    }
                    Step::Run(Launch::LinksShuttle(d)) => {
                        assert_eq!(d.rank as usize, rank, "shuttle rank field mismatch");
                        assert_eq!(d.rail.on, On::Host, "shuttle must use host rail");
                        let packet = Packet::Shuttle {
                            bank: d.rail.at,
                            tag: d.tag,
                            bytes: 64 + d.length as u64,
                        };
                        check_pass(cards, rank, d.peer as usize, packet, d.send).unwrap_or_else(|e| {
                            panic!(
                                "cards={cards} order={o_idx} rank={rank} send={} shuttle to {}: {e}",
                                d.send, d.peer
                            )
                        });
                        shuttles += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    (stages, shuttles)
}

#[test]
fn every_transfer_of_long_reads_passes_card_wire_routing() {
    let cfg = checkpoint();
    let sizes = Sizes::read(&cfg).unwrap();
    let wishes = Wishes {
        chats: Some(4),
        longest: Some(Pos(65_536)),
        ..Wishes::default()
    };

    // 1. Eight cards EXL3 (two-board assist: Stage a -> a + 4, Shuttle a <-> a ^ 4).
    let exl3 = DeepSeek::with_exl3(&cfg, exl3_specs).unwrap();
    let fit8 = exl3.fit(32_290u64 << 20, &wishes).unwrap();
    assert!(fit8.batching.lends(), "8-card EXL3 must enable two-board assist");
    let orders8 = run_long_read(&fit8, 32_768);
    let (s8, sh8) = walk_transfers(&fit8, &orders8);
    assert!(s8 > 0 && sh8 > 0, "8-card EXL3 expected stages and shuttles, got ({s8}, {sh8})");

    // 2. Twelve cards, resident planes cut (three-board assist: Stage a -> a + 4, Shuttle a <-> a ^ 8).
    let planes12 = DeepSeek::with_planes(&cfg).unwrap();
    let fit12_planes = planes12.fit(32_290u64 << 20, &wishes).unwrap();
    assert!(fit12_planes.batching.lends(), "12-card planes must enable three-board assist");
    let orders12_p = run_long_read(&fit12_planes, 32_768);
    let (s12p, sh12p) = walk_transfers(&fit12_planes, &orders12_p);
    assert!(s12p > 0 && sh12p > 0, "12-card planes expected stages and shuttles, got ({s12p}, {sh12p})");

    // 3. Twelve cards, published cut (no shuttles, Stage a -> a + 4 across X->Y->P).
    let pub12 = DeepSeek::describe(&cfg, 12).unwrap();
    let fit12_pub = pub12.fit(32_290u64 << 20, &wishes).unwrap();
    let orders12_pub = run_long_read(&fit12_pub, 32_768);
    let (s12pub, sh12pub) = walk_transfers(&fit12_pub, &orders12_pub);
    assert!(s12pub > 0 && sh12pub == 0, "12-card published expected stages only, got ({s12pub}, {sh12pub})");

    // 4. Eight cards offloaded cut (Stage a -> a + 4, no shuttles).
    let off8_imgs: Vec<_> = (0..8)
        .map(|r| Image::with_planes(&sizes, Rank::new(r, 8).unwrap()).unwrap())
        .collect();
    let off8_heads: Vec<_> = off8_imgs
        .iter()
        .map(|img| img.reserved_head(cfg.clone(), include_str!("index.sha256").trim()).unwrap())
        .collect();
    let off8_refs: Vec<_> = off8_heads.iter().collect();
    let off8 = DeepSeek::read(&off8_refs).unwrap();
    let fit8_off = off8.fit(32_290u64 << 20, &wishes).unwrap();
    let orders8_off = run_long_read(&fit8_off, 32_768);
    let (s8off, sh8off) = walk_transfers(&fit8_off, &orders8_off);
    assert!(s8off > 0 && sh8off == 0, "8-card offloaded expected stages only, got ({s8off}, {sh8off})");

    // 5. Muse on two cards (cards == 2: bidirectional Shuttle 0 <-> 1, no Stage).
    let shuttle = Packet::Shuttle { bank: 0, tag: 1, bytes: 128 };
    let stage = Packet::Stage { bank: 0, bytes: 128 };
    for rank in 0..2 {
        for peer in 0..2 {
            for sending in [true, false] {
                let want_shuttle = rank != peer;
                assert_eq!(
                    check_pass(2, rank, peer, shuttle, sending).is_ok(),
                    want_shuttle,
                    "muse 2-card shuttle rank={rank} peer={peer} send={sending}"
                );
                assert!(
                    check_pass(2, rank, peer, stage, sending).is_err(),
                    "muse 2-card stage must be rejected"
                );
            }
        }
    }
    assert!(check_pass(2, 0, 2, shuttle, true).is_err());
}
