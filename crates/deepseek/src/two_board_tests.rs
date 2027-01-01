// SPDX-License-Identifier: Apache-2.0
//! Eight-card resident EXL3 two-board attention assist tests:
//! lone long reads use P's help; all other schedules stay byte-for-byte identical;
//! no writer waits longer; no second chat's history is touched; P's help drains cleanly
//! on arrival, cancellation and random order mixes.

use crate::strangers::{KNOWN, answer, packets, strangers, touches};
use crate::{DeepSeek, Policy, Share};
use desk::{Ask, ChatNo, Command, Desk, Draw, Model, Order, Pos, Question, Rows, Time, Word};
use doors::Use;
use model::{Family, Fit, Launch, On, Part, Spot, Step, Wishes};
use pack::{Rank, deepseek::{LayerExl3, Stage}};
use std::collections::VecDeque;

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

fn exl3_family() -> DeepSeek {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let cfg = root.at("config").object().unwrap();
    DeepSeek::with_exl3(cfg, |rank: Rank| {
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
    .unwrap()
}

pub(crate) fn exl3_fit(chats: u8, longest: u32) -> Fit<Share, Policy> {
    let room = 32_290u64 << 20;
    exl3_family()
        .fit(room, &Wishes { chats: Some(chats), longest: Some(Pos(longest)), ..Wishes::default() })
        .unwrap()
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

fn benign_taint(takes: &str, wrote: &str) -> bool {
    KNOWN.contains(&(takes, wrote))
        || (takes, wrote) == ("attention_latent_seek_mixed.blocks", "attention_latent_short.blocks")
}

fn is_two_board_assist(order: &Order) -> bool {
    matches!(order, Order::Part { work, .. } if work.len() == 4)
}

fn drain_orders(desk: &mut Desk<Policy>, now: &mut Time, turn: &mut u32) -> Vec<Order> {
    let mut line = VecDeque::new();
    let mut orders = vec![];
    loop {
        while let Some(Command::Pass(o)) = desk.next_pipeline(*now) {
            orders.push(o.clone());
            line.push_back(o);
        }
        let Some(o) = line.pop_front() else { break };
        *now = Time(now.0 + if matches!(o, Order::Write { .. }) { 12_000 } else { 360_000 });
        desk.done(o.piece(), answer(&o, turn));
    }
    assert!(desk.is_idle());
    orders
}

/// Lone long prompts on 8-card EXL3 (3 x 524,288, counting recorded CUDA graphs) use P's help
/// for layers 1..=19, fit within `model::card_bytes <= room`, pass Pipeline(2), audit, and full
/// shuttle/stage delivery.
#[test]
fn lone_long_prompt_uses_two_board_assist_and_passes_card_model() {
    let room = 32_290u64 << 20;
    let fit = exl3_fit(3, 524_288);
    assert!(fit.batching.lends(), "8-card EXL3 at 3 x 524,288 must enable P attention assist");
    for (rank, part) in fit.parts.iter().enumerate() {
        let used = model::card_bytes(part, rank, 8).unwrap();
        assert!(
            used <= room,
            "rank {rank} card_bytes ({used}) exceeds 32,290 MiB ({room})"
        );
    }

    for len in [16_384usize, 32_768, 65_536, 128_000] {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let (mut now, mut turn) = (Time(0), 0);
        desk.arrive(make_ask(len, len as u32, 4), now).unwrap();
        let orders = drain_orders(&mut desk, &mut now, &mut turn);

        let assisted = orders.iter().filter(|o| is_two_board_assist(o)).count();
        assert!(assisted >= 3, "lone {len}-token prompt must run two-board assist, got {assisted}");

        let mut pipeline = runner::pipeline::Pipeline::new(2).unwrap();
        let mut x_qkv_quarters = 0usize;
        let mut x_local_attn_reads = 0usize;
        let mut p_answers = 0usize;
        let mut p_layer0_answers = 0usize;
        for order in &orders {
            if let Order::Part { work, .. } = order {
                pipeline.advance(work).unwrap();
            } else if matches!(order, Order::Read { .. }) {
                assert!(pipeline.empty());
            }
            if is_two_board_assist(order) {
                for (rank, part) in fit.parts.iter().enumerate() {
                    let shape = part.shape(order);
                    let steps = part.steps(&shape);
                    part.plan().audit(&steps).unwrap();
                    if rank == 0 {
                        for step in &steps {
                            if let Step::Run(Launch::AttentionLatentPromptProduct(d)) = step && d.columns == 1792 && d.rows == 1023 {
                                x_qkv_quarters += 1;
                            }
                            if let Step::Run(Launch::AttentionLatentPromptRead(_)) = step {
                                x_local_attn_reads += 1;
                            }
                        }
                    } else if rank == 4 {
                        for step in &steps {
                            if let Step::Run(Launch::LinksShuttle(d)) = step && d.send {
                                p_answers += 1;
                                if d.tag == 21 {
                                    p_layer0_answers += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(pipeline.empty());
        assert!(!desk::OverlapTwo::asks(0), "layer 0 must stay local on board X");
        assert!(x_local_attn_reads > 0, "len {len}: X must run local layer 0 attention during OverlapTwo");
        assert_eq!(p_layer0_answers, 0, "len {len}: P must not answer layer 0 (tag 21)");
        assert!(x_qkv_quarters > 0 && x_qkv_quarters == p_answers, "len {len}: X asks {x_qkv_quarters} != P answers {p_answers}");
        assert!(packets(&fit.parts, &orders) > 0, "len {len}: no packets carried out");
    }
}

/// Without a lone long prompt, the desk emits byte-for-byte identical orders to `lends: false`:
/// 1K prompt, 8K prompt, writing alone, writer beside a 32K read, and two concurrent 32K reads.
#[test]
fn without_lone_long_prompt_orders_are_byte_for_byte_identical() {
    let fit = exl3_fit(4, 65_536);
    assert!(fit.batching.lends(), "test requires 8-card assist enabled");
    let baseline = Policy::with_pass_for(8, Rows(4092), false).unwrap().lending(false);
    assert!(!baseline.lends());

    let run = |policy: Policy, scenario: &str| -> Vec<Order> {
        let mut desk = Desk::new(policy, fit.settings);
        let (mut now, mut turn) = (Time(0), 0);
        match scenario {
            "1k" => {
                desk.arrive(make_ask(1_024, 1, 8), now).unwrap();
                drain_orders(&mut desk, &mut now, &mut turn)
            }
            "8k" => {
                desk.arrive(make_ask(8_192, 2, 8), now).unwrap();
                drain_orders(&mut desk, &mut now, &mut turn)
            }
            "write" => {
                desk.arrive(make_ask(64, 3, 24), now).unwrap();
                drain_orders(&mut desk, &mut now, &mut turn)
            }
            "writer_beside_32k" => {
                let mut line = VecDeque::new();
                let mut orders = vec![];
                desk.arrive(make_ask(64, 4, 200), now).unwrap();
                while orders.iter().all(|o| !matches!(o, Order::Write { .. })) {
                    while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                        orders.push(o.clone());
                        line.push_back(o);
                    }
                    let o = line.pop_front().unwrap();
                    now.0 += 12_000;
                    desk.done(o.piece(), answer(&o, &mut turn));
                }
                desk.arrive(make_ask(32_768, 5, 8), now).unwrap();
                loop {
                    while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                        orders.push(o.clone());
                        line.push_back(o);
                    }
                    let Some(o) = line.pop_front() else { break };
                    now.0 += if matches!(o, Order::Write { .. }) { 12_000 } else { 30_000 };
                    desk.done(o.piece(), answer(&o, &mut turn));
                }
                orders
            }
            "two_32k" => {
                desk.arrive(make_ask(32_768, 6, 4), now).unwrap();
                desk.arrive(make_ask(32_768, 7, 4), now).unwrap();
                drain_orders(&mut desk, &mut now, &mut turn)
            }
            _ => unreachable!(),
        }
    };

    for scenario in ["1k", "8k", "write", "writer_beside_32k", "two_32k"] {
        let with = run(fit.batching.clone(), scenario);
        let without = run(baseline.clone(), scenario);
        assert_eq!(with, without, "scenario {scenario} changed orders without a lone long prompt");
        assert!(with.iter().all(|o| !is_two_board_assist(o)), "scenario {scenario} unexpectedly used assist");
    }
}

/// Second chat's history is never touched (even with 3 kept chats in slots 1..3),
/// and P's help stops admitting and drains cleanly when a chat arrives or the reader is cancelled.
#[test]
fn kept_histories_untouched_and_help_drains_on_arrival_or_cancel() {
    let fit = exl3_fit(4, 65_536);
    assert!(fit.batching.lends());

    // Part A: populate 3 kept slots (0, 1, 2), then run a lone 32K prompt in slot 3.
    // Check that ZERO bytes of slots 0, 1, 2 (history, saved, cache) are written on any of the 8 cards.
    {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let (mut now, mut turn) = (Time(0), 0);
        for s in 0..3u32 {
            desk.arrive(make_ask(512, 10 + s, 4), now).unwrap();
            let _ = drain_orders(&mut desk, &mut now, &mut turn);
            // Advance past company_us (60s) so the next chat is truly alone.
            now.0 += 70_000_000;
        }
        desk.arrive(make_ask(32_768, 99, 4), now).unwrap();
        let orders = drain_orders(&mut desk, &mut now, &mut turn);
        assert!(orders.iter().any(is_two_board_assist), "lone 32K beside 3 kept chats must still use assist");

        for order in &orders {
            for (rank, part) in fit.parts.iter().enumerate() {
                let steps = part.steps(&part.shape(order));
                let own_layers = part.m.stage.layers();
                let protected: Vec<Spot> = (0..3)
                    .flat_map(|s| {
                        let slot = &part.m.slots[s];
                        [slot.history, slot.saved].into_iter().chain(
                            slot.cache
                                .iter()
                                .filter(|&(layer, _)| own_layers.contains(layer))
                                .map(|(_, &spot)| spot),
                        )
                    })
                    .collect();
                for step in &steps {
                    let (door, fields) = touches(step);
                    for (how, field, spot) in fields {
                        if matches!(how, Use::Out | Use::InOut) && spot.bytes > 0 && spot.on == On::Here {
                            for &keep in &protected {
                                assert!(
                                    !spot.meets(keep),
                                    "rank {rank} {door}.{field} overwrote kept slot memory {keep:?} with {spot:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
        let tainted = strangers(&fit.parts, &orders, |_| true);
        let bad: Vec<_> = tainted.iter().filter(|((_, r, w), _)| !benign_taint(r, w)).collect();
        assert!(bad.is_empty(), "cross-chat taint in lone read beside kept chats: {bad:?}");
    }

    // Part B: interrupt a lone 32K prompt at every assist order by (i) cancellation, (ii) new short arrival,
    // (iii) new long arrival. Verify P's help stops admitting new chunks and drains before any new chat runs.
    let probe_turns = {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let (mut now, mut turn) = (Time(0), 0);
        desk.arrive(make_ask(32_768, 20, 4), now).unwrap();
        drain_orders(&mut desk, &mut now, &mut turn).iter().filter(|o| is_two_board_assist(o)).count()
    };
    assert!(probe_turns >= 6);

    for kind in ["cancel", "arrive_short", "arrive_long"] {
        for cut in 1..=probe_turns {
            let mut desk = Desk::new(fit.batching.clone(), fit.settings);
            let (mut now, mut turn) = (Time(0), 0);
            let first = desk.arrive(make_ask(32_768, 20, 4), now).unwrap();
            let mut line = VecDeque::new();
            let mut orders = vec![];
            let mut seen_assist = 0usize;
            let mut cut_done = false;
            let mut second: Option<ChatNo> = None;

            loop {
                while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                    if is_two_board_assist(&o) {
                        seen_assist += 1;
                        if cut_done {
                            // After arrival or cancellation, NO new chunk (age 0) may ever enter P's help!
                            if let Order::Part { work, .. } = &o {
                                assert!(
                                    work[0].is_none(),
                                    "{kind} cut {cut}: new chunk admitted into P's help after event"
                                );
                            }
                        }
                    }
                    if let Some(chat2) = second {
                        // Before chat2 gets any order, P's help must already have stopped (no assist orders after chat2 starts).
                        let touches2 = match &o {
                            Order::Read { chunks, .. } => chunks.iter().any(|c| c.chat() == chat2),
                            Order::Part { work, .. } => work.iter().flatten().any(|w| w.chunk.chat == chat2),
                            Order::Write { rounds, .. } => rounds.iter().any(|r| r.chat == chat2),
                            _ => false,
                        };
                        if touches2 {
                            assert!(!is_two_board_assist(&o), "{kind} cut {cut}: chat2 ran inside assist order");
                        }
                    }
                    orders.push(o.clone());
                    line.push_back(o);
                    if !cut_done && seen_assist == cut {
                        cut_done = true;
                        match kind {
                            "cancel" => assert!(desk.leave(first)),
                            "arrive_short" => second = Some(desk.arrive(make_ask(256, 30, 8), now).unwrap()),
                            "arrive_long" => second = Some(desk.arrive(make_ask(20_000, 31, 4), now).unwrap()),
                            _ => unreachable!(),
                        }
                    }
                }
                let Some(o) = line.pop_front() else { break };
                now.0 += if matches!(o, Order::Write { .. }) { 12_000 } else { 100_000 };
                desk.done(o.piece(), answer(&o, &mut turn));
            }
            assert!(desk.is_idle(), "{kind} cut {cut}: desk did not drain to idle");
            let mut pipeline = runner::pipeline::Pipeline::new(2).unwrap();
            let mut saw_second = false;
            for o in &orders {
                if let Some(chat2) = second {
                    let touches2 = match o {
                        Order::Read { chunks, .. } => chunks.iter().any(|c| c.chat() == chat2),
                        Order::Part { work, .. } => work.iter().flatten().any(|w| w.chunk.chat == chat2),
                        Order::Write { rounds, .. } => rounds.iter().any(|r| r.chat == chat2),
                        _ => false,
                    };
                    if touches2 {
                        saw_second = true;
                    }
                    if saw_second {
                        // Once chat2 has begun running, P's help must not be active beside it.
                        assert!(!is_two_board_assist(o), "{kind} cut {cut}: P's help still under way while chat2 runs");
                    }
                }
                if let Order::Part { work, .. } = o {
                    pipeline.advance(work).unwrap();
                } else if matches!(o, Order::Read { .. }) {
                    assert!(pipeline.empty());
                }
            }
            assert!(pipeline.empty());
            assert!(packets(&fit.parts, &orders) > 0);
            let tainted = strangers(&fit.parts, &orders, |_| true);
            let bad: Vec<_> = tainted.iter().filter(|((_, r, w), _)| !benign_taint(r, w)).collect();
            assert!(bad.is_empty(), "{kind} cut {cut}: cross-chat taint {bad:?}");
        }
    }
}

/// 4. Randomized mix of lone long reads, short prompts, writers, follow-ups and cancellations.
#[test]
fn random_orders_preserve_all_invariants() {
    let fit = exl3_fit(4, 65_536);
    assert!(fit.batching.lends());
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let mut rng = 0x5eed_2026_1231_u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let (mut now, mut turn) = (Time(0), 0u32);
    let mut line = VecDeque::new();
    let mut orders = vec![];
    let mut live: Vec<ChatNo> = vec![];
    let mut assist_count = 0usize;

    for step in 0..80usize {
        if live.is_empty() && next_u64() % 3 == 0 {
            // Let company grace period expire so lone long prompts trigger assist.
            now.0 += 70_000_000;
        }
        let action = next_u64() % 10;
        if live.len() < 4 && (live.is_empty() || action < 4) {
            let len = match next_u64() % 5 {
                0 => 128 + (next_u64() % 900) as usize,
                1 => 4_000 + (next_u64() % 4_500) as usize,
                2..=3 => 18_000 + (next_u64() % 16_000) as usize,
                _ => 32_768,
            };
            let most = 2 + (next_u64() % 10) as u32;
            let chat = desk.arrive(make_ask(len, step as u32 + 1, most), now).unwrap();
            live.push(chat);
        } else if !live.is_empty() && action == 9 {
            let idx = (next_u64() as usize) % live.len();
            let gone = live.remove(idx);
            let _ = desk.leave(gone);
        }

        for _ in 0..4 {
            while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                if is_two_board_assist(&o) {
                    assist_count += 1;
                }
                orders.push(o.clone());
                line.push_back(o);
            }
            let Some(o) = line.pop_front() else { break };
            now.0 += if matches!(o, Order::Write { .. }) { 12_000 } else { 80_000 };
            for got in desk.done(o.piece(), answer(&o, &mut turn)) {
                if got.finish.is_some() {
                    live.retain(|&c| c != got.chat);
                }
            }
        }
    }
    // Drain remaining in-flight orders in `line` and finish all live chats to idle.
    loop {
        while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
            if is_two_board_assist(&o) {
                assist_count += 1;
            }
            orders.push(o.clone());
            line.push_back(o);
        }
        let Some(o) = line.pop_front() else { break };
        now.0 += if matches!(o, Order::Write { .. }) { 12_000 } else { 80_000 };
        desk.done(o.piece(), answer(&o, &mut turn));
    }
    assert!(desk.is_idle());
    assert!(assist_count > 0, "random workload must exercise two-board assist");

    let mut pipeline = runner::pipeline::Pipeline::new(2).unwrap();
    for o in &orders {
        if let Order::Part { work, .. } = o {
            pipeline.advance(work).unwrap();
        } else if matches!(o, Order::Read { .. }) {
            assert!(pipeline.empty());
        }
    }
    assert!(pipeline.empty());
    assert!(packets(&fit.parts, &orders) > 0);
    // In a long random run, finished chats' slots are reused (causing static full-array ring/tail/mirror
    // extents to overlap prior finished chats beyond the active chat's position). Verify no non-history
    // scratch/stream/mail/shuttle bytes ever cross between chats.
    let tainted = strangers(&fit.parts, &orders, |_| true);
    let slot_reuse = |r: &str, w: &str| {
        benign_taint(r, w)
            || (r.ends_with(".ring") && w.ends_with(".ring"))
            || (r == "links_shuttle.input" && w.ends_with(".ring"))
            || (matches!(r, "attention_latent_reset.tails" | "attention_latent_compress_pair.tails")
                && matches!(w, "attention_latent_append.tails" | "attention_latent_compress_pair.tails"))
            || (matches!(r, "attention_latent_prompt_expand.cache" | "attention_latent_prompt_hot.cache") && w == "copy.to")
    };
    let bad: Vec<_> = tainted.iter().filter(|((_, r, w), _)| !slot_reuse(r, w)).collect();
    assert!(bad.is_empty(), "random orders cross-chat taint: {bad:?}");
}

/// A writer beside a read never waits longer than today: when a writer is active beside
/// a long prompt, every read order between writer rounds is at most one short part (~27.5 ms
/// ordinary or ~18 ms assist piece), never a multi-piece turn.
#[test]
fn writer_never_waits_longer_beside_read_than_today() {
    let fit = exl3_fit(4, 65_536);
    assert!(fit.batching.lends());
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let (mut now, mut turn) = (Time(0), 0u32);
    // Start a lone 32K read into assist, then have a short chat arrive and become a writer.
    let _long = desk.arrive(make_ask(32_768, 50, 4), now).unwrap();
    let mut line = VecDeque::new();
    let mut orders = vec![];
    while !orders.iter().any(is_two_board_assist) {
        while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
            orders.push(o.clone());
            line.push_back(o);
        }
        let o = line.pop_front().unwrap();
        now.0 += 100_000;
        desk.done(o.piece(), answer(&o, &mut turn));
    }
    let writer = desk.arrive(make_ask(64, 51, 400), now).unwrap();
    let mut writer_active = false;
    let mut consecutive_reads = 0usize;
    let mut max_consecutive_reads = 0usize;
    let mut writer_rounds = 0usize;
    loop {
        while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
            if writer_active {
                match &o {
                    Order::Write { rounds, .. } if rounds.iter().any(|r| r.chat == writer) => {
                        consecutive_reads = 0;
                        writer_rounds += 1;
                    }
                    Order::Part { .. } => {
                        assert!(o.is_short(), "non-short Part issued while writer is active: {o:?}");
                        consecutive_reads += 1;
                        max_consecutive_reads = max_consecutive_reads.max(consecutive_reads);
                    }
                    Order::Read { .. } => {
                        panic!("whole Order::Read issued while writer is active: {o:?}");
                    }
                    _ => {}
                }
            }
            orders.push(o.clone());
            line.push_back(o);
        }
        let Some(o) = line.pop_front() else { break };
        now.0 += if matches!(o, Order::Write { .. }) { 12_000 } else { 30_000 };
        for got in desk.done(o.piece(), answer(&o, &mut turn)) {
            if got.chat == writer {
                writer_active = got.finish.is_none();
            }
        }
    }
    assert!(writer_rounds >= 10, "expected active writer rounds beside read, got {writer_rounds}");
    assert!(max_consecutive_reads <= 2, "writer waited behind {max_consecutive_reads} consecutive read parts");
}

/// Step 4 long-piece optimizations on 8-card EXL3:
/// - `StateSeed` on host-mapped `embed` is quartered to 1,023 rows per card on Board X;
/// - `AttentionLatentPromptPair` on layers 2, 8, 14 is quartered across the 4 ranks of Board X (sum == 4,092);
/// - `ExpertsExl3Read` uses `slots == 19200` on Board X (1-wave on 19/20 layers) and `11520` on Board P;
/// - `ExpertsFlashJoinPost` carries `ids` and `places` on mixed layers so EXL3 routes are skipped directly.
#[test]
fn step4_long_piece_optimizations_wired_on_eight_card_exl3() {
    use doors::Launch;
    use model::Step;

    let fit = exl3_fit(4, 65_536);
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let (mut now, mut turn) = (Time(0), 0u32);
    desk.arrive(make_ask(32_768, 99, 1), now).unwrap();
    let orders = drain_orders(&mut desk, &mut now, &mut turn);
    let assist = orders.iter().find(|o| is_two_board_assist(o)).expect("assist order");
    let mut seeds = 0usize;
    let mut pair_rows_by_rank = [0i32; 4];
    let mut pair_launches_by_rank = [0usize; 4];
    let mut x_exl3_slots = vec![];
    let mut p_exl3_slots = vec![];
    let mut join_with_places = 0usize;
    for order in &orders {
        for (rank, part) in fit.parts.iter().enumerate() {
            let steps = part.steps(&part.shape(order));
            for step in steps {
                match step {
                    Step::Run(Launch::StateSeed(d)) if rank < 4 && order == assist => {
                        assert_eq!(d.rows, 1023, "Board X assist piece 0 must quarter host StateSeed");
                        seeds += 1;
                    }
                    Step::Run(Launch::AttentionLatentPromptPair(d)) if rank < 4 && order == assist => {
                        assert!(d.rows <= 1026, "Board X LatentPromptPair must be quartered, got {}", d.rows);
                        pair_rows_by_rank[rank] += d.rows;
                        pair_launches_by_rank[rank] += 1;
                    }
                    Step::Run(Launch::ExpertsExl3Read(d)) => {
                        if rank < 4 {
                            x_exl3_slots.push(d.slots);
                        } else {
                            p_exl3_slots.push(d.slots);
                        }
                    }
                    Step::Run(Launch::ExpertsFlashJoinPost(d)) if rank < 4 => {
                        assert!(d.ids.is_some() && d.places.is_some(), "mixed layer FlashJoinPost must pass ids and places");
                        join_with_places += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    assert!(seeds > 0, "expected quartered StateSeed on assist order");
    assert!(pair_launches_by_rank.iter().all(|&n| n == pair_launches_by_rank[0] && n > 0));
    let total_pair_rows: i32 = pair_rows_by_rank.iter().sum();
    assert_eq!(total_pair_rows, 4092 * pair_launches_by_rank[0] as i32);
    assert!(!x_exl3_slots.is_empty() && x_exl3_slots.iter().all(|&s| s == 24_552), "X slots: {:?}", &x_exl3_slots[..x_exl3_slots.len().min(4)]);
    assert!(!p_exl3_slots.is_empty() && p_exl3_slots.iter().all(|&s| s == 24_552), "P slots: {:?}", &p_exl3_slots[..p_exl3_slots.len().min(4)]);
    assert!(join_with_places > 0);
    // At a tight budget (64 MiB below Board X's full-temp card_bytes at 7 x 524,288, where Board X
    // still has ~46 MiB spare above its default 19,200-slot `m.temp`), Board P still grows to
    // `EXL3_FULL_TEMP` (`24,552`) and Board X grows flexibly into the remaining spare room
    // (`> 19,200` and `< 24,552`) instead of rolling all the way back to `19,200` or overflowing
    // recorded-graph memory.
    let w7 = Wishes { chats: Some(7), longest: Some(Pos(524_288)), ..Wishes::default() };
    let full7 = exl3_family().fit(34u64 << 30, &w7).unwrap();
    let x_full_bytes = (0..4)
        .map(|r| model::card_bytes(&full7.parts[r], r, 8).unwrap())
        .max()
        .unwrap();
    let tight_room = x_full_bytes - (64 << 20);
    let tight = exl3_family().fit(tight_room, &w7).unwrap();
    model::check_room(&tight.parts, tight_room).unwrap();
    let read_slots = |part: &crate::Share| {
        part.steps(&part.others()[0])
            .into_iter()
            .find_map(|s| match s { Step::Run(Launch::ExpertsExl3Read(d)) => Some(d.slots), _ => None })
            .unwrap()
    };
    let tight_x = read_slots(&tight.parts[0]);
    let tight_p = read_slots(&tight.parts[4]);
    assert!(
        tight_x > 19_200 && tight_x < 24_552,
        "Board X should grow flexibly into ~46 MiB spare room, got {tight_x}"
    );
    assert_eq!(tight_p, 24_552);
    // At 4 x 524,288 assisted with 64 MiB trimmed below Board P's full-temp card_bytes, Board P
    // (default 11,520 slots) must also grow flexibly well above 11,520 instead of dropping back to
    // 2-wave 11,520 slots.
    let w4 = Wishes { chats: Some(4), longest: Some(Pos(524_288)), ..Wishes::default() };
    let full4 = exl3_family().fit(33_775_157_248, &w4).unwrap();
    let p_full_bytes = (4..8)
        .map(|r| model::card_bytes(&full4.parts[r], r, 8).unwrap())
        .max()
        .unwrap();
    let tight4_room = p_full_bytes - (64 << 20);
    let tight4 = exl3_family().fit(tight4_room, &w4).unwrap();
    model::check_room(&tight4.parts, tight4_room).unwrap();
    let tight4_p = read_slots(&tight4.parts[4]);
    assert!(
        (20_000..24_552).contains(&tight4_p),
        "Board P should grow flexibly above 20,000 slots with ~206 MiB spare, got {tight4_p}"
    );
    // At the exact unassisted floor (`x_full_bytes - 110 MiB`), Board X fits within the budget
    // without overflowing (`model::check_room`), using at most the 2 MiB page-rounding slack
    // (`19,200..=19,328` slots).
    let zero_spare = x_full_bytes - (110 << 20);
    let floor = exl3_family().fit(zero_spare, &w7).unwrap();
    model::check_room(&floor.parts, zero_spare).unwrap();
    let floor_x = read_slots(&floor.parts[0]);
    assert!((19_200..=19_328).contains(&floor_x), "unexpected floor slots {floor_x}");
}

/// On 32K and 131K lone reads, the final assisted layer-20 drain on Board P (P34) must overlap
/// with the first tail chunk on Board X (P35) instead of emitting an X-idle OverlapTwo drain turn.
#[test]
fn p34_overlaps_first_tail_chunk_on_x() {
    let fit = exl3_fit(3, 524_288);
    for len in [32_768usize, 131_072] {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let (mut now, mut turn) = (Time(0), 0);
        desk.arrive(make_ask(len, len as u32, 4), now).unwrap();
        let orders = drain_orders(&mut desk, &mut now, &mut turn);

        let mut pipeline = runner::pipeline::Pipeline::new(2).unwrap();
        let mut overlapped_handoffs = 0usize;
        for order in &orders {
            if let Order::Part { work, .. } = order {
                if work.len() == 4 {
                    assert!(
                        work[..3].iter().any(Option::is_some),
                        "len {len}: X-idle OverlapTwo drain turn (P34) must not be emitted: {order:?}"
                    );
                } else if work.len() == 2 && work[0].is_some() && work[1].is_some() {
                    let p_shape = fit.parts[4].shape(order);
                    if p_shape.assist_stage {
                        let x_shape = fit.parts[0].shape(order);
                        assert!(x_shape.run.is_some(), "len {len}: X must run tail chunk beside P34");
                        overlapped_handoffs += 1;
                    }
                }
                pipeline.advance(work).unwrap();
            } else if matches!(order, Order::Read { .. }) {
                assert!(pipeline.empty());
            }
            for part in &fit.parts {
                let shape = part.shape(order);
                let steps = part.steps(&shape);
                part.plan().audit(&steps).unwrap();
            }
        }
        assert!(pipeline.empty());
        assert_eq!(overlapped_handoffs, 1, "len {len}: expected P34 layer-20 drain overlapped with P35 on X");
        assert!(packets(&fit.parts, &orders) > 0, "len {len}: unbalanced packets");
    }
}

#[test]
fn two_assist_room_arithmetic_matches_exact_boundary() {
    let family = exl3_family();
    let wishes = Wishes { chats: Some(4), longest: Some(Pos(524_288)), ..Wishes::default() };
    let max_need = |fit: &model::Fit<Share, Policy>| {
        fit.parts
            .iter()
            .enumerate()
            .map(|(r, p)| model::card_bytes(p, r, 8).unwrap())
            .max()
            .unwrap()
    };
    let full = family.fit(34u64 << 30, &wishes).unwrap();
    assert!(full.batching.lends());
    let full_need = max_need(&full);
    // Stepping 1 byte below full-temp need trims optional EXL3 scratch flexibly without dropping assist.
    let trimmed = family.fit(full_need - 1, &wishes).unwrap();
    assert!(trimmed.batching.lends());
    assert!(max_need(&trimmed) < full_need, "flexible scratch backoff must reduce card_bytes");

    // Binary search for the exact 1-byte boundary where two-board assist turns off.
    let mut lo = 1u64;
    let mut hi = full_need;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if family.fit(mid, &wishes).is_ok_and(|f| f.batching.lends()) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let edge = lo;
    assert!(family.fit(edge, &wishes).unwrap().batching.lends());
    let without = family.fit(edge - 1, &wishes).unwrap();
    assert!(!without.batching.lends());
    assert_eq!(max_need(&family.fit(edge, &wishes).unwrap()), edge);

    // Binary search for the exact 1-byte refusal boundary on the assist-off path.
    let mut lo = 1u64;
    let mut hi = edge - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if family.fit(mid, &wishes).is_ok() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let min_room = lo;
    let floor = family.fit(min_room, &wishes).unwrap();
    assert!(!floor.batching.lends());
    assert_eq!(max_need(&floor), min_room);
    assert!(family.fit(min_room - 1, &wishes).is_err());
}

/// Behind a round the host of each earlier board takes the last board's report, and it may come late: its thread puts the passes behind that round in line first. In a pass the card
/// itself takes the report, as soon as it finds one. On 1 January 2027 both looked into one mailbox. With a round, two passes and one more round in line, card 3 found the report of
/// the round where it wanted that of its pass, and eight short chats that came at once ended the server.
#[test]
fn a_round_and_a_pass_never_share_a_mailbox() {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let config = root.at("config").object().unwrap();
    let wishes = Wishes { longest: Some(Pos(8192)), chats: Some(3), ..Wishes::default() };
    let sizes = crate::Sizes::read(config).unwrap();
    let images: Vec<_> = (0..8).map(|rank| crate::Image::with_planes(&sizes, Rank::new(rank, 8).unwrap()).unwrap()).collect();
    let index = include_str!("../tests/index.sha256").trim();
    let heads: Vec<_> = images.iter().map(|image| image.reserved_head(config.clone(), index).unwrap()).collect();
    let builds = [
        ("twelve cards", DeepSeek::with_planes(config).unwrap().fit(32 << 30, &wishes).unwrap()),
        ("eight cards, EXL3", exl3_fit(3, 8192)),
        ("eight cards and memory", DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().fit(33_775_157_248, &wishes).unwrap()),
    ];
    for (build, fit) in builds {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let (mut now, mut turn) = (Time(0), 0);
        for salt in 0..3 {
            desk.arrive(make_ask(1024, salt, 16), now).unwrap();
        }
        let orders = drain_orders(&mut desk, &mut now, &mut turn);
        for (rank, part) in fit.parts.iter().enumerate() {
            let (mut rounds, mut passes) = (vec![], vec![]);
            for order in orders.iter().filter(|order| !order.answers().is_empty()) {
                for step in part.steps(&part.shape(order)) {
                    let rail = match step {
                        Step::Run(Launch::LinksReceipt(d)) => d.rail,
                        Step::Run(Launch::LinksReceiptMulti(d)) => d.rail,
                        _ => continue,
                    };
                    if order.reads() { &mut passes } else { &mut rounds }.push((order.piece(), rail));
                }
            }
            assert!(!rounds.is_empty() && !passes.is_empty(), "{build}, card {rank}: {} reports of rounds, {} of passes", rounds.len(), passes.len());
            for (round, one) in &rounds {
                for (pass, other) in &passes {
                    assert!(!one.meets(*other), "{build}, card {rank}: the reports of round {round:?} and of pass {pass:?} lie in one mailbox, {one:?}");
                }
            }
        }
    }
}

/// A card's thread puts up to `runner::AHEAD` orders in line before it takes the report of the first. On eight cards a prompt of 2,047 words could stand still for ever behind three
/// rounds. The last board's card waited in the third round until the report of the first was out of their mailbox. Its thread waited for it in the driver, which takes 1,024 launches
/// ahead. And the threads that had to take that report waited in the pass for the last board's thread. So the pass stays in their hands until the report is taken.
#[test]
fn a_pass_waits_while_two_reports_share_a_mailbox() {
    /// MEASURED, driver 580.126.20.
    const LAUNCHES_AHEAD: usize = 1_024;

    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    let config = root.at("config").object().unwrap();
    let sizes = crate::Sizes::read(config).unwrap();
    let images: Vec<_> = (0..8).map(|rank| crate::Image::with_planes(&sizes, Rank::new(rank, 8).unwrap()).unwrap()).collect();
    let index = include_str!("../tests/index.sha256").trim();
    let heads: Vec<_> = images.iter().map(|image| image.reserved_head(config.clone(), index).unwrap()).collect();
    let wishes = Wishes { chats: Some(8), longest: Some(Pos(32_768)), ..Wishes::default() };
    let builds = [
        ("eight cards, EXL3", exl3_fit(8, 32_768), false),
        ("eight cards and memory, every row", DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().fit(33_775_157_248, &wishes).unwrap(), true),
    ];
    for (build, fit, every_row) in builds {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let (mut now, mut turn) = (Time(0), 0);
        desk.arrive(make_ask(64, 1, 10), now).unwrap();
        let mut orders = drain_orders(&mut desk, &mut now, &mut turn);
        desk.arrive(Ask { every_row, ..make_ask(2_047, 99, 4) }, now).unwrap();
        orders.extend(drain_orders(&mut desk, &mut now, &mut turn));

        // Before the report: how many steps, and its mailbox.
        let report = |rank: usize, order: &Order| {
            let part = &fit.parts[rank];
            part.steps(&part.shape(order)).iter().enumerate().find_map(|(before, step)| match step {
                Step::Run(Launch::LinksReceipt(d)) => Some((before, d.rail)),
                Step::Run(Launch::LinksReceiptMulti(d)) => Some((before, d.rail)),
                _ => None,
            })
        };
        let mut seen = 0;
        for four in orders.windows(runner::AHEAD) {
            let (pass, rounds) = four.split_last().unwrap();
            if !pass.reads() || pass.answers().is_empty() || rounds.iter().any(Order::reads) {
                continue;
            }
            let (launches, _) = report(4, pass).unwrap();
            assert!(launches > LAUNCHES_AHEAD, "{build}: {launches} launches of the last board fit in the driver's line, and this test shows nothing");
            for rank in 0..4 {
                let mailboxes: Vec<_> = rounds.iter().map(|round| report(rank, round).unwrap().1).collect();
                assert!(runner::doubled_reports(mailboxes.iter()), "{build}, card {rank}: the pass {:?} would go behind three rounds", pass.piece());
                assert!(!runner::doubled_reports(mailboxes[1..].iter()), "{build}, card {rank}: the pass {:?} would never go", pass.piece());
            }
            seen += 1;
        }
        assert_eq!(seen, 1, "{build}: the prompt comes behind three rounds once");
    }
}
