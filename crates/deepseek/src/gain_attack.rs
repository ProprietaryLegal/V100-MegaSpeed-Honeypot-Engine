// SPDX-License-Identifier: Apache-2.0
//! Adversarial checks for join-gains:
//! 1. Multi-process randomized order hunts on 8-card EXL3 and 12-card 14/29/40 (pictures, kept chats,
//!    mid-turn arrivals, writers, departures at every piece, border lengths, wire/bank/lent-cache/overwrite checks).
//! 2. Full memory matrix (`model::check_room` + `audit_of`) for 1..=8 chats and 32K..=1M words.
//! 3. Old packs (14/28/40 and 14/29/40), mixed ranks refusal, and `deepseek-recut` of a recut pack.

use crate::sight::tests::picture;
use crate::strangers::{KNOWN, Who, Writer, answer, touches_on};
use crate::{DeepSeek, Policy, Share};
use desk::{Ask, ChatNo, Command, Desk, Draw, Model, More, Order, Overlap, OverlapTwo, Pos, Question, Rows, Time, Word};
use doors::{Launch, On, Spot, Use};
use model::{Family, Fit, Part, Step, Wishes};
use pack::{
    Rank,
    deepseek::{BALANCED_YP, DEFAULT_YP, LayerExl3, Sizes, Stage},
};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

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

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn config_obj() -> json::Object {
    let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
    root.at("config").object().unwrap().clone()
}

fn exl3_family(pictures: bool) -> DeepSeek {
    let cfg = config_obj();
    let fam = DeepSeek::with_exl3(&cfg, |rank: Rank| {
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
    if pictures { fam.planning_pictures() } else { fam }
}

fn twelve_family(yp: usize, pictures: bool) -> DeepSeek {
    let cfg = config_obj();
    let fam = DeepSeek::with_planes_cut(&cfg, yp).unwrap();
    if pictures { fam.planning_pictures() } else { fam }
}

type WirePacket = (u64, i32, u64);

#[derive(Clone, Copy, Debug, PartialEq)]
enum WireHand {
    Put { to: usize, packet: WirePacket },
    Take { from: usize, packet: WirePacket },
    Meet,
}

const TOWER_CHAT: u32 = 1 << 20;

fn board_chat(order: &Order, board: usize, boards: usize) -> Option<(u32, u32)> {
    match order {
        Order::See { picture, .. } => (board == 0).then_some((TOWER_CHAT, picture.picture.cells() as u32)),
        Order::Write { rounds, .. } => Some((rounds[0].chat.0 as u32, rounds[0].rows.0)),
        Order::Read { chunks, .. } => Some((chunks[0].chat().0 as u32, chunks[0].rows().0)),
        Order::Guess { chat, .. } => (board + 1 == boards).then_some((chat.0 as u32, 5)),
        Order::Part { work, .. } if work.len() == 5 => {
            let mut chats = work[..3]
                .iter()
                .filter(|_| board != 1)
                .chain([&work[board + 2]])
                .flatten()
                .filter(|w| w.first < w.end)
                .map(|w| (w.chunk.chat.0 as u32, w.chunk.rows.0));
            let one = chats.next();
            assert!(chats.all(|other| Some(other) == one), "two chats on board {board} in 5-part order");
            one
        }
        Order::Part { work, .. } if work.len() == 4 => {
            let mut chats = work[..3]
                .iter()
                .chain(if board == 1 { Some(&work[3]) } else { None })
                .flatten()
                .filter(|w| w.first < w.end)
                .map(|w| (w.chunk.chat.0 as u32, w.chunk.rows.0));
            let one = chats.next();
            assert!(chats.all(|other| Some(other) == one), "two chats on board {board} in 4-part order");
            one
        }
        Order::Part { work, .. } => work[board].as_ref().map(|w| (w.chunk.chat.0 as u32, w.chunk.rows.0)),
    }
}

fn touches_strict(part: &Share, step: &Step) -> (&'static str, Vec<(Use, &'static str, Spot)>) {
    let (door, mut all) = touches_on(part, step);
    if let Step::Run(Launch::ExpertsBankChoose(d)) = step {
        let from = d.first as u64 * 24;
        let len = (d.routed - d.first).max(0) as u64 * 24;
        for (_, field, spot) in &mut all {
            if *field == "ids" {
                *spot = spot.part(from, len);
            }
        }
    }
    // Also set exact direction on LinksStage / LinksStageEight blocks & chosen so reads/writes are checked cleanly.
    if let Some((rows, rank, send)) = match step {
        Step::Run(Launch::LinksStage(d)) => Some((d.rows, d.rank, d.send)),
        Step::Run(Launch::LinksStageEight(d)) => Some((d.rows, d.rank, d.send)),
        _ => None,
    } {
        for (how, field, spot) in &mut all {
            if matches!(*field, "blocks" | "chosen") {
                let stride = rows as u64 * if *field == "blocks" { 2048 } else { 512 };
                (*how, *spot) = match send {
                    1 => (Use::In, spot.part(rank as u64 * stride, stride)),
                    0 => (Use::Out, spot.part(0, 4 * stride)),
                    _ => panic!("invalid stage direction"),
                };
            }
        }
    }
    (door, all)
}

fn abreast(lists: Vec<Vec<Step>>) -> Vec<Vec<Option<Step>>> {
    let meets = |step: &Step| matches!(step, Step::Run(Launch::AttentionLatentPromptMeet(_)));
    let mut parts: Vec<Vec<Vec<Step>>> = lists.iter().map(|list| list.split_inclusive(meets).map(<[Step]>::to_vec).collect()).collect();
    let count = parts[0].iter().filter(|part| part.last().is_some_and(meets)).count();
    assert!(parts.iter().all(|one| one.iter().filter(|part| part.last().is_some_and(meets)).count() == count), "ranks of a board meet a different number of times");
    let sections = parts.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = vec![vec![]; lists.len()];
    for k in 0..sections {
        let longest = parts.iter().map(|one| one.get(k).map_or(0, Vec::len)).max().unwrap();
        for (to, one) in out.iter_mut().zip(&mut parts) {
            let mut section: Vec<Option<Step>> = one.get_mut(k).map_or_else(Vec::new, |part| std::mem::take(part).into_iter().map(Some).collect());
            let meeting = if section.last().and_then(Option::as_ref).is_some_and(meets) { section.pop() } else { None };
            section.resize(longest - usize::from(meeting.is_some()), None);
            to.extend(section.into_iter().chain(meeting));
        }
    }
    out
}

/// Stateful online verifier for a real stream of orders on an 8-card EXL3 or 12-card 14/29/40 team.
struct Verifier<'a> {
    parts: &'a [Share],
    stages: usize,
    pipeline: Option<runner::pipeline::Pipeline>,
    step_cache: HashMap<(usize, crate::Shape), Vec<Step>>,
    wire_cache: HashMap<(usize, crate::Shape), VecDeque<WireHand>>,
    offers: BTreeMap<(usize, usize, bool), VecDeque<WirePacket>>,
    full_rails: BTreeSet<(usize, u64)>,
    cards: BTreeMap<(usize, bool), Who>,
    // Track which chat owns P's borrowed assist rings & caches, how many bytes that chat has
    // written into each P assist cache spot, and active assist banks.
    p_lent_owner: Option<u32>,
    p_lent_active: bool,
    p_lent_written: BTreeMap<Spot, u64>,
    assist_bank_owner: [Option<(u32, u64)>; 3],
    // Stats
    total_orders: usize,
    assist_orders: usize,
    see_orders: usize,
    write_orders: usize,
    multi_write_orders: usize,
    chosen_stages: usize,
    packets: usize,
    kept_starts: usize,
}

impl<'a> Verifier<'a> {
    fn new(parts: &'a [Share]) -> Self {
        let stages = parts.len() / 4;
        Self {
            parts,
            stages,
            pipeline: (stages >= 2).then(|| runner::pipeline::Pipeline::new(stages).unwrap()),
            step_cache: HashMap::new(),
            wire_cache: HashMap::new(),
            offers: BTreeMap::new(),
            full_rails: BTreeSet::new(),
            cards: BTreeMap::new(),
            p_lent_owner: None,
            p_lent_active: false,
            p_lent_written: BTreeMap::new(),
            assist_bank_owner: [None; 3],
            total_orders: 0,
            assist_orders: 0,
            see_orders: 0,
            write_orders: 0,
            multi_write_orders: 0,
            chosen_stages: 0,
            packets: 0,
            kept_starts: 0,
        }
    }

    fn steps_for(&mut self, rank: usize, order: &Order) -> Vec<Step> {
        let shape = self.parts[rank].shape(order);
        if let Some(cached) = self.step_cache.get(&(rank, shape.clone())) {
            return cached.clone();
        }
        let steps = self.parts[rank].steps(&shape);
        self.parts[rank]
            .plan()
            .audit(&steps)
            .unwrap_or_else(|e| panic!("rank {rank} audit failed on piece {} ({shape:?}): {e}", order.piece().0));
        self.step_cache.insert((rank, shape), steps.clone());
        steps
    }

    fn check_order(&mut self, order: &Order, live_chats: &BTreeSet<ChatNo>, seed: u64) {
        self.total_orders += 1;
        // 1. Pipeline invariant.
        match order {
            Order::Part { work, .. } => {
                if let Some(pipeline) = &mut self.pipeline {
                    pipeline
                        .advance(work)
                        .unwrap_or_else(|e| panic!("seed {seed} piece {}: pipeline failed: {e}\norder: {order:?}", order.piece().0));
                }
                if work.len() == 4 || work.len() == 5 {
                    self.assist_orders += 1;
                }
                for w in work.iter().flatten() {
                    if matches!(w.chunk.start, Some(desk::Start::Slot { .. })) && w.first == 0 {
                        self.kept_starts += 1;
                    }
                }
            }
            Order::Read { chunks, .. } => {
                assert!(
                    self.pipeline.as_ref().is_none_or(runner::pipeline::Pipeline::empty),
                    "seed {seed} piece {}: Order::Read while pipeline non-empty",
                    order.piece().0
                );
                for c in chunks {
                    if let desk::Chunk::Read(p) = c && matches!(p.start, Some(desk::Start::Slot { .. })) {
                        self.kept_starts += 1;
                    }
                }
            }
            Order::See { .. } => self.see_orders += 1,
            Order::Write { rounds, .. } => {
                self.write_orders += 1;
                if rounds.len() >= 2 {
                    self.multi_write_orders += 1;
                }
            }
            Order::Guess { .. } => (),
        }

        // 2. Track assist bank ownership and P's lent prefix cache ownership.
        if let Some(step) = OverlapTwo::of(order) {
            if step.opens() {
                let c = step.0[0].as_ref().unwrap().chunk.chat.0 as u32;
                assert!(
                    !self.p_lent_active || self.p_lent_owner == Some(c),
                    "seed {seed} piece {}: open_prefix for chat {c} while P lent caches active for {:?}",
                    order.piece().0,
                    self.p_lent_owner
                );
                self.p_lent_owner = Some(c);
                self.p_lent_active = true;
                self.p_lent_written.clear();
            }
            for (p, piece) in step.turns() {
                let bank = p.no.0 as usize % 3;
                let tag = (p.chat.0 as u32, p.no.0);
                if piece == 0 {
                    assert!(
                        self.assist_bank_owner[bank].is_none(),
                        "seed {seed} piece {}: bank {bank} reused by {tag:?} before {:?} finished",
                        order.piece().0,
                        self.assist_bank_owner[bank]
                    );
                    self.assist_bank_owner[bank] = Some(tag);
                } else {
                    assert_eq!(
                        self.assist_bank_owner[bank],
                        Some(tag),
                        "seed {seed} piece {}: bank {bank} piece {piece} for {tag:?}, owned by {:?}",
                        order.piece().0,
                        self.assist_bank_owner[bank]
                    );
                }
                if piece + 1 == OverlapTwo::PIECES {
                    self.assist_bank_owner[bank] = None;
                }
            }
            for (p, _) in step.replies() {
                assert_eq!(
                    self.p_lent_owner,
                    Some(p.chat.0 as u32),
                    "seed {seed} piece {}: P answered chat {} but lent prefix belongs to {:?}",
                    order.piece().0,
                    p.chat.0,
                    self.p_lent_owner
                );
            }
            if self.assist_bank_owner.iter().all(Option::is_none) {
                self.p_lent_active = false;
            }
        }
        if let Some(step) = Overlap::of(order) {
            if step.opens() {
                let c = step.0[0].as_ref().unwrap().chunk.chat.0 as u32;
                assert!(
                    !self.p_lent_active || self.p_lent_owner == Some(c),
                    "seed {seed} piece {}: 12-card open_prefix for chat {c} while P lent caches active for {:?}",
                    order.piece().0,
                    self.p_lent_owner
                );
                self.p_lent_owner = Some(c);
                self.p_lent_active = true;
                self.p_lent_written.clear();
            }
            for (p, piece) in step.turns() {
                let bank = p.no.0 as usize % 3;
                let tag = (p.chat.0 as u32, p.no.0);
                if piece == 0 {
                    assert!(
                        self.assist_bank_owner[bank].is_none(),
                        "seed {seed} piece {}: bank {bank} reused by {tag:?} before {:?} finished",
                        order.piece().0,
                        self.assist_bank_owner[bank]
                    );
                    self.assist_bank_owner[bank] = Some(tag);
                } else {
                    assert_eq!(
                        self.assist_bank_owner[bank],
                        Some(tag),
                        "seed {seed} piece {}: bank {bank} piece {piece} for {tag:?}, owned by {:?}",
                        order.piece().0,
                        self.assist_bank_owner[bank]
                    );
                }
                if piece + 1 == Overlap::PIECES {
                    self.assist_bank_owner[bank] = None;
                }
            }
            for (p, _) in step.replies() {
                assert_eq!(
                    self.p_lent_owner,
                    Some(p.chat.0 as u32),
                    "seed {seed} piece {}: P answered chat {} but lent prefix belongs to {:?}",
                    order.piece().0,
                    p.chat.0,
                    self.p_lent_owner
                );
            }
            if self.assist_bank_owner.iter().all(Option::is_none) {
                self.p_lent_active = false;
            }
        }

        // 3. Wire/FIFO/rail/shuttle/receipt check across all ranks.
        if !matches!(order, Order::Guess { .. }) {
            let writing = matches!(order, Order::Write { .. });
            let n_ranks = self.parts.len();
            let mut todo: Vec<VecDeque<WireHand>> = Vec::with_capacity(n_ranks);
            for rank in 0..n_ranks {
                let shape = self.parts[rank].shape(order);
                let plan = if let Some(cached) = self.wire_cache.get(&(rank, shape.clone())) {
                    cached.clone()
                } else {
                    let steps = self.steps_for(rank, order);
                    let mut met = false;
                    let q: VecDeque<WireHand> = steps
                        .iter()
                        .filter_map(|step| {
                            let hand = |send: bool, peer: i32, packet| {
                                if send {
                                    WireHand::Put { to: peer as usize, packet }
                                } else {
                                    WireHand::Take { from: peer as usize, packet }
                                }
                            };
                            match step {
                                Step::Run(Launch::LinksShuttle(d)) => {
                                    let (a, b) = if d.send { (rank, d.peer as usize) } else { (d.peer as usize, rank) };
                                    assert!(
                                        units::may_send(n_ranks, units::Wire::Shuttle, a, b),
                                        "seed {seed} piece {}: invalid shuttle wire {a} -> {b} on {n_ranks} cards",
                                        order.piece().0
                                    );
                                    Some(hand(d.send, d.peer, (d.rail.at, d.tag, u64::from(d.length as u32))))
                                }
                                Step::Run(Launch::LinksStage(d)) => {
                                    let (a, b) = if d.send == 1 { (rank, d.peer as usize) } else { (d.peer as usize, rank) };
                                    assert!(
                                        units::may_send(n_ranks, units::Wire::Stage, a, b),
                                        "seed {seed} piece {}: invalid stage wire {a} -> {b} on {n_ranks} cards",
                                        order.piece().0
                                    );
                                    if d.chosen.is_some() {
                                        self.chosen_stages += 1;
                                    }
                                    let width = 20484 * u64::from(d.wide.is_some())
                                        + 89 * u64::from(d.mirror.is_some())
                                        + 2048 * u64::from(d.blocks.is_some())
                                        + 512 * u64::from(d.chosen.is_some());
                                    Some(hand(d.send == 1, d.peer, (d.rail.at, -1, d.rows as u64 * width)))
                                }
                                Step::Run(Launch::LinksStageEight(d)) => {
                                    let (a, b) = if d.send == 1 { (rank, d.peer as usize) } else { (d.peer as usize, rank) };
                                    assert!(
                                        units::may_send(n_ranks, units::Wire::Stage, a, b),
                                        "seed {seed} piece {}: invalid stage_eight wire {a} -> {b} on {n_ranks} cards",
                                        order.piece().0
                                    );
                                    if d.chosen.is_some() {
                                        self.chosen_stages += 1;
                                    }
                                    let width = 20484
                                        + 89 * u64::from(d.mirror0.is_some())
                                        + 2048 * u64::from(d.blocks.is_some())
                                        + 512 * u64::from(d.chosen.is_some());
                                    Some(hand(d.send == 1, d.peer, (d.rail.at, -1, d.rows as u64 * width)))
                                }
                                Step::Run(Launch::LinksReceipt(_) | Launch::LinksReceiptMulti(_))
                                    if !std::mem::replace(&mut met, true) =>
                                {
                                    Some(WireHand::Meet)
                                }
                                _ => None,
                            }
                        })
                        .collect();
                    self.wire_cache.insert((rank, shape), q.clone());
                    q
                };
                todo.push(plan);
            }
            let mut met = vec![false; n_ranks];
            loop {
                let mut moved = false;
                for me in 0..n_ranks {
                    while let Some(&hand) = todo[me].front() {
                        match hand {
                            WireHand::Put { to, packet } => {
                                if !self.full_rails.insert((me, packet.0)) {
                                    break;
                                }
                                self.offers.entry((me, to, writing)).or_default().push_back(packet);
                                self.packets += 1;
                            }
                            WireHand::Take { from, packet } => {
                                let Some(offer) = self.offers.get_mut(&(from, me, writing)).and_then(VecDeque::pop_front) else {
                                    break;
                                };
                                assert_eq!(
                                    offer, packet,
                                    "seed {seed} piece {}: card {me} took from {from} wrong packet",
                                    order.piece().0
                                );
                                assert!(self.full_rails.remove(&(from, packet.0)));
                            }
                            WireHand::Meet => {
                                moved |= !std::mem::replace(&mut met[me], true);
                                if !met.iter().all(|&here| here) {
                                    break;
                                }
                            }
                        }
                        todo[me].pop_front();
                        moved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
            let stuck: Vec<_> = todo.iter().enumerate().filter_map(|(me, left)| left.front().map(|h| (me, h))).collect();
            assert!(
                stuck.is_empty(),
                "seed {seed} piece {} deadlocked on wire: {stuck:?}\norder: {order:?}",
                order.piece().0
            );
            let receipt = n_ranks > 4 && !order.answers().is_empty();
            assert!(
                met.iter().all(|&m| m == receipt),
                "seed {seed} piece {}: receipt mismatch (want {receipt}, got {met:?})",
                order.piece().0
            );
            if writing {
                assert!(
                    self.offers.iter().all(|(&(_, _, writer), q)| !writer || q.is_empty()),
                    "seed {seed} piece {}: leftover write packets",
                    order.piece().0
                );
            }
            if matches!(order, Order::Read { .. }) {
                assert!(
                    self.full_rails.is_empty(),
                    "seed {seed} piece {}: Read while rails still occupied: {:?}",
                    order.piece().0,
                    self.full_rails
                );
            }
        }

        // Track P's shared assist cache spots (layers 2, 8, 14) so reads past what the current
        // assist chat has written so far are distinguished from overwrites inside its active prefix.
        let p_assist_caches: Vec<Spot> = if self.parts.last().is_some_and(|p| p.m.assist.is_some()) {
            let p = self.parts.last().unwrap();
            [2usize, 8, 14].into_iter().filter_map(|i| p.m.slots[0].cache.get(&i).copied()).collect()
        } else {
            vec![]
        };

        // 4. Byte-level memory overwrite check across all 4 ranks of each board, synchronized at board meetings.
        for board in 0..self.stages {
            let Some((chat, rows)) = board_chat(order, board, self.stages) else { continue };
            let ranks = 4 * board..4 * board + 4;
            if let Order::Write { rounds, .. } = order && rounds.len() >= 2 {
                for rank in ranks.clone() {
                    for (c, r) in rounds.iter().enumerate() {
                        let head = self.parts[rank].m.chat_head(c);
                        self.cards.entry((rank, true)).or_default().write(
                            head.at,
                            head.end(),
                            Writer { chat: r.chat.0 as u32, piece: order.piece().0, door: "letter", field: "head", rows: r.rows.0 },
                        );
                    }
                }
            } else if let Order::Write { rounds, .. } = order && rounds.len() == 1 && rounds[0].rows.0 > 6 {
                for rank in ranks.clone() {
                    for (c, rc) in [(0usize, rows), (1, 6), (2, rows - 6)] {
                        let head = self.parts[rank].m.chat_head(c);
                        self.cards.entry((rank, true)).or_default().write(
                            head.at,
                            head.end(),
                            Writer { chat, piece: order.piece().0, door: "letter", field: "head", rows: rc },
                        );
                    }
                }
            } else {
                for rank in ranks.clone() {
                    let head = self.parts[rank].m.head;
                    self.cards.entry((rank, true)).or_default().write(
                        head.at,
                        head.end(),
                        Writer { chat, piece: order.piece().0, door: "letter", field: "head", rows },
                    );
                }
            }
            let steps = abreast(ranks.clone().map(|r| self.steps_for(r, order)).collect());
            let handoff = if board == 0
                && let Order::Part { work, .. } = order
                && let [_, Some(w1)] = &work[..]
            {
                let older = (w1.chunk.chat.0 as u32, w1.chunk.rows.0);
                let turn0 = crate::read::sweep::Turn::of(&self.parts[4 * board].m, order);
                let send_only = match turn0 {
                    crate::read::sweep::Turn::Send(g) => Some((g, 0usize)),
                    crate::read::sweep::Turn::First { send: Some(g), .. } => Some((g, 1usize)),
                    _ => None,
                };
                send_only.map(|(g, trim)| {
                    let mut tmp = vec![];
                    crate::read::sweep::Turn::Send(g).steps(&self.parts[4 * board], crate::read::Traffic::Cards, &mut tmp);
                    (older, tmp.len() - trim)
                })
            } else {
                None
            };
            for n in 0..steps[0].len() {
                let (step_chat, step_rows_base) = match handoff {
                    Some((older, send_steps)) if n < send_steps => older,
                    _ => (chat, rows),
                };
                let now: Vec<_> = ranks
                    .clone()
                    .zip(&steps)
                    .filter_map(|(rank, s)| s[n].as_ref().map(|step| (rank, touches_strict(&self.parts[rank], step))))
                    .collect();
                let place = |rank: usize, s: &Spot| match s.on {
                    On::Here => (rank, true),
                    On::Peer(p) => (p as usize, true),
                    On::Host => (rank, false),
                };
                let owner_of = |rank: usize, s: &Spot| -> u32 {
                    if let Order::Write { rounds, .. } = order && rounds.len() >= 2 {
                        let m = &self.parts[rank].m;
                        for (c, r) in rounds.iter().enumerate() {
                            let head = m.chat_head(c);
                            if s.on == head.on && s.at >= head.at && s.end() <= head.end() {
                                return r.chat.0 as u32;
                            }
                            let slot = &m.slots[r.slot.0 as usize];
                            let in_slot = slot
                                .rings
                                .values()
                                .chain(slot.cache.values())
                                .chain(slot.tails.values())
                                .chain([&slot.history, &slot.saved])
                                .any(|spot| s.on == spot.on && s.at >= spot.at && s.end() <= spot.end());
                            if in_slot {
                                return r.chat.0 as u32;
                            }
                        }
                    }
                    step_chat
                };
                for (rank, (door, all)) in &now {
                    for (how, field, s) in all {
                        let takes = matches!(how, Use::In) || matches!(how, Use::InOut) && *field == "wide";
                        if takes && s.bytes > 0 && step_chat != TOWER_CHAT && let Some(who) = self.cards.get(&place(*rank, s)) {
                            let owner = owner_of(*rank, s);
                            let shared_pool = (*field == "places" || *field == "history")
                                && door.starts_with("experts_")
                                || (door.starts_with("experts_")
                                    && *field == "cache"
                                    && self.parts[*rank].m.pool.is_some())
                                || self.parts[*rank].m.caches.values().any(|c| {
                                    let d = c.directory();
                                    s.on == d.on && s.at >= d.at && s.end() <= d.end()
                                });
                            if shared_pool {
                                continue;
                            }
                            // For per-chat LatentMixed / LatentSeekMixed inside a multi-chat write, find that chat's exact row count from the slice offset.
                            let step_rows = if let Order::Write { rounds, .. } = order
                                && rounds.len() >= 2
                                && (*field == "chosen" || *field == "blocks")
                            {
                                let base = if *field == "chosen" {
                                    self.parts[*rank].m.write.chosen
                                } else {
                                    self.parts[*rank].m.write.blocks
                                };
                                let stride = if *field == "chosen" { 2048u64 } else { 8192u64 };
                                let mut off = 0u64;
                                let mut found = step_rows_base;
                                for r in rounds {
                                    if s.on == base.on && s.at == base.at + off * stride {
                                        found = r.rows.0;
                                        break;
                                    }
                                    off += u64::from(r.rows.0);
                                }
                                found
                            } else {
                                step_rows_base
                            };
                            for (a, e, w) in who.read(s.at, s.end()) {
                                if w.chat != owner && w.piece != order.piece().0 {
                                    let takes_name = format!("{door}.{field}");
                                    let wrote_name = format!("{}.{}", w.door, w.field);
                                    let vision_gallery = takes_name == "vision_flash_over.kept"
                                        && (wrote_name.starts_with("vision_flash_rows.out")
                                            || wrote_name.starts_with("vision_flash_frame.output"));
                                    let benign = KNOWN.contains(&(takes_name.as_str(), wrote_name.as_str()))
                                        || (takes_name.as_str() == "attention_latent_seek_mixed.blocks"
                                            && matches!(wrote_name.as_str(), "attention_latent_short.blocks" | "copy.to" | "links_stage.blocks" | "links_stage_eight.blocks")
                                            && a - s.at >= u64::from(step_rows) * 2048 * 4)
                                        || (takes_name.as_str() == "attention_latent_mixed.chosen"
                                            && a - s.at >= u64::from(step_rows) * 512 * 4)
                                        || (matches!(
                                            takes_name.as_str(),
                                            "draft_spark_context.tap0" | "draft_spark_context.tap1" | "draft_spark_context.tap2"
                                        ) && s.bytes >= 128 * 5120 * 2
                                            && e - s.at <= s.bytes - 128 * 5120 * 2)
                                        || vision_gallery;
                                    // If the writer was a DIFFERENT chat that is STILL LIVE, or if this is NOT a
                                    // static full-slot ring/tail/cache reuse (or kept-chat prefix inheritance) from
                                    // a DEAD chat, fail immediately!
                                    let writer_still_live = live_chats.contains(&ChatNo(u64::from(w.chat)));
                                    let is_slot_field = |name: &str, base: &str| {
                                        name.ends_with(base)
                                            || ['0', '1', '2', '3']
                                                .iter()
                                                .any(|d| name.strip_suffix(*d).is_some_and(|p| p.ends_with(base)))
                                    };
                                    let dead_slot_history = !writer_still_live
                                        && ((is_slot_field(&takes_name, ".ring")
                                            && (is_slot_field(&wrote_name, ".ring")
                                                || wrote_name == "copy.to"
                                                || wrote_name == "links_shuttle.output"))
                                            || (takes_name == "links_shuttle.input"
                                                && (is_slot_field(&wrote_name, ".ring")
                                                    || is_slot_field(&wrote_name, ".cache")
                                                    || wrote_name == "copy.to"))
                                            || ((takes_name == "attention_latent_reset.tails"
                                                || takes_name == "attention_latent_compress_pair.tails"
                                                || takes_name.starts_with("attention_eight_compress_pair.tails"))
                                                && (wrote_name == "attention_latent_append.tails"
                                                    || wrote_name == "attention_latent_compress_pair.tails"
                                                    || wrote_name.starts_with("attention_eight_compress_pair.tails")))
                                            || ((matches!(
                                                takes_name.as_str(),
                                                "attention_latent_prompt_expand.cache"
                                                    | "attention_latent_prompt_hot.cache"
                                                    | "attention_latent_seek_mixed.cache"
                                                    | "attention_latent_seek.cache"
                                            ) || takes_name.starts_with("attention_eight_seek_mixed.cache")
                                                || takes_name.starts_with("attention_eight_mixed.cache")
                                                || takes_name.starts_with("draft_spark_attend_many.cache"))
                                                && (wrote_name == "copy.to"
                                                    || is_slot_field(&wrote_name, ".cache")
                                                    || is_slot_field(&wrote_name, ".ring")
                                                    || wrote_name == "links_stage.mirror"
                                                    || wrote_name == "links_stage_eight.mirror0"
                                                    || wrote_name == "links_stage_eight.mirror1"
                                                    || wrote_name == "links_stage_eight.mirror2"
                                                    || wrote_name == "links_stage_eight.mirror3"
                                                    || wrote_name == "links_shuttle.output"))
                                            || (takes_name == "copy.from"
                                                && (is_slot_field(&wrote_name, ".ring")
                                                    || is_slot_field(&wrote_name, ".tails")
                                                    || is_slot_field(&wrote_name, ".cache")
                                                    || wrote_name == "copy.to"
                                                    || wrote_name == "links_shuttle.output")));
                                    let p_mirror_unused_tail = board + 1 == self.stages
                                        && p_assist_caches.contains(s)
                                        && matches!(
                                            takes_name.as_str(),
                                            "attention_latent_prompt_expand.cache" | "attention_latent_prompt_hot.cache"
                                        )
                                        && matches!(wrote_name.as_str(), "copy.to" | "links_shuttle.output")
                                        && a - s.at >= self.p_lent_written.get(s).copied().unwrap_or(0);
                                    if !benign && !dead_slot_history && !p_mirror_unused_tail {
                                        panic!(
                                            "seed {seed} piece {} board {board} rank {rank} step {n}: \
                                             chat {owner} ({rows}r) read {takes_name} bytes {}..{} of {} at {:?} {} \
                                             overwritten by {} chat {} (piece {}, {}r) {wrote_name}",
                                            order.piece().0,
                                            a - s.at,
                                            e - s.at,
                                            s.bytes,
                                            s.on,
                                            s.at,
                                            if writer_still_live { "LIVE" } else { "dead" },
                                            w.chat,
                                            w.piece,
                                            w.rows
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                for (rank, (door, all)) in now {
                    for (how, field, s) in all {
                        if !matches!(how, Use::In)
                            && s.bytes > 0
                            && !(matches!(door, "links_stage" | "links_stage_eight") && field.starts_with("box"))
                        {
                            if board + 1 == self.stages && rank == 4 * board && matches!((door, field), ("copy", "to") | ("links_shuttle", "output")) {
                                for &cache in &p_assist_caches {
                                    if s.on == cache.on && s.at >= cache.at && s.end() <= cache.end() {
                                        let rel_end = s.end() - cache.at;
                                        self.p_lent_written.entry(cache).and_modify(|e| *e = (*e).max(rel_end)).or_insert(rel_end);
                                    }
                                }
                            }
                            let owner = owner_of(rank, &s);
                            self.cards.entry(place(rank, &s)).or_default().write(
                                s.at,
                                s.end(),
                                Writer { chat: owner, piece: order.piece().0, door, field, rows: step_rows_base },
                            );
                        }
                    }
                }
            }
        }
    }

    fn finish_check(&self, seed: u64) {
        assert!(self.pipeline.as_ref().is_none_or(runner::pipeline::Pipeline::empty), "seed {seed}: pipeline not empty at idle");
        assert!(self.full_rails.is_empty(), "seed {seed}: rails still occupied at idle: {:?}", self.full_rails);
        assert!(
            self.assist_bank_owner.iter().all(Option::is_none),
            "seed {seed}: assist bank still occupied at idle: {:?}",
            self.assist_bank_owner
        );
    }
}

const BORDER_LENGTHS: &[usize] = &[
    1,
    2,
    3,
    6,
    7,
    64,
    65,
    255,
    256,
    257,
    512,
    1024,
    2048,
    2559,
    2560,
    2561,
    3071,
    3072,
    3073,
    4091,
    4092,
    4093,
    4096,
    8184,
    8192,
    10_740,
    10_743,
    10_744, // 2 * 4092 + 2560
    10_745,
    10_746,
    10_747,
    10_748,
    11_255,
    11_256, // 2 * 4092 + 3072
    11_257,
    12_276, // 3 * 4092
    14_835,
    14_836, // 3 * 4092 + 2560
    14_837,
    16_384,
    18_928,
    20_460,
    24_552,
    28_644,
    32_768,
];

fn run_hunt(fit: &Fit<Share, Policy>, seed: u64, target_orders: usize, label: &str) {
    let mut rng = Rng::new(seed);
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let album = [
        picture(1, 13, 13), // 184 cells
        picture(2, 17, 25), // 444 cells
        picture(3, 14, 42), // 604 cells
        picture(4, 31, 31), // 994 cells
        picture(5, 13, 13), // 184 cells (different id)
    ];

    let mut verifier = Verifier::new(&fit.parts);
    let mut now = Time(0);
    let mut turn = (seed % 1000) as u32;
    let mut line: VecDeque<Order> = VecDeque::new();
    let mut live: BTreeSet<ChatNo> = BTreeSet::new();
    let mut active_prompts: HashMap<ChatNo, Vec<Word>> = HashMap::new();
    let mut kept_history: Vec<Vec<Word>> = Vec::new();
    let max_len = fit.settings.longest.0 as usize;

    let build_ask = |rng: &mut Rng,
                     kept_history: &[Vec<Word>],
                     want_long: bool,
                     want_short_writer: bool,
                     want_pic: bool,
                     want_kept: bool|
     -> (Ask, Vec<Word>) {
        let mut prompt: Vec<Word> = if want_kept && !kept_history.is_empty() && !want_short_writer {
            let base = &kept_history[rng.pick(kept_history.len())];
            let suffix_len = if want_long {
                BORDER_LENGTHS[20 + rng.pick(BORDER_LENGTHS.len() - 20)]
            } else {
                match rng.pick(4) {
                    0 => 1 + rng.pick(32),
                    1 => 256 + rng.pick(1024),
                    2 => 4092 - (base.len() % 4092).min(4080) + rng.pick(8), // hits power-of-2 / 4092 borders!
                    _ => BORDER_LENGTHS[rng.pick(BORDER_LENGTHS.len())],
                }
            };
            let total = (base.len() + suffix_len).min(max_len - 128);
            let mut v = base.clone();
            let salt = rng.next() as u32;
            while v.len() < total {
                let i = v.len() as u32;
                v.push(Word(1000 + (i.wrapping_mul(7919).wrapping_add(salt.wrapping_mul(997))) % 100_000));
            }
            v
        } else {
            let len = if want_short_writer {
                16 + rng.pick(256)
            } else if want_long {
                if rng.pick(2) == 0 {
                    BORDER_LENGTHS[24 + rng.pick(BORDER_LENGTHS.len() - 24)]
                } else {
                    10_744 + rng.pick(26_000)
                }
            } else if rng.pick(3) == 0 {
                BORDER_LENGTHS[rng.pick(BORDER_LENGTHS.len())]
            } else {
                1 + rng.pick(16_000)
            };
            let len = len.min(max_len - 128);
            let salt = rng.next() as u32;
            (0..len)
                .map(|i| Word(1000 + ((i as u32).wrapping_mul(7919).wrapping_add(salt.wrapping_mul(997))) % 100_000))
                .collect()
        };

        let mut shown = Vec::new();
        if want_pic && prompt.len() >= 1200 {
            let count = 1 + rng.pick(3);
            let mut cursor = 32 + rng.pick(256);
            for _ in 0..count {
                let pic = &album[rng.pick(album.len())];
                let cells = pic.picture.cells();
                if cursor + cells + 64 >= prompt.len() {
                    break;
                }
                // Sometimes place right across a 4092 chunk boundary.
                let at = if rng.pick(3) == 0 && prompt.len() > 4092 + cells + 64 && cursor < 4092 {
                    4092 - (cells / 2)
                } else {
                    cursor
                };
                if at + cells + 32 < prompt.len() && at >= cursor {
                    prompt.splice(at..at + cells, pic.words());
                    shown.push(pic.clone());
                    cursor = at + cells + 64 + rng.pick(2048);
                }
            }
        }
        let more = if shown.is_empty() { None } else { More::with_pictures(None, shown) };
        let most = if want_short_writer {
            40 + rng.pick(80) as u32
        } else {
            match rng.pick(5) {
                0 => 1,
                1 => 2 + rng.pick(8) as u32,
                2 => 10 + rng.pick(40) as u32,
                3 => 60 + rng.pick(120) as u32,
                _ => 4,
            }
        };
        let words_copy = prompt.clone();
        (
            Ask {
                question: Question {
                    prompt: prompt.into(),
                    most: Rows(most),
                    ends: [].into(),
                    draw: Draw::Greedy,
                    more,
                },
                alone: false,
                every_row: false,
            },
            words_copy,
        )
    };

    while verifier.total_orders < target_orders {
        // When truly idle, verify clean state and sometimes jump time past company_us so lone long prompts trigger assist,
        // or on 6-slot 12-card runs launch a 5-writer burst so 8-row multi-chat rounds are hammered heavily too.
        if desk.is_idle() && live.is_empty() && line.is_empty() {
            verifier.finish_check(seed);
            if fit.settings.slots >= 5 && verifier.assist_orders > 0 && (verifier.multi_write_orders == 0 || rng.pick(4) == 0) {
                let n_writers = fit.settings.slots as usize;
                for _ in 0..n_writers {
                    let (ask, words) = build_ask(&mut rng, &kept_history, false, true, false, false);
                    let chat = desk.arrive(ask, now).unwrap();
                    live.insert(chat);
                    active_prompts.insert(chat, words);
                }
            } else {
                if verifier.assist_orders == 0 || rng.pick(4) != 0 {
                    now.0 += 70_000_000;
                }
                let want_kept = verifier.assist_orders > 0 && rng.pick(3) == 0;
                let want_pic = verifier.assist_orders > 0 && rng.pick(3) == 0;
                let (ask, words) = build_ask(&mut rng, &kept_history, true, false, want_pic, want_kept);
                let chat = desk.arrive(ask, now).unwrap();
                live.insert(chat);
                active_prompts.insert(chat, words);
            }
        }

        // Issue pipeline orders and check each immediately.
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            verifier.check_order(&order, &live, seed);
            line.push_back(order);
        }

        // Randomly mutate desk mid-turn: arrive second chat (or burst of writers on 6-slot runs), or cancel a live chat at any piece!
        let action = rng.pick(100);
        let arrive_pct = if fit.settings.slots >= 5 { 14 } else { 8 };
        if live.len() < fit.settings.slots as usize && action < arrive_pct {
            let burst = if fit.settings.slots >= 5 && rng.pick(3) == 0 {
                (fit.settings.slots as usize - live.len()).min(4 + rng.pick(3))
            } else {
                1
            };
            for _ in 0..burst {
                if live.len() >= fit.settings.slots as usize {
                    break;
                }
                let short_writer = burst > 1;
                let want_long = !short_writer && rng.pick(2) == 0;
                let want_pic = !short_writer && rng.pick(3) == 0;
                let want_kept = !short_writer && rng.pick(3) == 0;
                let (ask, words) = build_ask(&mut rng, &kept_history, want_long, short_writer, want_pic, want_kept);
                let chat = desk.arrive(ask, now).unwrap();
                live.insert(chat);
                active_prompts.insert(chat, words);
            }
        } else if !live.is_empty() && action >= 93 {
            let idx = rng.pick(live.len());
            let gone = *live.iter().nth(idx).unwrap();
            if desk.leave(gone) {
                live.remove(&gone);
                active_prompts.remove(&gone);
            }
        }

        // Complete one order from `line` (choosing Guess first if present, matching real P timing).
        if let Some(at) = line.iter().position(|o| matches!(o, Order::Guess { .. })).or_else(|| (!line.is_empty()).then_some(0)) {
            let order = line.remove(at).unwrap();
            now.0 += match order {
                Order::Write { .. } => 12_000,
                Order::Guess { .. } => 1_000,
                Order::See { .. } => 15_000,
                _ => 40_000,
            };
            let said = answer(&order, &mut turn);
            for got in desk.done(order.piece(), said) {
                if let Some(words) = active_prompts.get_mut(&got.chat) {
                    words.extend_from_slice(&got.words);
                }
                if got.finish.is_some() {
                    live.remove(&got.chat);
                    if let Some(words) = active_prompts.remove(&got.chat)
                        && words.len() >= 256
                        && words.len() < max_len - 4096
                        && !crate::sight::any(&words)
                    {
                        if kept_history.len() >= 8 {
                            kept_history.remove(0);
                        }
                        kept_history.push(words);
                    }
                }
            }
        } else {
            // Drain if waiting for time.
            now.0 += 1_000_000;
        }
    }

    // Drain everything to idle and verify clean shutdown.
    loop {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            verifier.check_order(&order, &live, seed);
            line.push_back(order);
        }
        let Some(order) = line.pop_front() else { break };
        now.0 += 30_000;
        for got in desk.done(order.piece(), answer(&order, &mut turn)) {
            if got.finish.is_some() {
                live.remove(&got.chat);
            }
        }
    }
    assert!(desk.is_idle(), "seed {seed}: desk not idle after drain");
    verifier.finish_check(seed);
    assert!(verifier.assist_orders > 0, "seed {seed} ({label}): zero assist orders");
    assert!(verifier.see_orders > 0, "seed {seed} ({label}): zero picture orders");
    assert!(verifier.write_orders > 0, "seed {seed} ({label}): zero write orders");
    assert!(verifier.kept_starts > 0, "seed {seed} ({label}): zero kept chat continuations");
    if fit.parts.len() == 12 {
        assert!(verifier.chosen_stages > 0, "seed {seed} ({label}): zero 14/29/40 chosen stages");
        assert!(verifier.multi_write_orders > 0, "seed {seed} ({label}): zero 8-row multi-chat writes");
    }
    eprintln!(
        "{label} seed={seed}: orders={} assist={} see={} write={} multi_write={} kept={} chosen_stages={} packets={}",
        verifier.total_orders,
        verifier.assist_orders,
        verifier.see_orders,
        verifier.write_orders,
        verifier.multi_write_orders,
        verifier.kept_starts,
        verifier.chosen_stages,
        verifier.packets
    );
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[test]
#[ignore = "random hunt; run in 8 processes with HUNT_SEED and HUNT_ORDERS"]
fn hunt_orders_exl3_8() {
    let seed = env_u64("HUNT_SEED", 2026123100);
    let target = env_u64("HUNT_ORDERS", 4_000) as usize;
    let family = exl3_family(true);
    let fit = family
        .fit(32_290u64 << 20, &Wishes { chats: Some(4), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    assert!(fit.batching.lends(), "8-card EXL3 hunt must enable two-board assist");
    run_hunt(&fit, seed, target, "exl3-8");
}

#[test]
#[ignore = "random hunt; run in 8 processes with HUNT_SEED and HUNT_ORDERS"]
fn hunt_orders_balanced_12() {
    let seed = env_u64("HUNT_SEED", 2026123110);
    let target = env_u64("HUNT_ORDERS", 4_000) as usize;
    let family = twelve_family(BALANCED_YP, true);
    let fit = family
        .fit(31_998u64 << 20, &Wishes { chats: Some(6), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    assert!(fit.batching.lends(), "12-card 14/29/40 hunt must enable three-board assist");
    run_hunt(&fit, seed, target, "balanced-12");
}

#[test]
#[ignore = "exhaustive 288-point memory matrix (554s)"]
fn attack_memory_matrix() {
    // 32 GB less what the driver takes: test both 31,998 MiB (conservative) and 33,775,157,248 B (32,210.5 MiB V100 measured).
    let rooms = [31_998u64 << 20, 33_775_157_248u64];
    let lengths = [32_768u32, 65_536, 131_072, 262_144, 524_288, 1_048_576];
    let exl3 = exl3_family(false);
    let ds12_28 = twelve_family(DEFAULT_YP, false);
    let ds12_29 = twelve_family(BALANCED_YP, false);
    let mut summary = Vec::new();

    for (label, fam) in [("exl3-8", &exl3), ("12-14/28/40", &ds12_28), ("12-14/29/40", &ds12_29)] {
        for &room in &rooms {
            let mut fit_on = 0usize;
            let mut fit_off = 0usize;
            let mut refused = 0usize;
            for chats in 1u8..=8 {
                for &longest in &lengths {
                    let wishes = Wishes { chats: Some(chats), longest: Some(Pos(longest)), ..Wishes::default() };
                    match fam.fit(room, &wishes) {
                        Ok(fit) => {
                            // Verify model::check_room explicitly for every rank!
                            model::check_room(&fit.parts, room).unwrap_or_else(|e| {
                                panic!("{label} room={room} {chats}x{longest}: check_room failed: {e}")
                            });
                            // Verify audit_of on representative shapes of every rank (fit already ran audit_shapes!).
                            for (rank, part) in fit.parts.iter().enumerate() {
                                let need = model::block_bytes(part, rank, fit.parts.len()).unwrap();
                                assert!(
                                    need <= room,
                                    "{label} room={room} {chats}x{longest} rank {rank}: block_bytes {need} > {room}"
                                );
                                for shape in part.recorded().into_iter().take(2).chain(part.others()) {
                                    part.audit(&shape).unwrap_or_else(|e| {
                                        panic!("{label} room={room} {chats}x{longest} rank {rank} {shape:?}: audit_of failed: {e}")
                                    });
                                }
                            }
                            if fit.batching.lends() {
                                fit_on += 1;
                            } else {
                                fit_off += 1;
                            }
                        }
                        Err(e) => {
                            assert!(
                                e.contains("needs") || e.contains("have"),
                                "{label} room={room} {chats}x{longest}: unexpected fit error: {e}"
                            );
                            refused += 1;
                        }
                    }
                }
            }
            summary.push(format!("{label}@{}: lends_on={fit_on} lends_off={fit_off} refused={refused}", room >> 20));
        }
    }
    eprintln!("memory matrix: {}", summary.join(" | "));
}

#[test]
fn attack_old_packs_and_mixed_ranks() {
    let source = config_obj();
    let sizes = Sizes::read(&source).unwrap();
    let digest = include_str!("../tests/index.sha256").trim();
    let make_heads = |yp: usize| -> Vec<pack::Head> {
        (0..12)
            .map(|r| {
                let rank = Rank::new(r, 12).unwrap();
                crate::Image::with_planes_cut(&sizes, rank, yp)
                    .unwrap()
                    .reserved_head(source.clone(), digest)
                    .unwrap()
            })
            .collect()
    };
    let h28 = make_heads(DEFAULT_YP);
    let h29 = make_heads(BALANCED_YP);

    // 1. Both 14/28/40 and 14/29/40 load cleanly.
    let f28 = DeepSeek::read(&h28.iter().collect::<Vec<_>>()).unwrap();
    let f29 = DeepSeek::read(&h29.iter().collect::<Vec<_>>()).unwrap();
    assert!(f28.fit(31_998u64 << 20, &Wishes { chats: Some(3), longest: Some(Pos(524_288)), ..Wishes::default() }).is_ok());
    assert!(f29.fit(31_998u64 << 20, &Wishes { chats: Some(3), longest: Some(Pos(524_288)), ..Wishes::default() }).is_ok());

    // 2. Mixed boards: Y=28 + P=29, Y=29 + P=28.
    let mut y28_p29 = h29.clone();
    y28_p29[4..8].clone_from_slice(&h28[4..8]);
    let err = DeepSeek::read(&y28_p29.iter().collect::<Vec<_>>()).err().expect("must refuse Y=28 + P=29");
    assert!(err.contains("board 2") && err.contains("29") && err.contains("28"), "unclear error: {err}");

    let mut y29_p28 = h28.clone();
    y29_p28[4..8].clone_from_slice(&h29[4..8]);
    let err = DeepSeek::read(&y29_p28.iter().collect::<Vec<_>>()).err().expect("must refuse Y=29 + P=28");
    assert!(err.contains("board 2") && err.contains("28") && err.contains("29"), "unclear error: {err}");

    // 3. Single mismatched rank within board Y or board P.
    for bad_rank in [4usize, 5, 7, 8, 9, 11] {
        let mut mixed = h29.clone();
        mixed[bad_rank] = h28[bad_rank].clone();
        let err = DeepSeek::read(&mixed.iter().collect::<Vec<_>>())
            .err()
            .unwrap_or_else(|| panic!("must refuse mismatched rank {bad_rank}"));
        assert!(
            err.contains("rank") || err.contains("board"),
            "unclear error for mismatched rank {bad_rank}: {err}"
        );
    }

    // 4. Unexpected stage_layers on board X or invalid values on Y/P.
    let mut bad_x = h28.clone();
    bad_x[0].sizes.set("stage_layers", "0 14");
    assert!(DeepSeek::read(&bad_x.iter().collect::<Vec<_>>()).is_err());
    for bogus in ["14 30", "14 28", "14", "14 29 extra", "not numbers"] {
        let mut bad_y = h29.clone();
        bad_y[4].sizes.set("stage_layers", bogus);
        let err = DeepSeek::read(&bad_y.iter().collect::<Vec<_>>())
            .err()
            .unwrap_or_else(|| panic!("must refuse stage_layers={bogus:?}"));
        assert!(err.contains("stage_layers"), "unclear error for {bogus:?}: {err}");
    }

    // 5. Also check that a 14/29/40 pack built via with_planes_cut loads cleanly.
    let pub_29: Vec<_> = (0..12)
        .map(|r| {
            let rank = Rank::new(r, 12).unwrap();
            crate::Image::with_planes_cut(&sizes, rank, BALANCED_YP)
                .unwrap()
                .reserved_head(source.clone(), digest)
                .unwrap()
        })
        .collect();
    assert!(DeepSeek::read(&pub_29.iter().collect::<Vec<_>>()).is_ok());
}

fn write_sparse_pack(dir: &std::path::Path, heads: &[pack::Head]) {
    use std::fs::{self, File};
    use std::io::Write;
    fs::create_dir_all(dir).unwrap();
    let crc = pack::Crc32c::new().unwrap();
    for head in heads {
        let payload = head.json().to_string();
        let prefix = 24usize;
        let hdr_len = (prefix + payload.len()).next_multiple_of(pack::STEP);
        let mut header = vec![0u8; hdr_len];
        header[..8].copy_from_slice(b"HONEYPK\0");
        header[8..12].copy_from_slice(&1u32.to_le_bytes());
        header[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        header[16..20].copy_from_slice(&crc.checksum(payload.as_bytes()).to_le_bytes());
        header[prefix..prefix + payload.len()].copy_from_slice(payload.as_bytes());
        let path = dir.join(format!("rank{}.hpk", head.rank.index()));
        let mut f = File::create(&path).unwrap();
        f.write_all(&header).unwrap();
        f.set_len((hdr_len + head.data_bytes) as u64).unwrap();
    }
    fs::create_dir_all(dir.join("engram")).unwrap();
    let tsv: String = (0..40).flat_map(|i| (0..384).map(move |e| format!("{i}\t{e}\tmx4\n"))).collect();
    fs::write(dir.join("experts.tsv"), tsv).unwrap();
    for name in ["token-map.bin", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
        fs::write(dir.join(name), b"x").unwrap();
    }
}

fn scratch_dir(tag: &str) -> std::path::PathBuf {
    let base = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join(format!("honeypot-{tag}-{}", std::process::id()))
}

/// Regression test for gain 1: `deepseek-recut <8-card EXL3 pack> <out> 12` must refuse cleanly
/// before writing anything instead of panicking inside `Image::layer`.
#[test]
fn gain_1_recut_of_exl3_pack_panics_instead_of_refusing() {
    let source = config_obj();
    let sizes = Sizes::read(&source).unwrap();
    let digest = include_str!("../tests/index.sha256").trim();
    let heads: Vec<_> = (0..8)
        .map(|r| {
            let rank = Rank::new(r, 8).unwrap();
            let lane = r % 4;
            let stage = Stage::of(rank).unwrap();
            let layers = stage
                .layers()
                .map(|i| {
                    let (native, held, words) = V8_LAYERS[i];
                    (i, LayerExl3 { native, held, tr_words: words[lane] })
                })
                .collect();
            crate::Image::with_exl3(&sizes, rank, layers)
                .unwrap()
                .reserved_head(source.clone(), digest)
                .unwrap()
        })
        .collect();
    let root = scratch_dir("gain1");
    let _ = std::fs::remove_dir_all(&root);
    let src = root.join("src_exl3");
    let dst = root.join("dst_12");
    write_sparse_pack(&src, &heads);
    let result = pack::deepseek::recut::from_twelve(&src, &dst, 12);
    let _ = std::fs::remove_dir_all(&root);
    assert!(result.is_err(), "expected clean Err refusing 8-card EXL3 pack, got {result:?}");
}

/// Regression test for gain 2: `deepseek-recut` on a mixed-cut 12-card pack (Y=14..28, P=29..40, missing layer 28)
/// must refuse upfront in `Panels::from_twelve` without creating the output directory.
#[test]
fn gain_2_recut_of_mixed_cut_pack_creates_output_before_failing() {
    let source = config_obj();
    let sizes = Sizes::read(&source).unwrap();
    let digest = include_str!("../tests/index.sha256").trim();
    let heads: Vec<_> = (0..12)
        .map(|r| {
            let rank = Rank::new(r, 12).unwrap();
            // Mix board Y from 14/28/40 with board P from 14/29/40 (layer 28 missing!).
            let yp = if r < 8 { DEFAULT_YP } else { BALANCED_YP };
            crate::Image::with_planes_cut(&sizes, rank, yp)
                .unwrap()
                .reserved_head(source.clone(), digest)
                .unwrap()
        })
        .collect();
    let root = scratch_dir("gain2");
    let _ = std::fs::remove_dir_all(&root);
    let src = root.join("src_mixed");
    let dst = root.join("dst_12");
    write_sparse_pack(&src, &heads);
    let result = pack::deepseek::recut::from_twelve(&src, &dst, 12);
    let created = dst.exists();
    let _ = std::fs::remove_dir_all(&root);
    assert!(result.is_err(), "mixed-cut pack must be refused");
    assert!(!created, "from_twelve created output directory and started writing before detecting missing layer 28");
}

/// Attack folded layer 20 on board X (ds8-read f484a872):
/// 1. Prompt ending right after folded layer-20 chunks (`2*4092+2560`, `3*4092+2560`).
/// 2. Cancellation at every single tick around piece 20 and while `stages[1]` holds layer 20 on P.
/// 3. Second chat (short reader or fast writer) arriving at every tick around piece 20.
#[test]
fn attack_layer20_fold_edges() {
    let family = exl3_family(false);
    let fit = family
        .fit(32_290u64 << 20, &Wishes { chats: Some(4), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    assert!(fit.batching.lends());
    let mk_ask = |len: usize, salt: u32, most: u32| Ask {
        question: Question {
            prompt: (0..len).map(|i| Word(1000 + salt * 7919 + i as u32)).collect(),
            most: Rows(most),
            ends: [].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    };

    let drive_scenario = |prompt_len: usize, event_at_tick: Option<(usize, bool)>| {
        let mut desk = Desk::new(fit.batching.clone(), fit.settings);
        let mut verifier = Verifier::new(&fit.parts);
        let mut now = Time(70_000_000);
        let mut turn = 1u32;
        let mut line: VecDeque<Order> = VecDeque::new();
        let mut live: BTreeSet<ChatNo> = BTreeSet::new();
        let c1 = desk.arrive(mk_ask(prompt_len, 1, 6), now).unwrap();
        live.insert(c1);
        let mut ticks = 0usize;
        let mut tag20_seen = 0usize;
        let mut fired = false;

        loop {
            while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
                for part in fit.parts.iter().take(8) {
                    let s = part.shape(&order);
                    if s.assist_stage {
                        tag20_seen += 1;
                    }
                }
                verifier.check_order(&order, &live, prompt_len as u64);
                line.push_back(order);
            }
            if !fired && let Some((at_tick, is_cancel)) = event_at_tick && ticks >= at_tick {
                fired = true;
                if is_cancel {
                    if desk.leave(c1) {
                        live.remove(&c1);
                    }
                } else {
                    let c2 = desk.arrive(mk_ask(32, 2, 12), now).unwrap();
                    live.insert(c2);
                }
            }
            let Some(order) = line.pop_front() else {
                if desk.is_idle() {
                    break;
                }
                now.0 += 1_000_000;
                continue;
            };
            ticks += 1;
            now.0 += 20_000;
            for got in desk.done(order.piece(), answer(&order, &mut turn)) {
                if got.finish.is_some() {
                    live.remove(&got.chat);
                }
            }
        }
        assert!(desk.is_idle(), "len={prompt_len} event={event_at_tick:?}: desk not idle");
        verifier.finish_check(prompt_len as u64);
        tag20_seen
    };

    // 1. Prompt ending right on the border lengths (`2*4092 + 3072 = 11_256` is the two-chunk OverlapTwo threshold).
    drive_scenario(10_744, None);
    for len in [11_256usize, 11_257, 15_348, 19_440] {
        let seen = drive_scenario(len, None);
        assert!(seen > 0, "len={len}: folded layer-20 shuttle (assist_stage) never ran");
    }
    // 2. Cancellation at every tick 0..=10 around layer-20 fold and drain.
    for tick in 0..=10 {
        drive_scenario(15_348, Some((tick, true)));
    }
    // 3. Second short chat / writer arriving at every tick 0..=10 around layer-20 fold.
    for tick in 0..=10 {
        drive_scenario(15_348, Some((tick, false)));
    }
}

/// Attack EXL3 scratch growth (`EXL3_FULL_TEMP`) across 1..=8 chats and 32K..=1M words on 8-card EXL3.
#[test]
#[ignore = "96-point EXL3 scratch growth matrix (175s)"]
fn attack_exl3_scratch_growth_all_chats() {
    let family = exl3_family(false);
    let lengths = [32_768u32, 65_536, 131_072, 262_144, 524_288, 1_048_576];
    let mut grown_both = 0usize;
    let mut grown_partial = 0usize;
    let mut base_only = 0usize;
    for room in [31_998u64 << 20, 33_775_157_248u64] {
        for chats in 1u8..=8 {
            for &longest in &lengths {
                let wishes = Wishes { chats: Some(chats), longest: Some(Pos(longest)), ..Wishes::default() };
                if let Ok(fit) = family.fit(room, &wishes) {
                    model::check_room(&fit.parts, room).unwrap();
                    let full_x = fit.parts[0].m.temp.bytes >= 524_288 + (4092 * 6) * 21_760;
                    let full_p = fit.parts[4].m.temp.bytes >= 524_288 + (4092 * 6) * 21_760;
                    // All 4 ranks on each board must agree on temp size.
                    for r in 0..4 {
                        assert_eq!(fit.parts[r].m.temp.bytes, fit.parts[0].m.temp.bytes);
                        assert_eq!(fit.parts[4 + r].m.temp.bytes, fit.parts[4].m.temp.bytes);
                    }
                    // Verify `experts_exl3_read.slots` matches full-wave (24,552) when grown.
                    for (board, full) in [(0usize, full_x), (4usize, full_p)] {
                        let slots = fit.parts[board]
                            .steps(&fit.parts[board].others()[0])
                            .into_iter()
                            .find_map(|step| match step {
                                Step::Run(Launch::ExpertsExl3Read(d)) => Some(d.slots),
                                _ => None,
                            })
                            .unwrap();
                        if full {
                            assert_eq!(slots, 24_552, "room={room} {chats}x{longest} board {board}: expected full-wave 24,552");
                        } else {
                            assert!(slots > 0 && slots < 24_552, "room={room} {chats}x{longest} board {board}: unexpected slots={slots}");
                        }
                    }
                    match (full_x, full_p) {
                        (true, true) => grown_both += 1,
                        (false, false) => base_only += 1,
                        _ => grown_partial += 1,
                    }
                }
            }
        }
    }
    assert!(grown_both > 0 && (grown_partial > 0 || base_only > 0), "expected mix of grown and backed-off scratch");
}

/// Prove single-chat keeps `old-decode`'s fused doors (`LatentRoundAsk`, `LatentContend`,
/// `LatentBestRemap`, `LatentClockBoth`) while multi-chat (`2..=4` chats) runs our single-launch
/// `eight_*` search/attention/clock doors together with `stage_eight`, `receipt_multi`, and `eight_moe`.
#[test]
fn attack_old_decode_multi_chat_combined() {
    for yp in [DEFAULT_YP, BALANCED_YP] {
        let family = twelve_family(yp, false);
        let fit = family
            .fit(31_998u64 << 20, &Wishes { chats: Some(6), longest: Some(Pos(65_536)), ..Wishes::default() })
            .unwrap();
        let mut verifier = Verifier::new(&fit.parts);
        let mut live = BTreeSet::new();
        for c in 1u64..=4 {
            live.insert(ChatNo(c));
        }
        // Single-chat 6-row round keeps old-decode's fused doors.
        {
            let single = Order::Write {
                piece: desk::PieceNo(0),
                rounds: vec![desk::Round {
                    chat: ChatNo(1),
                    slot: desk::SlotNo(0),
                    from: Pos(64),
                    rows: Rows(6),
                    words: vec![Word(100); 6],
                    parents: vec![],
                    scores: vec![],
                    draw: Draw::Greedy,
                    no: desk::RoundNo(0),
                    beside_prompt: false,
                    pages: Default::default(),
                    copies_on: false,
                }],
            };
            for (board, want_searches) in [(0usize, 2usize), (1, if yp == BALANCED_YP { 4 } else { 3 }), (2, if yp == BALANCED_YP { 2 } else { 3 })] {
                let steps = fit.parts[board * 4].steps(&fit.parts[board * 4].shape(&single));
                let count = |name: &str| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();
                assert_eq!(count("attention_latent_round_ask"), want_searches, "single yp={yp} board={board}");
                if board == 0 {
                    assert_eq!(count("attention_latent_clock_both"), 1, "single yp={yp} board={board}");
                } else {
                    assert_eq!(count("attention_latent_clock"), 1, "single yp={yp} board={board}");
                }
                if board < 2 {
                    assert!(count("attention_latent_contend") >= 1, "single yp={yp} board={board}");
                }
            }
        }
        // Build explicit 2-, 3-, and 4-chat 8-row writing rounds (`[4,4]`, `[3,3,2]`, `[2,2,2,2]`).
        for (piece_no, counts) in [(1u64, &[4u32, 4][..]), (2, &[3, 3, 2]), (3, &[2, 2, 2, 2])] {
            let rounds: Vec<desk::Round> = counts
                .iter()
                .enumerate()
                .map(|(c, &rc)| desk::Round {
                    chat: ChatNo(1 + c as u64),
                    slot: desk::SlotNo(c as u8),
                    from: Pos(64 + 17 * c as u32),
                    rows: Rows(rc),
                    words: vec![Word(100 + c as u32); rc as usize],
                    parents: vec![],
                    scores: vec![],
                    draw: Draw::Greedy,
                    no: desk::RoundNo(piece_no as u32),
                    beside_prompt: false,
                    pages: Default::default(),
                    copies_on: false,
                })
                .collect();
            let order = Order::Write { piece: desk::PieceNo(piece_no), rounds };
            verifier.check_order(&order, &live, piece_no);
            // Verify every board emits ONE fused multi-chat launch per search/attention/clock, independent of chat count.
            let n_chats = counts.len();
            for (board, want_searches) in [(0usize, 2usize), (1, if yp == BALANCED_YP { 4 } else { 3 }), (2, if yp == BALANCED_YP { 2 } else { 3 })] {
                let rank = board * 4;
                let shape = fit.parts[rank].shape(&order);
                let steps = fit.parts[rank].steps(&shape);
                let count = |name: &str| {
                    steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count()
                };
                assert_eq!(count("attention_eight_index_ask"), want_searches, "yp={yp} chats={n_chats} board={board}");
                assert_eq!(count("attention_eight_seek_mixed"), want_searches, "yp={yp} chats={n_chats} board={board}");
                assert_eq!(count("attention_eight_contend"), want_searches, "yp={yp} chats={n_chats} board={board}");
                assert_eq!(count("attention_eight_short"), usize::from(board == 1), "yp={yp} chats={n_chats} board={board}");
                assert_eq!(count("attention_eight_best") + count("attention_eight_wide"), want_searches, "yp={yp} chats={n_chats} board={board}");
                assert_eq!(count("attention_eight_clock"), 1, "yp={yp} chats={n_chats} board={board}");
                assert_eq!(count("attention_eight_compress_pair"), if board == 0 { 2 } else if board == 1 { 1 } else { 0 }, "yp={yp} chats={n_chats} board={board}");
                assert_eq!(count("attention_eight_compress_single"), usize::from(board == 1), "yp={yp} chats={n_chats} board={board}");
                assert_eq!(count("attention_latent_compress_pair") + count("attention_latent_compress_single"), 0, "yp={yp} chats={n_chats} board={board}");
                assert_eq!(count("attention_latent_round_ask"), 0, "yp={yp} chats={n_chats} board={board}");
                assert!(count("links_stage_eight") >= 1);
                if board == 0 || board == 2 {
                    assert!(count("links_receipt_multi") >= 1);
                }
            }
        }
    }
}

/// Step 2 launch audit: inspect every launch (by door name and `copy`) in `steps()` for 2, 3, and 4 chats
/// on X, Y, P across 12-card (14/29/40 and 14/28/40) and 8-card EXL3, and verify zero non-drafter
/// launches scale with the number of chats.
#[test]
fn step2_audit_round_launches_by_chat_count() {
    let cases: &[(&str, DeepSeek, u64, &[&str])] = &[
        ("12c_yp29", twelve_family(BALANCED_YP, false), 31_998u64 << 20, &["X", "Y", "P"]),
        ("12c_yp28", twelve_family(DEFAULT_YP, false), 31_998u64 << 20, &["X", "Y", "P"]),
        ("8c_exl3", exl3_family(false), 32_290u64 << 20, &["X", "P"]),
    ];
    let mixes: &[(&str, &[u32])] = &[("2c_6r", &[3, 3]), ("2c_8r", &[4, 4]), ("3c_8r", &[3, 3, 2]), ("4c_8r", &[2, 2, 2, 2])];
    for (build, family, room, board_names) in cases {
        let fit = family
            .fit(*room, &Wishes { chats: Some(4), longest: Some(Pos(65_536)), ..Wishes::default() })
            .unwrap();
        for (board, &bname) in board_names.iter().enumerate() {
            let rank = board * 4;
            let mut per_mix: Vec<BTreeMap<&'static str, usize>> = Vec::new();
            let mut all_names: BTreeSet<&'static str> = BTreeSet::new();
            for (idx, &(_, counts)) in mixes.iter().enumerate() {
                let rounds: Vec<desk::Round> = counts
                    .iter()
                    .enumerate()
                    .map(|(c, &rc)| desk::Round {
                        chat: ChatNo(1 + c as u64),
                        slot: desk::SlotNo(c as u8),
                        from: Pos(64 + 17 * c as u32),
                        rows: Rows(rc),
                        words: vec![Word(100 + c as u32); rc as usize],
                        parents: vec![],
                        scores: vec![],
                        draw: Draw::Greedy,
                        no: desk::RoundNo(1 + idx as u32),
                        beside_prompt: false,
                        pages: Default::default(),
                        copies_on: false,
                    })
                    .collect();
                let order = Order::Write { piece: desk::PieceNo(1 + idx as u64), rounds };
                let shape = fit.parts[rank].shape(&order);
                let steps = fit.parts[rank].steps(&shape);
                let mut counts_map: BTreeMap<&'static str, usize> = BTreeMap::new();
                for s in &steps {
                    let name = match s {
                        Step::Run(d) => d.name(),
                        Step::Copy { .. } => "copy",
                    };
                    *counts_map.entry(name).or_default() += 1;
                    all_names.insert(name);
                }
                per_mix.push(counts_map);
            }
            let totals: Vec<usize> = per_mix.iter().map(|m| m.values().sum()).collect();
            eprintln!("=== {build} board {bname} totals (2c6r/2c8r/3c8r/4c8r): {:?} ===", totals);
            let mut scaling = Vec::new();
            for &name in &all_names {
                let v: Vec<usize> = per_mix.iter().map(|m| *m.get(name).unwrap_or(&0)).collect();
                if v[1] != v[2] || v[2] != v[3] {
                    scaling.push((name, v[1], v[2], v[3]));
                    eprintln!("  SCALES: {name:<36} 2c={:>2}  3c={:>2}  4c={:>2}", v[1], v[2], v[3]);
                }
            }
            if bname != "P" {
                assert!(
                    scaling.is_empty(),
                    "{build} board {bname} still has launches scaling with chat count: {scaling:?}"
                );
            } else {
                // On board P, every remaining per-chat launch must belong to the drafter / per-chat confirm-draft path.
                for (name, c2, c3, c4) in &scaling {
                    assert!(
                        name.starts_with("draft_") || *name == "state_seed_stamp" || *name == "copy",
                        "{build} board P has non-drafter launch scaling with chat count: {name} ({c2}/{c3}/{c4})"
                    );
                }
            }
        }
    }
}

#[test]
fn attack_recorded_rounds_matches_actual_across_all_builds() {
    let sizes_obj = config_obj();
    let sizes = pack::deepseek::Sizes::read(&sizes_obj).unwrap();
    let digest = include_str!("../tests/index.sha256").trim();
    let make_planes = |cards: usize| {
        let heads: Vec<_> = (0..cards)
            .map(|r| {
                crate::Image::with_planes(&sizes, Rank::new(r, cards).unwrap())
                    .unwrap()
                    .reserved_head(sizes_obj.clone(), digest)
                    .unwrap()
            })
            .collect();
        DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().using_processor(false)
    };
    let make_published = |cards: usize| {
        DeepSeek::with_choices(&sizes_obj, cards, &pack::deepseek::Choices::published())
            .unwrap()
            .using_processor(false)
    };

    let make_form1 = |cards: usize| {
        let published = pack::deepseek::Choices::published();
        let heads: Vec<_> = (0..cards)
            .map(|r| {
                let rank = Rank::new(r, cards).unwrap();
                let mut h = crate::Image::with_planes(&sizes, rank)
                    .unwrap()
                    .reserved_head(sizes_obj.clone(), digest)
                    .unwrap();
                h.sizes.set("planes", 1);
                crate::Image::of_head(&sizes, &h, &published)
                    .unwrap()
                    .reserved_head(sizes_obj.clone(), digest)
                    .unwrap()
            })
            .collect();
        DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().using_processor(false)
    };

    let families: Vec<(&str, DeepSeek, u64)> = vec![
        ("12-fast-28", twelve_family(DEFAULT_YP, false), 32 << 30),
        ("12-fast-29", twelve_family(BALANCED_YP, false), 32 << 30),
        ("12-slow", make_published(12), 32 << 30),
        ("8-exl3", exl3_family(false), 32_290 << 20),
        ("8-host-planes", make_planes(8), 32 << 30),
        ("8-host-form1", make_form1(8), 32 << 30),
        ("4-host-planes", make_planes(4), 32 << 30),
        ("4-host-form1", make_form1(4), 32 << 30),
    ];
    for (label, fam, room) in families {
        for chats in 1u8..=8 {
            let wishes = Wishes { longest: Some(Pos(65_536)), chats: Some(chats), ..Wishes::default() };
            let Ok(fit) = fam.fit(room, &wishes) else { continue };
            let want = fam.recorded_rounds(chats);
            for (rank, part) in fit.parts.iter().enumerate() {
                let got = part.recorded().len();
                assert_eq!(
                    want, got,
                    "{label} chats={chats} rank={rank}: DeepSeek::recorded_rounds={want} != part.recorded().len()={got}",
                );
            }
        }
    }
}

/// Round-2 joining hunt: mixes multi-chat 8-row writers (12c) or single-chat writers (8c/4c),
/// long prompts (triggering cut parts / shared runs / paired reads), short questions passing long
/// reads, and departures at every place (waiting, reading short, reading long, writing single/multi).
fn run_joined_hunt(fit: &model::Fit<Share, crate::Policy>, seed: u64, target_orders: usize, label: &str, expect_multi: bool) {
    let mut rng = Rng::new(seed);
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let mut verifier = Verifier::new(&fit.parts);
    let mut line: VecDeque<Order> = VecDeque::new();
    let mut live: BTreeSet<ChatNo> = BTreeSet::new();
    let mut is_short_chat: BTreeSet<ChatNo> = BTreeSet::new();
    let mut is_long_chat: BTreeSet<ChatNo> = BTreeSet::new();
    let mut turn = 0u32;
    let mut now = Time(0);
    let mut short_passed_long = 0usize;
    let mut departures = 0usize;
    let mut max_write_chats = 0usize;

    let make_ask = |rng: &mut Rng, len: usize, most: u32| -> Ask {
        let salt = (rng.next() & 0xffff) as u32 + 1;
        let prompt: Vec<Word> = (0..len).map(|i| Word(1000 + (salt.wrapping_mul(313).wrapping_add((i as u32).wrapping_mul(17))) % 120_000)).collect();
        Ask {
            question: Question {
                prompt: prompt.into(),
                most: Rows(most),
                ends: [].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        }
    };

    let long_lens: &[usize] = if fit.parts.len() == 8 && !fit.parts[0].m.caches.is_empty() {
        // Exercise fp-join paired reads (> 60,000) as well as ordinary grouped reads.
        &[12_288, 16_384, 32_768, 61_440, 65_536]
    } else {
        &[10_744, 12_288, 16_384, 24_576, 32_768]
    };
    let short_lens: &[usize] = &[16, 64, 128, 384, 1024, 2047];

    while verifier.total_orders < target_orders {
        if live.is_empty() {
            // Seed a long prompt plus writers right away so cutting, bypass, and multi-chat rounds meet.
            let len = long_lens[rng.pick(long_lens.len())];
            let c = desk.arrive(make_ask(&mut rng, len, 8), now).unwrap();
            live.insert(c);
            is_long_chat.insert(c);
            let burst = (fit.settings.slots as usize).saturating_sub(1).min(if expect_multi { 5 } else { 2 });
            for _ in 0..burst {
                let slen = short_lens[rng.pick(short_lens.len())];
                let most = 24 + rng.pick(24) as u32;
                let sc = desk.arrive(make_ask(&mut rng, slen, most), now).unwrap();
                live.insert(sc);
                is_short_chat.insert(sc);
            }
        }

        let mut issued = 0usize;
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            if let Order::Write { rounds, .. } = &order {
                max_write_chats = max_write_chats.max(rounds.len());
                if !expect_multi {
                    assert_eq!(rounds.len(), 1, "seed {seed} ({label}): unexpected multi-chat write on non-12c build");
                }
            }
            if let Order::Read { chunks, .. } = &order
                && chunks.iter().any(|c| is_short_chat.contains(&c.chat()))
                && live.iter().any(|c| is_long_chat.contains(c))
            {
                short_passed_long += 1;
            }
            if let Order::Part { work, .. } = &order
                && work.iter().flatten().any(|w| is_short_chat.contains(&w.chunk.chat))
                && live.iter().any(|c| is_long_chat.contains(c))
            {
                short_passed_long += 1;
            }
            verifier.check_order(&order, &live, seed);
            line.push_back(order);
            issued += 1;
            if issued > 256 {
                panic!("seed {seed} ({label}): desk emitted >256 orders without completion");
            }
        }

        // Alternate between multi-chat writer phases and long-read + short-bypass cutting phases,
        // with mid-turn arrivals and departures at every piece.
        let mixed_phase = (verifier.total_orders / 400) % 2 == 1;
        let action = rng.pick(100);
        if live.len() < fit.settings.slots as usize + 2 && action < 24 {
            let kind = rng.pick(10);
            let has_long = live.iter().any(|c| is_long_chat.contains(c));
            if mixed_phase && kind < 2 && !has_long {
                // Arrive a long prompt to transition from multi-chat writing into cutting + short bypass.
                let len = long_lens[rng.pick(long_lens.len())];
                let most = 10 + rng.pick(12) as u32;
                if let Ok(c) = desk.arrive(make_ask(&mut rng, len, most), now) {
                    live.insert(c);
                    is_long_chat.insert(c);
                }
            } else if mixed_phase || live.len() < fit.settings.slots as usize {
                // Arrive 1..=4 short questions/writers (pass long reads and pack into multi-chat writes)
                let n = if expect_multi && (!mixed_phase || kind >= 6) { 2 + rng.pick(3) } else { 1 };
                for _ in 0..n {
                    if live.len() >= fit.settings.slots as usize + usize::from(mixed_phase) {
                        break;
                    }
                    let slen = short_lens[rng.pick(short_lens.len())];
                    let most = 20 + rng.pick(30) as u32;
                    if let Ok(sc) = desk.arrive(make_ask(&mut rng, slen, most), now) {
                        live.insert(sc);
                        is_short_chat.insert(sc);
                    }
                }
            }
        } else if !live.is_empty() && action >= 90 {
            let idx = rng.pick(live.len());
            let gone = *live.iter().nth(idx).unwrap();
            if desk.leave(gone) {
                live.remove(&gone);
                is_short_chat.remove(&gone);
                is_long_chat.remove(&gone);
                departures += 1;
            }
        }

        if let Some(at) = line.iter().position(|o| matches!(o, Order::Guess { .. })).or_else(|| (!line.is_empty()).then_some(0)) {
            let order = line.remove(at).unwrap();
            now.0 += match order {
                Order::Write { .. } => 12_000,
                Order::Guess { .. } => 1_000,
                _ => 35_000,
            };
            let said = answer(&order, &mut turn);
            for got in desk.done(order.piece(), said) {
                if got.finish.is_some() {
                    live.remove(&got.chat);
                    is_short_chat.remove(&got.chat);
                    is_long_chat.remove(&got.chat);
                }
            }
        } else {
            now.0 += 500_000;
        }
    }

    // Drain cleanly to idle.
    loop {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            if let Order::Write { rounds, .. } = &order && !expect_multi {
                assert_eq!(rounds.len(), 1, "seed {seed} ({label}): unexpected multi-chat write during drain");
            }
            verifier.check_order(&order, &live, seed);
            line.push_back(order);
        }
        let Some(order) = line.pop_front() else { break };
        now.0 += 30_000;
        for got in desk.done(order.piece(), answer(&order, &mut turn)) {
            if got.finish.is_some() {
                live.remove(&got.chat);
            }
        }
    }
    assert!(desk.is_idle(), "seed {seed} ({label}): desk not idle after drain");
    verifier.finish_check(seed);
    assert!(verifier.write_orders > 0, "seed {seed} ({label}): zero write orders");
    assert!(short_passed_long > 0, "seed {seed} ({label}): zero short questions beside long reads");
    assert!(departures > 0, "seed {seed} ({label}): zero departures");
    if expect_multi {
        assert!(verifier.multi_write_orders > 0 && max_write_chats >= 2, "seed {seed} ({label}): zero multi-chat writes");
    } else {
        assert_eq!(verifier.multi_write_orders, 0);
    }
    eprintln!(
        "{label} seed={seed}: orders={} write={} multi_write={} max_chats={} short_beside_long={} departures={} packets={}",
        verifier.total_orders,
        verifier.write_orders,
        verifier.multi_write_orders,
        max_write_chats,
        short_passed_long,
        departures,
        verifier.packets,
    );
}

#[test]
#[ignore = "round 2 joined hunt; run in 8 processes with HUNT_SEED and HUNT_ORDERS"]
fn hunt_joined_12() {
    let seed = env_u64("HUNT_SEED", 2027010100);
    let target = env_u64("HUNT_ORDERS", 4_000) as usize;
    let family = twelve_family(BALANCED_YP, false);
    let fit = family
        .fit(31_998u64 << 20, &Wishes { chats: Some(8), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    run_joined_hunt(&fit, seed, target, "joined-12-29", true);
}

#[test]
#[ignore = "round 2 joined hunt; run in 8 processes with HUNT_SEED and HUNT_ORDERS"]
fn hunt_joined_8() {
    let seed = env_u64("HUNT_SEED", 2027010110);
    let target = env_u64("HUNT_ORDERS", 4_000) as usize;
    if seed % 2 == 0 {
        let family = exl3_family(false);
        let fit = family
            .fit(32_290u64 << 20, &Wishes { chats: Some(4), longest: Some(Pos(65_536)), ..Wishes::default() })
            .unwrap();
        run_joined_hunt(&fit, seed, target, "joined-8-exl3", false);
    } else {
        let sizes_obj = config_obj();
        let sizes = pack::deepseek::Sizes::read(&sizes_obj).unwrap();
        let digest = include_str!("../tests/index.sha256").trim();
        let heads: Vec<_> = (0..8)
            .map(|r| {
                crate::Image::with_planes(&sizes, Rank::new(r, 8).unwrap())
                    .unwrap()
                    .reserved_head(sizes_obj.clone(), digest)
                    .unwrap()
            })
            .collect();
        let family = DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().using_processor(false);
        let fit = family
            .fit(33_775_157_248, &Wishes { chats: Some(4), longest: Some(Pos(131_072)), ..Wishes::default() })
            .unwrap();
        run_joined_hunt(&fit, seed, target, "joined-8-fp", false);
    }
}

#[test]
#[ignore = "round 2 joined hunt; run in 8 processes with HUNT_SEED and HUNT_ORDERS"]
fn hunt_joined_4() {
    let seed = env_u64("HUNT_SEED", 2027010120);
    let target = env_u64("HUNT_ORDERS", 4_000) as usize;
    let sizes_obj = config_obj();
    let sizes = pack::deepseek::Sizes::read(&sizes_obj).unwrap();
    let digest = include_str!("../tests/index.sha256").trim();
    let heads: Vec<_> = (0..4)
        .map(|r| {
            crate::Image::with_planes(&sizes, Rank::new(r, 4).unwrap())
                .unwrap()
                .reserved_head(sizes_obj.clone(), digest)
                .unwrap()
        })
        .collect();
    let family = DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap().using_processor(false);
    let fit = family
        .fit(33_775_157_248, &Wishes { chats: Some(4), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    run_joined_hunt(&fit, seed, target, "joined-4-fp", false);
}

/// Round 3 joined attack:
/// - wide 7..=8 row single-chat copies beside multi-chat writers on 12-card and 8-card EXL3
///   (verifies wide_single and multi_chats never collide on Multi buffers, rails, or mailboxes)
/// - a copy that breaks off (diverging words) while a long prompt is being read
/// - multi-chat rounds on 8-card EXL3 beside long reads (OverlapTwo) and short questions passing them
/// - departures (`desk.leave`) at every point (wide copies, multi-chat rounds, cutting, assisted reads).
fn run_r3_joined_hunt(fit: &Fit<Share, Policy>, seed: u64, target_orders: usize, label: &str) {
    use desk::{Drafts, Said};
    let mut rng = Rng::new(seed);
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let mut verifier = Verifier::new(&fit.parts);
    let mut now = Time(0);
    let mut turn = (seed % 1000) as u32;
    let mut line: VecDeque<Order> = VecDeque::new();
    let mut live: BTreeSet<ChatNo> = BTreeSet::new();
    let mut is_short: BTreeSet<ChatNo> = BTreeSet::new();
    let mut is_long: BTreeSet<ChatNo> = BTreeSet::new();

    #[derive(Clone)]
    struct CopyScript {
        prompt_len: usize,
        answer: Vec<Word>,
        delivered: usize,
        wide_seen: bool,
        broke_during_read: bool,
    }
    let mut scripts: HashMap<ChatNo, CopyScript> = HashMap::new();

    let mut wide_single_orders = 0usize;
    let mut wide_adjacent_multi = 0usize;
    let mut last_write_kind: Option<bool> = None; // Some(true) = wide_single, Some(false) = multi_chats
    let mut copy_breakoff_during_read = 0usize;
    let mut short_passed_long = 0usize;
    let mut departures = 0usize;
    let mut max_write_chats = 0usize;

    let make_plain = |rng: &mut Rng, len: usize, most: u32| -> Ask {
        let salt = rng.next() as u32;
        let prompt: Vec<Word> = (0..len)
            .map(|i| Word(10_000 + ((i as u32).wrapping_mul(7919).wrapping_add(salt.wrapping_mul(997))) % 100_000))
            .collect();
        Ask {
            question: Question { prompt: prompt.into(), most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        }
    };

    // Build a prompt + target answer that copies prompt[10..110], breaks off for 16 fresh words,
    // then copies prompt[120..220] so Desk's copy engine ramps into 7-8 row wide copy rounds
    // and also breaks off cleanly mid-copy.
    let make_copier = |rng: &mut Rng| -> (Ask, CopyScript) {
        let base = 200_000 + (rng.next() as u32 % 500) * 512;
        let prompt: Vec<Word> = (0..260u32).map(|i| Word(base + i)).collect();
        let mut answer = Vec::new();
        answer.extend_from_slice(&prompt[10..110]);
        for i in 0..16u32 {
            answer.push(Word(900_000 + (rng.next() as u32 % 50_000) + i));
        }
        answer.extend_from_slice(&prompt[120..220]);
        let most = answer.len() as u32;
        let ask = Ask {
            question: Question { prompt: prompt.into(), most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };
        (ask, CopyScript { prompt_len: 260, answer, delivered: 0, wide_seen: false, broke_during_read: false })
    };

    let long_lens: &[usize] = &[10_744, 12_288, 16_384, 24_576, 32_768];
    let short_lens: &[usize] = &[24, 64, 128, 384, 1024, 2047];
    let is_two_boards = fit.parts.len() == 8;
    let mut wave = 0usize;
    let mut wave_end = 0usize;
    let mut wide_inject_toggle = 0usize;

    while verifier.total_orders < target_orders {
        if desk.is_idle() && live.is_empty() && line.is_empty() {
            verifier.finish_check(seed);
            // Four distinct waves (~220 orders each, then drain) so every single interaction
            // is hit dozens of times per process:
            //  0: lone copier -> wide_single (7-8r) -> writer burst (wide_single <-> multi_chats)
            //  1: lone copier -> wide_single (7-8r) -> long prompt + short bypassers (copy break-off during read)
            //  2: lone long prompt -> assisted read (Overlap / OverlapTwo) + mid-turn arrival/leave
            //  3: multi-chat writer burst -> departures + late long reader + short bypass
            let phase = wave % 4;
            wave += 1;
            wave_end = verifier.total_orders + 220;
            if phase == 0 || phase == 1 {
                wide_inject_toggle = usize::from(phase == 0);
                let (ask, sc) = make_copier(&mut rng);
                let copier = desk.arrive(ask, now).unwrap();
                live.insert(copier);
                scripts.insert(copier, sc);
            } else if phase == 2 {
                now.0 += 70_000_000;
                let len = long_lens[rng.pick(long_lens.len())];
                let c = desk.arrive(make_plain(&mut rng, len, 8), now).unwrap();
                live.insert(c);
                is_long.insert(c);
            } else {
                let extra = (fit.settings.slots as usize).min(if is_two_boards { 4 } else { 6 });
                for _ in 0..extra {
                    let slen = short_lens[rng.pick(short_lens.len())];
                    let c = desk.arrive(make_plain(&mut rng, slen, 24), now).unwrap();
                    live.insert(c);
                    is_short.insert(c);
                }
            }
        }

        let mut issued = 0usize;
        let mut just_saw_wide = false;
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            desk.tidy();
            if let Order::Write { rounds, .. } = &order {
                max_write_chats = max_write_chats.max(rounds.len());
                if rounds.len() == 1 && rounds[0].rows.0 > 6 {
                    wide_single_orders += 1;
                    just_saw_wide = true;
                    if let Some(sc) = scripts.get_mut(&rounds[0].chat) {
                        sc.wide_seen = true;
                    }
                    if last_write_kind == Some(false) {
                        wide_adjacent_multi += 1;
                    }
                    last_write_kind = Some(true);
                } else if rounds.len() >= 2 {
                    if last_write_kind == Some(true) {
                        wide_adjacent_multi += 1;
                    }
                    last_write_kind = Some(false);
                }
            }
            if let Order::Read { chunks, .. } = &order
                && chunks.iter().any(|c| is_short.contains(&c.chat()))
                && live.iter().any(|c| is_long.contains(c))
            {
                short_passed_long += 1;
            }
            if let Order::Part { work, .. } = &order
                && work.iter().flatten().any(|w| is_short.contains(&w.chunk.chat))
                && live.iter().any(|c| is_long.contains(c))
            {
                short_passed_long += 1;
            }
            verifier.check_order(&order, &live, seed);
            line.push_back(order);
            issued += 1;
            if issued > 256 {
                panic!("seed {seed} ({label}): desk emitted >256 orders without completion");
            }
        }

        // Right after a lone copier emits a wide 7-8r copy round (so wide_single is LIVE in the pipeline!),
        // inject either a burst of writers (wide_single -> multi_chats) or a long prompt + short question
        // (wide_single -> copy break-off while somebody reads).
        let lone_copier_ramping = live.len() == 1
            && live.iter().next().is_some_and(|c| scripts.get(c).is_some_and(|s| !s.wide_seen));
        let draining_wave = verifier.total_orders >= wave_end;
        if just_saw_wide && live.len() == 1 && !draining_wave {
            if wide_inject_toggle == 0 {
                // Arrive a long prompt + a short question while the 8-row copy is in flight!
                let len = long_lens[rng.pick(long_lens.len())];
                if let Ok(lc) = desk.arrive(make_plain(&mut rng, len, 8), now) {
                    live.insert(lc);
                    is_long.insert(lc);
                }
                if let Ok(sc) = desk.arrive(make_plain(&mut rng, 128, 16), now) {
                    live.insert(sc);
                    is_short.insert(sc);
                }
            } else {
                // Arrive a burst of writers right behind the 8-row copy so multi_chats immediately shares the boards!
                let burst = (fit.settings.slots as usize).saturating_sub(1).min(if is_two_boards { 3 } else { 5 });
                for _ in 0..burst {
                    let slen = short_lens[rng.pick(short_lens.len())];
                    if let Ok(sc) = desk.arrive(make_plain(&mut rng, slen, 24), now) {
                        live.insert(sc);
                        is_short.insert(sc);
                    }
                }
            }
        } else if !lone_copier_ramping {
            // Normal mid-turn mutations: arrive short writers / long readers while within wave budget,
            // and cancel any live chat anywhere (including during wave drain).
            let action = rng.pick(100);
            if !draining_wave && live.len() < fit.settings.slots as usize + 1 && action < 14 {
                let kind = rng.pick(10);
                let has_long = live.iter().any(|c| is_long.contains(c));
                let cur_phase = (wave - 1) % 4;
                if (cur_phase == 1 || (cur_phase == 3 && verifier.total_orders > wave_end.saturating_sub(110)))
                    && kind < 3
                    && !has_long
                {
                    let len = long_lens[rng.pick(long_lens.len())];
                    if let Ok(c) = desk.arrive(make_plain(&mut rng, len, 10), now) {
                        live.insert(c);
                        is_long.insert(c);
                    }
                } else if cur_phase != 2 || verifier.assist_orders > 0 {
                    let n = 1 + rng.pick(if is_two_boards { 2 } else { 3 });
                    for _ in 0..n {
                        if live.len() > fit.settings.slots as usize {
                            break;
                        }
                        let slen = short_lens[rng.pick(short_lens.len())];
                        if let Ok(c) = desk.arrive(make_plain(&mut rng, slen, 20), now) {
                            live.insert(c);
                            is_short.insert(c);
                        }
                    }
                }
            } else if !live.is_empty() && action >= 90 {
                let idx = rng.pick(live.len());
                let gone = *live.iter().nth(idx).unwrap();
                if desk.leave(gone) {
                    live.remove(&gone);
                    is_short.remove(&gone);
                    is_long.remove(&gone);
                    scripts.remove(&gone);
                    departures += 1;
                }
            }
        }

        if let Some(at) = line
            .iter()
            .position(|o| matches!(o, Order::Guess { .. }))
            .or_else(|| (!line.is_empty()).then_some(0))
        {
            let order = line.remove(at).unwrap();
            now.0 += match order {
                Order::Write { .. } => 12_000,
                Order::Guess { .. } => 1_000,
                _ => 35_000,
            };
            let someone_reads = live.iter().any(|c| is_long.contains(c))
                || line.iter().any(|o| matches!(o, Order::Part { .. } | Order::Read { .. }));
            let said: Vec<Said> = match &order {
                Order::Write { rounds, .. } => rounds
                    .iter()
                    .map(|r| {
                        turn = turn.wrapping_add(1);
                        if let Some(sc) = scripts.get_mut(&r.chat) {
                            let at = (r.from.0 as usize).saturating_sub(sc.prompt_len);
                            // If someone is reading while this copier is wide (or right after a wide round),
                            // deliberately break the copy so we test mid-read copy break-off cleanly too.
                            let force_break = someone_reads && sc.wide_seen && !sc.broke_during_read;
                            let words = if force_break {
                                sc.broke_during_read = true;
                                copy_breakoff_during_read += 1;
                                vec![Word(987_654 + (turn % 100))]
                            } else if at < sc.delivered && at < sc.answer.len() && r.words[0] == sc.answer[at] {
                                let take = 1
                                    + r.words[1..]
                                        .iter()
                                        .zip(&sc.answer[at + 1..])
                                        .take_while(|(a, b)| a == b)
                                        .count();
                                let end = (at + 1 + take).min(sc.answer.len());
                                sc.answer[at + 1..end].to_vec()
                            } else {
                                vec![Word(888_000 + (turn % 500))]
                            };
                            let drafts = Drafts { words: vec![Word(999_999); 2], parents: vec![], chances: vec![] };
                            Said { words, logs: None, drafts }
                        } else {
                            // Mix 2-draft (3-row, shares on both 2 and 3 boards) and 5-draft (6-row, solo on 2 boards / 4+4 on 3 boards).
                            let n_drafts = if turn.is_multiple_of(5) { 5 } else { 2 };
                            let drafts = Drafts {
                                words: (0..n_drafts).map(|j| Word(2000 + (turn * 7 + j as u32) % 50_000)).collect(),
                                parents: vec![],
                                chances: vec![],
                            };
                            Said { words: vec![Word(3000 + turn % 50_000)], logs: None, drafts }
                        }
                    })
                    .collect(),
                Order::Guess { .. } => {
                    turn = turn.wrapping_add(1);
                    let drafts = Drafts {
                        words: vec![Word(999_999); 5],
                        parents: vec![],
                        chances: vec![desk::Chance::of(0.9).unwrap(); 5],
                    };
                    vec![Said { words: vec![], logs: None, drafts }]
                }
                _ => order
                    .answers()
                    .iter()
                    .map(|&chat| {
                        turn = turn.wrapping_add(1);
                        if let Some(sc) = scripts.get(&chat) {
                            let first = sc.answer[0];
                            let drafts = Drafts { words: vec![Word(999_999); 2], parents: vec![], chances: vec![] };
                            Said { words: vec![first], logs: None, drafts }
                        } else {
                            let n_drafts = if turn.is_multiple_of(3) { 5 } else { 2 };
                            let drafts = Drafts {
                                words: (0..n_drafts).map(|j| Word(2000 + (turn * 7 + j as u32) % 50_000)).collect(),
                                parents: vec![],
                                chances: vec![],
                            };
                            Said { words: vec![Word(3000 + turn % 50_000)], logs: None, drafts }
                        }
                    })
                    .collect(),
            };
            for got in desk.done(order.piece(), said) {
                if let Some(sc) = scripts.get_mut(&got.chat) {
                    sc.delivered += got.words.len();
                }
                if got.finish.is_some() {
                    live.remove(&got.chat);
                    is_short.remove(&got.chat);
                    is_long.remove(&got.chat);
                    scripts.remove(&got.chat);
                }
            }
        } else {
            now.0 += 500_000;
        }
    }

    // Drain cleanly to idle.
    loop {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            verifier.check_order(&order, &live, seed);
            line.push_back(order);
        }
        let Some(order) = line.pop_front() else { break };
        now.0 += 30_000;
        for got in desk.done(order.piece(), answer(&order, &mut turn)) {
            if got.finish.is_some() {
                live.remove(&got.chat);
                scripts.remove(&got.chat);
            }
        }
    }
    assert!(desk.is_idle(), "seed {seed} ({label}): desk not idle after drain");
    verifier.finish_check(seed);
    assert!(wide_single_orders > 0, "seed {seed} ({label}): zero wide_single (7-8r copy) orders");
    assert!(verifier.multi_write_orders > 0 && max_write_chats >= 2, "seed {seed} ({label}): zero multi-chat writes");
    assert!(wide_adjacent_multi > 0, "seed {seed} ({label}): wide_single and multi_chats never ran adjacent");
    assert!(copy_breakoff_during_read > 0, "seed {seed} ({label}): zero copy break-offs during a read");
    assert!(short_passed_long > 0, "seed {seed} ({label}): zero short questions beside long reads");
    assert!(departures > 0, "seed {seed} ({label}): zero departures");
    eprintln!(
        "{label} seed={seed}: orders={} wide_single={} multi_write={} adj={} break_read={} assist={} short_long={} dep={} packets={}",
        verifier.total_orders,
        wide_single_orders,
        verifier.multi_write_orders,
        wide_adjacent_multi,
        copy_breakoff_during_read,
        verifier.assist_orders,
        short_passed_long,
        departures,
        verifier.packets,
    );
}

#[test]
#[ignore = "round 3 joined hunt; run in 8 processes with HUNT_SEED and HUNT_ORDERS"]
fn hunt_r3_joined_12() {
    let seed = env_u64("HUNT_SEED", 2027010300);
    let target = env_u64("HUNT_ORDERS", 4_000) as usize;
    let family = twelve_family(BALANCED_YP, false);
    let fit = family
        .fit(31_998u64 << 20, &Wishes { chats: Some(8), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    run_r3_joined_hunt(&fit, seed, target, "r3-joined-12-29");
}

#[test]
#[ignore = "round 3 joined hunt; run in 8 processes with HUNT_SEED and HUNT_ORDERS"]
fn hunt_r3_joined_8_exl3() {
    let seed = env_u64("HUNT_SEED", 2027010310);
    let target = env_u64("HUNT_ORDERS", 4_000) as usize;
    let family = exl3_family(false);
    let fit = family
        .fit(32_290u64 << 20, &Wishes { chats: Some(4), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    run_r3_joined_hunt(&fit, seed, target, "r3-joined-8-exl3");
}

/// Verify that on 8-card EXL3 Board P (where `m.temp` holds both `CrewEight`/EXL3 scratch from
/// byte 524,288 and `finish_multi` drafter work/sift rooms from byte 0..~1,719,296), every
/// room written in `m.temp` has no intervening write between its write and its last read.
/// Also spoils a live room on purpose to prove the checker fails when a clobber occurs.
#[test]
fn exl3_board_p_multi_temp_lifetimes_never_clobber_live_values() {
    #[derive(Clone)]
    struct TempTouch {
        step: usize,
        door: &'static str,
        field: &'static str,
        how: Use,
        lo: u64,
        hi: u64,
    }

    #[derive(Clone, Debug)]
    struct LiveWrite {
        id: usize,
        step: usize,
        door: &'static str,
        field: &'static str,
        lo: u64,
        hi: u64,
        is_work: bool,
        first_read: Option<usize>,
        last_read: Option<usize>,
    }

    fn verify_temp_lifetimes(touches: &[TempTouch]) -> Result<Vec<LiveWrite>, String> {
        // Track exact byte-interval ownership across `m.temp` using a sorted disjoint interval map.
        // Every entry is (start, end, write_id).
        let mut writes: Vec<LiveWrite> = Vec::new();
        let mut map: Vec<(u64, u64, usize)> = Vec::new();

        let record_read = |map: &[(u64, u64, usize)], writes: &mut [LiveWrite], t: &TempTouch| -> Result<(), String> {
            let mut cursor = t.lo;
            for &(a, b, wid) in map {
                if b <= t.lo || a >= t.hi {
                    continue;
                }
                if a > cursor {
                    return Err(format!(
                        "step {} ({}.{}) read uninitialized m.temp[{}..{}]",
                        t.step, t.door, t.field, cursor, a
                    ));
                }
                let w = &mut writes[wid];
                if w.is_work {
                    return Err(format!(
                        "step {} ({}.{}) read m.temp[{}..{}] clobbered by Work step {} ({}.{})",
                        t.step,
                        t.door,
                        t.field,
                        a.max(t.lo),
                        b.min(t.hi),
                        w.step,
                        w.door,
                        w.field
                    ));
                }
                if w.step != t.step {
                    w.first_read = Some(w.first_read.map_or(t.step, |f| f.min(t.step)));
                    w.last_read = Some(w.last_read.map_or(t.step, |l| l.max(t.step)));
                }
                cursor = b.min(t.hi);
            }
            if cursor < t.hi {
                return Err(format!(
                    "step {} ({}.{}) read uninitialized m.temp[{}..{}]",
                    t.step, t.door, t.field, cursor, t.hi
                ));
            }
            Ok(())
        };

        let apply_write = |map: &mut Vec<(u64, u64, usize)>, lo: u64, hi: u64, wid: usize| {
            let mut next = Vec::with_capacity(map.len() + 2);
            let mut inserted = false;
            for &(a, b, old) in map.iter() {
                if b <= lo {
                    next.push((a, b, old));
                } else if a >= hi {
                    if !inserted {
                        next.push((lo, hi, wid));
                        inserted = true;
                    }
                    next.push((a, b, old));
                } else {
                    if a < lo {
                        next.push((a, lo, old));
                    }
                    if !inserted {
                        next.push((lo, hi, wid));
                        inserted = true;
                    }
                    if b > hi {
                        next.push((hi, b, old));
                    }
                }
            }
            if !inserted {
                next.push((lo, hi, wid));
            }
            *map = next;
        };

        // Group touches by step so reads within one launch see state before that launch's writes.
        let mut i = 0;
        while i < touches.len() {
            let step = touches[i].step;
            let mut j = i;
            while j < touches.len() && touches[j].step == step {
                j += 1;
            }
            for t in &touches[i..j] {
                if matches!(t.how, Use::In | Use::InOut) {
                    record_read(&map, &mut writes, t)?;
                }
            }
            for t in &touches[i..j] {
                if matches!(t.how, Use::Out | Use::InOut | Use::Work) {
                    let id = writes.len();
                    writes.push(LiveWrite {
                        id,
                        step: t.step,
                        door: t.door,
                        field: t.field,
                        lo: t.lo,
                        hi: t.hi,
                        is_work: matches!(t.how, Use::Work),
                        first_read: None,
                        last_read: None,
                    });
                    apply_write(&mut map, t.lo, t.hi, id);
                }
            }
            i = j;
        }
        // Double-check every live write's [step, last_read] interval against all later writes.
        for w in &writes {
            let Some(last) = w.last_read else { continue };
            for other in &writes {
                if other.step > w.step && other.step < last && other.lo < w.hi && other.hi > w.lo {
                    return Err(format!(
                        "write {} (step {} {}.{} [{}..{}]) clobbered before last read at step {} by step {} {}.{} [{}..{}]",
                        w.id, w.step, w.door, w.field, w.lo, w.hi, last, other.step, other.door, other.field, other.lo, other.hi
                    ));
                }
            }
        }
        Ok(writes)
    }

    let family = exl3_family(false);
    let fit = family
        .fit(32_290u64 << 20, &Wishes { chats: Some(4), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    let part = &fit.parts[4]; // Board P, rank 4
    let temp = part.m.temp;
    assert!(temp.bytes >= 2 * 1024 * 1024, "expected EXL3 Board P m.temp >= 2 MiB, got {}", temp.bytes);

    let mixes: &[(&str, &[u32])] = &[("2c_8r", &[4, 4]), ("3c_8r", &[3, 3, 2]), ("4c_8r", &[2, 2, 2, 2])];
    let mut last_touches = Vec::new();
    let mut saw_drafter_above_512k = false;

    for (idx, &(label, counts)) in mixes.iter().enumerate() {
        let rounds: Vec<desk::Round> = counts
            .iter()
            .enumerate()
            .map(|(c, &rc)| desk::Round {
                chat: ChatNo(1 + c as u64),
                slot: desk::SlotNo(c as u8),
                from: Pos(64 + 17 * c as u32),
                rows: Rows(rc),
                words: vec![Word(100 + c as u32); rc as usize],
                parents: vec![],
                scores: vec![],
                draw: Draw::Greedy,
                no: desk::RoundNo(1 + idx as u32),
                beside_prompt: false,
                pages: Default::default(),
                copies_on: false,
            })
            .collect();
        let order = Order::Write { piece: desk::PieceNo(1 + idx as u64), rounds };
        let shape = part.shape(&order);
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();

        let mut touches = Vec::new();
        for (step_idx, step) in steps.iter().enumerate() {
            let (door, all) = touches_strict(part, step);
            for (how, field, spot) in all {
                if spot.bytes > 0 && spot.on == temp.on && spot.at >= temp.at && spot.end() <= temp.end() {
                    let lo = spot.at - temp.at;
                    let hi = spot.end() - temp.at;
                    if door.starts_with("draft_") && hi > 524_288 {
                        saw_drafter_above_512k = true;
                    }
                    touches.push(TempTouch { step: step_idx, door, field, how, lo, hi });
                }
            }
        }
        let writes = verify_temp_lifetimes(&touches)
            .unwrap_or_else(|e| panic!("8c EXL3 board P {label} m.temp lifetime fault: {e}"));
        let live_readers = writes.iter().filter(|w| w.last_read.is_some()).count();
        assert!(live_readers > 0, "{label}: expected live m.temp producer->consumer rooms");
        eprintln!("=== 8c EXL3 board P {label}: {} m.temp writes ({live_readers} with later readers), 0 clobbers ===", writes.len());
        for w in writes.iter().filter(|w| w.last_read.is_some()) {
            eprintln!(
                "  step {:>3} {:<28} [{:>7}..{:>7}) -> read steps {:?}..={:?}",
                w.step,
                format!("{}.{}", w.door, w.field),
                w.lo,
                w.hi,
                w.first_read.unwrap(),
                w.last_read.unwrap(),
            );
        }
        last_touches = touches;
    }
    assert!(saw_drafter_above_512k, "expected finish_multi drafter rooms above m.temp + 524,288");

    // Planted fault: inject a Work scratch overwrite on a live value in m.temp (between writer and reader)
    // and verify the checker catches and names it.
    let clean = verify_temp_lifetimes(&last_touches).unwrap();
    let victim = clean
        .iter()
        .find(|w| !w.is_work && w.last_read.is_some_and(|r| r > w.step) && w.hi > 524_288)
        .or_else(|| clean.iter().find(|w| !w.is_work && w.last_read.is_some_and(|r| r > w.step)))
        .expect("expected a live multi-step m.temp value");
    let mut spoiled = last_touches.clone();
    // Insert a clobbering Work step right after `victim.step` (shifting later step indices by +1).
    for t in &mut spoiled {
        if t.step > victim.step {
            t.step += 1;
        }
    }
    let insert_at = spoiled.iter().position(|t| t.step > victim.step).unwrap_or(spoiled.len());
    spoiled.insert(
        insert_at,
        TempTouch {
            step: victim.step + 1,
            door: "spoiled_scratch",
            field: "clobber",
            how: Use::Work,
            lo: victim.lo,
            hi: (victim.lo + 4096).min(victim.hi),
        },
    );
    let err = verify_temp_lifetimes(&spoiled).expect_err("planted m.temp clobber was not caught");
    assert!(
        err.contains("spoiled_scratch.clobber"),
        "expected planted fault error naming spoiled_scratch.clobber, got: {err}"
    );
    eprintln!("PASS planted m.temp clobber caught: {err}");
}

/// Round 4 joined attack:
/// - joined drafter (`finish_multi`) directly behind and before single-chat rounds (`solo <-> multi`)
///   and wide 7-8r single-chat copies (`wide_single <-> multi`), verifying all shared drafter &
///   attention buffers (`m.temp`, `m.hidden`, `v.taps`, `v.chosen`, `Multi`, `MultiDraft`)
/// - a chat that ends (EOS or length), leaves (`desk.leave()`), or is brand-new in the same
///   multi-chat round (its rows of the joined launch belong to nobody)
/// - 1..=4 chats in every slot order / permutation
/// - mixes chats with empty `chances` (no chances in report yet) and populated `chances`.
fn run_r4_joined_hunt(fit: &Fit<Share, Policy>, seed: u64, target_orders: usize, label: &str) {
    use desk::{Chance, Drafts, Finish, Said};
    let mut rng = Rng::new(seed);
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let mut verifier = Verifier::new(&fit.parts);
    let mut now = Time(0);
    let mut turn = (seed % 1000) as u32;
    let mut line: VecDeque<Order> = VecDeque::new();
    let mut live: BTreeSet<ChatNo> = BTreeSet::new();
    let mut just_read: BTreeSet<ChatNo> = BTreeSet::new();
    let mut eos_chats: BTreeSet<ChatNo> = BTreeSet::new();
    let mut no_chance_chats: BTreeSet<ChatNo> = BTreeSet::new();

    #[derive(Clone)]
    struct CopyScript {
        prompt_len: usize,
        answer: Vec<Word>,
        delivered: usize,
        wide_seen: bool,
    }
    let mut scripts: HashMap<ChatNo, CopyScript> = HashMap::new();

    const EOS: Word = Word(999_001);
    let mut wide_single_orders = 0usize;
    let mut solo_write_orders = 0usize;
    let mut solo_adj_multi = 0usize;
    let mut wide_adj_multi = 0usize;
    let mut same_round_end_or_leave = 0usize;
    let mut same_round_new_chat = 0usize;
    let mut chat_counts_seen = [0usize; 5]; // 1..=4
    let mut slot_orders_seen: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut no_chance_multi_rounds = 0usize;
    let mut departures = 0usize;
    // Last write kind: 0 = solo(<=6r), 1 = wide_single(7-8r), 2 = multi(2..=4c)
    let mut last_write_kind: Option<u8> = None;
    let mut last_eight_kind: Option<bool> = None; // Some(true) = wide_single, Some(false) = multi

    let make_plain = |rng: &mut Rng, len: usize, most: u32, with_eos: bool| -> Ask {
        let salt = rng.next() as u32;
        let prompt: Vec<Word> = (0..len)
            .map(|i| Word(10_000 + ((i as u32).wrapping_mul(7919).wrapping_add(salt.wrapping_mul(997))) % 100_000))
            .collect();
        let ends: Vec<Word> = if with_eos { vec![EOS] } else { vec![] };
        Ask {
            question: Question { prompt: prompt.into(), most: Rows(most), ends: ends.into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        }
    };

    let make_copier = |rng: &mut Rng| -> (Ask, CopyScript) {
        let base = 200_000 + (rng.next() as u32 % 500) * 512;
        let prompt: Vec<Word> = (0..260u32).map(|i| Word(base + i)).collect();
        let mut answer = Vec::new();
        answer.extend_from_slice(&prompt[10..110]);
        for i in 0..16u32 {
            answer.push(Word(900_000 + (rng.next() as u32 % 50_000) + i));
        }
        answer.extend_from_slice(&prompt[120..220]);
        let most = answer.len() as u32;
        let ask = Ask {
            question: Question { prompt: prompt.into(), most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };
        (ask, CopyScript { prompt_len: 260, answer, delivered: 0, wide_seen: false })
    };

    let is_two_boards = fit.parts.len() == 8;
    let short_lens: &[usize] = &[24, 48, 96, 192, 512];
    let mut wave = 0usize;
    let mut wave_end = 0usize;

    while verifier.total_orders < target_orders {
        if desk.is_idle() && live.is_empty() && line.is_empty() {
            verifier.finish_check(seed);
            // 4 waves (~200 orders each):
            //  0: lone copier -> wide_single (7-8r) -> writer burst (wide_single <-> multi_chats)
            //  1: single writer (solo <=6r) -> writer burst (solo <-> multi_chats sharing drafter buffers)
            //  2: 4..=6 writers with short/EOS chats + no-chance chats + mid-round arrivals/departures
            //     (same-round end/leave/new chat, all chat counts 1..=4 and slot permutations)
            //  3: 4..=6 writers with staggered prompt lengths so chats finish reading and join active multi rounds
            let phase = wave % 4;
            wave += 1;
            wave_end = verifier.total_orders + 200;
            if phase == 0 {
                let (ask, sc) = make_copier(&mut rng);
                let c = desk.arrive(ask, now).unwrap();
                live.insert(c);
                scripts.insert(c, sc);
            } else if phase == 1 {
                let c = desk.arrive(make_plain(&mut rng, 48, 28, false), now).unwrap();
                live.insert(c);
            } else {
                let n = (fit.settings.slots as usize).min(if is_two_boards { 4 } else { 6 });
                for k in 0..n {
                    let slen = if phase == 3 { 32 + k * 256 } else { short_lens[rng.pick(short_lens.len())] };
                    let most = if k == 0 { 2 + rng.pick(3) as u32 } else { 14 + rng.pick(18) as u32 };
                    let with_eos = k == 1;
                    let c = desk.arrive(make_plain(&mut rng, slen, most, with_eos), now).unwrap();
                    live.insert(c);
                    if with_eos {
                        eos_chats.insert(c);
                    }
                    if k % 2 == 0 {
                        no_chance_chats.insert(c);
                    }
                }
            }
        }

        let mut issued = 0usize;
        let mut just_saw_wide = false;
        let mut just_saw_solo = false;
        let mut multi_to_leave: Option<ChatNo> = None;
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            desk.tidy();
            if let Order::Write { rounds, .. } = &order {
                let k = rounds.len();
                if k <= 4 {
                    chat_counts_seen[k] += 1;
                }
                if k >= 2 {
                    let slots: Vec<u8> = rounds.iter().map(|r| r.slot.0).collect();
                    slot_orders_seen.insert(slots);
                    if rounds.iter().any(|r| just_read.contains(&r.chat)) {
                        same_round_new_chat += 1;
                    }
                    if rounds.iter().any(|r| no_chance_chats.contains(&r.chat)) {
                        no_chance_multi_rounds += 1;
                    }
                    if last_write_kind == Some(0) {
                        solo_adj_multi += 1;
                    }
                    if last_eight_kind == Some(true) {
                        wide_adj_multi += 1;
                    }
                    last_write_kind = Some(2);
                    last_eight_kind = Some(false);
                    if multi_to_leave.is_none() && rng.pick(12) == 0 {
                        multi_to_leave = Some(rounds[rng.pick(rounds.len())].chat);
                    }
                } else if rounds[0].rows.0 > 6 {
                    wide_single_orders += 1;
                    just_saw_wide = true;
                    if let Some(sc) = scripts.get_mut(&rounds[0].chat) {
                        sc.wide_seen = true;
                    }
                    if last_eight_kind == Some(false) {
                        wide_adj_multi += 1;
                    }
                    last_write_kind = Some(1);
                    last_eight_kind = Some(true);
                } else {
                    solo_write_orders += 1;
                    just_saw_solo = true;
                    if last_write_kind == Some(2) {
                        solo_adj_multi += 1;
                    }
                    last_write_kind = Some(0);
                }
            }
            verifier.check_order(&order, &live, seed);
            line.push_back(order);
            issued += 1;
            if issued > 256 {
                panic!("seed {seed} ({label}): desk emitted >256 orders without completion");
            }
        }

        // Leave a chat mid-flight while it is inside a multi-chat round so its rows belong to nobody.
        if let Some(victim) = multi_to_leave && live.contains(&victim) && desk.leave(victim) {
            live.remove(&victim);
            just_read.remove(&victim);
            eos_chats.remove(&victim);
            no_chance_chats.remove(&victim);
            scripts.remove(&victim);
            departures += 1;
            same_round_end_or_leave += 1;
        }

        let lone_copier_ramping = live.len() == 1
            && live.iter().next().is_some_and(|c| scripts.get(c).is_some_and(|s| !s.wide_seen));
        let draining_wave = verifier.total_orders >= wave_end;

        if (just_saw_wide || (just_saw_solo && !lone_copier_ramping)) && live.len() == 1 && !draining_wave {
            // Immediately inject a writer burst right behind a lone wide copy or solo write so
            // multi_chats runs directly behind it on the same drafter buffers!
            let burst = (fit.settings.slots as usize).saturating_sub(1).min(if is_two_boards { 3 } else { 5 });
            for k in 0..burst {
                let slen = short_lens[rng.pick(short_lens.len())];
                let most = if k == 0 { 3 } else { 18 + rng.pick(12) as u32 };
                let with_eos = k == 1;
                if let Ok(sc) = desk.arrive(make_plain(&mut rng, slen, most, with_eos), now) {
                    live.insert(sc);
                    if with_eos {
                        eos_chats.insert(sc);
                    }
                    if k % 2 == 0 {
                        no_chance_chats.insert(sc);
                    }
                }
            }
        } else if !lone_copier_ramping {
            let action = rng.pick(100);
            if !draining_wave && live.len() < fit.settings.slots as usize && action < 22 {
                let slen = short_lens[rng.pick(short_lens.len())];
                let with_eos = rng.pick(3) == 0;
                let most = if rng.pick(4) == 0 { 2 + rng.pick(3) as u32 } else { 12 + rng.pick(16) as u32 };
                if let Ok(c) = desk.arrive(make_plain(&mut rng, slen, most, with_eos), now) {
                    live.insert(c);
                    if with_eos {
                        eos_chats.insert(c);
                    }
                    if rng.pick(2) == 0 {
                        no_chance_chats.insert(c);
                    }
                }
            } else if !live.is_empty() && action >= 91 {
                let idx = rng.pick(live.len());
                let gone = *live.iter().nth(idx).unwrap();
                if desk.leave(gone) {
                    live.remove(&gone);
                    just_read.remove(&gone);
                    eos_chats.remove(&gone);
                    no_chance_chats.remove(&gone);
                    scripts.remove(&gone);
                    departures += 1;
                }
            }
        }

        if let Some(at) = line
            .iter()
            .position(|o| matches!(o, Order::Guess { .. }))
            .or_else(|| (!line.is_empty()).then_some(0))
        {
            let order = line.remove(at).unwrap();
            now.0 += match order {
                Order::Write { .. } => 12_000,
                Order::Guess { .. } => 1_000,
                _ => 25_000,
            };
            let is_multi_order = matches!(&order, Order::Write { rounds, .. } if rounds.len() >= 2);
            let make_drafts = |chat: ChatNo, turn: u32, n_drafts: usize, force_chances: bool| -> Drafts {
                let words: Vec<Word> = (0..n_drafts).map(|j| Word(2000 + (turn * 7 + j as u32) % 50_000)).collect();
                let chances = if force_chances || !no_chance_chats.contains(&chat) {
                    (0..n_drafts)
                        .map(|j| Chance::of(0.85f32.powi(j as i32 + 1)).unwrap())
                        .collect()
                } else {
                    vec![]
                };
                Drafts { words, parents: vec![], chances }
            };
            let said: Vec<Said> = match &order {
                Order::Write { rounds, .. } => rounds
                    .iter()
                    .map(|r| {
                        turn = turn.wrapping_add(1);
                        just_read.remove(&r.chat);
                        if let Some(sc) = scripts.get_mut(&r.chat) {
                            let at = (r.from.0 as usize).saturating_sub(sc.prompt_len);
                            let words = if at < sc.delivered && at < sc.answer.len() && r.words[0] == sc.answer[at] {
                                let take = 1
                                    + r.words[1..]
                                        .iter()
                                        .zip(&sc.answer[at + 1..])
                                        .take_while(|(a, b)| a == b)
                                        .count();
                                let end = (at + 1 + take).min(sc.answer.len());
                                sc.answer[at + 1..end].to_vec()
                            } else {
                                vec![Word(888_000 + (turn % 500))]
                            };
                            Said { words, logs: None, drafts: make_drafts(r.chat, turn, 2, false) }
                        } else {
                            // End EOS chats inside a multi-chat round so sibling rows stay isolated.
                            let hit_eos = eos_chats.contains(&r.chat) && is_multi_order && turn.is_multiple_of(3);
                            let word = if hit_eos { EOS } else { Word(3000 + turn % 50_000) };
                            // Vary draft widths (1, 2, 3, 5) to exercise 2c, 3c, and 4c rounds + solo writes.
                            let n_drafts = if is_two_boards {
                                match turn % 5 {
                                    0..=2 => 1,
                                    3 => 2,
                                    _ => 5,
                                }
                            } else {
                                match turn % 6 {
                                    0 | 3 => 1,
                                    1 | 2 => 2,
                                    4 => 3,
                                    _ => 5,
                                }
                            };
                            Said { words: vec![word], logs: None, drafts: make_drafts(r.chat, turn, n_drafts, false) }
                        }
                    })
                    .collect(),
                Order::Guess { .. } => {
                    turn = turn.wrapping_add(1);
                    let drafts = Drafts {
                        words: vec![Word(999_999); 5],
                        parents: vec![],
                        chances: vec![Chance::of(0.9).unwrap(); 5],
                    };
                    vec![Said { words: vec![], logs: None, drafts }]
                }
                _ => order
                    .answers()
                    .iter()
                    .map(|&chat| {
                        turn = turn.wrapping_add(1);
                        just_read.insert(chat);
                        if let Some(sc) = scripts.get(&chat) {
                            Said { words: vec![sc.answer[0]], logs: None, drafts: make_drafts(chat, turn, 2, false) }
                        } else {
                            let n_drafts = if turn.is_multiple_of(2) { 1 } else { 2 };
                            Said { words: vec![Word(3000 + turn % 50_000)], logs: None, drafts: make_drafts(chat, turn, n_drafts, false) }
                        }
                    })
                    .collect(),
            };
            for got in desk.done(order.piece(), said) {
                if let Some(sc) = scripts.get_mut(&got.chat) {
                    sc.delivered += got.words.len();
                }
                if let Some(fin) = got.finish {
                    if is_multi_order && matches!(fin, Finish::EndWord(_) | Finish::Length) {
                        same_round_end_or_leave += 1;
                    }
                    live.remove(&got.chat);
                    just_read.remove(&got.chat);
                    eos_chats.remove(&got.chat);
                    no_chance_chats.remove(&got.chat);
                    scripts.remove(&got.chat);
                }
            }
        } else {
            now.0 += 500_000;
        }
    }

    // Drain cleanly to idle.
    loop {
        while let Some(Command::Pass(order)) = desk.next_pipeline(now) {
            verifier.check_order(&order, &live, seed);
            line.push_back(order);
        }
        let Some(order) = line.pop_front() else { break };
        now.0 += 30_000;
        for got in desk.done(order.piece(), answer(&order, &mut turn)) {
            if got.finish.is_some() {
                live.remove(&got.chat);
                scripts.remove(&got.chat);
            }
        }
    }
    assert!(desk.is_idle(), "seed {seed} ({label}): desk not idle after drain");
    verifier.finish_check(seed);
    assert!(wide_single_orders > 0, "seed {seed} ({label}): zero wide_single orders");
    assert!(solo_write_orders > 0, "seed {seed} ({label}): zero solo write orders");
    assert!(verifier.multi_write_orders > 0, "seed {seed} ({label}): zero multi-chat writes");
    assert!(solo_adj_multi > 0, "seed {seed} ({label}): solo and multi never ran adjacent");
    assert!(wide_adj_multi > 0, "seed {seed} ({label}): wide_single and multi never ran adjacent");
    assert!(same_round_end_or_leave > 0, "seed {seed} ({label}): zero chats ended/left inside a multi round");
    assert!(same_round_new_chat > 0, "seed {seed} ({label}): zero new chats joined a multi round");
    assert!(no_chance_multi_rounds > 0, "seed {seed} ({label}): zero no-chance chats in multi rounds");
    assert!(chat_counts_seen[1] > 0 && chat_counts_seen[2] > 0, "seed {seed} ({label}): counts={chat_counts_seen:?}");
    assert!(slot_orders_seen.len() >= 4, "seed {seed} ({label}): too few slot permutations: {}", slot_orders_seen.len());
    eprintln!(
        "{label} seed={seed}: orders={} solo={} wide={} multi={} solo_adj={} wide_adj={} end_leave={} new_in_multi={} no_chance={} counts={:?} perms={} dep={} packets={}",
        verifier.total_orders,
        solo_write_orders,
        wide_single_orders,
        verifier.multi_write_orders,
        solo_adj_multi,
        wide_adj_multi,
        same_round_end_or_leave,
        same_round_new_chat,
        no_chance_multi_rounds,
        &chat_counts_seen[1..],
        slot_orders_seen.len(),
        departures,
        verifier.packets,
    );
}

#[test]
#[ignore = "round 4 joined hunt; run in 8 processes with HUNT_SEED and HUNT_ORDERS"]
fn hunt_r4_joined_12() {
    let seed = env_u64("HUNT_SEED", 2027010400);
    let target = env_u64("HUNT_ORDERS", 4_000) as usize;
    let family = twelve_family(BALANCED_YP, false);
    let fit = family
        .fit(31_998u64 << 20, &Wishes { chats: Some(8), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    run_r4_joined_hunt(&fit, seed, target, "r4-joined-12-29");
}

#[test]
#[ignore = "round 4 joined hunt; run in 8 processes with HUNT_SEED and HUNT_ORDERS"]
fn hunt_r4_joined_8_exl3() {
    let seed = env_u64("HUNT_SEED", 2027010410);
    let target = env_u64("HUNT_ORDERS", 4_000) as usize;
    let family = exl3_family(false);
    let fit = family
        .fit(32_290u64 << 20, &Wishes { chats: Some(4), longest: Some(Pos(65_536)), ..Wishes::default() })
        .unwrap();
    run_r4_joined_hunt(&fit, seed, target, "r4-joined-8-exl3");
}
