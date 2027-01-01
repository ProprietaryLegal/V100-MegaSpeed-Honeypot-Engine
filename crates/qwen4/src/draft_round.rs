// SPDX-License-Identifier: Apache-2.0
//! The IncoAI block. The target head,
// embeddings and the target's idle pass buffers are shared.
use super::{Draft, OFFSET, Planes, Sheet, pick::Pick, together::Together};
use crate::{Batch, End, Shape, memory::Memory, mesh::{Mesh, One}, round::Drafter};
use doors::{On, draft as d, links, multiply::HalfRows, norm::Rms};
use model::{Lay, Spot, Step};
use pack::{Head, Rank, qwen4::draft::{INCOAI, Shape as DraftShape}};

const H: i32 = 2048;
const V: i32 = 248320;
const M: i32 = 6144;
pub(super) const RINGS: u8 = 4;

// MEASURED 2026-12-29, V100 185 W, 28 paired public prompts at T=0 and
// T=1, one run. Fit the even prompts only. See test/incoai_fit.py.
const SHARP: f32 = 0.725370;
const LUCK: f32 = 0.422882;
const TAIL: f32 = 0.249645;
const MISS: f32 = 0.518954;
const WARM: f32 = 0.468835;
const DEEPER: f32 = 0.285616;
const KV: u64 = super::SLOTS as u64 * 256 * 2;

pub(super) struct Work {
    weights: Planes,
    layers: Layers,
    common: Spot,
    window: Spot,
}

/// How the five layers and the head run.
enum Layers {
    Together(Together, Pick),
    Apart(Apart),
}

struct Apart {
    projected: Spot,
    selected: Option<Spot>,
    partial: Spot,
    ids: Spot,
    scores: Spot,
    edges: Spot,
    peers: Option<Peers>,
    past: Spot,
    delta: Spot,
    sums: Spot,
    gate_up: Spot,
    product: Spot,
    restore: Spot,
    /// Between several cards: a card's own part of a product, and for so many writers how all cards' parts are gathered.
    local: Option<Spot>,
    orders: Vec<Order>,
}

struct Peers {
    rank: Rank,
    boxes: Vec<Spot>,
    stride: i32,
    before: Spot,
    after: Spot,
}

struct Order {
    single: Spot,
    paired: Spot,
    kvq: Spot,
}

impl Peers {
    fn table(&self, rows: i32, entries: i32, width: i32, word: Spot, shard: Spot, output: Spot) -> Step {
        let cards = self.rank.count() as i32;
        links::Table {
            rank: self.rank.index() as i32,
            cards,
            stride: self.stride,
            box0: self.boxes[0],
            box1: self.boxes[1],
            box2: self.boxes.get(2).copied(),
            box3: self.boxes.get(3).copied(),
            rows,
            width,
            entries,
            words: cards * entries,
            word,
            shard,
            output,
        }
        .into()
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn block(
    weights: Planes,
    shape: DraftShape,
    lay: &mut Lay,
    kept: &mut Vec<Spot>,
    head: &Head,
    steps: i32,
    chats: u8,
    fixed: &mut Vec<(Spot, Vec<u8>)>,
) -> Result<Work, String> {
    let (rank, together) = (head.rank, Mesh::by_letters(head) || One::by_letters(head));
    if !together && shape != INCOAI {
        return Err("ten-tap four-KV drafter requires one or four FP16 cards".into());
    }
    let capacity = (steps + 1) * i32::from(chats);
    let cards = rank.count() as i32;
    let peers = (cards > 1 && !together).then(|| {
        // The most that a card sends at once is its gates and ups for all rows.
        let stride = capacity * 2 * M * 2;
        let slots = lay.fit(links::Table::box0_bytes(cards, stride));
        let boxes: Vec<_> =
            (0..rank.count()).map(|i| Spot { on: if i == rank.index() { On::Here } else { On::Peer(i as u8) }, ..slots }).collect();
        kept.extend(boxes.iter().copied());
        Peers { rank, boxes, stride, before: lay.take((capacity * 16 * 512) as u64), after: lay.take((capacity * 16 * 512) as u64) }
    });
    let layers = if together {
        let together = Together::new(rank, shape, &weights, lay, fixed)?;
        kept.extend(together.kept(rank));
        Layers::Together(together, Pick::new(rank, lay, fixed, kept))
    } else {
        let sums = if chats == 1 {
            d::Causal::sums_bytes(steps + 1)
        } else {
            d::QwenRings::sums_bytes(i32::from(chats.min(RINGS)), steps + 1)
        };
        Layers::Apart(Apart {
            local: peers.as_ref().map(|p| lay.take((p.stride / cards) as u64)),
            orders: if peers.is_some() { orders(lay, fixed, cards, steps, chats) } else { Vec::new() },
            past: lay.take(capacity as u64 * 2048 * 4),
            delta: lay.take(capacity as u64 * 512 * 2),
            sums: lay.fit(sums),
            gate_up: lay.take(capacity as u64 * 2 * M as u64 * 2),
            product: lay.take(capacity as u64 * M as u64 * 2),
            restore: lay.take(capacity as u64 * 4),
            peers,
            projected: lay.take(capacity as u64 * 256 * 2),
            selected: (rank.count() == 4).then(|| lay.fit(d::QwenScreen::selected_bytes(steps * i32::from(chats)))),
            partial: lay.fit(d::SizedLists::partial_bytes(7)),
            ids: lay.take((capacity * 16 * 4) as u64),
            scores: lay.take((capacity * 16 * 4) as u64),
            edges: lay.fit(d::SizedEdges::edges_bytes(1, steps)),
        })
    };
    Ok(Work { weights, layers, common: lay.take(32), window: lay.take(32) })
}

/// For one writer, two, and so on: where in the boxes the parts of each product stand.
fn orders(lay: &mut Lay, fixed: &mut Vec<(Spot, Vec<u8>)>, cards: i32, steps: i32, chats: u8) -> Vec<Order> {
    // Each card wrote [row, side, stripe]. Gather [side, row, rank, stripe]
    // so even the two halves of the MLP change hands in a single meeting.
    let mut store = |ids: Vec<i32>| {
        let spot = lay.take(4 * ids.len() as u64);
        fixed.push((spot, ids.into_iter().flat_map(i32::to_le_bytes).collect()));
        spot
    };
    let order = |rows: i32, sides: i32| {
        let mut ids = Vec::with_capacity((rows * cards * sides) as usize);
        for side in 0..sides {
            for row in 0..rows {
                for card in 0..cards {
                    ids.push((card * rows + row) * sides + side);
                }
            }
        }
        ids
    };
    (1..=i32::from(chats))
        .map(|n| {
            let rows = (steps + 1) * n;
            // Each local row holds K, V, then its Q stripes. Gather Q
            // from every card, then take one copy of each replicated K,V.
            let stripes = 8 / cards;
            let at = |card, row| (card * rows + row) * (2 + stripes);
            let mut kvq = Vec::with_capacity(10 * rows as usize);
            for row in 0..rows {
                for stripe in 0..8 {
                    kvq.push(at(stripe / stripes, row) + 2 + stripe % stripes);
                }
            }
            for side in 0..2 {
                for row in 0..rows {
                    kvq.push(at(row % cards, row) + side);
                }
            }
            Order { single: store(order(rows, 1)), paired: store(order(rows, 2)), kvq: store(kvq) }
        })
        .collect()
}

fn matrix(list: &mut Vec<Step>, size: (i32, i32, i32), input: Spot, matrix: Spot, output: Spot) {
    let (rows, width, columns) = size;
    // MEASURED V100, 185 W, 2026-12-29, three series of 21 runs.
    // At 16 rows, 256/512/1024 columns took 12/13/19 us as two strips
    // versus 24 us as a panel. Gate/up and down were faster whole.
    if width == H && columns <= 1024 && (9..=16).contains(&rows) {
        for (first, n) in [(0, 8), (8, rows - 8)] {
            let part = |s: Spot, width: i32| s.part((first * width * 2) as u64, (n * width * 2) as u64);
            let input = part(input, width);
            let output = part(output, columns);
            list.push(HalfRows { rows: n, width, columns, input, matrix, output }.into());
        }
    } else {
        list.push(HalfRows { rows, width, columns, input, matrix, output }.into());
    }
}

fn dense(list: &mut Vec<Step>, draft: &Draft, size: (i32, i32, i32), input: Spot, weight: Spot, output: Spot) {
    match draft.panels {
        Some(p) => list.push((p.project)(size, input, weight, None, false, output)),
        None => matrix(list, size, input, weight, output),
    }
}

fn kv(ring: Spot, layer: usize, kv_width: usize) -> (Spot, Spot) {
    let plane = super::SLOTS as u64 * kv_width as u64 * 2;
    let offset = layer as u64 * 2 * plane;
    (ring.part(offset, plane), ring.part(offset + plane, plane))
}

pub(super) struct Writer<'a> {
    pub slot: usize,
    sheet: &'a Sheet,
    pub picks: i32,
    reply: Spot,
}

impl Writer<'_> {
    fn anchor(&self) -> Spot {
        if self.picks > 1 { self.sheet.anchor } else { self.reply }
    }

    fn extra(&self) -> Option<Spot> {
        (self.picks > 1).then_some(self.sheet.extra)
    }
}

fn slice(spot: Spot, i: usize, rows: i32, bytes: u64) -> Spot {
    let size = rows as u64 * bytes;
    spot.part(i as u64 * size, size)
}

impl Work {
    fn history(&self, list: &mut Vec<Step>, m: &Memory, draft: &Draft, shapes: &[Shape], taps: Spot) {
        let w = &m.work;
        let weights = &self.weights;
        let rows = (taps.bytes / draft.shape.tap_bytes()) as i32;
        if let Layers::Together(together, _) = &self.layers
            && shapes.iter().all(|shape| shape.rows() <= super::together::ROWS as usize)
        {
            list.extend(together.keep(m, draft, weights, shapes, taps));
            return;
        }
        if draft.panels.is_some() {
            dense(list, draft, (rows, H * draft.shape.taps.len() as i32, H), taps, weights["fc.weight"], w.hidden);
        } else if draft.shape.taps.len() == 10 {
            list.push(d::HalfFeaturesTen { rows, hidden: H, taps, weight: weights["fc.weight"], output: w.hidden }.into());
        } else {
            list.push(d::HalfFeatures { rows, hidden: H, taps, weight: weights["fc.weight"], output: w.hidden }.into());
        }
        list.push(
            Rms { rows, width: H, eps: 1e-6, gemma: false, input: w.hidden, weight: weights["hidden_norm.weight"], output: w.result }
                .into(),
        );
        // All five layers project the same normalized taps. The target's
        // unused residual streams have room for all ten planes at once.
        let together = draft.shape.kv_heads == 2 && draft.peers && draft.panels.is_none() && rows <= 16;
        if together {
            let pair = |i| weights[&format!("layers.{i}.self_attn.kvq.weight")].part(0, 2 * 256 * 2048 * 2);
            list.push(
                d::QwenHistory {
                    rows,
                    input: w.result,
                    layer0: pair(0),
                    layer1: pair(1),
                    layer2: pair(2),
                    layer3: pair(3),
                    layer4: pair(4),
                    output: w.wide,
                }
                .into(),
            );
        }
        let kv_width = draft.shape.kv_width();
        let row_bytes = (kv_width * 2) as u64;
        for i in 0..5 {
            let attn = |name| weights[&format!("layers.{i}.self_attn.{name}.weight")];
            let (k, v) = if together {
                (slice(w.wide, 2 * i, rows, row_bytes), slice(w.wide, 2 * i + 1, rows, row_bytes))
            } else {
                dense(list, draft, (rows, H, kv_width as i32), w.result, attn("k_proj"), w.projected);
                dense(list, draft, (rows, H, kv_width as i32), w.result, attn("v_proj"), w.seen);
                (w.projected, w.seen)
            };
            let mut offset = 0;
            for &shape in shapes {
                let s = &draft.sheets[shape.slot];
                let (keys, values) = kv(s.ring, i, kv_width);
                let rows = shape.rows().min(super::WINDOW as usize) as i32;
                let bytes = rows as u64 * row_bytes;
                let path = (shape.end == End::Verify && rows > 1).then_some(s.path);
                let step: Step = if draft.shape.kv_heads == 4 {
                    d::DenseKeepFour {
                        rows,
                        first: s.first,
                        path,
                        angles: s.angles,
                        weight: attn("k_norm"),
                        k: k.part(offset, bytes),
                        v: v.part(offset, bytes),
                        keys,
                        values,
                    }
                    .into()
                } else {
                    d::DenseKeep {
                        rows,
                        first: s.first,
                        path,
                        angles: s.angles,
                        weight: attn("k_norm"),
                        k: k.part(offset, bytes),
                        v: v.part(offset, bytes),
                        keys,
                        values,
                    }
                    .into()
                };
                list.push(step);
                offset += bytes;
            }
        }
    }
}

impl Work {
    pub fn together(&self) -> Option<&Together> {
        match &self.layers {
            Layers::Together(together, _) => Some(together),
            Layers::Apart(_) => None,
        }
    }

    pub(super) fn pick(&self) -> Option<Pick> {
        match &self.layers {
            Layers::Together(_, pick) => Some(*pick),
            Layers::Apart(_) => None,
        }
    }

    pub fn run(&self, list: &mut Vec<Step>, m: &Memory, draft: &Draft, batch: &Batch) {
        let mut writers = Vec::new();
        for &shape in &batch.0 {
            let slot = shape.slot;
            let sheet = &draft.sheets[slot];
            let target = &m.sheets[slot];
            let reply = m.reply(slot);
            let picks = shape.asking() as i32;
            if picks > 1 {
                list.push(
                    d::Follow {
                        rows: picks,
                        chats: 1,
                        picks,
                        requests: sheet.request,
                        word: target.words,
                        family: sheet.family,
                        best: reply,
                        common: target.places,
                        window: sheet.places,
                        path: sheet.path,
                        from_common: self.common,
                        from_window: self.window,
                        anchor: sheet.anchor,
                        extra: sheet.extra,
                    }
                    .into(),
                );
            }
            if picks > 0 && shape.drafter == Drafter::Guesses {
                writers.push(Writer { slot, sheet, picks, reply });
            }
        }
        // Replayed identical prompts already restored `s.ring` from `s.saved` (through `end`), so skip `history`.
        if batch.0.iter().all(|s| matches!(s.end, End::Replay { .. })) {
            for shape in &batch.0 {
                if matches!(shape.end, End::Replay { save: true }) {
                    let s = &draft.sheets[shape.slot];
                    list.push(Step::Copy { to: s.saved, from: s.ring });
                }
            }
        } else if (draft.peers || self.together().is_some()) && batch.0.iter().all(|s| s.end == End::Verify) {
            let taps = draft.taps.part(0, batch.rows() as u64 * draft.shape.tap_bytes());
            self.history(list, m, draft, &batch.0, taps);
        } else {
            let mut first = 0;
            for shape in &batch.0 {
                if shape.drafter != Drafter::Rests {
                    self.history(list, m, draft, std::slice::from_ref(shape), draft.window(*shape, first));
                }
                if matches!(shape.end, End::Prompt { save: true, .. }) {
                    let s = &draft.sheets[shape.slot];
                    list.push(Step::Copy { to: s.saved, from: s.ring });
                } else if let End::Waypoint { bank } = shape.end {
                    let s = &draft.sheets[shape.slot];
                    list.push(Step::Copy { to: draft.waypoint_ring(usize::from(bank)), from: s.ring });
                }
                first += shape.rows() as u64;
            }
        }
        if writers.is_empty() {
            return;
        }
        let steps = batch
            .0
            .iter()
            .find(|s| s.drafter == Drafter::Guesses && s.asking() > 0)
            .map_or(draft.steps, |s| if s.guesses == 0 { draft.steps } else { i32::from(s.guesses) });
        match &self.layers {
            Layers::Together(together, pick) => {
                list.extend(together.steps(m, draft, &writers, steps + 1));
                pick.run(list, m, draft, &writers, steps);
            }
            Layers::Apart(apart) => {
                self.apart(apart, list, m, draft, &writers);
                apart.head(list, m, draft, &writers, draft.steps);
            }
        }
    }

    fn apart(&self, apart: &Apart, list: &mut Vec<Step>, m: &Memory, draft: &Draft, writers: &[Writer<'_>]) {
        let w = &m.work;
        let weights = &self.weights;
        let chats = writers.len() as i32;
        let block = draft.steps + 1;
        let rows = block * chats;
        // On four cards seen holds only 1024 halves per row. The target
        // has finished with all four residual streams before we start.
        let q = slice(w.wide, 0, rows, 4096);
        let k = slice(w.wide, 8, rows, 512);
        let v = slice(w.wide, 9, rows, 512);
        let share = |list: &mut Vec<Step>, p: &Peers, (width, columns), (pieces, stripe, order), input, matrix, output| {
            let local = apart.local.expect("several cards have a place for their own part");
            if rows <= 16 && draft.panels.is_none() {
                list.push(
                    links::QwenProject {
                        rank: p.rank.index() as i32,
                        cards: p.rank.count() as i32,
                        stride: p.stride,
                        box0: p.boxes[0],
                        box1: p.boxes[1],
                        box2: p.boxes.get(2).copied(),
                        box3: p.boxes.get(3).copied(),
                        rows,
                        width,
                        columns,
                        pieces,
                        stripe,
                        order,
                        input,
                        matrix,
                        local,
                        output,
                    }
                    .into(),
                );
            } else {
                dense(list, draft, (rows, width, columns), input, matrix, local);
                list.push(p.table(pieces, rows * columns / stripe, stripe, order, local, output));
            }
        };
        let project = |list: &mut Vec<Step>, width, columns, input, weight, output| {
            if let Some(p) = &apart.peers {
                let cards = p.rank.count() as i32;
                let order = apart.orders[writers.len() - 1].single;
                share(list, p, (width, columns / cards), (rows * cards, columns / cards, order), input, weight, output);
            } else {
                dense(list, draft, (rows, width, columns), input, weight, output);
            }
        };
        for (j, writer) in writers.iter().enumerate() {
            list.push(
                d::DenseSeed {
                    rows: block,
                    anchor: writer.anchor(),
                    table: m.embed,
                    weight: weights["layers.0.input_layernorm.weight"],
                    past: slice(apart.past, j, block, 8192),
                    output: slice(w.hidden, j, block, 4096),
                }
                .into(),
            );
        }
        for i in 0..5 {
            let weight = |name: &str| weights[&format!("layers.{i}.{name}.weight")];
            // The second filter reads the previous row too. Write its join
            // to the other bank, returning to w.hidden after each layer.
            for (part, scale, hidden, temp) in [("attention", 1., w.hidden, w.result), ("mlp", 1. / 32., w.result, w.hidden)] {
                let base = weights[&format!("layers.{i}.{part}_conv.base_kernel")];
                let filter = d::SizedFilter {
                    chats,
                    block,
                    side: 0,
                    hidden: H,
                    scale,
                    input: hidden,
                    delta: apart.delta,
                    base,
                    restore: None,
                    output: temp,
                };
                dense(list, draft, (rows, H, 512), hidden, weight(&format!("{part}_conv.kernel_projection")), apart.delta);
                list.push(filter.into());
                let (next, restore) = if part == "attention" {
                    if let Some(p) = &apart.peers
                        && draft.panels.is_none()
                    {
                        let stripes = 2 + 8 / p.rank.count() as i32;
                        let order = apart.orders[writers.len() - 1].kvq;
                        share(list, p, (H, stripes * 256), (rows * 10, 256, order), temp, weight("self_attn.kvq"), w.wide);
                    } else {
                        project(list, H, H, temp, weight("self_attn.q_proj"), q);
                        dense(list, draft, (rows, H, 256), temp, weight("self_attn.k_proj"), k);
                        dense(list, draft, (rows, H, 256), temp, weight("self_attn.v_proj"), v);
                    }
                    let q_norm = weight("self_attn.q_norm");
                    let k_norm = weight("self_attn.k_norm");
                    for (j, group) in writers.chunks(RINGS as usize).enumerate() {
                        let n = group.len() as i32;
                        let part = |s: Spot, bytes| {
                            let size = block as u64 * bytes;
                            s.part(j as u64 * u64::from(RINGS) * size, n as u64 * size)
                        };
                        let (q, k, v, output) = (part(q, 4096), part(k, 512), part(v, 512), part(temp, 4096));
                        let writer = &group[0];
                        if let [a, b, ..] = group {
                            let ring = |w: &Writer<'_>| w.sheet.ring.part(i as u64 * 2 * KV, 2 * KV);
                            let (c, d) = (group.get(2), group.get(3));
                            list.push(
                                d::QwenRings {
                                    chats: n,
                                    rows: block,
                                    first0: a.sheet.root,
                                    extra0: a.extra(),
                                    angles0: a.sheet.turns,
                                    ring0: ring(a),
                                    first1: b.sheet.root,
                                    extra1: b.extra(),
                                    angles1: b.sheet.turns,
                                    ring1: ring(b),
                                    first2: c.map(|w| w.sheet.root),
                                    extra2: c.and_then(Writer::extra),
                                    angles2: c.map(|w| w.sheet.turns),
                                    ring2: c.map(ring),
                                    first3: d.map(|w| w.sheet.root),
                                    extra3: d.and_then(Writer::extra),
                                    angles3: d.map(|w| w.sheet.turns),
                                    ring3: d.map(ring),
                                    q_norm,
                                    k_norm,
                                    q,
                                    k,
                                    v,
                                    sums: apart.sums,
                                    output,
                                }
                                .into(),
                            );
                            continue;
                        }
                        let (keys, values) = kv(writer.sheet.ring, i, draft.shape.kv_width());
                        let extra = writer.extra();
                        list.push(
                            d::SizedTurn {
                                queries: 16,
                                keys: 2,
                                epsilon: 1e-6,
                                chats: 1,
                                block,
                                extra,
                                angles: writer.sheet.turns,
                                q_norm,
                                k_norm,
                                q,
                                k,
                            }
                            .into(),
                        );
                        list.push(
                            d::Causal { rows: block, first: writer.sheet.root, extra, keys, values, q, k, v, sums: apart.sums, output }
                                .into(),
                        );
                    }
                    project(list, H, H, temp, weight("self_attn.o_proj"), hidden);
                    (weight("post_attention_layernorm"), None)
                } else {
                    let bytes = (rows * M * 2) as u64;
                    let gate = apart.gate_up.part(0, bytes);
                    let up = apart.gate_up.part(bytes, bytes);
                    if let Some(p) = &apart.peers
                        && draft.panels.is_none()
                    {
                        let cards = p.rank.count() as i32;
                        let order = apart.orders[writers.len() - 1].paired;
                        share(
                            list,
                            p,
                            (H, 2 * M / cards),
                            (2 * rows * cards, M / cards, order),
                            temp,
                            weight("mlp.gate_up"),
                            apart.gate_up,
                        );
                    } else {
                        project(list, H, M, temp, weight("mlp.gate_proj"), gate);
                        project(list, H, M, temp, weight("mlp.up_proj"), up);
                    }
                    list.push(d::Product { rows, columns: M, gate, up, output: apart.product, restore: Some(apart.restore) }.into());
                    project(list, M, H, apart.product, weight("mlp.down_proj"), hidden);
                    let next =
                        if i == 4 { weights["norm.weight"] } else { weights[&format!("layers.{}.input_layernorm.weight", i + 1)] };
                    (next, Some(apart.restore))
                };
                // Never split a chat across two convolution windows.
                let span = (32 / block) * block;
                for first in (0..rows).step_by(span as usize) {
                    let n = (rows - first).min(span);
                    let range = |s: Spot, bytes| s.part(first as u64 * bytes, n as u64 * bytes);
                    list.push(
                        d::QwenJoin {
                            rows: n,
                            block,
                            input: range(hidden, 4096),
                            delta: range(apart.delta, 1024),
                            base,
                            restore: restore.map(|s| range(s, 4)),
                            weight: next,
                            past: range(apart.past, 8192),
                            output: range(temp, 4096),
                        }
                        .into(),
                    );
                }
            }
        }
    }
}

impl Apart {
    fn head(&self, list: &mut Vec<Step>, m: &Memory, draft: &Draft, writers: &[Writer<'_>], steps: i32) {
        let w = &m.work;
        let rows = writers.len() as i32 * steps;
        let columns = V / m.rank.count() as i32;
        // Drop the anchor of each chat before reading the large head once.
        let masks = if writers.len() == 1 {
            w.hidden.from(4096)
        } else {
            for j in 0..writers.len() {
                list.push(Step::Copy { from: slice(w.hidden, j, steps + 1, 4096).from(4096), to: slice(w.result, j, steps, 4096) });
            }
            w.result
        };
        let weights = &draft.program.weights;
        let project = weights["candidate_selector.hidden_projection.weight"];
        matrix(list, (rows, H, 256), masks, project, self.projected);
        if let Some(scan) = m.scan {
            for j in 0..writers.len() {
                let picks =
                    crate::panels::Picks::Draft { scores: slice(self.scores, j, steps, 64), ids: slice(self.ids, j, steps, 64) };
                list.push(scan.step(steps, slice(masks, j, steps, 4096), w.scratch, picks));
            }
        } else {
            let logits = w.logits;
            if let (Some(screen), Some(selected)) = (draft.screen, self.selected) {
                list.push(d::QwenScreen {
                    rank: m.rank.index() as i32,
                    rows,
                    input: masks,
                    matrix: m.head,
                    codes: screen.codes,
                    scales: screen.scales,
                    selected: selected.part(0, d::QwenScreen::selected_bytes(rows).unwrap()),
                    output: logits,
                }.into());
            } else if (9..=16).contains(&rows) {
                list.push(d::QwenHead { rows, columns, input: masks, matrix: m.head, output: logits }.into());
            } else {
                matrix(list, (rows, H, columns), masks, m.head, logits);
            }
            if let Some(p) = &self.peers {
                list.push(
                    links::QwenRank {
                        rank: p.rank.index() as i32,
                        cards: p.rank.count() as i32,
                        stride: p.stride,
                        box0: p.boxes[0],
                        box1: p.boxes[1],
                        box2: p.boxes.get(2).copied(),
                        box3: p.boxes.get(3).copied(),
                        rows,
                        logits,
                        partial: self.partial,
                        ids: self.ids,
                        scores: self.scores,
                    }
                    .into(),
                );
                // Anchor rows trail the candidates in the predecessor lookup.
                let candidates = rows * 16;
                for (j, writer) in writers.iter().enumerate() {
                    list.push(Step::Copy {
                        from: writer.anchor().part(0, 4),
                        to: self.ids.part((candidates as u64 + j as u64) * 4, 4),
                    });
                }
                let before = weights["candidate_selector.predecessor_codebook"];
                let after = weights["candidate_selector.successor_codebook"];
                list.push(p.table(candidates + writers.len() as i32, columns, 256, self.ids, before, p.before));
                list.push(p.table(candidates, columns, 256, self.ids, after, p.after));
            } else {
                let words = crate::WORDS as i32;
                for j in 0..writers.len() {
                    let logits = slice(logits, j, steps, (2 * V) as u64);
                    list.push(d::SizedLists { steps, vocab: V, words, logits, partial: self.partial }.into());
                    list.push(
                        d::SizedRank {
                            steps,
                            vocab: V,
                            words,
                            logits,
                            partial: self.partial,
                            ids: slice(self.ids, j, steps, 64),
                            scores: slice(self.scores, j, steps, 64),
                        }
                        .into(),
                    );
                }
            }
        }
        for (j, writer) in writers.iter().enumerate() {
            self.select(list, m, draft, writer, j, rows);
        }
    }

    fn select(&self, list: &mut Vec<Step>, m: &Memory, draft: &Draft, writer: &Writer<'_>, j: usize, rows: i32) {
        let steps = draft.steps;
        let ids = slice(self.ids, j, steps, 64);
        let scores = slice(self.scores, j, steps, 64);
        let projected = slice(self.projected, j, steps, 512);
        let s = writer.sheet;
        let target = &m.sheets[writer.slot];
        let reply = writer.reply;
        let anchor = writer.anchor();
        let extra = writer.extra();
        let weights = &draft.program.weights;
        let words = crate::WORDS as i32;
        let answer = reply.part(OFFSET, 4 * (2 + 3 * steps as u64));
        if let Some(p) = &self.peers {
            list.push(Step::Copy { to: reply.part(super::STATUS, 16), from: p.boxes[p.rank.index()].part(0, 16) });
            list.push(
                links::Propose {
                    chats: 1,
                    steps,
                    tree: false,
                    sharp: SHARP,
                    luck: LUCK,
                    tail: TAIL,
                    miss: MISS,
                    warm: WARM,
                    deeper: DEEPER,
                    picks: writer.picks,
                    requests: s.request,
                    extra,
                    dice: target.dice,
                    anchor,
                    ids,
                    edges: self.edges,
                    answer,
                    scores,
                    projected,
                    roots: p.before.part((rows as u64 * 16 + j as u64) * 512, 512),
                    before: slice(p.before, j, steps, 16 * 512),
                    after: slice(p.after, j, steps, 16 * 512),
                }
                .into(),
            );
        } else {
            list.push(
                d::SizedEdges {
                    vocab: V,
                    words,
                    chats: 1,
                    steps,
                    anchor,
                    ids,
                    scores,
                    projected,
                    before: weights["candidate_selector.predecessor_codebook"],
                    after: weights["candidate_selector.successor_codebook"],
                    edges: self.edges,
                }
                .into(),
            );
            list.push(
                d::Propose {
                    chats: 1,
                    steps,
                    tree: false,
                    sharp: SHARP,
                    luck: LUCK,
                    tail: TAIL,
                    miss: MISS,
                    warm: WARM,
                    deeper: DEEPER,
                    picks: writer.picks,
                    requests: s.request,
                    extra,
                    dice: target.dice,
                    anchor,
                    ids,
                    edges: self.edges,
                    answer,
                }
                .into(),
            );
        }
    }
}

/// The block leaves each anchor beside its masks. Groups here can be
/// larger than the block's groups because only masks occupy rows.
impl Pick {
    fn run(&self, list: &mut Vec<Step>, m: &Memory, draft: &Draft, writers: &[Writer<'_>], steps: i32) {
        let weights = &draft.program.weights;
        let rank = m.rank.index();
        let slots = draft.sheets.len();
        let sheet = &draft.sheets[0];
        let [post0, post1, post2, post3] = self.posts;
        let group = (16 / steps) as usize;
        let row = (steps + 1) as u64 * 4096;
        for (i, batch) in writers.chunks(group).enumerate() {
            let of = |what: fn(&Writer<'_>) -> i32| std::array::from_fn(|k| batch.get(k).map_or(0, what));
            let stride = (draft.all.bytes / slots as u64) as i32;
            let anchor = (sheet.anchor.at - draft.all.at) as i32;
            let extra = (sheet.extra.at - draft.all.at) as i32;
            let pitch = (m.letters.bytes / slots as u64) as i32;
            let dice = (m.sheets[0].dice.at - m.letters.at) as i32;
            let answered = m.reply_bytes as i32;
            let input = m.work.hidden.part((i * group) as u64 * row, batch.len() as u64 * row);
            let before = weights["candidate_selector.predecessor_codebook"];
            let after = weights["candidate_selector.successor_codebook"];
            let answers = m.plan.answer.part(0, m.reply_bytes * slots as u64);
            if m.rank.count() == 1 {
                list.push(
                    d::QwenPickOne {
                        chats: batch.len() as i32,
                        steps,
                        slots: slots as i32,
                        which: of(|w| w.slot as i32),
                        guessed: of(|w| i32::from(w.picks > 1)),
                        stride,
                        anchor,
                        extra,
                        pitch,
                        dice,
                        answered,
                        sharp: SHARP,
                        luck: LUCK,
                        tail: TAIL,
                        miss: MISS,
                        warm: WARM,
                        deeper: DEEPER,
                        state: m.one.as_ref().expect("one card has One").state(),
                        post: post0,
                        work: self.work,
                        input,
                        matrix: m.head,
                        signs: self.signs,
                        means: self.means,
                        codes: self.codes,
                        scales: self.scales,
                        projection: weights["candidate_selector.hidden_projection.weight"],
                        before,
                        after,
                        sheets: draft.all,
                        letters: m.letters,
                        answers,
                    }
                    .into(),
                );
            } else {
                list.push(
                    d::QwenPick {
                        rank: rank as i32,
                        chats: batch.len() as i32,
                        steps,
                        slots: slots as i32,
                        which: of(|w| w.slot as i32),
                        guessed: of(|w| i32::from(w.picks > 1)),
                        stride,
                        anchor,
                        extra,
                        pitch,
                        dice,
                        answered,
                        sharp: SHARP,
                        luck: LUCK,
                        tail: TAIL,
                        miss: MISS,
                        warm: WARM,
                        deeper: DEEPER,
                        state: m.mesh.as_ref().expect("four cards have a mesh").state(),
                        post0,
                        post1,
                        post2,
                        post3,
                        work: self.work,
                        input,
                        matrix: m.head,
                        signs: self.signs,
                        means: self.means,
                        codes: self.codes,
                        scales: self.scales,
                        projection: weights["candidate_selector.hidden_projection.weight"].part(rank as u64 * 64 * 4096, 64 * 4096),
                        before,
                        after,
                        sheets: draft.all,
                        letters: m.letters,
                        answers,
                    }
                    .into(),
                );
            }
        }
    }
}
