// SPDX-License-Identifier: Apache-2.0
//! Taps beside the target, then verification, context and proposals on the same queue.

use super::memory::{DraftMemory, Filter, Work};
use super::{H, MLP, ODDS, PADDED, Proposal, Q, TAPS};
use crate::{Memory, Shape, round::FEW};
use doors::{Spot, draft as d, multiply, norm};
use layers::{Matrix, Pieces, Projection, dice};
use model::Step;

/// A matrix of the context, for all rows of a pass.
fn context(m: &Memory, rows: i32, matrix: Matrix<1>, width: i32, columns: i32, input: Spot, output: Spot) -> Step {
    if rows <= FEW {
        return plain(m, rows, matrix, width, columns, input, output, 1.);
    }
    multiply::TallPlain { rows, width, columns, scale: matrix.scale[0], codes: matrix.codes, scales: matrix.scales, input, output }.into()
}

/// A matrix of the blocks: up to 16 chats of 8 rows.
#[allow(clippy::too_many_arguments)]
fn plain(m: &Memory, rows: i32, matrix: Matrix<1>, width: i32, columns: i32, input: Spot, output: Spot, scale: f32) -> Step {
    let parts = Pieces::best(width, columns);
    let (sums, met) = m.pieces.places(parts);
    let Matrix { codes, scales, bases, scale: [own] } = matrix;
    multiply::Plain { rows, width, columns, parts, scale: own * scale, codes, scales, bases, input, sums, met, output }.into()
}

/// Columns and pieces of what `plain` is asked for. Of several cards each has its share of the columns, and O and down go out in the program of the exchange.
pub(crate) fn matrices(cards: i32) -> Vec<(i32, i32)> {
    if cards == 1 {
        return [(H, Q), (H, 1024), (H, MLP), (H, PADDED), (Q, H), (MLP, H)].map(|(width, columns)| (columns, Pieces::best(width, columns))).to_vec();
    }
    [Q, 1024, MLP, PADDED].map(|columns| (columns / cards, pieces(columns / cards, cards))).to_vec()
}

/// In how many pieces one of several cards sums its share of a matrix of the drafter, so many columns of it: what one chat has multiplied in the program of an
/// exchange, Q, K and V together or gate and up, keeps its bits when there are more chats.
pub(crate) fn pieces(columns: i32, cards: i32) -> i32 {
    match columns * cards {
        Q | 1024 => Pieces::in_a_block((Q + 2 * 1024) / cards / 32),
        MLP => Pieces::in_a_block(columns / 32),
        _ => Pieces::best(H, columns),
    }
}

/// The rows of the largest blocks.
pub(crate) const BLOCKS: i32 = 128;

pub(crate) fn tap(steps: &mut Vec<Step>, work: &Work, layer: usize, rows: i32, input: Spot) {
    if let Some(tap) = TAPS.iter().position(|&k| layer == k) {
        steps.push(d::Tap { rows, tap: tap as i32, input, taps: work.taps }.into());
    }
}

/// The first rows of a pass that the drafter never looks back to: it sees the last 2,048 words of a chat, and behind these rows more than that follow, in this
/// pass or in the rest of the prompt. What is left is nothing at all or more rows than a round has, because the programs for few rows share them out differently.
pub(crate) fn unseen(shape: &Shape) -> i32 {
    let Shape::Pass { chats, .. } = shape else { return 0 };
    let (whole, first) = chats.iter().fold((0, None), |(whole, first), chat| match first {
        None if chat.gone == chat.rows => (whole + chat.rows, None),
        None => (whole, Some(chat.gone)),
        first => (whole, first),
    });
    let (rows, gone) = (shape.rows(), whole + first.unwrap_or(0));
    if gone == rows { rows } else { gone.min(rows - FEW - 1).max(0) }
}

pub(crate) fn finish(steps: &mut Vec<Step>, m: &Memory, draft: &DraftMemory, shape: &Shape, picks: i32) {
    let (w, weights, window, t) = (&draft.work, &draft.weights, &draft.window, &m.work);
    let sheet = if matches!(shape, Shape::Alone { .. }) { &m.note } else { &m.sheet };
    let proposal = shape.drafts();
    let (rows, chats) = (shape.rows(), proposal.chats());
    // Prompt ends and single-row writers have one draw each, in order. Only a verification needs a walk.
    let verify = chats > 0 && picks > chats;
    if verify {
        steps.push(
            d::Follow {
                rows,
                chats,
                picks,
                requests: w.requests,
                word: sheet.word,
                family: sheet.family,
                best: m.best,
                common: sheet.common,
                window: sheet.window,
                path: w.path,
                from_common: w.from_common,
                from_window: w.from_window,
                anchor: w.anchor,
                extra: w.extra,
            }
            .into(),
        );
        // A tree made while alone can come back in a group. All layers share the same physical row numbers.
        for (pool, source, to) in [(&m.common, w.from_common, sheet.common), (&m.window, w.from_window, sheet.window)] {
            let layers = pool.keys.len() as i32;
            let slots = pool.slots();
            let unit = pool.unit;
            let mut pool = pool.keys[0];
            pool.bytes *= 2 * layers as u64;
            match unit {
                model::PageUnit::Row => steps.push(d::Shift { rows, layers, slots, source, to, pool }.into()),
                model::PageUnit::Four | model::PageUnit::Eight => {
                    let kv_heads = if unit == model::PageUnit::Four { 2 } else { 1 };
                    steps.push(d::ShiftEight { rows, layers, slots, kv_heads, source, to, pool }.into());
                }
            }
        }
    }
    let skip = unseen(shape);
    let rows = rows - skip;
    if rows == 0 {
        return;
    }
    // A place that holds so many bytes for each row, from the first row that counts.
    let behind = |place: Spot, bytes: i32| place.from(skip as u64 * bytes as u64);
    // The target work area is free. Use its pass-sized buffers for K,V instead of growing the block's buffers.
    let fc = weights.fc;
    let taps = behind(w.taps, 2 * TAPS.len() as i32 * H);
    // Several cards share the taps by row. Their mesh turns Features into the projection and its exchange.
    if m.mesh.is_none() && rows > FEW {
        steps.push(multiply::TallTaps { rows, scale: fc.scale[0], taps, codes: fc.codes, scales: fc.scales, output: t.hidden }.into());
    } else {
        steps.push(d::Features { rows, scale: fc.scale[0], taps, codes: fc.codes, scales: fc.scales, output: t.hidden }.into());
    }
    // Several chats together can retain more rows than fit in one RMS call.
    const RMS_ROWS: i32 = 4096;
    for first in (0..rows).step_by(RMS_ROWS as usize) {
        let offset = (first * H * 2) as u64;
        steps.push(norm::Rms {
            rows: (rows - first).min(RMS_ROWS), width: H, eps: 1e-5, gemma: false,
            input: t.hidden.from(offset), weight: weights.context, output: t.past.from(offset),
        }.into());
    }
    for (i, layer) in weights.layers.iter().enumerate() {
        steps.push(context(m, rows, layer.k, H, 1024, t.past, t.q));
        steps.push(context(m, rows, layer.v, H, 1024, t.past, t.seen));
        steps.push(
            d::Remember {
                rows,
                slots: window.slots(),
                path: verify.then_some(w.path),
                places: behind(sheet.window, 4),
                angles: behind(sheet.angles, 512),
                weight: layer.k_norm,
                k: t.q,
                v: t.seen,
                keys: window.keys[i],
                values: window.values[i],
            }
            .into(),
        );
    }
    if proposal.steps() > 0 {
        propose(steps, m, draft, proposal, verify, picks, sheet.dice.part(0, dice::bytes(picks as u64)));
    }
}

fn propose(steps: &mut Vec<Step>, m: &Memory, draft: &DraftMemory, proposal: Proposal, verify: bool, picks: i32, dice: Spot) {
    let (w, weights, window, t) = (&draft.work, &draft.weights, &draft.window, &m.work);
    let anchor = if verify { w.anchor } else { m.best };
    let (chats, block) = (proposal.chats(), proposal.steps() + 1);
    let rows = chats * block;
    let hidden = t.hidden;
    let temp = t.past;
    let prepare = |filter: Filter, scale| -> [Step; 2] {
        let project = d::Project { rows, columns: 1664, input: hidden, weight: filter.projection, output: w.delta };
        let first = d::Filter { chats, block, side: 0, scale, input: hidden, delta: w.delta, base: filter.base, restore: None, output: temp };
        [project.into(), first.into()]
    };
    let finish = |filter: Filter, restore, weight| -> [Step; 2] {
        let second = d::Filter { chats, block, side: 1, scale: 1., input: hidden, delta: w.delta, base: filter.base, restore, output: temp };
        let join = d::Join { rows, input: temp, weight, past: w.past, hidden };
        [second.into(), join.into()]
    };
    steps.push(match m.table {
        crate::Table::Half(table) => d::BeginHalf {
            chats, block, anchor, table, weight: weights.layers[0].input, past: w.past, hidden,
        }.into(),
        crate::Table::Quantized(table) => d::Begin {
            chats,
            block,
            scale: table.scale[0],
            anchor,
            codes: table.codes,
            scales: table.scales,
            weight: weights.layers[0].input,
            past: w.past,
            hidden,
        }
        .into(),
    });
    for (i, layer) in weights.layers.iter().enumerate() {
        steps.extend(prepare(layer.attention, 1.));
        steps.push(plain(m, rows, layer.q, H, Q, temp, t.q, 1.));
        steps.push(plain(m, rows, layer.k, H, 1024, temp, w.k, 1.));
        steps.push(plain(m, rows, layer.v, H, 1024, temp, w.v, 1.));
        let extra = verify.then_some(w.extra);
        steps.push(d::Turn { chats, block, extra, angles: w.angles, q_norm: layer.q_norm, k_norm: layer.k_norm, q: t.q, k: w.k }.into());
        steps.push(
            d::Look {
                chats,
                block,
                slots: window.slots(),
                pages: m.window_tables.entries(),
                tables: m.window_tables.lines.len() as i32,
                requests: w.requests,
                extra,
                table: m.window_tables.all,
                keys: window.keys[i],
                values: window.values[i],
                q: t.q,
                k: w.k,
                v: w.v,
                sums: t.sums,
            }
            .into(),
        );
        steps.push(d::Collect { rows, sums: t.sums, output: t.seen }.into());
        steps.push(plain(m, rows, layer.o, Q, H, t.seen, hidden, 1. / 256.));
        steps.extend(finish(layer.attention, None, layer.after));
        steps.extend(prepare(layer.mlp, 1. / 32.));
        steps.push(plain(m, rows, layer.gate, H, MLP, temp, w.gate, 1.));
        steps.push(plain(m, rows, layer.up, H, MLP, temp, w.up, 1.));
        steps.push(d::Product { rows, columns: MLP, gate: w.gate, up: w.up, output: t.mlp, restore: Some(w.restore) }.into());
        steps.push(plain(m, rows, layer.down, MLP, H, t.mlp, hidden, 1.));
        let next = weights.layers.get(i + 1).map_or(weights.last, |next| next.input);
        steps.extend(finish(layer.mlp, Some(w.restore), next));
    }
    let masks = if chats == 1 {
        hidden.from(2 * H as u64)
    } else {
        steps.push(d::Masks { chats, block, hidden, output: temp }.into());
        temp
    };
    let count = chats * (block - 1);
    steps.push(match m.head {
        Projection::Panels(head) => plain(m, count, head, H, PADDED, masks, t.scores, 1.),
        Projection::Strips { codes, parts, encoding } => multiply::TwelveRows {
            rows: count, width: H, columns: PADDED, parts, scale: encoding.factors()[0], eight: encoding.eight(), codes, input: masks, output: t.scores,
        }.into(),
    });
    steps.push(d::Lists { steps: count, logits: t.scores, partial: w.partial }.into());
    steps.push(d::Rank { steps: count, logits: t.scores, partial: w.partial, ids: w.ids, scores: w.scores }.into());
    steps.push(d::Project { rows: count, columns: 256, input: masks, weight: weights.projection, output: w.delta }.into());
    steps.push(
        d::Edges {
            chats,
            steps: block - 1,
            anchor,
            ids: w.ids,
            scores: w.scores,
            projected: w.delta,
            before: weights.before,
            after: weights.after,
            edges: w.edges,
        }
        .into(),
    );
    steps.push(
        d::Propose {
            chats,
            steps: block - 1,
            tree: matches!(proposal, Proposal::Tree { .. }),
            sharp: ODDS.sharp,
            luck: ODDS.luck,
            tail: ODDS.tail,
            miss: ODDS.miss,
            warm: ODDS.warm,
            deeper: ODDS.deeper,
            picks,
            requests: w.requests,
            extra: verify.then_some(w.extra),
            dice,
            anchor,
            ids: w.ids,
            edges: w.edges,
            answer: m.plan.answer.part(Work::BEST, Work::ANSWER - Work::BEST),
        }
        .into(),
    );
}

#[test]
fn tall_taps_fit() {
    use doors::On;
    let place = |bytes| Spot { on: On::Here, at: 0, bytes };
    let rows = crate::sizes::WINDOW as i32;
    for width in [TAPS.len() as i32 * H, 40960] {
        let count = H as u64 * width as u64;
        multiply::TallPlain {
            rows,
            width,
            columns: H,
            scale: 1.,
            codes: place(count / 2),
            scales: place(count / 16),
            input: place(2 * rows as u64 * width as u64),
            output: place(2 * rows as u64 * H as u64),
        }
        .check()
        .unwrap();
    }
}
