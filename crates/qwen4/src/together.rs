// SPDX-License-Identifier: Apache-2.0
//! Row positions follow the order. Persistent state and replies follow the slot.
use super::{Batch, End, Shape};
use crate::memory::{Memory, Operator};
use doors::{attention, draw, head, multiply, state};
use layers::dice::Route;
use model::{Spot, Step};

#[derive(Clone, Copy)]
struct Group {
    first: u64,
    shape: Shape,
}

impl Group {
    fn slice(self, spot: Spot, stride: u64) -> Spot {
        spot.part(self.first * stride, self.shape.rows() as u64 * stride)
    }
    fn asking(self) -> SpotRange {
        let rows = self.shape.asking() as u64;
        SpotRange { first: self.first + self.shape.rows() as u64 - rows, rows }
    }
    fn counts(self) -> (i32, i32) {
        let rows = self.shape.rows() as i32;
        (rows, if rows > 8 { 1 } else { rows })
    }
}

struct SpotRange {
    first: u64,
    rows: u64,
}

fn groups(batch: &Batch) -> impl Iterator<Item = Group> + '_ {
    batch.0.iter().scan(0, |first, &shape| {
        let group = Group { first: *first, shape };
        *first += shape.rows() as u64;
        Some(group)
    })
}

pub(super) fn lexical(steps: &mut Vec<Step>, m: &Memory, batch: &Batch, scale: f32) {
    let w = &m.work;
    for group in groups(batch) {
        let shape = group.shape;
        let s = &m.sheets[shape.slot];
        let (rows, keep) = group.counts();
        let lex = &m.lexical;
        steps.push(
            state::Lexical {
                rows,
                keep,
                scale,
                features: s.features,
                key: lex.key,
                value: lex.value,
                nk: lex.nk,
                nq: lex.nq,
                nc: lex.nc,
                conv: lex.conv,
                past: m.lexical_tail.at(shape.slot).before,
                history: m.lexical_tail.at(shape.slot).after,
                wide: group.slice(w.wide, 4 * 2048 * 4),
                scratch: w.scratch,
            }
            .into(),
        );
    }
}

pub(super) fn state(steps: &mut Vec<Step>, m: &Memory, batch: &Batch, mixer: &Operator, columns: i32, feed: bool, reading: bool) {
    let w = &m.work;
    for group in groups(batch) {
        let shape = group.shape;
        let s = &m.sheets[shape.slot];
        let (rows, keep) = group.counts();
        let states = if m.taped || rows > 8 { 1 } else { rows };
        let projected = group.slice(w.projected, columns as u64 * 2);
        let output = group.slice(w.seen, 4096 * 2);
        steps.push(match *mixer {
            Operator::Delta { conv, decay, bias, norm, tail, matrices, .. } if reading && rows >= 64 => state::QwenBlockDeltaOne {
                rows,
                keep,
                projected,
                conv,
                decay,
                bias,
                norm,
                past: tail.at(shape.slot).before,
                before: matrices.at(shape.slot).before,
                history: tail.at(shape.slot).after,
                matrices: matrices.at(shape.slot).after,
                output,
                scratch: w.scratch.part(0, state::QwenBlockDeltaOne::scratch_bytes(rows).expect("rows of a pass")),
            }
            .into(),
            Operator::Delta { conv, decay, bias, norm, tail, matrices, .. } => state::Delta {
                rows,
                keep: states,
                projected,
                conv,
                decay,
                bias,
                norm,
                past: tail.at(shape.slot).before,
                before: matrices.at(shape.slot).before,
                history: tail.at(shape.slot).after,
                matrices: matrices.at(shape.slot).after,
                output,
                scratch: w.scratch,
            }
            .into(),
            Operator::Indexed { qnorm, knorm, iqnorm, iknorm, tail, pages } if reading && rows > 8 => attention::QwenLongIndexOne {
                rows,
                keep,
                pages: m.slots / 16,
                slots: m.slots,
                first: s.first,
                places: s.places,
                table: s.table,
                projected,
                qnorm,
                knorm,
                iqnorm,
                iknorm,
                angles: s.angles,
                past: tail.at(shape.slot).before,
                history: tail.at(shape.slot).after,
                keys: pages.keys,
                values: pages.values,
                index: pages.index,
                scores: w.scores.part(0, attention::QwenLongIndexOne::scores_bytes(rows, m.slots).expect("rows of a pass")),
                chosen: w.chosen.part(0, attention::QwenLongIndexOne::chosen_bytes(rows).expect("rows of a pass")),
                sums: w.sums.part(0, attention::QwenLongIndexOne::sums_bytes(rows).expect("rows of a pass")),
                output: feed.then_some(output),
            }
            .into(),
            Operator::Indexed { qnorm, knorm, iqnorm, iknorm, tail, pages } => attention::Indexed {
                rows,
                keep,
                pages: m.slots / 16,
                slots: m.slots,
                first: s.first,
                places: s.places,
                table: s.table,
                projected,
                qnorm,
                knorm,
                iqnorm,
                iknorm,
                angles: s.angles,
                past: tail.at(shape.slot).before,
                history: tail.at(shape.slot).after,
                keys: pages.keys,
                values: pages.values,
                index: pages.index,
                scores: w.scores,
                chosen: w.chosen,
                sums: w.sums,
                output,
            }
            .into(),
        });
    }
}

// Most rounds ask for every row. Gather only when prompt tails or a mix of
// FP32 and half draws leave holes. The final residual has consumed result.
fn inputs(steps: &mut Vec<Step>, m: &Memory, groups: &[Group]) -> (Spot, i32) {
    let w = &m.work;
    let first = groups[0].asking().first;
    let rows: u64 = groups.iter().map(|g| g.asking().rows).sum();
    let last = groups.last().unwrap().asking();
    if first + rows == last.first + last.rows {
        return (w.hidden.part(first * 4096, rows * 4096), rows as i32);
    }
    let mut at = 0;
    for group in groups {
        let range = group.asking();
        let bytes = range.rows * 4096;
        steps.push(Step::Copy { to: w.result.part(at, bytes), from: w.hidden.part(range.first * 4096, bytes) });
        at += bytes;
    }
    (w.result, rows as i32)
}

/// Save the final head-input row (4 KB) of each saved prompt before the drafter reuses `w.hidden`.
pub(super) fn save_head(steps: &mut Vec<Step>, m: &Memory, batch: &Batch) {
    for group in groups(batch) {
        if matches!(group.shape.end, End::Prompt { last: true, save: true }) {
            let last = group.first + group.shape.rows() as u64 - 1;
            steps.push(Step::Copy {
                to: m.saved_hidden(group.shape.slot),
                from: m.work.hidden.part(last * 4096, 4096),
            });
        }
    }
}

pub(super) fn head(steps: &mut Vec<Step>, m: &Memory, batch: &Batch) {
    let w = &m.work;
    let parts = m.rank.count() as i32;
    let (words, columns) = (crate::WORDS as i32, 248320 / parts);
    let first = m.rank.index() as i32 * columns;
    let matrix = m.head;
    let asking = || groups(batch).filter(|g| g.shape.asking() > 0);
    let greedy: Vec<_> = asking().filter(|g| g.shape.route == Route::Greedy).collect();
    if !greedy.is_empty() {
        let columns = (words - first).min(columns);
        let (input, count) = inputs(steps, m, &greedy);
        // Both FP32 greedy and the peer comparison take at most eight rows.
        let winners = if greedy.len() == 1 { m.reply(greedy[0].shape.slot) } else { w.seen };
        if let (Some(sift), Some(mesh)) = (m.sift, &m.mesh) {
            steps.extend(sift.steps(m, mesh, columns, input, count, winners));
        } else if let (Some(sift), Some(one)) = (m.sift, &m.one) {
            steps.extend(sift.steps_one(m, one, columns, input, count, winners));
        }
        for at in (0..count).step_by(8).filter(|_| m.sift.is_none()) {
            let rows = (count - at).min(8);
            let input = input.from(at as u64 * 4096);
            let drawn = winners.part(at as u64 * 4, rows as u64 * 4);
            let best = if parts == 1 { drawn } else { w.tiles };
            if let (Some(panel), Some(mesh)) = (m.shard, &m.mesh) {
                steps.push(head::Scan {
                    rows, columns: 248320 / parts, live: columns, first, take: 1, input,
                    panel, matrix, partial: w.scratch, scores: w.logits, ids: best,
                }.into());
                steps.push(mesh.pick(rows, w.logits, best, drawn));
                continue;
            }
            steps.push(if let Some(scan) = m.scan {
                let picks = crate::panels::Picks::Winner { scores: w.logits, ids: best };
                scan.step(rows, input, w.scratch, picks)
            } else {
                head::GreedyHalf { rows, columns, first, input, matrix, scores: w.logits, best }.into()
            });
            if let Some(mesh) = &m.mesh {
                steps.push(mesh.best(rows, first, columns, w.logits, best, drawn));
            }
        }
        if greedy.len() > 1 {
            let mut at = 0;
            for g in greedy {
                let bytes = 4 * g.asking().rows;
                steps.push(Step::Copy { to: m.reply(g.shape.slot).part(0, bytes), from: winners.part(at, bytes) });
                at += bytes;
            }
        }
    }
    let sampled: Vec<_> = asking().filter(|g| g.shape.route != Route::Greedy || g.shape.logs > 0).collect();
    if sampled.is_empty() {
        return;
    }
    let (input, rows) = inputs(steps, m, &sampled);
    let stride = columns as u64 * 2;
    let bytes = stride * rows as u64;
    steps.push(multiply::HalfRows { rows, width: 2048, columns, input, matrix, output: w.logits }.into());
    let mut at = 0;
    for group in sampled {
        let shape = group.shape;
        let rows = shape.asking() as i32;
        let scores = w.logits.part(at, rows as u64 * stride);
        at += scores.bytes;
        let s = &m.sheets[shape.slot];
        let dice = s.dice;
        let drawn = m.reply(shape.slot);
        if shape.changes > 0 {
            steps.push(draw::Adjust { rows, columns, words, first, count: shape.changes, changes: s.changes, scores }.into());
        }
        if shape.masks > 0 {
            steps.push(draw::Mask { rows, columns, words, first, count: shape.masks, which: s.which, allowed: s.allowed, scores }.into());
        }
        let scores = if let Some(mesh) = &m.mesh {
            let joined = w.logits.from(bytes);
            steps.push(mesh.gather(rows, columns, scores, joined));
            joined
        } else {
            scores
        };
        if shape.route == Route::Bounded && parts == 1 {
            let best = w.tiles;
            steps.push(draw::Tiles { rows, columns, words, first, scores, best }.into());
            steps.push(draw::Choose { rows, columns, words, parts, best, dice, drawn }.into());
        } else if shape.route != Route::Greedy {
            steps.push(draw::Pick { rows, columns, words, parts, scores, dice, board: w.tiles, drawn }.into());
        }
        if shape.logs > 0 {
            steps.push(
                draw::Logprobs {
                    rows,
                    columns,
                    words,
                    parts,
                    count: shape.logs,
                    requests: s.requests,
                    scores,
                    dice,
                    drawn,
                    logs: drawn.part(Memory::LOG_OFFSET, drawn.bytes - Memory::LOG_OFFSET),
                }
                .into(),
            );
        }
    }
}

pub(super) fn finish(steps: &mut Vec<Step>, m: &Memory, batch: &Batch, quick: bool) {
    if let Some(draft) = &m.draft {
        draft.finish(steps, m, batch);
    }
    for &shape in &batch.0 {
        if matches!(shape.end, End::Prompt { save: true, .. }) {
            steps.extend(m.tracks.iter().filter(|track| !quick || !track.is_taped()).map(|track| track.at(shape.slot).save(shape.rows())));
        } else if let End::Waypoint { bank } = shape.end {
            let bank = usize::from(bank);
            steps.extend(
                m.tracks
                    .iter()
                    .filter(|track| !quick || !track.is_taped())
                    .map(|track| track.at(shape.slot).save_waypoint(bank, shape.rows())),
            );
        } else if matches!(shape.end, End::Replay { save: true }) {
            steps.extend(m.tracks.iter().map(|track| track.at(shape.slot).copy_before_to_saved()));
        }
    }
    // Larger prompts are joined by the caller. Keep a small chat on the
    // original FP32 exchange when its neighbours make a short batch wider.
    if let (Some(mesh), rows @ 64..1024, End::Prompt { .. } | End::Waypoint { .. }, super::Read::Rows(_)) =
        (&m.mesh, batch.rows(), batch.0[0].end, &m.last.read)
        && m.rank.count() == 4
        && (rows >= 512 || (mesh.shares.is_some() && batch.0.iter().all(|s| s.rows() >= 64)))
    {
        *steps = super::long::join(std::mem::take(steps), mesh.shares);
    }
}
