// SPDX-License-Identifier: Apache-2.0
//! Prompt rows on a rank with the served planes. A layer finishes both
//! exchanges before another piece of this chat may use its working space.
#[path = "assist.rs"]
pub(crate) mod assist;
#[path = "sweep.rs"]
pub(crate) mod sweep;
use crate::Stage;
use crate::family::{Exl3Layer, Live, STRIDE};
use crate::round::{Arrays, Pass, bytes};
use crate::share::{Job, Run};
use crate::sight::Choice;
use assist::Where;
use doors::{attention, experts, links, state};
use model::{Spot, Step};

impl Arrays {
    /// Restore one or two adjacent Q5_K planes in a single pass.
    fn restore(&mut self, k: i32, n: i32, parts: i32, output: Spot) -> Step {
        let mut next = || [2, 8, 8].map(|d| self.take((k * n / d) as u64));
        let [codes0, high0, scale0] = next();
        let [codes1, high1, scale1] = if parts == 2 {
            next().map(Some)
        } else {
            [None; 3]
        };
        attention::LatentPrompt5 {
            width: k,
            columns: n,
            parts,
            codes0,
            high0,
            scale0,
            codes1,
            high1,
            scale1,
            output,
        }
        .into()
    }
}

fn cut(
    rows: i32,
    inner: i32,
    columns: i32,
    groups: i32,
    input: Spot,
    matrix: Spot,
    output: Spot,
) -> Step {
    attention::LatentPromptProduct {
        rows,
        inner,
        columns,
        groups,
        input,
        matrix,
        output,
    }
    .into()
}

/// Given the distance from this chunk's end to the anchor, which layer
/// outputs can still contribute to an answer or a saved window? Keep
/// complete 64-row passes, at least two for a nonempty tensor product.
fn last_rows(layer: usize, rows: i32, after: i32) -> i32 {
    let need = if layer == 39 {
        1
    } else {
        256 + 127 * (38 - layer as i32)
    };
    let live = (need - after).clamp(0, rows);
    if live == 0 {
        return 0;
    }
    let tail = i32::from(rows % 64 == 1);
    rows.min(((live - tail + 63) / 64).max(2) * 64 + tail)
}

impl Run {
    pub(crate) fn mirror_only(&self, yp_cut: usize) -> bool {
        self.job == Job::Read && self.rows > 6 && last_rows(yp_cut - 1, self.rows, self.after) == 0
    }
}

enum Mix {
    Attention,
    Layer20Quarter,
    FirstQuestion(Spot),
    NextQuestion(state::FlashReadWrite, Spot),
    Experts(Option<state::FlashReadWrite>),
}

/// A complete routing decision. In a group it outlives the next piece's attention.
struct Routed {
    hidden: Spot,
    gains: Spot,
    ids: Spot,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum Traffic {
    Cards,
    Measure,
    Alone,
    Together,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowsFor {
    Experts,
    Attention,
    /// Of a chunk only the prompt's end goes on there.
    NextBoard,
}

// Two banks of three quarter-sized sum slots. Leave the following
// full-width strip intact through the entire expert bank.
const SUM_SLOT: u64 = STRIDE / 4;
const INPUT: u64 = 256 + 6 * SUM_SLOT;
// Post routes after the whole hidden input. A retained window can
// arrive while another rank is still finishing the preceding expert sum.
const ROUTES: u64 = INPUT + STRIDE;
const RETAINED: u64 = ROUTES + STRIDE;

// Never extend a prompt to a multiple of four. Only storage rounds up.
// Nine rows leave the fourth rank with no local residual to update.
fn quarter(rows: i32) -> i32 {
    (rows + 3) / 4
}

fn owned(rows: i32, rank: usize) -> (u64, i32) {
    let part = quarter(rows);
    let start = part * rank as i32;
    (start as u64, part.min(rows - start))
}

impl Pass<'_> {
    pub(crate) fn read_layers(&self, take: [bool; 2], out: &mut Vec<Step>) {
        self.read_at(take, Traffic::Cards, out);
    }

    pub(crate) fn read_at(&self, take: [bool; 2], traffic: Traffic, out: &mut Vec<Step>) {
        if traffic == Traffic::Measure {
            // X has yet to send. P reaches here only after the hand-off.
            self.time_read(false, out);
        }
        let Self { m, r, v } = *self;
        let rows = r.rows;
        let gather =
            r.finish && m.stage.layers().end == 40 && rows >= 8 && r.job != Job::Short && r.after < 256;
        let edges = r.finish
            && rows >= 8
            && rows % 4 != 0
            && (matches!(m.stage, Stage::X | Stage::First)
                || m.stage == Stage::Y && r.job != Job::Short);
        for i in r.layers.clone() {
            if i > 20 && r.job == Job::Read && last_rows(i - 1, rows, r.after) == 0 {
                break;
            }
            if i == 1 && take[0] || i == 14 && take[1] {
                self.read_engram(i, out);
            }
            if (37..40).contains(&i) && r.after < 256 {
                let (at, count) = self.stream_rows();
                let end = at + count as u64;
                let first = at.max((rows as u64).saturating_sub(256));
                if end > first {
                    out.push(
                        state::FlashReadTap {
                            rows: (end - first) as i32,
                            wide: v.wide.from(first * 81920),
                            tap: v.taps[i - 37].from(first * 10240),
                        }
                        .into(),
                    );
                }
            }
            let hidden = self.read_mix(i, Mix::Attention, out);
            let keep = match r.job {
                Job::Short if i == 20 => 0,
                Job::Last { .. } | Job::Read if i >= 20 => last_rows(i, rows, r.after),
                _ => rows,
            };
            self.attention_at(i, keep, Where::Here(hidden), out);
            if keep == 0 {
                // Only the mirror crosses this boundary. The next full
                // chunk still needs layer 20's window and compressed keys.
                continue;
            }
            let skip = (rows - keep) as u64;
            let suffix = Run {
                rows: keep,
                ..r.clone()
            };
            let live = Live {
                streams: v.streams,
                wide: v.wide.from(skip * 81920),
                pre: v.pre.from(skip * 16),
                chosen: v.chosen,
                blocks: v.blocks,
                taps: v.taps,
                kinds: if r.seen { v.kinds.from(skip) } else { v.kinds },
            };
            let tail = Pass {
                m,
                r: &suffix,
                v: &live,
            };
            let expand = tail.read_sum(m.result, m.mix.from(skip * 80), out);
            if keep != rows && self.stream_rows().1 != rows {
                self.move_rows(i, keep, RowsFor::Experts, out);
            }
            let hidden = tail.read_mix(i, Mix::Experts(expand), out);
            let route = tail.read_routes(i, hidden, out);
            tail.products(i, route, traffic, out);
            if let Some(expand) = tail.read_sum(m.hidden, m.mix, out) {
                out.push(expand.into());
            }
            if keep != rows && self.stream_rows().1 != rows {
                self.move_rows(i, keep, RowsFor::Attention, out);
            } else if rows >= 8
                && m.stage != Stage::X
                && i + 1 == r.layers.end
                && !gather
                && !edges
            {
                // A new stage may write full-width slots immediately.
                // Release the final compact sum if no transfer does it.
                let (mut release, _) = self.read_board(i);
                out.push(release());
            }
        }
        if gather {
            self.share_tail(out);
        }
        // finish() supplies the last 128 keys before the anchor. The desk
        // can resume up to 124 places earlier. Supply the preceding window
        // before the receipt and the copy of all three rings. A prefix
        // has no sample and must never launch guesses of its own.
        if r.finish
            && m.stage.layers().end == 40
            && r.job != Job::Short
            && r.after < 256
            && rows > 128
        {
            let prefix = Run {
                rows: rows - 128,
                job: Job::Read,
                ..r.clone()
            };
            Pass { m, r: &prefix, v }.finish(out);
        }
        if r.finish && m.stage == Stage::X {
            self.read_engram(14, out);
        }
        if edges {
            self.stage_edges(out);
        }
    }

    // Every vocabulary shard needs the sampled row. The three draft
    // projections also read both 128-row windows, including when a
    // saved position is rewound. Gather once, after the final sums.
    fn share_tail(&self, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let (at, count) = self.stream_rows();
        let rows = r.rows as u64;
        let (mut fence, spread) = self.read_board(39);
        let local = m.boxes[m.rank.index() % 4];
        let mut offset = 256;
        let mut copies = Vec::new();
        out.push(fence());
        let mut share = |field: Spot, length: u64, width: u64| {
            let begin = rows - length;
            let first = begin.max(at);
            let end = at + count as u64;
            if end > first {
                let input = field.part(first * width, (end - first) * width);
                out.push(spread(input, offset + (first - begin) * width));
            }
            copies.push(Step::Copy {
                from: local.part(offset, length * width),
                to: field.part(begin * width, length * width),
            });
            offset += length * width;
        };
        for tap in v.taps {
            share(tap, rows.min(256), 10240);
        }
        if matches!(r.job, Job::Last { .. }) {
            share(v.wide, 1, 81920);
            share(v.pre, 1, 16);
        }
        out.push(fence());
        out.extend(copies);
        out.push(fence());
    }

    // The outputs of attention can be a shorter suffix of its inputs.
    // Move just the intersections that changed owners. Restore the full
    // partition before another layer, a cut in the pass or a stage send.
    fn move_rows(&self, i: usize, keep: i32, next: RowsFor, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rank = m.rank.index() % 4;
        let (mut fence, _) = self.read_board(i);
        let interval = |rows: i32, lane| {
            let (at, count) = owned(rows, lane);
            let begin = (r.rows - rows) as u64 + at;
            begin..begin + count as u64
        };
        let (before, after) = match next {
            RowsFor::Experts | RowsFor::NextBoard => (r.rows, keep),
            RowsFor::Attention => (keep, r.rows),
        };
        // The incoming rows are packed relative to the new owner's first
        // row. Even the largest quarter occupies less than two full slots
        // plus the pre and mixture coefficients.
        let fields = [
            (v.wide, 81920, 256),
            (v.pre, 16, 256 + 2 * STRIDE),
            (m.mix, 80, 256 + 2 * STRIDE + 1023 * 16),
        ];
        let count = if next == RowsFor::Experts { 3 } else { 2 };
        out.push(fence());
        for send in [true, false] {
            for peer in 0..4 {
                if peer == rank {
                    continue;
                }
                let (from, to) = if send { (rank, peer) } else { (peer, rank) };
                let old = interval(before, from);
                let new = interval(after, to);
                let first = old.start.max(new.start);
                let end = old.end.min(new.end);
                if first >= end {
                    continue;
                }
                for &(field, width, offset) in &fields[..count] {
                    let bytes = (end - first) * width;
                    let here = field.part(first * width, bytes);
                    let slot = m.boxes[to].part(offset + (first - new.start) * width, bytes);
                    let (from, to) = if send { (here, slot) } else { (slot, here) };
                    out.push(Step::Copy { from, to });
                }
            }
            out.push(fence());
        }
    }

    // The rail splits each field into four equal byte ranges. The start
    // of each range can lie up to three rows before its first owned row.
    // The previous rank has the missing bytes. X's last Engram meeting
    // already released the boxes. Y must release its last posted sum.
    fn stage_edges(&self, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rank = m.rank.index() % 4;
        let (mut fence, _) = self.read_board(m.layers.end);
        if matches!(m.stage, Stage::Y | Stage::First) {
            out.push(fence());
        }
        let fields = |to: usize| {
            [(v.wide, 81920, 256), (v.pre, 16, 256 + 3 * 81920)].map(|(field, width, offset)| {
                let start = to as u64 * r.rows as u64 * width / 4;
                let size = to as u64 * quarter(r.rows) as u64 * width - start;
                (field.part(start, size), m.boxes[to].part(offset, size))
            })
        };
        if rank < 3 {
            for (from, to) in fields(rank + 1) {
                out.push(Step::Copy { from, to });
            }
        }
        out.push(fence());
        if rank > 0 {
            for (to, from) in fields(rank) {
                out.push(Step::Copy { from, to });
            }
        }
        out.push(fence());
    }

    fn append_keys(&self, c: attention::Compress, out: &mut Vec<Step>) {
        self.append_keys_at(20, c, out);
    }

    fn append_keys_at(&self, i: usize, c: attention::Compress, out: &mut Vec<Step>) {
        use attention::{LatentPromptPair, LatentPromptSingle};
        use doors::Launch;
        let rows = c.rows;
        let rank = self.m.rank.index() % 4;
        let status = self.m.boxes[rank].part(0, 4);
        for step in crate::compress(c, status) {
            match step {
                Launch::AttentionLatentSingle(x) if rows >= 256 => {
                    out.push(
                        LatentPromptSingle {
                            rows,
                            hidden: x.hidden,
                            matrix: x.matrix,
                            state: x.state,
                        }
                        .into(),
                    );
                }
                Launch::AttentionLatentPair(x) if self.m.rank.count() == 8 && rows >= 256 && self.stream_rows().1 != rows => {
                    // Each rank projects its own contiguous quarter of 6-row Work groups (26,144 B
                    // each) and gathers the 17.8 MB state over NVLink, cutting FP32 FMA time 4x
                    // with bitwise-identical output.
                    let groups = (rows as u64).div_ceil(6);
                    let per = groups.div_ceil(4);
                    let span = |r: usize| {
                        let g0 = (r as u64 * per).min(groups);
                        let g1 = ((r as u64 + 1) * per).min(groups);
                        (g0, g1)
                    };
                    let (g0, g1) = span(rank);
                    let r0 = (g0 * 6).min(rows as u64);
                    let r1 = (g1 * 6).min(rows as u64);
                    let my_rows = (r1 - r0) as i32;
                    let mine = x.state.part(g0 * 26144, (g1 - g0) * 26144);
                    out.push(
                        LatentPromptPair {
                            rows: my_rows,
                            hidden: x.hidden.part(r0 * 5120 * 2, my_rows as u64 * 5120 * 2),
                            matrix: x.matrix,
                            state: mine,
                        }
                        .into(),
                    );
                    let (mut fence, spread) = self.read_board(i);
                    out.push(fence());
                    out.push(spread(mine, 256 + g0 * 26144));
                    out.push(fence());
                    for peer in 0..4 {
                        if peer == rank {
                            continue;
                        }
                        let (p0, p1) = span(peer);
                        if p1 > p0 {
                            let len = (p1 - p0) * 26144;
                            out.push(Step::Copy {
                                from: self.m.boxes[rank].part(256 + p0 * 26144, len),
                                to: x.state.part(p0 * 26144, len),
                            });
                        }
                    }
                    out.push(fence());
                }
                Launch::AttentionLatentPair(x) if rows >= 256 => {
                    out.push(
                        LatentPromptPair {
                            rows,
                            hidden: x.hidden,
                            matrix: x.matrix,
                            state: x.state,
                        }
                        .into(),
                    );
                }
                other => out.push(Step::Run(other)),
            }
        }
    }

    /// Normalise the joined columns before the index sees them. The position
    /// stamped for row zero is also the start of the current contiguous window.
    fn attention_at(&self, i: usize, keep: i32, place: Where, out: &mut Vec<Step>) {
        use attention::*;
        let Self { m, r, v } = *self;
        let rows = r.rows;
        let n = rows as u64;
        let first = rows - keep;
        let skip = first as u64;
        let slot = &m.slots[r.slot];
        let w = |name: &str| m.span(&format!("{i}.{name}"));
        let owner = match i {
            2..20 => Some(2 + 6 * ((i - 2) / 6)),
            20..40 => Some(20),
            _ => None,
        };
        let ratio = if (2..20).contains(&i) { 2 } else { 1 };
        let groups = m.cap.div_ceil(ratio as u32) as i32;
        let mut scratch = Arrays(m.temp);
        let positions = scratch.take(n * 8);
        let valid = scratch.take(n);
        let angles = scratch.take(n * 256);
        let work = scratch.0;

        let hidden = match place {
            Where::Here(spot) | Where::Ask(_, spot) => spot,
            Where::Answer(_) => m.hidden,
        };
        if let Where::Answer(chunk) = place {
            self.question(chunk, i, hidden, out);
            out.push(
                LatentPromptClock {
                    rows,
                    indexed: owner.is_some(),
                    meta: m.meta,
                    positions,
                    valid,
                    angles,
                }
                .into(),
            );
            let matrix = scratch.take(8192 * 1280 * 2);
            let mut qb = Arrays(w("qb"));
            out.push(qb.restore(1280, 8192, 1, matrix));
            qb.end();
            out.push(cut(rows, 1280, 8192, 1, m.low, matrix, m.q));
        } else {
            let (offset, count, low, window) = match place {
                Where::Ask(..) => self.projection(),
                _ => (0, rows, m.low, m.window),
            };
            let mut pack = Arrays(w("six.latent"));
            let matrix = scratch.take(8192 * 1280 * 2);
            let joined = scratch.take(n * 1792 * 2);
            let query = scratch.take(n * 1280 * 2);
            let keys = scratch.take(n * 512 * 2);
            out.push(
                LatentPrompt8 {
                    codes0: pack.take(1280 * 5120),
                    scale0: pack.take(1280 * 160 * 4),
                    codes1: pack.take(512 * 5120),
                    scale1: pack.take(512 * 160 * 4),
                    output: matrix,
                }
                .into(),
            );
            let input = hidden.from(offset as u64 * 10240);
            out.push(cut(count, 5120, 1792, 1, input, matrix, joined));
            out.push(
                LatentPromptSplit {
                    rows: count,
                    first: offset,
                    indexed: owner.is_some(),
                    meta: m.meta,
                    joined,
                    query,
                    keys,
                    positions,
                    valid,
                    angles,
                }
                .into(),
            );
            let norm = pack.take(1280 * 4);
            out.push(
                LatentWindow {
                    rows: count,
                    input: keys,
                    weight: pack.take(512 * 4),
                    angles,
                    output: window,
                }
                .into(),
            );
            if keep > 0 {
                out.push(
                    LatentNorm1280 {
                        rows: count,
                        input: query,
                        weight: norm,
                        output: low,
                    }
                    .into(),
                );
                if matches!(place, Where::Here(_)) {
                    out.push(pack.restore(1280, 8192, 1, matrix));
                    pack.end();
                    out.push(cut(
                        keep,
                        1280,
                        8192,
                        1,
                        m.low.from(skip * 2560),
                        matrix,
                        m.q,
                    ));
                }
            }
        }
        if let Some(source) = owner {
            let cache = slot.cache[&source];
            if i == source && !matches!(place, Where::Answer(_)) {
                let matrix = w("six.compress");
                let c = Compress {
                    rows,
                    ratio,
                    groups,
                    meta: m.meta,
                    matrix,
                    span: bytes(matrix),
                    hidden,
                    temp: work,
                    tails: slot.tails.get(&i).copied(),
                    cache,
                };
                self.append_keys_at(i, c, out);
            }
        }
        if let Where::Ask(chunk, _) = place {
            self.retain_window(i, positions, slot.rings[&i], out);
            self.question(chunk, i, hidden, out);
            return;
        }
        if keep == 0 {
            out.push(
                LatentPublish {
                    rows,
                    positions,
                    window: m.window,
                    ring: slot.rings[&i],
                }
                .into(),
            );
            return;
        }
        if let Some(source) = owner {
            let cache = slot.cache[&source];
            if i == source || (i > 20 && i.is_multiple_of(4)) {
                let matrix = w("six.index");
                let index = Select {
                    rows,
                    ratio,
                    groups,
                    level: i32::from(i >= 20) + i32::from(i > 20),
                    meta: m.meta,
                    matrix,
                    span: bytes(matrix),
                    hidden,
                    low: m.low,
                    cache,
                    blocks: (i >= 20).then_some(v.blocks),
                    chosen: v.chosen,
                    temp: work,
                };
                self.read_index(
                    i,
                    index,
                    [positions, valid, angles],
                    matches!(place, Where::Answer(_)),
                    out,
                );
            }
        }

        let mut pack = Arrays(w("six.out"));
        let ring = slot.rings[&i];
        let earlier = (i < 20 || !r.alone).then_some(ring);
        let sink = pack.take(64);
        let mut room = Arrays(work);
        // On a full pass the query storage dies after the scores. Reuse
        // it for the answers, fitting an aligned key table alongside the
        // scores even on Y. A suffix still needs its offset into the
        // original window. Small passes read the interleaved keys in place.
        let score_bytes = n * 16 * 640 * 4;
        let hot_bytes = groups as u64 * 288;
        let (seen, reduced) = if let Some(s) = owner
            && let Some(ring) = earlier
            && keep == rows
            && rows >= 1024
            && score_bytes + hot_bytes.next_multiple_of(256) <= work.bytes
        {
            let hot = room.take(hot_bytes);
            let scores = room.take(score_bytes);
            out.push(
                LatentPromptHot {
                    rows,
                    groups,
                    ratio,
                    meta: m.meta,
                    cache: slot.cache[&s],
                    output: hot,
                }
                .into(),
            );
            out.push(
                LatentScores {
                    rows,
                    groups,
                    ratio,
                    positions,
                    valid,
                    angles,
                    ring,
                    window: m.window,
                    chosen: v.chosen,
                    cache: hot,
                    query: m.q,
                    scores,
                }
                .into(),
            );
            out.push(
                LatentValues {
                    rows,
                    groups,
                    ratio,
                    positions,
                    valid,
                    angles,
                    ring,
                    window: m.window,
                    chosen: v.chosen,
                    cache: hot,
                    sink,
                    scores,
                    output: m.q,
                }
                .into(),
            );
            room = Arrays(work);
            (m.q, m.hidden)
        } else {
            let seen = room.take(keep as u64 * 8192 * 2);
            out.push(
                LatentPromptRead {
                    rows,
                    keep,
                    groups,
                    ratio,
                    positions,
                    valid,
                    angles,
                    ring: earlier,
                    window: m.window,
                    chosen: owner.map(|_| v.chosen),
                    cache: owner.map(|s| slot.cache[&s]),
                    query: m.q,
                    sink,
                    scores: room.0,
                    output: seen,
                }
                .into(),
            );
            (seen, m.q)
        };
        // No row in the new chunk may overwrite an older ring entry until
        // every query has seen its own 128-row causal window.
        out.push(
            LatentPublish {
                rows,
                positions,
                window: m.window,
                ring,
            }
            .into(),
        );
        let weights = room.0;
        out.push(pack.restore(4096, 1024, 2, weights));
        out.push(cut(keep, 4096, 1024, 2, seen, weights, reduced));
        out.push(pack.restore(2048, 5120, 1, weights));
        pack.end();
        if matches!(place, Where::Answer(_)) || self.stream_rows().1 != rows {
            let d = self.posted(m.result, keep);
            out.push(
                LatentPromptOutput {
                    rows: keep,
                    rank: d.rank,
                    cards: d.cards,
                    stride: d.stride,
                    box0: d.box0,
                    box1: d.box1,
                    box2: d.box2,
                    box3: d.box3,
                    input: reduced,
                    matrix: weights,
                    output: d.hidden,
                }
                .into(),
            );
        } else {
            out.push(cut(keep, 2048, 5120, 1, reduced, weights, m.result));
        }
    }

    /// A question has eight heads from each rank. Exchange the four parts once.
    /// Rank j scores the jth quarter of the live cache for every question,
    /// then picks the winners of the jth quarter of the rows in each slice.
    fn read_index(
        &self,
        i: usize,
        index: attention::Select,
        stamp: [Spot; 3],
        remote: bool,
        out: &mut Vec<Step>,
    ) {
        use attention::*;
        let [positions, valid, angles] = stamp;
        let m = self.m;
        let rank = m.rank.index() % 4;
        let Select {
            rows,
            groups,
            ratio,
            meta,
            hidden,
            low,
            cache,
            blocks,
            chosen,
            temp,
            matrix,
            ..
        } = index;
        let n = rows as u64;
        let mut pack = Arrays(matrix);
        let mut room = Arrays(temp);
        // Ratio two reads the shared sources 2, 8, 14. Here using all
        // heads at each home rank avoids exchanging another set of asks.
        // The other geometry keeps the questions packed and splits places.
        let pushing = ratio == 2 && rows >= 256;
        let keys = room.take(groups as u64 * if pushing { 256 } else { 68 });
        let query = room.take(n * 2048);
        let weights = room.take(n * 16);
        let packed = room.take(n * 560);
        let matrix = pack.take(1024 * 1280 * 2);
        if remote {
            out.push(
                LatentPromptQueries {
                    rows,
                    low,
                    matrix,
                    angles,
                    query,
                }
                .into(),
            );
            out.push(Step::Copy {
                to: weights,
                from: hidden.part(0, weights.bytes),
            });
        } else if rows >= 128 {
            out.push(
                LatentPromptAsk {
                    rows,
                    low,
                    matrix,
                    angles,
                    hidden,
                    project: pack.take(8 * 5120 * 2),
                    query,
                    weights,
                }
                .into(),
            );
        } else {
            out.push(
                LatentAsk {
                    rows,
                    low,
                    matrix,
                    angles,
                    hidden,
                    project: pack.take(8 * 5120 * 2),
                    query,
                    weights,
                }
                .into(),
            );
        }
        pack.end();

        let (mut fence, spread) = self.read_board(i);
        let local = m.boxes[rank];
        let asks = 256;
        // Only PUSH needs four partial sums per result. Keep the
        // reduced rows in private scratch, leaving the entire exchange
        // area after the picks for the four equally sized stripes.
        let stride = (groups as u64).next_multiple_of(64);
        let picks = asks
            + if pushing {
                0
            } else {
                (n * 4 * 560).next_multiple_of(256)
            };
        let lists = picks + n * 2048;
        let tables = lists + if i == 20 { n * 8192 } else { 0 };
        let columns = if pushing { 4 } else { 1 };
        let limit = if pushing { 256 } else { n.div_ceil(64) * 16 };
        let part = ((local.bytes - tables) / (columns * 2 * stride) / 16 * 16).min(limit);
        assert!(
            part >= 16,
            "a score slice must fit sixteen rows on each rank"
        );
        let stripe = part * stride * 2;
        let [table0, table1, table2, table3] = m.boxes.map(|b| b.part(tables, stripe * columns));
        let scores = if pushing {
            room.take(stripe)
        } else {
            [table0, table1, table2, table3][rank]
        };
        let scratch = room.0;
        // The exchange area still belongs to the preceding sum until the first
        // fence. The fault word is common to packing and the board's meetings.
        out.push(fence());
        if pushing {
            out.push(
                LatentPromptExpand {
                    rows,
                    groups,
                    ratio,
                    meta,
                    cache,
                    output: keys,
                }
                .into(),
            );
        } else {
            out.push(
                LatentPack {
                    rows,
                    query,
                    weights,
                    packed,
                    status: local.part(0, 4),
                }
                .into(),
            );
            out.push(spread(packed, asks + rank as u64 * n * 560));
            out.push(
                LatentPromptKeys {
                    rows,
                    groups,
                    ratio,
                    meta,
                    cache,
                    output: keys,
                }
                .into(),
            );
            out.push(fence());
        }
        for first in (0..n).step_by(4 * part as usize) {
            let count = (n - first).min(4 * part);
            // Four two-bit rank IDs per order, one order for each of
            // the 48 pieces used above the FP16 reduction threshold.
            let orders = [0x0e0e0e0e; 12];
            if pushing {
                let [box0, box1, box2, box3] = [table0, table1, table2, table3];
                out.push(
                    LatentPromptPush {
                        rows,
                        groups,
                        rank: rank as i32,
                        ratio,
                        first: first as i32,
                        count: count as i32,
                        part: part as i32,
                        meta,
                        query,
                        weights,
                        keys,
                        box0,
                        box1,
                        box2,
                        box3,
                    }
                    .into(),
                );
                out.push(fence());
                out.push(
                    LatentPromptTake {
                        rows,
                        groups,
                        rank: rank as i32,
                        ratio,
                        count: count as i32,
                        part: part as i32,
                        orders,
                        meta,
                        inbox: local.part(tables, 4 * stripe),
                        scores,
                    }
                    .into(),
                );
            } else {
                out.push(
                    LatentPromptPlace {
                        rows,
                        groups,
                        rank: rank as i32,
                        ratio,
                        first: first as i32,
                        count: count as i32,
                        part: part as i32,
                        orders,
                        meta,
                        asked: local.part(asks, n * 4 * 560),
                        keys,
                        table0,
                        table1,
                        table2,
                        table3,
                    }
                    .into(),
                );
                out.push(fence());
            }
            let start = first + rank as u64 * part;
            if start < first + count {
                let len = part.min(first + count - start);
                let rows = len as i32;
                let stride = stride as i32;
                let positions = positions.from(start * 8);
                let valid = valid.from(start);
                let mut work = Arrays(scratch);
                let chosen = work.take(len * 2048);
                if i > 20 {
                    let blocks = blocks.expect("source 20 blocks").from(start * 8192);
                    out.push(
                        LatentRefine {
                            status: local.part(0, 4),
                            rows,
                            groups,
                            stride,
                            positions,
                            valid,
                            scores,
                            blocks,
                            chosen,
                        }
                        .into(),
                    );
                } else {
                    if i == 20 {
                        let blocks = work.take(len * 8192);
                        out.push(
                            LatentBlocks {
                                rows,
                                groups,
                                stride,
                                positions,
                                valid,
                                scores,
                                blocks,
                                peaks: work.0,
                            }
                            .into(),
                        );
                        out.push(spread(blocks, lists + start * 8192));
                    }
                    let state = work.0;
                    out.push(
                        LatentClear {
                            rows,
                            groups,
                            state,
                            chosen,
                        }
                        .into(),
                    );
                    macro_rules! select {
                        ($($phase:ident),*) => {$(
                            out.push($phase { rows, groups, stride, ratio, positions, valid, scores, state, chosen }.into());
                        )*}
                    }
                    select!(LatentHigh, LatentLow, LatentCounts, LatentPick);
                }
                out.push(spread(chosen, picks + start * 2048));
            }
            // All four ranks enter even if a short final slice gave one no rows.
            out.push(fence());
        }
        out.push(Step::Copy {
            from: local.part(picks, n * 2048),
            to: chosen.part(0, n * 2048),
        });
        if i == 20 {
            out.push(Step::Copy {
                from: local.part(lists, n * 8192),
                to: blocks.expect("source 20 blocks").part(0, n * 8192),
            });
        }
        out.push(fence());
    }

    fn read_board(&self, i: usize) -> (impl FnMut() -> Step, impl Fn(Spot, u64) -> Step) {
        use attention::{LatentPromptMeet, LatentPromptSpread};
        let m = self.m;
        let meta = m.meta;
        let rows = self.r.rows;
        let rank = m.rank.index() % 4;
        let [box0, box1, box2, box3] = m.boxes.map(|b| b.part(0, 256));
        let mut phase = 0;
        let fence = move || {
            phase += 1;
            Step::from(LatentPromptMeet {
                rank: rank as i32,
                rows,
                layer: i as i32,
                phase,
                meta,
                box0,
                box1,
                box2,
                box3,
            })
        };
        (fence, move |input: Spot, offset: u64| {
            let [dst0, dst1, dst2, dst3] = m.boxes.map(|b| b.part(offset, input.bytes));
            Step::from(LatentPromptSpread {
                length: bytes(input),
                input,
                dst0,
                dst1,
                dst2,
                dst3,
            })
        })
    }

    fn read_engram(&self, i: usize, out: &mut Vec<Step>) {
        let m = self.m;
        let rows = self.r.rows;
        let rank = m.rank.index() % 4;
        let mut pack = Arrays(m.span(&format!("{i}.six.engram")));
        let mut room = Arrays(m.temp);
        let table = room.take(rows as u64 * 6144 * 2);
        let matrix = room.take(6144 * 6400 * 2);
        let part = m.q.part(0, rows as u64 * 6400 * 2);
        out.push(
            state::FlashReadRows {
                rows,
                features: m.features[usize::from(i == 14)],
                output: table,
            }
            .into(),
        );
        out.push(pack.restore(6144, 6400, 1, matrix));
        out.push(cut(rows, 6144, 6400, 1, table, matrix, part));
        // Rank order, each stripe contiguous. A fence protects the previous
        // sum, the second publishes the stripes, the last releases them.
        let (mut fence, spread) = self.read_board(i);
        let (at, take) = self.stream_rows();
        let stripe = take as u64 * 6400 * 2;
        out.push(fence());
        out.push(if take == rows {
            spread(part, 256 + rank as u64 * stripe)
        } else {
            // Pack the four senders tightly even on a short last rank.
            let [dst0, dst1, dst2, dst3] = std::array::from_fn(|to| {
                let length = owned(rows, to).1 as u64 * 6400 * 2;
                m.boxes[to].part(256 + rank as u64 * length, quarter(rows) as u64 * 6400 * 2)
            });
            attention::LatentPromptScatter {
                rows,
                input: part,
                dst0,
                dst1,
                dst2,
                dst3,
            }
            .into()
        });
        out.push(fence());
        let weight = pack.take(4 * 5120 * 4);
        if take != 0 {
            out.push(
                state::FlashReadGate {
                    rows: take,
                    vectors: m.boxes[rank].part(256, 4 * stripe),
                    weight,
                    wide: self.v.local(at).0,
                }
                .into(),
            );
        }
        pack.end();
        out.push(fence());
    }

    pub(crate) fn stream_rows(&self) -> (u64, i32) {
        let rows = self.r.rows;
        if rows >= 8 {
            owned(rows, self.m.rank.index() % 4)
        } else {
            (0, rows)
        }
    }

    fn read_mix(&self, i: usize, kind: Mix, out: &mut Vec<Step>) -> Spot {
        let Self { m, r, v } = *self;
        let (name, previous, mix) = match kind {
            Mix::Attention | Mix::Layer20Quarter => ("attn", None, m.mix),
            Mix::FirstQuestion(bank) => ("attn", None, bank),
            Mix::NextQuestion(write, bank) => ("attn", Some(write), bank),
            Mix::Experts(write) => ("ffn", write, m.mix),
        };
        let (at, rows) = self.stream_rows();
        let matrix = m.span(&format!("{i}.{name}"));
        let (wide, pre) = v.local(at);
        let mut work = Arrays(m.temp);
        let dots = work.take(rows as u64 * 20 * 24 * 4);
        let squares = work.take(rows as u64 * 20 * 4);
        if rows != 0 {
            out.push(if let Some(write) = previous {
                assert_eq!((write.rows, write.wide), (rows, wide));
                state::FlashReadUpdate {
                    rows,
                    mix: write.mix,
                    result: write.result,
                    wide,
                    matrix,
                    dots,
                    squares,
                }
                .into()
            } else {
                state::FlashReadFold {
                    rows,
                    wide,
                    matrix,
                    dots,
                    squares,
                }
                .into()
            });
        }
        // An assisted question takes just this rank's QA and window.
        // The two compressors still read the full input on every rank.
        let local = matches!(kind, Mix::Layer20Quarter)
            || matches!(kind, Mix::FirstQuestion(_) | Mix::NextQuestion(..)) && !assist::source(i);
        if rows == r.rows || local {
            out.push(
                state::FlashReadMix {
                    rows,
                    wide,
                    matrix,
                    dots,
                    squares,
                    hidden: m.hidden.part(at * 10240, rows as u64 * 10240),
                    pre,
                    mix,
                }
                .into(),
            );
            return m.hidden;
        }

        // The expert join always meets in the six lower slots before
        // another stage can receive a strip. X also owns the question
        // input until its last reader. Y may stop after the mirror.
        let direct = m.stage == Stage::X || matches!(kind, Mix::Experts(_) | Mix::FirstQuestion(_) | Mix::NextQuestion(..));
        let base = if direct { INPUT } else { 256 };
        let [dst0, dst1, dst2, dst3] = m
            .boxes
            .map(|b| b.part(base + at * 10240, rows as u64 * 10240));
        let (mut fence, _) = self.read_board(i);
        out.push(fence());
        if rows != 0 {
            out.push(
                state::FlashReadPost {
                    rows,
                    wide,
                    matrix,
                    dots,
                    squares,
                    pre,
                    mix: if m.stage == Stage::X || matches!(kind, Mix::FirstQuestion(_) | Mix::NextQuestion(..)) {
                        mix
                    } else {
                        mix.from(at * 80)
                    },
                    dst0,
                    dst1,
                    dst2,
                    dst3,
                }
                .into(),
            );
        }
        out.push(fence());
        let size = r.rows as u64 * 10240;
        let input = m.boxes[m.rank.index() % 4].part(base, size);
        if direct {
            return input;
        }
        out.push(Step::Copy {
            from: input,
            to: m.hidden.part(0, size),
        });
        out.push(fence());
        m.hidden
    }

    // OB, the route join and the following sum must agree on the same
    // local quarter and peer stride. P returns only its own quarter to X.
    fn posted(&self, result: Spot, rows: i32) -> links::SumPosted {
        let m = self.m;
        assert!(rows >= 8);
        let rank = m.rank.index() % 4;
        let bytes = quarter(rows) as u64 * 10240;
        let [box0, box1, box2, box3] = m.boxes;
        links::SumPosted {
            rows,
            rank: rank as i32,
            cards: 4,
            // The expert output always lands in hidden. A P answer
            // can be followed directly by a full-stride rail receive.
            stride: if m.stage == Stage::X || result == m.hidden {
                SUM_SLOT
            } else {
                STRIDE
            } as i32,
            box0,
            box1,
            box2,
            box3,
            hidden: result.part(rank as u64 * bytes, bytes),
        }
    }

    // A following fold can consume this expansion directly. At the
    // boundary of an Engram or a stage it must be a separate write.
    fn read_sum(
        &self,
        result: Spot,
        mix: Spot,
        out: &mut Vec<Step>,
    ) -> Option<state::FlashReadWrite> {
        let Self { m, r, v } = *self;
        let (at, rows) = self.stream_rows();
        out.push(if rows != r.rows {
            self.posted(result, r.rows).into()
        } else {
            let [box0, box1, b, c] = m.boxes;
            links::Sum {
                rows: r.rows,
                rank: (m.rank.index() % 4) as i32,
                cards: 4,
                stride: STRIDE as i32,
                box0,
                box1,
                box2: Some(b),
                box3: Some(c),
                width: 5120,
                hidden: result,
            }
            .into()
        });
        (rows != 0).then(|| state::FlashReadWrite {
            rows,
            mix: if m.stage == Stage::X {
                mix
            } else {
                mix.from(at * 80)
            },
            result: result.from(at * 10240),
            wide: v.local(at).0,
        })
    }

    fn read_bank(&self, i: usize, hidden: Spot, out: &mut Vec<Step>) {
        let route = self.read_routes(i, hidden, out);
        self.products(i, route, Traffic::Cards, out);
    }

    pub(crate) fn time_read(&self, together: bool, out: &mut Vec<Step>) {
        let m = self.m;
        let layer = self.r.layers.start;
        let (mut fence, _) = self.read_board(layer);
        let bytes = 16 * pack::deepseek::words::QUARTER as u64;
        out.push(fence());
        out.push(experts::TimeRead {
            rank: (m.rank.index() % 4) as i32,
            source: m.span(&format!("{layer}.up")).part(0, bytes),
            ticks: m.temp.part(bytes, 8),
            copy: m.temp.part(0, bytes),
            times: m.prices.expect("board timing words").part(if together { 32 } else { 16 }, 16),
        }.into());
        out.push(fence());
    }

    fn read_routes(&self, i: usize, hidden: Spot, out: &mut Vec<Step>) -> Routed {
        let m = self.m;
        let rows = self.r.rows;
        let w = |name: &str| m.span(&format!("{i}.{name}"));
        let [gains, ids, ..] = m.route;
        // GATE_ROWS, then post the 48 bytes of each route, not the 1536
        // bytes of its logits. All ranks fence even for an empty last slice.
        let rank = m.rank.index() % 4;
        let size = rows as u64 * 24;
        // The input meeting releases these slots. The join's sum
        // meets again after every rank has read its IDs and gains.
        let direct = self.stream_rows().1 != rows;
        let offset = if direct { ROUTES } else { 256 };
        let posted = m.boxes.map(|b| b.part(offset, 2 * size));
        let [dst0, dst1, dst2, dst3] = posted;
        let (mut fence, _) = self.read_board(i);
        out.push(
            experts::FlashLogits {
                rows,
                rank: rank as i32,
                hidden,
                router: w("router"),
                logits: m.temp,
            }
            .into(),
        );
        if !direct {
            out.push(fence());
        }
        let Choice { bias, kinds, picture_bias } = self.choice(i);
        out.push(
            experts::FlashChoose {
                rows,
                rank: rank as i32,
                bias,
                logits: m.temp,
                dst0,
                dst1,
                dst2,
                dst3,
                kinds,
                picture_bias,
            }
            .into(),
        );
        out.push(fence());
        let weights = posted[rank].part(0, size);
        let choices = posted[rank].part(size, size);
        let (gains, ids) = if direct {
            (weights, choices)
        } else {
            out.push(Step::Copy {
                from: weights,
                to: gains.part(0, size),
            });
            out.push(Step::Copy {
                from: choices,
                to: ids.part(0, size),
            });
            out.push(fence());
            (gains, ids)
        };

        Routed { hidden, gains, ids }
    }

    fn shared_product(&self, i: usize, hidden: Spot, out: &mut Vec<Step>) {
        let m = self.m;
        let rows = self.r.rows;
        let w = |name: &str| m.span(&format!("{i}.{name}"));
        let mut shared = Arrays(w("six.shared"));
        out.push(shared.restore(5120, 576, 2, m.temp));
        out.push(cut(rows, 5120, 1152, 1, hidden, m.temp, m.q));
        out.push(
            experts::FlashAct {
                rows,
                middle: m.q,
                output: m.low,
            }
            .into(),
        );
        let [low, scale, top] = [16, 8, 4].map(|n| shared.take(160 * 18 * 32 * n));
        shared.end();
        out.push(
            experts::FlashThird {
                low,
                scale,
                top,
                output: m.temp,
            }
            .into(),
        );
        out.push(
            attention::LatentPromptDown {
                rows,
                input: m.low,
                matrix: m.temp,
                output: m.result,
            }
            .into(),
        );
    }

    /// Four-part EXL3 routed experts for a read of 7..=4,092 rows, writing or adding weighted partial sums.
    pub(crate) fn exl3_read(
        &self,
        hidden: Spot,
        ids: Spot,
        gains: Spot,
        exl3: &Exl3Layer,
        output: Spot,
        add: i32,
    ) -> Step {
        let Self { m, r, .. } = *self;
        let avail = m.temp.bytes.saturating_sub(524_288) / 21_760;
        let slots = if avail >= 24_552 { 24_552 } else { (avail & !63).clamp(8_448, 24_552) } as i32;
        experts::Exl3Read {
            status: m.boxes[m.rank.index() % 4].part(0, 4),
            rows: r.rows,
            held: exl3.held,
            words: exl3.words,
            add,
            slots,
            hidden,
            ids,
            gains,
            local: exl3.local,
            blocks: exl3.blocks,
            bits: exl3.bits,
            off: exl3.off,
            scales: exl3.scales,
            tr: exl3.tr,
            scratch: m.temp,
            output,
        }
        .into()
    }

    fn products(&self, i: usize, route: Routed, traffic: Traffic, out: &mut Vec<Step>) {
        let Routed { hidden, gains, ids } = route;
        let m = self.m;
        let rows = self.r.rows;
        let [_, _, plan, order] = m.route;
        let status = m.boxes[m.rank.index() % 4].part(0, 4);
        if let Some(exl3) = m.exl3.get(&i) {
            self.shared_product(i, hidden, out);
            // Add weighted EXL3 sums directly into `m.result` (shared) using `m.temp` as scratch,
            // then compute resident native routes into `m.temp` (zeroing EXL3 routes) for FlashJoin / FlashJoinPost.
            out.push(self.exl3_read(hidden, ids, gains, exl3, m.result, 1));
            out.push(
                experts::MixedRead {
                    status,
                    rows,
                    hidden,
                    ids,
                    plan,
                    order,
                    mid: m.q,
                    output: m.temp,
                    slots: exl3.native_count,
                    places: exl3.native_local,
                    cache: exl3.native_cache,
                }
                .into(),
            );
        } else {
            let selected = match m.caches.get(&i).and_then(|c| c.misses()) {
                Some(places) if traffic != Traffic::Cards => {
                    let prices = m.prices.expect("processor and board times");
                    // The plan holds 1,153 records. Its unused tail outlives both multiplies.
                    let flags = plan.part(1153 * 16, 386 * 4);
                    out.push(experts::SplitRead {
                        status, rows, ids, places, selected: flags,
                        processor: prices.part(0, 16),
                        links: prices.part(if traffic == Traffic::Together { 32 } else { 16 }, 16),
                    }.into());
                    if let Some(mail) = m.processor_mail {
                        out.push(experts::HostPost {
                            status, rows, layer: i as i32, mail, selected: flags, hidden, ids, gains,
                        }.into());
                    }
                    // The other three ranks must not start fetching before the rows go out.
                    let (mut fence, _) = self.read_board(i);
                    out.push(fence());
                    Some(flags)
                }
                _ => None,
            };
            self.shared_product(i, hidden, out);
            // Both projection buffers are dead. The 251,412,480 bytes at full
            // size belong to this rank alone. A peer can already be posting its sum.
            let ((gate, gate_scale), (down, down_scale)) = crate::round::expert_panels(m, i);
            let read = experts::FlashRead {
                status,
                rows,
                hidden,
                ids,
                gate,
                gate_scale,
                down,
                down_scale,
                plan: if selected.is_some() { plan.part(0, 1153 * 16) } else { plan },
                order,
                mid: m.q,
                output: m.temp,
            };
            match m.caches.get(&i) {
                Some(cache) => cache.read(read, selected, out),
                None => out.push(read.into()),
            }
            if let (Some(selected), Some(mail)) = (selected, m.processor_mail) {
                out.push(experts::HostSum {
                    status, rows, mail, selected, ids, add: 1, sum: m.result,
                }.into());
            }
        }
        let exl3_places = m.exl3.get(&i).map(|e| e.native_local);
        out.push(if self.stream_rows().1 != rows {
            let d = self.posted(m.hidden, rows);
            experts::FlashJoinPost {
                rows,
                rank: d.rank,
                cards: d.cards,
                stride: d.stride,
                box0: d.box0,
                box1: d.box1,
                box2: d.box2,
                box3: d.box3,
                routes: m.temp,
                gains,
                shared: m.result,
                output: d.hidden,
                ids: exl3_places.map(|_| ids),
                places: exl3_places,
            }
            .into()
        } else {
            experts::FlashJoin {
                rows,
                routes: m.temp,
                gains,
                shared: m.result,
                output: m.hidden,
                ids: exl3_places.map(|_| ids),
                places: exl3_places,
            }
            .into()
        });
    }
}

/// Shared prompt reads are for boards with the extra X planes on P. A piece
/// consumes its layer's answer (layer zero is local), finishes the experts,
/// and sends the next layer's question unless it releases the chunk to Y.
#[derive(Debug, PartialEq, Eq)]
pub struct ReadPiece {
    pub at: desk::Pos,
    pub layer: u8,
    pub slot: u8,
}

/// A whole chunk uses the desk's ordinary path. Only the three-slot
/// configuration can issue Share. On P the answers precede the mirror.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadingStep {
    Through {
        at: desk::Pos,
        rows: desk::Rows,
        depth: desk::Depth,
    },
    Share {
        /// Copy windows 1..13 and earlier pairs of sources 2 and 8 once.
        open: Option<desk::Pos>,
        pieces: Vec<ReadPiece>,
        y: Option<desk::Pos>,
        p: Option<desk::Pos>,
    },
}

impl crate::Policy {
    /// Predict a lone read with no interruption. Desk::next_pipeline
    /// issues the live orders, including the first admission on a slot.
    pub fn read_schedule(&self, mut r: desk::Reading) -> Result<Vec<ReadingStep>, &'static str> {
        use desk::{Depth, Model, Rows};
        if self.lag().len() != 2 {
            return Err("a shared prompt read needs X, Y and P");
        }
        if r.began > r.at || r.at >= r.end || r.end.0 > 1048576 {
            return Err("a shared prompt read needs a nonempty in-range prompt");
        }
        let mut steps = Vec::new();
        let mut group = Vec::new();
        let flush = |starts: &mut Vec<desk::Pos>, out: &mut Vec<ReadingStep>| {
            if starts.len() < 5 {
                for at in starts.drain(..) {
                    out.push(ReadingStep::Through {
                        at,
                        rows: Rows(4092),
                        depth: Depth::First { layers: 21 },
                    });
                }
                return;
            }
            // Three thirds contain four, five and five pieces respectively.
            // Issue one of each per turn. The middle chunk goes first to
            // give P enough time before X needs the next reply.
            for tick in 0..starts.len() + 4 {
                let active = |age| tick.checked_sub(age).filter(|&k| k < starts.len());
                let mut pieces = Vec::with_capacity(14);
                for turn in 0..5 {
                    for age in [1, 2, 0] {
                        let Some(k) = active(age) else { continue };
                        let layer = age * 14 / 3 + turn;
                        if layer < (age + 1) * 14 / 3 {
                            pieces.push(ReadPiece {
                                at: starts[k],
                                layer: layer as u8,
                                slot: (k % 3) as u8,
                            });
                        }
                    }
                }
                out.push(ReadingStep::Share {
                    open: (tick == 0).then_some(starts[0]),
                    pieces,
                    y: active(3).map(|k| starts[k]),
                    p: active(4).map(|k| starts[k]),
                });
            }
            starts.clear();
        };
        while r.at < r.end {
            let cut = self.next_chunk(&r);
            let next = r.at.plus(cut.rows);
            // The admission chunk starts at BOS or restores the slot.
            // At an exact power of two X also owns the sum order.
            if cut.rows == Rows(4092)
                && r.at > r.began
                && r.at.0.is_multiple_of(4)
                && !(next.0 / 2).is_power_of_two()
                && matches!(cut.depth, Depth::First { layers: 21 })
            {
                group.push(r.at);
            } else {
                flush(&mut group, &mut steps);
                steps.push(ReadingStep::Through {
                    at: r.at,
                    rows: cut.rows,
                    depth: cut.depth,
                });
            }
            r.at = next;
        }
        flush(&mut group, &mut steps);
        Ok(steps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Policy;
    use desk::{Depth, Pos, Reading, Rows};

    fn cold(end: u32) -> Reading {
        Reading {
            began: Pos(0),
            at: Pos(0),
            end: Pos(end),
            every_row: false,
            from_edge: true,
        }
    }

    // Full 4092-row chunks that stop after source 20. X sends
    // 83,820,528 bytes, Y receives in three strips and sends only
    // the 364,188-byte mirror to P. Price X-P shuttles separately.
    fn chunk_launches(steps: &[Step]) -> usize {
        use doors::Launch::*;
        steps
            .iter()
            .map(|step| match step {
                Step::Run(LinksShuttle(_)) => 4,
                Step::Run(LinksSum(_) | LinksSumRows(_) | ExpertsFlashRead(_)) => 3,
                Step::Run(
                    LinksSumPosted(_) | AttentionLatentPromptRead(_) | AttentionLatentPromptAsk(_),
                ) => 2,
                Step::Run(LinksStage(s)) => match (s.wide.is_some(), s.send) {
                    (true, 1) => 4,
                    (true, 0) => 12,
                    (false, 1) => 3,
                    (false, 0) => 5,
                    _ => unreachable!(),
                },
                Step::Run(_) => 1,
                _ => 0,
            })
            .sum()
    }

    fn check_posts(batch: &[Step], expected: usize) {
        use doors::Launch::*;
        let mut count = 0;
        for (i, step) in batch.iter().enumerate() {
            assert!(!matches!(step, Step::Run(LinksSumRows(_))));
            let Step::Run(LinksSumPosted(d)) = step else {
                continue;
            };
            count += 1;
            let (rows, rank, stride, boxes, local) = match &batch[i - 1] {
                Step::Run(AttentionLatentPromptOutput(p)) => (
                    p.rows,
                    p.rank,
                    p.stride,
                    [p.box0, p.box1, p.box2, p.box3],
                    p.output,
                ),
                Step::Run(ExpertsFlashJoinPost(p)) => (
                    p.rows,
                    p.rank,
                    p.stride,
                    [p.box0, p.box1, p.box2, p.box3],
                    p.output,
                ),
                _ => panic!("sum without its producer"),
            };
            assert_eq!((rows, rank, stride), (d.rows, d.rank, d.stride));
            assert_eq!(boxes, [d.box0, d.box1, d.box2, d.box3]);
            assert_eq!(local, d.hidden);
            assert_eq!(local.bytes, rows as u64 * 2560);
            match &batch[i + 1] {
                Step::Run(StateFlashReadWrite(w)) => {
                    assert_eq!(w.rows * 4, rows);
                    assert_eq!(w.result.part(0, local.bytes), local);
                }
                Step::Run(StateFlashReadUpdate(w)) => {
                    assert_eq!(w.rows * 4, rows);
                    assert_eq!(w.result.part(0, local.bytes), local);
                }
                Step::Run(LinksShuttle(t)) => {
                    assert_eq!(t.length as u64, local.bytes);
                    assert_eq!(t.input, Some(local));
                }
                _ => panic!("missing local sum consumer"),
            }
        }
        assert_eq!(count, expected);
    }

    fn check_mixes(batch: &[Step], shared: bool, rank: usize) {
        use doors::Launch::{AttentionLatentPromptMeet, StateFlashReadMix, StateFlashReadPost};
        let count = |f: fn(&doors::Launch) -> bool| {
            batch
                .iter()
                .filter(|s| matches!(s, Step::Run(d) if f(d)))
                .count()
        };
        // P takes thirteen questions. Only source layers 2 and 8 also
        // need every hidden row for their compressor on X.
        let local = if shared { 11 } else { 0 };
        // Fourteen consecutive OB-to-expert updates and on X another
        // twelve consecutive expert-to-question updates. Engrams at
        // layers 1 and 14 need the expansion separately.
        let adjacent = if shared { 26 } else { 14 };
        assert_eq!(
            count(|d| matches!(d, doors::Launch::StateFlashReadWrite(_))),
            28 - adjacent
        );
        assert_eq!(
            count(|d| matches!(d, doors::Launch::StateFlashReadUpdate(_))),
            adjacent
        );
        assert_eq!(count(|d| matches!(d, StateFlashReadPost(_))), 28 - local);
        assert_eq!(count(|d| matches!(d, StateFlashReadMix(_))), local);
        let mut routes = None;
        let mut banks = 0;
        use doors::Launch::{ExpertsFlashChoose, ExpertsFlashJoinPost, ExpertsFlashRead};
        for step in batch {
            match step {
                Step::Run(ExpertsFlashChoose(d)) => {
                    assert!(routes.is_none());
                    let slot = [d.dst0, d.dst1, d.dst2, d.dst3][rank];
                    assert!(slot.at >= 256 + (6 * 1023 + 4092) * 10240);
                    assert_eq!(slot.bytes, 4092 * 48);
                    routes = Some(slot);
                }
                Step::Run(ExpertsFlashRead(d)) => {
                    assert_eq!(d.ids, routes.unwrap().part(4092 * 24, 4092 * 24));
                }
                Step::Run(ExpertsFlashJoinPost(d)) => {
                    assert_eq!(d.gains, routes.take().unwrap().part(0, 4092 * 24));
                    banks += 1;
                }
                _ => {}
            }
        }
        assert_eq!(banks, 14);
        if shared {
            let mut copies = batch
                .iter()
                .filter_map(|s| match s {
                    Step::Copy { to, .. } => Some(to.bytes),
                    _ => None,
                })
                .collect::<Vec<_>>();
            let mut expected = vec![32; 1 + 16 + 1]; // one a piece, saved before the first and put back behind the last
            expected.extend([2046 * 356; 2]); // cache updates
            if rank != 3 {
                expected.extend([256 * 512 * 2; 13]); // retained windows
            }
            copies.sort_unstable();
            expected.sort_unstable();
            assert_eq!(copies, expected);
            assert_eq!(
                count(|d| matches!(d, doors::Launch::AttentionLatentPromptSpread(_))),
                if rank == 3 { 13 } else { 0 }
            );
            // 17 posts, 14 routers, two Engrams and thirteen retained rings.
            assert_eq!(
                count(|d| matches!(d, AttentionLatentPromptMeet(_))),
                17 * 2 + 14 + 2 * 3 + 13 * 2
            );
            let mut source = None;
            let mut weights = 0;
            for s in batch {
                match s {
                    Step::Run(doors::Launch::AttentionLatentPromptPair(d)) => {
                        source = Some(d.hidden)
                    }
                    Step::Run(doors::Launch::AttentionLatentPromptWeights(d)) => {
                        assert_eq!(source.take(), Some(d.hidden));
                        weights += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(weights, 2);
        }
        assert!(
            !batch
                .iter()
                .any(|s| matches!(s, Step::Copy { to, .. } if to.bytes == 4092 * 10240))
        );
    }

    fn check_engram(batch: &[Step], rank: usize) {
        use doors::Launch::{AttentionLatentPromptScatter, StateFlashReadGate};
        let stripe = 1023 * 6400 * 2;
        let mut posts = batch.iter().filter_map(|step| match step {
            Step::Run(AttentionLatentPromptScatter(d)) => Some(d),
            _ => None,
        });
        let mut gates = 0;
        for step in batch {
            if let Step::Run(StateFlashReadGate(g)) = step {
                let post = posts.next().unwrap();
                assert_eq!(post.rows, 4092);
                assert_eq!(post.input.bytes, 4 * stripe);
                assert_eq!(g.rows, 1023);
                assert_eq!(g.vectors.bytes, 4 * stripe);
                let local = [post.dst0, post.dst1, post.dst2, post.dst3][rank % 4];
                assert_eq!(local, g.vectors.part((rank % 4) as u64 * stripe, stripe));
                gates += 1;
            }
        }
        assert!(posts.next().is_none());
        assert_eq!(gates, [2, 0, 0][rank / 4]);
    }

    #[test]
    fn uneven_first_board() {
        use doors::Launch::*;
        use model::{Family, Part, Wishes};
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
        let fit = family.fit(32 << 30, &Wishes::default()).unwrap();
        for (rows, counts, job) in [
            (3623, [906, 906, 906, 905], Job::Short),
            (8, [2; 4], Job::Read),
            (9, [3, 3, 3, 0], Job::Last { save: true }),
            (10, [3, 3, 3, 1], Job::Read),
            (43, [11, 11, 11, 10], Job::Last { save: true }),
            (4089, [1023, 1023, 1023, 1020], Job::Short),
        ] {
            let r = Run {
                slot: 0,
                rows,
                after: if job == Job::Short { 3072 } else { 0 },
                layers: 0..14,
                begin: true,
                finish: true,
                job,
                bank: 1,
                seen: false,
                alone: false,
            };
            let mut meetings = Vec::new();
            for (rank, &count) in counts.iter().enumerate() {
                let share = &fit.parts[rank];
                let m = &share.m;
                let mut batch = Vec::new();
                Pass {
                    m,
                    r: &r,
                    v: &m.read,
                }
                .read_layers([true, true], &mut batch);
                let mut sums = 0;
                let mut posts = 0;
                let mut gates = 0;
                let mut phases = vec![];
                let start = rank as u64 * counts[0] as u64;
                for s in &batch {
                    match s {
                        Step::Run(LinksSum(_)) => panic!("full sum at {rows}"),
                        Step::Run(LinksSumPosted(d)) => {
                            assert_eq!((d.rows, d.rank), (rows, rank as i32));
                            assert_eq!(d.hidden.bytes, counts[0] as u64 * 10240);
                            sums += 1;
                        }
                        Step::Run(StateFlashReadPost(d)) => {
                            assert_eq!(d.rows, count);
                            assert_eq!(d.wide, m.read.wide.from(start * 81920));
                            assert_eq!(d.pre, m.read.pre.from(start * 16));
                            posts += 1;
                        }
                        Step::Run(StateFlashReadGate(d)) => {
                            assert_eq!(d.rows, count);
                            assert_eq!(d.wide, m.read.wide.from(start * 81920));
                            gates += 1;
                        }
                        Step::Run(AttentionLatentPromptMeet(d)) => {
                            phases.push((d.layer, d.phase, d.rows))
                        }
                        _ => {}
                    }
                }
                assert_eq!(sums, 28);
                // Compare the sender and receiver ranges with the byte
                // cuts of Frame::field, independent of the row program.
                for (base, width) in [(m.read.wide, 81920), (m.read.pre, 16)] {
                    let rail = rows as u64 * width / 4;
                    let sent = batch
                        .iter()
                        .filter_map(|s| match s {
                            Step::Copy { from, to } if from.meets(base) => Some((*from, *to)),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    let got = batch
                        .iter()
                        .filter_map(|s| match s {
                            Step::Copy { from, to } if to.meets(base) => Some((*from, *to)),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    let left = rank as u64 * rail;
                    let right = left + rail;
                    let first = start * width;
                    let end = (start + count as u64) * width;
                    assert_eq!(got.len(), usize::from(left < first));
                    if left < first {
                        assert_eq!(got[0].1, base.part(left, first - left));
                        assert_eq!(got[0].0.on, m.boxes[rank].on);
                    }
                    assert_eq!(sent.len(), usize::from(right < end));
                    if right < end {
                        assert_eq!(sent[0].0, base.part(right, end - right));
                        assert_eq!(sent[0].1.on, m.boxes[rank + 1].on);
                    }
                }
                assert_eq!((posts, gates), if count == 0 { (0, 0) } else { (28, 2) });
                if rank == 0 {
                    meetings = phases;
                } else {
                    assert_eq!(phases, meetings);
                }
                share.plan().audit(&batch).unwrap();
            }
        }
    }

    #[test]
    fn shorter_slices() {
        use model::{Family, On, Wishes};
        use std::collections::BTreeMap;
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
        let fit = family.fit(32 << 30, &Wishes::default()).unwrap();
        let r = Run {
            slot: 0,
            rows: 1024,
            after: 1024,
            layers: 27..28,
            begin: false,
            finish: true,
            job: Job::Read,
            bank: 1,
            seen: false,
            alone: false,
        };
        // Layer 27 needs 256 + 11*127 - 1024 = 629 rows, rounded
        // to 640. Intersect [384,544), [544,704), [704,864), [864,1024)
        // with the four original 256-row intervals by hand.
        for next in [RowsFor::Experts, RowsFor::Attention] {
            let mut sent = BTreeMap::new();
            let mut received = BTreeMap::new();
            for (rank, share) in fit.parts.iter().enumerate().take(8).skip(4) {
                let m = &share.m;
                let mut steps = vec![];
                Pass {
                    m,
                    r: &r,
                    v: &m.read,
                }
                .move_rows(27, 640, next, &mut steps);
                for s in steps {
                    let Step::Copy { from, to } = s else {
                        continue;
                    };
                    assert_eq!(from.bytes, to.bytes);
                    if let On::Peer(peer) = to.on {
                        let key = (rank, peer as usize, from);
                        assert_eq!(sent.insert(key, (to.at, to.bytes)), None);
                    } else {
                        assert_eq!(from.on, On::Here);
                        assert_eq!(received.insert((rank, to), (from.at, from.bytes)), None);
                    }
                }
            }
            for (old, new, at, rows) in [
                (5, 4, 384, 128),
                (6, 4, 512, 32),
                (6, 5, 544, 160),
                (7, 6, 768, 96),
            ] {
                let (a, b) = if next == RowsFor::Experts {
                    (old, new)
                } else {
                    (new, old)
                };
                let fields = |rank: usize| {
                    let m = &fit.parts[rank].m;
                    [(m.read.wide, 81920), (m.read.pre, 16), (m.mix, 80)]
                        .map(|(s, width)| s.part(at * width, rows * width))
                };
                for (from, to) in fields(a)
                    .into_iter()
                    .zip(fields(b))
                    .take(if next == RowsFor::Experts { 3 } else { 2 })
                {
                    let wire = sent.remove(&(a, b, from)).unwrap();
                    assert_eq!(received.remove(&(b, to)), Some(wire));
                }
            }
            assert!(sent.is_empty() && received.is_empty());
        }
    }

    fn check_expert_posts(batch: &[Step], boxes: [Spot; 4], rank: usize, expected: usize) {
        use doors::Launch::*;
        let mut layers = 0;
        for (i, step) in batch.iter().enumerate() {
            let Step::Run(ExpertsFlashLogits(gate)) = step else {
                continue;
            };
            let rows = gate.rows as u64;
            let hidden = boxes[rank].part(256 + 6 * 1023 * 10240, rows * 10240);
            assert_eq!(gate.hidden, hidden);
            assert!(matches!(
                batch[i - 1],
                Step::Run(AttentionLatentPromptMeet(_))
            ));
            let first = rank as u64 * rows.div_ceil(4);
            if first != rows {
                let Step::Run(StateFlashReadPost(p)) = &batch[i - 2] else {
                    panic!("no post before the expert gate")
                };
                let size = (rows - first).min(rows.div_ceil(4));
                assert_eq!(
                    [p.dst0, p.dst1, p.dst2, p.dst3][rank],
                    hidden.part(first * 10240, size * 10240)
                );
            }
            let Step::Run(ExpertsFlashChoose(p)) = &batch[i + 1] else {
                panic!("route choice must immediately follow the scores")
            };
            let routes = [p.dst0, p.dst1, p.dst2, p.dst3][rank];
            assert!(routes.at >= hidden.at + hidden.bytes);
            assert!(matches!(
                batch[i + 2],
                Step::Run(AttentionLatentPromptMeet(_))
            ));
            let bank = &batch[i + 3..];
            let Step::Run(ExpertsFlashRead(read)) = &bank[5] else {
                panic!("expert input copied")
            };
            assert_eq!(read.hidden, hidden);
            assert_eq!(read.ids, routes.part(rows * 24, rows * 24));
            let Step::Run(ExpertsFlashJoinPost(join)) = &bank[6] else {
                panic!("missing expert join")
            };
            assert_eq!(join.gains, routes.part(0, rows * 24));
            assert_eq!(join.stride, 1023 * 10240);
            assert!(matches!(bank[7], Step::Run(LinksSumPosted(_))));
            // Another layer, or the end of the pass, may reuse full
            // slots only after all four ranks finished adding this sum.
            let next = bank[8..].iter().find(|s| {
                !matches!(
                    s,
                    Step::Run(
                        StateFlashReadWrite(_) | StateFlashReadTap(_) | StateFlashReadFold(_)
                    )
                )
            });
            assert!(matches!(
                next,
                Some(Step::Run(AttentionLatentPromptMeet(_)))
            ));
            layers += 1;
        }
        assert_eq!(layers, expected);
    }

    #[test]
    fn middle_board() {
        use doors::Launch::*;
        use model::{Family, Part, Wishes};
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
        let fit = family.fit(32 << 30, &Wishes::default()).unwrap();
        for (rows, after, job, last) in [
            (1024, 1024, Job::Read, 640),
            (1024, 0, Job::Last { save: true }, 1024),
            (3623, 3072, Job::Short, 0),
            (9, 0, Job::Last { save: false }, 9),
            (2049, 1024, Job::Read, 641),
            (4092, 0, Job::Last { save: false }, 1664),
        ] {
            let r = Run {
                slot: 0,
                rows,
                after,
                layers: 14..if job == Job::Short { 21 } else { 28 },
                begin: true,
                finish: true,
                job,
                bank: 1,
                seen: false,
                alone: false,
            };
            let mut meetings = vec![];
            for rank in 0..4 {
                let share = &fit.parts[4 + rank];
                let m = &share.m;
                let mut batch = Vec::new();
                Pass {
                    m,
                    r: &r,
                    v: &m.read,
                }
                .read_layers([false, false], &mut batch);
                let mut phases = vec![];
                let mut sums = vec![];
                for step in &batch {
                    match step {
                        Step::Run(LinksSum(_)) => panic!("Y full sum, {r:?}"),
                        Step::Run(LinksSumPosted(d)) => sums.push(d.rows),
                        Step::Run(AttentionLatentPromptMeet(d)) => {
                            phases.push((d.layer, d.phase, d.rows))
                        }
                        _ => {}
                    }
                }
                assert_eq!(sums.len(), if job == Job::Short { 12 } else { 28 });
                check_expert_posts(
                    &batch,
                    m.boxes,
                    rank,
                    if job == Job::Short { 6 } else { 14 },
                );
                assert_eq!(&sums[..12], &[rows; 12]);
                if last > 0 {
                    assert_eq!(&sums[26..], &[last, last]);
                }
                if rank == 0 {
                    meetings = phases;
                } else {
                    assert_eq!(phases, meetings);
                }
                share.plan().audit(&batch).unwrap();
            }
        }
    }

    #[test]
    fn final_board() {
        use doors::Launch::*;
        use model::{Family, Part, Wishes};
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
        let fit = family.fit(32 << 30, &Wishes::default()).unwrap();
        // Actual row ranges intersected with the last two 128-row windows.
        for (rows, tapped, last, kept) in [
            (8, [2, 2, 2, 2], 3, 8),
            (9, [3, 3, 3, 0], 2, 9),
            (10, [3, 3, 3, 1], 3, 10),
            (43, [11, 11, 11, 10], 3, 43),
            (257, [64, 65, 65, 62], 3, 129),
            (513, [0, 1, 129, 126], 3, 129),
            (1024, [0, 0, 0, 256], 3, 128),
            (4092, [0, 0, 0, 256], 3, 128),
        ] {
            let r = Run {
                slot: 0,
                rows,
                after: 0,
                layers: 28..40,
                begin: true,
                finish: true,
                job: Job::Last { save: true },
                bank: 1,
                seen: false,
                alone: false,
            };
            let mut meetings = vec![];
            for (rank, &count) in tapped.iter().enumerate() {
                let share = &fit.parts[8 + rank];
                let m = &share.m;
                let mut batch = vec![];
                Pass {
                    m,
                    r: &r,
                    v: &m.read,
                }
                .read_layers([false, false], &mut batch);
                let mut sums = vec![];
                let mut phases = vec![];
                let mut taps = vec![];
                let mut final_fields = vec![];
                for step in &batch {
                    match step {
                        Step::Run(LinksSum(_)) => panic!("P full sum at {rows}"),
                        Step::Run(LinksSumPosted(d)) => sums.push(d.rows),
                        Step::Run(AttentionLatentPromptMeet(d)) => {
                            phases.push((d.layer, d.phase, d.rows))
                        }
                        Step::Run(StateFlashReadTap(d)) => taps.push(d.rows),
                        Step::Run(AttentionLatentPromptSpread(d))
                            if d.input.meets(m.read.wide) || d.input.meets(m.read.pre) =>
                        {
                            final_fields.push(d.input)
                        }
                        _ => {}
                    }
                }
                assert_eq!(sums.len(), 24);
                check_expert_posts(&batch, m.boxes, rank, 12);
                assert_eq!(&sums[22..], &[kept, kept]);

                assert_eq!(taps, if count == 0 { vec![] } else { vec![count; 3] });
                let at = rows as u64 - 1;
                if rank == last {
                    assert_eq!(
                        final_fields,
                        [
                            m.read.wide.part(at * 81920, 81920),
                            m.read.pre.part(at * 16, 16)
                        ]
                    );
                } else {
                    assert!(final_fields.is_empty());
                }
                if rank == 0 {
                    meetings = phases;
                } else {
                    assert_eq!(meetings, phases);
                }
                share.plan().audit(&batch).unwrap();
            }
        }
    }

    #[test]
    fn through_the_desk() {
        use desk::{Ask, Desk, Draw, Model, Order, Question, Start, Time, Word};
        use model::{Family, Part, Wishes};
        use std::sync::Arc;

        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
        let wishes = Wishes {
            longest: Some(Pos(524288)),
            chats: Some(3),
            ..Wishes::default()
        };
        let fit = family.fit(32 << 30, &wishes).unwrap();
        // Subtract 40 stripes of 64 from each prompt, then take the
        // remainder after all complete 4092-row passes.
        for (end, head) in [
            (32768, 1564), (65536, 1596), (128000, 2680), (131072, 1660),
            (256000, 3828), (262144, 1788), (500000, 2308),
        ] {
            let policy = Policy::new(12).unwrap();
            let mut desk = Desk::new(policy.clone(), fit.settings);
            // "We the People", repeated to exercise the real chunk boundaries.
            let prompt: Arc<[Word]> = [Word(2581), Word(270), Word(9637)]
                .into_iter()
                .cycle()
                .take(end as usize)
                .collect();
            let question = Question {
                prompt: prompt.clone(),
                most: Rows(512),
                ends: [Word(1)].into(),
                draw: Draw::Greedy,
                more: None,
            };
            if end == 128000 {
                // Price a steady step of the real desk, including all three
                // ages on X. No prefix imports occur in this step.
                let mut group = Desk::new(policy.clone(), fit.settings);
                group
                    .arrive(
                        Ask {
                            question: question.clone(),
                            alone: false,
                            every_row: false,
                        },
                        Time(0),
                    )
                    .unwrap();
                let order = loop {
                    let Some(desk::Command::Pass(order)) = group.next_pipeline(Time(0)) else {
                        panic!("no steady step");
                    };
                    if desk::Overlap::of(&order).is_some_and(|o| o.0.iter().all(Option::is_some)) {
                        break order;
                    }
                    group.done(order.piece(), vec![]);
                };
                let asks = 13 * 1023 * (1280 + 512) * 2 + 2 * (4092 * 16 + 2046 * 356);
                let replies = 13 * 1023 * 5120 * 2;
                let mut launches = [0; 12];
                for (rank, share) in fit.parts.iter().enumerate() {
                    let batch = share.steps(&share.shape(&order));
                    let mut traffic = [0; 2];
                    let mut transfers = 0;
                    for step in &batch {
                        if let Step::Run(doors::Launch::LinksShuttle(d)) = step {
                            // Check, copy with per-block checksum, fold, seal.
                            assert_eq!(chunk_launches(std::slice::from_ref(step)), 4);
                            transfers += 1;
                            traffic[usize::from(!d.send)] += d.length;
                        }
                    }
                    assert_eq!(transfers, [26, 0, 26][rank / 4]);
                    assert_eq!(
                        traffic,
                        [[asks, replies], [0, 0], [replies, asks]][rank / 4]
                    );
                    check_posts(&batch, [15, 12, 13][rank / 4]);
                    check_engram(&batch, rank);
                    if rank < 4 {
                        share.plan().audit(&batch).unwrap();
                        check_mixes(&batch, true, rank);
                    }
                    launches[rank] = chunk_launches(&batch);
                }
                println!(
                    "shared 4092, X Y P launches {launches:?}, per pair {asks} B out, {replies} B back"
                );
            }
            let chat = desk
                .arrive(
                    Ask {
                        question,
                        alone: false,
                        every_row: false,
                    },
                    Time(0),
                )
                .unwrap();
            let mut memory = policy.unused();
            let mut total = [0u32; 40];
            let mut calls = [0usize; 3];
            let mut pieces = std::collections::VecDeque::new();
            let mut peak = 0;
            let mut chunks = 0;
            let mut ending = Vec::new();
            let mut at = Pos(0);
            loop {
                // Issue everything that can be in flight, as the runner
                // does. Three distinct banks must survive until P reads them.
                let Some(order) = desk.next(Time(0)) else {
                    let oldest = pieces.pop_front().expect("read stalled");
                    desk.done(oldest, vec![]);
                    continue;
                };
                let Order::Read { chunks: group, .. } = &order else {
                    panic!("one chat reads whole chunks")
                };
                let [desk::Chunk::Read(c)] = group.as_slice() else {
                    panic!("expected one read")
                };
                {
                    assert_eq!(c.from, at);
                    at = at.plus(c.rows);
                    chunks += 1;
                    assert_eq!(c.save, (at == Pos(end)).then_some(desk::Save::Prompt));
                    policy.ordered(&mut memory, at, &prompt);
                }
                for (b, rank) in fit.parts.iter().step_by(4).enumerate() {
                    let shape = rank.shape(&order);
                    if let Some(run) = &shape.run {
                        for i in run.layers.clone() {
                            total[i] += run.rows as u32;
                        }
                    }
                    let steps = rank.steps(&shape);
                    rank.plan().audit(&steps).unwrap();
                    if b == 2 && end - at.0 <= 2560 {
                        let after = end - at.0;
                        ending.push((c.rows.0, after));
                        // Layer 28 needs 256 + 10 * 127 = 1526 rows,
                        // then 127 fewer per layer. Subtract the rows
                        // still to come, round up to 64 (at least 128)
                        // and clip to this pass. Layer 39 needs one.
                        let lengths: Vec<_> = steps
                            .iter()
                            .filter_map(|s| match s {
                                Step::Run(doors::Launch::AttentionLatentPromptRead(d)) => {
                                    Some(d.keep)
                                }
                                _ => None,
                            })
                            .collect();
                        if after > 0 {
                            assert!(
                                !steps.iter().any(|s| matches!(
                                    s,
                                    Step::Run(doors::Launch::DraftSparkContext(_))
                                ))
                            );
                        }
                        match after {
                            2560 => {
                                assert!(lengths.is_empty() && !steps.is_empty());
                                assert!(steps.iter().all(|s| matches!(s, Step::Run(doors::Launch::LinksStage(d)) if d.wide.is_none())));
                            }
                            1344 => assert_eq!(lengths, [192, 128]),
                            448 => assert_eq!(lengths, [896, 896, 832, 704, 576, 448, 320, 192, 128]),
                            0 => assert_eq!(lengths, [448, 448, 448, 448, 448, 448, 448, 448, 448, 384, 256, 128]),
                            _ => panic!("unexpected distance {after} in the last 2560 rows"),
                        }
                    }
                    if c.from == Pos(0) {
                        // 25 X launches outside attention, 14 dense or 15
                        // sparse. The first nine PUSH stripes cost ten
                        // each. Of the last 60 rows only rank zero has
                        // winners to choose. Everyone still meets twice.
                        let mut launches = [0; 4];
                        for (r, count) in launches.iter_mut().enumerate() {
                            let part = &fit.parts[4 * b + r];
                            let batch = part.steps(&part.shape(&order));
                            part.plan().audit(&batch).unwrap();
                            check_posts(&batch, [28, 12, 0][b]);
                            check_engram(&batch, 4 * b + r);
                            if b == 0 {
                                check_mixes(&batch, false, r);
                            }
                            *count = chunk_launches(&batch);
                            let source = 8 + 9 * 10 + if r == 0 { 10 } else { 4 };
                            // X adds two Engrams, seed and send. Y adds
                            // layer 20 through its window, receive and send.
                            assert_eq!(
                                *count,
                                [
                                    2 * 39 + 12 * 40 + 2 * source + 16 + 5,
                                    6 * (44 - 3) + source + 13 + 15,
                                    5,
                                ][b]
                            );
                        }
                        println!("board {b} first whole chunk {launches:?} kernel launches");
                    }
                    if c.rows == Rows(4092) {
                        let staged = steps
                            .iter()
                            .filter(|s| {
                                matches!(s, Step::Run(doors::Launch::AttentionLatentPromptHot(_)))
                            })
                            .count();
                        let questions = steps
                            .iter()
                            .filter(|s| {
                                matches!(s, Step::Run(doors::Launch::AttentionLatentPromptAsk(_)))
                            })
                            .count();
                        let pairs = steps
                            .iter()
                            .filter(|s| {
                                matches!(s, Step::Run(doors::Launch::AttentionLatentPromptPair(_)))
                            })
                            .count();
                        let singles = steps
                            .iter()
                            .filter(|s| {
                                matches!(
                                    s,
                                    Step::Run(doors::Launch::AttentionLatentPromptSingle(_))
                                )
                            })
                            .count();
                        assert_eq!(pairs, [2, 1, 0][b]);
                        assert_eq!(singles, [0, 1, 0][b]);
                        assert_eq!(questions, [2, 1, 0][b]);
                        assert_eq!(staged, [12, 6, 0][b]);
                    }
                    calls[b] += steps.iter().filter(|s| matches!(s, Step::Run(_))).count();
                }
                if !order.answers().is_empty() {
                    assert_eq!(order.answers(), [chat]);
                    break;
                }
                pieces.push_back(order.piece());
                peak = peak.max(pieces.len());
            }
            assert_eq!(peak, 3);
            assert_eq!(at, Pos(end));
            assert_eq!(total[..21], [end; 21]);
            assert_eq!(total[21..], [2560; 19]);
            assert_eq!(chunks, (end - 2560).div_ceil(4092) + 3);
            assert_eq!(ending, [(head, 2560), (1216, 1344), (896, 448), (448, 0)]);
            println!(
                "{end} words, {chunks} chunks, up to {peak} in flight, X Y P door calls {calls:?}"
            );

            let mut more = prompt.to_vec();
            more.extend([Word(2581), Word(270), Word(9637)]);
            let slot = |from_copy| Start::Slot {
                at: Pos(end - 16),
                from_copy,
            };
            assert_eq!(policy.pick_up(&memory, None, &more), Some(slot(false)));
            policy.ordered(&mut memory, Pos(end + 512), &prompt);
            assert_eq!(policy.pick_up(&memory, None, &more), Some(slot(true)));
            more[0] = Word(270);
            assert_eq!(policy.pick_up(&memory, None, &more), None);
            policy.begin(&mut memory, slot(true), None);
            assert_eq!(memory.ring.end, Pos(end - 16));
            assert_eq!(memory.ring.from, Pos(end - 256));
        }
    }

    #[test]
    fn whole_read() {
        let policy = Policy::new(12).unwrap();
        let plan = policy.read_schedule(cold(128000)).unwrap();
        // 128000 - 40 * 64 = 30 * 4092 + 2680. The first stays home,
        // 29 are lent with four steps to drain. End in 19, 14, 7 stripes.
        assert_eq!(plan.len(), 1 + 33 + 4);
        let mut served = [0_u32; 14];
        let mut turns = Vec::new();
        let mut ordinary = Vec::new();
        for step in plan {
            match step {
                ReadingStep::Through { at, rows, depth } => ordinary.push((at.0, rows.0, depth)),
                ReadingStep::Share { open, pieces, y, p } => {
                    let t = turns.len() as u32;
                    let start = |behind| {
                        t.checked_sub(behind)
                            .filter(|k| *k < 29)
                            .map(|k| Pos((k + 1) * 4092))
                    };
                    assert_eq!(open, (t == 0).then_some(Pos(4092)));
                    assert_eq!(y, start(3));
                    assert_eq!(p, start(4));
                    for piece in &pieces {
                        let j = piece.layer as usize;
                        assert_eq!(piece.at, Pos((served[j] + 1) * 4092));
                        assert_eq!(piece.slot as u32, served[j] % 3);
                        served[j] += 1;
                    }
                    turns.push(pieces);
                }
            }
        }
        assert_eq!(served, [29; 14]);
        let order = turns[2]
            .iter()
            .map(|p| (p.slot, p.layer))
            .collect::<Vec<_>>();
        assert_eq!(
            order,
            [
                (1, 4),
                (0, 9),
                (2, 0),
                (1, 5),
                (0, 10),
                (2, 1),
                (1, 6),
                (0, 11),
                (2, 2),
                (1, 7),
                (0, 12),
                (2, 3),
                (1, 8),
                (0, 13)
            ]
        );
        let skip = Depth::First { layers: 21 };
        assert_eq!(
            ordinary,
            [
                (0, 4092, skip),
                (122760, 2680, skip),
                (125440, 1216, Depth::All),
                (126656, 896, Depth::All),
                (127552, 448, Depth::All)
            ]
        );
    }

    #[test]
    fn ordinary_edges() {
        let policy = Policy::new(12).unwrap();
        let normal = |reading| {
            policy
                .read_schedule(reading)
                .unwrap()
                .into_iter()
                .all(|s| matches!(s, ReadingStep::Through { .. }))
        };
        assert!(normal(cold(5 * 4092 + 3072))); // four eligible chunks
        assert!(!normal(cold(6 * 4092 + 3072)));
        assert!(normal(Reading {
            every_row: true,
            ..cold(128000)
        }));
        // The desk's first command admits the returning chat and puts
        // its saved history back. Only the second can start sharing.
        let resumed = policy
            .read_schedule(Reading {
                began: Pos(8176),
                at: Pos(8176),
                from_edge: false,
                ..cold(54000)
            })
            .unwrap();
        assert!(matches!(
            resumed[0],
            ReadingStep::Through { at: Pos(8176), .. }
        ));
        assert!(matches!(
            resumed[1],
            ReadingStep::Share {
                open: Some(Pos(12268)),
                ..
            }
        ));
        let at = Pos(65536 * 2 - 4092);
        let plan = policy
            .read_schedule(Reading {
                began: at,
                at,
                ..cold(256000)
            })
            .unwrap();
        assert!(matches!(
            plan[0],
            ReadingStep::Through {
                rows: Rows(4092),
                ..
            }
        ));
        assert!(matches!(
            plan[1],
            ReadingStep::Share {
                open: Some(Pos(131072)),
                ..
            }
        ));
        assert!(policy.read_schedule(cold(1048577)).is_err());
        assert!(Policy::new(8).unwrap().read_schedule(cold(128000)).is_err());
    }
}
