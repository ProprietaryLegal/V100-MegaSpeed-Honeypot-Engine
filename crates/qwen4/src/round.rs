// SPDX-License-Identifier: Apache-2.0
use crate::memory::{Memory, Operator};
use crate::weights::{Mix, Projection, Prompt, Read};
use doors::{experts, multiply, state};
#[path = "together.rs"]
mod together;
#[path = "long.rs"]
mod long;
pub(crate) use long::advance;
use layers::dice::Route;
use model::{Spot, Step};

impl Projection {
    pub(super) fn for_batch(self, reading: bool) -> Self {
        match self {
            Self::Packed { prompt: Prompt::Half(matrix), .. } if reading => Self::Rows(matrix),
            other => other,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum End {
    See(crate::tower::See),
    Prompt { last: bool, save: bool },
    /// Intermediate prompt pass saving all tracks and the drafter ring into shared waypoint bank `bank`.
    Waypoint { bank: u8 },
    /// Identical prompt whose state, drafter ring, and final head-input row are already saved at `end`.
    Replay { save: bool },
    Verify,
}

/// What the drafter does with a chat's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Drafter {
    /// It keeps what it needs of them, and guesses behind the last one that asks.
    Guesses,
    /// It keeps what it needs and guesses nothing: the chat copies its own text.
    Keeps,
    /// It wants nothing of them: when it guesses again its window holds none of these words.
    Rests,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub slot: usize,
    count: u16,
    pub end: End,
    pub route: Route,
    pub changes: i32,
    pub masks: i32,
    pub logs: i32,
    pub drafter: Drafter,
    /// Dynamic guess count when smaller than the drafter's maximum (`0` means default maximum).
    pub guesses: u8,
}

impl Shape {
    pub fn new(rows: usize, end: End) -> Self {
        assert!(
            (1..=crate::memory::PASS as usize).contains(&rows)
                && (end != End::Verify || rows <= 8)
                && (!matches!(end, End::Replay { .. }) || rows == 1)
        );
        Self { slot: 0, count: rows as u16, end, route: Route::Greedy, changes: 0, masks: 0, logs: 0, drafter: Drafter::Guesses, guesses: 0 }
    }
    pub fn rows(self) -> usize {
        self.count.into()
    }
    pub fn asking(self) -> usize {
        match self.end {
            End::See(_) | End::Waypoint { .. } => 0,
            End::Prompt { last, .. } => usize::from(last),
            End::Replay { .. } => 1,
            End::Verify => self.rows(),
        }
    }
    /// A round that copies, as long as copies are.
    pub fn copying() -> Self {
        Self { drafter: Drafter::Keeps, ..Self::new(8, End::Verify) }
    }
    pub fn all() -> Vec<Self> {
        (1..=8)
            .flat_map(|n| {
                [
                    End::Prompt { last: false, save: false },
                    End::Prompt { last: false, save: true },
                    End::Prompt { last: true, save: false },
                    End::Prompt { last: true, save: true },
                    End::Verify,
                ]
                .map(|end| Self::new(n, end))
            })
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Batch(pub Vec<Shape>);
impl Batch {
    pub fn rows(&self) -> usize {
        self.0.iter().map(|g| g.rows()).sum()
    }
}

fn replay_steps(m: &Memory, batch: &Batch) -> Vec<Step> {
    let mut steps = Vec::new();
    for (i, shape) in batch.0.iter().enumerate() {
        steps.push(Step::Copy {
            to: m.work.hidden.part(i as u64 * 4096, 4096),
            from: m.saved_hidden(shape.slot),
        });
    }
    together::head(&mut steps, m, batch);
    together::finish(&mut steps, m, batch, true);
    steps
}

pub fn steps(m: &Memory, batch: &Batch, scale: f32) -> Vec<Step> {
    if batch.0.iter().all(|s| matches!(s.end, End::Replay { .. })) {
        return replay_steps(m, batch);
    }
    if batch.0.iter().any(|s| matches!(s.end, End::Replay { .. })) {
        let (replays, fresh): (Vec<_>, Vec<_>) = batch.0.iter().copied().partition(|s| matches!(s.end, End::Replay { .. }));
        let mut out = steps(m, &Batch(fresh), scale);
        out.extend(replay_steps(m, &Batch(replays)));
        return out;
    }
    let (rows, w) = (batch.rows() as i32, &m.work);
    assert!((1..=m.pass as i32).contains(&rows));
    let mut steps = vec![Step::from(state::Expand { rows, words: w.words, table: m.embed, wide: w.wide })];
    let open = |steps: &mut Vec<Step>, coded: crate::twelve::Coded, rows: i32, cols: i32, layout: i32, output: Spot| {
        steps.push(
            state::QwenOpenTwelve {
                rows,
                cols,
                layout,
                scale: coded.scale,
                codes: coded.spot,
                output,
            }
            .into(),
        );
    };
    let mix_scratch = w.scratch.part(0, state::AddMix::scratch_bytes(rows).expect("mix scratch"));
    let mix_dn_buf = || w.scratch.part(w.scratch.bytes - crate::twelve::TAIL_EXPANDED, 4 * 1024 * 1024);
    let mix_up_buf = || w.scratch.part(w.scratch.bytes - 4 * 1024 * 1024, 4 * 1024 * 1024);
    let push_mix = |steps: &mut Vec<Step>, weights: &Mix, coded: Option<crate::twelve::MixCoded>, add: bool| {
        let block = match weights.read {
            Read::Rows(block) => block,
            Read::Packed { doors, inject } => {
                steps.push((doors.mix)(rows, weights, inject, w, add));
                return;
            }
        };
        let (down, up, scratch) = if let Some(cm) = coded {
            let (dn, up) = (mix_dn_buf(), mix_up_buf());
            open(steps, cm.down, 256, 8192, 0, dn);
            open(steps, cm.up, 8192, 256, 0, up);
            (dn, up, mix_scratch)
        } else {
            (weights.down, weights.up, w.scratch)
        };
        steps.push(if add {
            Step::from(state::AddMix {
                rows,
                result: w.result,
                wide: w.wide,
                norm: weights.norm,
                down,
                up,
                block,
                hidden: w.hidden,
                gains: w.gains,
                scratch,
            })
        } else {
            Step::from(state::Mix {
                rows,
                wide: w.wide,
                norm: weights.norm,
                down,
                up,
                block,
                hidden: w.hidden,
                gains: w.gains,
                scratch,
            })
        });
    };
    // The desk keeps reads separate from writes (mixed=false). Use
    // the same precision even for the last, one-row piece of a read.
    let reading = matches!(batch.0[0].end, End::Prompt { .. } | End::Waypoint { .. });
    assert!(batch.0.iter().all(|s| matches!(s.end, End::Prompt { .. } | End::Waypoint { .. }) == reading));
    let project = |steps: &mut Vec<Step>, width, columns, input, weights: Projection, coded: Option<crate::twelve::Coded>, output| {
        let matrix = if let Some(c) = coded {
            let dst = w.scratch.part(0, columns as u64 * width as u64 * 2);
            open(steps, c, columns, width, 0, dst);
            dst
        } else {
            match weights.for_batch(reading) {
                Projection::Rows(matrix) => matrix,
                Projection::Packed { doors, matrix, product, .. } => {
                    let (ba, indexed) = product.parts();
                    steps.push((doors.project)((rows, width, columns), input, matrix, ba, indexed, output));
                    return;
                }
            }
        };
        let product = multiply::HalfRows { rows, width, columns, input, matrix, output };
        steps.push(product.into());
    };
    let split = m.mesh.as_ref();
    let one = m.one.as_ref();
    let short = batch.0.iter().all(|s| s.rows() <= 8);
    let quick = short && (split.is_some_and(|mesh| mesh.quick()) || one.is_some());
    if reading && !quick {
        if let Some(mesh) = split {
            steps.extend(batch.0.iter().filter_map(|shape| mesh.settle(m, shape.slot)));
        } else if let Some(one) = one {
            steps.extend(batch.0.iter().filter_map(|shape| one.settle(m, shape.slot)));
        }
    }
    let asking = batch.0.iter().any(|g| g.asking() != 0);
    let final_tap = m.draft.as_ref().is_some_and(crate::draft::Draft::wants_final_tap)
        && batch.0.iter().any(|s| s.drafter != Drafter::Rests);
    let wants_tail = asking || final_tap;
    let push_receive = |steps: &mut Vec<Step>, weights: &Mix, coded: Option<crate::twelve::MixCoded>| match split {
        Some(mesh) => steps.push(mesh.read(rows, w, weights)),
        None => push_mix(steps, weights, coded, true),
    };
    let inject = Step::from(state::Inject { rows, gains: w.gains, result: w.result, wide: w.wide });
    if quick {
        if let Some(mesh) = split {
            mesh.written(&mut steps, m, batch, scale, asking);
        } else if let Some(one) = one {
            one.written(&mut steps, m, batch, scale, asking);
        }
        // A saved short prompt copies `before` into `saved` and settles its outgoing tape directly into
        // `saved`, leaving `before` untouched at `from` so replays or cancelled orders can resume at `from`.
        // A short waypoint pass settles through `saved` (unused mid-prompt) and copies into its waypoint bank.
        for shape in &batch.0 {
            if matches!(shape.end, End::Prompt { save: true, .. } | End::Waypoint { .. }) {
                steps.extend(m.tracks.iter().filter(|track| track.is_taped()).map(|track| track.at(shape.slot).copy_before_to_saved()));
                let pending = m.sheets[shape.slot].pending;
                steps.push(Step::Copy { to: pending.part(0, 4), from: pending.part(4, 4) });
                if let Some(mesh) = split {
                    steps.extend(mesh.settle_saved(m, shape.slot));
                } else if let Some(one) = one {
                    steps.extend(one.settle_saved(m, shape.slot));
                }
                if let End::Waypoint { bank } = shape.end {
                    let bank = usize::from(bank);
                    steps.extend(m.tracks.iter().filter(|track| track.is_taped()).map(|track| track.at(shape.slot).copy_saved_to_waypoint(bank)));
                }
            }
        }
    }
    for (i, layer) in m.layers.iter().enumerate().take(if quick { 0 } else { m.layers.len() }) {
        // The lexical update also consumes the complete residual.
        if i == 1 {
            if let Some(mesh) = split {
                mesh.lexical(&mut steps, m, batch, scale);
            } else {
                steps.push(inject);
                together::lexical(&mut steps, m, batch, scale);
            }
        }
        // The first layer's experts go to the n-gram update, all others' into the mixer behind them.
        let tw_layer = m.twelve.as_ref().map(|tw| &tw.layers[i]);
        if i <= 1 {
            push_mix(&mut steps, &layer.read, tw_layer.and_then(|l| l.read), false);
        } else {
            push_receive(&mut steps, &layer.read, tw_layer.and_then(|l| l.read));
        }
        if let Some(draft) = &m.draft
            && batch.0.iter().any(|shape| shape.drafter != Drafter::Rests)
        {
            draft.tap(&mut steps, i, 0, rows, w.hidden);
        }
        // At a prompt boundary only the last layer's state survives, unless the drafter taps behind layer 39.
        let feed = wants_tail || i + 1 < m.layers.len();
        if let Some(mesh) = split {
            mesh.heads(&mut steps, m, batch, layer, feed, reading);
            if !feed {
                break;
            }
        } else {
            let columns = match layer.mixer {
                Operator::Delta { .. } => 12352,
                Operator::Indexed { .. } => 9856,
            };
            project(&mut steps, 2048, columns, w.hidden, layer.projection, tw_layer.map(|l| l.projection), w.projected);
            together::state(&mut steps, m, batch, &layer.mixer, columns, feed, reading);
            if !feed {
                break;
            }
            project(&mut steps, 4096, 2048, w.seen, layer.out, tw_layer.map(|l| l.out), w.result);
            push_mix(&mut steps, &layer.feed, tw_layer.map(|l| l.feed), true);
        }
        let e = &layer.experts;
        steps.push(if let Some(mesh) = split {
            mesh.route(rows, w, e)
        } else if rows <= 8 {
            experts::Direct {
                rows,
                hidden: w.hidden,
                router: e.router,
                weights: w.probabilities,
                perm: w.perm,
                ids: w.ids,
                offsets: w.offsets,
            }
            .into()
        } else {
            experts::Route {
                rows,
                hidden: w.hidden,
                router: e.router,
                weights: w.probabilities,
                perm: w.perm,
                ids: w.ids,
                offsets: w.offsets,
            }
            .into()
        });
        let open_shared = |steps: &mut Vec<Step>| -> (Spot, Spot, Spot) {
            if let Some(l) = tw_layer {
                let sh = l.shared;
                let g = w.scratch.part(w.scratch.bytes - 6 * 1024 * 1024, 2 * 1024 * 1024);
                let u = w.scratch.part(w.scratch.bytes - 4 * 1024 * 1024, 2 * 1024 * 1024);
                let d = w.scratch.part(w.scratch.bytes - 2 * 1024 * 1024, 2 * 1024 * 1024);
                open(steps, sh.gate, 512, 2048, 1, g);
                open(steps, sh.up, 512, 2048, 1, u);
                open(steps, sh.down, 2048, 512, 2, d);
                (g, u, d)
            } else {
                (e.gate, e.up, e.down)
            }
        };
        if split.is_none() && reading && rows >= 64 {
            let parts = w.partial.part(0, experts::QwenRowsOne::parts_bytes(rows).expect("rows of a pass"));
            steps.push(
                experts::QwenRowsOne {
                    rows,
                    hidden: w.hidden,
                    weights: w.probabilities,
                    perm: w.perm,
                    ids: w.ids,
                    offsets: w.offsets,
                    w13: e.w13.codes,
                    s13: e.w13.scales,
                    g13: e.w13.globals,
                    w2: e.w2.codes,
                    s2: e.w2.scales,
                    g2: e.w2.globals,
                    middle: w.middle,
                    parts,
                }
                .into(),
            );
            let (gate, up, down) = open_shared(&mut steps);
            steps.push(
                experts::QwenSharedOne {
                    rows,
                    hidden: w.hidden,
                    parts,
                    gate,
                    up,
                    down,
                    bypass: e.bypass,
                    middle: w.middle,
                    result: w.result,
                }
                .into(),
            );
        } else {
            let partial = if tw_layer.is_some() {
                w.partial.part(0, experts::Skinny::partial_bytes(rows).expect("skinny partial"))
            } else {
                w.partial
            };
            steps.push(
                experts::Skinny {
                    rows,
                    width: 512 / m.rank.count() as i32,
                    hidden: w.hidden,
                    weights: w.probabilities,
                    perm: w.perm,
                    ids: w.ids,
                    offsets: w.offsets,
                    w13: e.w13.codes,
                    s13: e.w13.scales,
                    g13: e.w13.globals,
                    w2: e.w2.codes,
                    s2: e.w2.scales,
                    g2: e.w2.globals,
                    middle: w.middle,
                    partial,
                    routed: w.routed,
                }
                .into(),
            );
            let sent = if let Some(mesh) = split {
                mesh.send(rows, w, e)
            } else {
                let (gate, up, down) = open_shared(&mut steps);
                experts::Shared {
                    rows,
                    hidden: w.hidden,
                    routed: w.routed,
                    gate,
                    up,
                    down,
                    bypass: e.bypass,
                    middle: w.middle,
                    result: w.result,
                }
                .into()
            };
            steps.push(sent);
        }
    }
    if wants_tail && !quick {
        push_receive(&mut steps, &m.last, m.twelve.as_ref().map(|tw| tw.last));
        if final_tap {
            m.draft.as_ref().expect("final tap").tap(&mut steps, m.layers.len(), 0, rows, w.hidden);
        }
    }
    together::save_head(&mut steps, m, batch);
    if asking {
        together::head(&mut steps, m, batch);
    }
    together::finish(&mut steps, m, batch, quick);
    if let (Some(mesh), 1024.., Read::Rows(_)) = (split, rows, &m.last.read) { long::join(steps, mesh.shares) } else { steps }
}
