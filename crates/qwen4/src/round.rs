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
use model::Step;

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
}

impl Shape {
    pub fn new(rows: usize, end: End) -> Self {
        assert!((1..=crate::memory::PASS as usize).contains(&rows) && (end != End::Verify || rows <= 8));
        Self { slot: 0, count: rows as u16, end, route: Route::Greedy, changes: 0, masks: 0, logs: 0, drafter: Drafter::Guesses }
    }
    pub fn rows(self) -> usize {
        self.count.into()
    }
    pub fn asking(self) -> usize {
        match self.end {
            End::See(_) => 0,
            End::Prompt { last, .. } => usize::from(last),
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

pub fn steps(m: &Memory, batch: &Batch, scale: f32) -> Vec<Step> {
    let (rows, w) = (batch.rows() as i32, &m.work);
    assert!((1..=m.pass as i32).contains(&rows));
    let mut steps = vec![Step::from(state::Expand { rows, words: w.words, table: m.embed, wide: w.wide })];
    let mix = |weights: &Mix| {
        let block = match weights.read {
            Read::Rows(block) => block,
            Read::Packed { doors, inject } => return (doors.mix)(rows, weights, inject, w, false),
        };
        Step::from(state::Mix {
            rows,
            wide: w.wide,
            norm: weights.norm,
            down: weights.down,
            up: weights.up,
            block,
            hidden: w.hidden,
            gains: w.gains,
            scratch: w.scratch,
        })
    };
    let add_mix = |weights: &Mix| {
        let block = match weights.read {
            Read::Rows(block) => block,
            Read::Packed { doors, inject } => return (doors.mix)(rows, weights, inject, w, true),
        };
        Step::from(state::AddMix {
            rows,
            result: w.result,
            wide: w.wide,
            norm: weights.norm,
            down: weights.down,
            up: weights.up,
            block,
            hidden: w.hidden,
            gains: w.gains,
            scratch: w.scratch,
        })
    };
    // The desk keeps reads separate from writes (mixed=false). Use
    // the same precision even for the last, one-row piece of a read.
    let reading = matches!(batch.0[0].end, End::Prompt { .. });
    assert!(batch.0.iter().all(|s| matches!(s.end, End::Prompt { .. }) == reading));
    let project = |steps: &mut Vec<Step>, width, columns, input, weights: Projection, output| {
        let matrix = match weights.for_batch(reading) {
            Projection::Rows(matrix) => matrix,
            Projection::Packed { doors, matrix, product, .. } => {
                let (ba, indexed) = product.parts();
                steps.push((doors.project)((rows, width, columns), input, matrix, ba, indexed, output));
                return;
            }
        };
        let product = multiply::HalfRows { rows, width, columns, input, matrix, output };
        steps.push(product.into());
    };
    let split = m.mesh.as_ref();
    let quick = split.is_some_and(|mesh| mesh.quick(reading));
    if let (Some(mesh), true) = (split, reading) {
        steps.extend(batch.0.iter().filter_map(|shape| mesh.settle(m, shape.slot)));
    }
    let asking = batch.0.iter().any(|g| g.asking() != 0);
    let receive = |weights: &Mix| match split {
        Some(mesh) => mesh.read(rows, w, weights),
        None => add_mix(weights),
    };
    let inject = Step::from(state::Inject { rows, gains: w.gains, result: w.result, wide: w.wide });
    if let (Some(mesh), true) = (split, quick) {
        mesh.written(&mut steps, m, batch, scale);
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
        if i <= 1 {
            steps.push(mix(&layer.read));
        } else {
            steps.push(receive(&layer.read));
        }
        if let Some(draft) = &m.draft
            && batch.0.iter().any(|shape| shape.drafter != Drafter::Rests)
        {
            draft.tap(&mut steps, i, 0, rows, w.hidden);
        }
        if let Some(mesh) = split {
            // At a prompt boundary only the last layer's state survives.
            let feed = asking || i + 1 < m.layers.len();
            mesh.heads(&mut steps, m, batch, layer, feed, reading);
            if !feed {
                break;
            }
        } else {
            let columns = match layer.mixer {
                Operator::Delta { .. } => 12352,
                Operator::Indexed { .. } => 9856,
            };
            project(&mut steps, 2048, columns, w.hidden, layer.projection, w.projected);
            together::state(&mut steps, m, batch, &layer.mixer, columns);
            project(&mut steps, 4096, 2048, w.seen, layer.out, w.result);
            steps.push(add_mix(&layer.feed));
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
                partial: w.partial,
                routed: w.routed,
            }
            .into(),
        );
        let sent = if let Some(mesh) = split {
            mesh.send(rows, w, e)
        } else {
            experts::Shared {
                rows,
                hidden: w.hidden,
                routed: w.routed,
                gate: e.gate,
                up: e.up,
                down: e.down,
                bypass: e.bypass,
                middle: w.middle,
                result: w.result,
            }
            .into()
        };
        steps.push(sent);
    }
    if asking {
        if !quick {
            steps.push(receive(&m.last));
        }
        together::head(&mut steps, m, batch);
    } else if split.is_none() {
        steps.push(inject);
    }
    together::finish(&mut steps, m, batch);
    if let (Some(mesh), 1024.., Read::Rows(_)) = (split, rows, &m.last.read) { long::join(steps, mesh.shares) } else { steps }
}
