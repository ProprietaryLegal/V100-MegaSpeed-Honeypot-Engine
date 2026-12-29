// SPDX-License-Identifier: Apache-2.0
//! The launches of the panel doors that panels.rs registers.
use super::Doors;
use crate::{memory::Work, weights::Mix};
use doors::{multiply::Qpn8, state};
use model::{Spot, Step};

pub(super) fn registered() -> Result<Doors, String> {
    Ok(Doors { project, mix, scan })
}

fn scan(rows: i32, input: Spot, partial: Spot, panel: Spot, matrix: Spot, take: i32, (scores, ids): (Spot, Spot)) -> Step {
    doors::head::Scan {
        rows, columns: 248320, live: crate::WORDS as i32, first: 0, take, input,
        panel, matrix, partial, scores, ids,
    }.into()
}

fn project((rows, width, columns): (i32, i32, i32), input: Spot, matrix: Spot, ba: Option<Spot>, indexed: bool, output: Spot) -> Step {
    let gates = if ba.is_some() { 64 } else { 0 };
    let indexed = i32::from(indexed);
    Qpn8 { rows, width, columns: columns - gates, gates, indexed, input, matrix, ba, output }.into()
}

fn mix(rows: i32, weights: &Mix, inject: bool, w: &Work, add: bool) -> Step {
    let inject = i32::from(inject);
    let (norm, down, up) = (weights.norm, weights.down, weights.up);
    let (wide, hidden, gains, scratch) = (w.wide, w.hidden, w.gains, w.scratch);
    if add {
        state::AddM8 { rows, inject, result: w.result, wide, norm, down, up, hidden, gains, scratch }.into()
    } else {
        state::M8 { rows, inject, wide, norm, down, up, hidden, gains, scratch }.into()
    }
}
