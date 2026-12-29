// SPDX-License-Identifier: Apache-2.0
use super::{Batch, Mode, Pass, Picture, Prompt, Row, TEXT, Work};
use crate::{Memory, Shape};
use desk::{Chunk, Order, pictures};
use model::Letter;

fn bounds() -> (u64, u64) {
    let n = super::CELLS as i32;
    let w = Work::new(0, n, n, n, n);
    let held = (w.past.bytes + w.ones.end() - w.index.at).next_multiple_of(256);
    (w.hidden.bytes + w.wide.bytes + held, held)
}

/// Small passes and sharded MLPs can leave less than a full picture of
/// scratch. Grow only by the shortfall. Never borrow a writer's 64 rows.
pub(crate) fn scratch(lay: &mut model::Lay, from: u64, bytes: u64, writer: u64) -> doors::Spot {
    let (total, held) = bounds();
    let before = lay.used().next_multiple_of(256) - from;
    lay.take(bytes.max(writer + held).max(total.saturating_sub(before)).next_multiple_of(256))
}

fn hold(memory: &Memory) -> doors::Spot {
    let mlp = memory.work.mlp;
    mlp.from(mlp.bytes - bounds().1)
}

fn prompt(memory: &Memory) -> Prompt {
    Prompt { past: memory.work.past, hidden: memory.work.hidden, first: memory.layers[0].before_attention }
}

pub(crate) fn stage(memory: &Memory, work: &desk::Work, letter: &mut Letter<'_>) -> Shape {
    let [named] = work.chunk.pictures.as_ref() else { unreachable!("one staged picture") };
    let input = &named.picture;
    let batch = Batch::new(std::slice::from_ref(input), &[Row::Cell { picture: input.id(), cell: 0 }]).unwrap();
    let hold = hold(memory);
    let pass = Pass {
        mode: Mode::Blocks { hold, first: work.first, end: work.end },
        at: memory.work.past.at,
        prompt: prompt(memory),
        rows: 1,
        cells: batch.cells,
        windows: (batch.geometry.windows.len() / 3) as i32,
        pictures: (batch.geometry.pictures.len() / 3) as i32,
    };
    if work.first == 0 {
        batch.write(&Work::staged(pass, hold), letter);
    }
    Shape::Tower(pass)
}

/// Use the same flattened chat order as the text letter. A cached prefix
/// contributes no rows, even if it ends in the middle of an image.
pub(crate) fn place_order(memory: &Memory, order: &Order, base: Shape, letter: &mut Letter<'_>) -> Shape {
    let Order::Read { chunks, .. } = order else { return base };
    if !chunks.iter().any(|c| matches!(c, Chunk::Read(p) if !p.pictures.is_empty())) {
        return base;
    }
    let mut inputs: Vec<Picture> = Vec::new();
    let mut rows = Vec::with_capacity(base.rows() as usize);
    for chunk in chunks {
        match chunk {
            Chunk::Write(w) => rows.resize(rows.len() + w.words.len(), Row::Word),
            Chunk::Read(p) => {
                let from = p.from.0 as usize;
                for &word in &p.words[from..from + p.rows.0 as usize] {
                    if !pictures::is_cell(word) {
                        rows.push(Row::Word);
                        continue;
                    }
                    let (picture, cell) = p
                        .pictures
                        .iter()
                        .find_map(|n| n.cell(word).map(|i| (&n.picture, i)))
                        .expect("cell without admitted picture");
                    if !inputs.iter().any(|input| input.id() == picture.id()) {
                        inputs.push(picture.clone());
                    }
                    rows.push(Row::Cell { picture: picture.id(), cell });
                }
            }
        }
    }
    if inputs.is_empty() {
        return base;
    }
    if inputs[0].cells() >= pictures::STAGED {
        assert_eq!(inputs.len(), 1);
        let source = memory.work.q.part(0, rows.len() as u64 * 4);
        letter.numbers(
            source,
            rows.iter().map(|row| match row {
                Row::Cell { cell, .. } => *cell as i32,
                Row::Word => -1,
            }),
        );
        let cells = inputs[0].cells();
        let features = hold(memory).part(0, cells as u64 * TEXT as u64 * 2);
        let pass = Pass {
            mode: Mode::Install { source, features },
            at: source.at,
            prompt: prompt(memory),
            cells: cells as i32,
            rows: rows.len() as i32,
            windows: 0,
            pictures: 1,
        };
        return Shape::Pictures { base: Box::new(base), pass };
    }
    let batch = Batch::new(&inputs, &rows).expect("desk exceeded the picture budget");
    let eyes = memory.eyes.as_ref().expect("picture weights");
    let pass = eyes.prepare(&batch, memory, letter).expect("picture scratch");
    Shape::Pictures { base: Box::new(base), pass }
}
