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

/// While the tower runs, keep its state beyond a writer's 64 rows.
/// A staged read contains only cells. After installing n of them, the
/// MLP needs n rows at the front and at most 4096 - n cells at the back.
/// This sum is linear in n. The writer reserve covers n = 0.
pub(crate) fn scratch(lay: &mut model::Lay, from: u64, pass: u64, bytes: u64, writer: u64) -> doors::Spot {
    let (total, held) = bounds();
    let before = lay.used().next_multiple_of(256) - from;
    let unread = (super::CELLS as u64).saturating_sub(pass) * TEXT as u64 * 2;
    lay.take((bytes + unread).max(writer + held).max(total.saturating_sub(before)).next_multiple_of(256))
}

fn hold(memory: &Memory) -> doors::Spot {
    let mlp = memory.work.mlp;
    mlp.from(mlp.bytes - bounds().1)
}

pub(super) fn finished(hold: doors::Spot, cells: usize) -> doors::Spot {
    hold.from(hold.bytes - cells as u64 * TEXT as u64 * 2)
}

#[test]
fn a_partial_pass_cannot_reach_unread_cells() {
    let cell = 6656 * 2;
    for (cards, width) in [(2, 9984), (1, 19968), (4, 4992)] {
        for pass in [2048, 4096, 8192, 512, 2049, 3072, 4095] {
            let mut lay = model::Lay::default();
            // No padding for the tower to hide an overlap.
            lay.take(bounds().0);
            let row = width * 2;
            let mlp = scratch(&mut lay, 0, pass, pass * row, 64 * row);
            if pass == u64::from(crate::memory::usual_pass(cards)) {
                assert_eq!(mlp.bytes, (pass * row).max(64 * row + bounds().1));
            }
            let held = mlp.from(mlp.bytes - bounds().1);
            assert!(held.at >= mlp.at + 64 * row);
            for cells in [672, 4096] {
                let features = finished(held, cells);
                assert_eq!(features.bytes, cells as u64 * cell);
                for installed in [1, 512, 1024, 2048, pass.min(cells as u64 - 1)] {
                    if installed <= pass && installed < cells as u64 {
                        let unread = features.from(installed * cell);
                        let output = mlp.part(0, installed * row);
                        assert!(!output.meets(unread), "{cards} cards, {pass} pass, {installed} of {cells}");
                    }
                }
            }
        }
    }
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
        let features = finished(hold(memory), cells);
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
