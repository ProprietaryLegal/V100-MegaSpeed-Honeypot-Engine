// SPDX-License-Identifier: Apache-2.0
//! Muse still pictures. Eyes::prepare writes the letter and returns a Pass
//! for the shape. Append Eyes::steps(pass) immediately after norm::First.
//! Staged pictures keep their unread cells at the end of the scratch.

#[path = "eyes_grid.rs"]
mod grid;
#[path = "eyes_order.rs"]
mod order;
pub(crate) use order::{place_order, scratch, stage};
#[path = "eyes_weights.rs"]
mod weights;
#[path = "eyes_stage.rs"]
mod staging;
pub(crate) use staging::Groups;

use doors::{On, Spot, multiply, norm, vision};
use grid::Geometry;
use model::{Lay, Letter, Step};
use std::collections::BTreeMap;
use weights::{Affine, Up};
pub use weights::Eyes;

const CELLS: usize = 4096;
const CHUNK: i32 = 4096;
const D: i32 = 1536;
const FF: i32 = 8960;
const TEXT: i32 = 6656;
const EPS: f32 = 1e-5;

pub use desk::pictures::{Grid, Id, Picture};

/// A prompt slice can start or end inside a picture. The desk retains the
/// picture identity and raster ordinal on each cell even in a saved prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Row {
    Word,
    Cell { picture: Id, cell: usize },
}

/// Use one copy of each picture referenced by this pass, even if several
/// prompts or several ranges in one prompt use it.
pub struct Batch<'a> {
    pictures: &'a [Picture],
    geometry: Geometry,
    source: Vec<i32>,
    cells: i32,
}

/// Text rows that norm::First has already filled, and layer zero's input norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Prompt {
    pub past: Spot,
    pub hidden: Spot,
    pub first: Spot,
}

/// Only sizes and places belong in the round's shape. Picture identities,
/// patch values and the map of destination rows travel in the order and letter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pass {
    mode: Mode,
    at: u64,
    prompt: Prompt,
    rows: i32,
    cells: i32,
    windows: i32,
    pictures: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode {
    Whole,
    Blocks { hold: Spot, first: u8, end: u8 },
    Install { source: Spot, features: Spot },
}

struct Work {
    past: Spot,
    hidden: Spot,
    wide: Spot,
    index: Spot,
    share: Spot,
    angles: Spot,
    shuffle: Spot,
    windows: Spot,
    pictures: Spot,
    source: Spot,
    ones: Spot,
    bytes: u64,
}

impl Work {
    // A writer occupies at most 64 rows of text MLP. Between stages only
    // the tower residual and the metadata behind it must survive there.
    fn staged(p: Pass, hold: Spot) -> Self {
        let mut w = Self::new(hold.at, p.cells, p.rows, p.windows, p.pictures);
        let mut temp = Lay::default();
        temp.take(p.at);
        w.hidden = temp.take(w.hidden.bytes);
        w.wide = temp.take(w.wide.bytes);
        assert!(w.wide.end() <= hold.at);
        let mut keep = Lay::default();
        keep.take(w.past.end());
        for field in
            [&mut w.index, &mut w.share, &mut w.angles, &mut w.shuffle, &mut w.windows, &mut w.pictures, &mut w.source, &mut w.ones]
        {
            *field = keep.take(field.bytes);
        }
        assert!(keep.used() <= hold.end());
        w.bytes = keep.used() - p.at;
        w
    }

    fn new(at: u64, cells: i32, rows: i32, windows: i32, pictures: i32) -> Self {
        let patches = cells * 4;
        let mut lay = Lay::default();
        lay.take(at);
        let past = lay.fit(vision::Start::past_bytes(patches));
        let hidden = lay.fit(vision::Center::output_bytes(patches));
        // Patches, QKV, the wide MLP, the shuffled rows and the final cells
        // never overlap in time. The MLP is the only one that needs chunks.
        let wide =
            lay.take(vision::Turn::qkv_bytes(patches).unwrap().max(vision::Gelu::values_bytes(patches.min(CHUNK), FF).unwrap()));
        Self {
            past,
            hidden,
            wide,
            index: lay.fit(vision::Start::index_bytes(patches)),
            share: lay.fit(vision::Start::share_bytes(patches)),
            angles: lay.fit(vision::Turn::angles_bytes(patches)),
            shuffle: lay.fit(vision::Shuffle::source_bytes(cells)),
            windows: lay.fit(vision::Attend::spans_bytes(windows)),
            pictures: lay.fit(vision::Attend::spans_bytes(pictures)),
            source: lay.fit(vision::Put::source_bytes(rows)),
            ones: lay.take(2 * TEXT as u64),
            bytes: lay.used() - at,
        }
    }

    fn letter_bytes(&self, cells: i32) -> usize {
        // Card arrays start at 256-byte boundaries. A letter needs only 16.
        let metadata = self.ones.end() - self.index.at;
        (metadata + vision::Patch::input_bytes(cells * 4).unwrap()) as usize
    }

    fn input(&self, cells: i32) -> Spot {
        self.wide.part(0, vision::Patch::input_bytes(cells * 4).unwrap())
    }
}

impl<'a> Batch<'a> {
    pub fn new(pictures: &'a [Picture], rows: &[Row]) -> Result<Self, String> {
        if pictures.is_empty() || pictures.len() > CELLS || rows.is_empty() || rows.len() > CELLS {
            return Err("a picture pass needs 1 to 4096 pictures and 1 to 4096 prompt rows".into());
        }
        let mut ranges = BTreeMap::new();
        let mut cells = 0;
        for p in pictures {
            if ranges.insert(p.id(), (cells, p.cells(), false)).is_some() {
                return Err("include each picture once and refer to it by its digest".into());
            }
            cells += p.cells();
            if cells > CELLS {
                return Err(format!("{cells} picture cells exceed the {CELLS} available in one pass"));
            }
        }
        let mut source = Vec::with_capacity(rows.len());
        for row in rows {
            source.push(match row {
                Row::Word => -1,
                Row::Cell { picture, cell } => {
                    let (start, count, used) = ranges.get_mut(picture).ok_or("prompt refers to an absent picture")?;
                    if cell >= count {
                        return Err(format!("cell {cell} outside a picture of {count} cells"));
                    }
                    *used = true;
                    (*start + cell) as i32
                }
            });
        }
        if ranges.values().any(|(_, _, used)| !used) {
            return Err("a picture has no cells in the prompt slice".into());
        }
        let mut geometry = Geometry::default();
        for p in pictures {
            geometry.append(p.grid());
        }
        Ok(Self { pictures, geometry, source, cells: cells as i32 })
    }

    fn work(&self, at: u64) -> Work {
        Work::new(
            at,
            self.cells,
            self.source.len() as i32,
            (self.geometry.windows.len() / 3) as i32,
            (self.geometry.pictures.len() / 3) as i32,
        )
    }

    /// Bytes in the prompt scratch and the additional letter capacity at startup.
    /// A sequence always contains at least one cell, even at a window edge.
    pub fn limits() -> (u64, usize) {
        let n = CELLS as i32;
        let w = Work::new(0, n, n, n, n);
        (w.bytes, w.letter_bytes(n) + 15)
    }

    pub fn workspace(&self) -> u64 {
        self.work(0).bytes
    }

    pub fn letter_bytes(&self) -> usize {
        self.work(0).letter_bytes(self.cells) + 15
    }

    fn write(&self, work: &Work, letter: &mut Letter<'_>) {
        let mut frames = letter.put(work.input(self.cells));
        for picture in self.pictures {
            let (destination, rest) = frames.split_at_mut(picture.samples().len());
            destination.copy_from_slice(picture.samples());
            frames = rest;
        }
        let g = &self.geometry;
        letter.numbers(work.index, g.index.iter().copied());
        for (to, values) in [(work.share, &g.share), (work.angles, &g.angles)] {
            for (word, value) in letter.put(to).as_chunks_mut::<4>().0.iter_mut().zip(values) {
                *word = value.to_le_bytes();
            }
        }
        letter.numbers(work.shuffle, g.shuffle.iter().copied());
        letter.numbers(work.windows, g.windows.iter().copied());
        letter.numbers(work.pictures, g.pictures.iter().copied());
        letter.numbers(work.source, self.source.iter().copied());
        letter.put(work.ones).as_chunks_mut::<2>().0.fill(0x3c00u16.to_le_bytes());
    }
}

fn center(rows: i32, w: &Work, norm: Affine) -> Step {
    vision::Center { rows, past: w.past, weight: norm.weight, bias: norm.bias, output: w.hidden }.into()
}

fn inline_room(at: u64, scores_end: u64, mlp_end: u64) -> Spot {
    // The single-card Lt plan puts scores before q.
    Spot { on: On::Here, at, bytes: scores_end.max(mlp_end) - at }
}

#[test]
fn one_cell_fits_with_early_or_late_scores() {
    // Single-card NVFP4 orders for a one-cell picture in a 16-row prompt.
    let early = inline_room(20531838976, 20531838976, 21064843264);
    let late = inline_room(20410531840, 20732638208, 20705899520);
    assert!(early.bytes >= Work::new(0, 1, 16, 1, 1).bytes);
    assert_eq!(early.end(), 21064843264);
    assert_eq!(late.end(), 20732638208);
}

impl Eyes {
    /// From query through the last of scores and MLP the text pass has only temporaries. The
    /// letter arrives before norm::First, so keep both of its outputs clear.
    pub fn prepare(&self, batch: &Batch<'_>, memory: &crate::Memory, letter: &mut Letter<'_>) -> Result<Pass, String> {
        if memory.plan.weights != self.all {
            return Err("the picture tower and text must share the weight block".into());
        }
        let text = &memory.work;
        let room = inline_room(text.q.at, text.scores.end(), text.mlp.end());
        let prompt = Prompt { past: text.past, hidden: text.hidden, first: memory.layers[0].before_attention };
        self.place(batch, room, prompt, letter)
    }

    /// The same placement with explicit regions for a standalone round.
    pub fn place(&self, batch: &Batch<'_>, room: Spot, prompt: Prompt, letter: &mut Letter<'_>) -> Result<Pass, String> {
        let bytes = batch.workspace();
        if room.on != On::Here || room.bytes < bytes || !room.at.is_multiple_of(256) {
            return Err(format!("need {bytes} aligned bytes of prompt scratch, have {}", room.bytes));
        }
        let at = room.at;
        let work = room.part(0, bytes);
        let w = batch.work(at);
        let rows = batch.source.len() as i32;
        let need = vision::Put::past_bytes(rows).unwrap();
        if prompt.past.bytes < need
            || prompt.hidden.bytes < need
            || prompt.first.bytes < 2 * TEXT as u64
            || prompt.past.meets(prompt.hidden)
            || prompt.past.meets(self.all)
            || prompt.hidden.meets(self.all)
            || prompt.first.meets(prompt.past)
            || prompt.first.meets(prompt.hidden)
            || [prompt.past, prompt.hidden, prompt.first, self.all]
                .iter()
                .any(|s| s.on != On::Here || !s.at.is_multiple_of(16) || s.meets(work))
        {
            return Err("prompt rows, picture input and weights need separate, aligned places".into());
        }
        batch.write(&w, letter);
        Ok(Pass {
            mode: Mode::Whole,
            at,
            prompt,
            rows,
            cells: batch.cells,
            windows: (batch.geometry.windows.len() / 3) as i32,
            pictures: (batch.geometry.pictures.len() / 3) as i32,
        })
    }

    /// Insert immediately after the text table lookup and its two norms.
    pub fn steps(&self, pass: Pass) -> Vec<Step> {
        let Pass { at, prompt, rows, cells, windows, pictures, mode } = pass;
        let install = |source, features| {
            [
                Step::from(vision::Put { rows, cells, source, features, past: prompt.past }),
                // Recompute the second norm of norm::First on the substituted rows.
                Step::from(norm::Rms {
                    rows,
                    width: TEXT,
                    eps: EPS,
                    gemma: true,
                    input: prompt.past,
                    weight: prompt.first,
                    output: prompt.hidden,
                }),
            ]
        };
        let (w, first, end) = match mode {
            Mode::Whole => (Work::new(at, cells, rows, windows, pictures), 0, 50),
            Mode::Blocks { hold, first, end } => (Work::staged(pass, hold), first as usize, end as usize),
            Mode::Install { source, features } => return install(source, features).into(),
        };
        let input = w.input(cells);
        let patches = cells * 4;
        let chunks = (patches as usize).div_ceil(CHUNK as usize);
        let mut steps = Vec::with_capacity(12 + self.layers.len() * (6 + 3 * chunks));
        if first == 0 {
            self.bring(&mut steps, 0);
            steps.push(vision::Patch { rows: patches, input, weight: self.patch, past: w.past }.into());
            steps.push(
                vision::Start {
                    rows: patches,
                    table: self.positions,
                    index: w.index,
                    share: w.share,
                    weight: self.start.weight,
                    bias: self.start.bias,
                    past: w.past,
                }
                .into(),
            );
        }
        for (i, layer) in self.layers.iter().enumerate().take(end).skip(first) {
            self.bring(&mut steps, i + 1);
            steps.push(center(patches, &w, layer.before));
            steps.push(
                vision::Dense {
                    rows: patches,
                    width: D,
                    columns: 3 * D,
                    input: w.hidden,
                    weight: layer.qkv.weight,
                    bias: Some(layer.qkv.bias),
                    output: w.wide,
                }
                .into(),
            );
            steps.push(vision::Turn { rows: patches, angles: w.angles, qkv: w.wide }.into());
            let spans = if i % 4 == 3 || i == 49 { w.pictures } else { w.windows };
            steps.push(
                vision::Attend { rows: patches, tiles: (spans.bytes / 12) as i32, spans, qkv: w.wide, output: w.hidden }.into(),
            );
            steps.push(
                vision::Add {
                    rows: patches,
                    width: D,
                    input: w.hidden,
                    weight: layer.project.weight,
                    bias: layer.project.bias,
                    past: w.past,
                }
                .into(),
            );
            steps.push(center(patches, &w, layer.after));
            for start in (0..patches).step_by(CHUNK as usize) {
                let n = (patches - start).min(CHUNK);
                let at = start as u64 * D as u64;
                let (rows, width, columns, input, output) = (n, D, FF, w.hidden.from(at * 2), w.wide);
                steps.push(match &layer.up {
                    Up::Panels(m) => multiply::TallPlain { rows, width, columns, scale: m.scale[0], codes: m.codes, scales: m.scales, input, output }.into(),
                    Up::Half(weight) => vision::Dense { rows, width, columns, input, weight: *weight, bias: None, output }.into(),
                });
                steps.push(vision::Gelu { rows: n, width: FF, bias: Some(layer.up_bias), values: w.wide }.into());
                steps.push(
                    vision::Add {
                        rows: n,
                        width: FF,
                        input: w.wide,
                        weight: layer.down.weight,
                        bias: layer.down.bias,
                        past: w.past.from(at * 4),
                    }
                    .into(),
                );
            }
        }

        if end < self.layers.len() {
            return steps;
        }
        self.bring(&mut steps, 0); // the last norm is beside the first
        steps.push(center(patches, &w, self.end));
        steps.push(vision::Shuffle { cells, source: w.shuffle, input: w.hidden, output: w.wide }.into());
        for (group, input, output, weight, width) in [(51, w.wide, w.hidden, self.adapter[0], 6144), (52, w.hidden, w.wide, self.adapter[1], 4096)]
        {
            self.bring(&mut steps, group);
            steps.push(vision::Dense { rows: cells, width, columns: 4096, input, weight, bias: None, output }.into());
            steps.push(vision::Gelu { rows: cells, width: 4096, bias: None, values: output }.into());
        }
        self.bring(&mut steps, 53);
        steps.push(
            vision::Dense {
                rows: cells,
                width: 4096,
                columns: TEXT,
                input: w.wide,
                weight: self.project,
                bias: None,
                output: w.past,
            }
            .into(),
        );
        steps.push(
            norm::Rms { rows: cells, width: TEXT, eps: EPS, gemma: false, input: w.past, weight: w.ones, output: w.wide }.into(),
        );
        if let Mode::Blocks { hold, .. } = mode {
            let to = order::finished(hold, cells as usize);
            steps.push(Step::Copy { to, from: w.wide.part(0, to.bytes) });
        } else {
            steps.extend(install(w.source, w.wide));
        }
        steps
    }
}
