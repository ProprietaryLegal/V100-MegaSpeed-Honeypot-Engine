// SPDX-License-Identifier: Apache-2.0
//! Each rank takes whole cells. Only the residual lives across parts.
//! Between two exchanges all ranks can read the previous keys and values.
use crate::round::{Batch, End, Shape};
use desk::{Order, Prompt, Rows, pictures};
use doors::{On, attention, vision};
use model::{Lay, Letter, Plan, Spot, Step};
use pack::{Pack, qwen4_eyes::BLOCKS};
use std::{collections::BTreeMap, ops::Range, sync::Arc};

const CELLS: u64 = 4096;
const WIDTH: u64 = 1152;
const PAIR: u64 = WIDTH * 4;
const TEXT: u64 = 2048 * 2;
const PATCH: u64 = 768;
pub(crate) const TURNS: desk::Tower = desk::Tower { gallery: Rows(16_384), part: Rows(160) };

pub(crate) fn grid(picture: &pictures::Picture) -> (usize, usize) {
    let lines = picture.grid().height;
    let cells = picture.cells();
    assert!((64..=CELLS as usize).contains(&cells) && cells.is_multiple_of(lines));
    let across = cells / lines;
    assert_eq!(picture.grid().width, (across * 3072).div_ceil(588));
    (lines, across)
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct See {
    height: usize,
    width: usize,
    place: u32,
    part: u8,
    of: u8,
}

impl See {
    pub fn of(order: &Order) -> Option<Self> {
        let Order::See { picture, place, part, of, .. } = order else { return None };
        let (height, width) = grid(&picture.picture);
        Some(Self { height, width, place: *place, part: *part, of: *of })
    }

    pub fn batch(self) -> Batch {
        Batch(vec![Shape::new(1, End::See(self))])
    }

    pub fn warm() -> Self {
        Self { height: 8, width: 8, place: 0, part: 0, of: 1 }
    }

    fn own(self, rank: usize) -> Range<usize> {
        let at = |i| self.height * self.width * i / 4 * 4;
        at(rank)..at(rank + 1)
    }

    fn blocks(self) -> Range<usize> {
        let at = |i| BLOCKS * usize::from(i) / usize::from(self.of);
        at(self.part)..at(self.part + 1)
    }
}

struct Space {
    file: Spot,
    boxes: Spot,
    meta: Spot,
    gallery: Spot,
    pairs: Spot,
    source: Spot,
    patches: Spot,
    angles: Spot,
    past: Spot,
    row: Spot,
    q: Spot,
    local: Spot,
    middle: Spot,
}

impl Space {
    fn new(lay: &mut Lay, file: &Pack) -> Self {
        // At most 4096 patches per quarter. QKV, feed-forward hidden and
        // final projection use the middle buffer at different times.
        let n = CELLS;
        Self {
            file: lay.take(file.head().data_bytes as u64),
            boxes: lay.take(256),
            meta: lay.take(32),
            gallery: lay.take(u64::from(TURNS.gallery.0) * TEXT),
            pairs: lay.take(n * 4 * PAIR),
            source: lay.take(u64::from(crate::memory::PASS) * 4),
            patches: lay.take(n * PATCH),
            angles: lay.take(2 * CELLS * 36 * 4),
            past: lay.take(n * WIDTH * 4),
            row: lay.take(n * WIDTH * 2),
            q: lay.take(n * WIDTH * 2),
            local: lay.take(n * PAIR),
            middle: lay.take(n * 4304 * 2),
        }
    }
}

pub(crate) struct Tower {
    rank: usize,
    space: Space,
    file: Arc<Pack>,
    weights: BTreeMap<String, Spot>,
}

impl Tower {
    pub fn bytes(file: &Pack) -> u64 {
        let mut lay = Lay::default();
        Space::new(&mut lay, file);
        lay.used() + model::ALIGNED - 1
    }

    pub fn new(plan: &mut Plan, rank: usize, file: Arc<Pack>) -> Self {
        let mut lay = Lay::default();
        lay.take(plan.here);
        let s = Space::new(&mut lay, &file);
        plan.here = lay.used();
        plan.letter = (plan.letter + s.source.bytes).max(s.patches.bytes + s.meta.bytes + 256);
        plan.kept.extend([s.file, s.meta, s.source, s.patches, s.past]);
        for place in [s.boxes, s.gallery, s.pairs] {
            plan.kept.extend(peers(rank, place));
        }
        let turns = layers::Angles::with_width(10000., units::Pos(2 * CELLS as u32), 36);
        let data = (0..2 * CELLS as u32).flat_map(|i| turns.row(units::Pos(i)).iter().copied()).collect();
        plan.fixed.push((s.angles, data));
        let weights = file.head().tensors.iter().map(|w| {
            (w.name.clone(), s.file.part(w.offset as u64, w.bytes as u64))
        }).collect();
        Self { rank, space: s, file, weights }
    }

    pub fn beside(&self) -> (Arc<Pack>, Spot) {
        (self.file.clone(), self.space.file)
    }

    pub fn tell(&self, see: See, samples: Option<&[u8]>, letter: &mut Letter) {
        let own = see.own(self.rank);
        let grid = (see.height << 16) | see.width;
        letter.numbers(self.space.meta, [0, grid as i32, 0, 0, 0, 0, see.place as i32, 0]);
        if see.part == 0 {
            let into = letter.put(self.space.patches.part(0, own.len() as u64 * PATCH));
            match samples {
                Some(data) => into.copy_from_slice(&data[own.start * PATCH as usize..own.end * PATCH as usize]),
                None => into.fill(0),
            }
        }
    }

    pub fn sources<'a>(&self, letter: &mut Letter, rows: usize, prompts: impl Iterator<Item = Option<&'a Prompt>>) {
        let mut from = Vec::with_capacity(rows);
        for p in prompts.flatten() {
            let start = p.from.0 as usize;
            for (i, &word) in p.words[start..start + p.rows.0 as usize].iter().enumerate() {
                from.push(if pictures::is_cell(word) {
                    let at = p.from.0 + i as u32;
                    let shown = p.shown.iter().find(|s| (s.at.0..s.at.0 + s.rows.0).contains(&at)).expect("cell outside gallery");
                    assert!(shown.place + shown.rows.0 <= TURNS.gallery.0);
                    (shown.place + at - shown.at.0) as i32
                } else { -1 });
            }
        }
        if from.is_empty() { from.resize(rows, -1); }
        assert_eq!(rows, from.len());
        letter.numbers(self.space.source.part(0, rows as u64 * 4), from);
    }

    /// A long pass expands only the words owned by this rank. Use that
    /// same interval, after the planner has split the work.
    pub fn over(&self, words: Spot, steps: &mut Vec<Step>) {
        let i = steps.iter().position(|s| matches!(s, Step::Run(model::Launch::StateExpand(_)))).expect("embedding lookup");
        let Step::Run(model::Launch::StateExpand(d)) = &steps[i] else { unreachable!() };
        let source = self.space.source.part(d.words.at - words.at, d.rows as u64 * 4);
        let put = vision::QwenOver { rows: d.rows, taken: TURNS.gallery.0 as i32, source, kept: self.space.gallery, wide: d.wide };
        steps.insert(i + 1, put.into());
    }

    pub fn steps(&self, see: See) -> Vec<Step> {
        let s = &self.space;
        let own = see.own(self.rank);
        let (rows, first) = (own.len() as i32, own.start as i32);
        let (lines, across) = (2 * see.height as i32, 2 * see.width as i32);
        let total = lines * across;
        let at = |name: &str| self.weights[&format!("model.visual.{name}")];
        let weights = |name: &str| (at(&format!("{name}.weight")), at(&format!("{name}.bias")));
        let (past, row, q, mid) = (s.past, s.row, s.q, s.middle);
        let center = |(weight, bias)| vision::QwenCenter { rows, past, weight, bias, output: row }.into();
        let dense = |rows, width, columns, input, (weight, bias), output| {
            vision::QwenDense { rows, width, columns, input, weight, bias, output }.into()
        };
        let add = |width, input, (weight, bias)| vision::QwenAdd { rows, width, input, weight, bias, past }.into();
        let meet = |phase| {
            let [box0, box1, box2, box3] = peers(self.rank, s.boxes);
            attention::LatentPromptMeet {
                rank: self.rank as i32, rows: (total + 31) / 32, layer: 0, phase, meta: s.meta, box0, box1, box2, box3,
            }.into()
        };
        let spread = |input, target: Spot| {
            let [dst0, dst1, dst2, dst3] = peers(self.rank, target);
            attention::LatentPromptSpread { length: target.bytes as i32, input, dst0, dst1, dst2, dst3 }.into()
        };
        let mut out = Vec::<Step>::new();
        if see.part == 0 {
            let (weight, bias) = weights("patch_embed.proj");
            let table = at("pos_embed.weight");
            out.push(vision::QwenPatch { rows, first, lines, across, input: s.patches, weight, bias, table, past }.into());
            // The last prompt may still be reading the gallery.
            out.push(meet(0));
        }
        for i in see.blocks() {
            let pair = |name: &str| weights(&format!("blocks.{i}.{name}"));
            out.push(center(pair("norm1")));
            out.push(dense(rows, 1152, 3456, row, pair("attn.qkv"), mid));
            out.push(vision::QwenTurn { rows, first, across, places: lines.max(across), angles: s.angles, input: mid, q, kv: s.local }.into());
            out.push(spread(s.local, s.pairs.part(first as u64 * PAIR, rows as u64 * PAIR)));
            out.push(meet(2 * i as i32 + 1));
            out.push(vision::QwenAttend { rows, total, q, kv: s.pairs, output: row }.into());
            out.push(meet(2 * i as i32 + 2));
            out.push(add(1152, row, pair("attn.proj")));
            out.push(center(pair("norm2")));
            out.push(dense(rows, 1152, 4304, row, pair("mlp.linear_fc1"), mid));
            out.push(add(4304, mid, pair("mlp.linear_fc2")));
        }
        if see.part + 1 == see.of {
            out.push(center(weights("merger.norm")));
            out.push(dense(rows / 4, 4608, 4608, row, weights("merger.linear_fc1"), q));
            out.push(dense(rows / 4, 4608, 2048, q, weights("merger.linear_fc2"), mid));
            let dest = u64::from(see.place) + own.start as u64 / 4;
            out.push(spread(mid, s.gallery.part(dest * TEXT, rows as u64 / 4 * TEXT)));
            out.push(meet(2 * BLOCKS as i32 + 1));
        }
        out
    }
}

fn peers(rank: usize, spot: Spot) -> [Spot; 4] {
    std::array::from_fn(|i| Spot { on: if i == rank { On::Here } else { On::Peer(i as u8) }, ..spot })
}
