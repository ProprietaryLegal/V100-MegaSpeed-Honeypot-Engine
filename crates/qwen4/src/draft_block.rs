// SPDX-License-Identifier: Apache-2.0
//! The drafter over four cards in two launches for up to sixteen rows: what it keeps of a round's rows (`kernels/draft/qwen_past.cu`), and its five layers (`kernels/draft/qwen_block.cu`).
//!
//! The layers read the planes where the pack's bytes lie. Two of a layer's matrices stand behind what the cards have shared out among them, the heads and the gated columns: of these a card
//! wants all rows and the columns that belong to its own part, where the pack gives it some rows with all columns. That is as many bytes, so [`bind`] puts them in the same place.
use super::{Draft, Planes, round::Writer};
use crate::{memory::Memory, round::Shape};
use doors::draft::{QwenBlock, QwenBlockFour, QwenBlockFourOne, QwenBlockOne, QwenPast, QwenPastOne, QwenPastTen, QwenPastTenOne};
use model::{Lay, Spot, Step};
use pack::{Pack, qwen4::draft::Shape as DraftShape};
use std::{fs::File, os::unix::fs::FileExt, path::Path};

/// Rows of a launch.
pub(super) const ROWS: i32 = 16;
const CARDS: usize = 4;
/// Rows of a matrix that one card's pack has.
const QUARTER: usize = 512;

#[path = "draft_codes.rs"]
mod codes;

// Each list is followed by the corresponding turned matrix.
const MLP: &[(&str, usize)] = &[("mlp.gate_proj", 1536), ("mlp.up_proj", 1536)];
const OTHER: &[(&str, usize)] = &[
    ("attention_conv.kernel_projection", 512),
    ("mlp_conv.kernel_projection", 512),
    ("self_attn.q_proj", 512),
    ("self_attn.k_proj", 256),
    ("self_attn.v_proj", 256),
];
const OTHER_FOUR: &[(&str, usize)] = &[
    ("attention_conv.kernel_projection", 512),
    ("mlp_conv.kernel_projection", 512),
    ("self_attn.q_proj", 512),
    ("self_attn.k_proj", 512),
    ("self_attn.v_proj", 512),
];
const MLP_ONE: &[(&str, usize)] = &[("mlp.gate_proj", 6144), ("mlp.up_proj", 6144)];
const OTHER_ONE: &[(&str, usize)] = &[
    ("attention_conv.kernel_projection", 512),
    ("mlp_conv.kernel_projection", 512),
    ("self_attn.q_proj", 2048),
    ("self_attn.k_proj", 256),
    ("self_attn.v_proj", 256),
];
const OTHER_ONE_FOUR: &[(&str, usize)] = &[
    ("attention_conv.kernel_projection", 512),
    ("mlp_conv.kernel_projection", 512),
    ("self_attn.q_proj", 2048),
    ("self_attn.k_proj", 512),
    ("self_attn.v_proj", 512),
];

pub(super) struct Together {
    cards: usize,
    shape: DraftShape,
    layers: Spot,
    /// For the launch of the layers, and for the one before it that keeps the rows: what the cards tell each other, and what a card's blocks do.
    letters: [Letters; 2],
    /// Four transfers a layer in the plan on four cards (two by columns, two by codes); two on one card (codes only).
    transfers: std::ops::Range<usize>,
}

#[derive(Clone, Copy)]
struct Letters {
    post: Option<Spot>,
    work: Spot,
}

impl Letters {
    /// This card's post or another's.
    fn on(&self, rank: pack::Rank, card: usize) -> Spot {
        let post = self.post.expect("post allocated");
        let on = if card == rank.index() { doors::On::Here } else { doors::On::Peer(card as u8) };
        Spot { on, ..post }
    }

    fn posts(&self, rank: pack::Rank) -> [Spot; CARDS] {
        std::array::from_fn(|card| self.on(rank, card))
    }
}

impl Together {
    pub fn new(rank: pack::Rank, shape: DraftShape, planes: &Planes, lay: &mut Lay, fixed: &mut Vec<(Spot, Vec<u8>)>) -> Result<Self, String> {
        let cards = rank.count();
        let first = planes["layers.0.input_layernorm.weight"];
        let layers = Spot { bytes: planes["norm.weight"].end() - first.at, ..first };
        let expected = match (cards, shape.kv_heads) {
            (1, 2) => QwenBlockOne::layers_bytes(),
            (1, 4) => QwenBlockFourOne::layers_bytes(),
            (_, 2) => QwenBlock::layers_bytes(),
            (_, 4) => QwenBlockFour::layers_bytes(),
            (_, kv) => return Err(format!("unsupported drafter kv_heads {kv}")),
        };
        if Some(layers.bytes) != expected {
            return Err(format!("the drafter's five layers have {} bytes from the first norm to the last", layers.bytes));
        }
        // The runner writes these transfers over the original pack. Only
        // the gate and up prefixes change for codes. The history launch
        // still reads its original FP16 keys, values and tap projection.
        let start = fixed.len();
        let size = |local: &[(&str, usize)], width| {
            let rows: usize = local.iter().map(|&(_, rows)| rows).sum();
            (codes::bytes(rows, 2048) + codes::bytes(2048, width)) as u64
        };
        if cards == 1 {
            let other = if shape.kv_heads == 4 { OTHER_ONE_FOUR } else { OTHER_ONE };
            for i in 0..5 {
                let plane = |part| planes[&format!("layers.{i}.{part}.weight")];
                let gate = plane("mlp.gate_proj").part(0, size(MLP_ONE, 6144));
                let up = plane("mlp.up_proj").part(0, size(other, 2048));
                for spot in [gate, up] {
                    fixed.push((spot, vec![0; spot.bytes as usize]));
                }
            }
            let transfers = start..fixed.len();
            let (block_work, past_post, past_work) = if shape.kv_heads == 4 {
                (QwenBlockFourOne::work_bytes(), QwenPastTenOne::post_bytes(), QwenPastTenOne::work_bytes())
            } else {
                (QwenBlockOne::work_bytes(), QwenPastOne::post_bytes(), QwenPastOne::work_bytes())
            };
            let letters = [
                Letters { post: None, work: lay.fit(block_work) },
                Letters { post: Some(lay.fit(past_post)), work: lay.fit(past_work) },
            ];
            Ok(Self { cards, shape, layers, letters, transfers })
        } else {
            let other = if shape.kv_heads == 4 { OTHER_FOUR } else { OTHER };
            for i in 0..5 {
                let plane = |part| planes[&format!("layers.{i}.{part}.weight")];
                let gate = plane("mlp.gate_proj").part(0, size(MLP, 1536));
                let up = plane("mlp.up_proj").part(0, size(other, 512));
                for spot in [plane("self_attn.o_proj"), plane("mlp.down_proj"), gate, up] {
                    fixed.push((spot, vec![0; spot.bytes as usize]));
                }
            }
            let transfers = start..fixed.len();
            let letters = if shape.kv_heads == 4 {
                [(QwenBlockFour::post0_bytes(), QwenBlockFour::work_bytes()), (QwenPastTen::post0_bytes(), QwenPastTen::work_bytes())]
            } else {
                [(QwenBlock::post0_bytes(), QwenBlock::work_bytes()), (QwenPast::post0_bytes(), QwenPast::work_bytes())]
            };
            Ok(Self { cards, shape, layers, letters: letters.map(|(post, work)| Letters { post: Some(lay.fit(post)), work: lay.fit(work) }), transfers })
        }
    }

    pub fn bytes(shape: DraftShape) -> u64 {
        let sizes = if shape.kv_heads == 4 {
            [QwenBlockFour::post0_bytes(), QwenBlockFour::work_bytes(), QwenPastTen::post0_bytes(), QwenPastTen::work_bytes()]
        } else {
            [QwenBlock::post0_bytes(), QwenBlock::work_bytes(), QwenPast::post0_bytes(), QwenPast::work_bytes()]
        };
        sizes.map(|bytes| bytes.expect("sixteen rows")).iter().sum()
    }

    pub fn bytes_one(shape: DraftShape) -> u64 {
        let sizes = if shape.kv_heads == 4 {
            [QwenBlockFourOne::work_bytes(), QwenPastTenOne::post_bytes(), QwenPastTenOne::work_bytes()]
        } else {
            [QwenBlockOne::work_bytes(), QwenPastOne::post_bytes(), QwenPastOne::work_bytes()]
        };
        sizes.map(|bytes| bytes.expect("sixteen rows")).iter().sum()
    }

    /// What stays from round to round: this card's posts and the others', and what its blocks have told each other.
    pub fn kept(&self, rank: pack::Rank) -> Vec<Spot> {
        if self.cards == 1 {
            self.letters.into_iter().flat_map(|letters| letters.post.into_iter().chain([letters.work])).collect()
        } else {
            self.letters.into_iter().flat_map(move |letters| letters.posts(rank).into_iter().chain([letters.work])).collect()
        }
    }

    /// Of all rows of these chats, one behind the other in `taps`, the keys and values that this card's queries look at go into the rings. No chat has more rows than a launch.
    pub fn keep(&self, m: &Memory, draft: &Draft, weights: &Planes, shapes: &[Shape], taps: Spot) -> Vec<Step> {
        let tap_bytes = self.shape.tap_bytes();
        let rows: Vec<_> = shapes.iter().flat_map(|shape| (0..shape.rows()).map(|nth| (shape.slot as i32, nth as i32))).collect();
        assert_eq!(rows.len() as u64 * tap_bytes, taps.bytes);
        let (sheet, slots) = (&draft.sheets[0], draft.sheets.len());
        let within = |spot: Spot| (spot.at - draft.all.at) as i32;
        let whole = weights["fc.weight"];
        let stride = (draft.all.bytes / slots as u64) as i32;
        let launch = |(i, rows): (usize, &[(i32, i32)])| -> Step {
            let of = |what: fn(&(i32, i32)) -> i32| std::array::from_fn(|k| rows.get(k).map_or(0, what));
            let taps_part = taps.part((i * ROWS as usize) as u64 * tap_bytes, rows.len() as u64 * tap_bytes);
            if self.cards == 1 {
                macro_rules! past_one {
                    ($door:ident) => {
                        $door {
                            rows: rows.len() as i32,
                            slots: slots as i32,
                            which: of(|row| row.0),
                            nth: of(|row| row.1),
                            stride,
                            first: within(sheet.first),
                            angles: within(sheet.angles),
                            ring: within(sheet.ring),
                            state: m.one.as_ref().expect("one card has One").state(),
                            post: self.letters[1].post.expect("one-card past post"),
                            work: self.letters[1].work,
                            taps: taps_part,
                            matrix: whole,
                            norm: weights["hidden_norm.weight"],
                            layers: self.layers,
                            sheets: draft.all,
                        }
                        .into()
                    };
                }
                if self.shape.taps.len() == 10 { past_one!(QwenPastTenOne) } else { past_one!(QwenPastOne) }
            } else {
                let [post0, post1, post2, post3] = self.letters[1].posts(m.rank);
                let rank = m.rank.index();
                let quarter = whole.bytes / CARDS as u64;
                macro_rules! past_four {
                    ($door:ident) => {
                        $door {
                            rank: rank as i32,
                            rows: rows.len() as i32,
                            slots: slots as i32,
                            which: of(|row| row.0),
                            nth: of(|row| row.1),
                            stride,
                            first: within(sheet.first),
                            angles: within(sheet.angles),
                            ring: within(sheet.ring),
                            state: m.mesh.as_ref().expect("four cards have a mesh").state(),
                            post0,
                            post1,
                            post2,
                            post3,
                            work: self.letters[1].work,
                            taps: taps_part,
                            matrix: whole.part(rank as u64 * quarter, quarter),
                            norm: weights["hidden_norm.weight"],
                            layers: self.layers,
                            sheets: draft.all,
                        }
                        .into()
                    };
                }
                if self.shape.taps.len() == 10 { past_four!(QwenPastTen) } else { past_four!(QwenPast) }
            }
        };
        rows.chunks(ROWS as usize).enumerate().map(launch).collect()
    }

    /// `block` rows of every chat that writes, into the target's rows.
    pub fn steps(&self, m: &Memory, draft: &Draft, writers: &[Writer<'_>], block: i32) -> Vec<Step> {
        let slots = draft.sheets.len();
        let within = |spot: Spot| (spot.at - draft.all.at) as i32;
        let sheet = &draft.sheets[0];
        let stride = (draft.all.bytes / slots as u64) as i32;
        let launch = |(i, group): (usize, &[Writer<'_>])| -> Step {
            let of = |what: fn(&Writer<'_>) -> i32| std::array::from_fn(|k| group.get(k).map_or(0, what));
            let row = 4096 * block as u64;
            let output = m.work.hidden.part((i * (ROWS / block) as usize) as u64 * row, group.len() as u64 * row);
            let answers = m.plan.answer.part(0, m.reply_bytes * slots as u64);
            if self.cards == 1 {
                macro_rules! block_one {
                    ($door:ident) => {
                        $door {
                            rows: group.len() as i32 * block,
                            block,
                            slots: slots as i32,
                            which: of(|w| w.slot as i32),
                            guessed: of(|w| i32::from(w.picks > 1)),
                            answered: m.reply_bytes as i32,
                            stride,
                            root: within(sheet.root),
                            extra: within(sheet.extra),
                            anchor: within(sheet.anchor),
                            turns: within(sheet.turns),
                            ring: within(sheet.ring),
                            state: m.one.as_ref().expect("one card has One").state(),
                            work: self.letters[0].work,
                            embed: m.embed,
                            layers: self.layers,
                            sheets: draft.all,
                            answers,
                            output,
                        }
                        .into()
                    };
                }
                if self.shape.kv_heads == 4 { block_one!(QwenBlockFourOne) } else { block_one!(QwenBlockOne) }
            } else {
                let [post0, post1, post2, post3] = self.letters[0].posts(m.rank);
                macro_rules! block_four {
                    ($door:ident) => {
                        $door {
                            rank: m.rank.index() as i32,
                            rows: group.len() as i32 * block,
                            block,
                            slots: slots as i32,
                            which: of(|w| w.slot as i32),
                            guessed: of(|w| i32::from(w.picks > 1)),
                            answered: m.reply_bytes as i32,
                            stride,
                            root: within(sheet.root),
                            extra: within(sheet.extra),
                            anchor: within(sheet.anchor),
                            turns: within(sheet.turns),
                            ring: within(sheet.ring),
                            state: m.mesh.as_ref().expect("four cards have a mesh").state(),
                            post0,
                            post1,
                            post2,
                            post3,
                            work: self.letters[0].work,
                            embed: m.embed,
                            layers: self.layers,
                            sheets: draft.all,
                            answers,
                            output,
                        }
                        .into()
                    };
                }
                if self.shape.kv_heads == 4 { block_four!(QwenBlockFour) } else { block_four!(QwenBlock) }
            }
        };
        writers.chunks((ROWS / block) as usize).enumerate().map(launch).collect()
    }
}

/// A rank's original planes. A layer reuses one read buffer for all of
/// its matrices. The runner checks the pack's blocks on the way to the card.
struct Source {
    file: File,
    pack: Pack,
}

impl Source {
    fn read(&self, name: &str, shape: [usize; 2], buf: &mut Vec<u8>) -> Result<(), String> {
        let at = |error: &dyn std::fmt::Display| format!("rank {}: {name}: {error}", self.pack.head().rank.index());
        let of = self.pack.head().weight(name).map_err(|e| at(&e))?;
        if of.shape != shape || of.layout != pack::Layout::Fp16 {
            return Err(at(&format!("expected FP16 {shape:?}, got {:?} {:?}", of.layout, of.shape)));
        }
        buf.resize(of.bytes, 0);
        self.file.read_exact_at(buf, (self.pack.data_offset() + of.offset) as u64).map_err(|e| at(&e))
    }
}

/// The two matrices after shared products need this rank's columns
/// across all four packs. Fit their codes only after turning them.
fn layer(packs: &[Source], rank: usize, index: usize, shape: DraftShape, fixed: &mut [(Spot, Vec<u8>); 4]) -> Result<(), String> {
    let [(_, output), (_, down), (_, gate), (_, up)] = fixed;
    let mut raw = Vec::new();
    let name = |part: &str| format!("dflash2.layers.{index}.{part}.weight");
    for (part, width, turned) in [("self_attn.o_proj", 2048, &mut *output), ("mlp.down_proj", 6144, &mut *down)] {
        let key = name(part);
        let share = turned.len() / CARDS;
        for (pack, rows) in packs.iter().zip(turned.chunks_exact_mut(share)) {
            pack.read(&key, [QUARTER, width], &mut raw)?;
            columns(&raw, width * 2, rank, rows);
        }
    }
    let mut fill = |target: &mut [u8], local: &[(&str, usize)], last: &str, turned: &[u8], width: usize| {
        let mut rest = target;
        for &(part, height) in local {
            let key = name(part);
            packs[rank].read(&key, [height, 2048], &mut raw)?;
            let (matrix, tail) = rest.split_at_mut(codes::bytes(height, 2048));
            codes::encode(&raw, 2048, matrix).map_err(|e| format!("rank {rank}: {key}: {e}"))?;
            rest = tail;
        }
        codes::encode(turned, width, rest).map_err(|e| format!("rank {rank}: {}: {e}", name(last)))
    };
    let other = if shape.kv_heads == 4 { OTHER_FOUR } else { OTHER };
    fill(gate, MLP, "mlp.down_proj", down, 1536)?;
    fill(up, other, "self_attn.o_proj", output, 512)
}

fn layer_one(pack: &Source, index: usize, shape: DraftShape, fixed: &mut [(Spot, Vec<u8>); 2]) -> Result<(), String> {
    let [(_, gate), (_, up)] = fixed;
    let mut raw = Vec::new();
    let name = |part: &str| format!("dflash2.layers.{index}.{part}.weight");
    let mut fill = |target: &mut [u8], local: &[(&str, usize)], last: &str, width: usize| {
        let mut rest = target;
        for &(part, height) in local {
            let key = name(part);
            pack.read(&key, [height, 2048], &mut raw)?;
            let (matrix, tail) = rest.split_at_mut(codes::bytes(height, 2048));
            codes::encode(&raw, 2048, matrix).map_err(|e| format!("rank 0: {key}: {e}"))?;
            rest = tail;
        }
        let key = name(last);
        pack.read(&key, [2048, width], &mut raw)?;
        codes::encode(&raw, width, rest).map_err(|e| format!("rank 0: {key}: {e}"))
    };
    let other = if shape.kv_heads == 4 { OTHER_ONE_FOUR } else { OTHER_ONE };
    fill(gate, MLP_ONE, "mlp.down_proj", 6144)?;
    fill(up, other, "self_attn.o_proj", 2048)
}

pub(super) fn bind(m: &mut Memory, folder: &Path) -> Result<(), String> {
    let Some(together) = m.draft.as_ref().and_then(|draft| draft.program.together()) else { return Ok(()) };
    let shape = together.shape;
    if together.cards == 1 {
        let path = folder.join("rank0.hpk");
        let pack = Pack::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if pack.head().rank != pack::Rank::new(0, 1).unwrap() {
            return Err(format!("{}: wrong rank for drafter", path.display()));
        }
        let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let source = Source { file, pack };
        let fixed = &mut m.plan.fixed[together.transfers.clone()];
        return std::thread::scope(|scope| {
            let jobs: Vec<_> = fixed.as_chunks_mut::<2>().0.iter_mut().enumerate().map(|(i, group)| {
                let source = &source;
                scope.spawn(move || layer_one(source, i, shape, group))
            }).collect();
            jobs.into_iter().try_for_each(|job| job.join().expect("draft encoder ended"))
        });
    }
    let packs = (0..CARDS).map(|rank| {
        let path = folder.join(format!("rank{rank}.hpk"));
        let pack = Pack::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if pack.head().rank != pack::Rank::new(rank, CARDS).unwrap() {
            return Err(format!("{}: wrong rank for drafter", path.display()));
        }
        let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Source { file, pack })
    });
    let packs = packs.collect::<Result<Vec<_>, String>>()?;
    let rank = m.rank.index();
    let fixed = &mut m.plan.fixed[together.transfers.clone()];
    std::thread::scope(|scope| {
        let jobs: Vec<_> = fixed.as_chunks_mut::<4>().0.iter_mut().enumerate().map(|(i, group)| {
            let packs = &packs;
            scope.spawn(move || layer(packs, rank, i, shape, group))
        }).collect();
        jobs.into_iter().try_for_each(|job| job.join().expect("draft encoder ended"))
    })
}

/// Of rows of `wide` bytes the quarter that is this card's.
fn columns(rows: &[u8], wide: usize, card: usize, out: &mut [u8]) {
    let own = wide / CARDS;
    for (row, out) in rows.chunks_exact(wide).zip(out.chunks_exact_mut(own)) {
        out.copy_from_slice(&row[card * own..][..own]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_cards_turn_their_rows_into_columns() {
        // A matrix of eight rows and eight places, a byte each: 10 times the row and the place. Every card's pack has two rows.
        let whole: Vec<u8> = (0..8).flat_map(|row| (0..8).map(move |place| 10 * row + place)).collect();
        for card in 0..CARDS {
            let mut out = vec![0; 16];
            for (pack, out) in whole.chunks_exact(16).zip(out.chunks_exact_mut(4)) {
                columns(pack, 8, card, out);
            }
            let place = 2 * card as u8;
            assert_eq!(out, (0..8).flat_map(|row| [10 * row + place, 10 * row + place + 1]).collect::<Vec<u8>>());
        }
    }
}

// The fitted step is rounded before each assignment. Compute the fit
// in double precision here, independently of the encoder's reduction.
#[cfg(all(test, feature = "registered-draft"))]
mod real {
    use super::*;
    use crate::Qwen4;
    use model::{Family, Wishes};
    use std::path::PathBuf;
    use units::{Pos, Rows};

    fn value(half: u16) -> f64 {
        let exponent = i32::from(half >> 10 & 31);
        let fraction = f64::from(half & 1023) + if exponent == 0 { 0. } else { 1024. };
        fraction * 2_f64.powi(exponent.max(1) - 25) * if half & 32768 == 0 { 1. } else { -1. }
    }

    fn fit(raw: &[[u8; 2]; 16]) -> (f64, [i32; 16]) {
        let w = raw.map(|pair| value(u16::from_le_bytes(pair)));
        let mut ratio = w.iter().map(|x| x.abs()).fold(0., f64::max) / 7.;
        for turn in 0..=3 {
            let step = f64::from(ratio as f32).max(2_f64.powi(-24));
            let unit = 2_f64.powi((step.log2().floor() as i32 - 10).max(-24));
            let scale = (step / unit).round_ties_even() * unit;
            let codes = w.map(|x| (x / scale).round_ties_even().clamp(-7., 7.) as i32);
            if turn == 3 {
                return (scale, codes);
            }
            let top: f64 = w.into_iter().zip(codes).map(|(x, c)| x * f64::from(c)).sum();
            ratio = top / f64::from(codes.iter().map(|c| c * c).sum::<i32>().max(1));
        }
        unreachable!()
    }

    // Read a warp's own four words and its two scales, in lane order.
    fn check_record(record: &[u8], rows: &[[u8; 256]; 8]) {
        let groups = rows.map(|row| row.as_chunks::<2>().0.as_chunks::<16>().0.iter().map(fit).collect::<Vec<_>>());
        for lane in 0..32 {
            let g = lane / 4 % 4;
            let row = &groups[lane % 4 + 4 * (lane / 16)];
            for i in 0..4 {
                let at = 16 * lane + 4 * i;
                let word = u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
                let expected = row[2 * i + g / 2].1;
                for (n, x) in [0, 2, 4, 6, 1, 3, 5, 7].into_iter().enumerate() {
                    assert_eq!(((word >> (4 * n)) & 15) as i32 - 8, expected[8 * (g % 2) + x]);
                }
            }
            for j in 0..2 {
                let at = 512 + 4 * lane + 2 * j;
                let scale = u16::from_le_bytes(record[at..at + 2].try_into().unwrap());
                assert_eq!(value(scale), row[g / 2 + 2 * j + 4 * (g % 2)].0);
            }
        }
    }

    #[test]
    fn block_codes_on_the_real_quarters() {
        let root = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").unwrap()).with_file_name("tp4");
        let output = std::env::var_os("QWEN4_BLOCK_OUT").map(PathBuf::from);
        let paths = (0..4).map(|i| root.join(format!("rank{i}.hpk")));
        let packs: Vec<_> = paths.clone().map(|p| Pack::open(p).unwrap()).collect();
        let files: Vec<_> = paths.map(|p| File::open(p).unwrap()).collect();
        let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
        let wishes = Wishes { longest: Some(Pos(8192)), pass: Some(Rows(16)), chats: Some(4), drafts: Some(Rows(3)), ..Wishes::default() };
        let mut parts = family.fit(32 << 30, &wishes).unwrap().parts;
        let mut checked = 0;
        for (rank, part) in parts.iter_mut().enumerate() {
            let m = &mut part.memory;
            bind(m, &root).unwrap();
            let head = packs[rank].head();
            let start = m.plan.weights.at + head.weight("dflash2.fc.weight").unwrap().offset as u64;
            let stop = m.plan.weights.at + head.weight("dflash2.norm.weight").unwrap().offset as u64;
            let transfers: Vec<_> = m.plan.fixed.iter().filter(|(s, _)| s.at < stop && s.end() > start).collect();
            // Only the two turned matrices and two shorter overlays per layer.
            assert_eq!(transfers.len(), 20);
            for layer in 0..5 {
                let name = |part: &str| format!("dflash2.layers.{layer}.{part}.weight");
                let mlp = [("mlp.gate_proj", 1536, 2048), ("mlp.up_proj", 1536, 2048), ("mlp.down_proj", 2048, 1536)];
                let other = [
                    ("attention_conv.kernel_projection", 512, 2048),
                    ("mlp_conv.kernel_projection", 512, 2048),
                    ("self_attn.q_proj", 512, 2048),
                    ("self_attn.k_proj", 256, 2048),
                    ("self_attn.v_proj", 256, 2048),
                    ("self_attn.o_proj", 2048, 512),
                ];
                for (side, size, matrices) in [("gate", 5_898_240, &mlp[..]), ("up", 3_276_800, &other[..])] {
                    let at = head.weight(&name(&format!("mlp.{side}_proj"))).unwrap().offset as u64;
                    let place = m.plan.weights.part(at, size);
                    let (_, bytes) = transfers.iter().find(|(s, _)| *s == place).unwrap();
                    assert_eq!(bytes.len(), size as usize);
                    if let Some(dir) = &output {
                        std::fs::write(dir.join(format!("r{rank}.l{layer}.{side}")), bytes).unwrap();
                    }
                    let mut base = 0;
                    for &(part, height, width) in matrices {
                        let turned = matches!(part, "self_attn.o_proj" | "mlp.down_proj");
                        for row in [0, height - 8] {
                            let source = if turned { row / 512 } else { rank };
                            let pack = &packs[source];
                            let tensor = pack.head().weight(&name(part)).unwrap();
                            for col in [0, width - 128] {
                                let rows = std::array::from_fn(|i| {
                                    let index = if turned { (row % 512 + i) * width * 4 + rank * width } else { (row + i) * width };
                                    let pos = pack.data_offset() + tensor.offset + 2 * (index + col);
                                    let mut raw = [0; 256];
                                    files[source].read_exact_at(&mut raw, pos as u64).unwrap();
                                    raw
                                });
                                let offset = base + (row / 8 * (width / 128) + col / 128) * 640;
                                check_record(&bytes[offset..offset + 640], &rows);
                                checked += 8 * 128;
                            }
                        }
                        base += height * width * 5 / 8;
                    }
                    assert_eq!(base, bytes.len());
                }
            }
        }
        assert_eq!(checked, 4 * 5 * 9 * 4 * 1024);
        eprintln!("compared {checked} codes and {} scales", checked / 16);
    }
}
