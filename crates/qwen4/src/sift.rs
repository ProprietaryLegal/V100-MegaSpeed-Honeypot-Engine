// SPDX-License-Identifier: Apache-2.0
//! The next word over four cards by six-bit codes of the head (`kernels/head/qwen_sift.cu`). A launch reads these, not the whole head,
//! and takes up to sixteen rows at once.
use crate::{memory::Memory, mesh::{Mesh, One}};
use doors::head::{QwenSift, QwenSiftOne, QwenSiftWideOne};
use layers::codes::{Bits, encode_in_order};
use model::{Lay, Spot, Step};
use pack::Pack;
use std::{fs::File, os::unix::fs::FileExt, path::Path};

/// Rows of a launch.
const ROWS: usize = 16;
const WIDTH: usize = 2048;
/// A block has every 80th word of the card, one behind the other in the codes (in four quarters of 776 on one card).
const BLOCKS: usize = 80;
const QUARTER_OWN: usize = 776;

#[derive(Clone, Copy)]
pub(super) struct Sift {
    codes: Spot,
    scales: Spot,
    post: Spot,
}

impl Sift {
    /// `fixed`: what a card gets at its start. The plan names the codes' places here; [`bind`] has the head and makes the codes.
    pub fn new(lay: &mut Lay, mesh: &Mesh, kept: &mut Vec<Spot>, fixed: &mut Vec<(Spot, Vec<u8>)>) -> Self {
        let sift = Self {
            codes: lay.fit(QwenSift::codes_bytes()),
            scales: lay.fit(QwenSift::scales_bytes()),
            post: lay.fit(QwenSift::post0_bytes()),
        };
        kept.extend((0..4).map(|card| mesh.on(card, sift.post)));
        fixed.extend([sift.codes, sift.scales].map(|plane| (plane, vec![0; plane.bytes as usize])));
        sift
    }

    pub fn new_one(lay: &mut Lay, kept: &mut Vec<Spot>, fixed: &mut Vec<(Spot, Vec<u8>)>) -> Self {
        let sift = Self {
            codes: lay.fit(QwenSiftOne::codes_bytes()),
            scales: lay.fit(QwenSiftOne::scales_bytes()),
            post: lay.fit(QwenSiftOne::post_bytes()),
        };
        kept.push(sift.post);
        fixed.extend([sift.codes, sift.scales].map(|plane| (plane, vec![0; plane.bytes as usize])));
        sift
    }

    pub fn bytes() -> u64 {
        [QwenSift::codes_bytes(), QwenSift::scales_bytes(), QwenSift::post0_bytes()].map(|bytes| bytes.expect("a small head")).iter().sum()
    }

    pub fn bytes_one() -> u64 {
        [QwenSiftOne::codes_bytes(), QwenSiftOne::scales_bytes(), QwenSiftOne::post_bytes()].map(|bytes| bytes.expect("a small head")).iter().sum()
    }

    /// The best word of each row, of all cards' words. `columns`: how many this card has.
    pub fn steps(self, m: &Memory, mesh: &Mesh, columns: i32, input: Spot, rows: i32, best: Spot) -> impl Iterator<Item = Step> {
        let post = std::array::from_fn::<_, 4, _>(|card| mesh.on(card, self.post));
        let (rank, state, matrix) = (m.rank.index() as i32, mesh.state(), m.head);
        (0..rows).step_by(ROWS).map(move |at| {
            let rows = (rows - at).min(ROWS as i32);
            QwenSift {
                rank,
                rows,
                columns,
                state,
                post0: post[0],
                post1: post[1],
                post2: post[2],
                post3: post[3],
                input: input.part(at as u64 * WIDTH as u64 * 2, rows as u64 * WIDTH as u64 * 2),
                codes: self.codes,
                scales: self.scales,
                matrix,
                best: best.part(at as u64 * 4, rows as u64 * 4),
            }
            .into()
        })
    }

    /// The best word of each row on one card: `head_qwen_sift_one` for <= 16 rows,
    /// `head_qwen_sift_wide_one` for 17..=64 rows (MEASURED 12/12 wins on V100 at 17..64 rows, in `Work::scratch`, which a written round leaves free).
    pub fn steps_one(self, m: &Memory, one: &One, columns: i32, input: Spot, rows: i32, best: Spot) -> Vec<Step> {
        let (state, post, matrix) = (one.state(), self.post, m.head);
        if rows > ROWS as i32 && rows <= 64 {
            return vec![QwenSiftWideOne {
                rows,
                columns,
                state,
                work: m.work.scratch.part(0, QwenSiftWideOne::work_bytes().expect("wide sift scratch")),
                input: input.part(0, rows as u64 * WIDTH as u64 * 2),
                codes: self.codes,
                scales: self.scales,
                matrix,
                best: best.part(0, rows as u64 * 4),
            }
            .into()];
        }
        (0..rows)
            .step_by(ROWS)
            .map(move |at| {
                let rows = (rows - at).min(ROWS as i32);
                QwenSiftOne {
                    rows,
                    columns,
                    state,
                    post,
                    input: input.part(at as u64 * WIDTH as u64 * 2, rows as u64 * WIDTH as u64 * 2),
                    codes: self.codes,
                    scales: self.scales,
                    matrix,
                    best: best.part(at as u64 * 4, rows as u64 * 4),
                }
                .into()
            })
            .collect()
    }
}

/// Reads the head once more from the pack and lays its codes out for the card.
pub(crate) fn bind(m: &mut Memory, folder: &Path) -> Result<(), String> {
    let Some(sift) = m.sift else { return Ok(()) };
    let file = folder.join(format!("rank{}.hpk", m.rank.index()));
    let wrong = |e: &dyn std::fmt::Display| format!("{}: {e}", file.display());
    let pack = Pack::open(&file).map_err(|e| wrong(&e))?;
    let head_weight = pack.head().weight("lm_head.weight").map_err(|e| wrong(&e))?;
    let mut head = vec![0; m.head.bytes as usize];
    File::open(&file)
        .and_then(|f| f.read_exact_at(&mut head, (pack.data_offset() + head_weight.offset) as u64))
        .map_err(|e| wrong(&e))?;
    let own = head.len() / (WIDTH * 2) / BLOCKS;
    let one_card = m.rank.count() == 1;
    let made = encode_in_order(&head, WIDTH, Bits::Six, |place| {
        if one_card {
            let b = place / own;
            let q = (place % own) / QUARTER_OWN;
            let i = (place % own) % QUARTER_OWN;
            b + (i * 4 + q) * BLOCKS
        } else {
            place / own + place % own * BLOCKS
        }
    })
    .map_err(|e| wrong(&e))?;
    for (place, made) in [(sift.codes, made.codes), (sift.scales, made.scales)] {
        let (_, plane) = m.plan.fixed.iter_mut().find(|(at, _)| *at == place).expect("the plan has both planes");
        assert_eq!(plane.len(), made.len(), "a plane is as large as the plan says");
        *plane = made;
    }
    Ok(())
}
