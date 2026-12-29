// SPDX-License-Identifier: Apache-2.0
//! The next word over four cards by six-bit codes of the head (`kernels/head/qwen_sift.cu`). A launch reads these, not the whole head,
//! and takes up to sixteen rows at once.
use crate::{memory::Memory, mesh::Mesh};
use doors::head::QwenSift;
use layers::codes::{Bits, encode_in_order};
use model::{Lay, Spot, Step};
use pack::Pack;
use std::{fs::File, os::unix::fs::FileExt, path::Path};

/// Rows of a launch.
const ROWS: usize = 16;
const WIDTH: usize = 2048;
/// A block has every 80th word of the card, one behind the other in the codes.
const BLOCKS: usize = 80;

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

    pub fn bytes() -> u64 {
        [QwenSift::codes_bytes(), QwenSift::scales_bytes(), QwenSift::post0_bytes()].map(|bytes| bytes.expect("a small head")).iter().sum()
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
}

/// Reads the head once more from the pack and lays its codes out for the card.
pub(crate) fn bind(m: &mut Memory, folder: &Path) -> Result<(), String> {
    let Some(sift) = m.sift else { return Ok(()) };
    let file = folder.join(format!("rank{}.hpk", m.rank.index()));
    let wrong = |e: &dyn std::fmt::Display| format!("{}: {e}", file.display());
    let pack = Pack::open(&file).map_err(|e| wrong(&e))?;
    let mut head = vec![0; m.head.bytes as usize];
    File::open(&file).and_then(|f| f.read_exact_at(&mut head, pack.data_offset() as u64 + m.head.at - m.plan.weights.at)).map_err(|e| wrong(&e))?;
    let own = head.len() / (WIDTH * 2) / BLOCKS;
    let made = encode_in_order(&head, WIDTH, Bits::Six, |place| place / own + place % own * BLOCKS).map_err(|e| wrong(&e))?;
    for (place, made) in [(sift.codes, made.codes), (sift.scales, made.scales)] {
        let (_, plane) = m.plan.fixed.iter_mut().find(|(at, _)| *at == place).expect("the plan has both planes");
        assert_eq!(plane.len(), made.len(), "a plane is as large as the plan says");
        *plane = made;
    }
    Ok(())
}
