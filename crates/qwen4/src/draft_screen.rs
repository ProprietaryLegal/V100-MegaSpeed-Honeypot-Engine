// SPDX-License-Identifier: Apache-2.0
//! The four-bit draft screen for a quarter of Qwen4's head. Its two
//! planes are made once at bind. The target always keeps the full head.
use crate::memory::Memory;
use doors::draft::QwenScreen;
use model::{Lay, Spot};
use pack::Pack;
use std::{fs::File, os::unix::fs::FileExt, path::Path};

const WIDTH: usize = 2048;
const GROUPS: usize = 160;
const WORDS: usize = 388;
const STRIP: usize = 8 * WIDTH / 2;

#[derive(Clone, Copy)]
pub(super) struct Screen {
    pub codes: Spot,
    pub scales: Spot,
}

impl Screen {
    pub fn new(lay: &mut Lay, fixed: &mut Vec<(Spot, Vec<u8>)>) -> Self {
        // The plan owns one contiguous transfer from the start. Bind
        // fills this buffer in place before the runner lays the card.
        let plane = lay.take(Self::bytes());
        fixed.push((plane, vec![0; plane.bytes as usize]));
        let codes = plane.part(0, QwenScreen::codes_bytes().unwrap());
        Self { codes, scales: plane.part(codes.bytes, QwenScreen::scales_bytes().unwrap()) }
    }

    pub fn bytes() -> u64 {
        QwenScreen::codes_bytes().unwrap() + QwenScreen::scales_bytes().unwrap()
    }
}

pub(super) fn bind(m: &mut Memory, folder: &Path) -> Result<(), String> {
    let Some(draft) = &m.draft else { return Ok(()) };
    let pick = draft.program.pick();
    if draft.screen.is_none() && pick.is_none() {
        return Ok(());
    }
    let file = folder.join(format!("rank{}.hpk", m.rank.index()));
    let pack = Pack::open(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let head = pack.head().weight("lm_head.weight").map_err(|e| e.to_string())?;
    let expected = GROUPS * WORDS * WIDTH * 2 * (4 / m.rank.count());
    let expected_at = m.plan.weights.at + m.away.place(&(head.offset as u64..(head.offset + head.bytes) as u64)).start;
    if pack.head().rank != m.rank || head.bytes != expected || expected_at != m.head.at || m.head.bytes != head.bytes as u64 {
        return Err(format!("{}: wrong rank or head plane for draft screen", file.display()));
    }
    let mut weights = vec![0; head.bytes];
    File::open(&file)
        .and_then(|f| f.read_exact_at(&mut weights, (pack.data_offset() + head.offset) as u64))
        .map_err(|e| format!("{}: {e}", file.display()))?;
    if let Some(pick) = pick {
        return pick.bind(&mut m.plan.fixed, &weights).map_err(|e| format!("{}: {e}", file.display()));
    }
    let table = draft.screen.expect("four-card screen");
    let (_, bytes) = m.plan.fixed.iter_mut()
        .find(|(p, _)| p.at == table.codes.at && p.bytes == Screen::bytes())
        .ok_or("missing Qwen4 screen plane")?;
    let (codes, scales) = bytes.split_at_mut(table.codes.bytes as usize);
    encode(&weights, codes, scales).map_err(|e| format!("{}: {e}", file.display()))
}

// Nano's choice of step, specialized for four bits. The smallest squared
// error wins. Sixteen sums give the compiler independent additions.
fn nearest(x: f32) -> f32 {
    const SHIFT: f32 = 12_582_912.;
    ((x + SHIFT) - SHIFT).clamp(-7., 7.)
}

fn scale(row: &[f32; WIDTH]) -> f32 {
    let peak = row.iter().fold(0_f32, |p, v| p.max(v.abs()));
    if peak == 0. {
        return 1.;
    }
    let mut best = (f32::INFINITY, 0.);
    for i in 0..12 {
        let step = peak * (1. - 0.05 * i as f32) / 7.5;
        let inverse = 1. / step;
        let mut sums = [0_f32; 16];
        for part in row.as_chunks::<16>().0 {
            for (sum, &x) in sums.iter_mut().zip(part) {
                let delta = x - nearest(x * inverse) * step;
                *sum += delta * delta;
            }
        }
        let error = sums.iter().sum();
        if error < best.0 {
            best = (error, step);
        }
    }
    best.1
}

pub(super) fn read_row(weights: &[u8], word: usize, row: &mut [f32; WIDTH]) -> Result<(), String> {
    let bytes = &weights[word * WIDTH * 2..][..WIDTH * 2];
    for (value, &pair) in row.iter_mut().zip(bytes.as_chunks::<2>().0) {
        let bits = u32::from(u16::from_le_bytes(pair));
        if bits & 0x7c00 == 0x7c00 {
            return Err(format!("nonfinite head weight at local word {word}"));
        }
        // The half's exponent, in FP32's place, is low by 112.
        let size = f32::from_bits((bits & 0x7fff) << 13) * f32::from_bits(0x7780_0000);
        *value = f32::from_bits(size.to_bits() | ((bits & 0x8000) << 16));
    }
    Ok(())
}

// Each block has two groups of 388 words, consecutive in the codes
// but 160 apart in the matrix. A strip has eight words. Each 512-byte
// step contains 32 inputs from each quarter of those words.
fn strip(first: usize, weights: &[u8], codes: &mut [u8], scales: &mut [u8]) -> Result<(), String> {
    let mut row = [0_f32; WIDTH];
    for (lane, scale_out) in scales.chunks_exact_mut(4).enumerate() {
        let at = first + lane;
        let word = at / (2 * WORDS) + at / WORDS % 2 * (GROUPS / 2) + at % WORDS * GROUPS;
        read_row(weights, word, &mut row)?;
        let step = scale(&row);
        scale_out.copy_from_slice(&step.to_le_bytes());
        let inverse = 1. / step;
        for (i, values) in row.as_chunks::<32>().0.iter().enumerate() {
            let (quarter, turn) = (i / 16, i % 16);
            let start = 512 * turn + 16 * (8 * quarter + lane);
            for (dst, part) in codes[start..start + 16].chunks_exact_mut(4).zip(values.as_chunks::<8>().0) {
                let mut packed = 0;
                for (j, x) in part.iter().enumerate() {
                    let four = (nearest(x * inverse) + 8.) as u32;
                    packed |= four << (4 * (j / 2) + 16 * (j % 2));
                }
                dst.copy_from_slice(&packed.to_le_bytes());
            }
        }
    }
    Ok(())
}

fn encode(weights: &[u8], codes: &mut [u8], scales: &mut [u8]) -> Result<(), String> {
    let threads = std::thread::available_parallelism().map_err(|e| e.to_string())?.get().min(16);
    let share = (GROUPS * WORDS / 8).div_ceil(threads);
    std::thread::scope(|scope| {
        let parts = codes.chunks_mut(STRIP * share).zip(scales.chunks_mut(32 * share));
        let jobs: Vec<_> = parts.enumerate().map(|(j, (c, s))| {
            scope.spawn(move || {
                for (k, (tile, scales)) in c.chunks_exact_mut(STRIP).zip(s.chunks_exact_mut(32)).enumerate() {
                    strip(8 * (j * share + k), weights, tile, scales)?;
                }
                Ok(())
            })
        }).collect();
        jobs.into_iter().try_for_each(|job| job.join().expect("draft encoder ended"))
    })
}
