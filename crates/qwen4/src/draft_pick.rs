// SPDX-License-Identifier: Apache-2.0
//! The two passes over a quarter of the draft head. Sign bits lie in
//! strips of eight words, a word's nibbles together. Both passes see
//! words in increasing order within each of the eighty blocks.
use doors::{On, draft::{QwenPick, QwenPickOne}};
use model::{Lay, Spot};
use pack::Rank;

const WIDTH: usize = 2048;
const ROWS: usize = 776;
const BLOCKS: usize = 80;
const LOCAL: usize = ROWS * BLOCKS;

#[derive(Clone, Copy)]
pub(super) struct Pick {
    pub cards: usize,
    pub codes: Spot,
    pub scales: Spot,
    pub signs: Spot,
    pub means: Spot,
    pub posts: [Spot; 4],
    pub work: Spot,
}

impl Pick {
    fn planes() -> u64 {
        QwenPick::codes_bytes().unwrap()
            + QwenPick::scales_bytes().unwrap()
            + QwenPick::signs_bytes().unwrap()
            + QwenPick::means_bytes().unwrap()
    }

    fn planes_one() -> u64 {
        QwenPickOne::codes_bytes().unwrap()
            + QwenPickOne::scales_bytes().unwrap()
            + QwenPickOne::signs_bytes().unwrap()
            + QwenPickOne::means_bytes().unwrap()
    }

    pub fn bytes() -> u64 {
        Self::planes() + QwenPick::post0_bytes().unwrap() + QwenPick::work_bytes().unwrap()
    }

    pub fn bytes_one() -> u64 {
        Self::planes_one() + QwenPickOne::post_bytes().unwrap() + QwenPickOne::work_bytes().unwrap()
    }

    pub fn new(rank: Rank, lay: &mut Lay, fixed: &mut Vec<(Spot, Vec<u8>)>, kept: &mut Vec<Spot>) -> Self {
        let cards = rank.count();
        if cards == 1 {
            let plane = lay.take(Self::planes_one());
            fixed.push((plane, vec![0; plane.bytes as usize]));
            let codes = plane.part(0, QwenPickOne::codes_bytes().unwrap());
            let scales = plane.part(codes.bytes, QwenPickOne::scales_bytes().unwrap());
            let signs = plane.part(scales.end() - plane.at, QwenPickOne::signs_bytes().unwrap());
            let means = plane.part(signs.end() - plane.at, QwenPickOne::means_bytes().unwrap());
            let post = lay.fit(QwenPickOne::post_bytes());
            let work = lay.fit(QwenPickOne::work_bytes());
            kept.extend([post, work]);
            return Self { cards, codes, scales, signs, means, posts: [post; 4], work };
        }
        let plane = lay.take(Self::planes());
        fixed.push((plane, vec![0; plane.bytes as usize]));
        let codes = plane.part(0, QwenPick::codes_bytes().unwrap());
        let scales = plane.part(codes.bytes, QwenPick::scales_bytes().unwrap());
        let signs = plane.part(scales.end() - plane.at, QwenPick::signs_bytes().unwrap());
        let means = plane.part(signs.end() - plane.at, QwenPick::means_bytes().unwrap());
        let post = lay.fit(QwenPick::post0_bytes());
        let posts = std::array::from_fn(|card| Spot { on: if card == rank.index() { On::Here } else { On::Peer(card as u8) }, ..post });
        let work = lay.fit(QwenPick::work_bytes());
        kept.extend(posts);
        kept.push(work);
        Self { cards, codes, scales, signs, means, posts, work }
    }

    pub fn bind(self, fixed: &mut [(Spot, Vec<u8>)], weights: &[u8]) -> Result<(), String> {
        let total_planes = if self.cards == 1 { Self::planes_one() } else { Self::planes() };
        let (_, plane) = fixed
            .iter_mut()
            .find(|(at, _)| at.at == self.codes.at && at.bytes == total_planes)
            .ok_or("missing Qwen4 draft head planes")?;
        let (codes, rest) = plane.split_at_mut(self.codes.bytes as usize);
        let (scales, rest) = rest.split_at_mut(self.scales.bytes as usize);
        let (signs, means) = rest.split_at_mut(self.signs.bytes as usize);
        if self.cards == 1 {
            let quarters = codes
                .chunks_mut(LOCAL * 1024)
                .zip(scales.chunks_mut(LOCAL * 4))
                .zip(signs.chunks_mut(LOCAL * 128))
                .zip(means.chunks_mut(LOCAL * 4));
            let threads = std::thread::available_parallelism().map_err(|e| e.to_string())?.get().min(16);
            let share = ROWS * BLOCKS.div_ceil((threads / 4).max(1));
            return std::thread::scope(|scope| {
                let mut jobs = Vec::new();
                for (q, (((qc, qs), qbits), qm)) in quarters.enumerate() {
                    let q_weights = &weights[q * LOCAL * WIDTH * 2..(q + 1) * LOCAL * WIDTH * 2];
                    let pieces = qc
                        .chunks_mut(share * 1024)
                        .zip(qs.chunks_mut(share * 4))
                        .zip(qbits.chunks_mut(share * 128))
                        .zip(qm.chunks_mut(share * 4));
                    for (i, (((c, s), bits), m)) in pieces.enumerate() {
                        jobs.push(scope.spawn(move || encode(i * share, q_weights, c, s, bits, m)));
                    }
                }
                jobs.into_iter().try_for_each(|job| job.join().expect("draft head encoder ended"))
            });
        }
        let threads = std::thread::available_parallelism().map_err(|e| e.to_string())?.get().min(16);
        let share = ROWS * BLOCKS.div_ceil(threads);
        let pieces = codes
            .chunks_mut(share * 1024)
            .zip(scales.chunks_mut(share * 4))
            .zip(signs.chunks_mut(share * 128))
            .zip(means.chunks_mut(share * 4));
        std::thread::scope(|scope| {
            let jobs: Vec<_> =
                pieces.enumerate().map(|(i, (((c, s), bits), m))| scope.spawn(move || encode(i * share, weights, c, s, bits, m))).collect();
            jobs.into_iter().try_for_each(|job| job.join().expect("draft head encoder ended"))
        })
    }
}

// The FP32 addition order of the reference's contiguous reduction.
// A leaf has eight partial sums. Halves meet in a binary tree.
fn sum(values: &[f32]) -> f32 {
    if values.len() > 128 {
        let (a, b) = values.split_at(values.len() / 2);
        return sum(a) + sum(b);
    }
    let mut s = [0.; 8];
    for part in values.as_chunks::<8>().0 {
        for (v, x) in s.iter_mut().zip(part) {
            *v += x;
        }
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}

// The last fit changes the scale only. Rounding a fourth time would
// change the shortlist on real masks.
fn fit(row: &[f32; WIDTH], codes: &mut [u8]) -> (f32, f32) {
    let mean = sum(&row.map(f32::abs)) / WIDTH as f32;
    let mut scale = (sum(&row.map(|x| x * x)) / WIDTH as f32).sqrt().max(1e-10) * 0.35;
    let mut q = [0.; WIDTH];
    let mut product = [0.; WIDTH];
    for _ in 0..3 {
        let mut squares = [0.; 8];
        for i in 0..WIDTH {
            let code = (row[i] / scale).round_ties_even().clamp(-7., 7.);
            q[i] = code;
            product[i] = code * row[i];
            squares[i % 8] += code * code;
        }
        scale = (sum(&product) / squares.iter().sum::<f32>().max(1.)).max(1e-10);
    }
    for (dst, src) in codes.as_chunks_mut::<4>().0.iter_mut().zip(q.as_chunks::<8>().0) {
        for i in 0..4 {
            dst[i] = (src[i] + 8.) as u8 | (((src[i + 4] + 8.) as u8) << 4);
        }
    }
    (mean, scale)
}

fn encode(first: usize, weights: &[u8], codes: &mut [u8], scales: &mut [u8], signs: &mut [u8], means: &mut [u8]) -> Result<(), String> {
    let mut row = [0.; WIDTH];
    for (i, out) in codes.chunks_exact_mut(1024).enumerate() {
        let place = first + i;
        let word = place / ROWS + place % ROWS * BLOCKS;
        super::screen::read_row(weights, word, &mut row)?;
        let (mean, scale) = fit(&row, out);
        means[4 * i..][..4].copy_from_slice(&mean.to_le_bytes());
        scales[4 * i..][..4].copy_from_slice(&scale.to_le_bytes());
        for (chunk, values) in row[..1024].as_chunks::<32>().0.iter().enumerate() {
            let mut bits = 0u32;
            for (j, &v) in values.iter().enumerate() {
                bits |= u32::from(v < 0.) << (j / 2 + 16 * (j % 2));
            }
            let at = i / 8 * 1024 + (chunk % 8 * 32 + chunk / 8 * 8 + i % 8) * 4;
            signs[at..][..4].copy_from_slice(&bits.to_le_bytes());
        }
    }
    Ok(())
}
