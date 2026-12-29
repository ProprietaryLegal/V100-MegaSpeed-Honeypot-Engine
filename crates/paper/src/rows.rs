// SPDX-License-Identifier: Apache-2.0
//! Norms accumulate in FP32 as specified. The two outputs of a fused
//! door each round once, with no half temporary between the norms.
use crate::{
    Card,
    number::{E2M1, e4m3, float, half},
};
use doors::{head, norm};

pub fn normalize(row: &mut [f32], eps: f32) {
    let squares = row.iter().map(|x| x * x).sum::<f32>();
    let inv = (squares / row.len() as f32 + eps).sqrt().recip();
    for x in row {
        *x *= inv
    }
}

fn weighted(row: &mut [f32], weight: &[f32], gemma: bool, eps: f32) {
    normalize(row, eps);
    for (x, w) in row.iter_mut().zip(weight) {
        *x *= if gemma { 1. + w } else { *w }
    }
}

impl Card {
    pub(super) fn rms(&mut self, d: norm::Rms) -> Result<(), String> {
        let width = d.width as usize;
        if !width.is_multiple_of(8) {
            return Err("width must be a multiple of 8".into());
        }
        let mut rows = self.halves(d.input, d.rows as usize * width);
        let w = self.halves(d.weight, width);
        for row in rows.chunks_exact_mut(width) {
            weighted(row, &w, d.gemma, d.eps)
        }
        self.write(d.output, &rows);
        Ok(())
    }

    pub(super) fn first(&mut self, d: norm::First) -> Result<(), String> {
        let width = d.width as usize;
        if !width.is_multiple_of(128) {
            return Err("width must be a multiple of 128".into());
        }
        let mut past = vec![0.; d.rows as usize * width];
        let mut hidden = past.clone();
        let w = self.halves(d.next, width);
        for (i, (row, out)) in past.chunks_exact_mut(width).zip(hidden.chunks_exact_mut(width)).enumerate() {
            let word = self.int(d.word, i);
            if !(0..d.words).contains(&word) {
                continue;
            }
            let offset = word as u64 * d.width as u64;
            let codes = self.bytes(d.codes.from(offset / 2), width / 2);
            let scales = self.bytes(d.scales.from(offset / 16), width / 16);
            for (j, pair) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let scale = e4m3(scales[j / 8]) * d.scale;
                pair[0] = scale * E2M1[(codes[j] & 15) as usize];
                pair[1] = scale * E2M1[(codes[j] >> 4) as usize];
            }
            normalize(row, d.eps);
            out.copy_from_slice(row);
            weighted(out, &w, true, d.eps);
        }
        self.write(d.past, &past);
        self.write(d.hidden, &hidden);
        Ok(())
    }

    pub(super) fn sandwich(&mut self, d: norm::Sandwich) -> Result<(), String> {
        let width = d.width as usize;
        let n = width * d.rows as usize;
        let mut past = self.halves(d.past, n);
        let mut hidden = self.halves(d.hidden, n);
        let post = self.halves(d.post, width);
        let next = self.halves(d.next, width);
        for (skip, row) in past.chunks_exact_mut(width).zip(hidden.chunks_exact_mut(width)) {
            weighted(row, &post, true, d.post_eps);
            for (x, y) in skip.iter_mut().zip(row.iter()) {
                *x += y
            }
            row.copy_from_slice(skip);
            weighted(row, &next, d.next_gemma, d.next_eps);
        }
        self.write(d.past, &past);
        self.write(d.hidden, &hidden);
        Ok(())
    }

    pub(super) fn capped(&mut self, d: head::Capped) -> Result<(), String> {
        if d.columns % 8 != 0 || d.words > d.columns || !d.cap.is_finite() || d.cap <= 0. {
            return Err("invalid word count, panel width or cap".into());
        }
        let columns = d.columns as usize;
        let mut scores = self.halves(d.scores, columns * d.rows as usize);
        for (i, row) in scores.chunks_exact_mut(columns).enumerate() {
            let (words, pad) = row.split_at_mut(d.words as usize);
            pad.fill(f32::NEG_INFINITY);
            let (mut best, mut max) = (0i32, f32::NEG_INFINITY);
            for (j, x) in words.iter_mut().enumerate() {
                // Compare exactly the half scores the door leaves behind.
                *x = float(half(d.cap * (*x / d.cap).tanh()));
                if x.is_nan() {
                    best = -1
                }
                if best >= 0 && *x > max {
                    max = *x;
                    best = j as i32
                }
            }
            let at = d.best.at as usize + 4 * i;
            self.block[at..at + 4].copy_from_slice(&best.to_le_bytes());
        }
        self.write(d.scores, &scores);
        Ok(())
    }
}
