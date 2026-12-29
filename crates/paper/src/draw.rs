// SPDX-License-Identifier: Apache-2.0
//! Sampling over global word IDs, including scores gathered in card order.
use crate::{
    Card, Spot,
    number::{float, half},
};
use doors::draw::*;

const TILE: usize = 4096;
const KEEP: usize = 64;
const FAULT: u64 = u64::MAX;

// Ordered binary16 in the upper word. Both signed zeros have rank
// 32768. Lower IDs sort first when two scores agree.
fn key(bits: u16, id: usize) -> u64 {
    match bits {
        0xfc00 => 0,
        0x7c00..=0x7fff | 0xfc01..=0xffff => FAULT,
        _ => {
            let rank = if bits < 0x8000 { bits + 0x8000 } else { bits.wrapping_neg() };
            (u64::from(rank) << 32) | u64::from(!(id as u32))
        }
    }
}

fn leaders(keys: &mut Vec<u64>, limit: usize) {
    if keys.len() > limit {
        keys.select_nth_unstable_by(limit, |a, b| b.cmp(a));
        keys.truncate(limit);
    }
    keys.sort_unstable_by(|a, b| b.cmp(a));
}

impl Card {
    fn score_bits(&self, scores: Spot, i: usize) -> u16 {
        let at = scores.at as usize + i * 2;
        u16::from_le_bytes(self.block[at..at + 2].try_into().unwrap())
    }

    fn store_bits(&mut self, scores: Spot, i: usize, bits: u16) {
        let at = scores.at as usize + i * 2;
        self.block[at..at + 2].copy_from_slice(&bits.to_le_bytes())
    }

    pub(super) fn adjust(&mut self, d: Adjust) -> Result<(), String> {
        let mut last = None;
        for i in 0..d.count as usize {
            let entry = |j| self.int(d.changes, i * 5 + j);
            let (r, w) = (entry(0), entry(1));
            if !(0..d.rows).contains(&r) || !(0..d.words).contains(&w) || last >= Some((r, w)) {
                return Err(format!("invalid or unordered change {i}: row {r}, word {w}"));
            }
            last = Some((r, w));
            let [bias, rep, debit] = [2, 3, 4].map(|j| f32::from_bits(entry(j) as u32));
            if !bias.is_finite() || !rep.is_finite() || rep <= 0. || !debit.is_finite() {
                return Err(format!("invalid penalty in change {i}"));
            }
            if (d.first..d.first + d.columns).contains(&w) {
                let index = (r * d.columns + w - d.first) as usize;
                let score = float(self.score_bits(d.scores, index)) + bias;
                let adjusted = if score > 0. { score / rep } else { score * rep };
                self.store_bits(d.scores, index, half(adjusted - debit));
            }
        }
        Ok(())
    }

    pub(super) fn mask(&mut self, d: Mask) -> Result<(), String> {
        let stride = (d.words as usize).div_ceil(64) * 8;
        let mut last = -1;
        for i in 0..d.count as usize {
            let r = self.int(d.which, i);
            if r <= last || r >= d.rows {
                return Err(format!("invalid mask row {r} after {last}"));
            }
            last = r;
            for w in d.first..d.words.min(d.first + d.columns) {
                let bit = d.allowed.at as usize + i * stride + w as usize / 8;
                let index = (r * d.columns + w - d.first) as usize;
                if self.block[bit] & (1 << (w % 8)) == 0 && self.score_bits(d.scores, index) & 0x7fff < 0x7c00 {
                    self.store_bits(d.scores, index, 0xfc00);
                }
            }
        }
        Ok(())
    }

    pub(super) fn tiles(&mut self, d: Tiles) -> Result<(), String> {
        let columns = d.columns as usize;
        let mut keys = Vec::with_capacity(TILE);
        let mut at = d.best.at as usize;
        for r in 0..d.rows as usize {
            for start in (0..columns).step_by(TILE) {
                keys.clear();
                for j in start..columns.min(start + TILE) {
                    let id = d.first as usize + j;
                    if id >= d.words as usize {
                        break;
                    }
                    let value = key(self.score_bits(d.scores, r * columns + j), id);
                    if value != 0 {
                        keys.push(value)
                    }
                }
                leaders(&mut keys, KEEP);
                keys.resize(KEEP, 0);
                for value in &keys {
                    self.block[at..at + 8].copy_from_slice(&value.to_le_bytes());
                    at += 8;
                }
            }
        }
        Ok(())
    }
}

fn philox(seed: u64, place: u64, id: u32) -> [u32; 4] {
    let (mut low, mut high) = (seed as u32, (seed >> 32) as u32);
    let mut counter = [place as u32, (place >> 32) as u32, id, 0];
    for _ in 0..10 {
        let [a, b, c, d] = counter;
        let x = u64::from(a) * 0xd2511f53;
        let y = u64::from(c) * 0xcd9e8d57;
        counter = [(y >> 32) as u32 ^ b ^ low, y as u32, (x >> 32) as u32 ^ d ^ high, x as u32];
        low = low.wrapping_add(0x9e3779b9);
        high = high.wrapping_add(0xbb67ae85);
    }
    counter
}

struct Dice {
    temperature: f64,
    p: f64,
    minimum: f64,
    k: usize,
    seed: u64,
    place: u64,
}

struct Candidate {
    id: u32,
    log_weight: f64,
    weight: f64,
}

fn score(key: u64) -> f64 {
    let rank = (key >> 32) as u16;
    let bits = if rank >= 0x8000 { rank - 0x8000 } else { rank.wrapping_neg() };
    float(bits) as f64
}

impl Dice {
    fn greedy(&self) -> bool {
        self.temperature == 0. || self.k == 1
    }

    fn distribution(&self, mut keys: Vec<u64>, full: bool) -> Vec<Candidate> {
        if keys.is_empty() || keys.contains(&FAULT) {
            return vec![];
        }
        let limit = if full {
            keys.len()
        } else if self.greedy() {
            1
        } else if self.k == 0 {
            keys.len()
        } else {
            self.k
        };
        leaders(&mut keys, limit);
        let temperature = if self.greedy() { 1. } else { self.temperature };
        let max = score(keys[0]);
        let mut row = Vec::with_capacity(keys.len());
        for key in keys {
            let log_weight = (score(key) - max) / temperature;
            let weight = log_weight.exp();
            if !full && weight < self.minimum {
                break;
            }
            row.push(Candidate {
                id: !(key as u32),
                log_weight,
                weight,
            });
        }
        if !full && self.p < 1. && row.len() > 1 {
            // At most 2^19 terms, each <= 2^44. Only nucleus mass is
            // quantized. The race and the reported logs use FP64 weights.
            let units = |c: &Candidate| (c.weight * (1u64 << 44) as f64).round_ties_even() as u64;
            let total: u64 = row.iter().map(units).sum();
            let target = (self.p * total as f64).ceil() as u64;
            let mut prefix = 0;
            for i in 0..row.len() {
                prefix += units(&row[i]);
                if prefix >= target {
                    let last = row[i].log_weight;
                    let end = row.partition_point(|c| c.log_weight >= last);
                    row.truncate(end);
                    break;
                }
            }
        }
        row
    }

    fn draw(&self, keys: Vec<u64>) -> i32 {
        let row = self.distribution(keys, false);
        if let [only] = row.as_slice() {
            return only.id as i32;
        }
        let mut best = -1;
        let mut top = f64::NEG_INFINITY;
        for c in row {
            let [a, b, ..] = philox(self.seed, self.place, c.id);
            let bin = (u64::from(a) << 20) | u64::from(b >> 12);
            let u = (bin as f64 + 0.5) / (1u64 << 52) as f64;
            let value = c.log_weight - (-u.ln()).ln();
            if value > top || (value == top && (c.id as i32) < best) {
                top = value;
                best = c.id as i32;
            }
        }
        best
    }
}

struct Gather {
    rows: usize,
    columns: usize,
    words: usize,
    parts: usize,
}
impl Gather {
    fn new(rows: i32, columns: i32, words: i32, parts: i32) -> Result<Self, String> {
        if words > columns * parts {
            return Err("gather too small for vocabulary".into());
        }
        Ok(Self {
            rows: rows as usize,
            columns: columns as usize,
            words: words as usize,
            parts: parts as usize,
        })
    }
    fn scores(&self, card: &Card, spot: Spot, row: usize) -> Vec<u64> {
        let mut keys = Vec::new();
        for id in 0..self.words {
            let index = (id / self.columns * self.rows + row) * self.columns + id % self.columns;
            let value = key(card.score_bits(spot, index), id);
            if value != 0 {
                keys.push(value)
            }
        }
        keys
    }
    fn tiles(&self, card: &Card, spot: Spot, row: usize) -> Vec<u64> {
        let stride = self.columns.div_ceil(TILE) * KEEP * 8;
        let mut keys = Vec::new();
        for part in 0..self.parts {
            let at = (part * self.rows + row) * stride;
            for bytes in card.bytes(spot.from(at as u64), stride).as_chunks::<8>().0 {
                let value = u64::from_le_bytes(*bytes);
                if value == 0 {
                    continue;
                }
                let rank = value >> 32;
                if !(0x0401..=0xfbff).contains(&rank) || (!(value as u32) as usize) >= self.words {
                    return vec![FAULT];
                }
                keys.push(value);
            }
        }
        keys
    }
}

impl Card {
    fn dice(&self, spot: Spot, row: usize) -> Result<Dice, String> {
        let u = |i| self.int(spot, 8 * row + i) as u32;
        let wide = |i| u64::from(u(i)) | (u64::from(u(i + 1)) << 32);
        let [temperature, p, minimum] = [0, 1, 2].map(|i| f64::from(f32::from_bits(u(i))));
        if !temperature.is_finite() || temperature < 0. || !(p > 0. && p <= 1.) || !(0.0..=1.0).contains(&minimum) {
            return Err(format!("invalid draw settings for row {row}"));
        }
        Ok(Dice {
            temperature,
            p,
            minimum,
            k: u(3) as usize,
            seed: wide(4),
            place: wide(6),
        })
    }

    fn store_int(&mut self, spot: Spot, index: usize, value: i32) {
        let at = spot.at as usize + index * 4;
        self.block[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    pub(super) fn logprobs(&mut self, d: Logprobs) -> Result<(), String> {
        let g = Gather::new(d.rows, d.columns, d.words, d.parts)?;
        for i in 0..d.count as usize {
            let [r, n, basis] = [0, 1, 2].map(|j| self.int(d.requests, 3 * i + j));
            if !(0..d.rows).contains(&r) || !(0..=20).contains(&n) || !(0..=1).contains(&basis) {
                return Err(format!("invalid log request {i}: row {r}, top {n}, basis {basis}"));
            }
            let r = r as usize;
            let drawn = self.int(d.drawn, r);
            let dice = self.dice(d.dice, r)?;
            let row = dice.distribution(g.scores(self, d.scores, r), basis == 1);
            let mut logs = [(-1, f32::NEG_INFINITY); 21];
            if let Some(found) = row.iter().find(|c| c.id as i32 == drawn) {
                let normalizer = row.iter().map(|c| c.weight).sum::<f64>().ln();
                let listed = std::iter::once(found).chain(row.iter().take(n as usize));
                for (out, c) in logs.iter_mut().zip(listed) {
                    *out = (c.id as i32, (c.log_weight - normalizer) as f32);
                }
            }
            for (j, (id, log)) in logs.into_iter().enumerate() {
                let at = (i * 21 + j) * 2;
                self.store_int(d.logs, at, id);
                self.store_int(d.logs, at + 1, log.to_bits() as i32);
            }
        }
        Ok(())
    }

    pub(super) fn pick(&mut self, d: Pick) -> Result<(), String> {
        let g = Gather::new(d.rows, d.columns, d.words, d.parts)?;
        for r in 0..g.rows {
            let dice = self.dice(d.dice, r)?;
            let id = dice.draw(g.scores(self, d.scores, r));
            self.store_int(d.drawn, r, id)
        }
        Ok(())
    }

    pub(super) fn choose(&mut self, d: Choose) -> Result<(), String> {
        let g = Gather::new(d.rows, d.columns, d.words, d.parts)?;
        for r in 0..g.rows {
            let dice = self.dice(d.dice, r)?;
            if !dice.greedy() && !(1..=KEEP).contains(&dice.k) {
                return Err(format!("row {r} needs draw_pick"));
            }
            let id = dice.draw(g.tiles(self, d.best, r));
            self.store_int(d.drawn, r, id)
        }
        Ok(())
    }
}

#[test]
fn philox_zero() {
    // Random123 known-answer vector, also checked by reference.py.
    assert_eq!(philox(0, 0, 0), [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
}
