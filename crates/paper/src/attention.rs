// SPDX-License-Identifier: Apache-2.0
//! Prompts see the causal prefix of each chat. Groups may also contain
//! branches, so they see old pages plus the rows of their own family.
use crate::{
    Card,
    number::{float, half},
    rows::normalize,
};
use doors::{Spot, attention::*};

const HEAD: usize = 128;
const WINDOW: usize = 2048;

// Only stored outputs are half. In particular, use the FP32 query
// for scoring even if the round must also write it back as binary16.
fn turn(x: &mut [f32], eps: f32, angles: Option<&[f32]>) {
    for head in x.as_chunks_mut::<HEAD>().0 {
        normalize(head, eps);
        if let Some(a) = angles {
            for j in 0..64 {
                let (c, s) = (a[j], a[j + 64]);
                let (u, v) = (head[j], head[j + 64]);
                head[j] = u * c - v * s;
                head[j + 64] = v * c + u * s;
            }
        }
    }
}

impl Card {
    fn angles(&self, rows: i32, positions: Spot, reach: i32, source: Spot) -> Result<Vec<f32>, String> {
        let mut angles = Vec::with_capacity(rows as usize * HEAD);
        for row in 0..rows as usize {
            let pos = self.int(positions, row);
            if !(0..reach).contains(&pos) {
                return Err(format!("row {row}: angle {pos} outside reach"));
            }
            let data = self.bytes(source.from(pos as u64 * 512), 512);
            angles.extend(data.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)));
        }
        Ok(angles)
    }
    pub(super) fn window(&mut self, d: RoundWindow) -> Result<(), String> {
        let angles = self.angles(d.rows, d.positions, d.reach, d.angles)?;
        self.attend(
            RoundAll {
                rows: d.rows,
                heads: d.heads,
                kv_heads: d.kv_heads,
                slots: d.slots,
                pages: d.pages,
                eps: d.eps,
                scale: d.scale,
                length: d.length,
                places: d.places,
                table: d.table,
                family: d.family,
                gate: d.gate,
                k: d.k,
                v: d.v,
                q: d.q,
                keys: d.keys,
                values: d.values,
                sums: d.sums,
                output: d.output,
            },
            Some(&angles),
            false,
        )
    }

    pub(super) fn keep_window(&mut self, d: KeepWindow) -> Result<(), String> {
        let angles = self.angles(d.rows, d.positions, d.reach, d.angles)?;
        self.keep(
            KeepAll {
                rows: d.rows,
                kv_heads: d.kv_heads,
                slots: d.slots,
                eps: d.eps,
                places: d.places,
                k: d.k,
                v: d.v,
                keys: d.keys,
                values: d.values,
            },
            Some(&angles),
        )
    }
    pub(super) fn keep_all(&mut self, d: KeepAll) -> Result<(), String> {
        self.keep(d, None)
    }
    pub(super) fn prompt_window(&mut self, d: PromptWindow) -> Result<(), String> {
        let angles = self.angles(d.rows, d.positions, d.reach, d.angles)?;
        self.prompt(
            PromptAll {
                expected: d.expected,
                sums: d.sums,
                rows: d.rows,
                heads: d.heads,
                kv_heads: d.kv_heads,
                slots: d.slots,
                pages: d.pages,
                eps: d.eps,
                scale: d.scale,
                length: d.length,
                table: d.table,
                q: d.q,
                gate: d.gate,
                keys: d.keys,
                values: d.values,
                output: d.output,
            },
            Some(&angles),
        )
    }
    pub(super) fn prompt_all(&mut self, d: PromptAll) -> Result<(), String> {
        self.prompt(d, None)
    }
    pub(super) fn rounds_window(&mut self, d: RoundsWindow) -> Result<(), String> {
        let angles = self.angles(d.rows, d.positions, d.reach, d.angles)?;
        self.rounds(
            RoundsAll {
                rows: d.rows,
                chats: d.chats,
                tables: d.tables,
                heads: d.heads,
                kv_heads: d.kv_heads,
                slots: d.slots,
                pages: d.pages,
                eps: d.eps,
                scale: d.scale,
                starts: d.starts,
                length: d.length,
                whose: d.whose,
                places: d.places,
                table: d.table,
                family: d.family,
                gate: d.gate,
                k: d.k,
                v: d.v,
                q: d.q,
                keys: d.keys,
                values: d.values,
                sums: d.sums,
                output: d.output,
            },
            Some(&angles),
        )
    }
    pub(super) fn rounds_all(&mut self, d: RoundsAll) -> Result<(), String> {
        self.rounds(d, None)
    }
    pub(super) fn all(&mut self, d: RoundAll) -> Result<(), String> {
        self.attend(d, None, false)
    }

    fn keep(&mut self, d: KeepAll, angles: Option<&[f32]>) -> Result<(), String> {
        let stride = HEAD * d.kv_heads as usize;
        let mut keys = self.halves(d.k, stride * d.rows as usize);
        for (r, key) in keys.chunks_exact_mut(stride).enumerate() {
            let place = self.int(d.places, r);
            if place == -1 {
                continue;
            }
            if !(0..d.slots).contains(&place) {
                return Err(format!("row {r}: invalid slot {place}"));
            }
            turn(key, d.eps, angles.map(|a| &a[r * HEAD..][..HEAD]));
            let bytes = (stride * 2) as u64;
            let at = place as u64 * bytes;
            self.write(d.keys.from(at), key);
            self.copy(d.values.part(at, bytes), d.v.part(r as u64 * bytes, bytes))?;
        }
        Ok(())
    }

    fn prompt(&mut self, d: PromptAll, angles: Option<&[f32]>) -> Result<(), String> {
        let (rows, heads, kv) = (d.rows as usize, d.heads as usize, d.kv_heads as usize);
        if heads != 8 * kv && heads != 16 * kv {
            return Err(format!("{heads} queries over {kv} keys"));
        }
        let length = self.int(d.length, 0);
        if length < d.rows || length > d.pages * 16 {
            return Err(format!("invalid prompt length {length}"));
        }
        let (width, stride) = (heads * HEAD, kv * HEAD);
        let past = length as usize - rows;
        let start = if angles.is_some() { (past + 1).saturating_sub(WINDOW) } else { 0 };
        let mut q = self.halves(d.q, rows * width);
        let gate = self.halves(d.gate, rows * width);
        let mut output = vec![0.; q.len()];
        for (r, row) in q.chunks_exact_mut(width).enumerate() {
            turn(row, d.eps, angles.map(|a| &a[r * HEAD..][..HEAD]));
        }
        // Decode each history row only once for all query heads and rows.
        let mut keys = Vec::with_capacity((length as usize - start) * kv);
        let mut values = Vec::with_capacity(keys.capacity());
        for pos in start..length as usize {
            let slot = i64::from(self.int(d.table, pos / 16)) * 16 + (pos % 16) as i64;
            if !(0..i64::from(d.slots)).contains(&slot) {
                return Err(format!("position {pos}: invalid slot {slot}"));
            }
            for h in 0..kv {
                let at = ((slot as usize * stride + h * HEAD) * 2) as u64;
                keys.push(unpack(self.bytes(d.keys.from(at), 2 * HEAD)));
                values.push(unpack(self.bytes(d.values.from(at), 2 * HEAD)));
            }
        }
        let tile = rows.div_ceil(19);
        std::thread::scope(|scope| {
            for (i, chunk) in output.chunks_mut(tile * width).enumerate() {
                let (q, gate, keys, values) = (&q, &gate, &keys, &values);
                scope.spawn(move || {
                    let mut scores = Vec::with_capacity(keys.len() / kv);
                    for (j, row) in chunk.chunks_exact_mut(width).enumerate() {
                        let r = i * tile + j;
                        let end = past + r + 1 - start;
                        let begin = if angles.is_some() { end.saturating_sub(WINDOW) } else { 0 };
                        for (h, out) in row.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                            let at = r * width + h * HEAD;
                            let query = &q[at..][..HEAD];
                            let range = || (begin..end).map(|p| p * kv + h / (heads / kv));
                            scores.clear();
                            for t in range() {
                                scores.push(query.iter().zip(&keys[t]).map(|(a, b)| a * b).sum::<f32>() * d.scale);
                            }
                            let sum = softmax(&mut scores);
                            for (t, s) in range().zip(&scores) {
                                let p = s / sum;
                                for (x, val) in out.iter_mut().zip(&values[t]) {
                                    *x += val * p
                                }
                            }
                            for (x, g) in out.iter_mut().zip(&gate[at..]) {
                                *x /= 1. + (-g).exp()
                            }
                        }
                    }
                });
            }
        });
        self.write(d.output, &output);
        Ok(())
    }

    fn rounds(&mut self, d: RoundsAll, angles: Option<&[f32]>) -> Result<(), String> {
        if self.int(d.starts, 0) != 0 || self.int(d.starts, d.chats as usize) != d.rows {
            return Err("starts do not cover the round".into());
        }
        // Another group may already need rows of this pass in its history.
        self.keep(
            KeepAll {
                rows: d.rows,
                kv_heads: d.kv_heads,
                slots: d.slots,
                eps: d.eps,
                places: d.places,
                k: d.k,
                v: d.v,
                keys: d.keys,
                values: d.values,
            },
            angles,
        )?;
        for i in 0..d.chats as usize {
            let from = self.int(d.starts, i);
            let end = self.int(d.starts, i + 1);
            if !(from..=d.rows).contains(&end) || end - from > 8 {
                return Err(format!("entry {i}: invalid starts {from}..{end}"));
            }
            if from == end {
                continue;
            }
            let line = self.int(d.whose, i);
            if !(0..d.tables).contains(&line) {
                return Err(format!("entry {i}: no table {line}"));
            }
            let number = |s: Spot| s.from(from as u64 * 4);
            let data = |s: Spot, h: i32| s.from(from as u64 * h as u64 * 256);
            let group = RoundAll {
                rows: end - from,
                heads: d.heads,
                kv_heads: d.kv_heads,
                slots: d.slots,
                pages: d.pages,
                eps: d.eps,
                scale: d.scale,
                length: d.length.part(i as u64 * 4, 4),
                places: number(d.places),
                table: d.table.from(line as u64 * d.pages as u64 * 4),
                family: number(d.family),
                gate: data(d.gate, d.heads),
                k: data(d.k, d.kv_heads),
                v: data(d.v, d.kv_heads),
                q: data(d.q, d.heads),
                keys: d.keys,
                values: d.values,
                sums: d.sums,
                output: data(d.output, d.heads),
            };
            self.attend(group, angles.map(|a| &a[from as usize * HEAD..end as usize * HEAD]), true)?;
        }
        Ok(())
    }

    fn attend(&mut self, d: RoundAll, angles: Option<&[f32]>, kept: bool) -> Result<(), String> {
        let (rows, heads, kv) = (d.rows as usize, d.heads as usize, d.kv_heads as usize);
        if !matches!((heads, kv), (8 | 16, 1) | (32, 2)) {
            return Err(format!("{heads} queries over {kv} keys"));
        }
        let length = self.int(d.length, 0);
        if length < d.rows {
            return Err(format!("chat of {length} shorter than round"));
        }
        let past = length as usize - rows;
        let (width, stride) = (heads * HEAD, kv * HEAD);
        let mut q = self.halves(d.q, rows * width);
        let gate = self.halves(d.gate, rows * width);
        let mut k = self.halves(d.k, rows * stride);
        let v = self.halves(d.v, rows * stride);
        let mut output = vec![0.; q.len()];
        let mut places = Vec::new();
        for row in 0..rows {
            let place = self.int(d.places, row);
            if !(-1..d.slots).contains(&place) {
                return Err(format!("row {row}: invalid slot {place}"));
            }
            if !kept {
                places.push(place);
            }
            let a = angles.map(|a| &a[row * HEAD..][..HEAD]);
            turn(&mut q[row * width..][..width], d.eps, a);
            let key = &mut k[row * stride..][..stride];
            turn(key, d.eps, a);
            // Keys are the half page output. Read the same value whether
            // this query finds the key here or already on its page.
            if place >= 0 {
                for x in key {
                    *x = float(half(*x));
                }
            }
        }
        let start = if angles.is_some() { (past + 1).saturating_sub(WINDOW) } else { 0 };
        let mut slots = Vec::new();
        for pos in start..past {
            let page = pos / 16;
            if page >= d.pages as usize {
                return Err(format!("no page for position {pos}"));
            }
            let slot = i64::from(self.int(d.table, page)) * 16 + (pos % 16) as i64;
            if !(0..i64::from(d.slots)).contains(&slot) {
                return Err(format!("position {pos}: invalid slot {slot}"));
            }
            slots.push(slot as usize);
        }
        let mut scores = Vec::with_capacity(slots.len() + rows);
        for row in 0..rows {
            let family = self.int(d.family, row) as usize;
            let mask = family & 255;
            let depth = family >> 8;
            if mask >> rows != 0 || mask & (1 << row) == 0 || depth + 1 != mask.count_ones() as usize {
                return Err(format!("row {row}: invalid family {family:#x}"));
            }
            let skip = if angles.is_some() {
                (past + depth + 1).saturating_sub(WINDOW) - start
            } else {
                0
            };
            let branch = || (0..rows).filter(|r| mask & (1 << r) != 0);
            for h in 0..heads {
                let at = row * width + h * HEAD;
                let query = &q[at..][..HEAD];
                let off = h / (heads / kv) * HEAD;
                let old = |s: doors::Spot, slot: usize| {
                    let offset = (slot * stride + off) * 2;
                    self.bytes(s.from(offset as u64), 2 * HEAD)
                };
                let dot = |key: &[f32]| query.iter().zip(key).map(|(x, y)| x * y).sum::<f32>() * d.scale;
                scores.clear();
                for &slot in &slots[skip..] {
                    let key = unpack(old(d.keys, slot));
                    scores.push(dot(&key));
                }
                for j in branch() {
                    scores.push(dot(&k[j * stride + off..][..HEAD]))
                }
                // Subtract the largest logit before exponentiating. Both
                // the denominator and weighted sum are FP32.
                let sum = softmax(&mut scores);
                let out = &mut output[at..][..HEAD];
                let mut probs = scores.iter();
                let mut add = |values: &[f32]| {
                    let p = probs.next().unwrap() / sum;
                    for (x, val) in out.iter_mut().zip(values) {
                        *x += val * p
                    }
                };
                for &slot in &slots[skip..] {
                    add(&unpack(old(d.values, slot)))
                }
                for j in branch() {
                    add(&v[j * stride + off..][..HEAD])
                }
                for (x, g) in out.iter_mut().zip(&gate[at..]) {
                    *x /= 1. + (-g).exp()
                }
            }
        }
        for (row, slot) in places.into_iter().enumerate() {
            if slot >= 0 {
                let offset = (slot as usize * stride * 2) as u64;
                self.write(d.keys.from(offset), &k[row * stride..][..stride]);
                self.write(d.values.from(offset), &v[row * stride..][..stride]);
            }
        }
        self.write(d.q, &q);
        self.write(d.output, &output);
        Ok(())
    }
}

fn unpack(bytes: &[u8]) -> [f32; HEAD] {
    let bits = bytes.as_chunks::<2>().0;
    std::array::from_fn(|i| float(u16::from_le_bytes(bits[i])))
}

fn softmax(scores: &mut [f32]) -> f32 {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for score in scores {
        *score = (*score - max).exp();
        sum += *score
    }
    sum
}
