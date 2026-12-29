// SPDX-License-Identifier: Apache-2.0
//! Muse Glimmer still images. Spatial merge happens after window attention.
use crate::{
    Filter, Picture, Wrong,
    resize::{Precision, resize},
};

#[derive(Debug)]
pub struct Input {
    /// Cell counts. Multiply by 28 for pixels and by two for patches.
    pub columns: u32,
    pub rows: u32,
    /// [time=2][RGB][14][14] per patch in tower order.
    pub patches: Vec<[f32; 1176]>,
    /// One-based [column,row] for rotary embeddings.
    pub positions: Vec<[u32; 2]>,
    /// Patch offsets, including zero and the end.
    pub windows: Vec<u32>,
    /// Raster patch index to tower index.
    pub inverse: Vec<u32>,
    pub words: Vec<u32>,
}

// smart_resize puts four tuples in a Python set before taking the first
// minimum. Equal aspect errors (especially square pictures) are common.
// Reproduce CPython 3.13's tuple hash and eight-slot set iteration.
fn insert(slots: &mut [Option<(usize, usize)>; 8], pair: (usize, usize)) {
    const A: u64 = 11400714785074694791;
    const B: u64 = 14029467366897019727;
    const C: u64 = 2870177450012600261;
    let mut hash = C;
    for v in [pair.0, pair.1] {
        hash = hash
            .wrapping_add((v as u64).wrapping_mul(B))
            .rotate_left(31)
            .wrapping_mul(A);
    }
    hash = hash.wrapping_add(2 ^ (C ^ 3527539));
    let mut i = hash as usize & 7;
    while let Some(old) = slots[i] {
        if old == pair {
            return;
        }
        hash >>= 5;
        i = (i * 5 + 1 + (hash as usize & 7)) & 7;
    }
    slots[i] = Some(pair);
}

/// Return (columns, rows) of merged picture cells.
pub fn cells(width: usize, height: usize) -> Result<(usize, usize), Wrong> {
    if width == 0 || height == 0 || width.max(height) > 1 << 20 {
        return Err(Wrong("invalid Muse dimensions"));
    }
    let (mut h, mut w) = (height as f64 / 28., width as f64 / 28.);
    let aspect = w / h;
    if h * w > 4096.0 {
        h = (4096.0 / aspect).sqrt();
        w = h * aspect;
    }
    let mut choices = [None; 8];
    for r in [h.floor(), h.ceil()] {
        for c in [w.floor(), w.ceil()] {
            insert(&mut choices, (r as usize, c as usize))
        }
    }
    let target = height as f64 / width as f64;
    let err = |(r, c): &(usize, usize)| (*r as f64 / *c as f64 - target).abs();
    let (r, c) = choices
        .into_iter()
        .flatten()
        .filter(|(r, c)| (1..=4096).contains(&(r * c)))
        .min_by(|a, b| err(a).total_cmp(&err(b)))
        .ok_or(Wrong("no Muse grid within 4096 cells"))?;
    Ok((c, r))
}

pub fn prepare(pic: &Picture) -> Result<Input, Wrong> {
    let (cols, rows) = cells(pic.width, pic.height)?;
    let scaled = resize(pic, cols * 28, rows * 28, Filter::Lanczos, Precision::Torch)?;
    let (w, h) = (cols * 2, rows * 2);
    let mut inverse = vec![0; w * h];
    let mut patches = Vec::with_capacity(w * h);
    let mut positions = Vec::with_capacity(w * h);
    let mut windows = vec![0];
    for top in (0..h).step_by(32) {
        for left in (0..w).step_by(32) {
            for y in top..(top + 32).min(h) {
                for x in left..(left + 32).min(w) {
                    inverse[y * w + x] = patches.len() as u32;
                    positions.push([x as u32 + 1, y as u32 + 1]);
                    let mut patch = [0.; 1176];
                    for dy in 0..14 {
                        let start = ((y * 14 + dy) * scaled.width + x * 14) * 3;
                        for (i, &c) in scaled.rgb[start..start + 42].iter().enumerate() {
                            patch[196 * (i % 3) + dy * 14 + i / 3] = (f32::from(c) - 127.5) / 127.5;
                        }
                    }
                    patch.copy_within(..588, 588);
                    patches.push(patch);
                }
            }
            windows.push(patches.len() as u32);
        }
    }
    let mut words = vec![200092; rows * cols + 2];
    words[0] = 200080;
    words[rows * cols + 1] = 200081;
    Ok(Input {
        columns: cols as u32,
        rows: rows as u32,
        patches,
        positions,
        windows,
        inverse,
        words,
    })
}
