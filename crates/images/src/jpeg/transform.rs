// SPDX-License-Identifier: Apache-2.0
use super::Block;

// T.81 A.6.2, in units of 1/8192. Pairing outputs n and 7-n splits
// the cosine matrix into even (same sign) and odd (opposite sign) columns.
// Rounding the shared sums before distributing into these coefficients
// matches the integer inverse transform used by Pillow.
#[inline]
fn axis<const SHIFT: u32>(v: [i64; 8]) -> [i64; 8] {
    // With 11-bit coefficients and 16-bit quantizers the two axes use
    // fewer than 50 signed bits. All intermediate products fit in i64.
    use std::num::Wrapping as W;
    let [a, b, c, d, e, f, g, h] = v.map(W);
    let base = (a << 13) + W(1 << (SHIFT - 1));
    let u = base + (e << 13);
    let v = base - (e << 13);
    let diagonal = (c + g) * W(4433);
    let r = diagonal + c * W(6270);
    let s = diagonal - g * W(15137);
    let even = [u + r, v + s, v - s, u - r];
    let outer = (b + h) * W(7373);
    let inner = (d + f) * W(20995);
    let common = (b + d + f + h) * W(9633);
    let first = common - (b + f) * W(3196);
    let second = common - (d + h) * W(16069);
    let odd = [
        b * W(12299) - outer + first,
        d * W(25172) - inner + second,
        f * W(16819) - inner + first,
        h * W(2446) - outer + second,
    ];
    let mut out = [0; 8];
    for i in 0..4 {
        out[i] = (even[i] + odd[i]).0 >> SHIFT;
        out[7 - i] = (even[i] - odd[i]).0 >> SHIFT;
    }
    out
}

// T.81 Figure A.6. Sequential scans place nonzero coefficients directly
// in column order so the first inverse transform reads consecutive values.
const ORDER: [usize; 64] = [
    0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11,
    18, 24, 31, 40, 44, 53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34,
    37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
];

pub(super) const COLUMN: [usize; 64] = {
    let mut index = [0; 64];
    let mut i = 0;
    while i < 64 {
        index[ORDER[i]] = (i % 8) * 8 + i / 8;
        i += 1;
    }
    index
};

pub(super) fn samples(block: &Block, plane: &mut [u8], cols: usize, bx: usize, by: usize) {
    let stride = cols * 8;
    let offset = by * stride * 8 + bx * 8;
    let patch = &mut plane[offset..offset + stride * 7 + 8];
    if block[1..].iter().all(|&x| x == 0) {
        let grey = (((block[0] + 4) >> 3) + 128).clamp(0, 255) as u8;
        for row in patch.chunks_mut(stride) {
            row[..8].fill(grey)
        }
        return;
    }
    let mut work = [[0; 8]; 8];
    for (x, values) in block.as_chunks::<8>().0.iter().enumerate() {
        let column = values.map(i64::from);
        let tmp = if column[1..].iter().all(|&x| x == 0) {
            [column[0] << 2; 8]
        } else {
            axis::<11>(column)
        };
        for y in 0..8 {
            work[y][x] = tmp[y]
        }
    }
    for (row, coeff) in patch.chunks_mut(stride).zip(work) {
        let pixels = axis::<18>(coeff);
        for x in 0..8 {
            row[x] = (pixels[x] + 128).clamp(0, 255) as u8
        }
    }
}
