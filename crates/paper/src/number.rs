// SPDX-License-Identifier: Apache-2.0
//! Binary16 at the boundary. Round halfway cases to an even last bit,
//! including the carry into the smallest normal and the carry to infinity.
use crate::{Card, Spot};

pub fn half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mag = b & 0x7fff_ffff;
    sign | match mag {
        0..=0x3300_0000 => 0,
        0x3300_0001..=0x387f_ffff => {
            let shift = 126 - (mag >> 23);
            let m = (mag & 0x7f_ffff) | 0x80_0000;
            ((m + (1 << (shift - 1)) - 1 + ((m >> shift) & 1)) >> shift) as u16
        }
        0x3880_0000..=0x477f_efff => ((mag - 0x3800_0000 + 4095 + ((mag >> 13) & 1)) >> 13) as u16,
        0x477f_f000..=0x7f80_0000 => 0x7c00,
        _ => 0x7e00,
    }
}

pub fn float(bits: u16) -> f32 {
    let m = u32::from(bits & 0x7fff);
    let sign = u32::from(bits & 0x8000) << 16;
    let magnitude = match m {
        0..1024 => (m as f32 * (1. / 16777216.)).to_bits(),
        0x7c00.. => 0x7f80_0000 | ((m & 1023) << 13),
        _ => (m << 13) + 0x3800_0000,
    };
    f32::from_bits(sign | magnitude)
}

pub const E2M1: [f32; 16] = [0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.];

pub const fn e4m3(b: u8) -> f32 {
    let m = (b & 127) as u32;
    let x = match m {
        127 => f32::NAN,
        0..8 => m as f32 / 512.,
        _ => f32::from_bits((m << 20) + (120 << 23)),
    };
    if b >= 128 { -x } else { x }
}

impl Card {
    // launch checked the extents. Spots can name more than this round uses.
    pub(crate) fn bytes(&self, s: Spot, n: usize) -> &[u8] {
        &self.block[s.at as usize..][..n]
    }
    pub(crate) fn halves(&self, s: Spot, n: usize) -> Vec<f32> {
        self.bytes(s, n * 2)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| float(u16::from_le_bytes(*b)))
            .collect()
    }
    pub(crate) fn write(&mut self, s: Spot, x: &[f32]) {
        for (out, &v) in self.block[s.at as usize..][..x.len() * 2].as_chunks_mut::<2>().0.iter_mut().zip(x) {
            *out = half(v).to_le_bytes()
        }
    }
    pub(crate) fn int(&self, s: Spot, i: usize) -> i32 {
        i32::from_le_bytes(self.block[s.at as usize + 4 * i..][..4].try_into().unwrap())
    }
}

#[test]
fn boundaries() {
    for (x, h) in [
        (1. + 1. / 2048., 0x3c00),
        (1. + 3. / 2048., 0x3c02),
        (-65520., 0xfc00),
        (2f32.powi(-25), 0),
        (3. * 2f32.powi(-25), 2),
        (2f32.powi(-14), 1024),
    ] {
        assert_eq!(half(x), h);
    }
    for bits in 0..=u16::MAX {
        let x = float(bits);
        if !x.is_nan() {
            assert_eq!(half(x), bits);
        }
    }
    assert_eq!([1, 8, 56, 126, 184].map(e4m3), [1. / 512., 1. / 64., 1., 448., -1.]);
}
