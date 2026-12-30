// SPDX-License-Identifier: Apache-2.0
//! L4_16, as in kernels/draft/test/incoai_narrow.py. Each warp reads
//! eight rows of 128 weights as 32 four-word vectors, then 32 scale pairs.

const RECORD: usize = 640;
const GROUP: usize = 16;

pub(super) const fn bytes(rows: usize, width: usize) -> usize {
    rows / 8 * (width / 128) * RECORD
}

// Round the positive step to binary16 before assigning the codes.
// Even a group of zeros gets the smallest positive half.
fn step(value: f32) -> u16 {
    if value < 1. / 16_384. {
        return (value * 16_777_216.).round_ties_even().max(1.) as u16;
    }
    let bits = value.to_bits();
    ((bits - 0x3800_0000 + 4095 + ((bits >> 13) & 1)) >> 13) as u16
}

fn single(half: u16) -> f32 {
    let sign = u32::from(half & 0x8000) << 16;
    let magnitude = u32::from(half & 0x7fff) << 13;
    f32::from_bits(sign | magnitude) * f32::from_bits(0x7780_0000)
}

fn assign(weights: &[f32; GROUP], scale: u16) -> [f32; GROUP] {
    let divisor = single(scale);
    // At 1.5 * 2^23 the FP32 spacing is one. Both signs round to even.
    const SHIFT: f32 = 12_582_912.;
    weights.map(|x| ((x / divisor + SHIFT) - SHIFT).clamp(-7., 7.))
}

// NumPy's FP32 sum of sixteen products adds the two eights first.
fn dot(a: &[f32; GROUP], b: &[f32; GROUP]) -> f32 {
    let p: [f32; 8] = std::array::from_fn(|i| a[i] * b[i] + a[i + 8] * b[i + 8]);
    ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))
}

fn fit(raw: &[[u8; 2]; GROUP]) -> Option<([f32; GROUP], u16)> {
    let bits = raw.map(u16::from_le_bytes);
    let peak = bits.iter().map(|w| w & 0x7fff).max().unwrap();
    if peak >= 0x7c00 {
        return None;
    }
    let weights = bits.map(single);
    let mut scale = step(single(peak) / 7.);
    let mut codes = assign(&weights, scale);
    for _ in 0..3 {
        let next = step(dot(&weights, &codes) / dot(&codes, &codes).max(1.));
        if next == scale {
            break;
        }
        scale = next;
        codes = assign(&weights, scale);
    }
    Some((codes, scale))
}

// The even places lie in the low half of the word and the odd in the high.
fn word(codes: &[f32]) -> [u8; 4] {
    let q = |i: usize| (codes[i] + 8.) as u8;
    [0, 4, 1, 5].map(|i| q(i) | q(i + 2) << 4)
}

pub(super) fn encode(raw: &[u8], width: usize, out: &mut [u8]) -> Result<(), String> {
    let stride = 2 * width;
    assert_eq!(raw.len() % (8 * stride), 0);
    assert_eq!(out.len(), bytes(raw.len() / stride, width));
    let mut records = out.as_chunks_mut::<RECORD>().0.iter_mut();
    for (tile, eight) in raw.chunks_exact(8 * stride).enumerate() {
        for col in (0..width).step_by(128) {
            let (words, scales) = records.next().unwrap().split_at_mut(512);
            for (row, input) in eight.chunks_exact(stride).enumerate() {
                let base = row % 4 + row / 4 * 16;
                let pairs = input[2 * col..2 * col + 256].as_chunks::<2>().0;
                for (k, group) in pairs.as_chunks::<GROUP>().0.iter().enumerate() {
                    let Some((codes, scale)) = fit(group) else {
                        return Err(format!("nonfinite draft weight in row {}, group at column {}", 8 * tile + row, col + GROUP * k));
                    };
                    // Two lanes four apart consume one group. They fetch
                    // its scale from the first lane for columns 0..64,
                    // the other lane for 64..128.
                    let lane = base + k % 2 * 8;
                    let code_at = lane * 16 + k / 2 * 4;
                    let scale_at = (lane + k / 4 * 4) * 4 + k / 2 % 2 * 2;
                    words[code_at..code_at + 4].copy_from_slice(&word(&codes[..8]));
                    words[code_at + 64..code_at + 68].copy_from_slice(&word(&codes[8..]));
                    scales[scale_at..scale_at + 2].copy_from_slice(&scale.to_le_bytes());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_step_and_codes_round_halfway_to_even() {
        for zero in [0_u16, 0x8000] {
            assert_eq!(fit(&[zero.to_le_bytes(); GROUP]), Some(([0.; GROUP], 1)));
        }
        assert_eq!(step(2.5 * 2_f32.powi(-24)), 2);
        assert_eq!(step(1023.5 * 2_f32.powi(-24)), 1024);
        assert_eq!(step(1. + 1. / 2048.), 0x3c00);
        assert_eq!(step(1. + 3. / 2048.), 0x3c02);
        let raw = [0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 4.5, -4.5, 5.5, -5.5, 6.5, -6.5, 7.5, -7.5];
        assert_eq!(assign(&raw, 0x3c00), [0., 0., 2., -2., 2., -2., 4., -4., 4., -4., 6., -6., 6., -6., 7., -7.]);
    }

    #[test]
    fn a_bad_half_in_the_last_group_stops_the_encoder() {
        let mut input = [0; 2048];
        for bits in [0x7c00_u16, 0xfc00, 0x7e00] {
            input[2046..].copy_from_slice(&bits.to_le_bytes());
            let error = encode(&input, 128, &mut [0; RECORD]).unwrap_err();
            assert!(error.contains("row 7, group at column 112"));
        }
    }
}
