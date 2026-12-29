// SPDX-License-Identifier: Apache-2.0
//! Codes of a few bits for the words of the head, as `kernels/head/codes.cuh` reads them. A word has one scale, the one of a dozen that gets the least wrong, and it is written down how long that
//! rest is: from it the card knows for certain which words cannot be the best.

/// How many bits a code has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bits {
    Four,
    Six,
}

impl Bits {
    /// Codes go from minus this to this.
    const fn most(self) -> f32 {
        match self {
            Self::Four => 7.,
            Self::Six => 31.,
        }
    }
    /// Bytes of 32 inputs of each quarter of the width, for the eight words of a strip.
    const fn step(self) -> usize {
        match self {
            Self::Four => 512,
            Self::Six => 768,
        }
    }
    /// `words` words of this width have so many bytes of codes.
    pub const fn bytes(self, words: usize, width: usize) -> usize {
        words / 8 * (width / 128) * self.step()
    }
}

pub struct Codes {
    pub codes: Vec<u8>,
    /// Two FP32 a word: the scale of its codes, and how far they can be from it.
    pub scales: Vec<u8>,
}

/// So far can the card's own rounding take a product, as a share of the lengths of word and row: 192 steps of a tensor core and 101 additions, each wrong by 2^-23 at the very most.
const ROUNDING: f64 = 4e-5;

/// A finite half as FP32.
fn single(half: u16) -> f32 {
    // Moved to the place of FP32's exponent it is 2^112 too small, also where the half has no leading one.
    let size = f32::from_bits(u32::from(half & 0x7fff) << 13) * f32::from_bits(0x7780_0000);
    f32::from_bits(size.to_bits() | u32::from(half & 0x8000) << 16)
}

/// To the nearest whole number, of two equally near ones the even one. For numbers below 2^22.
fn nearest(x: f32) -> f32 {
    const UP: f32 = 12_582_912.;
    (x + UP) - UP
}

/// The scale of one word and what it leaves over.
fn scale(word: &[f32], bits: Bits) -> (f32, f32) {
    let most = bits.most();
    let peak = word.iter().fold(0f32, |peak, w| peak.max(w.abs()));
    if peak == 0. {
        return (1., 0.);
    }
    let rest = |step: f32| {
        let (over, mut sums) = (1. / step, [0f32; 16]);
        for some in word.as_chunks::<16>().0 {
            for (sum, w) in sums.iter_mut().zip(some) {
                let wrong = w - nearest(w * over).clamp(-most, most) * step;
                *sum += wrong * wrong;
            }
        }
        sums.iter().sum::<f32>()
    };
    let steps = (0..12).map(|i| peak * (1. - 0.05 * i as f32) / (most + 0.5));
    let step = steps.min_by(|a, b| rest(*a).total_cmp(&rest(*b))).expect("a dozen");
    let over = 1. / step;
    let (mut wrong, mut length) = (0f64, 0f64);
    for &w in word {
        let code = nearest(w * over).clamp(-most, most);
        wrong += (f64::from(w) - f64::from(code) * f64::from(step)).powi(2);
        length += f64::from(w).powi(2);
    }
    (step, ((wrong.sqrt() + ROUNDING * length.sqrt()) as f32).next_up())
}

/// Eight words.
fn strip<'a>(words: impl Iterator<Item = &'a [u8]>, width: usize, bits: Bits, codes: &mut [u8], scales: &mut [u8]) -> Result<(), String> {
    let mut word = vec![0f32; width];
    for (at, (halves, scales)) in words.zip(scales.chunks_exact_mut(8)).enumerate() {
        let halves = halves.as_chunks::<2>().0;
        if halves.iter().any(|half| half[1] & 0x7c == 0x7c) {
            return Err("a weight of the head is no number".into());
        }
        for (w, half) in word.iter_mut().zip(halves) {
            *w = single(u16::from_le_bytes(*half));
        }
        let (step, rest) = scale(&word, bits);
        scales[..4].copy_from_slice(&step.to_le_bytes());
        scales[4..].copy_from_slice(&rest.to_le_bytes());
        let (most, over) = (bits.most(), 1. / step);
        for (part, inputs) in word.as_chunks::<32>().0.iter().enumerate() {
            let (quarter, turn) = (part / (width / 128), part % (width / 128));
            let (mut high, mut low) = ([0u32; 4], [0u32; 2]);
            for (i, &w) in inputs.iter().enumerate() {
                let code = (nearest(w * over).clamp(-most, most) + most + 1.) as u32;
                let (eight, half, odd) = (i / 8, i % 8 / 2, i % 2);
                match bits {
                    Bits::Four => high[eight] |= code << (4 * half + 16 * odd),
                    Bits::Six => {
                        high[eight] |= code >> 2 << (4 * half + 16 * odd);
                        low[eight / 2] |= (code & 3) << (eight % 2 * 8 + 2 * half + 16 * odd);
                    }
                }
            }
            let step = &mut codes[turn * bits.step()..][..bits.step()];
            let seat = quarter * 8 + at;
            step[seat * 16..][..16].copy_from_slice(high.map(u32::to_le_bytes).as_flattened());
            if bits == Bits::Six {
                step[512 + seat * 8..][..8].copy_from_slice(low.map(u32::to_le_bytes).as_flattened());
            }
        }
    }
    Ok(())
}

/// The words of a matrix of halves, `[words][width]`, in codes, one after another. As many threads as the machine has, sixteen at most: a head of 400 MB takes them a fraction of a second.
pub fn encode(matrix: &[u8], width: usize, bits: Bits) -> Result<Codes, String> {
    encode_in_order(matrix, width, bits, |place| place)
}

/// The same, with the word `word_at(place)` in each place.
pub fn encode_in_order(matrix: &[u8], width: usize, bits: Bits, word_at: impl Fn(usize) -> usize + Sync) -> Result<Codes, String> {
    let words = matrix.len() / (width * 2);
    assert!(width.is_multiple_of(128) && words.is_multiple_of(8) && matrix.len() == words * width * 2);
    let mut made = Codes { codes: vec![0; bits.bytes(words, width)], scales: vec![0; words * 8] };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    let share = (words / 8).div_ceil(threads);
    let each = bits.bytes(8, width);
    let word_at = &word_at;
    std::thread::scope(|scope| {
        let parts = made.codes.chunks_mut(share * each).zip(made.scales.chunks_mut(share * 64)).enumerate();
        let running: Vec<_> = parts
            .map(|(part, (codes, scales))| {
                scope.spawn(move || {
                    let mut strips = codes.chunks_exact_mut(each).zip(scales.chunks_exact_mut(64)).enumerate();
                    strips.try_for_each(|(i, (codes, scales))| {
                        let first = (part * share + i) * 8;
                        let words = (first..first + 8).map(|place| &matrix[word_at(place) * width * 2..][..width * 2]);
                        strip(words, width, bits, codes, scales)
                    })
                })
            })
            .collect();
        running.into_iter().try_for_each(|one| one.join().expect("an encoder ended"))
    })?;
    Ok(made)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The number that the card reads for an input of a word, by the picture at the top of `kernels/head/codes.cuh`.
    fn read(codes: &[u8], width: usize, bits: Bits, word: usize, input: usize) -> i32 {
        let (quarter, inside) = (input / (width / 4), input % (width / 4));
        let (turn, i) = (inside / 32, inside % 32);
        let step = &codes[(word / 8 * (width / 128) + turn) * bits.step()..];
        let four = |at: usize| u32::from_le_bytes(step[at..at + 4].try_into().unwrap());
        // Of eight inputs 0 2 4 6 are in the lower sixteen bits and 1 3 5 7 above them.
        let seat = quarter * 8 + word % 8;
        let high = four(seat * 16 + i / 8 * 4) >> [0, 16, 4, 20, 8, 24, 12, 28][i % 8] & 15;
        match bits {
            Bits::Four => high as i32 - 8,
            Bits::Six => {
                let low = four(512 + seat * 8 + i / 16 * 4) >> (i / 8 % 2 * 8) >> [0, 16, 2, 18, 4, 20, 6, 22][i % 8] & 3;
                (high * 4 + low) as i32 - 32
            }
        }
    }

    fn halves(words: usize, width: usize) -> Vec<u8> {
        // Numbers with a sign, four exponents and all bits behind them, from a fixed walk through 2^32.
        let mut state = 1u32;
        let next = |_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let bits = state >> 13;
            ((bits & 0x8000) | (11 + (bits >> 10 & 3)) << 10 | bits & 0x3ff) as u16
        };
        (0..words * width).map(next).flat_map(u16::to_le_bytes).collect()
    }

    #[test]
    fn every_half_becomes_its_number() {
        for (half, number) in [(0u16, 0f32), (1, 2f32.powi(-24)), (0x03ff, 1023. * 2f32.powi(-24)), (0x0400, 2f32.powi(-14)), (0x3c00, 1.), (0xc248, -3.140_625), (0x7bff, 65504.)] {
            assert_eq!(single(half), number);
        }
    }

    #[test]
    fn what_the_codes_say_is_as_near_as_they_claim() {
        for (width, bits, share) in [(3072, Bits::Six, 0.05), (768, Bits::Four, 0.2)] {
            let mut matrix = halves(24, width);
            matrix[5 * width * 2..6 * width * 2].fill(0);
            let made = encode(&matrix, width, bits).unwrap();
            for word in 0..24 {
                let number = |at: usize| f32::from_le_bytes(made.scales[at..at + 4].try_into().unwrap());
                let (scale, claimed) = (f64::from(number(word * 8)), f64::from(number(word * 8 + 4)));
                let (mut wrong, mut length) = (0f64, 0f64);
                for input in 0..width {
                    let at = (word * width + input) * 2;
                    let half = f64::from(single(u16::from_le_bytes([matrix[at], matrix[at + 1]])));
                    let code = read(&made.codes, width, bits, word, input);
                    assert!(code.abs() as f32 <= bits.most());
                    wrong += (half - f64::from(code) * scale).powi(2);
                    length += half * half;
                }
                assert!(wrong.sqrt() + 3.9e-5 * length.sqrt() <= claimed, "word {word}");
                assert!(claimed <= share * length.sqrt(), "word {word}: {claimed} of {}", length.sqrt());
            }
        }
    }

    #[test]
    fn a_word_has_the_same_codes_wherever_it_stands() {
        let (width, matrix) = (2048, halves(24, 2048));
        let (made, turned) = (encode(&matrix, width, Bits::Six).unwrap(), encode_in_order(&matrix, width, Bits::Six, |place| place * 7 % 24).unwrap());
        for place in 0..24 {
            let word = place * 7 % 24;
            assert_eq!(turned.scales[place * 8..][..8], made.scales[word * 8..][..8]);
            assert!((0..width).all(|input| read(&turned.codes, width, Bits::Six, place, input) == read(&made.codes, width, Bits::Six, word, input)));
        }
    }

    #[test]
    fn a_weight_that_is_no_number_is_refused() {
        let mut matrix = halves(16, 768);
        matrix[9 * 768 * 2 + 1] = 0x7e;
        assert!(encode(&matrix, 768, Bits::Four).is_err());
    }
}
