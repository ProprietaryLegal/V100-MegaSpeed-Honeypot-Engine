// SPDX-License-Identifier: Apache-2.0
//! The angles that turn a row's queries and keys by its place in the chat (RoPE). They travel with the letter, 4 bytes for each value of a head, so that no
//! card holds a table for every place a chat could reach.

use doors::Spot;
use units::Pos;

/// Values of a head that are turned: so many cosines and so many sines a row, half of a head each.
pub const HEAD: usize = 128;
const ROW: usize = HEAD * 4;

/// All angles up to a chat's longest, as the bytes the card reads: for each place cosines, then sines, in FP32.
pub struct Angles(Vec<u8>, usize);

impl Angles {
    /// Worked out in FP64 and rounded once, as Muse's published code means it for any length: `place * theta^(-2i/128)`.
    pub fn new(theta: f64, longest: Pos) -> Self {
        Self::with_width(theta, longest, HEAD)
    }

    pub fn with_width(theta: f64, longest: Pos, width: usize) -> Self {
        assert!(width != 0 && width.is_multiple_of(2));
        let stride = 4 * width;
        let turns = (0..width / 2).map(|i| 1.0 / theta.powf(2.0 * i as f64 / width as f64)).collect::<Vec<_>>();
        let turns = &turns;
        let mut all = vec![0; longest.0 as usize * stride];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let share = (longest.0 as usize).div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (k, rows) in all.chunks_mut(share * stride).enumerate() {
                scope.spawn(move || {
                    for (place, row) in rows.chunks_exact_mut(stride).enumerate() {
                        let (cosines, sines) = row.as_chunks_mut::<4>().0.split_at_mut(width / 2);
                        for ((turn, cosine), sine) in turns.iter().zip(cosines).zip(sines) {
                            let (s, c) = ((k * share + place) as f64 * turn).sin_cos();
                            *cosine = (c as f32).to_le_bytes();
                            *sine = (s as f32).to_le_bytes();
                        }
                    }
                });
            }
        });
        Angles(all, stride)
    }

    /// So many bytes the angles of `rows` rows have.
    pub const fn bytes(rows: u64) -> u64 {
        rows * ROW as u64
    }

    pub fn row(&self, place: Pos) -> &[u8] {
        &self.0[place.0 as usize * self.1..][..self.1]
    }

    /// Writes the angles of these places behind each other into a letter.
    pub fn put(&self, letter: &mut model::Letter, to: Spot, places: impl Iterator<Item = Pos>) {
        let mut rows = letter.put(to).chunks_exact_mut(self.1);
        for place in places {
            rows.next().expect("more rows than the letter has room for").copy_from_slice(self.row(place));
        }
        rows.for_each(|row| row.fill(0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angles_are_those_of_the_formula() {
        let angles = Angles::new(500_000.0, Pos(70_000));
        let at = |place: u32, value: usize| f32::from_le_bytes(angles.row(Pos(place))[value * 4..][..4].try_into().unwrap());
        // cos and sin of place * 500000^(-2i/128), worked out with 60 digits outside of this program
        let known: [(u32, usize, f64, f64); 4] = [
            (0, 63, 1.0, 0.0),
            (1, 0, 0.540_302_305_868_139_717_40, 0.841_470_984_807_896_506_65),
            (69_999, 1, -0.792_131_720_219_091_310_77, 0.610_350_176_392_817_344_02),
            (69_999, 63, 0.985_268_827_653_230_345_30, 0.171_012_681_561_424_205_48),
        ];
        for (place, i, cosine, sine) in known {
            assert_eq!((at(place, i), at(place, 64 + i)), (cosine as f32, sine as f32), "place {place}, turn {i}");
        }
    }
}
