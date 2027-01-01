// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
use std::ops::Range;

/// The parts of a pack's data that never go to the card: the host keeps them, or nobody asks for them. What does go lies there in the pack's order, without the holes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Away(Vec<Range<u64>>);

impl Away {
    /// In any order. No two of them share a byte.
    pub fn new(mut parts: Vec<Range<u64>>) -> Self {
        parts.retain(|part| !part.is_empty());
        parts.sort_by_key(|part| part.start);
        let mut joined: Vec<Range<u64>> = vec![];
        for part in parts {
            match joined.last_mut() {
                Some(last) if last.end >= part.start => {
                    assert_eq!(last.end, part.start, "a part of the pack stays away twice");
                    last.end = part.end;
                }
                _ => joined.push(part),
            }
        }
        Self(joined)
    }

    pub fn bytes(&self) -> u64 {
        self.before(u64::MAX)
    }

    fn before(&self, at: u64) -> u64 {
        self.0.iter().take_while(|part| part.start < at).map(|part| part.end.min(at) - part.start).sum()
    }

    /// Where on the card this part of the pack lies. Empty: all of it stays away.
    pub fn place(&self, part: &Range<u64>) -> Range<u64> {
        part.start - self.before(part.start)..part.end - self.before(part.end)
    }

    /// What of this part of the pack goes to the card, piece by piece.
    pub fn pieces(&self, part: Range<u64>) -> impl Iterator<Item = Range<u64>> {
        let ends = self.0.iter().map(|away| away.start).chain([u64::MAX]);
        let starts = [0].into_iter().chain(self.0.iter().map(|away| away.end));
        starts.zip(ends).map(move |(start, end)| start.max(part.start)..end.min(part.end)).filter(|piece| !piece.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::Away;

    /// A pack of 40 bytes, each its own number, comes in blocks of any length. The card has all bytes in their order but those that stay away, and an array lies where its bytes do.
    #[test]
    fn what_goes_to_the_card_lies_there_without_holes() {
        let whole: Vec<u8> = (0..40).collect();
        for (parts, stays) in [
            (vec![], (0..40).collect::<Vec<u8>>()),
            (vec![0..7], (7..40).collect()),
            (vec![30..40, 0..3, 5..5, 12..13, 3..4], (4..12).chain(13..30).collect()),
            (vec![9..11, 14..17, 11..12], (0..9).chain(12..14).chain(17..40).collect()),
        ] {
            let away = Away::new(parts.clone());
            assert_eq!(away.bytes() as usize, 40 - stays.len());
            for block in 1..=41 {
                let mut card = vec![255; stays.len()];
                for from in (0..40).step_by(block) {
                    for piece in away.pieces(from..(from + block as u64).min(40)) {
                        let to = away.place(&piece);
                        card[to.start as usize..to.end as usize].copy_from_slice(&whole[piece.start as usize..piece.end as usize]);
                    }
                }
                assert_eq!(card, stays, "{parts:?} in blocks of {block}");
            }
            for start in 0..40 {
                for end in start..=40 {
                    let there: Vec<u8> = stays.iter().copied().filter(|byte| (start..end).contains(byte)).collect();
                    let place = away.place(&(start.into()..end.into()));
                    assert_eq!(stays[place.start as usize..place.end as usize], there, "{parts:?}, {start}..{end}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "twice")]
    fn no_part_stays_away_twice() {
        Away::new(vec![0..5, 4..6]);
    }
}
