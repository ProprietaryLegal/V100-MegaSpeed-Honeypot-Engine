// SPDX-License-Identifier: Apache-2.0
//! One unchained round, as in V-12 engine/writing.py head_of.
//! The layer kernels share its first 64 bytes. Never take a live
//! count from the caller separately from the words it describes.
use model::{Letter, Spot};
use units::{Pos, SlotNo, Word};

#[derive(Debug, Clone, Copy)]
pub struct Round([i32; 16]);

impl Round {
    /// A zero-length round is cancelled. No layer may write a row for it.
    pub fn plain(slot: SlotNo, pos: Pos, words: &[Word]) -> Result<Self, String> {
        if slot.0 >= 8 || words.len() > 8 || u64::from(pos.0) + words.len() as u64 > 425_000 {
            return Err(format!(
                "Inkling round outside the served limits: {slot:?}, {pos:?}, {} rows",
                words.len()
            ));
        }
        let mut head = [0; 16];
        head[1] = i32::from(slot.0);
        head[2] = pos.0 as i32;
        head[3] = words.len() as i32;
        for (to, word) in head[4..12].iter_mut().zip(words) {
            if word.0 >= 200_058 {
                return Err(format!("invalid Inkling word {}", word.0));
            }
            *to = word.0 as i32;
        }
        head[14] = -1; // EndsHere
        Ok(Self(head))
    }

    pub fn write(self, to: Spot, letter: &mut Letter<'_>) {
        letter.numbers(to, self.0);
    }
}
