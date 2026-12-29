// SPDX-License-Identifier: Apache-2.0
//! Draft policy and the card's answer. Target draws decide both the accepted path and the new root.

#[path = "draft_memory.rs"]
mod memory;
#[path = "draft_round.rs"]
mod round;

use desk::{Chance, Drafts};
pub(crate) use memory::{DraftMemory, DraftWeights, Work};
use model::{Wishes, numbers};
pub(crate) use round::{BLOCKS, finish, matrices, pieces, tap, unseen};
use units::{Rows, Word};

pub(crate) const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
const H: i32 = 6656;
const Q: i32 = 4096;
const MLP: i32 = 19968;
const WORDS: i32 = 202048;
const PADDED: i32 = 202240;

/// What the chance of a guess is made of, in logs: see kernels/draft/search.cuh.
pub(crate) struct Odds {
    pub sharp: f32,
    pub luck: f32,
    pub tail: f32,
    pub miss: f32,
    pub warm: f32,
    pub deeper: f32,
}

/// Fitted to the guesses of 4,197 trees and what the model wrote there, half of them at temperature 1 and half with the best words, in the four tasks of the bench.
/// MEASURED on V100s, 2026-12-28, with numbers fitted to one half of the chats and tried on the other: at temperature 1 seven guesses bring 2.37 words a round
/// and greedy decoding gives 2.41 words per round.
pub(crate) const ODDS: Odds = Odds { sharp: 0.643, luck: 0.442, tail: 1.387, miss: 4.585, warm: 0.578, deeper: 0.496 };

pub(crate) struct Policy {
    pub limits: Vec<Rows>,
    chain: bool,
}

/// A check with no new proposal is possible when the number of writers has grown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Proposal {
    #[default]
    None,
    Check {
        chats: i32,
    },
    Chain {
        chats: i32,
        steps: i32,
    },
    Tree {
        chats: i32,
        steps: i32,
    },
}

impl Policy {
    pub fn new(cards: usize, chats: u8, wishes: &Wishes) -> Self {
        let limit = wishes.drafts.unwrap_or(Rows(7));
        let limits = crate::times::of(cards).guesses.into_iter().chain(std::iter::repeat(0)).take(chats.into()).map(|n| Rows(n.min(limit.0))).collect();
        Self { limits, chain: wishes.chain }
    }

    pub fn proposal(&self, count: usize) -> Proposal {
        if count == 0 {
            return Proposal::None;
        }
        let steps = self.limits[count - 1].0 as i32;
        let chats = count as i32;
        match (steps, self.chain) {
            (0, _) => Proposal::Check { chats },
            (_, false) => Proposal::Tree { chats, steps },
            (_, true) => Proposal::Chain { chats, steps },
        }
    }
}

impl Proposal {
    pub fn chats(self) -> i32 {
        match self {
            Self::None => 0,
            Self::Check { chats } | Self::Tree { chats, .. } | Self::Chain { chats, .. } => chats,
        }
    }

    pub fn steps(self) -> i32 {
        match self {
            Self::None | Self::Check { .. } => 0,
            Self::Tree { steps, .. } | Self::Chain { steps, .. } => steps,
        }
    }

    /// A row's index in the reply is its index among chats that asked, independent of slot and number of target draws.
    pub(crate) fn read(self, answer: &[u8], index: usize, anchor: Word) -> Result<Drafts, String> {
        let steps = self.steps() as usize;
        if steps == 0 {
            return Ok(Drafts::default());
        }
        let size = 4 * (2 + 3 * steps);
        let at = Work::BEST as usize + size * index;
        let reply: Vec<i32> = numbers(answer.get(at..at + size).ok_or_else(|| format!("short draft answer for chat {index}"))?).collect();
        let (count, root) = (reply[0], reply[1]);
        if root != anchor.0 as i32 || count != self.steps() {
            return Err(format!("{count} drafts behind {root}, {steps} were asked for behind {anchor:?}"));
        }
        let mut drafts = Drafts::default();
        for i in 0..steps {
            let (id, parent, chance) = (reply[2 + i], reply[2 + steps + i], f32::from_bits(reply[2 + 2 * steps + i] as u32));
            if !(0..WORDS).contains(&id)
                || !(0..=i as i32).contains(&parent)
                || (matches!(self, Self::Chain { .. }) && parent != i as i32)
                || drafts.words.iter().zip(&drafts.parents).any(|(&w, &p)| w == Word(id as u32) && p == parent as u8)
            {
                return Err(format!("invalid draft {}: word {id} behind row {parent}", i + 1));
            }
            let chance = Chance::of(chance).filter(|c| drafts.chances.last().is_none_or(|last| c <= last)).ok_or_else(|| format!("draft {} has the chance {chance}", i + 1))?;
            drafts.words.push(Word(id as u32));
            drafts.parents.push(parent as u8);
            drafts.chances.push(chance);
        }
        if drafts.parents.iter().enumerate().all(|(i, &p)| usize::from(p) == i) {
            drafts.parents.clear();
        }
        Ok(drafts)
    }
}
