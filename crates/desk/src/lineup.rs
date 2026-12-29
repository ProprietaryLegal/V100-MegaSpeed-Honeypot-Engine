// SPDX-License-Identifier: Apache-2.0
//! Reads of about one length that came together end together: then their answers overlap, instead of the first one's answer holding up the others' reads.

use crate::chat::*;
use crate::desk::Desk;
use crate::model::{Model, Sizes};
use crate::policy::Stretch;
use ::units::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lineup {
    /// The usual turns.
    None,
    /// Only the readers with the most rows left; nobody comes in.
    LongestFirst,
    /// One that waits comes in now, whoever's turn it is.
    LetIn,
}

/// For fewer words than this an early answer is worth more than a common one.
const LONG_ANSWER: u32 = 64;
const TOGETHER_US: u64 = 1_000_000;
/// So many readers at most are lined up from two full chunks on; more of them only from sixteen.
const FEW: usize = 4;

impl<M: Model> Desk<M> {
    pub(crate) fn lineup(&self) -> Lineup {
        let Sizes { chunk, tail, .. } = self.model.sizes();
        let (running, waiting) = (&self.running, &self.waiting);
        if running.is_empty() || !running.iter().all(Running::reads) {
            return Lineup::None;
        }
        let alone_waits = waiting.iter().any(|w| w.chat.ask.alone);
        let many = running.len() + waiting.len();
        if self.crowd().is_empty() {
            // One that comes when the others are nearly through: first they all begin their ends, then it gets one chunk.
            let nearly = running.iter().filter(|r| self.stretch(r) == Stretch::Head).count() <= 1 && running.iter().all(|r| r.left().0 <= tail.0 + chunk.0);
            if waiting.len() == 1 && (2..=FEW).contains(&running.len()) && self.door_is_open() && nearly && self.alike(&[]) {
                let begun = running.iter().all(|r| self.stretch(r) == Stretch::TailBegun);
                return if begun { Lineup::LetIn } else { Lineup::LongestFirst };
            }
            if (2..=FEW).contains(&many) && !alone_waits && self.alike(waiting) {
                return if waiting.is_empty() { Lineup::LongestFirst } else { Lineup::LetIn };
            }
        }
        if running.len() >= FEW && waiting.is_empty() && self.many_long() { Lineup::LongestFirst } else { Lineup::None }
    }

    /// Two to four reads that came within a second and are about as long; those in `waiting` have not begun.
    fn alike(&self, waiting: &[Waiting<M::Memory>]) -> bool {
        let Sizes { chunk, tail, tail_chunks, .. } = self.model.sizes();
        let chats = || self.running.iter().map(|r| &r.chat).chain(waiting.iter().map(|w| &w.chat));
        let new = || waiting.iter().map(|w| w.chat.ask.question.prompt.len() as u32);
        let (shortest, longest) = ends(self.running.iter().map(|r| r.whole().0).chain(new()));
        let (first, last) = ends(chats().map(|c| c.came.0));
        let (least, most) = ends(self.running.iter().map(|r| r.left().0).chain(new()));
        let least_here = self.running.iter().map(|r| r.left().0).min().expect("nobody reads");
        let long = shortest >= 2 * chunk.0 && !(chats().count() == FEW && shortest >= 16 * chunk.0);
        // Nobody is let in before the last chunk of an end, and beside longer reads there is time for it anyway.
        let worth_letting_in = waiting.is_empty() || shortest < 4 * chunk.0 + tail.0 && least_here * tail_chunks > tail.0;
        chats().all(|c| c.ask.question.most.0 >= LONG_ANSWER)
            && long
            && longest - shortest <= (shortest / 8).min(chunk.0)
            && last - first <= TOGETHER_US
            && worth_letting_in
            && (least > tail.0 || most - least <= 2 * chunk.0)
    }

    /// Four or more long reads of about one length.
    fn many_long(&self) -> bool {
        let chunk = self.model.sizes().chunk.0;
        let (shortest, longest) = ends(self.running.iter().map(|r| r.whole().0));
        let stretches = || self.running.iter().map(|r| self.stretch(r));
        let late_one = self.crowd().is_empty() && stretches().any(|s| s == Stretch::TailBegun) && stretches().any(|s| s == Stretch::Head);
        shortest >= 16 * chunk && longest - shortest <= (shortest / 3).min(8 * chunk) && !late_one
    }

    /// Once more than four long reads ran together, two to four of them are not lined up until all of these have gone.
    pub(crate) fn crowd(&self) -> Vec<ChatNo> {
        let long = 2 * self.model.sizes().chunk.0;
        let grows = self.running.len() > FEW && self.running.iter().all(|r| r.whole().0 >= long);
        if grows { self.running.iter().map(|r| r.chat.no).collect() } else { self.crowd.clone() }
    }
}

fn ends<T: Ord + Copy>(numbers: impl Iterator<Item = T>) -> (T, T) {
    let all: Vec<T> = numbers.collect();
    (*all.iter().min().expect("nobody reads"), *all.iter().max().expect("nobody reads"))
}
