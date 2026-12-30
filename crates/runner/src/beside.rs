// SPDX-License-Identifier: Apache-2.0
//! The queue on which the experts that a prompt's group misses come, beside the attention of that group.
use super::*;
use card::Event;
use doors::{Launch, experts::BankChoose};

/// What was chosen for a piece travels while the main queue computes the piece's attention, and longer if it has to: the next lot waits
/// behind it in this queue, and the main queue waits before it computes with them.
pub(crate) struct Beside<'id> {
    queue: Queue<'id>,
    chosen: Event<'id>,
    come: Event<'id>,
}

impl<'id> Beside<'id> {
    pub(crate) fn new(card: &Card<'id>) -> Done<Self> {
        Ok(Self { queue: card.queue(1, 0)?, chosen: card.event()?, come: card.event()? })
    }

    /// `graphs::put` for a step of a pass over a prompt.
    pub(crate) fn put(&self, kernels: &Kernels, ground: &Ground<'id>, main: &Queue<'id>, step: &Step) -> Done {
        match step {
            Step::Run(Launch::ExpertsBankBring(_)) => {
                main.set(&self.chosen)?;
                self.queue.after(&self.chosen)?;
                graphs::put(kernels, ground, &self.queue, step)?;
                return self.queue.set(&self.come);
            }
            // The products read all that came. A layer's first choice gives out every place anew.
            Step::Run(Launch::ExpertsBankSweep(_) | Launch::ExpertsBankChoose(BankChoose { piece: 0, .. })) => main.after(&self.come)?,
            _ => (),
        }
        graphs::put(kernels, ground, main, step)
    }
}
