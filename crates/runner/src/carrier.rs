// SPDX-License-Identifier: Apache-2.0
//! What a part has brought from the host beside its rounds (`Part::carry`), on a queue that neither waits for a round nor makes one wait.
use super::*;
use model::Carry;

/// So many copies are in line at once: one that runs, and the next ones there before this thread has looked again.
const LINE: u64 = 3;
/// While there is more a thread that sleeps looks this often. The driver gets a piece of 256 KiB through in 40 us while four cards share one link to the host.
pub(crate) const NAP: Duration = Duration::from_micros(30);

pub(super) struct Carrier<'id> {
    queue: Option<Queue<'id>>,
    given: u64,
}

impl<'id> Carrier<'id> {
    pub(super) const fn new() -> Self {
        Self { queue: None, given: 0 }
    }

    /// Records `event` on the carrier queue if any copy is still on its way; returns whether it was recorded.
    pub(super) fn record(&self, event: &card::Event<'id>) -> Done<bool> {
        let Some(queue) = &self.queue else { return Ok(false) };
        if queue.passed() >= self.given {
            return Ok(false);
        }
        queue.set(event)?;
        Ok(true)
    }

    /// Waits for every copy on the carrier queue (on clean server stop).
    pub(super) fn finish(&self, limit: Duration) -> Done {
        self.queue.as_ref().map_or(Ok(()), |queue| queue.finish(limit))
    }

    /// Puts in line what the part has. Whether there is more, or something on its way. `between`: see `Part::carry`.
    pub(super) fn go(
        &mut self,
        card: &Card<'id>,
        ground: &Ground<'id>,
        part: &mut impl Part,
        between: bool,
        mut before_copy: impl FnMut(&Queue<'id>, Spot) -> Done,
    ) -> Done<bool> {
        loop {
            // Each copy has a tick.
            let on_the_way = self.queue.as_ref().map_or(0, |queue| self.given - queue.passed());
            if on_the_way >= LINE {
                return Ok(true);
            }
            match part.carry(self.given - on_the_way, between).map_err(Fault::refused)? {
                Carry::Nothing => return Ok(on_the_way > 0),
                Carry::Later => return Ok(true),
                Carry::Copy { to, from } => {
                    if self.queue.is_none() {
                        self.queue = Some(card.queue(1, 0)?);
                    }
                    let queue = self.queue.as_ref().expect("made just now");
                    before_copy(queue, to)?;
                    queue.copy(ground.place(to)?, ground.place(from)?)?;
                    queue.tick()?;
                    self.given += 1;
                }
            }
        }
    }
}
