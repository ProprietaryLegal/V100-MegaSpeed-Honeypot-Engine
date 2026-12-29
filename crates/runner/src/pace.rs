// SPDX-License-Identifier: Apache-2.0
//! A card's thread need not look for the end of an order all the time that the card works on it: orders of one size take about equally long. So it sleeps through most
//! of one and looks from shortly before the end on.
use desk::{Chunk, Order};
use std::collections::HashMap;
use std::time::Duration;

/// It looks so long before the end at least, and for a long order from the last twentieth on. A thread wakes 15 to 40 us late, one in a hundred up to 50 (MEASURED,
/// 2026-12-29), and then the desk has to be woken, too.
const NEAR: Duration = Duration::from_micros(400);
const NEARLY: u32 = 20;
/// Of so many orders of a size the time is known.
const KEPT: usize = 8;
/// So many sizes are known at one time. Most of those that a reader has never come again.
const SIZES: usize = 4096;

/// What the time of an order hangs on. `far`: the longest chat's words so far, and each doubling is a size of its own.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Size {
    Probe,
    Guess,
    Write { chats: usize, rows: u32, far: u32 },
    Read { chunks: usize, rows: u32, answers: usize, far: u32 },
    /// What each stage does: the rows of its chunk, and how many parts of how many.
    Part(Vec<Option<(u32, u8, u8, u32)>>),
}

fn far(end: u32) -> u32 {
    end.checked_ilog2().unwrap_or(0)
}

impl From<&Order> for Size {
    fn from(order: &Order) -> Self {
        match order {
            Order::Guess { .. } => Self::Guess,
            Order::Write { rounds, .. } => Self::Write {
                chats: rounds.len(),
                rows: rounds.iter().map(|r| r.rows.0).sum(),
                far: far(rounds.iter().map(|r| r.from.0).max().unwrap_or(0)),
            },
            Order::Read { chunks, .. } => {
                let end = |chunk: &Chunk| match chunk {
                    Chunk::Read(p) => p.from.0 + p.rows.0,
                    Chunk::Write(r) => r.from.0,
                };
                Self::Read {
                    chunks: chunks.len(),
                    rows: chunks.iter().map(|c| c.rows().0).sum(),
                    answers: order.answers().len(),
                    far: far(chunks.iter().map(end).max().unwrap_or(0)),
                }
            }
            Order::Part { work, .. } => {
                Self::Part(work.iter().map(|w| w.as_ref().map(|w| (w.chunk.rows.0, w.end - w.first, w.of, far(w.chunk.from.0 + w.chunk.rows.0)))).collect())
            }
        }
    }
}

/// The last times of each size.
#[derive(Default)]
pub(crate) struct Pace(HashMap<Size, Vec<Duration>>);

impl Pace {
    /// So long after an order of this size has begun its end cannot be near. Zero for a size that nobody knows yet.
    pub(crate) fn quiet(&self, size: &Size) -> Duration {
        let least = self.0.get(size).and_then(|times| times.iter().min()).copied().unwrap_or(Duration::ZERO);
        least.saturating_sub(NEAR.max(least / NEARLY))
    }

    /// `time`: at the end of it the order was not done yet, and it was done when somebody looked next.
    pub(crate) fn took(&mut self, size: Size, time: Duration) {
        if self.0.len() == SIZES && !self.0.contains_key(&size) {
            self.0.clear();
        }
        let times = self.0.entry(size).or_default();
        if times.len() == KEPT {
            times.remove(0);
        }
        times.push(time);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn us(n: u64) -> Duration {
        Duration::from_micros(n)
    }

    fn write(rows: u32) -> Size {
        Size::Write { chats: 1, rows, far: 10 }
    }

    #[test]
    fn the_shortest_of_the_last_eight_counts() {
        let mut pace = Pace::default();
        assert_eq!(pace.quiet(&write(1)), Duration::ZERO, "nothing is known");
        pace.took(write(1), us(4000));
        assert_eq!(pace.quiet(&write(1)), us(3600)); // 400 us before the end
        assert_eq!(pace.quiet(&write(2)), Duration::ZERO, "another size");
        for _ in 0..7 {
            pace.took(write(1), us(5000));
        }
        assert_eq!(pace.quiet(&write(1)), us(3600));
        pace.took(write(1), us(5000)); // the ninth: the first is forgotten
        assert_eq!(pace.quiet(&write(1)), us(4600));
        pace.took(write(3), us(100_000));
        assert_eq!(pace.quiet(&write(3)), us(95_000)); // a twentieth before it
        pace.took(write(4), us(300));
        assert_eq!(pace.quiet(&write(4)), Duration::ZERO, "too short to sleep");
    }

    #[test]
    fn sizes_that_never_come_again_take_no_memory_for_ever() {
        let mut pace = Pace::default();
        for rows in 0..3 * SIZES as u32 {
            pace.took(write(rows), us(1));
        }
        assert!(pace.0.len() <= SIZES);
    }
}
