// SPDX-License-Identifier: Apache-2.0
//! A card's thread need not look for the end of an order all the time that the card works on it: orders of one size take about equally long. So it sleeps through most
//! of one and looks from shortly before the end on.
use desk::{Chunk, Order};
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

/// It looks so long before the end at least, and for a long order from the last hundredth on. A thread wakes 15 to 40 us late, one in a hundred up to 50 (MEASURED,
/// 2026-12-29), and then the desk has to be woken, too. MEASURED with Muse on four V100s, 2026-12-30, every 1.5 s another setting: from 0.4 ms and a twentieth before the end
/// on the cards rested no less between two rounds (32, 46 and 75 us with 1, 4 and 16 chats), and the threads ran 1.5 to 1.8 times as long.
const NEAR: Duration = Duration::from_micros(150);
const NEARLY: u32 = 100;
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
    /// A part of a picture with so many rows.
    See(usize),
    /// What each stage does: the rows of its chunk, and how many parts of how many.
    Part(Vec<Option<(u32, u8, u8, u32)>>),
}

impl Size {
    /// A round takes some milliseconds, whatever is in it. A pass can take seconds.
    pub(crate) fn may_be_long(&self) -> bool {
        matches!(self, Self::Read { .. } | Self::Part(_))
    }
}

fn far(end: u32) -> u32 {
    end.checked_ilog2().unwrap_or(0)
}

impl From<&Order> for Size {
    fn from(order: &Order) -> Self {
        match order {
            Order::Guess { .. } => Self::Guess,
            Order::See { picture, .. } => Self::See(picture.picture.cells()),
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
pub(crate) struct Pace {
    known: HashMap<Size, Vec<Duration>>,
    /// Passes that read, by how far they reach and their rows: the shortest time of each. The end of a prompt has as many rows as it has, and such a pass seldom comes twice.
    reads: BTreeMap<(u32, u32), Duration>,
}

impl Pace {
    /// So long after an order of this size has begun its end cannot be near. Zero for a size of which nobody knows anything yet.
    pub(crate) fn quiet(&self, size: &Size) -> Duration {
        let least = self.known.get(size).and_then(|times| times.iter().min().copied()).or_else(|| self.at_least(size)).unwrap_or(Duration::ZERO);
        least.saturating_sub(NEAR.max(least / NEARLY))
    }

    /// The more rows a pass has the less time each of them takes, and the further it reaches the more. So a pass takes at least its share of one with more rows that reached
    /// no further.
    fn at_least(&self, size: &Size) -> Option<Duration> {
        let &Size::Read { rows, far, .. } = size else { return None };
        (0..=far).filter_map(|far| self.reads.range((far, rows)..(far + 1, 0)).next()).map(|(&(_, more), &time)| time * rows / more).min()
    }

    /// `time`: at the end of it the order was not done yet, and it was done when somebody looked next.
    pub(crate) fn took(&mut self, size: Size, time: Duration) {
        if self.known.len() == SIZES && !self.known.contains_key(&size) {
            self.known.clear();
            self.reads.clear();
        }
        if let Size::Read { rows, far, .. } = size {
            self.reads.entry((far, rows)).and_modify(|least| *least = time.min(*least)).or_insert(time);
        }
        let times = self.known.entry(size).or_default();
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
        assert_eq!(pace.quiet(&write(1)), us(3850)); // 150 us before the end
        assert_eq!(pace.quiet(&write(2)), Duration::ZERO, "another size");
        for _ in 0..7 {
            pace.took(write(1), us(5000));
        }
        assert_eq!(pace.quiet(&write(1)), us(3850));
        pace.took(write(1), us(5000)); // the ninth: the first is forgotten
        assert_eq!(pace.quiet(&write(1)), us(4850));
        pace.took(write(3), us(100_000));
        assert_eq!(pace.quiet(&write(3)), us(99_000)); // a hundredth before it
        pace.took(write(4), us(150));
        assert_eq!(pace.quiet(&write(4)), Duration::ZERO, "too short to sleep");
    }

    /// Muse on four V100s, 2026-12-29: rows, and milliseconds behind 1,000 and behind 12,000 words.
    const PASSES: [(u32, f64, f64); 8] =
        [(8, 8.1, 8.4), (64, 24.0, 25.4), (256, 73.5, 77.0), (512, 128.5, 134.8), (1024, 224.8, 235.4), (2048, 437.6, 458.6), (4096, 853.0, 892.0), (8192, 1683.0, 1762.0)];

    fn read(rows: u32, behind: u32) -> Size {
        Size::Read { chunks: 1, rows, answers: 0, far: far(behind + rows) }
    }

    #[test]
    fn a_pass_nobody_has_seen_is_slept_through_by_what_a_longer_one_took() {
        let ms = |ms: f64| Duration::from_secs_f64(ms / 1000.);
        let mut pace = Pace::default();
        assert_eq!(pace.quiet(&read(512, 1000)), Duration::ZERO, "nothing is known");
        pace.took(read(8192, 1000), ms(1683.));
        // it reaches less far than the one that is known, so it may take less
        assert_eq!(pace.quiet(&read(1024, 1000)), Duration::ZERO);
        for (rows, _, took) in PASSES {
            let quiet = pace.quiet(&read(rows, 12_000));
            assert!(quiet <= ms(took), "{rows} rows are through after {took} ms, and the thread sleeps for {quiet:?}");
            assert!(rows < 512 || quiet >= ms(took).mul_f64(0.7), "{rows} rows take {took} ms, and the thread looks from {quiet:?} on");
        }
        // and by the nearest of those that are longer
        for (rows, took, _) in PASSES { pace.took(read(rows, 1000), ms(took)) }
        for (rows, near, wide) in [(400, 101., 0.75), (900, 200., 0.85), (1500, 325., 0.85)] {
            let quiet = pace.quiet(&read(rows, 1000)); // `near`: on the line between its two neighbours
            assert!(quiet <= ms(near) && quiet >= ms(near).mul_f64(wide), "{rows} rows take about {near} ms, and the thread looks from {quiet:?} on");
        }
        // a round is another thing
        assert_eq!(pace.quiet(&write(8)), Duration::ZERO);
    }

    #[test]
    fn sizes_that_never_come_again_take_no_memory_for_ever() {
        let mut pace = Pace::default();
        for rows in 0..3 * SIZES as u32 {
            pace.took(write(rows), us(1));
        }
        assert!(pace.known.len() <= SIZES);
    }
}
