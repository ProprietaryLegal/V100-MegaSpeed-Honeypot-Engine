// SPDX-License-Identifier: Apache-2.0
//! The cards of a board wait for one another in the middle of an order, and with them for each other's threads. The system may hold a thread up: beside programs that took
//! a large part of the memory one got no fresh memory for up to 7.4 s (MEASURED, 2026-12-29). The cards have patience for that (kernels/common/patience.cuh), and the log says that it happened.
use std::sync::Mutex;
use std::time::{Duration, Instant};
use units::LastRow;

/// Nothing that a card's thread does while others may wait for it takes so long by itself.
const LONG: Duration = Duration::from_millis(100);
/// All threads together say so once in this time at most.
const AGAIN: Duration = Duration::from_secs(60);

/// A thread that sleeps wakes 15 to 50 us late (MEASURED, 2026-12-29). So late it wakes only where every processor has something else to do.
const LATE: Duration = Duration::from_millis(1);
/// The log hears of it if of so many sleeps, some seconds of work, one in so many was late,
const SLEEPS: u32 = 10_000;
const ONE_IN: u32 = 50;
/// and once in this time, for it can go on all day.
const AGAIN_LATE: Duration = Duration::from_secs(3600);

/// When a card's thread last came by.
pub(crate) struct Beat {
    last: Instant,
    /// What the thread may have waited for without being held up.
    row: LastRow,
}

impl Beat {
    pub(crate) fn new(row: LastRow) -> Self {
        Self { last: Instant::now(), row }
    }

    /// Nobody waited for this thread until now.
    pub(crate) fn again(&mut self) {
        self.last = Instant::now();
    }

    /// The thread is here. If it had been held up the log hears of it.
    pub(crate) fn here(&mut self, now: Instant) {
        static SAID: Mutex<Said> = Mutex::new(Said { last: None, since: 0 });
        if let Some(away) = self.held(now)
            && let Some(line) = SAID.lock().expect("nobody panics with it").hear(std::thread::current().name().unwrap_or("a card"), away, now)
        {
            eprintln!("honeypot: {line}");
        }
    }

    /// So long the system held the thread up. If rows came from a drive meanwhile, it had waited for those.
    fn held(&mut self, now: Instant) -> Option<Duration> {
        let last = std::mem::replace(&mut self.last, now);
        (now - last >= LONG && self.row.at() <= last).then(|| now - last)
    }
}

/// How often a thread that slept while its card worked woke late.
#[derive(Default)]
pub(crate) struct Sleeps {
    all: u32,
    late: u32,
}

impl Sleeps {
    /// The thread wanted to sleep until `then`, and it is awake.
    pub(crate) fn woke(&mut self, then: Instant) {
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let Some(late) = self.count(then.elapsed()) else { return };
        let mut last = LAST.lock().expect("nobody panics with it");
        if last.is_none_or(|last| last.elapsed() >= AGAIN_LATE) {
            *last = Some(Instant::now());
            let thread = std::thread::current();
            eprintln!(
                "honeypot: the processors are busy with other programs, and the cards wait for their threads: of {SLEEPS} times that {} slept it woke {late} times more than a millisecond late. \
                 A thread that may go first is on time: README.md, \"On a busy machine\"",
                thread.name().unwrap_or("a card's thread")
            );
        }
    }

    /// Behind the last of `SLEEPS`: how many of them ended late, if those are not few.
    fn count(&mut self, late: Duration) -> Option<u32> {
        self.all += 1;
        self.late += u32::from(late >= LATE);
        if self.all < SLEEPS {
            return None;
        }
        let Self { late, .. } = std::mem::take(self);
        (late * ONE_IN >= SLEEPS).then_some(late)
    }
}

struct Said {
    last: Option<Instant>,
    /// So many times it happened since then.
    since: u32,
}

impl Said {
    fn hear(&mut self, thread: &str, away: Duration, now: Instant) -> Option<String> {
        if self.last.is_some_and(|last| now < last + AGAIN) {
            self.since += 1;
            return None;
        }
        self.last = Some(now);
        let more = match std::mem::take(&mut self.since) {
            0 => String::new(),
            n => format!(" It happened {n} more times since the last such line."),
        };
        Some(format!("the thread of {thread} was held up for {} ms in the middle of its work, and went on. The other cards wait for it that long: is there too little free memory, or are all processors busy?{more}", away.as_millis()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_that_was_held_up_is_told_of_once_a_minute() {
        let (mut said, start) = (Said { last: None, since: 0 }, Instant::now());
        let (at, ms) = (|seconds| start + Duration::from_secs(seconds), Duration::from_millis);
        let line = said.hear("card 3", ms(312), start).unwrap();
        assert!(line.starts_with("the thread of card 3 was held up for 312 ms ") && !line.contains("more times"), "{line}");
        assert_eq!(said.hear("card 1", ms(5000), at(1)), None);
        assert_eq!(said.hear("card 3", ms(100), at(59)), None);
        let line = said.hear("card 0", ms(101), at(60)).unwrap();
        assert!(line.starts_with("the thread of card 0 was held up for 101 ms ") && line.ends_with("It happened 2 more times since the last such line."), "{line}");
        let line = said.hear("card 0", ms(101), at(120)).unwrap();
        assert!(!line.contains("more times"), "{line}");
    }

    #[test]
    fn threads_that_often_wake_late_are_told_of() {
        let (us, mut sleeps) = (Duration::from_micros, Sleeps::default());
        // one in fifty of ten thousand is two hundred
        let mut ten_thousand = |late: u32| (0..10_000).filter_map(|k| sleeps.count(if k < late { us(1000) } else { us(999) })).collect::<Vec<_>>();
        assert_eq!(ten_thousand(199), [], "few");
        assert_eq!(ten_thousand(200), [200]);
        assert_eq!(ten_thousand(0), [], "and it counts anew");
        assert_eq!(ten_thousand(10_000), [10_000]);
    }

    /// The clock starts again with every visit.
    #[test]
    fn only_the_time_since_the_last_visit_counts() {
        let mut beat = Beat::new(LastRow::default());
        let start = beat.last;
        for n in 1..=20 {
            assert_eq!(beat.held(start + Duration::from_millis(99 * n)), None);
        }
        assert_eq!(beat.held(start + Duration::from_millis(2080)), Some(LONG));
    }

    /// Eight cards with their tables on a drive, 2026-12-30: a card's thread waited 3006 ms for its rows, and the log asked for free memory and processors.
    #[test]
    fn a_thread_that_waited_for_a_drive_was_not_held_up() {
        let (row, ms) = (LastRow::default(), Duration::from_millis);
        let mut beat = Beat::new(row.clone());
        let start = beat.last;
        while start.elapsed().is_zero() {}
        row.came();
        assert_eq!(beat.held(start + ms(3006)), None);
        assert_eq!(beat.held(start + ms(3306)), Some(ms(300)), "no row came in this time");
    }
}
