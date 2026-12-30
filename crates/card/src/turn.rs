// SPDX-License-Identifier: Apache-2.0
//! Whether a thread goes before those of other programs.
use std::ffi::c_int;
use std::io;
use std::time::{Duration, Instant};

unsafe extern "C" {
    fn sched_setscheduler(thread: c_int, policy: c_int, priority: *const c_int) -> c_int;
}

/// A wake-up is late from here on. On a machine with a free processor it takes 15 to 50 us (MEASURED, 2026-12-29).
const LATE: Duration = Duration::from_millis(1);
/// Of so many wake-ups one after the other
const WAKES: u32 = 128;
/// so many late ones say that every processor has something else to do.
const OFTEN: u32 = 8;
/// Then the thread goes first for so long. After that two late ones are enough.
const FIRST: Duration = Duration::from_secs(60);
const AGAIN: u32 = OFTEN - 2;

/// A thread that the cards wait for, among the threads of all programs. Where every processor is busy a thread that wakes waits for its turn, up to 3 ms each time, and in a
/// round of the cards five threads wait one after the other: four chats wrote 506 to 695 words a second beside busy programs instead of 1,140 (MEASURED, four V100s,
/// 2026-12-30, Linux 6.8). So a thread that often wakes late goes before all usual ones for a while, if the system gives leave (README.md, "On a busy machine"). Not always:
/// such a thread stays on its processor even if another would be faster, and on a half busy machine the cards then wrote 0.5 to 1 % less.
#[derive(Default)]
pub struct Turn {
    way: Way,
    /// It looks for something, and nobody knows how long. Others go meanwhile.
    long: bool,
    /// What the system was told last.
    first: bool,
    refused: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    Usual { wakes: u32, late: u32 },
    First { until: Instant },
}

impl Default for Way {
    fn default() -> Self {
        Self::Usual { wakes: 0, late: 0 }
    }
}

impl Way {
    /// Behind a wake-up that came so late.
    fn after(self, late: Duration, now: Instant) -> Self {
        match self {
            Self::First { until } if now < until => self,
            Self::First { .. } => Self::Usual { wakes: 0, late: AGAIN },
            Self::Usual { wakes, late: so_far } => {
                let (wakes, so_far) = (wakes + 1, so_far + u32::from(late >= LATE));
                if so_far == OFTEN {
                    Self::First { until: now + FIRST }
                } else if wakes == WAKES {
                    Self::default()
                } else {
                    Self::Usual { wakes, late: so_far }
                }
            }
        }
    }
}

impl Turn {
    /// This thread was to wake at `then`, and it is awake.
    pub fn woke(&mut self, then: Instant) {
        let now = Instant::now();
        self.way = self.way.after(now.saturating_duration_since(then), now);
        self.go();
    }

    /// Whether this thread looks for something now that may take long.
    pub fn looks_long(&mut self, long: bool) {
        if self.long != long {
            self.long = long;
            self.go();
        }
    }

    /// Whether the system has said no.
    pub fn refused(&self) -> bool {
        self.refused
    }

    fn go(&mut self) {
        let first = matches!(self.way, Way::First { .. }) && !self.long && !self.refused;
        if self.first != first {
            self.refused = go(first).is_err();
            self.first = first && !self.refused;
        }
    }
}

fn go(first: bool) -> io::Result<()> {
    const USUAL: c_int = 0; // SCHED_OTHER
    const FIRST: c_int = 2; // SCHED_RR
    const NOT_WHAT_IT_STARTS: c_int = 0x4000_0000; // SCHED_RESET_ON_FORK
    let (policy, priority) = if first { (FIRST | NOT_WHAT_IT_STARTS, 1) } else { (USUAL | NOT_WHAT_IT_STARTS, 0) };
    // SAFETY: reads one number; 0 is the calling thread.
    if unsafe { sched_setscheduler(0, policy, &raw const priority) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the system says of a thread: its policy and its priority in it.
    fn turn() -> (String, String) {
        let text = std::fs::read_to_string("/proc/thread-self/stat").unwrap();
        let fields: Vec<_> = text[text.rfind(')').unwrap() + 2..].split(' ').collect();
        (fields[38].into(), fields[37].into())
    }

    #[test]
    fn a_thread_that_often_wakes_late_goes_first_for_a_minute() {
        let (ms, start) = (Duration::from_millis, Instant::now());
        let play = |late: &[u64]| late.iter().fold(Way::default(), |way, &late| way.after(ms(late), start));
        let few: Vec<u64> = (0..1280).map(|k| u64::from(k % 128 < 7)).collect();
        assert_eq!(play(&few), Way::default(), "seven of each 128");
        assert_eq!(play(&[0, 1, 5, 0]), Way::Usual { wakes: 4, late: 2 });
        let first = play(&[0, 1, 5, 0, 1, 1, 1, 1, 1, 0, 1]);
        assert_eq!(first, Way::First { until: start + ms(60_000) });
        assert_eq!(first.after(ms(0), start + ms(59_999)), first);
        // then it is looked at anew, and two late ones are enough
        let end = start + ms(60_000);
        let anew = first.after(ms(9), end);
        assert_eq!(anew.after(ms(1), end).after(ms(0), end).after(ms(1), end), Way::First { until: end + ms(60_000) });
        assert_eq!((0..128).fold(anew, |way, k| way.after(ms(u64::from(k == 5)), end)), Way::default());
    }

    #[test]
    fn it_goes_first_where_the_system_allows_it_and_only_there() {
        std::thread::spawn(|| {
            let text = |path| std::fs::read_to_string(path).unwrap();
            let limit = text("/proc/self/limits").lines().find_map(|l| l.strip_prefix("Max realtime priority")?.split_whitespace().next().map(str::to_owned)).unwrap();
            let rights = text("/proc/self/status").lines().find_map(|l| u64::from_str_radix(l.strip_prefix("CapEff:")?.trim(), 16).ok()).unwrap();
            let allowed = limit != "0" || rights >> 23 & 1 == 1; // CAP_SYS_NICE
            let (usual, first) = (("0".to_string(), "0".to_string()), ("2".to_string(), "1".to_string()));
            let mut it = Turn::default();
            let late = Instant::now() - Duration::from_millis(1);
            (0..7).for_each(|_| it.woke(late));
            assert_eq!((turn(), it.refused()), (usual.clone(), false), "seven times");
            it.woke(late);
            let first = if allowed { first } else { usual.clone() };
            assert_eq!((turn(), it.refused()), (first.clone(), !allowed));
            assert_eq!(std::thread::spawn(turn).join().unwrap(), usual, "not what it starts");
            it.looks_long(true);
            assert_eq!(turn(), usual);
            it.looks_long(false);
            assert_eq!(turn(), first);
        }).join().unwrap();
    }
}
