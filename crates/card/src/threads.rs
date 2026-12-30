// SPDX-License-Identifier: Apache-2.0
//! The threads of this program sleep until shortly before something happens and then have to be quick, for a card waits. Four habits of the system stand against that.
//! It wakes a thread up to 0.05 ms late, to wake several together. And it goes by how busy a thread was: the processor on which one wakes that has slept for long runs
//! slowly at first, at half its speed where we measured. MEASURED on a V100, 2026-12-29: between two rounds the card rests for 0.024 ms when its thread has looked for the end all the
//! time, for 0.034 when it has slept, and for 0.026 when it has slept and has asked for this. The third is worse: who needs fresh memory waits for it while another program
//! takes a lot. MEASURED, 2026-12-29, beside programs that took a large part of the memory: 1 MiB, which is 256 pages, came after 0.1 to 7.4 s, for two minutes on end. The
//! other cards wait for a card whose thread is away that long. So the program keeps what it once had. The fourth: where every processor is busy a thread that wakes waits
//! until the turn of another is over, and turns are long. All this changes nothing for other programs, and no setting of the machine.
use std::ffi::{c_int, c_long, c_uint, c_ulong};
use std::io;

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn prctl(option: c_int, ...) -> c_int;
    fn mallopt(what: c_int, value: c_int) -> c_int;
    fn getpriority(which: c_uint, who: c_uint) -> c_int;
}
#[cfg(target_arch = "x86_64")]
const SET_ATTRIBUTES: c_long = 314;
#[cfg(target_arch = "aarch64")]
const SET_ATTRIBUTES: c_long = 274;

/// `sched_attr` of linux/sched/types.h.
#[repr(C)]
#[derive(Default)]
struct Attributes {
    size: u32,
    policy: u32,
    flags: u64,
    nice: i32,
    priority: u32,
    runtime: u64,
    deadline: u64,
    period: u64,
    /// The least and the most speed it is to have, of 1024.
    least: u32,
    most: u32,
}

/// From now on this thread, and every one that it starts, wakes when its time is up.
fn on_time() -> io::Result<()> {
    const PR_SET_TIMERSLACK: c_int = 29;
    // SAFETY: changes one number that the system keeps for the calling thread.
    if unsafe { prctl(PR_SET_TIMERSLACK, 1 as c_ulong) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

/// From now on this thread, and every one that it starts, has a processor at full speed whenever it runs.
fn at_full_speed() -> io::Result<()> {
    const KEEP_POLICY: u64 = 0x08;
    const KEEP_PARAMETERS: u64 = 0x10;
    const LEAST: u64 = 0x20;
    let attributes = Attributes { size: size_of::<Attributes>() as u32, flags: KEEP_POLICY | KEEP_PARAMETERS | LEAST, least: 1024, ..Default::default() };
    // SAFETY: reads as many bytes as `size` says; the number 0 is the calling thread.
    if unsafe { syscall(SET_ATTRIBUTES, 0 as c_ulong, &raw const attributes, 0 as c_ulong) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

/// From now on this thread, and every one that it starts, asks for short turns where it shares a processor. From Linux 6.12 on such a thread, when it wakes, goes before one
/// that does not ask. MEASURED on Linux 7.0, 2026-12-30, with the threads of four cards and a desk played on eight processors beside eight busy programs: a round took 3.3 ms
/// longer than its cards and not 8.5. An older system takes the request and goes on as before (there helps `Turn`).
fn in_short_turns() -> io::Result<()> {
    const KEEP_POLICY: u64 = 0x08;
    const SHORTEST: u64 = 100_000; // ns
    // SAFETY: only asks; 0 and 0 are the calling thread, which exists.
    let nice = unsafe { getpriority(0, 0) };
    let attributes = Attributes { size: size_of::<Attributes>() as u32, flags: KEEP_POLICY, nice, runtime: SHORTEST, ..Default::default() };
    // SAFETY: reads as many bytes as `size` says; the number 0 is the calling thread.
    if unsafe { syscall(SET_ATTRIBUTES, 0 as c_ulong, &raw const attributes, 0 as c_ulong) } == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

/// From now on memory that a thread gives back stays with the program and is there for the next that needs some. By itself the C library returns it to the system as soon as
/// 128 KiB lie free at the end, or twice as much as the largest piece it has taken by itself, and the next order takes it again, page by page.
fn keep_memory() {
    const WHEN_TO_RETURN: c_int = -1; // M_TRIM_THRESHOLD
    const WHAT_TO_MAP: c_int = -3; // M_MMAP_THRESHOLD
    // As much as the library allows for the second, and as much as one of its heaps has for the first.
    const SETTINGS: [(c_int, c_int); 2] = [(WHAT_TO_MAP, 32 << 20), (WHEN_TO_RETURN, 64 << 20)];
    for (what, value) in SETTINGS {
        // SAFETY: changes one number that the library keeps, under its own lock.
        assert_eq!(unsafe { mallopt(what, value) }, 1, "the C library knows its setting {what}");
    }
}

/// All of it, for a program whose other threads do not run yet. Where the system does not have one of the requests, or forbids it, all works, only slower.
pub(crate) fn be_quick() -> io::Result<()> {
    keep_memory();
    on_time().and(at_full_speed()).and(in_short_turns())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the system itself says of a thread: how late it may wake, in ns, the least speed it has asked for, and how long its turns are, in ns.
    fn now() -> (c_int, u32, u64) {
        const PR_GET_TIMERSLACK: c_int = 30;
        const GET_ATTRIBUTES: c_long = SET_ATTRIBUTES + 1;
        let mut attributes = Attributes::default();
        // SAFETY: the first only asks, the second writes at most as many bytes as it is told.
        let (slack, done) = unsafe { (prctl(PR_GET_TIMERSLACK), syscall(GET_ATTRIBUTES, 0 as c_ulong, &raw mut attributes, size_of::<Attributes>() as c_ulong, 0 as c_ulong)) };
        assert_eq!(done, 0, "{}", io::Error::last_os_error());
        (slack, attributes.least, attributes.runtime)
    }

    /// The pages that the system has given this thread so far.
    fn given() -> u64 {
        let text = std::fs::read_to_string("/proc/thread-self/stat").unwrap();
        text[text.rfind(')').unwrap() + 2..].split(' ').nth(7).unwrap().parse().unwrap()
    }

    #[test]
    fn what_a_thread_gives_back_it_finds_again() {
        std::thread::spawn(|| {
            keep_memory();
            let order = || drop((0..8).map(|_| vec![1u8; 1 << 20]).collect::<Vec<_>>());
            order();
            let before = given();
            order();
            // 8 MB are 2,048 pages of 4 KiB. A few come for what the two readings themselves need.
            assert!(given() - before < 64, "{} pages taken anew", given() - before);
        }).join().unwrap();
    }

    #[test]
    fn a_thread_and_all_that_it_starts_are_quick() {
        const NOT_SUPPORTED: i32 = 95;
        std::thread::spawn(|| {
            let (slack, least, by_itself) = now();
            assert_eq!((slack, least), (50_000, 0), "what the system does by itself");
            // Since 6.12 the system says how long the turns of a usual thread are; before it says 0.
            let turns = if by_itself == 0 { 0 } else { 100_000 };
            let least = match be_quick() {
                Ok(()) => 1024,
                Err(why) if why.raw_os_error() == Some(NOT_SUPPORTED) => 0, // a system that was built without it
                Err(why) => panic!("{why}"),
            };
            assert_eq!((now(), std::thread::spawn(now).join().unwrap()), ((1, least, turns), (1, least, turns)));
        }).join().unwrap();
    }
}
