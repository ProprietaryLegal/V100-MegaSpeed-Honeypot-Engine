// SPDX-License-Identifier: Apache-2.0
//! The threads of this program sleep until shortly before something happens and then have to be quick, for a card waits. Two habits of the system stand against that.
//! It wakes a thread up to 0.05 ms late, to wake several together. And it goes by how busy a thread was: the processor on which one wakes that has slept for long runs
//! slowly at first, at half its speed where we measured. MEASURED on a V100, 2026-12-29: between two rounds the card rests for 0.024 ms when its thread has looked for the end all the
//! time, for 0.034 when it has slept, and for 0.026 when it has slept and has asked for this. It changes nothing for other programs, and no setting of the machine.
use std::ffi::{c_int, c_long, c_ulong};
use std::io;

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn prctl(option: c_int, ...) -> c_int;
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

/// Both, for a program whose other threads do not run yet. Where the system does not have it, or forbids it, all works, only slower.
pub(crate) fn be_quick() -> io::Result<()> {
    on_time().and(at_full_speed())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the system itself says of a thread: how late it may wake, in ns, and the least speed it has asked for.
    fn now() -> (c_int, u32) {
        const PR_GET_TIMERSLACK: c_int = 30;
        const GET_ATTRIBUTES: c_long = SET_ATTRIBUTES + 1;
        let mut attributes = Attributes::default();
        // SAFETY: the first only asks, the second writes at most as many bytes as it is told.
        let (slack, done) = unsafe { (prctl(PR_GET_TIMERSLACK), syscall(GET_ATTRIBUTES, 0 as c_ulong, &raw mut attributes, size_of::<Attributes>() as c_ulong, 0 as c_ulong)) };
        assert_eq!(done, 0, "{}", io::Error::last_os_error());
        (slack, attributes.least)
    }

    #[test]
    fn a_thread_and_all_that_it_starts_are_quick() {
        const NOT_SUPPORTED: i32 = 95;
        std::thread::spawn(|| {
            assert_eq!(now(), (50_000, 0), "what the system does by itself");
            let least = match be_quick() {
                Ok(()) => 1024,
                Err(why) if why.raw_os_error() == Some(NOT_SUPPORTED) => 0, // a system that was built without it
                Err(why) => panic!("{why}"),
            };
            assert_eq!((now(), std::thread::spawn(now).join().unwrap()), ((1, least), (1, least)));
        }).join().unwrap();
    }
}
