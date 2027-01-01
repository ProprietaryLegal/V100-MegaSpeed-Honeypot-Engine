// SPDX-License-Identifier: Apache-2.0
//! A machine with two processors, or one that is cut in two, has several memories. The system then takes pages away from a program for a moment, again and again, to see
//! which processor asks for them, and moves them there (`kernel.numa_balancing`). The thread that needs such a page for its letter waits, and the card with it. MEASURED,
//! 2026-12-29, Qwen4 on such a machine: the time of a round outside the card 0.26 -> 0.14 ms with one chat and 0.82 -> 0.33 with four, 330,939 -> 18,267
//! interruptions. The system leaves a program alone that has a rule of its own for its memory. Ours says what the system does anyway: any memory, the nearest first.
use std::{ffi::{c_int, c_long, c_ulong}, io, ptr};

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
}
#[cfg(target_arch = "x86_64")]
const SET_RULE: c_long = 238;
#[cfg(target_arch = "x86_64")]
const GET_RULE: c_long = 239;
#[cfg(target_arch = "aarch64")]
const SET_RULE: c_long = 237;
#[cfg(target_arch = "aarch64")]
const GET_RULE: c_long = 236;
/// MPOL_DEFAULT and MPOL_BIND of linux/mempolicy.h.
const NONE: c_int = 0;
const ONE_OF: c_int = 2;
const BITS: usize = c_ulong::BITS as usize;

/// "0-1,3" as the system writes a list of nodes: a bit for each.
fn mask(list: &str) -> Option<Vec<c_ulong>> {
    let mut mask = vec![0; 16];
    for part in list.trim().split(',') {
        let (from, to) = part.split_once('-').unwrap_or((part, part));
        let nodes = from.parse::<usize>().ok()?..=to.parse().ok()?;
        if nodes.is_empty() { return None; }
        for node in nodes {
            *mask.get_mut(node / BITS)? |= 1 << (node % BITS);
        }
    }
    Some(mask)
}

fn rule() -> io::Result<c_int> {
    let mut rule = NONE;
    // SAFETY: writes one number; no list of nodes is asked for.
    match unsafe { syscall(GET_RULE, &raw mut rule, ptr::null_mut::<c_ulong>(), 0 as c_ulong, ptr::null::<u8>(), 0 as c_ulong) } {
        0 => Ok(rule),
        _ => Err(io::Error::last_os_error()),
    }
}

fn any_of(mask: &[c_ulong]) -> io::Result<()> {
    // SAFETY: reads as many bits as the list has; the system counts one more than it reads.
    match unsafe { syscall(SET_RULE, ONE_OF, mask.as_ptr(), (mask.len() * BITS + 1) as c_ulong) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

/// For this thread, for all that it starts, and for the program that takes its place. A rule that somebody has set before (numactl) stays.
pub(crate) fn leave_memory_alone() -> io::Result<()> {
    let nodes = match std::fs::read_to_string("/sys/devices/system/node/has_memory") {
        Err(why) if why.kind() == io::ErrorKind::NotFound => return Ok(()), // a system that knows of one memory only
        nodes => nodes?,
    };
    let mask = mask(&nodes).ok_or_else(|| io::Error::other(format!("a list of memories that says {nodes:?}")))?;
    if mask.iter().map(|bits| bits.count_ones()).sum::<u32>() < 2 || rule()? != NONE {
        return Ok(());
    }
    any_of(&mask)
}

/// A rule as the system tells it, to be set again.
struct Rule {
    how: c_int,
    nodes: [c_ulong; 16],
}

impl Rule {
    const COUNT: c_ulong = (16 * BITS + 1) as c_ulong;

    fn now() -> io::Result<Self> {
        let mut rule = Self { how: NONE, nodes: [0; 16] };
        // SAFETY: writes one number and as many bits as the list has; the system counts one more than it writes.
        match unsafe { syscall(GET_RULE, &raw mut rule.how, rule.nodes.as_mut_ptr(), Self::COUNT, ptr::null::<u8>(), 0 as c_ulong) } {
            0 => Ok(rule),
            _ => Err(io::Error::last_os_error()),
        }
    }

    fn set(&self) -> io::Result<()> {
        // SAFETY: reads as many bits as the list has.
        match unsafe { syscall(SET_RULE, self.how, self.nodes.as_ptr(), Self::COUNT) } {
            0 => Ok(()),
            _ => Err(io::Error::last_os_error()),
        }
    }
}

/// The pages this thread is given while it does this lie in that one of the host's memories, also those that a driver takes for it. Then its old rule holds again.
pub(crate) fn within<T>(node: u32, work: impl FnOnce() -> T) -> io::Result<T> {
    let before = Rule::now()?;
    let mut there = Rule { how: ONE_OF, nodes: [0; 16] };
    *there.nodes.get_mut(node as usize / BITS).ok_or_else(|| io::Error::other(format!("a memory with the number {node}")))? = 1 << (node as usize % BITS);
    there.set()?;
    let done = work();
    before.set()?;
    Ok(done)
}

/// The system's account of a program's memory has the rules of all its parts: tests that read it, or give a part a rule, go one after the other.
#[cfg(test)]
pub(crate) static ACCOUNT: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_of_nodes_is_read_as_the_system_writes_it() {
        let first = |list| mask(list).map(|m| (m[0], m[1..].iter().all(|&rest| rest == 0)));
        assert_eq!([first("0\n"), first("0-1\n"), first("0,2-3\n"), first("63")], [Some((1, true)), Some((3, true)), Some((13, true)), Some((1 << 63, true))]);
        assert_eq!(mask("0-1,65").map(|m| (m[0], m[1])), Some((3, 2)));
        assert!(mask("").is_none() && mask("0-x").is_none() && mask("9999").is_none());
        assert!(mask("0,3-1").is_none());
    }

    #[test]
    fn startup_binds_only_if_several_memories_are_present() {
        std::thread::spawn(|| {
            let nodes = std::fs::read_to_string("/sys/devices/system/node/has_memory").unwrap();
            let many = nodes.contains([',', '-']);
            let before = rule().unwrap();
            leave_memory_alone().unwrap();
            let expected = if many && before == NONE { ONE_OF } else { before };
            assert_eq!(rule().unwrap(), expected);
            leave_memory_alone().unwrap();
            assert_eq!(std::thread::spawn(rule).join().unwrap().unwrap(), expected);
        }).join().unwrap();
    }

    /// The system says itself where the pages lie, and which rule holds before and behind.
    #[test]
    fn pages_taken_within_a_memory_lie_there() {
        let _alone = ACCOUNT.lock().unwrap();
        let has = std::fs::read_to_string("/sys/devices/system/node/has_memory").unwrap();
        let last = has.trim().rsplit([',', '-']).next().unwrap().parse().unwrap();
        std::thread::spawn(move || {
            for before in [vec![], mask("0").unwrap()] {
                if !before.is_empty() { any_of(&before).unwrap(); }
                for node in [0, last] {
                    // One page over the size from which the system gives a block a range of its own.
                    let block = within(node, || vec![1u8; 32 << 20]).unwrap();
                    let maps = std::fs::read_to_string("/proc/thread-self/numa_maps").unwrap();
                    let at = block.as_ptr() as usize & !4095;
                    let line = maps.lines().find(|line| line.starts_with(&format!("{at:x} "))).expect("a range of its own");
                    let there = |node: u32| line.split(' ').find_map(|word| word.strip_prefix(&format!("N{node}="))).map_or(0, |pages| pages.parse::<usize>().unwrap());
                    assert!(there(node) >= 8192 && (0..=last).filter(|other| *other != node).all(|other| there(other) == 0), "{line}");
                    let now = Rule::now().unwrap();
                    assert_eq!((now.how, now.nodes[0]), if before.is_empty() { (NONE, 0) } else { (ONE_OF, 1) });
                }
            }
            assert!(within(1024, || ()).is_err());
        }).join().unwrap();
    }

    /// The system's own account of this program's memory says which rule holds, in the thread that has it and in one that it starts.
    #[test]
    fn the_rule_goes_over_to_every_thread() {
        let _alone = ACCOUNT.lock().unwrap();
        let rules = || {
            let maps = std::fs::read_to_string("/proc/thread-self/numa_maps").unwrap();
            let bound = maps.lines().filter(|l| l.split(' ').nth(1).is_some_and(|rule| rule.starts_with("bind:0"))).count();
            (bound, maps.lines().count())
        };
        std::thread::spawn(move || {
            assert_eq!((rule().unwrap(), rules().0), (NONE, 0));
            any_of(&mask("0").unwrap()).unwrap();
            let there = std::thread::spawn(move || (rule().unwrap(), rules())).join().unwrap();
            for (now, (bound, all)) in [(rule().unwrap(), rules()), there] {
                assert!(now == ONE_OF && bound * 10 > all * 9, "{bound} of {all}");
            }
        }).join().unwrap();
    }
}
