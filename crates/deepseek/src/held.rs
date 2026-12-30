// SPDX-License-Identifier: Apache-2.0
//! A file whose bytes stay in the machine's memory.
//!
//! The system's own copy of the file is locked, not a second one of ours: 203 GB of ordinary memory were pushed to the swap file, and where a machine has two
//! memory nodes the kernel takes ordinary pages out of the map again and again to see who asks for them. MEASURED, 2026-12-29, 203 GB on such a host: a round's 288 rows
//! then took 2.2 ms in the middle and up to 20, against 0.06 from a locked map. Maps that are only read are left alone.
//!
//! A map is never given back, it goes with the process. To take 203 GB of pages out of a program's memory lasts 18 s, and until it is done nobody else in the program gets any.
//! MEASURED, 2026-12-29: after a fault the last thread of the first board gave the tables back on its way out, and the report of the fault stood still behind that until the
//! watch had ended the process without it.

use std::ffi::{c_int, c_uint, c_void};
use std::fs::File;
use std::io;
use std::ops::Deref;
use std::os::fd::AsRawFd;
use std::ptr::{self, NonNull};

#[path = "ring.rs"]
pub(crate) mod ring;

unsafe extern "C" {
    fn mmap(at: *mut c_void, bytes: usize, protection: c_int, flags: c_int, file: c_int, offset: i64) -> *mut c_void;
    fn mlock2(at: *const c_void, bytes: usize, flags: c_uint) -> c_int;
}

pub struct Held {
    at: NonNull<u8>,
    bytes: usize,
}

// SAFETY: bytes that nobody writes, at one place for the life of the process.
unsafe impl Send for Held {}
// SAFETY: as above.
unsafe impl Sync for Held {}

impl Held {
    /// The whole file. A pack's files are never written again; one that is cut short ends the program at the first byte it misses.
    pub fn map(file: &File) -> io::Result<Self> {
        const READ: c_int = 1;
        const SHARED: c_int = 1;
        let bytes = file.metadata()?.len() as usize;
        // SAFETY: a new map wherever the system likes.
        let at = unsafe { mmap(ptr::null_mut(), bytes, READ, SHARED, file.as_raw_fd(), 0) };
        if at as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { at: NonNull::new(at.cast()).expect("a map does not lie at 0"), bytes })
    }

    /// From now on every page that is read stays in memory. `mlock` would read them all itself, and whoever else in the program wants a map meanwhile waits: MEASURED,
    /// 2026-12-29, while 32 threads locked 203 GB so, the cards' driver did not get one card ready for the first 52 of a start's 101 seconds.
    pub fn stay(&self) -> io::Result<()> {
        const WHEN_READ: c_uint = 1;
        // SAFETY: our own map.
        if unsafe { mlock2(self.at.as_ptr().cast(), self.bytes, WHEN_READ) } == 0 {
            return Ok(());
        }
        let (why, whole) = (io::Error::last_os_error(), self.bytes >> 30);
        Err(io::Error::new(
            why.kind(),
            format!("{whole} GiB of the host's tables must stay in memory: {why}. What a program may lock is `ulimit -l`; a service has LimitMEMLOCK=infinity"),
        ))
    }
}

impl Deref for Held {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: the map is as long as the file was, and nobody takes it back.
        unsafe { std::slice::from_raw_parts(self.at.as_ptr(), self.bytes) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the system says of a map that begins at `at`: so many kB of it are locked.
    fn locked(at: usize) -> u64 {
        let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let ours = maps.split_once(&format!("{at:x}-")).expect("our map").1;
        let line = ours.lines().find(|line| line.starts_with("Locked:")).expect("a map says what is locked");
        line.split_whitespace().nth(1).unwrap().parse().unwrap()
    }

    /// Only here: a page that two maps have counts half for each.
    fn give_back(held: Held) {
        unsafe extern "C" {
            fn munmap(at: *mut c_void, bytes: usize) -> c_int;
        }
        // SAFETY: our own map, and nobody has a part of it any more.
        assert_eq!(unsafe { munmap(held.at.as_ptr().cast(), held.bytes) }, 0);
    }

    /// Whoever has the tables last goes on at once, and what others still read of them is there.
    #[test]
    fn a_map_outlives_whoever_made_it() {
        let path = std::env::temp_dir().join(format!("held-on-{}", std::process::id()));
        std::fs::write(&path, [7u8; 5000]).unwrap();
        let at = {
            let held = Held::map(&File::open(&path).unwrap()).unwrap();
            held.as_ptr() as usize
        };
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        assert!(maps.lines().any(|line| line.starts_with(&format!("{at:x}-"))), "the map is gone with its owner");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn what_was_read_stays() {
        let path = std::env::temp_dir().join(format!("held-{}", std::process::id()));
        let content: Vec<u8> = (0..1 << 20).map(|i: u32| (i % 251) as u8).collect();
        std::fs::write(&path, &content).unwrap();
        let held = Held::map(&File::open(&path).unwrap()).unwrap();
        let at = held.as_ptr() as usize;
        assert_eq!(held[..], content[..]);
        assert_eq!(locked(at), 0, "nothing is locked by reading alone");
        give_back(held);
        let held = Held::map(&File::open(&path).unwrap()).unwrap();
        let at = held.as_ptr() as usize;
        held.stay().unwrap();
        assert_eq!(locked(at), 0, "nothing is read by locking alone");
        assert_eq!(held[..], content[..]);
        assert_eq!(locked(at), 1024, "all of it was read");
        std::fs::remove_file(&path).unwrap();
    }
}
