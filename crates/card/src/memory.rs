// SPDX-License-Identifier: Apache-2.0
//! Memory of the cards and pinned memory of the host, put at wanted addresses once, at the start, and never given back: no call for memory may stand between
//! launches that wait for each other.
//!
//! The driver honours a wanted address only at a multiple of 32 MiB and in whole steps of 32 MiB (MEASURED 2026-12-25, RTX 3090, driver 595: a smaller
//! or crooked wish lands elsewhere without an error). So whole steps are reserved, and the memory is laid inside.

use crate::driver::{Access, Driver, Kind};
use crate::fault::{At, Done, Fault, What};
use crate::{Brand, Card};
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::marker::PhantomData;
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::ptr;

unsafe extern "C" {
    fn mmap(at: *mut c_void, bytes: usize, protection: c_int, flags: c_int, file: c_int, offset: i64) -> *mut c_void;
}

/// Address space is reserved in whole steps of so many bytes.
pub const STEP: u64 = 32 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sort {
    /// Memory on a card.
    Card,
    /// Pinned memory of the host, which the card sees at the same address.
    Host,
}

impl Sort {
    /// Memory is laid in whole pages of this size.
    pub const fn page(self) -> u64 {
        match self {
            Sort::Card => 2 << 20,
            Sort::Host => 4096,
        }
    }
}

/// Memory of one card, whole pages, without an address of its own. It can be laid at several (`Space::lay`), also for another card, and is there for the life
/// of the program.
pub struct Pages {
    memory: u64,
    bytes: u64,
}

/// Reserved address space of one card, and the memory that lies in it.
pub struct Space<'id> {
    driver: &'static Driver,
    device: c_int,
    reserved: Vec<Range<u64>>,
    /// What lies there: from, to, whose.
    laid: BTreeMap<u64, (u64, Sort)>,
    brand: Brand<'id>,
}

/// Some bytes of memory that this card can reach.
#[derive(Clone, Copy, Debug)]
pub struct Place<'id> {
    at: u64,
    bytes: u64,
    sort: Sort,
    brand: Brand<'id>,
}

impl Place<'_> {
    pub(crate) fn new(at: u64, bytes: u64, sort: Sort) -> Self {
        Self { at, bytes, sort, brand: PhantomData }
    }
    pub fn address(self) -> u64 {
        self.at
    }
    pub fn bytes(self) -> u64 {
        self.bytes
    }
    pub fn sort(self) -> Sort {
        self.sort
    }
    /// The bytes themselves, if they are the host's.
    ///
    /// # Safety
    /// Nothing on the card may read or write them while they are used, and nobody else may hold them.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn on_host(&self) -> Option<&mut [u8]> {
        // SAFETY: host memory of this length, never given back; the caller keeps card and others away.
        (self.sort == Sort::Host).then(|| unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.bytes as usize) })
    }
    /// `bytes` of it, `after` bytes from its start; none if they do not lie inside.
    pub fn part(self, after: u64, bytes: u64) -> Option<Self> {
        (after.checked_add(bytes)? <= self.bytes).then_some(Self { at: self.at + after, bytes, ..self })
    }
}

/// The steps that hold all these addresses, joined where they touch: what is laid must lie in one reservation.
fn steps(wanted: &[Range<u64>]) -> Vec<Range<u64>> {
    let mut whole: Vec<_> = wanted.iter().map(|r| r.start / STEP * STEP..r.end.next_multiple_of(STEP)).collect();
    whole.sort_by_key(|r| r.start);
    let mut runs: Vec<Range<u64>> = vec![];
    for r in whole {
        match runs.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => runs.push(r),
        }
    }
    runs
}

const READ_WRITE: c_int = 3;
const SHARED: c_int = 0x01; // MAP_SHARED
const PRIVATE_EMPTY: c_int = 0x22; // MAP_PRIVATE | MAP_ANONYMOUS
const OVER_WHAT_IS_THERE: c_int = 0x10; // MAP_FIXED

impl<'id> Space<'id> {
    /// None if there is a gap in these bytes, or memory of two sorts.
    pub fn place(&self, at: u64, bytes: u64) -> Option<Place<'id>> {
        let (_, &(mut end, sort)) = self.laid.range(..=at).next_back()?;
        while end < at.checked_add(bytes)? {
            (end, _) = *self.laid.get(&end).filter(|(_, behind)| *behind == sort)?;
        }
        Some(Place::new(at, bytes, sort))
    }

    /// Lays these pages, one after the other, from `at` on. What is written through one address of a page is seen through another by what is launched
    /// after the writer has ended.
    pub fn lay(&mut self, at: u64, pages: &[&Pages]) -> Done {
        let (bytes, mut next) = (pages.iter().map(|p| p.bytes).sum(), at);
        let place = || format!("{} pieces of memory, {bytes} bytes at {at:#x}", pages.len());
        self.free(at, bytes, Sort::Card).at(place)?;
        for piece in pages {
            // SAFETY: the range is reserved and empty; a size that is not the memory's is refused by the driver.
            unsafe { self.driver.map(next, piece.bytes as usize, 0, piece.memory, 0) }.at(place)?;
            next += piece.bytes;
        }
        let access = Access { place: ON_A_CARD, id: self.device, allowed: READ_WRITE };
        // SAFETY: all of it was mapped just now.
        unsafe { self.driver.allow(at, bytes as usize, &access, 1) }.at(place)?;
        self.laid.insert(at, (next, Sort::Card));
        Ok(())
    }

    /// Lays pinned pages of the host at `at`: zeros, or a file from a place on, whose pages several can have.
    pub fn lay_host(&mut self, at: u64, bytes: u64, file: Option<(&File, u64)>) -> Done {
        let place = || format!("{bytes} bytes of host memory at {at:#x}");
        self.free(at, bytes, Sort::Host).at(place)?;
        let (how, file, from) = file.map_or((PRIVATE_EMPTY, -1, 0), |(file, from)| (SHARED, file.as_raw_fd(), from as i64));
        // SAFETY: replaces only pages of our own reservation, in which nothing lies.
        let got = unsafe { mmap(at as *mut c_void, bytes as usize, READ_WRITE, how | OVER_WHAT_IS_THERE, file, from) };
        if got as u64 != at {
            return Err(Fault::refused(std::io::Error::last_os_error().to_string())).at(place);
        }
        pin(self.driver, at, bytes).at(place)?;
        self.laid.insert(at, (at + bytes, Sort::Host));
        Ok(())
    }

    /// Refuses a place that is not whole pages, not reserved, or taken.
    fn free(&self, at: u64, bytes: u64, sort: Sort) -> Done {
        let end = at.checked_add(bytes).ok_or_else(|| Fault::refused("over the end of the address space"))?;
        if bytes == 0 || !at.is_multiple_of(sort.page()) || !bytes.is_multiple_of(sort.page()) {
            return Err(Fault::refused("not whole pages"));
        }
        if !self.reserved.iter().any(|r| r.start <= at && end <= r.end) {
            return Err(Fault::refused("not reserved"));
        }
        if self.laid.range(..end).next_back().is_some_and(|(_, (last, _))| *last > at) {
            return Err(Fault::refused("something lies there"));
        }
        Ok(())
    }
}

const ON_A_CARD: c_int = 1;

/// Makes the host's pages at `at` pinned and seen by the cards at the same address.
fn pin(driver: &Driver, at: u64, bytes: u64) -> Done {
    const FOR_EVERY_CONTEXT_AND_CARD: u32 = 3;
    let (host, mut seen) = (at as *mut c_void, 0);
    // SAFETY: pages of our own.
    unsafe {
        driver.register(host, bytes as usize, FOR_EVERY_CONTEXT_AND_CARD)?;
        driver.seen_as(&mut seen, host, 0)?;
    }
    if seen == at { Ok(()) } else { Err(Fault::refused(format!("the card sees host memory {at:#x} at {seen:#x}"))) }
}

/// Pinned host memory of our own, wherever the system puts it, for the life of the program.
pub struct HostBlock<'id> {
    place: Place<'id>,
}

impl<'id> HostBlock<'id> {
    pub fn place(&self) -> Place<'id> {
        self.place
    }
    /// # Safety
    /// As for `Place::on_host`.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn bytes(&self) -> &mut [u8] {
        // SAFETY: handed on to the caller.
        unsafe { self.place.on_host() }.expect("a host block is host memory")
    }
    /// A word that a card may write at the same moment.
    pub fn word(&self, k: usize) -> u32 {
        assert!(k < self.place.bytes as usize / 4);
        // SAFETY: inside the block and aligned; volatile, because the card writes it.
        unsafe { (self.place.at as *const u32).add(k).read_volatile() }
    }
}

impl<'id> Card<'id> {
    /// Memory on this card, whole pages of 2 MiB.
    pub fn pages(&self, bytes: u64) -> Done<Pages> {
        let (kind, mut memory) = (self.kind(), 0);
        // SAFETY: writes one handle.
        unsafe { self.driver.create(&mut memory, bytes as usize, &kind, 0) }.at(|| format!("{bytes} bytes of memory"))?;
        Ok(Pages { memory, bytes })
    }

    fn kind(&self) -> Kind {
        Kind { sort: 1, handles: 0, place: ON_A_CARD, id: self.device, windows: ptr::null_mut(), extra: [0; 8] }
    }

    /// The bytes of the card that nobody has now, and all it has.
    pub fn room(&self) -> Done<(u64, u64)> {
        let (mut free, mut all) = (0, 0);
        // SAFETY: writes two numbers.
        unsafe { self.driver.room(&mut free, &mut all) }?;
        Ok((free as u64, all as u64))
    }

    /// Address space that holds all these addresses. One that is taken is a fault that names it.
    pub fn space(&self, wanted: &[Range<u64>]) -> Done<Space<'id>> {
        const SMALLEST: c_int = 0;
        let (kind, mut grain) = (self.kind(), 0);
        // SAFETY: writes one number.
        unsafe { self.driver.grain(&mut grain, &kind, SMALLEST) }?;
        if !Sort::Card.page().is_multiple_of(grain as u64) {
            return Err(Fault::refused(format!("this card gives memory in pages of {grain} bytes, not of {}", Sort::Card.page())));
        }
        let reserved = steps(wanted);
        for run in &reserved {
            let (mut got, bytes) = (0, run.end - run.start);
            // SAFETY: writes one address.
            unsafe { self.driver.reserve(&mut got, bytes as usize, 0, run.start, 0) }.at(|| format!("address space at {:#x}, {bytes} bytes", run.start))?;
            if got != run.start {
                return Err(Fault::new(What::Taken { wanted: run.start, bytes, by: who_is_there(run) }));
            }
        }
        Ok(Space { driver: self.driver, device: self.device, reserved, laid: BTreeMap::new(), brand: PhantomData })
    }

    /// A paired rehearsal has several ranks sharing each primary context.
    /// The driver can give a different address from a small fixed hint there.
    /// Peer exchange publishes the actual address, and there is no replay.
    #[cfg(feature = "rail-trial")]
    pub fn trial_space(&self, bytes: u64) -> Done<(u64, Space<'id>)> {
        let bytes = bytes.next_multiple_of(STEP);
        let mut base = 0;
        // SAFETY: writes one address. Ask for no particular placement.
        unsafe { self.driver.reserve(&mut base, bytes as usize, STEP as usize, 0, 0) }?;
        let reserved = std::iter::once(base..base + bytes).collect();
        Ok((base, Space { driver: self.driver, device: self.device, reserved, laid: BTreeMap::new(), brand: PhantomData }))
    }

    /// Pinned host memory of our own, zeroed.
    pub fn host_block(&self, bytes: usize) -> Done<HostBlock<'id>> {
        self.pinned(bytes, None)
    }

    /// Bind only this mapping, before CUDA faults in the pages. Changing
    /// the calling thread's policy would also move later model allocations.
    pub(crate) fn pinned(&self, bytes: usize, node: Option<u32>) -> Done<HostBlock<'id>> {
        let bytes = bytes.checked_next_multiple_of(4096).filter(|&n| n > 0 && n <= isize::MAX as usize)
            .ok_or_else(|| Fault::refused("invalid pinned extent"))?;
        // SAFETY: a fresh mapping.
        let host = unsafe { mmap(ptr::null_mut(), bytes, READ_WRITE, PRIVATE_EMPTY, -1, 0) };
        if host as isize == -1 {
            return Err(Fault::refused(format!("no {bytes} bytes of host memory: {}", std::io::Error::last_os_error())));
        }
        if let Some(node) = node {
            // Linux x86-64, the same ABI as the driver bindings.
            const MBIND: i64 = 237;
            const MPOL_BIND: i32 = 2;
            unsafe extern "C" { fn syscall(number: i64, ...) -> i64; }
            let mask = 1u64.checked_shl(node).ok_or_else(|| Fault::refused("NUMA node exceeds one mask"))?;
            // SAFETY: anonymous mapping above, whole pages and one readable
            // 64-bit nodemask. No access to this memory before binding.
            if unsafe { syscall(MBIND, host, bytes, MPOL_BIND, &mask, 64u64, 0u32) } != 0 {
                return Err(Fault::refused(format!("bind {bytes} bytes to NUMA {node}: {}", std::io::Error::last_os_error())));
            }
        }
        pin(self.driver, host as u64, bytes as u64)?;
        Ok(HostBlock { place: Place::new(host as u64, bytes as u64, Sort::Host) })
    }
}

/// What this process has at a place it cannot get, in the system's own words.
fn who_is_there(wanted: &Range<u64>) -> String {
    let maps = match std::fs::read_to_string("/proc/self/maps") {
        Ok(maps) => maps,
        Err(e) => return format!("inconclusive, /proc/self/maps cannot be read: {e}"),
    };
    let there = maps.lines().find(|line| {
        let ends = line.split(' ').next().and_then(|range| range.split_once('-'));
        let Some((Ok(from), Ok(to))) = ends.map(|(a, b)| (u64::from_str_radix(a, 16), u64::from_str_radix(b, 16))) else { return false };
        from < wanted.end && wanted.start < to
    });
    there.map_or_else(|| "nothing of this process lies there, the driver gave another place".into(), |line| format!("this process has there: {line}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Addresses of a real PyTorch process on an RTX 3090, 2026-12-25: a card piece of 33 MiB ends in the step in which pinned memory begins.
    #[test]
    fn steps_of_a_real_process() {
        let pieces = [0x7bad06200000..0x7bad06700000, 0x7bacdee00000..0x7bacdf200000, 0x7bad04000000..0x7bad06100000];
        assert_eq!(steps(&pieces), [0x7bacde000000..0x7bace0000000, 0x7bad04000000..0x7bad08000000]);
    }
}
