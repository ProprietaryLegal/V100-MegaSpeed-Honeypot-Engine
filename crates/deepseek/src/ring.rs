// SPDX-License-Identifier: Apache-2.0
//! Linux x86-64 io_uring. One owner, one batch of reads at a time. A page belongs
//! to the kernel from submission until the corresponding completion.
use super::mmap;
use pack::{PAGE, aligned};
use std::ffi::{c_int, c_long, c_void};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, Ordering};

pub const DEPTH: usize = 288;
const STRIDE: usize = 2 * PAGE;
pub const BYTES: usize = STRIDE * DEPTH + PAGE;

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn munmap(at: *mut c_void, bytes: usize) -> c_int;
}

// linux/io_uring.h, without setup flags. The kernel supplies the offsets.
#[derive(Default)]
#[repr(C)]
struct Submissions {
    head: u32,
    tail: u32,
    other: [u32; 4],
    array: u32,
    reserved: u32,
    addr: u64,
}
// The completion array precedes the flags, unlike the submission array.
#[derive(Default)]
#[repr(C)]
struct Completions {
    head: u32,
    tail: u32,
    other: [u32; 3],
    array: u32,
    flags: u32,
    reserved: u32,
    addr: u64,
}
#[derive(Default)]
#[repr(C)]
struct Params {
    slots: u32,
    replies: u32,
    options: [u32; 8],
    sq: Submissions,
    cq: Completions,
}

#[repr(C)]
struct Entry {
    op: u8,
    flags: u8,
    priority: u16,
    fd: i32,
    offset: u64,
    address: u64,
    len: u32,
    options: u32,
    id: u64,
    unused: [u64; 3],
}
#[repr(C)]
struct Reply {
    id: u64,
    result: i32,
    flags: u32,
}
const _: () = assert!(size_of::<Params>() == 120 && size_of::<Entry>() == 64 && size_of::<Reply>() == 16);
const _: () = assert!(std::mem::offset_of!(Submissions, array) == 24 && std::mem::offset_of!(Completions, array) == 20);

struct Map {
    base: NonNull<u8>,
    bytes: usize,
}
// SAFETY: the only user of the mapping moves with its ring.
unsafe impl Send for Map {}
impl Map {
    fn new(fd: &OwnedFd, offset: i64, bytes: usize) -> io::Result<Self> {
        // SAFETY: a fresh shared mapping of this ring, read and write.
        let at = unsafe { mmap(ptr::null_mut(), bytes, 3, 1, fd.as_raw_fd(), offset) };
        if at as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { base: NonNull::new(at.cast()).expect("ring mapped at zero"), bytes })
    }

    fn at<T>(&self, start: u32, i: u32) -> *mut T {
        let offset = start as usize + size_of::<T>() * i as usize;
        assert!(offset + size_of::<T>() <= self.bytes && offset.is_multiple_of(align_of::<T>()));
        // SAFETY: the mapping is page aligned and the entire object lies inside.
        unsafe { self.base.as_ptr().add(offset).cast() }
    }

    fn index(&self, offset: u32) -> &AtomicU32 {
        // SAFETY: these are the kernel's shared, aligned 32-bit head and tail.
        unsafe { &*self.at(offset, 0) }
    }
}
impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: the ring owns this entire mapping and no references remain.
        assert_eq!(unsafe { munmap(self.base.as_ptr().cast(), self.bytes) }, 0);
    }
}

#[derive(Clone, Copy)]
pub struct Read<'a> {
    pub file: &'a File,
    pub path: &'a Path,
    pub offset: usize,
    pub bytes: usize,
}
impl Read<'_> {
    fn error(&self, why: impl std::fmt::Display) -> io::Error {
        io::Error::other(format!("{} at byte {} ({} bytes): {why}", self.path.display(), self.offset, self.bytes))
    }
}

pub struct Ring {
    fd: OwnedFd,
    p: Params,
    sq: Map,
    entries: Map,
    cq: Map,
    pages: Vec<u8>,
}

impl Ring {
    pub fn new() -> io::Result<Self> {
        const SETUP: c_long = 425;
        let mut p = Params::default();
        // SAFETY: writable io_uring_params with all setup flags and reserved fields zero.
        let fd = unsafe { syscall(SETUP, DEPTH as u32, &mut p) };
        if fd < 0 {
            return Err(io::Error::other(format!("io_uring_setup needs {DEPTH} reads: {}", io::Error::last_os_error())));
        }
        // SAFETY: setup just returned a new descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
        if p.slots < DEPTH as u32 || p.replies < DEPTH as u32 {
            return Err(io::Error::other(format!("io_uring needs {DEPTH} entries, has {} and {}", p.slots, p.replies)));
        }
        let sq = Map::new(&fd, 0, p.sq.array as usize + 4 * p.slots as usize)?;
        let cq = Map::new(&fd, 0x0800_0000, p.cq.array as usize + size_of::<Reply>() * p.replies as usize)?;
        let entries = Map::new(&fd, 0x1000_0000, size_of::<Entry>() * p.slots as usize)?;
        Ok(Self { fd, p, sq, entries, cq, pages: vec![0; BYTES] })
    }

    /// Results in request order. A request may cross a page boundary.
    pub fn read(&mut self, requests: &[Read<'_>]) -> io::Result<&[u8]> {
        const ENTER: c_long = 426;
        const GETEVENTS: u32 = 1;
        const READ: u8 = 22;
        assert!(requests.len() <= DEPTH);
        let Some(first) = requests.first() else { return Ok(&[]) };
        let n = requests.len() as u32;
        let tail = self.sq.index(self.p.sq.tail);
        let start = tail.load(Ordering::Relaxed);
        let pages = aligned(&mut self.pages, STRIDE * DEPTH)?;
        for (i, req) in requests.iter().enumerate() {
            let slot = start.wrapping_add(i as u32) % self.p.slots;
            assert!(req.bytes <= STRIDE);
            let entry = Entry {
                op: READ, flags: 0, priority: 0, fd: req.file.as_raw_fd(), offset: req.offset as u64,
                address: pages[i * STRIDE..].as_mut_ptr() as u64, len: req.bytes as u32,
                options: 0, id: i as u64, unused: [0; 3],
            };
            // SAFETY: all earlier submissions are complete. No polling thread
            // can use these slots before the tail is published.
            unsafe {
                self.entries.at::<Entry>(0, slot).write(entry);
                self.sq.at::<u32>(self.p.sq.array, slot).write(slot);
            }
        }
        tail.store(start.wrapping_add(n), Ordering::Release);
        // SAFETY: each destination is disjoint and owned until completion.
        // No sigmask, registered files, polling or other submitters.
        let sent = unsafe { syscall(ENTER, self.fd.as_raw_fd(), n, n, GETEVENTS, ptr::null::<c_void>(), 0usize) };
        let head = self.cq.index(self.p.cq.head);
        let begin = head.load(Ordering::Relaxed);
        let count = self.cq.index(self.p.cq.tail).load(Ordering::Acquire).wrapping_sub(begin);
        if sent != c_long::from(n) || count != n {
            // A signal can end the wait with outstanding writes. Retire the
            // ring and leave its buffers to the process. Never resubmit.
            let why = if sent < 0 { io::Error::last_os_error().to_string() } else { format!("submitted {sent}/{n}, completed {count}") };
            std::mem::forget(std::mem::take(&mut self.pages));
            return Err(first.error(format!("io_uring_enter for batch beginning here: {why}")));
        }
        let mut result = Ok(());
        for i in 0..n {
            // SAFETY: the acquire above published all n replies. Only this
            // owner can submit more work, so no slot can be overwritten.
            let reply = unsafe { self.cq.at::<Reply>(self.p.cq.array, begin.wrapping_add(i) % self.p.replies).read() };
            let req = &requests[reply.id as usize];
            if reply.result < 0 {
                result = Err(req.error(io::Error::from_raw_os_error(-reply.result)));
                break;
            }
            if reply.result as usize != req.bytes {
                result = Err(req.error(format!("short read of {} bytes", reply.result)));
                break;
            }
        }
        head.store(begin.wrapping_add(n), Ordering::Release);
        result?;
        Ok(aligned(&mut self.pages, STRIDE * DEPTH)?)
    }
}

pub fn page(bytes: &[u8], i: usize) -> &[u8] {
    &bytes[i * STRIDE..][..STRIDE]
}
