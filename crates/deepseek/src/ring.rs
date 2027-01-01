// SPDX-License-Identifier: Apache-2.0
//! Linux x86-64 io_uring. One owner, one batch of reads at a time. A page belongs
//! to the kernel from submission until the corresponding completion.
use super::mmap;
use pack::{PAGE, aligned};
use std::ffi::{c_int, c_long, c_void};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

pub const DEPTH: usize = 288;
const STRIDE: usize = 2 * PAGE;
pub const BYTES: usize = STRIDE * DEPTH + PAGE;
/// A drive that returns no row for this long ends the run with a diagnostic naming file, drive and duration.
/// Kept well below `watch.late()` (30 s) because the watch's clock starts earlier (at the last `came()`),
/// so this sentence must win before the watch's generic late-order fault.
pub const STALL_LIMIT: Duration = Duration::from_secs(20);

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn munmap(at: *mut c_void, bytes: usize) -> c_int;
    fn poll(fds: *mut PollFd, nfds: std::ffi::c_ulong, timeout: c_int) -> c_int;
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

#[derive(Clone, Copy, Debug)]
pub struct Read<'a> {
    pub file: &'a File,
    pub path: &'a Path,
    pub offset: usize,
    /// Exact bytes expected back; `Ring::read` rounds the kernel `O_DIRECT` request up to `PAGE`.
    pub bytes: usize,
}
impl Read<'_> {
    pub(crate) fn aligned_len(&self) -> usize {
        self.bytes.next_multiple_of(PAGE)
    }

    pub(crate) fn check(&self, result: i32) -> io::Result<()> {
        if result < 0 {
            return Err(self.error(io::Error::from_raw_os_error(-result)));
        }
        if result as usize != self.bytes {
            return Err(self.error(format!("short read of {result} bytes")));
        }
        Ok(())
    }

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

fn setup_error(err: io::Error, disabled_sysctl: &Path) -> io::Error {
    let kind = err.kind();
    let msg = match err.raw_os_error() {
        Some(1) => match std::fs::read_to_string(disabled_sysctl).ok().as_deref().map(str::trim) {
            Some(v @ ("1" | "2")) => format!(
                "io_uring_setup refused (kernel.io_uring_disabled={v}): run 'sudo sysctl -w kernel.io_uring_disabled=0', or use --engram memory (or ENGRAM=memory in deepseek.sh)"
            ),
            _ => "io_uring_setup refused (EPERM; Docker's default seccomp blocks io_uring): pass '--security-opt seccomp=unconfined' (or allow io_uring_setup and io_uring_enter in seccomp), check 'sysctl kernel.io_uring_disabled', or use --engram memory (or ENGRAM=memory in deepseek.sh)".into(),
        },
        Some(38) => "io_uring_setup not supported by this kernel (ENOSYS): --engram drive needs Linux 5.1+ with io_uring, or use --engram memory (or ENGRAM=memory in deepseek.sh)".into(),
        Some(12) => "io_uring_setup ran out of lockable memory (ENOMEM): set 'memlock unlimited' in /etc/security/limits.d (re-login), LimitMEMLOCK=infinity in systemd, or --ulimit memlock=-1 in docker".into(),
        _ => format!("io_uring_setup needs {DEPTH} reads: {err}"),
    };
    io::Error::new(kind, msg)
}

fn drive_name_at(dev: u64, sys_block: &Path) -> String {
    let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
    let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
    let entry = sys_block.join(format!("{major}:{minor}"));
    if let Ok(target) = std::fs::read_link(&entry)
        && let Some(name) = target.file_name()
    {
        return format!("/dev/{}", name.to_string_lossy());
    }
    if let Ok(uevent) = std::fs::read_to_string(entry.join("uevent"))
        && let Some(name) = uevent.lines().find_map(|l| l.strip_prefix("DEVNAME="))
    {
        return format!("/dev/{name}");
    }
    format!("device {major}:{minor}")
}

fn drive_name(file: &File) -> String {
    match file.metadata() {
        Ok(meta) => drive_name_at(meta.dev(), Path::new("/sys/dev/block")),
        Err(_) => "unknown".into(),
    }
}

fn stall_error(req: &Read<'_>, drive: &str, waited: Duration) -> io::Error {
    req.error(format!(
        "drive {drive} gave no row for {:.1} s; check drive health (dmesg or smartctl)",
        waited.as_secs_f64()
    ))
}

impl Ring {
    pub fn new() -> io::Result<Self> {
        const SETUP: c_long = 425;
        let mut p = Params::default();
        // SAFETY: writable io_uring_params with all setup flags and reserved fields zero.
        let fd = unsafe { syscall(SETUP, DEPTH as u32, &mut p) };
        if fd < 0 {
            return Err(setup_error(io::Error::last_os_error(), Path::new("/proc/sys/kernel/io_uring_disabled")));
        }
        // SAFETY: setup just returned a new descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
        if p.slots < DEPTH as u32 || p.replies < DEPTH as u32 {
            return Err(io::Error::other(format!("io_uring needs {DEPTH} entries, has {} and {}", p.slots, p.replies)));
        }
        let sq = Map::new(&fd, 0, p.sq.array as usize + 4 * p.slots as usize)?;
        let cq = Map::new(&fd, 0x0800_0000, p.cq.array as usize + size_of::<Reply>() * p.replies as usize)?;
        let entries = Map::new(&fd, 0x1000_0000, size_of::<Entry>() * p.slots as usize)?;
        let mut pages = vec![0; BYTES];
        crate::shelf::fault_pages(&mut pages);
        Ok(Self { fd, p, sq, entries, cq, pages })
    }

    #[allow(clippy::too_many_arguments)]
    fn wait_and_collect(
        requests: &[Read<'_>],
        sq_head: &AtomicU32,
        sq_end: u32,
        cq_head: &AtomicU32,
        cq_tail: &AtomicU32,
        cq_read: impl Fn(u32) -> Reply,
        mut submit_sq: impl FnMut(u32) -> io::Result<()>,
        mut wait_cq: impl FnMut(Duration) -> io::Result<bool>,
        limit: Duration,
        drive_of: impl Fn(&Read<'_>) -> String,
        mut on_row: impl FnMut(),
    ) -> Result<(), (io::Error, bool)> {
        let Some(first) = requests.first() else { return Ok(()) };
        let n = requests.len() as u32;
        let mut completed = [false; DEPTH];
        let mut seen = 0u32;
        let mut first_err: Option<io::Error> = None;
        let mut last_row = Instant::now();
        let stall = |completed: &[bool], waited: Duration| {
            let stalled = completed[..requests.len()]
                .iter()
                .position(|&done| !done)
                .map_or(first, |i| &requests[i]);
            let drive = drive_of(stalled);
            (stall_error(stalled, &drive, waited.max(limit)), true)
        };
        while seen < n {
            loop {
                let before = sq_head.load(Ordering::Acquire);
                let submit = sq_end.wrapping_sub(before);
                if submit == 0 {
                    break;
                }
                let waited = last_row.elapsed();
                if waited >= limit {
                    return Err(stall(&completed, waited));
                }
                match submit_sq(submit) {
                    Ok(()) => {
                        if sq_head.load(Ordering::Acquire) == before {
                            return Err((first.error(format!("io_uring_enter submitted 0 of {submit} reads")), true));
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                        let waited = last_row.elapsed();
                        if waited >= limit {
                            return Err(stall(&completed, waited));
                        }
                    }
                    Err(err) => {
                        return Err((first.error(format!("io_uring_enter for batch beginning here: {err}")), true));
                    }
                }
            }
            let head = cq_head.load(Ordering::Relaxed);
            let avail = cq_tail.load(Ordering::Acquire).wrapping_sub(head);
            if avail > n - seen {
                return Err((first.error(format!("io_uring completed {} of {n} reads", seen + avail)), true));
            }
            for i in 0..avail {
                let reply = cq_read(head.wrapping_add(i));
                let id = reply.id as usize;
                let req = requests.get(id).ok_or_else(|| {
                    cq_head.store(head.wrapping_add(i + 1), Ordering::Release);
                    (first.error(format!("io_uring returned invalid request id {}", reply.id)), true)
                })?;
                completed[id] = true;
                match req.check(reply.result) {
                    Ok(()) => {
                        last_row = Instant::now();
                        on_row();
                    }
                    Err(err) => {
                        first_err.get_or_insert(err);
                    }
                }
            }
            if avail > 0 {
                // Advance cq.head immediately so poll(POLLIN) sleeps until a genuinely new CQE arrives.
                cq_head.store(head.wrapping_add(avail), Ordering::Release);
                seen += avail;
            }
            if seen == n {
                break;
            }
            let waited = last_row.elapsed();
            let remaining = limit.saturating_sub(waited);
            let ready = if remaining.is_zero() {
                false
            } else {
                match wait_cq(remaining) {
                    Ok(ready) => ready,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => {
                        return Err((first.error(format!("poll on io_uring for batch beginning here: {err}")), true));
                    }
                }
            };
            if !ready {
                return Err(stall(&completed, last_row.elapsed()));
            }
        }
        match first_err {
            Some(err) => Err((err, false)),
            None => Ok(()),
        }
    }

    /// Results in request order. A request may cross a page boundary.
    #[cfg(test)]
    pub fn read(&mut self, requests: &[Read<'_>]) -> io::Result<&[u8]> {
        self.read_with_limit(requests, STALL_LIMIT, || {})
    }

    /// Like [`Self::read`], calling `on_row` as each successful read completes and faulting after [`STALL_LIMIT`] without a row.
    pub fn read_with(&mut self, requests: &[Read<'_>], on_row: impl FnMut()) -> io::Result<&[u8]> {
        self.read_with_limit(requests, STALL_LIMIT, on_row)
    }

    fn read_with_limit(&mut self, requests: &[Read<'_>], limit: Duration, on_row: impl FnMut()) -> io::Result<&[u8]> {
        const ENTER: c_long = 426;
        const READ: u8 = 22;
        const POLLIN: i16 = 1;
        assert!(requests.len() <= DEPTH);
        if requests.is_empty() { return Ok(&[]) }
        let n = requests.len() as u32;
        let tail = self.sq.index(self.p.sq.tail);
        let start = tail.load(Ordering::Relaxed);
        let pages = aligned(&mut self.pages, STRIDE * DEPTH)?;
        for (i, req) in requests.iter().enumerate() {
            let slot = start.wrapping_add(i as u32) % self.p.slots;
            let len = req.aligned_len();
            assert!(len <= STRIDE);
            let entry = Entry {
                op: READ, flags: 0, priority: 0, fd: req.file.as_raw_fd(), offset: req.offset as u64,
                address: pages[i * STRIDE..].as_mut_ptr() as u64, len: len as u32,
                options: 0, id: i as u64, unused: [0; 3],
            };
            // SAFETY: all earlier submissions are complete. No polling thread
            // can use these slots before the tail is published.
            unsafe {
                self.entries.at::<Entry>(0, slot).write(entry);
                self.sq.at::<u32>(self.p.sq.array, slot).write(slot);
            }
        }
        let sq_end = start.wrapping_add(n);
        tail.store(sq_end, Ordering::Release);
        let fd = self.fd.as_raw_fd();
        let sq_head = self.sq.index(self.p.sq.head);
        let cq_head = self.cq.index(self.p.cq.head);
        let cq_tail = self.cq.index(self.p.cq.tail);
        let cq_read = |idx: u32| {
            // SAFETY: the Acquire load on cq_tail published all entries before idx; only this owner submits.
            unsafe { self.cq.at::<Reply>(self.p.cq.array, idx % self.p.replies).read() }
        };
        let submit_sq = |submit: u32| -> io::Result<()> {
            // SAFETY: each destination is disjoint and owned until completion.
            // Submit only (min_complete = 0, flags = 0); bounded wait uses poll(2) on the ring fd.
            let rc = unsafe { syscall(ENTER, fd, submit, 0u32, 0u32, ptr::null::<c_void>(), 0usize) };
            if rc < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
        };
        let wait_cq = |remaining: Duration| -> io::Result<bool> {
            let ms = remaining.as_millis().clamp(1, c_int::MAX as u128) as c_int;
            let mut pfd = PollFd { fd, events: POLLIN, revents: 0 };
            // SAFETY: one valid PollFd for our own io_uring descriptor.
            let rc = unsafe { poll(&mut pfd, 1, ms) };
            if rc < 0 { Err(io::Error::last_os_error()) } else { Ok(rc > 0) }
        };
        if let Err((err, retire)) = Self::wait_and_collect(
            requests, sq_head, sq_end, cq_head, cq_tail, cq_read, submit_sq, wait_cq, limit, |r| drive_name(r.file), on_row,
        ) {
            if retire {
                // Fatal syscall failure or stalled read with outstanding kernel writes: leak buffers so DMA never hits freed memory.
                std::mem::forget(std::mem::take(&mut self.pages));
            }
            return Err(err);
        }
        Ok(aligned(&mut self.pages, STRIDE * DEPTH)?)
    }
}

pub fn page(bytes: &[u8], i: usize) -> &[u8] {
    &bytes[i * STRIDE..][..STRIDE]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seccomp_block_setup(errno: u32) -> String {
        #[repr(C)]
        struct SockFilter { code: u16, jt: u8, jf: u8, k: u32 }
        #[repr(C)]
        struct SockFprog { len: u16, filter: *const SockFilter }
        unsafe extern "C" {
            fn prctl(option: c_int, ...) -> c_int;
        }
        std::thread::spawn(move || {
            const PR_SET_NO_NEW_PRIVS: c_int = 38;
            const PR_SET_SECCOMP: c_int = 22;
            const SECCOMP_MODE_FILTER: usize = 2;
            const SYS_IO_URING_SETUP: u32 = 425;
            const BPF_LD_W_ABS: u16 = 0x20;
            const BPF_JMP_JEQ_K: u16 = 0x15;
            const BPF_RET_K: u16 = 0x06;
            const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
            const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
            let filter = [
                SockFilter { code: BPF_LD_W_ABS, jt: 0, jf: 0, k: 0 }, // seccomp_data.nr
                SockFilter { code: BPF_JMP_JEQ_K, jt: 0, jf: 1, k: SYS_IO_URING_SETUP },
                SockFilter { code: BPF_RET_K, jt: 0, jf: 0, k: SECCOMP_RET_ERRNO | errno },
                SockFilter { code: BPF_RET_K, jt: 0, jf: 0, k: SECCOMP_RET_ALLOW },
            ];
            let prog = SockFprog { len: filter.len() as u16, filter: filter.as_ptr() };
            // SAFETY: PR_SET_NO_NEW_PRIVS only tightens privileges on this short-lived test thread.
            assert_eq!(unsafe { prctl(PR_SET_NO_NEW_PRIVS, 1usize, 0usize, 0usize, 0usize) }, 0);
            // SAFETY: valid BPF program applied only to this short-lived test thread.
            assert_eq!(unsafe { prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog as *const SockFprog, 0usize, 0usize) }, 0);
            Ring::new().err().expect("seccomp must block io_uring_setup").to_string()
        })
        .join()
        .unwrap()
    }

    #[test]
    fn io_uring_blocked_by_seccomp_reports_cause_and_cure() {
        let msg = seccomp_block_setup(1); // EPERM (Docker default seccomp)
        assert!(msg.contains("seccomp") && msg.contains("--security-opt seccomp=unconfined") && msg.contains("--engram memory") && msg.contains("ENGRAM=memory"), "{msg}");

        let enosys = seccomp_block_setup(38); // ENOSYS (old kernel without io_uring)
        assert!(enosys.contains("ENOSYS") && enosys.contains("Linux 5.1+") && enosys.contains("--engram memory") && enosys.contains("ENGRAM=memory"), "{enosys}");

        // Verify kernel.io_uring_disabled=1/2 and ENOMEM cure messages.
        let tmp = std::env::temp_dir().join(format!("honeypot-uring-disabled-{}", std::process::id()));
        for val in ["1\n", "2\n"] {
            std::fs::write(&tmp, val).unwrap();
            let err = setup_error(io::Error::from_raw_os_error(1), &tmp).to_string();
            assert!(err.contains("kernel.io_uring_disabled=") && err.contains("sysctl -w kernel.io_uring_disabled=0"), "{err}");
        }
        let _ = std::fs::remove_file(&tmp);
        let enomem = setup_error(io::Error::from_raw_os_error(12), Path::new("/nonexistent")).to_string();
        assert!(enomem.contains("ENOMEM") && enomem.contains("/etc/security/limits.d") && enomem.contains("LimitMEMLOCK=infinity"), "{enomem}");
    }

    #[test]
    fn signal_during_read_resumes_wait_without_failing_or_resubmitting() {
        use std::io::Write;
        use std::os::unix::net::UnixStream;
        use std::sync::atomic::AtomicUsize;

        // 1. Deterministic state-machine check (runs even in sandboxes without io_uring):
        //    first call consumes all 2 SQEs and returns EINTR (signal arrived while sleeping);
        //    second call gets submit=0 (no resubmission!), delivers 1 CQE, returns EINTR;
        //    third call gets submit=0, wait_for=1, delivers the second CQE and finishes cleanly.
        let dummy = File::open("/dev/null").unwrap();
        let reqs = [
            Read { file: &dummy, path: Path::new("shard47"), offset: 0, bytes: PAGE },
            Read { file: &dummy, path: Path::new("shard48"), offset: PAGE, bytes: PAGE },
        ];
        let (sq_head, cq_head, cq_tail) = (AtomicU32::new(10), AtomicU32::new(4), AtomicU32::new(4));
        let replies = [
            Reply { id: 1, result: PAGE as i32, flags: 0 },
            Reply { id: 0, result: PAGE as i32, flags: 0 },
        ];
        let mut submits = Vec::new();
        let mut waits = Vec::new();
        let progress = std::cell::Cell::new(0usize);
        Ring::wait_and_collect(
            &reqs,
            &sq_head,
            12,
            &cq_head,
            &cq_tail,
            |idx| Reply { ..replies[(idx - 4) as usize] },
            |submit| {
                submits.push(submit);
                sq_head.store(12, Ordering::Release);
                Ok(())
            },
            |_remaining| {
                // Like poll(POLLIN) on io_uring, wait_cq must only be called when cq_tail == cq_head.
                let unread = cq_tail.load(Ordering::Acquire).wrapping_sub(cq_head.load(Ordering::Acquire));
                assert_eq!(unread, 0, "poll called with {unread} unread CQEs already ready");
                waits.push((cq_head.load(Ordering::Acquire), progress.get()));
                match waits.len() {
                    1 => Err(io::Error::from_raw_os_error(4)), // EINTR while waiting
                    2 => {
                        cq_tail.store(5, Ordering::Release);
                        Err(io::Error::from_raw_os_error(4)) // EINTR as 1st CQE lands
                    }
                    3 => {
                        assert_eq!(cq_head.load(Ordering::Acquire), 5, "first CQE must have been consumed before waiting for the second");
                        cq_tail.store(6, Ordering::Release);
                        Ok(true)
                    }
                    _ => unreachable!("unexpected extra poll"),
                }
            },
            STALL_LIMIT,
            |_| "/dev/nvme0n1p1".into(),
            || progress.set(progress.get() + 1),
        )
        .unwrap();
        // Submitted once (never resubmitted on EINTR); progress reported (0 -> 1) before waiting for 2nd CQE.
        assert_eq!(submits, [2]);
        assert_eq!(waits, [(4, 0), (4, 0), (5, 1)]);
        assert_eq!((progress.get(), cq_head.load(Ordering::Acquire)), (2, 6));

        // 2. Real kernel io_uring + real signal delivery (runs on hosts with io_uring enabled).
        let mut ring = match Ring::new() {
            Ok(ring) => ring,
            Err(e) if matches!(e.kind(), io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied) => {
                eprintln!("SKIP real-kernel signal_during_read check: {e}");
                return;
            }
            Err(e) => panic!("unexpected Ring::new error: {e}"),
        };

        static SIGNALS: AtomicUsize = AtomicUsize::new(0);
        const SIGUSR1: c_int = 10;
        const SA_RESTART: c_int = 0x1000_0000;
        const SYS_GETTID: c_long = 186;
        const SYS_TGKILL: c_long = 234;

        // Matches glibc struct sigaction on Linux x86-64 (same layout as crates/honeypot/src/signals.rs).
        #[repr(C)]
        struct SigAction {
            handler: extern "C" fn(c_int),
            mask: [u64; 16],
            flags: c_int,
            restorer: usize,
        }
        extern "C" fn on_sig(_: c_int) {
            SIGNALS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe extern "C" {
            fn sigaction(signum: c_int, act: *const SigAction, old: *mut SigAction) -> c_int;
        }
        let mut old = SigAction { handler: on_sig, mask: [0; 16], flags: 0, restorer: 0 };
        let act = SigAction { handler: on_sig, mask: [0; 16], flags: SA_RESTART, restorer: 0 };
        // SAFETY: valid sigaction for SIGUSR1; restored before the test returns.
        assert_eq!(unsafe { sigaction(SIGUSR1, &act, &mut old) }, 0);

        let (mut writer, reader) = UnixStream::pair().unwrap();
        let reader_file = File::from(OwnedFd::from(reader));
        let payload: Vec<u8> = (0..PAGE).map(|i| ((i * 53 + 7) % 251) as u8).collect();
        let (tid_tx, tid_rx) = std::sync::mpsc::channel();

        let job = std::thread::spawn(move || {
            // SAFETY: gettid has no preconditions.
            let tid = unsafe { syscall(SYS_GETTID) } as c_int;
            tid_tx.send(tid).unwrap();
            let req = Read { file: &reader_file, path: Path::new("slow-drive"), offset: 0, bytes: PAGE };
            let pages = ring.read(&[req]).expect("signal must not abort in-flight io_uring read");
            page(pages, 0)[..PAGE].to_vec()
        });

        let tid = tid_rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));
        let before = SIGNALS.load(Ordering::Relaxed);
        let pid = std::process::id() as c_int;
        for _ in 0..2 {
            // SAFETY: sends SIGUSR1 (handled above) to our own worker thread.
            assert_eq!(unsafe { syscall(SYS_TGKILL, pid, tid, SIGUSR1) }, 0);
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        assert!(SIGNALS.load(Ordering::Relaxed) >= before + 2, "signals were not delivered");
        writer.write_all(&payload).unwrap();
        let got = job.join().unwrap();
        // SAFETY: restore previous SIGUSR1 disposition.
        unsafe { sigaction(SIGUSR1, &old, ptr::null_mut()) };
        assert_eq!(got, payload);
    }

    #[test]
    fn failed_read_drains_batch_names_file_and_byte_without_retry() {
        let dummy = File::open("/dev/null").unwrap();
        let reqs = [
            Read { file: &dummy, path: Path::new("/nvme/model-00047-of-00048.safetensors"), offset: 4096, bytes: PAGE },
            Read { file: &dummy, path: Path::new("/nvme/model-00048-of-00048.safetensors"), offset: 8192, bytes: PAGE },
            Read { file: &dummy, path: Path::new("/nvme/model-00047-of-00048.safetensors"), offset: 12288, bytes: PAGE },
        ];
        // Read #1 fails with EIO (-5) first; reads #0 and #2 arrive later. Must drain all 3 CQEs without resubmitting.
        let (sq_head, cq_head, cq_tail) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
        let replies = [
            Reply { id: 1, result: -5, flags: 0 }, // EIO on shard 48 at byte 8192
            Reply { id: 0, result: PAGE as i32, flags: 0 },
            Reply { id: 2, result: 1024, flags: 0 }, // later short read; first error must win
        ];
        let mut submits = 0usize;
        let mut waits = 0usize;
        let good_rows = std::cell::Cell::new(0usize);
        let (err, retire) = Ring::wait_and_collect(
            &reqs,
            &sq_head,
            3,
            &cq_head,
            &cq_tail,
            |idx| Reply { ..replies[idx as usize] },
            |submit| {
                submits += 1;
                assert_eq!((submits, submit), (1, 3), "failed read must never be retried or resubmitted");
                sq_head.store(3, Ordering::Release);
                cq_tail.store(1, Ordering::Release);
                Ok(())
            },
            |_remaining| {
                waits += 1;
                assert_eq!(good_rows.get(), 0, "failing EIO read must not count as progress");
                cq_tail.store(3, Ordering::Release);
                Ok(true)
            },
            STALL_LIMIT,
            |_| "/dev/nvme0n1p1".into(),
            || good_rows.set(good_rows.get() + 1),
        )
        .unwrap_err();
        assert!(!retire, "all in-flight CQEs were drained safely");
        assert_eq!((submits, waits, good_rows.get(), cq_head.load(Ordering::Acquire)), (1, 1, 1, 3));
        let msg = err.to_string();
        assert!(msg.contains("/nvme/model-00048-of-00048.safetensors") && msg.contains("byte 8192") && msg.contains("Input/output error"), "{msg}");

        // ENODEV (-19) and short read also name exact file and byte.
        let enodev = reqs[0].check(-19).unwrap_err().to_string();
        assert!(enodev.contains("model-00047-of-00048.safetensors") && enodev.contains("byte 4096") && enodev.contains("No such device"), "{enodev}");
        let short = reqs[2].check(512).unwrap_err().to_string();
        assert!(short.contains("model-00047-of-00048.safetensors") && short.contains("byte 12288") && short.contains("short read of 512 bytes"), "{short}");
    }

    #[test]
    fn stalled_drive_names_file_drive_and_duration_and_retires_buffers() {
        use std::os::unix::fs::symlink;
        use std::os::unix::net::UnixStream;

        // 1. Verify Linux st_dev -> /sys/dev/block/<major>:<minor> -> /dev/<drive> resolution.
        let fake_sys = std::env::temp_dir().join(format!("honeypot-sysblock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fake_sys);
        std::fs::create_dir_all(&fake_sys).unwrap();
        let dev_nvme = (259u64 << 8) | 2u64; // major 259, minor 2
        symlink("../../devices/pci0000:00/nvme0/nvme0n1/nvme0n1p1", fake_sys.join("259:2")).unwrap();
        assert_eq!(drive_name_at(dev_nvme, &fake_sys), "/dev/nvme0n1p1");
        assert_eq!(drive_name_at(42, &fake_sys), "device 0:42");
        let _ = std::fs::remove_dir_all(&fake_sys);

        // 2. Deterministic stall test: read #0 completes, read #1 gives nothing for STALL_LIMIT (20 s).
        //    Must retire buffers (DMA still live) and name the stalled file (#1, not #0), drive, and 20.0 s.
        let dummy = File::open("/dev/null").unwrap();
        let reqs = [
            Read { file: &dummy, path: Path::new("/nvme0/model-00047-of-00048.safetensors"), offset: 4096, bytes: PAGE },
            Read { file: &dummy, path: Path::new("/nvme1/model-00048-of-00048.safetensors"), offset: 8192, bytes: PAGE },
        ];
        let (sq_head, cq_head, cq_tail) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
        let done0 = Reply { id: 0, result: PAGE as i32, flags: 0 };
        let (err, retire) = Ring::wait_and_collect(
            &reqs,
            &sq_head,
            2,
            &cq_head,
            &cq_tail,
            |_| Reply { ..done0 },
            |_| {
                sq_head.store(2, Ordering::Release);
                cq_tail.store(1, Ordering::Release);
                Ok(())
            },
            |_| Ok(false), // timed out after STALL_LIMIT
            STALL_LIMIT,
            |r| if r.offset == 8192 { "/dev/nvme1n1p1".into() } else { "/dev/nvme0n1p1".into() },
            || {},
        )
        .unwrap_err();
        assert!(retire, "stalled read still has live kernel DMA and must retire buffers");
        let msg = err.to_string();
        assert!(msg.contains("/nvme1/model-00048-of-00048.safetensors") && msg.contains("byte 8192"), "{msg}");
        assert!(msg.contains("/dev/nvme1n1p1") && msg.contains("20.0 s") && msg.contains("gave no row"), "{msg}");

        // 3. Real kernel io_uring + poll timeout on a silent stream (runs outside sandbox).
        let mut ring = match Ring::new() {
            Ok(ring) => ring,
            Err(e) if matches!(e.kind(), io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied) => {
                eprintln!("SKIP real-kernel stalled_drive check: {e}");
                return;
            }
            Err(e) => panic!("unexpected Ring::new error: {e}"),
        };
        let (_writer, reader) = UnixStream::pair().unwrap();
        let reader_file = File::from(OwnedFd::from(reader));
        let req = Read { file: &reader_file, path: Path::new("/nvme/model-00047-of-00048.safetensors"), offset: 0, bytes: PAGE };
        let start = Instant::now();
        let err = ring.read_with_limit(&[req], Duration::from_millis(60), || {}).unwrap_err().to_string();
        assert!(start.elapsed() >= Duration::from_millis(50), "timed out too early: {:?}", start.elapsed());
        assert!(err.contains("/nvme/model-00047-of-00048.safetensors") && err.contains("byte 0") && err.contains("gave no row for"), "{err}");
    }

    #[test]
    fn stalled_drive_sentence_beats_watch() {
        use std::os::unix::net::UnixStream;
        use std::process::Command;
        use units::{CardNo, LastRow, PieceNo};
        use watch::Watch;

        const WATCH_MS: u64 = 300;
        const RING_UNDER_MS: u64 = 200; // same 2:3 ratio as STALL_LIMIT (20 s) vs watch.late() (30 s)

        if let Ok(case) = std::env::var("HONEYPOT_RING_WATCH_CASE") {
            let w = Watch::start(1.try_into().unwrap(), 2.try_into().unwrap(), Duration::from_secs(60)).unwrap();
            assert!(
                STALL_LIMIT + Duration::from_secs(5) <= w.late(),
                "STALL_LIMIT ({STALL_LIMIT:?}) must stay well below watch.late() ({:?})",
                w.late()
            );
            let row = LastRow::default();
            w.fed_by(&row);
            // Enter Phase::Well just like a live server.
            let first = w.order(PieceNo(1), "start", w.late()).unwrap();
            first.done(CardNo(0), first.number()).unwrap();
            // Arm a real watch order and let 40 ms pass after the last row.came() before the stalled read starts.
            let _order = w.order(PieceNo(2), "read", Duration::from_millis(WATCH_MS)).unwrap();
            row.came();
            std::thread::sleep(Duration::from_millis(40));

            let (_writer, reader) = UnixStream::pair().unwrap();
            let reader_file = File::from(OwnedFd::from(reader));
            let req = Read { file: &reader_file, path: Path::new("/nvme/model-00047-of-00048.safetensors"), offset: 0, bytes: PAGE };
            let limit = Duration::from_millis(if case.ends_with("-equal") { WATCH_MS } else { RING_UNDER_MS });

            w.drive(CardNo(0), || {
                if case.starts_with("ring-") {
                    let mut ring = Ring::new().expect("real io_uring");
                    ring.read_with_limit(&[req], limit, || row.came()).expect("Engram read failed");
                } else {
                    const POLLIN: i16 = 1;
                    let fd = reader_file.as_raw_fd();
                    let (sq_head, cq_head, cq_tail) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
                    Ring::wait_and_collect(
                        &[req],
                        &sq_head,
                        1,
                        &cq_head,
                        &cq_tail,
                        |_| unreachable!(),
                        |_| {
                            sq_head.store(1, Ordering::Release);
                            Ok(())
                        },
                        |remaining| {
                            let ms = remaining.as_millis().clamp(1, c_int::MAX as u128) as c_int;
                            let mut pfd = PollFd { fd, events: POLLIN, revents: 0 };
                            // SAFETY: one valid PollFd for our own UnixStream descriptor.
                            let rc = unsafe { poll(&mut pfd, 1, ms) };
                            if rc < 0 { Err(io::Error::last_os_error()) } else { Ok(rc > 0) }
                        },
                        limit,
                        |r| drive_name(r.file),
                        || row.came(),
                    )
                    .map_err(|(err, _)| err)
                    .expect("Engram read failed");
                }
                Ok(())
            });
            unreachable!("watch must end the process on fault");
        }

        // Production constant check: STALL_LIMIT must stay well below watch.late() (30 s).
        assert!(STALL_LIMIT + Duration::from_secs(5) <= Duration::from_secs(30), "STALL_LIMIT ({STALL_LIMIT:?}) can lose the race to watch's 30 s order limit");

        let run_case = |case: &str| {
            let out = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "held::ring::tests::stalled_drive_sentence_beats_watch", "--nocapture"])
                .env("HONEYPOT_RING_WATCH_CASE", case)
                .output()
                .unwrap();
            (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
        };

        // Run both equal-limit (proves watch's generic 70 fault wins when limits match) and under-watch
        // (proves our drive-stall sentence wins with exit 76).
        let check_pair = |prefix: &str| {
            let (code, log) = run_case(&format!("{prefix}-equal"));
            assert_eq!(code, Some(70), "{prefix}-equal should lose to watch (exit 70): {log}");
            assert!(log.contains("HONEYPOT-FAULT 70") && log.contains("late after") && !log.contains("gave no row"), "{log}");

            let (code, log) = run_case(&format!("{prefix}-under"));
            assert_eq!(code, Some(76), "{prefix}-under must deliver drive-stall sentence before watch: {log}");
            assert!(log.contains("HONEYPOT-FAULT 76") && !log.contains("late after"), "{log}");
            assert!(
                log.contains("/nvme/model-00047-of-00048.safetensors")
                    && log.contains("byte 0")
                    && log.contains("gave no row for")
                    && log.contains("check drive health"),
                "{log}"
            );
        };

        check_pair("poll");
        match Ring::new() {
            Ok(_) => check_pair("ring"),
            Err(e) if matches!(e.kind(), io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied) => {
                eprintln!("SKIP real-kernel Ring in stalled_drive_sentence_beats_watch: {e}");
            }
            Err(e) => panic!("unexpected Ring::new error: {e}"),
        }
    }

    #[test]
    fn partial_submit_and_repeated_submit_eintr_do_not_stall_or_spin_forever() {
        let dummy = File::open("/dev/null").unwrap();
        let reqs = [
            Read { file: &dummy, path: Path::new("shard47"), offset: 0, bytes: PAGE },
            Read { file: &dummy, path: Path::new("shard48"), offset: PAGE, bytes: PAGE },
        ];

        // 1. io_uring_enter(2) may consume fewer than `to_submit` SQEs (e.g. 1 of 2).
        //    wait_and_collect must finish submitting all remaining SQEs before sleeping in wait_cq.
        let (sq_head, cq_head, cq_tail) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
        let replies = [
            Reply { id: 0, result: PAGE as i32, flags: 0 },
            Reply { id: 1, result: PAGE as i32, flags: 0 },
        ];
        let mut submits = Vec::new();
        let mut waited_with_unsubmitted = false;
        Ring::wait_and_collect(
            &reqs,
            &sq_head,
            2,
            &cq_head,
            &cq_tail,
            |idx| Reply { ..replies[idx as usize] },
            |submit| {
                submits.push(submit);
                // Consume only 1 SQE per enter call.
                let next = sq_head.load(Ordering::Acquire).wrapping_add(1);
                sq_head.store(next, Ordering::Release);
                Ok(())
            },
            |_| {
                if sq_head.load(Ordering::Acquire) != 2 {
                    waited_with_unsubmitted = true;
                }
                cq_tail.store(sq_head.load(Ordering::Acquire), Ordering::Release);
                Ok(true)
            },
            STALL_LIMIT,
            |_| "/dev/nvme0n1p1".into(),
            || {},
        )
        .unwrap();
        assert!(
            !waited_with_unsubmitted,
            "wait_cq slept while SQEs remained unsubmitted (submits={submits:?})"
        );

        // 2. Repeated EINTR from submit_sq must still respect `limit` instead of spinning forever.
        let (sq_head, cq_head, cq_tail) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
        let limit = Duration::from_millis(15);
        let started = Instant::now();
        let mut attempts = 0usize;
        let res = Ring::wait_and_collect(
            &reqs[..1],
            &sq_head,
            1,
            &cq_head,
            &cq_tail,
            |_| unreachable!(),
            |_| {
                attempts += 1;
                if started.elapsed() > limit * 4 {
                    // Break out so the failing test itself does not hang forever.
                    return Err(io::Error::other("submit EINTR loop ran past 4x limit"));
                }
                std::thread::sleep(Duration::from_millis(2));
                Err(io::Error::from_raw_os_error(4)) // EINTR
            },
            |_| unreachable!(),
            limit,
            |_| "/dev/nvme0n1p1".into(),
            || {},
        );
        let (err, retire) = res.expect_err("must time out when submit_sq returns EINTR past limit");
        assert!(retire && err.to_string().contains("gave no row"), "expected stall timeout after {attempts} attempts, got: {err}");

        // 3. A submit that makes zero progress (sq_head unchanged) ends the run at once with a clear error.
        let (sq_head, cq_head, cq_tail) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
        let mut zero_calls = 0usize;
        let (err, retire) = Ring::wait_and_collect(
            &reqs,
            &sq_head,
            2,
            &cq_head,
            &cq_tail,
            |_| unreachable!(),
            |_| {
                zero_calls += 1;
                Ok(())
            },
            |_| unreachable!(),
            STALL_LIMIT,
            |_| "/dev/nvme0n1p1".into(),
            || {},
        )
        .expect_err("zero-progress submit must fail at once");
        assert_eq!(zero_calls, 1);
        assert!(retire && err.to_string().contains("submitted 0 of 2 reads"), "{err}");
    }
}
