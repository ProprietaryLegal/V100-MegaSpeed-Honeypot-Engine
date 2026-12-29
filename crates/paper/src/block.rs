// SPDX-License-Identifier: Apache-2.0
//! Host memory for one paper card. Keep a single private address range
//! and substitute the pack's data pages inside it before exposing any bytes.
use crate::{check, range};
use model::Plan;
use pack::{Crc32c, Pack};
use std::{
    ffi::c_void,
    fs::File,
    io,
    ops::{Deref, DerefMut},
    os::fd::AsRawFd,
    path::Path,
    ptr, slice,
};

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

const READ_WRITE: i32 = 3;
const PRIVATE: i32 = 2;
const FIXED: i32 = 0x10;
const ANONYMOUS: i32 = 0x20;

pub(super) enum Block {
    Owned(Vec<u8>),
    File(Mapping),
}

pub(super) struct Mapping {
    base: *mut c_void,
    len: usize,
}

// SAFETY: one owner. The private mapping may be released on any thread.
unsafe impl Send for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the range belongs exclusively to this mapping until drop.
        let result = unsafe { munmap(self.base, self.len) };
        assert_eq!(result, 0, "unmap paper card: {}", io::Error::last_os_error());
    }
}

impl Deref for Block {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            // SAFETY: the card owns this initialized span, and the backing
            // file is immutable for its lifetime by Card::map's contract.
            Self::File(m) => unsafe { slice::from_raw_parts(m.base.cast(), m.len) },
        }
    }
}
impl DerefMut for Block {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(v) => v,
            // SAFETY: same span, exclusive borrow. Writes are copy-on-write.
            Self::File(m) => unsafe { slice::from_raw_parts_mut(m.base.cast(), m.len) },
        }
    }
}

impl Block {
    /// The pack must remain immutable until this block is dropped.
    pub(super) unsafe fn map(plan: &Plan, path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let fd = file.as_raw_fd();
        // The header and the mapping must refer to the same inode.
        let pack = Pack::open(format!("/proc/self/fd/{fd}")).map_err(|e| e.to_string())?;
        let spot = plan.weights;
        check(plan.here, spot)?;
        if plan.here > isize::MAX as u64 || spot.bytes != pack.head().data_bytes as u64 || !spot.at.is_multiple_of(pack::PAGE as u64) {
            return Err(format!("pack does not fit aligned weight span {spot:?}"));
        }
        let len = plan.here as usize;
        // SAFETY: reserve a fresh, zeroed span. No address is imposed.
        let base = unsafe { mmap(ptr::null_mut(), len, READ_WRITE, PRIVATE | ANONYMOUS, -1, 0) };
        if base as isize == -1 {
            return Err(io::Error::last_os_error().to_string());
        }
        let mapping = Mapping { base, len };
        if base.is_null() {
            return Err("null address for card".into());
        }
        let at = base.wrapping_add(spot.at as usize);
        // SAFETY: checked, page-aligned subrange of our own reservation.
        // No outstanding borrows. Pack checked the file extent on this fd.
        let data = unsafe { mmap(at, spot.bytes as usize, READ_WRITE, PRIVATE | FIXED, fd, pack.data_offset() as i64) };
        if data != at {
            return Err(io::Error::last_os_error().to_string());
        }
        let block = Self::File(mapping);
        let crc = Crc32c::new().map_err(|e| e.to_string())?;
        for (i, bytes) in block[range(spot)].chunks(pack::BLOCK).enumerate() {
            let actual = crc.checksum(bytes);
            let expected = pack.head().crc32c[i];
            if actual != expected {
                return Err(pack::BadBlock {
                    rank: pack.head().rank.index(),
                    block: i,
                    expected,
                    actual,
                }
                .to_string());
            }
        }
        Ok(block)
    }
}
