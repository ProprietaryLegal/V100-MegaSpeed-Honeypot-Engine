// SPDX-License-Identifier: Apache-2.0
//! Scales stay here. Codes come straight from the two unchanged pack files.
use super::{CODES, PIECE, ROW, SCALES, TABLES, Table, bad, needs, shard_name};
use crate::held::ring::{self, DEPTH, Read, Ring};
use pack::{Crc32c, PAGE, aligned, safetensors::Checkpoint};
use std::fs::File;
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, atomic::{AtomicUsize, Ordering}};
use units::{LastRow, Word};

const DIRECT: i32 = 0o40000;
const CACHED: usize = 1 << 20;
const QUEUES: usize = 2;
pub(super) const WRITE: usize = 6;
const _: () = assert!(DEPTH == 2 * WRITE * 24);

pub(super) const CACHE_BYTES: usize = CACHED * size_of::<Slot>();
pub(super) const BYTES: usize = (TABLES[0] + TABLES[1]) * SCALES
    + CACHE_BYTES + (QUEUES + 1) * ring::BYTES + DEPTH * ROW;
pub(super) const START: usize = PIECE + PAGE;

fn direct_error(err: io::Error) -> io::Error {
    if err.raw_os_error() == Some(22) {
        return io::Error::new(
            err.kind(),
            "filesystem refused direct reads (O_DIRECT, EINVAL): move or symlink both shards onto a filesystem that supports O_DIRECT (such as ext4 or xfs on NVMe) and pass --engram-dir DIR (or ENGRAM_DIR=DIR in deepseek.sh), or use --engram memory (or ENGRAM=memory in deepseek.sh)",
        );
    }
    err
}

fn open_direct(path: &Path) -> io::Result<File> {
    File::options().read(true).custom_flags(DIRECT).open(path).map_err(direct_error)
}

/// Verify O_DIRECT by trying: open the shard with O_DIRECT and read its first aligned page.
pub(super) fn probe_direct(path: &Path) -> io::Result<()> {
    let check = || -> io::Result<()> {
        let file = open_direct(path)?;
        let len = file.metadata()?.len() as usize;
        let mut raw = vec![0u8; 2 * PAGE];
        let buf = aligned(&mut raw, PAGE)?;
        let want = len.min(PAGE);
        let got = file.read_at(buf, 0).map_err(direct_error)?;
        if got < want {
            return Err(bad(format!("short direct read at byte 0: need {want} bytes, got {got}")));
        }
        Ok(())
    };
    check().map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

struct Shard {
    path: PathBuf,
    file: File,
    len: usize,
    codes: usize,
    scales: Vec<u8>,
}

impl Shard {
    fn open(dir: &Path, table: Table, sums: &mut &[u32], crc: Crc32c, scratch: &mut [u8]) -> io::Result<Self> {
        let path = dir.join(shard_name(47 + table.index()));
        let mut open = || {
            let head = Checkpoint::open(&path).map_err(|e| bad(format!("header at byte 0: {e}")))?;
            let codes = head.get(&table.name("weight"))?.extent;
            let scales = head.get(&table.name("scale"))?.extent;
            table.check([codes, scales])?;
            let file = open_direct(&path)?;
            let len = file.metadata()?.len() as usize;
            let pieces = len.div_ceil(PIECE);
            let Some((mine, rest)) = sums.split_at_checked(pieces) else {
                return Err(bad(format!("need {pieces} CRCs, have {}", sums.len())));
            };
            *sums = rest;
            let mut bytes = vec![0; scales.bytes];
            let span = scales.offset..scales.offset + scales.bytes;
            for (piece, &sum) in mine.iter().enumerate() {
                let at = piece * PIECE;
                let end = (at + PIECE).min(len);
                let (left, right) = (at.max(span.start), end.min(span.end));
                if piece != 0 && left >= right { continue; }
                let n = end - at;
                let got = file.read_at(&mut scratch[..n.next_multiple_of(PAGE)], at as u64)
                    .map_err(|e| {
                        let e = direct_error(e);
                        io::Error::new(e.kind(), format!("read at byte {at}: {e}"))
                    })?;
                if got != n {
                    return Err(bad(format!("at byte {at}: truncated shard, need {n} bytes, got {got}; verify with sha256sum and recopy")));
                }
                if crc.checksum(&scratch[..n]) != sum {
                    return Err(bad(format!("CRC mismatch at byte {at}: shard was changed or corrupted; verify with sha256sum and recopy from the checkpoint")));
                }
                if left < right {
                    bytes[left - span.start..right - span.start].copy_from_slice(&scratch[left - at..right - at]);
                }
            }
            if let Some(at) = bytes.iter().position(|&s| s == 255) {
                return Err(bad(format!("non-finite scale at byte {}", scales.offset + at)));
            }
            Ok((file, len, codes.offset, bytes))
        };
        let (file, len, codes, scales) = open().map_err(|e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Ok(Self { path, file, len, codes, scales })
    }

    /// Build an `O_DIRECT` read request covering the `CODES` bytes at `at`, clamping expected
    /// bytes at `self.len` so a non-4096-aligned shard EOF does not trigger a false short read.
    fn row_read(&self, at: usize) -> Read<'_> {
        let offset = at / PAGE * PAGE;
        let span = (at % PAGE + CODES).next_multiple_of(PAGE);
        let bytes = span.min(self.len.saturating_sub(offset));
        Read { file: &self.file, path: &self.path, offset, bytes }
    }
}

#[derive(Clone)]
struct Slot {
    tag: u32,
    codes: [u8; CODES],
}

#[derive(Clone, Copy)]
struct Key {
    table: Table,
    row: usize,
}
impl Key {
    fn tag(self) -> u32 {
        1 + self.row as u32 + ((self.table.index() as u32) << 30)
    }
    fn slot(self) -> usize {
        (self.tag().wrapping_mul(2654435769) >> (32 - CACHED.ilog2())) as usize
    }
}

struct Writer {
    ring: Ring,
    rows: Vec<u8>,
    last: Option<([Word; 3], [Word; WRITE], usize)>,
}

pub(super) struct Drive {
    files: [Shard; 2],
    cache: Mutex<Vec<Slot>>,
    writer: Mutex<Writer>,
    prompts: Vec<Mutex<Ring>>,
    next: AtomicUsize,
    row: LastRow,
}

impl Drive {
    /// `row`: whoever waits for the rows with a limit looks there.
    pub fn open(dir: &Path, mut sums: &[u32], crc: Crc32c, row: LastRow) -> io::Result<Self> {
        let ring = Ring::new()?;
        let prompts = (0..QUEUES).map(|_| Ring::new().map(Mutex::new)).collect::<io::Result<_>>()?;
        let mut buf = vec![0; START];
        let scratch = aligned(&mut buf, PIECE)?;
        let files = [
            Shard::open(dir, Table::BeforeOne, &mut sums, crc, scratch)?,
            Shard::open(dir, Table::BeforeFourteen, &mut sums, crc, scratch)?,
        ];
        if !sums.is_empty() { return Err(bad(format!("{} extra Engram CRCs", sums.len()))); }
        drop(buf);
        let mut rows = vec![0; DEPTH * ROW];
        crate::shelf::fault_pages(&mut rows);
        let writer = Writer { ring, rows, last: None };
        let mut cache = vec![Slot { tag: 0, codes: [0; CODES] }; CACHED];
        for slot in cache.iter_mut().step_by((PAGE / size_of::<Slot>()).max(1)) {
            // SAFETY: `slot.tag` is an aligned `u32` owned exclusively by `cache`.
            unsafe { std::ptr::write_volatile(&mut slot.tag, 0) };
        }
        Ok(Self { files, cache: Mutex::new(cache), writer: Mutex::new(writer), prompts, next: 0.into(), row })
    }

    /// Four ranks and both layers share one request. Include the past in
    /// its identity because the same drafts can follow different prompts.
    pub fn gather(&self, map: &[u32], table: Table, mut past: [Word; 3], words: &[Word], into: &mut [u8]) -> io::Result<()> {
        if words.len() <= WRITE {
            let Writer { ring, rows, last } = &mut *self.writer.lock().expect("one writer");
            let mut line = [Word(0); WRITE];
            line[..words.len()].copy_from_slice(words);
            let id = (past, line, words.len());
            if *last != Some(id) {
                *last = None;
                let mut keys = [None; DEPTH];
                for layer in [Table::BeforeOne, Table::BeforeFourteen] {
                    let start = layer.index() * words.len() * 24;
                    let mut history = past;
                    fill(map, layer, &mut history, words, &mut keys[start..]);
                }
                self.fetch(ring, &keys[..words.len() * 48], &mut rows[..2 * into.len()])?;
                *last = Some(id);
            }
            let offset = table.index() * into.len();
            into.copy_from_slice(&rows[offset..offset + into.len()]);
            return Ok(());
        }

        for (words, dest) in words.chunks(DEPTH / 24).zip(into.chunks_mut(DEPTH * ROW)) {
            let mut keys = [None; DEPTH];
            fill(map, table, &mut past, words, &mut keys);
            let queue = self.next.fetch_add(1, Ordering::Relaxed) % QUEUES;
            let mut ring = self.prompts[queue].lock().expect("one batch");
            self.fetch(&mut ring, &keys[..words.len() * 24], dest)?;
        }
        Ok(())
    }

    fn fetch(&self, ring: &mut Ring, keys: &[Option<Key>], dest: &mut [u8]) -> io::Result<()> {
        let mut reads = [Read { file: &self.files[0].file, path: &self.files[0].path, offset: 0, bytes: 0 }; DEPTH];
        let mut positions = [0; DEPTH];
        let mut n = 0;
        let cache = self.cache.lock().expect("code cache");
        for (i, (&key, row)) in keys.iter().zip(dest.chunks_exact_mut(ROW)).enumerate() {
            let Some(key) = key else { row.fill(0); continue };
            let file = &self.files[key.table.index()];
            row[CODES..].copy_from_slice(&file.scales[key.row * SCALES..][..SCALES]);
            let slot = &cache[key.slot()];
            if slot.tag == key.tag() {
                row[..CODES].copy_from_slice(&slot.codes);
            } else {
                let at = file.codes + key.row * CODES;
                reads[n] = file.row_read(at);
                positions[n] = i;
                n += 1;
            }
        }
        drop(cache);
        if n == 0 { return Ok(()); }
        let pages = ring.read_with(&reads[..n], || self.row.came())?;
        // Validate every returned row before writing to dest or cache so a poisoned row never escapes.
        for (i, &index) in positions[..n].iter().enumerate() {
            let key = keys[index].expect("a code row");
            let file = &self.files[key.table.index()];
            let at = file.codes + key.row * CODES;
            let codes = &ring::page(pages, i)[at % PAGE..][..CODES];
            check_codes(&file.path, at, key.row, codes)?;
        }
        let mut cache = self.cache.lock().expect("code cache");
        for (i, &index) in positions[..n].iter().enumerate() {
            let key = keys[index].expect("a code row");
            let file = &self.files[key.table.index()];
            let at = file.codes + key.row * CODES;
            let codes = &ring::page(pages, i)[at % PAGE..][..CODES];
            dest[index * ROW..][..CODES].copy_from_slice(codes);
            let slot = &mut cache[key.slot()];
            slot.codes.copy_from_slice(codes);
            slot.tag = key.tag();
        }
        Ok(())
    }
}

/// Both signs of E4M3FN NaN (0x7f, 0xff) would poison every later layer.
fn check_codes(path: &Path, at: usize, row: usize, codes: &[u8]) -> io::Result<()> {
    if let Some(col) = codes.iter().position(|x| x & 127 == 127) {
        return Err(bad(format!("{} at byte {}: non-finite code in row {row}", path.display(), at + col)));
    }
    Ok(())
}

fn fill(map: &[u32], table: Table, past: &mut [Word; 3], words: &[Word], keys: &mut [Option<Key>]) {
    for (&word, group) in words.iter().zip(keys.chunks_exact_mut(24)) {
        if let Some(rows) = needs(map, table, past, word) {
            group.copy_from_slice(&rows.map(|row| Some(Key { table, row })));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Real Engram shards 47 and 48 hold `TABLES[0]*256 + TABLES[0]*8` (`% 4096 == 2112`) and
    /// `TABLES[1]*256 + TABLES[1]*8` (`% 4096 == 2896`) bytes plus a ~200-byte safetensors header,
    /// so their file length is not a multiple of 4,096. Reading the final row(s) with `O_DIRECT`
    /// returns fewer than 4,096 bytes and must succeed, while a read beyond EOF must still fail.
    #[test]
    fn non_page_aligned_eof_direct_read() {
        assert_ne!((TABLES[0] * (CODES + SCALES)) % PAGE, 0);
        assert_ne!((TABLES[1] * (CODES + SCALES)) % PAGE, 0);

        let dir = std::env::temp_dir().join(format!("honeypot-drive-eof-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Test both a single-page EOF read (6,208 bytes: 4096 + 2112, same remainder as shard 47)
        // and a cross-page EOF read (5,000 bytes, row starting at byte 3,968 crossing 4,096).
        for (name, len, at) in [
            ("eof-single.bin", PAGE + 2112, PAGE + 2112 - CODES),
            ("eof-cross.bin", 5000, PAGE - 128),
        ] {
            let path = dir.join(name);
            let data: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) % 251) as u8).collect();
            {
                let mut f = File::create(&path).unwrap();
                f.write_all(&data).unwrap();
                f.sync_all().unwrap();
            }
            let file = File::options().read(true).custom_flags(DIRECT).open(&path).unwrap();
            let shard = Shard { path: path.clone(), file, len, codes: 0, scales: vec![] };
            let req = shard.row_read(at);
            assert_eq!(req.offset, at / PAGE * PAGE);
            assert_eq!(req.bytes, len - req.offset);
            assert_eq!(req.aligned_len(), (at % PAGE + CODES).next_multiple_of(PAGE));

            // Exercise real kernel O_DIRECT read on the non-4096-aligned file.
            let mut raw = vec![0u8; 3 * PAGE];
            let buf = aligned(&mut raw, req.aligned_len()).unwrap();
            let got = req.file.read_at(buf, req.offset as u64).unwrap();
            assert_eq!(got, len - req.offset);
            req.check(got as i32).unwrap();
            assert_eq!(&buf[at % PAGE..at % PAGE + CODES], &data[at..at + CODES]);

            // If io_uring is permitted in this environment, verify Ring::read end-to-end too.
            match Ring::new() {
                Ok(mut ring) => {
                    let pages = ring.read(&[req]).unwrap();
                    assert_eq!(&ring::page(pages, 0)[at % PAGE..at % PAGE + CODES], &data[at..at + CODES]);
                    // A read beyond EOF must still fail with a short read error.
                    let eof = len.next_multiple_of(PAGE);
                    let err = ring.read(&[Read { file: &shard.file, path: &shard.path, offset: eof, bytes: PAGE }]).unwrap_err();
                    assert!(err.to_string().contains("short read of 0 bytes"), "{err}");
                }
                Err(e) => {
                    // Sandboxed kernels may disallow io_uring_setup (ENOSYS/EPERM); report the skip explicitly.
                    let msg = e.to_string();
                    assert!(msg.contains("ENOSYS") || msg.contains("Function not implemented") || msg.contains("Operation not permitted") || msg.contains("seccomp"), "unexpected Ring::new error: {msg}");
                    eprintln!("SKIP real-kernel Ring::read check in non_page_aligned_eof_direct_read: {msg}");
                }
            }
            // Truncation / beyond-EOF must always fail `check`.
            let beyond = Read { file: &shard.file, path: &shard.path, offset: len.next_multiple_of(PAGE), bytes: PAGE };
            let err = beyond.check(0).unwrap_err();
            assert!(err.to_string().contains("short read of 0 bytes"), "{err}");
            std::fs::remove_file(&path).unwrap();
        }
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn direct_io_refusal_explains_cause_and_cure() {
        // procfs genuinely rejects O_DIRECT with EINVAL on Linux without guessing by filesystem name.
        let proc_file = Path::new("/proc/self/stat");
        let err = probe_direct(proc_file).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("/proc/self/stat") && msg.contains("O_DIRECT") && msg.contains("EINVAL"), "{msg}");
        assert!(msg.contains("--engram-dir") && msg.contains("ENGRAM_DIR=DIR") && msg.contains("--engram memory") && msg.contains("ENGRAM=memory"), "{msg}");

        // EINVAL on read_at (some filesystems accept O_DIRECT on open and fail on first read) gets the same explanation.
        let read_err = direct_error(io::Error::from_raw_os_error(22)).to_string();
        assert!(read_err.contains("O_DIRECT") && read_err.contains("--engram-dir"), "{read_err}");

        // A regular file on a filesystem that supports O_DIRECT passes the real probe.
        let path = std::env::temp_dir().join(format!("honeypot-direct-ok-{}", std::process::id()));
        std::fs::write(&path, vec![0x55u8; PAGE + 123]).unwrap();
        probe_direct(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn mid_serving_truncation_and_nan_code_name_file_and_exact_byte() {
        // Real O_DIRECT read after file is truncated mid-serving produces a short read naming file and byte.
        let path = std::env::temp_dir().join(format!("honeypot-trunc-mid-{}", std::process::id()));
        std::fs::write(&path, vec![0x38u8; 3 * PAGE]).unwrap();
        let file = open_direct(&path).unwrap();
        let shard = Shard { path: path.clone(), file, len: 3 * PAGE, codes: 0, scales: vec![] };
        // Truncate while open (as if the drive lost sectors or file was shortened).
        File::options().write(true).open(&path).unwrap().set_len(PAGE as u64).unwrap();
        let req = shard.row_read(2 * PAGE);
        let mut raw = vec![0u8; 2 * PAGE];
        let buf = aligned(&mut raw, PAGE).unwrap();
        let got = req.file.read_at(buf, req.offset as u64).unwrap();
        let err = req.check(got as i32).unwrap_err().to_string();
        assert!(err.contains(&path.display().to_string()) && err.contains(&format!("byte {}", 2 * PAGE)) && err.contains("short read of 0 bytes"), "{err}");
        std::fs::remove_file(&path).unwrap();

        // Both signs of E4M3FN NaN (0x7f, 0xff) name file, exact byte offset, and row.
        for nan in [0x7fu8, 0xffu8] {
            let mut row = [0x38u8; CODES];
            row[17] = nan;
            let err = check_codes(Path::new("/nvme/model-00047-of-00048.safetensors"), 4096, 42, &row).unwrap_err().to_string();
            assert!(err.contains("model-00047-of-00048.safetensors") && err.contains("byte 4113") && err.contains("row 42"), "{err}");
        }
    }
}
