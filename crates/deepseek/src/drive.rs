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

struct Shard {
    path: PathBuf,
    file: File,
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
            let file = File::options().read(true).custom_flags(DIRECT).open(&path)?;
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
                    .map_err(|e| io::Error::new(e.kind(), format!("read at byte {at}: {e}")))?;
                if got != n { return Err(bad(format!("at byte {at}: need {n} bytes, got {got}"))); }
                if crc.checksum(&scratch[..n]) != sum { return Err(bad(format!("CRC mismatch at byte {at}"))); }
                if left < right {
                    bytes[left - span.start..right - span.start].copy_from_slice(&scratch[left - at..right - at]);
                }
            }
            if let Some(at) = bytes.iter().position(|&s| s == 255) {
                return Err(bad(format!("non-finite scale at byte {}", scales.offset + at)));
            }
            Ok((file, codes.offset, bytes))
        };
        let (file, codes, scales) = open().map_err(|e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Ok(Self { path, file, codes, scales })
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
        let writer = Writer { ring, rows: vec![0; DEPTH * ROW], last: None };
        let cache = vec![Slot { tag: 0, codes: [0; CODES] }; CACHED];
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
                let bytes = (at % PAGE + CODES).next_multiple_of(PAGE);
                reads[n] = Read { file: &file.file, path: &file.path, offset: at / PAGE * PAGE, bytes };
                positions[n] = i;
                n += 1;
            }
        }
        drop(cache);
        if n == 0 { return Ok(()); }
        let pages = ring.read(&reads[..n])?;
        self.row.came();
        let mut cache = self.cache.lock().expect("code cache");
        for (i, &index) in positions[..n].iter().enumerate() {
            let key = keys[index].expect("a code row");
            let file = &self.files[key.table.index()];
            let at = file.codes + key.row * CODES;
            let codes = &ring::page(pages, i)[at % PAGE..][..CODES];
            // Both signs of E4M3FN NaN would poison every later layer.
            if codes.iter().any(|x| x & 127 == 127) {
                return Err(bad(format!("{} at byte {at}: non-finite code in row {}", file.path.display(), key.row)));
            }
            dest[index * ROW..][..CODES].copy_from_slice(codes);
            let slot = &mut cache[key.slot()];
            slot.codes.copy_from_slice(codes);
            slot.tag = key.tag();
        }
        Ok(())
    }
}

fn fill(map: &[u32], table: Table, past: &mut [Word; 3], words: &[Word], keys: &mut [Option<Key>]) {
    for (&word, group) in words.iter().zip(keys.chunks_exact_mut(24)) {
        if let Some(rows) = needs(map, table, past, word) {
            group.copy_from_slice(&rows.map(|row| Some(Key { table, row })));
        }
    }
}
