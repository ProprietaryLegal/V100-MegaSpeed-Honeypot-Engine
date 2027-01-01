// SPDX-License-Identifier: Apache-2.0
//! Reads into the host buffers the caller shares with its card. Through the system's file cache: at the next start the file is often still there, and then the drive is not
//! waited for. MEASURED for 17.5 GB with eight readers, 2026-12-29: from the cache 0.6 s; from an NVMe drive 3.1 s, and past the cache 2.5 at every start, 57 while another
//! program read from the drive.
use crate::format::{BLOCK, Head, MAGIC, PREFIX, VERSION, head_bytes};
use crate::{invalid, wrong};
use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
use std::fs::File;
use std::io::{self, Result};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::rc::{Rc, Weak};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

pub(crate) const DIRECT: i32 = 0o40000; // Linux O_DIRECT on x86-64
pub const PAGE: usize = 4096;

/// The only way to construct a hardware checksummer checks this host first.
#[derive(Copy, Clone)]
pub struct Crc32c(());

impl Crc32c {
    pub fn new() -> Result<Self> {
        if !is_x86_feature_detected!("sse4.2") {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "CRC-32C requires SSE4.2"));
        }
        Ok(Self(()))
    }

    pub fn checksum(self, data: &[u8]) -> u32 {
        #[target_feature(enable = "sse4.2")]
        fn crc(bytes: &[u8]) -> u32 {
            let (words, tail) = bytes.as_chunks::<8>();
            let mut sum = u32::MAX as u64;
            for word in words {
                sum = _mm_crc32_u64(sum, u64::from_le_bytes(*word));
            }
            let mut sum = sum as u32;
            for &byte in tail {
                sum = _mm_crc32_u8(sum, byte);
            }
            !sum
        }
        // SAFETY: Crc32c::new proves SSE4.2 is available. The card buffer is
        // borrowed for the whole calculation, before it is handed to the caller.
        unsafe { crc(data) }
    }
}

/// Select a page-aligned window of a caller allocation. Allow PAGE-1 extra bytes.
pub fn aligned(storage: &mut [u8], len: usize) -> Result<&mut [u8]> {
    let offset = storage.as_ptr().align_offset(PAGE);
    storage.get_mut(offset..).and_then(|s| s.get_mut(..len)).ok_or_else(|| invalid("buffer too short after alignment"))
}

#[derive(Debug)]
pub struct BadBlock {
    pub rank: usize,
    pub block: usize,
    pub expected: u32,
    pub actual: u32,
}

impl std::fmt::Display for BadBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "card {} block {} CRC-32C {:08x}, expected {:08x}", self.rank, self.block, self.actual, self.expected)
    }
}
impl std::error::Error for BadBlock {}

pub struct Pack {
    file: File,
    head: Head,
    start: usize,
    crc: Crc32c,
}

impl Pack {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let crc = Crc32c::new()?;
        let file = File::open(path)?;
        let size = usize::try_from(file.metadata()?.len()).map_err(wrong)?;
        let mut page = [0u8; PAGE];
        file.read_exact_at(&mut page, 0)?;
        if &page[..8] != MAGIC || page[8..12] != VERSION.to_le_bytes() || page[20..24] != [0; 4] {
            return Err(invalid("invalid pack magic, version or reserved bytes"));
        }
        let length = u32::from_le_bytes(page[12..16].try_into().unwrap()) as usize;
        let expected = u32::from_le_bytes(page[16..20].try_into().unwrap());
        let start = head_bytes(length)?;
        if start >= size {
            return Err(invalid("short pack"));
        }
        let mut raw = vec![0; start];
        file.read_exact_at(&mut raw, 0)?;
        let json = &raw[PREFIX..PREFIX + length];
        if crc.checksum(json) != expected || raw[PREFIX + length..].iter().any(|&b| b != 0) {
            return Err(invalid("damaged pack head or padding"));
        }
        let head = Head::parse(json)?;
        if head.data_bytes != size - start {
            return Err(invalid("pack length disagrees with head"));
        }
        Ok(Self { file, head, start, crc })
    }

    pub fn head(&self) -> &Head {
        &self.head
    }
    pub fn data_offset(&self) -> usize {
        self.start
    }

    fn read(&self, index: usize, storage: &mut [u8]) -> Result<()> {
        let offset = index * BLOCK;
        let bytes = &mut storage[..BLOCK.min(self.head.data_bytes - offset)];
        let rank = self.head.rank.index();
        self.file.read_exact_at(bytes, (self.start + offset) as u64)
            .map_err(|e| io::Error::new(e.kind(), format!("card {rank} block {index} read failed: {e}")))?;
        let expected = self.head.crc32c[index];
        let actual = self.crc.checksum(bytes);
        if expected != actual {
            return Err(io::Error::new(io::ErrorKind::InvalidData, BadBlock { rank, block: index, expected, actual }));
        }
        Ok(())
    }

    /// The bytes of one weight. Every block that holds some of them is checked whole.
    pub fn weight(&self, name: &str) -> Result<Vec<u8>> {
        let weight = self.head.weight(name)?;
        let mut bytes = vec![0; weight.bytes];
        self.read_checked(weight.offset, &mut bytes)?;
        Ok(bytes)
    }

    /// Bytes of the image from `offset` on, with every block that holds some of them checked whole.
    pub fn read_checked(&self, offset: usize, target: &mut [u8]) -> Result<()> {
        let end = offset.checked_add(target.len()).filter(|&end| end <= self.head.data_bytes)
            .ok_or_else(|| invalid("read past end of pack data"))?;
        if target.is_empty() {
            return Ok(());
        }
        let mut scratch = Vec::new();
        for index in offset / BLOCK..end.div_ceil(BLOCK) {
            let at = index * BLOCK;
            let take = offset.saturating_sub(at)..BLOCK.min(end - at);
            let dst = &mut target[at + take.start - offset..at + take.end - offset];
            let block_len = BLOCK.min(self.head.data_bytes - at);
            if take.start == 0 && take.end == block_len {
                self.read(index, dst)?;
            } else {
                scratch.resize(BLOCK, 0);
                self.read(index, &mut scratch)?;
                dst.copy_from_slice(&scratch[take]);
            }
        }
        Ok(())
    }

    /// Bytes of the image from `offset` on, wherever they lie. Their checksums are not looked at.
    pub fn read_at(&self, offset: usize, target: &mut [u8]) -> Result<()> {
        self.file.read_exact_at(target, (self.start + offset) as u64)
    }

    /// Supply at least one aligned 4 MiB buffer per reader. Extra buffers
    /// allow read-ahead while a previous transfer finishes. Consume in order.
    /// Drop a block only after the transfer has finished. Holding it through
    /// another turn of its slot is an error. Stopping early cancels the readers.
    pub fn with_blocks<T>(
        &self,
        readers: usize,
        buffers: &mut [&mut [u8]],
        consume: impl FnOnce(&mut Blocks<'_>) -> Result<T>,
    ) -> Result<T> {
        if readers == 0 || readers > buffers.len() {
            return Err(invalid("need at least one buffer per reader"));
        }
        if buffers.iter().any(|b| b.len() != BLOCK || b.as_ptr().align_offset(PAGE) != 0) {
            return Err(invalid("need page-aligned buffers of exactly 4 MiB"));
        }
        let total = self.head.crc32c.len();
        let count = buffers.len().min(total);
        std::thread::scope(|scope| {
            let mut slots = Vec::with_capacity(count);
            let mut queues = (0..readers.min(count)).map(|_| Vec::new()).collect::<Vec<_>>();
            for (first, storage) in buffers.iter_mut().take(count).enumerate() {
                let (back, free) = sync_channel::<&mut [u8]>(1);
                let (send, ready) = sync_channel(1);
                back.send(&mut **storage).map_err(wrong)?;
                queues[first % readers].push((first, free, send));
                slots.push(Slot { back: Rc::new(back), ready });
            }
            for queue in queues {
                scope.spawn(move || {
                    for base in (0..total).step_by(count) {
                        for (slot, free, send) in &queue {
                            let index = base + slot;
                            if index >= total {
                                return;
                            }
                            let Ok(buffer) = free.recv() else { return }; // consumer stopped
                            let result = self.read(index, buffer).map(|()| buffer);
                            let failed = result.is_err();
                            if send.send(result).is_err() || failed {
                                return;
                            }
                        }
                    }
                });
            }
            let mut blocks = Blocks { slots, next: 0, bytes: self.head.data_bytes };
            consume(&mut blocks)
        })
    }
}

struct Slot<'a> {
    back: Rc<SyncSender<&'a mut [u8]>>,
    ready: Receiver<Result<&'a mut [u8]>>,
}

pub struct Blocks<'a> {
    slots: Vec<Slot<'a>>,
    next: usize,
    bytes: usize,
}

impl Blocks<'_> {
    /// Stop readers before outstanding blocks are dropped. A failed transfer may still be reading them.
    pub fn cancel(&mut self) {
        self.slots.clear();
        self.next = self.bytes.div_ceil(BLOCK);
    }
}

pub struct Block<'a> {
    /// Destination within the weight allocation on this card.
    pub offset: usize,
    storage: &'a mut [u8],
    length: usize,
    back: Weak<SyncSender<&'a mut [u8]>>,
}

impl Block<'_> {
    pub fn bytes(&self) -> &[u8] {
        &self.storage[..self.length]
    }
}

impl Drop for Block<'_> {
    fn drop(&mut self) {
        if let Some(back) = self.back.upgrade() {
            // If a read ahead of us already failed the receiver is gone.
            // Its error is queued on the failed slot for next().
            drop(back.send(std::mem::take(&mut self.storage)));
        }
    }
}

impl<'a> Iterator for Blocks<'a> {
    type Item = Result<Block<'a>>;
    fn next(&mut self) -> Option<Self::Item> {
        let total = self.bytes.div_ceil(BLOCK);
        let index = self.next;
        if index >= total {
            return None;
        }
        let slot = &self.slots[index % self.slots.len()];
        if Rc::weak_count(&slot.back) != 0 {
            let previous = index - self.slots.len();
            self.cancel();
            return Some(Err(invalid(format!(
                "release block {previous} before requesting block {index}"
            ))));
        }
        let storage = match slot.ready.recv().map_err(wrong).and_then(|result| result) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.cancel();
                return Some(Err(error));
            }
        };
        self.next = index + 1;
        let offset = index * BLOCK;
        let back = if index + self.slots.len() < total { Rc::downgrade(&slot.back) } else { Weak::new() };
        Some(Ok(Block { offset, storage, length: BLOCK.min(self.bytes - offset), back }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn castagnoli_check_values() {
        let crc = Crc32c::new().unwrap();
        assert_eq!(crc.checksum(b"123456789"), 0xe3069283);
        assert_eq!(crc.checksum(&[0u8; 32]), 0x8a9136aa);
        assert_eq!(crc.checksum(&[0xff; 32]), 0x62a8ab43);
    }

    #[test]
    fn read_checked_verifies_full_and_straddling_blocks() {
        use crate::format::{Layout, Rank, Weight};
        use std::os::unix::fs::FileExt;
        let crc = Crc32c::new().unwrap();
        // Two 4 MiB blocks (8 MiB total): a read of 4 MiB + 1 MiB covers block 0 whole and straddles block 1.
        let data_bytes = 2 * BLOCK;
        let mut b0 = vec![0u8; BLOCK];
        let mut b1 = vec![0u8; BLOCK];
        b0[0] = 0x11;
        b0[BLOCK - 1] = 0x22;
        b1[0] = 0x33;
        b1[1024] = 0x44;
        b1[BLOCK - 1] = 0x55; // past the target slice, still inside block 1
        let mut sizes = json::Object::default();
        sizes.set("n", 1);
        let head = Head {
            family: "test".into(),
            sizes,
            rank: Rank::new(0, 8).unwrap(),
            drafter: None,
            pictures: false,
            tokenizer: "tok.json".into(),
            chat_form: "chat".into(),
            fingerprint: "0".repeat(64),
            data_bytes,
            crc32c: vec![crc.checksum(&b0), crc.checksum(&b1)],
            tensors: vec![
                Weight { name: "embed.weight".into(), layout: Layout::Native, shape: vec![BLOCK + (1 << 20)], offset: 0, bytes: BLOCK + (1 << 20) },
                Weight { name: "tail.weight".into(), layout: Layout::Native, shape: vec![BLOCK - (1 << 20)], offset: BLOCK + (1 << 20), bytes: BLOCK - (1 << 20) },
            ],
        };
        let raw = head.json().to_string().into_bytes();
        let start = head_bytes(raw.len()).unwrap();
        let dir = std::env::temp_dir().join(format!("honeypot-read-checked-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rank0.hpk");
        let file = File::create(&path).unwrap();
        let mut prefix = [0u8; PREFIX];
        prefix[..8].copy_from_slice(MAGIC);
        prefix[8..12].copy_from_slice(&VERSION.to_le_bytes());
        prefix[12..16].copy_from_slice(&(raw.len() as u32).to_le_bytes());
        prefix[16..20].copy_from_slice(&crc.checksum(&raw).to_le_bytes());
        file.write_all_at(&prefix, 0).unwrap();
        file.write_all_at(&raw, PREFIX as u64).unwrap();
        file.write_all_at(&b0, start as u64).unwrap();
        file.write_all_at(&b1, (start + BLOCK) as u64).unwrap();
        file.set_len((start + data_bytes) as u64).unwrap();
        drop(file);

        let pack = Pack::open(&path).unwrap();
        let mut out = vec![0u8; BLOCK + (1 << 20)];
        pack.read_checked(0, &mut out).unwrap();
        assert_eq!((out[0], out[BLOCK - 1], out[BLOCK], out[BLOCK + 1024]), (0x11, 0x22, 0x33, 0x44));

        // Flip a byte inside block 0 (full block): caught with BadBlock.
        let damaged = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        damaged.write_all_at(&[0x10], start as u64).unwrap();
        let err = pack.read_checked(0, &mut out).unwrap_err();
        let bad = err.into_inner().unwrap().downcast::<BadBlock>().unwrap();
        assert_eq!((bad.rank, bad.block), (0, 0));

        // Restore block 0, flip a byte in the tail of straddling block 1 past target.len(): still caught whole.
        damaged.write_all_at(&[0x11], start as u64).unwrap();
        damaged.write_all_at(&[0x54], (start + 2 * BLOCK - 1) as u64).unwrap();
        let err = pack.read_checked(0, &mut out).unwrap_err();
        let bad = err.into_inner().unwrap().downcast::<BadBlock>().unwrap();
        assert_eq!((bad.rank, bad.block), (0, 1));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn read_checked_handles_short_last_block_whole_and_partial() {
        use crate::format::{Layout, Rank, STEP, Weight};
        use std::os::unix::fs::FileExt;
        let crc = Crc32c::new().unwrap();
        // One full 4 MiB block plus a short 2 MiB last block (STEP < BLOCK).
        let short = STEP;
        assert!(short < BLOCK);
        let data_bytes = BLOCK + short;
        let mut b0 = vec![0u8; BLOCK];
        let mut b1 = vec![0u8; short];
        b0[0] = 0xa1;
        b0[BLOCK - 1] = 0xa2;
        b1[0] = 0xb1;
        b1[1024] = 0xb2;
        b1[short - 1] = 0xb3;
        let mut sizes = json::Object::default();
        sizes.set("n", 1);
        let head = Head {
            family: "test".into(),
            sizes,
            rank: Rank::new(0, 8).unwrap(),
            drafter: None,
            pictures: false,
            tokenizer: "tok.json".into(),
            chat_form: "chat".into(),
            fingerprint: "0".repeat(64),
            data_bytes,
            crc32c: vec![crc.checksum(&b0), crc.checksum(&b1)],
            tensors: vec![Weight { name: "embed.weight".into(), layout: Layout::Native, shape: vec![data_bytes], offset: 0, bytes: data_bytes }],
        };
        let raw = head.json().to_string().into_bytes();
        let start = head_bytes(raw.len()).unwrap();
        let dir = std::env::temp_dir().join(format!("honeypot-read-checked-short-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rank0.hpk");
        let file = File::create(&path).unwrap();
        let mut prefix = [0u8; PREFIX];
        prefix[..8].copy_from_slice(MAGIC);
        prefix[8..12].copy_from_slice(&VERSION.to_le_bytes());
        prefix[12..16].copy_from_slice(&(raw.len() as u32).to_le_bytes());
        prefix[16..20].copy_from_slice(&crc.checksum(&raw).to_le_bytes());
        file.write_all_at(&prefix, 0).unwrap();
        file.write_all_at(&raw, PREFIX as u64).unwrap();
        file.write_all_at(&b0, start as u64).unwrap();
        file.write_all_at(&b1, (start + BLOCK) as u64).unwrap();
        file.set_len((start + data_bytes) as u64).unwrap();
        drop(file);

        let pack = Pack::open(&path).unwrap();

        // 1. Whole short last block (from 0 across block 0 + short block 1, and block 1 alone).
        let mut all = vec![0u8; data_bytes];
        pack.read_checked(0, &mut all).unwrap();
        assert_eq!((all[0], all[BLOCK - 1], all[BLOCK], all[BLOCK + 1024], all[data_bytes - 1]), (0xa1, 0xa2, 0xb1, 0xb2, 0xb3));
        let mut whole_short = vec![0u8; short];
        pack.read_checked(BLOCK, &mut whole_short).unwrap();
        assert_eq!((whole_short[0], whole_short[1024], whole_short[short - 1]), (0xb1, 0xb2, 0xb3));

        // 2. Partial read ending inside the short last block (both spanning block 0->1 and inside block 1).
        let mut span_part = vec![0u8; BLOCK + 2048];
        pack.read_checked(0, &mut span_part).unwrap();
        assert_eq!((span_part[0], span_part[BLOCK], span_part[BLOCK + 1024]), (0xa1, 0xb1, 0xb2));
        let mut tail_part = vec![0u8; 4096];
        pack.read_checked(BLOCK + 512, &mut tail_part).unwrap();
        assert_eq!(tail_part[512], 0xb2);

        // 3. Past EOF is refused.
        let mut over = vec![0u8; short + 1];
        assert!(pack.read_checked(BLOCK, &mut over).is_err());

        // 4. Flipping the final byte of the short last block is caught by both whole and partial reads.
        let damaged = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        damaged.write_all_at(&[0xb2], (start + data_bytes - 1) as u64).unwrap();
        for (off, buf) in [(BLOCK, &mut whole_short[..]), (0, &mut span_part[..]), (BLOCK + 512, &mut tail_part[..])] {
            let err = pack.read_checked(off, buf).unwrap_err();
            let bad = err.into_inner().unwrap().downcast::<BadBlock>().unwrap();
            assert_eq!((bad.rank, bad.block), (0, 1));
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
