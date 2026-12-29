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
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel};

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

    /// Bytes of the image from `offset` on, wherever they lie. Their checksums are not looked at.
    pub(crate) fn read_at(&self, offset: usize, target: &mut [u8]) -> Result<()> {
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

impl<'a> Blocks<'a> {
    /// Stop readers before outstanding blocks are dropped. A failed transfer may still be reading them.
    pub fn cancel(&mut self) {
        self.slots.clear();
        self.next = self.bytes.div_ceil(BLOCK);
    }

    /// The next block if it is read by now, and its buffer had come back for that. None also behind the last one.
    pub fn ready(&mut self) -> Option<Result<Block<'a>>> {
        let slot = self.slot()?;
        if Rc::weak_count(&slot.back) != 0 {
            return None;
        }
        let read = match slot.ready.try_recv() {
            Err(TryRecvError::Empty) => return None,
            read => read.map_err(wrong),
        };
        Some(self.hand_out(read))
    }

    fn slot(&self) -> Option<&Slot<'a>> {
        (self.next < self.bytes.div_ceil(BLOCK)).then(|| &self.slots[self.next % self.slots.len()])
    }

    fn hand_out(&mut self, read: Result<Result<&'a mut [u8]>>) -> Result<Block<'a>> {
        let storage = read.and_then(|result| result).inspect_err(|_| self.cancel())?;
        let (index, total) = (self.next, self.bytes.div_ceil(BLOCK));
        let back = &self.slots[index % self.slots.len()].back;
        let back = if index + self.slots.len() < total { Rc::downgrade(back) } else { Weak::new() };
        let offset = index * BLOCK;
        self.next += 1;
        Ok(Block { offset, storage, length: BLOCK.min(self.bytes - offset), back })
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
        let slot = self.slot()?;
        if Rc::weak_count(&slot.back) != 0 {
            let (index, previous) = (self.next, self.next - self.slots.len());
            self.cancel();
            return Some(Err(invalid(format!(
                "release block {previous} before requesting block {index}"
            ))));
        }
        let read = slot.ready.recv().map_err(wrong);
        Some(self.hand_out(read))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Five blocks and a half, each filled with its own number.
    #[test]
    fn a_thread_that_looks_now_and_then_gets_every_block_once_and_in_order() {
        let path = std::env::temp_dir().join(format!("honeypot-blocks-{}", std::process::id()));
        let data: Vec<u8> = (0..11 * BLOCK / 2).map(|i| (i / BLOCK) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let (file, crc) = (File::open(&path).unwrap(), Crc32c::new().unwrap());
        std::fs::remove_file(&path).unwrap();
        let none = || String::new();
        let head = Head {
            family: none(), sizes: Default::default(), rank: crate::Rank::new(0, 1).unwrap(), drafter: None, pictures: false, tokenizer: none(), chat_form: none(),
            fingerprint: none(), tensors: vec![], data_bytes: data.len(), crc32c: data.chunks(BLOCK).map(|block| crc.checksum(block)).collect(),
        };
        let pack = Pack { file, head, start: 0, crc };
        let mut storage = [(); 3].map(|_| vec![0u8; BLOCK + PAGE]);
        let mut buffers = storage.iter_mut().map(|s| aligned(s, BLOCK)).collect::<Result<Vec<_>>>().unwrap();
        pack.with_blocks(2, &mut buffers, |blocks| {
            fn look<'a>(blocks: &mut Blocks<'a>) -> Result<Block<'a>> {
                loop {
                    if let Some(block) = blocks.ready() { break block }
                }
            }
            let right = |block: &Block, index: usize| {
                let bytes = if index == 5 { BLOCK / 2 } else { BLOCK };
                assert_eq!((block.offset, block.bytes()), (index * BLOCK, &vec![index as u8; bytes][..]));
            };
            let first = look(blocks)?;
            right(&first, 0);
            (1..3).for_each(|index| right(&look(blocks).unwrap(), index));
            // The fourth goes where the first still lies: nothing is ready, however long one looks.
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(blocks.ready().is_none());
            right(&first, 0);
            drop(first);
            (3..5).for_each(|index| right(&look(blocks).unwrap(), index));
            // Whoever then waits gets the rest.
            right(&blocks.next().unwrap()?, 5);
            assert!(blocks.ready().is_none() && blocks.next().is_none());
            Ok(())
        }).unwrap();
    }

    #[test]
    fn castagnoli_check_values() {
        let crc = Crc32c::new().unwrap();
        assert_eq!(crc.checksum(b"123456789"), 0xe3069283);
        assert_eq!(crc.checksum(&[0u8; 32]), 0x8a9136aa);
        assert_eq!(crc.checksum(&[0xff; 32]), 0x62a8ab43);
    }
}
