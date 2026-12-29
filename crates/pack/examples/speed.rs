// SPDX-License-Identifier: Apache-2.0
//! Compare the loader with matched reads of the same file past the system's file cache, then time
//! the CPU instruction on one real 4 MiB block resident in host memory.
use pack::{BLOCK, Crc32c, PAGE, Pack, aligned};
use std::fs::OpenOptions;
use std::hint::black_box;
use std::io::Result;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::time::Instant;

fn report(start: Instant, bytes: usize, label: &str) {
    let seconds = start.elapsed().as_secs_f64();
    println!("{label}: {bytes} bytes in {seconds:.4} s, {:.3} GB/s", bytes as f64 / seconds / 1e9);
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let [_, path, workers] = args.as_slice() else { panic!("speed FILE READERS") };
    let threads = workers.parse::<usize>().expect("reader count");
    assert!((1..=std::thread::available_parallelism()?.get()).contains(&threads));
    let pack = Pack::open(path)?;
    let size = pack.head().data_bytes;
    assert!(size >= BLOCK);
    let file = OpenOptions::new().read(true).custom_flags(0o40000).open(path)?;
    let mut allocations = (0..3 * threads).map(|_| vec![0u8; BLOCK + PAGE - 1]).collect::<Vec<_>>();
    let mut buffers = allocations.iter_mut().map(|b| aligned(b, BLOCK)).collect::<Result<Vec<_>>>()?;
    let start = pack.data_offset();
    let raw = |buffers: &mut [&mut [u8]]| {
        let now = Instant::now();
        std::thread::scope(|scope| {
            for (id, buf) in buffers.iter_mut().take(threads).enumerate() {
                let f = &file;
                scope.spawn(move || {
                    for i in (id..size.div_ceil(BLOCK)).step_by(threads) {
                        let n = BLOCK.min(size - i * BLOCK);
                        let read = f.read_at(&mut buf[..n], (start + i * BLOCK) as u64).expect("direct drive read");
                        assert_eq!(read, n);
                    }
                });
            }
        });
        report(now, size, "raw direct reads");
    };
    let checked = |buffers: &mut [&mut [u8]]| -> Result<()> {
        let now = Instant::now();
        let mut seen = 0;
        pack.with_blocks(threads, buffers, |blocks| {
            for part in blocks {
                let block = part?;
                assert_eq!(block.offset, seen);
                seen += black_box(block.bytes()).len();
            }
            Ok(())
        })?;
        assert_eq!(seen, size);
        report(now, seen, "the loader: in order, through the file cache, with CRC-32C");
        Ok(())
    };
    // Reverse the order in the second pair to expose drift on a shared drive.
    raw(&mut buffers);
    checked(&mut buffers)?;
    checked(&mut buffers)?;
    raw(&mut buffers);
    let crc = Crc32c::new()?;
    let buf = &mut buffers[0];
    assert_eq!(file.read_at(buf, start as u64)?, BLOCK);
    let now = Instant::now();
    for _ in 0..1024 {
        assert_eq!(crc.checksum(black_box(buf)), pack.head().crc32c[0]);
    }
    report(now, 1024 * BLOCK, "CRC-32C, one thread");
    Ok(())
}
