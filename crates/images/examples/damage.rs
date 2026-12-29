// SPDX-License-Identifier: Apache-2.0
//! Run against the Pillow corpus made by tests/check.py.
use images::{Limits, decode};
use std::{fs, path::PathBuf};

struct Seed(u64);
impl Seed {
    fn index(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 as usize % n
    }
}

// Recompute the chunk checksum after damage to exercise the inflater too.
fn disturb_idat(data: &mut [u8], seed: &mut Seed) {
    let mut tail = &mut data[8..];
    loop {
        let n = u32::from_be_bytes(tail[..4].try_into().unwrap()) as usize;
        if &tail[4..8] == b"IDAT" && n > 0 {
            tail[8 + seed.index(n)] ^= 1 << seed.index(8);
            let mut crc = !0u32;
            for &x in &tail[4..8 + n] {
                crc ^= u32::from(x);
                for _ in 0..8 {
                    crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb88320 } else { 0 };
                }
            }
            tail[8 + n..12 + n].copy_from_slice(&(!crc).to_be_bytes());
            return;
        }
        tail = &mut tail[n + 12..];
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let folder = PathBuf::from(std::env::args().nth(1).ok_or("pass corpus path")?);
    let limits = Limits {
        max_bytes: 1 << 20,
        max_pixels: 100_000,
        max_side: 1024,
    };
    let mut seed = Seed(0x1228_2026);
    let mut files = fs::read_dir(folder)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()?;
    files.sort();
    assert!(files.len() >= 300);
    let (mut pictures, mut errors, mut cuts) = (0, 0, 0);
    for file in files {
        let src = fs::read(&file)?;
        let im = decode(&src, limits)?;
        let pixels = im.width() * im.height();
        for bound in [
            Limits {
                max_bytes: src.len() - 1,
                ..limits
            },
            Limits {
                max_side: im.width().max(im.height()) - 1,
                ..limits
            },
            Limits {
                max_pixels: pixels - 1,
                ..limits
            },
        ] {
            assert!(decode(&src, bound).is_err(), "ignored limit {file:?}");
        }
        for trial in 0..96 {
            let mut data = src.clone();
            if trial % 3 == 0 {
                data.truncate(seed.index(src.len()));
                cuts += 1;
            } else if trial % 3 == 1 && src.starts_with(b"\x89PNG") {
                disturb_idat(&mut data, &mut seed);
            } else {
                for _ in 0..=seed.index(6) {
                    data[seed.index(src.len())] ^= 1 << seed.index(8);
                }
            }
            match decode(&data, limits) {
                Ok(im) => {
                    assert_ne!(trial % 3, 0, "accepted cut {file:?}");
                    assert_eq!(im.rgb().len(), 3 * im.width() * im.height());
                    assert!(im.width() * im.height() <= limits.max_pixels);
                    pictures += 1
                }
                Err(reason) => {
                    assert!(!reason.0.is_empty());
                    errors += 1
                }
            }
        }
    }
    println!(
        "{cuts} cuts, {} mutations. {errors} rejected, {pictures} pictures",
        errors + pictures - cuts
    );
    Ok(())
}
