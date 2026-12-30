// SPDX-License-Identifier: Apache-2.0
//! Borrow just the attention weights used by the partner board.
//! Check every covering block, including discarded bytes.
use crate::Image;
use model::{Lay, Spot};
use pack::{BLOCK, BadBlock, Crc32c, Head, Pack};
use std::sync::Arc;
use std::{collections::BTreeMap, fs::File, io, ops::Range, os::unix::fs::FileExt, path::Path};

pub(crate) struct Borrow {
    image: Image,
    purpose: Purpose,
    copies: Vec<(Range<usize>, Spot)>,
}

enum Purpose {
    Questions,
    Prefix(Arc<Head>),
}

impl Borrow {
    pub fn plan(
        x: &Image,
        lay: &mut Lay,
        weights: &mut BTreeMap<String, Spot>,
        kept: &mut Vec<Spot>,
    ) -> Self {
        let mut copies = Vec::new();
        let mut take = |key: String, extent: Range<usize>| {
            let spot = lay.take(extent.len() as u64);
            assert!(weights.insert(key, spot).is_none());
            copies.push((extent, spot));
            kept.push(spot);
        };
        for i in 1..=13 {
            let q = &x.spans[&format!("{i}.six.latent")];
            let qb = 8192 * 1280 * 3 / 4;
            assert_eq!(q.len() - qb, (5120 + 160 * 4) * (1280 + 512) + 1792 * 4);
            take(format!("{i}.qb"), q.end - qb..q.end);
            let name = format!("{i}.six.out");
            take(name.clone(), x.spans[&name].clone());
            if matches!(i, 2 | 8) {
                let name = format!("{i}.six.index");
                let index = &x.spans[&name];
                assert_eq!(index.len(), 2 * (1024 * 1280 + 8 * 5120));
                take(name, index.start..index.start + 2 * 1024 * 1280);
            }
        }
        assert_eq!(
            copies.iter().map(|(_, spot)| spot.bytes).sum::<u64>(),
            291507456
        );
        Self {
            image: x.clone(),
            purpose: Purpose::Questions,
            copies,
        }
    }

    pub fn prefix(
        image: &Image,
        checked: Arc<Head>,
        lay: &mut Lay,
        weights: &mut BTreeMap<String, Spot>,
        kept: &mut Vec<Spot>,
    ) -> Self {
        assert_eq!(image.rank, checked.rank);
        let mut copies = Vec::new();
        for key in ["20.attn", "20.six.compress"] {
            let extent = image.spans[key].clone();
            let spot = lay.take(extent.len() as u64);
            assert!(weights.insert(key.to_owned(), spot).is_none());
            copies.push((extent, spot));
            kept.push(spot);
        }
        Self { image: image.clone(), purpose: Purpose::Prefix(checked), copies }
    }

    pub fn bind(&self, folder: &Path, fixed: &mut Vec<(Spot, Vec<u8>)>) -> Result<(), String> {
        let rank = self.image.rank.index();
        let path = folder.join(format!("rank{rank}.hpk"));
        let read = || -> io::Result<_> {
            let pack = Pack::open(&path)?;
            let head = pack.head();
            self.image.verify(head)?;
            match &self.purpose {
                Purpose::Questions => {
                    let own = Pack::open(folder.join(format!("rank{}.hpk", rank + 8)))?;
                    if own.head().fingerprint != head.fingerprint || own.head().rank.index() != rank + 8 {
                        return Err(io::Error::other("wrong attention partner"));
                    }
                }
                Purpose::Prefix(checked) => {
                    if checked.json() != head.json() {
                        return Err(io::Error::other("layer 20 partner changed after planning"));
                    }
                }
            }
            let file = File::open(&path)?;
            let crc = Crc32c::new()?;
            let mut buffer = vec![0u8; BLOCK];
            let mut planes = vec![];
            for (extent, spot) in &self.copies {
                let mut bytes = Vec::with_capacity(extent.len());
                for block in extent.start / BLOCK..extent.end.div_ceil(BLOCK) {
                    let at = block * BLOCK;
                    let data = &mut buffer[..BLOCK.min(head.data_bytes - at)];
                    file.read_exact_at(data, (pack.data_offset() + at) as u64)?;
                    let expected = head.crc32c[block];
                    let actual = crc.checksum(data);
                    if actual != expected {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            BadBlock {
                                rank,
                                block,
                                expected,
                                actual,
                            },
                        ));
                    }
                    bytes.extend_from_slice(
                        &data[extent.start.saturating_sub(at)..data.len().min(extent.end - at)],
                    );
                }
                assert_eq!(bytes.len(), extent.len());
                planes.push((*spot, bytes));
            }
            Ok(planes)
        };
        fixed.extend(
            read().map_err(|e| format!("borrowed attention from {}: {e}", path.display()))?,
        );
        Ok(())
    }
}
