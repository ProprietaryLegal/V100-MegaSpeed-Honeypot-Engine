// SPDX-License-Identifier: Apache-2.0
//! Borrow just the weights used by the partner board.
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
    Questions { offset: isize },
    Prefix(Arc<Head>),
}

impl Borrow {
    pub fn plan(
        x: &Image,
        layers: usize,
        offset: isize,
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
        for i in 1..=layers {
            let q = &x.spans[&format!("{i}.six.latent")];
            let qb = 8192 * 1280 * 3 / 4;
            assert_eq!(q.len() - qb, (5120 + 160 * 4) * (1280 + 512) + 1792 * 4);
            take(format!("{i}.qb"), q.end - qb..q.end);
            let name = format!("{i}.six.out");
            take(name.clone(), x.spans[&name].clone());
            if matches!(i, 2 | 8 | 14) {
                let name = format!("{i}.six.index");
                let index = &x.spans[&name];
                assert_eq!(index.len(), 2 * (1024 * 1280 + 8 * 5120));
                take(name, index.start..index.start + 2 * 1024 * 1280);
            }
        }
        let expected = match layers {
            13 => 291_507_456,
            19 => 426_251_008,
            other => panic!("unexpected borrowed layer count {other}"),
        };
        assert_eq!(copies.iter().map(|(_, spot)| spot.bytes).sum::<u64>(), expected);
        Self {
            image: x.clone(),
            purpose: Purpose::Questions { offset },
            copies,
        }
    }

    /// Borrow board X's partner layers for eight-card RAM-resident paired reads.
    pub fn paired(
        x: &Image,
        offset: isize,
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
        for i in crate::read::sweep::PARTNER {
            let mut plane = |field: &str| {
                let name = format!("{i}.{field}");
                take(name.clone(), x.spans[&name].clone());
            };
            for field in ["attn", "ffn", "router", "bias", "six.latent", "six.out", "six.shared"] {
                plane(field);
            }
            if i == 14 {
                plane("six.index");
                plane("six.compress");
                plane("six.engram");
            }
        }
        Self {
            image: x.clone(),
            purpose: Purpose::Questions { offset },
            copies,
        }
    }

    /// Borrow only `"20.attn"` (~1.88 MiB) from board P to board X so two-board
    /// assist folds layer 20 on X and shuttles one quarter of `hidden` (10.48 MB)
    /// instead of four residual streams (83.82 MB).
    pub fn layer20_mix(
        p: &Image,
        offset: isize,
        lay: &mut Lay,
        weights: &mut BTreeMap<String, Spot>,
        kept: &mut Vec<Spot>,
    ) -> Self {
        let extent = p.spans["20.attn"].clone();
        let spot = lay.take(extent.len() as u64);
        assert!(weights.insert("20.attn".to_owned(), spot).is_none());
        kept.push(spot);
        Self {
            image: p.clone(),
            purpose: Purpose::Questions { offset },
            copies: vec![(extent, spot)],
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
                Purpose::Questions { offset } => {
                    let partner = rank
                        .checked_add_signed(*offset)
                        .ok_or_else(|| io::Error::other("wrong attention partner"))?;
                    let own = Pack::open(folder.join(format!("rank{partner}.hpk")))?;
                    if own.head().fingerprint != head.fingerprint || own.head().rank.index() != partner {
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
