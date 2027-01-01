// SPDX-License-Identifier: Apache-2.0
//! Reuse the twelve original files. No second copy of the routed weights on disk or in the page cache.
//! Every source block is checked before any part of it is used, including the ends of a span.

use super::{Arrays, BALANCED_YP, Choices, Image, QUARTER, Sizes, words};
use crate::format::{MAGIC, PREFIX, VERSION, head_bytes};
use crate::{BLOCK, BadBlock, Crc32c, Head, PAGE, Pack, Rank, aligned, invalid};
use std::fs::{self, File, OpenOptions};
use std::io::{Result, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt, symlink};
use std::path::Path;

const EXPERTS: usize = 384;

struct Input {
    pack: Pack,
    data: File,
    image: Image,
    bytes: Vec<u8>,
    cached: Option<usize>,
    crc: Crc32c,
}

impl Input {
    fn open(folder: &Path, rank: usize, model: &Head) -> Result<Self> {
        let path = folder.join(format!("rank{rank}.hpk"));
        let pack = Pack::open(&path)?;
        let head = pack.head();
        let image = Image::of_head(&Sizes::read(&model.sizes)?, head, &Choices::published())?;
        if image.rank != Rank::new(rank, 12)? {
            return Err(invalid(format!("source rank {rank} has unexpected rank metadata")));
        }
        let mut expected = model.sizes.clone();
        image.describe_head(&mut expected);
        if head.fingerprint != model.fingerprint
            || expected != head.sizes
            || head.tokenizer != model.tokenizer
            || head.chat_form != model.chat_form
        {
            return Err(invalid(format!(
                "source rank {rank} belongs to a different twelve-card pack"
            )));
        }
        image.verify(head)?;
        let data = OpenOptions::new()
            .read(true)
            .custom_flags(crate::load::DIRECT)
            .open(&path)?;
        Ok(Self {
            pack,
            data,
            image,
            bytes: vec![0; BLOCK + PAGE - 1],
            cached: None,
            crc: Crc32c::new()?,
        })
    }

    fn copy(&mut self, mut at: usize, mut dst: &mut [u8]) -> Result<()> {
        let h = self.pack.head();
        if at > h.data_bytes || dst.len() > h.data_bytes - at {
            return Err(invalid(format!("past the end of rank {}", h.rank.index())));
        }
        while !dst.is_empty() {
            let block = at / BLOCK;
            let start = block * BLOCK;
            let buf = aligned(&mut self.bytes, BLOCK.min(h.data_bytes - start))?;
            if self.cached != Some(block) {
                self.cached = None;
                self.data.read_exact_at(buf, (self.pack.data_offset() + start) as u64)?;
                let actual = self.crc.checksum(buf);
                let expected = h.crc32c[block];
                if expected != actual {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        BadBlock {
                            rank: h.rank.index(),
                            block,
                            expected,
                            actual,
                        },
                    ));
                }
                self.cached = Some(block);
            }
            let take = dst.len().min(buf.len() - (at - start));
            dst[..take].copy_from_slice(&buf[at - start..at - start + take]);
            dst = &mut dst[take..];
            at += take;
        }
        Ok(())
    }
}

/// The original quarter for each layer, always on the same lane within a board.
pub struct Panels {
    sources: Vec<Input>,
    layers: std::ops::Range<usize>,
}

impl Panels {
    pub fn open(folder: &Path, resident: &Head) -> Result<Self> {
        let image = Image::of_head(&Sizes::read(&resident.sizes)?, resident, &Choices::published())?;
        if !image.offloaded() {
            return Err(invalid("expected a card image with host experts"));
        }
        image.verify(resident)?;
        Self::from_twelve(&folder.join("experts"), resident, resident)
    }

    fn from_twelve(folder: &Path, resident: &Head, source_model: &Head) -> Result<Self> {
        let sizes = Sizes::read(&resident.sizes)?;
        let image = Image::of_head(&sizes, resident, &Choices::published())?;
        let layers = image.layers;
        let lane = resident.rank.index() % 4;
        let mut sources = Vec::new();
        let mut next = 0usize;
        for index in [lane, 4 + lane, 8 + lane] {
            let candidate = Input::open(folder, index, source_model)?;
            let span = &candidate.image.layers;
            if span.start != next || span.is_empty() {
                return Err(invalid(format!(
                    "source rank {index} has layers {:?}, expected start {next}",
                    span
                )));
            }
            next = span.end;
            if span.start < layers.end && span.end > layers.start {
                sources.push(candidate);
            }
        }
        if next != sizes.layers.len() {
            return Err(invalid(format!(
                "source ranks for lane {lane} cover 0..{next}, expected 0..{}",
                sizes.layers.len()
            )));
        }
        Ok(Self { sources, layers })
    }

    /// Codes for W1 and W3, their scales, then codes for W2 and its scales, as words.rs lays them.
    pub fn layer(&mut self, i: usize, dst: &mut [u8]) -> Result<()> {
        if !self.layers.contains(&i) || dst.len() != words::LAYER {
            return Err(invalid(format!(
                "layer {i} at {} bytes outside {:?} at {}",
                dst.len(),
                self.layers,
                words::LAYER
            )));
        }
        let source = self
            .sources
            .iter_mut()
            .find(|s| s.image.layers.contains(&i))
            .ok_or_else(|| invalid(format!("no source for layer {i}")))?;
        let up = &source.image.spans[&format!("{i}.up")];
        let down = &source.image.spans[&format!("{i}.down")];
        if up.end != down.start || up.len() != EXPERTS * QUARTER / 3 * 2 || down.len() != EXPERTS * QUARTER / 3 {
            return Err(invalid(format!("wrong TP4 panel spans at layer {i}")));
        }
        let mut left = dst;
        for (half, from) in [up.start, down.start].into_iter().enumerate() {
            let [codes, scales] = [words::PLANES[2 * half], words::PLANES[2 * half + 1]].map(|plane| EXPERTS * plane);
            let (planes, rest) = left.split_at_mut(codes + scales);
            let (codes, scales) = planes.split_at_mut(codes);
            source.copy(from, codes)?;
            // A byte for each 32 codes of half a byte.
            let mut bytes = vec![0; words::PLANES[2 * half] / 16];
            for (expert, to) in scales.chunks_exact_mut(words::PLANES[2 * half + 1]).enumerate() {
                source.copy(from + codes.len() + expert * bytes.len(), &mut bytes)?;
                words::pack(half, &bytes, to).map_err(|why| invalid(format!("layer {i}, expert {expert}: {why}")))?;
            }
            left = rest;
        }
        Ok(())
    }

    /// One disjoint, pinned destination per rank. No layer-sized temporary.
    pub fn fill(&mut self, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.layers.len() * words::LAYER {
            return Err(invalid(format!(
                "{} layers require {} bytes, got {}",
                self.layers.len(),
                self.layers.len() * words::LAYER,
                dst.len()
            )));
        }
        for (i, bytes) in self.layers.clone().zip(dst.chunks_exact_mut(words::LAYER)) {
            self.layer(i, bytes)?;
        }
        Ok(())
    }
}

impl Panels {
    // Each output stripe is byte-for-byte a stripe of the same lane. The order
    // of the lanes is especially important for the vocabulary and the heads.
    fn write(&mut self, path: &Path, head: &mut Head) -> Result<()> {
        let mut file = File::create_new(path)?;
        let size = head_bytes(head.json().to_string().len())?;
        let crc = Crc32c::new()?;
        file.write_all(&vec![0; size])?;
        let mut block = vec![0u8; BLOCK];
        for (index, sum) in head.crc32c.iter_mut().enumerate() {
            let at = index * BLOCK;
            let end = head.data_bytes.min(at + BLOCK);
            let bytes = &mut block[..end - at];
            bytes.fill(0);
            let first = head.tensors.partition_point(|w| w.offset + w.bytes <= at);
            for w in head.tensors[first..].iter().take_while(|w| w.offset < end) {
                let input = self
                    .sources
                    .iter_mut()
                    .find(|s| s.image.lookup.contains_key(&w.name))
                    .ok_or_else(|| invalid(format!("missing source stripe {}", w.name)))?;
                let original = input.image.get(&w.name)?;
                if original.bytes() != w.bytes {
                    return Err(invalid(format!("different lengths for {}", w.name)));
                }
                let lo = at.max(w.offset);
                let hi = end.min(w.offset + w.bytes);
                input.copy(original.offset + (lo - w.offset), &mut bytes[lo - at..hi - at])?;
            }
            *sum = crc.checksum(bytes);
            file.write_all(bytes)?;
        }
        head.validate()?;
        let payload = head.json().to_string();
        if head_bytes(payload.len())? != size {
            return Err(invalid("the new checksum table changed the start of rank data"));
        }
        let mut header = vec![0u8; size];
        header[..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        header[16..20].copy_from_slice(&crc.checksum(payload.as_bytes()).to_le_bytes());
        header[PREFIX..PREFIX + payload.len()].copy_from_slice(payload.as_bytes());
        file.write_all_at(&header, 0)?;
        file.sync_all()?;
        let result = Pack::open(path)?;
        if result.head().json() != head.json() {
            return Err(invalid("reopened rank has a different head"));
        }
        Ok(())
    }
}

/// Make only the resident images (4 or 8 cards with host experts), or recut a twelve-card pack
/// from `14 / 28 / 40` to `14 / 29 / 40` (symlinking unchanged ranks 0..3 and rewriting ranks 4..11).
/// The original pack must remain in place. A partial rank never appears under a name the server will open.
pub fn from_twelve(source: &Path, output: &Path, cards: usize) -> Result<()> {
    if !matches!(cards, 4 | 8 | 12) {
        return Err(invalid("recut 1214 to four, eight, or twelve (14/29/40) cards"));
    }
    let source = source.canonicalize()?;
    let first = Pack::open(source.join("rank0.hpk"))?;
    let model = first.head();
    // The tower belongs to the checkpoint, independent of the number
    // of boards. Validate it before publishing anything from this cut.
    let pictures = source.join(crate::deepseek_eyes::FILE);
    let sees = crate::deepseek_eyes::open(&source, model)?.is_some();
    let sizes = Sizes::read(&model.sizes)?;
    if Choices::parse(&fs::read_to_string(source.join("experts.tsv"))?)? != Choices::published() {
        return Err(invalid("expected the published four-bit expert recipe"));
    }
    let mut ranks = Vec::new();
    let start = if cards == 12 { 4 } else { 0 };
    let arrays = Arrays::of(model)?;
    if model.rank != Rank::new(0, 12)? {
        return Err(invalid(format!(
            "source pack must be a twelve-card pack (rank0 has rank {}/{})",
            model.rank.index(),
            model.rank.count()
        )));
    }
    if arrays == Arrays::Exl3 {
        return Err(invalid("cannot recut an EXL3 pack"));
    }
    for n in start..cards {
        let image = if cards == 12 {
            Image::describe_cut(&sizes, Rank::new(n, 12)?, BALANCED_YP, &Choices::published(), arrays, Default::default())?
        } else {
            Image::with_planes(&sizes, Rank::new(n, cards)?)?
        };
        let head = image.reserved_head(model.sizes.clone(), &model.fingerprint)?;
        ranks.push((Panels::from_twelve(&source, &head, model)?, head));
    }
    fs::create_dir(output)?;
    if cards != 12 {
        symlink(&source, output.join("experts"))?;
    }
    if sees {
        symlink(pictures, output.join(crate::deepseek_eyes::FILE))?;
    }
    for name in [
        "engram",
        "experts.tsv",
        "token-map.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ] {
        let path = source.join(name);
        if fs::metadata(&path)?.len() == 0 {
            return Err(invalid(format!("empty asset {name}")));
        }
        symlink(path, output.join(name))?;
    }
    for (mut panels, mut head) in ranks {
        let rank = head.rank.index();
        panels.write(&output.join(format!("rank{rank}.partial")), &mut head)?;
        if cards == 12 {
            println!("rank {rank} has {} resident bytes (layers {:?})", head.data_bytes, panels.layers);
        } else {
            println!(
                "rank {rank} has {} resident bytes, {} expert bytes on host",
                head.data_bytes,
                panels.layers.len() * words::LAYER
            );
        }
    }
    // The server discovers the pack through rank zero.
    for n in (start..cards).rev() {
        fs::rename(
            output.join(format!("rank{n}.partial")),
            output.join(format!("rank{n}.hpk")),
        )?;
    }
    if cards == 12 {
        for n in (0..4).rev() {
            symlink(source.join(format!("rank{n}.hpk")), output.join(format!("rank{n}.hpk")))?;
        }
    }
    File::open(output)?.sync_all()
}
