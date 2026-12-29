// SPDX-License-Identifier: Apache-2.0
//! Extend an existing TP4 pack. Keep the striped matrices for short rounds.
use super::{FAMILY, Image, Sizes, Storage};
use crate::format::{MAGIC, PREFIX, VERSION, head_bytes};
use crate::{ALIGN, BLOCK, Crc32c, Head, Layout, PAGE, Pack, Rank, STEP, Weight, aligned, invalid};
use std::fs::{self, File, OpenOptions};
use std::io::Result;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

impl Image {
    /// Only target output projections and the two non-routed FFN products.
    /// The widths before the split come from the checkpoint layout.
    pub fn row_matrices(&self) -> Vec<Weight> {
        let mut matrices = Vec::new();
        let mut end = 0;
        for plane in &self.planes {
            end = plane.offset + plane.bytes;
            if self.rank.count() == 4
                && plane.name.starts_with("layers.")
                && plane.storage == Storage::Half
                && plane.source != plane.shape
                && (plane.name.ends_with(".attention.wo.weight")
                    || plane.name.contains(".shared_experts.")
                    || plane.name.contains(".ffn.ffn."))
            {
                matrices.push(Weight {
                    name: format!("rows.{}", plane.name),
                    layout: Layout::Fp16,
                    shape: plane.source.clone(),
                    offset: 0,
                    bytes: 4 * plane.bytes,
                });
            }
        }
        for matrix in &mut matrices {
            matrix.offset = end.next_multiple_of(ALIGN);
            end = matrix.offset + matrix.bytes;
        }
        matrices
    }
}

/// Copy one source block's intersections into the four-way row-major matrices.
/// W1 divides output rows. W2 and the mixers divide columns within each row.
fn stitch(dst: &mut [u8], stripe: &Weight, rank: usize, mut start: usize, mut input: &[u8]) {
    let run = if stripe.name.ends_with(".w1.weight") {
        stripe.bytes
    } else {
        2 * stripe.shape[1]
    };
    while !input.is_empty() {
        let col = start % run;
        let len = input.len().min(run - col);
        let at = (4 * (start / run) + rank) * run + col;
        dst[at..at + len].copy_from_slice(&input[..len]);
        start += len;
        input = &input[len..];
    }
}

fn header(file: &File, head: &Head, capacity: usize, crc: Crc32c) -> Result<()> {
    head.validate()?;
    let bytes = head_bytes(capacity)?;
    let mut storage = vec![0; bytes + PAGE - 1];
    let raw = aligned(&mut storage, bytes)?;
    raw[..8].copy_from_slice(MAGIC);
    raw[8..12].copy_from_slice(&VERSION.to_le_bytes());
    raw[12..16].copy_from_slice(&(capacity as u32).to_le_bytes());
    let payload = &mut raw[PREFIX..PREFIX + capacity];
    let text = head.json().to_string();
    payload[..text.len()].copy_from_slice(text.as_bytes());
    payload[text.len()..].fill(b' ');
    let sum = crc.checksum(payload);
    raw[16..20].copy_from_slice(&sum.to_le_bytes());
    file.write_all_at(raw, 0)?;
    file.sync_all()
}

pub fn pack_rows(source: &Path, output: &Path) -> Result<()> {
    let packs = (0..4)
        .map(|i| Pack::open(source.join(format!("rank{i}.hpk"))))
        .collect::<Result<Vec<_>>>()?;
    let first = packs[0].head();
    let image = Image::new(&Sizes::read(&first.sizes)?, first.rank)?;
    for (i, p) in packs.iter().enumerate() {
        let h = p.head();
        if h.rank != Rank::new(i, 4)?
            || h.family != FAMILY
            || h.sizes != first.sizes
            || h.fingerprint != first.fingerprint
            || h.tensors != first.tensors
            || h.data_bytes != image.bytes
            || h.tensors.len() != image.planes.len()
            || h.tensors
                .iter()
                .zip(&image.planes)
                .any(|(t, p)| t.name != p.name || t.offset != p.offset || t.bytes != p.bytes || t.shape != p.shape)
        {
            return Err(invalid(format!("expected original Nano TP4 rank {i}")));
        }
    }
    let matrices = image.row_matrices();
    let last = matrices.last().ok_or_else(|| invalid("no Nano row matrices"))?;
    let total = (last.offset + last.bytes).next_multiple_of(STEP);
    // Only the last source block can overlap the new data.
    let base = matrices[0].offset / BLOCK * BLOCK;
    let mut joined = vec![0u8; total - base + PAGE - 1];
    let whole = aligned(&mut joined, total - base)?;
    let mut stripes = Vec::new();
    for w in &matrices {
        let t = first.weight(&w.name["rows.".len()..])?;
        if t.layout != Layout::Fp16 {
            return Err(invalid("expected FP16 stripe"));
        }
        stripes.push((t, w.offset - base));
    }
    let mut storage = [vec![0; BLOCK + PAGE - 1], vec![0; BLOCK + PAGE - 1]];
    let mut buffers = storage
        .iter_mut()
        .map(|b| aligned(b, BLOCK))
        .collect::<Result<Vec<_>>>()?;
    let crc = Crc32c::new()?;
    fs::create_dir(output)?;
    let mut ranks = Vec::new();
    for (i, p) in packs.iter().enumerate() {
        let mut head = p.head().clone();
        head.tensors.extend_from_slice(&matrices);
        head.data_bytes = total;
        head.crc32c.resize(total.div_ceil(BLOCK), u32::MAX);
        head.crc32c[base / BLOCK..].fill(u32::MAX);
        let capacity = head.json().to_string().len();
        let start = head_bytes(capacity)?;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(crate::load::DIRECT)
            .open(output.join(format!("rank{i}.hpk")))?;
        file.set_len((start + total) as u64)?;
        let mut tail = Vec::new();
        p.with_blocks(2, &mut buffers, |blocks| {
            for result in blocks {
                let block = result?;
                let begin = block.offset;
                let end = begin + block.bytes().len();
                if begin < base {
                    file.write_all_at(block.bytes(), (start + begin) as u64)?;
                } else {
                    tail.extend_from_slice(&block.bytes()[..matrices[0].offset - begin]);
                }
                let from = stripes.partition_point(|(t, _)| t.offset + t.bytes <= begin);
                for &(t, at) in stripes[from..].iter().take_while(|(t, _)| t.offset < end) {
                    let lo = begin.max(t.offset);
                    let hi = end.min(t.offset + t.bytes);
                    stitch(
                        &mut whole[at..at + 4 * t.bytes],
                        t,
                        i,
                        lo - t.offset,
                        &block.bytes()[lo - begin..hi - begin],
                    );
                }
            }
            Ok(())
        })?;
        ranks.push((head, file, capacity, start, tail));
        println!("Checked and copied rank {i}");
    }
    for (mut head, file, capacity, start, tail) in ranks {
        whole[..tail.len()].copy_from_slice(&tail);
        for (j, block) in whole.chunks(BLOCK).enumerate() {
            head.crc32c[base / BLOCK + j] = crc.checksum(block);
            file.write_all_at(block, (start + base + j * BLOCK) as u64)?;
        }
        header(&file, &head, capacity, crc)?;
        println!(
            "Rank {} with {} whole matrices, {total} B",
            head.rank.index(),
            matrices.len()
        );
    }
    fs::copy(source.join("tekken.json"), output.join("tekken.json"))?;
    Ok(())
}
