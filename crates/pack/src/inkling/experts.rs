// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// PLI Labs V-12 7cc56eb3, pack/{experts,tiles}.py and inkling2_experts/prepare.cu.
// vLLM / v100-skinny layout (MIT terms in NOTICE). Reuse the common
// Rust panel order and convert only the requested range of expert rows.
use super::{H, TP, require};
use crate::layout::{Piece, panel};
use crate::plan::Plan;
use crate::safetensors::{Checkpoint, Dtype, Tensor};
use crate::{Layout, invalid};
use std::io::Result;

const COUNT: usize = 384;
const ROWS: usize = 32;
const TILES: usize = H / ROWS;

#[derive(Clone, Copy)]
enum Block {
    UpCodes,
    UpScales,
    DownCodes,
    DownScales,
}

impl Block {
    fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::UpCodes => ("w13_weight", "code13"),
            Self::UpScales => ("w13_weight_scale", "scale13"),
            Self::DownCodes => ("w2_weight", "code2"),
            Self::DownScales => ("w2_weight_scale", "scale2"),
        }
    }

    fn codes(self) -> bool {
        matches!(self, Self::UpCodes | Self::DownCodes)
    }

    fn up(self) -> bool {
        matches!(self, Self::UpCodes | Self::UpScales)
    }

    fn stride(self) -> usize {
        let inputs = if self.up() { H } else { H / 2 };
        inputs / if self.codes() { 2 } else { 16 }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Experts {
    block: Block,
    part: usize,
}

pub(super) fn append<'a>(plan: &mut Plan<'a>, checkpoint: &'a Checkpoint, layer: usize) -> Result<()> {
    for block in [Block::UpCodes, Block::UpScales, Block::DownCodes, Block::DownScales] {
        let (source, field) = block.names();
        let name = format!("model.llm.layers.{layer}.mlp.experts.{source}");
        let dtype = if block.codes() { Dtype::U8 } else { Dtype::E4M3 };
        let tensor = require(checkpoint, &name, dtype, &[COUNT, H, block.stride()])?;
        let weight = plan.next(
            format!("layers.{layer}.experts.{field}"),
            Layout::Native,
            vec![tensor.extent.bytes / TP],
        )?;
        plan.pieces.push(Piece::inkling(
            weight,
            tensor,
            Experts {
                block,
                part: plan.rank.index() % TP,
            },
        ));
    }
    Ok(())
}

impl Experts {
    /// W13 takes a quarter of the rows of *each* expert. W2 takes the same
    /// quarter of the columns of every row. Read adjacent tiles together.
    pub(crate) fn fill(self, src: Tensor<'_>, offset: usize, dst: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        let up = self.block.up();
        let stride = self.block.stride();
        let width = if up { stride } else { stride / TP };
        let tiles = if up { TILES / TP } else { TILES };
        let size = ROWS * width;
        let stop = offset + dst.len();
        let mut first = offset / size;
        while first * size < stop {
            let expert = first / tiles;
            let end = stop.div_ceil(size).min((expert + 1) * tiles);
            let start = (expert * TILES + first % tiles) * ROWS * stride;
            let skip = if up { tiles * size } else { width };
            let span = ((end - first) * ROWS - 1) * stride + width;
            scratch.resize(span + size, 0);
            let (input, tile) = scratch.split_at_mut(span);
            src.read_at(start + self.part * skip, input)?;
            for i in first..end {
                let at = (i - first) * ROWS * stride;
                let from = offset.max(i * size);
                let to = stop.min((i + 1) * size);
                let part = &mut dst[from - offset..to - offset];
                if part.len() == size {
                    panel(&input[at..], stride, part, self.block.codes());
                } else {
                    panel(&input[at..], stride, tile, self.block.codes());
                    part.copy_from_slice(&tile[from - i * size..to - i * size]);
                }
            }
            first = end;
        }
        if !self.block.codes() {
            check_scales(dst, offset)?;
        }
        Ok(())
    }
}

fn check_scales(scales: &[u8], offset: usize) -> Result<()> {
    if let Some(i) = scales.iter().position(|b| !(8..=126).contains(b)) {
        return Err(invalid(format!(
            "invalid Inkling E4M3 scale {:#04x} at byte {}",
            scales[i],
            offset + i
        )));
    }
    Ok(())
}

/// The four contiguous fields of one expert, as stored in the HPK.
pub struct Expert<'a> {
    pub code13: &'a [u8],
    pub scale13: &'a [u8],
    pub code2: &'a [u8],
    pub scale2: &'a [u8],
}

const SLAB: usize = 1152;
const UP: usize = 36 * 72;
const DOWN: usize = 144 * 9;
pub const EXPERT_BYTES: usize = (UP + DOWN) * SLAB;

impl Expert<'_> {
    /// Convert one expert at a time into the shared read/write kernel layout.
    /// The layer need not have a second copy in device memory.
    pub fn prepare(&self, out: &mut [u8]) -> Result<()> {
        if out.len() != EXPERT_BYTES
            || self.code13.len() != UP * 1024
            || self.code2.len() != DOWN * 1024
            || self.scale13.len() != UP * 128
            || self.scale2.len() != DOWN * 128
        {
            return Err(invalid("wrong Inkling expert field length"));
        }
        let (up, down) = out.split_at_mut(UP * SLAB);
        for (output, codes, scales) in [(up, self.code13, self.scale13), (down, self.code2, self.scale2)] {
            check_scales(scales, 0)?;
            for ((slab, code), scale) in output
                .chunks_exact_mut(SLAB)
                .zip(codes.chunks_exact(1024))
                .zip(scales.chunks_exact(128))
            {
                for lane in 0..32 {
                    for group in 0..4 {
                        let src = (group * 32 + lane) * 8;
                        let dst = ((group / 2 * 32 + lane) * 2 + group % 2) * 8;
                        for word in [0, 4] {
                            // The even and odd pairs occupy the low and high nibbles
                            // of neighbouring bytes in the file. Place 2,0,3,1 first.
                            for (j, (i, shift)) in [(0, 4), (0, 0), (2, 4), (2, 0)].into_iter().enumerate() {
                                let low = (code[src + word + i] >> shift) & 15;
                                let high = (code[src + word + i + 1] >> shift) & 15;
                                slab[dst + word + j] = ((low & 8) << 4) | ((low & 7) << 1) | ((high & 7) << 4) | (high >> 3);
                            }
                        }
                        slab[1024 + lane * 4 + group] = scale[group * 32 + lane] + 0x78;
                    }
                }
            }
        }
        Ok(())
    }
}
