// SPDX-License-Identifier: Apache-2.0
//! A family describes weights in checkpoint dimensions. The common planner
//! checks the source and assigns byte ranges before any output file exists.
use crate::layout::{Piece, Slice, Split};
use crate::safetensors::{Checkpoint, Dtype, Tensor};
use crate::{ALIGN, Layout, Rank, Weight, bases, invalid, wrong};
use std::collections::BTreeMap;
use std::io::Result;
use std::path::Path;

pub(crate) struct Source {
    pub config_name: &'static str,
    pub checkpoint: Checkpoint,
    pub config: json::Value,
    pub raw: Vec<u8>,
    /// Of the matrices whose scales can be told from their codes (bases.rs), by name. Empty where nobody looks for them.
    pub bases: BTreeMap<String, Vec<u8>>,
}

impl Source {
    pub fn open(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path.join("config.json"))?;
        let config = json::parse(&raw).map_err(wrong)?;
        Ok(Self { checkpoint: Checkpoint::open(path)?, config, raw, config_name: "config.json", bases: BTreeMap::new() })
    }
}

pub(crate) struct Plan<'a> {
    pub family: &'static str,
    pub sizes: json::Object,
    pub drafter: Option<json::Object>,
    pub pictures: bool,
    pub rank: Rank,
    pub pieces: Vec<Piece<'a>>,
}

impl<'a> Plan<'a> {
    pub fn new(family: &'static str, sizes: json::Object, rank: Rank) -> Self {
        Self { family, sizes, drafter: None, pictures: false, rank, pieces: Vec::new() }
    }

    pub fn section<'b>(&'b mut self, src: &'a Source, input: &'b str, output: &'b str) -> Section<'a, 'b> {
        Section { plan: self, source: src, input, output }
    }

    pub fn end(&self) -> usize {
        self.pieces.last().map_or(0, |p| p.weight.offset + p.weight.bytes)
    }

    fn append(
        &mut self,
        source: Tensor<'a>,
        name: String,
        layout: Layout,
        shape: Vec<usize>,
        slice: &Slice,
    ) -> Result<()> {
        self.pieces.push(Piece::new(self.next(name, layout, shape)?, source, slice)?);
        Ok(())
    }

    /// A weight behind all others.
    pub(crate) fn next(&self, name: String, layout: Layout, shape: Vec<usize>) -> Result<Weight> {
        let offset = self.end().checked_next_multiple_of(ALIGN).ok_or_else(|| invalid("weight alignment overflow"))?;
        let bytes = layout.bytes(&shape)?;
        offset.checked_add(bytes).ok_or_else(|| invalid("weight image too large"))?;
        Ok(Weight { name, layout, shape, offset, bytes })
    }
}

pub(crate) struct Section<'a, 'b> {
    plan: &'b mut Plan<'a>,
    source: &'a Source,
    input: &'b str,
    output: &'b str,
}

pub(crate) type Matrix<'a> = (&'a str, usize, usize, Split);

impl<'a> Section<'a, '_> {
    pub fn qwen(&mut self, name: &str, kind: crate::qwen4::panels::Packing) -> Result<()> {
        let start = self.plan.pieces.len().checked_sub(kind.inputs()).ok_or_else(|| invalid("missing Qwen4 inputs"))?;
        let plane = kind.prepare(self.plan.pieces.split_off(start))?;
        let bytes = plane.bytes();
        let offset = plane.first().weight.offset;
        offset.checked_add(bytes).ok_or_else(|| invalid("Qwen4 weight image too large"))?;
        let weight = Weight { name: format!("{}{name}", self.output), shape: vec![bytes], layout: Layout::Native, offset, bytes };
        self.plan.pieces.push(Piece::qwen(weight, plane));
        Ok(())
    }

    fn require(&self, name: &str, types: &[Dtype], shape: &[usize]) -> Result<Tensor<'a>> {
        let key = format!("{}{name}", self.input);
        let t = self.source.checkpoint.get(&key)?;
        if !types.contains(&t.extent.dtype) || t.extent.shape != shape {
            return Err(invalid(format!(
                "{key} is {:?} {:?}, expected {types:?} {shape:?}",
                t.extent.dtype, t.extent.shape
            )));
        }
        Ok(t)
    }

    pub fn half(&mut self, name: &str, shape: &[usize], split: Split) -> Result<()> {
        let src = self.require(name, &[Dtype::BF16, Dtype::F16], shape)?;
        let slice = split.select(self.plan.rank, shape[0], 1)?;
        let mut dims = shape.to_vec();
        dims[0] = slice.rows;
        self.plan.append(src, format!("{}{name}", self.output), Layout::Fp16, dims, &slice)
    }

    pub fn rows(&mut self, matrix: Matrix<'_>) -> Result<()> {
        self.nvfp4(&[matrix], false)
    }

    /// The fused group's codes, its scales and, where every matrix of it has them, its bases.
    pub fn panels(&mut self, group: &[Matrix<'_>]) -> Result<()> {
        self.nvfp4(group, true)?;
        if let Some(bases) = self.bases(group)? {
            let weight = self.plan.next(format!("{}{}.weight_bases", self.output, group[0].0), Layout::Qpn2Bases, vec![bases.len()])?;
            self.plan.pieces.push(Piece::held(weight, bases));
        }
        Ok(())
    }

    fn bases(&self, group: &[Matrix<'_>]) -> Result<Option<Vec<u8>>> {
        let mut all = Vec::new();
        for &(key, n, k, split) in group {
            let slice = split.select(self.plan.rank, n, k)?;
            let Some(bases) = self.source.bases.get(&format!("{}{key}.weight", self.input)) else { return Ok(None) };
            if !slice.cuts_at(bases::WIDE) {
                return Ok(None);
            }
            all.extend(bases::of_panels(bases, &slice));
        }
        Ok(Some(all))
    }

    fn nvfp4(&mut self, group: &[Matrix<'_>], panel: bool) -> Result<()> {
        // One contiguous code plane followed by one contiguous scale plane.
        // A projection keeps its own scalar even when its neighbours differ.
        for scales in [false, true] {
            for &(key, n, k, split) in group {
                let slice = split.select(self.plan.rank, n, k)?;
                if !k.is_multiple_of(16) || !slice.width.is_multiple_of(16) {
                    return Err(invalid(format!("{key} splits a group of 16 codes")));
                }
                let name = format!("{key}.weight");
                let (name, src, layout, width) = if scales {
                    let name = format!("{name}_scale");
                    let src = self.require(&name, &[Dtype::E4M3], &[n, k / 16])?;
                    let layout = if panel { Layout::Qpn2Scales } else { Layout::Nvfp4RowsScales };
                    (name, src, layout, slice.width / 16)
                } else {
                    let src = self.require(&name, &[Dtype::U8], &[n, k / 2])?;
                    let factor = self.source.checkpoint.get(&format!("{}{name}_scale_2", self.input))?;
                    if factor.extent.dtype != Dtype::F32 || !matches!(factor.extent.shape.as_slice(), [] | [1]) {
                        return Err(invalid(format!("{name}_scale_2 must be a single F32")));
                    }
                    let mut bytes = [0; 4];
                    factor.read_at(0, &mut bytes)?;
                    let global_scale = f32::from_le_bytes(bytes);
                    let layout = if panel { Layout::Qpn2 { global_scale } } else { Layout::Nvfp4Rows { global_scale } };
                    (name, src, layout, slice.width)
                };
                if group.len() > 1 && !layout.bytes(&[slice.rows, width])?.is_multiple_of(ALIGN) {
                    return Err(invalid(format!("alignment would split the fused group at {name}")));
                }
                self.plan.append(src, format!("{}{name}", self.output), layout, vec![slice.rows, width], &slice)?;
            }
        }
        Ok(())
    }
}
