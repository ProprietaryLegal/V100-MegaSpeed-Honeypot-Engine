// SPDX-License-Identifier: Apache-2.0
//! The stream reads one layer into the same buffer before each use. Its
//! addresses stay fixed for recorded rounds, including a partial tower pass.
use super::Eyes;
use super::weights::{Affine, Up};
use doors::{On, Spot};
use model::Step;
use pack::Head;

#[derive(Debug)]
pub(crate) struct Groups {
    pub start: u64,
    pub scratch: u64,
    ranges: Vec<Spot>,
}

impl Groups {
    pub fn read(head: &Head) -> Result<Self, String> {
        let offset = |name: &str| head.weight(name).map(|w| w.offset as u64).map_err(|e| e.to_string());
        let start = offset("vision_tower.patch_embedder.patch_embedding.weight")?;
        let mut stops = vec![start];
        for i in 0..50 {
            stops.push(offset(&format!("vision_tower.layers.{i}.attn.q_proj.weight"))?);
        }
        for name in ["vision_adapter.fc1.weight", "vision_adapter.fc2.weight", "vision_projection.weight"] {
            stops.push(offset(name)?);
        }
        let last = head.weight("vision_projection.weight").map_err(|e| e.to_string())?;
        let end = (last.offset + last.bytes) as u64;
        stops.push(end);
        for w in &head.tensors {
            if w.offset as u64 >= start && !w.name.starts_with("vision_")
                && !(w.name == "embed_tokens.weight" && w.layout == pack::Layout::Fp16 && w.offset as u64 >= end) {
                return Err(format!("{} in the shared picture tail", w.name));
            }
        }
        let mut ranges = Vec::new();
        let mut scratch = 0;
        for pair in stops.windows(2) {
            if pair[0] >= pair[1] { return Err("out of order Muse tower sections".into()); }
            let bytes = pair[1] - pair[0];
            scratch = scratch.max(bytes);
            ranges.push(Spot { on: On::Here, at: pair[0], bytes });
        }
        Ok(Self { start, scratch, ranges })
    }

    pub fn bind(&self, eyes: &mut Eyes, host: Spot, scratch: Spot) -> Result<(), String> {
        let remap = |index: usize, target: &mut Spot| -> Result<(), String> {
            let src = self.ranges[index];
            if target.on != src.on || target.at < src.at || target.end() > src.end() {
                return Err(format!("picture weight {target:?} crosses section {index}"));
            }
            *target = scratch.part(target.at - src.at, target.bytes);
            Ok(())
        };
        let affine = |i: usize, a: &mut Affine| -> Result<(), String> {
            remap(i, &mut a.weight)?;
            remap(i, &mut a.bias)
        };
        remap(0, &mut eyes.patch)?;
        remap(0, &mut eyes.positions)?;
        affine(0, &mut eyes.start)?;
        affine(0, &mut eyes.end)?;
        for (i, layer) in (1..).zip(&mut eyes.layers) {
            affine(i, &mut layer.before)?;
            affine(i, &mut layer.qkv)?;
            affine(i, &mut layer.project)?;
            affine(i, &mut layer.after)?;
            match &mut layer.up {
                Up::Panels(m) => {
                    remap(i, &mut m.codes)?;
                    remap(i, &mut m.scales)?;
                    if let Some(bases) = &mut m.bases { remap(i, bases)?; }
                }
                Up::Half(weight) => remap(i, weight)?,
            }
            remap(i, &mut layer.up_bias)?;
            affine(i, &mut layer.down)?;
        }
        remap(51, &mut eyes.adapter[0])?;
        remap(52, &mut eyes.adapter[1])?;
        remap(53, &mut eyes.project)?;
        eyes.copies = Some(self.ranges.iter().map(|s| Step::Copy {
            from: host.part(s.at - self.start, s.bytes),
            to: scratch.part(0, s.bytes),
        }).collect());
        Ok(())
    }
}

impl Eyes {
    pub(super) fn bring(&self, steps: &mut Vec<Step>, group: usize) {
        if let Some(copies) = &self.copies {
            steps.push(copies[group]);
        }
    }
}
