// SPDX-License-Identifier: Apache-2.0
//! Bind names and layouts once at startup. A joint QKV projection needs both
//! weights and biases adjacent, in exactly that order.
use super::{D, FF, TEXT};
use doors::{On, Spot};
use layers::{Matrix, Weights};
use pack::{Head, Layout};

#[derive(Clone, Copy, Debug)]
pub(super) struct Affine {
    pub weight: Spot,
    pub bias: Spot,
}

/// The feed-forward's way up: NVFP4 as in Meta's release, or FP16 from the original.
#[derive(Debug)]
pub(super) enum Up {
    Panels(Matrix<1>),
    Half(Spot),
}

#[derive(Debug)]
pub(super) struct Block {
    pub before: Affine,
    pub qkv: Affine,
    pub project: Affine,
    pub after: Affine,
    pub up: Up,
    pub up_bias: Spot,
    pub down: Affine,
}

#[derive(Debug)]
pub struct Eyes {
    pub(crate) all: Spot,
    pub(super) copies: Option<Vec<model::Step>>,
    pub(super) patch: Spot,
    pub(super) positions: Spot,
    pub(super) start: Affine,
    pub(super) layers: Vec<Block>,
    pub(super) end: Affine,
    pub(super) adapter: [Spot; 2],
    pub(super) project: Spot,
}

fn adjacent(parts: [Spot; 3]) -> Result<Spot, String> {
    let [q, k, v] = parts;
    if q.end() != k.at || k.end() != v.at {
        return Err("vision Q, K and V must be consecutive".into());
    }
    Ok(Spot { bytes: v.end() - q.at, ..q })
}

impl Eyes {
    pub fn read(head: &Head, all: Spot) -> Result<Self, String> {
        if !head.pictures || head.family != crate::FAMILY {
            return Err("the pack has no Muse picture section".into());
        }
        if all.on != On::Here || all.bytes != head.data_bytes as u64 || !all.at.is_multiple_of(256) {
            return Err("the weight block does not fit the vision pack".into());
        }
        let weights = Weights::new(head, all);
        let matrix = |name: &str, n: i32, k: i32| -> Result<Spot, String> {
            let w = head.weight(name).map_err(|e| e.to_string())?;
            if w.layout != Layout::Fp16 || w.shape != [n as usize, k as usize] {
                return Err(format!("{name} must be FP16 [{n},{k}]"));
            }
            Ok(all.part(w.offset as u64, w.bytes as u64))
        };
        let norm = |name: &str| -> Result<Affine, String> {
            Ok(Affine { weight: weights.vector(&format!("{name}.weight"), D)?, bias: weights.vector(&format!("{name}.bias"), D)? })
        };
        let mut layers = Vec::with_capacity(50);
        for i in 0..50 {
            let prefix = format!("vision_tower.layers.{i}");
            let affine = |part: &str, width| -> Result<Affine, String> {
                Ok(Affine {
                    weight: matrix(&format!("{prefix}.{part}.weight"), D, width)?,
                    bias: weights.vector(&format!("{prefix}.{part}.bias"), D)?,
                })
            };
            let q = affine("attn.q_proj", D)?;
            let k = affine("attn.k_proj", D)?;
            let v = affine("attn.v_proj", D)?;
            let name = format!("{prefix}.mlp.fc1.weight");
            let up = match head.weight(&name).map_err(|e| e.to_string())?.layout {
                Layout::Fp16 => Up::Half(matrix(&name, FF, D)?),
                _ => Up::Panels(weights.panels([(&name, FF)], D)?),
            };
            layers.push(Block {
                before: norm(&format!("{prefix}.norm1"))?,
                qkv: Affine { weight: adjacent([q.weight, k.weight, v.weight])?, bias: adjacent([q.bias, k.bias, v.bias])? },
                project: affine("attn.proj", D)?,
                after: norm(&format!("{prefix}.norm2"))?,
                up,
                up_bias: weights.vector(&format!("{prefix}.mlp.fc1.bias"), FF)?,
                down: affine("mlp.fc2", FF)?,
            });
        }
        Ok(Self {
            all,
            copies: None,
            patch: matrix("vision_tower.patch_embedder.patch_embedding.weight", D, 1176)?,
            positions: matrix("vision_tower.patch_embedder.position_embedding_table.weight", 1024, D)?,
            start: norm("vision_tower.ln_pre")?,
            layers,
            end: norm("vision_tower.ln_post")?,
            adapter: [matrix("vision_adapter.fc1.weight", 4096, 6144)?, matrix("vision_adapter.fc2.weight", 4096, 4096)?],
            project: matrix("vision_projection.weight", TEXT, 4096)?,
        })
    }
}
