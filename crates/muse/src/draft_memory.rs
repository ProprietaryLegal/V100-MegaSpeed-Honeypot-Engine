// SPDX-License-Identifier: Apache-2.0
//! The local pack, transient rows and five more layers on the same window page numbers.

use super::{H, MLP, PADDED, Q, TAPS, WORDS};
use crate::{Sizes, memory::ROUND};
use doors::{On, Spot, draft as d};
use json::{At, Value, Wrong};
use layers::{Matrix, Pool, Weights};
use model::Lay;
use pack::{Head, Layout};

fn dimensions(at: &At, expected: &[(&str, i32)]) -> Result<(), Wrong> {
    for &(field, value) in expected {
        let at = at.field(field)?;
        if at.whole::<i32>()? != value {
            return Err(at.wrong(format!("the DFlash-2 kernels need {value}")));
        }
    }
    Ok(())
}

fn check(at: &At) -> Result<(), Wrong> {
    dimensions(
        at,
        &[
            ("hidden_size", H),
            ("intermediate_size", MLP),
            ("num_hidden_layers", 5),
            ("num_target_layers", 52),
            ("head_dim", 128),
            ("num_attention_heads", 32),
            ("num_key_value_heads", 8),
            ("sliding_window", 2048),
            ("vocab_size", WORDS),
            ("max_position_embeddings", 1048576),
        ],
    )?;
    let spec = at.field("dflash_config")?;
    // The published model takes an explicit dflash_config setting before the outer one.
    // A different scale changes the selector's balance between logits and transitions.
    for name in ["input_embedding_scale", "output_multiplier", "final_logit_softcapping"] {
        let config = if spec.object()?.get(name).is_some() { &spec } else { at };
        if let Some(field) = config.may(name)? {
            let value = field.real()?;
            let raw = if name == "final_logit_softcapping" { value <= 0.0 } else { value == 1.0 };
            if !raw {
                return Err(field.wrong("this draft uses raw embeddings and uncapped, unscaled logits"));
            }
        }
    }
    dimensions(
        &spec,
        &[("block_size", 16), ("mask_token_id", 201818), ("conv_kernel_size", 2), ("conv_group_size", 16), ("selector_rank", 256), ("selector_top_k", 16)],
    )?;
    let taps = spec.field("target_layer_ids")?;
    if taps.list()?.iter().map(At::whole::<usize>).collect::<Result<Vec<_>, _>>()? != TAPS {
        return Err(taps.wrong("expected layers 1, 13, 25, 37, 49"));
    }
    let names = |field| at.field(field)?.list()?.iter().map(At::text).collect::<Result<Vec<_>, _>>();
    let rope = at.field("rope_parameters")?;
    if names("architectures")? != ["DFlash2DraftModel"]
        || names("layer_types")? != ["sliding_attention"; 5]
        || at.field("is_causal")?.yes()?
        || !at.field("use_sliding_window")?.yes()?
        || at.field("attention_bias")?.yes()?
        || at.field("hidden_act")?.text()? != "silu"
        || at.field("rms_norm_eps")?.real()? != 1e-5
        || rope.field("rope_type")?.text()? != "default"
        || rope.field("rope_theta")?.real()? != 500_000.0
    {
        return Err(at.wrong("expected Muse noncausal sliding DFlash-2, SiLU, RMS epsilon 1e-5 and RoPE base 500000"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Filter {
    pub base: Spot,
    pub projection: Spot,
}

#[derive(Clone, Debug)]
pub(super) struct Layer {
    pub input: Spot,
    pub after: Spot,
    pub attention: Filter,
    pub mlp: Filter,
    pub q_norm: Spot,
    pub k_norm: Spot,
    pub q: Matrix<1>,
    pub k: Matrix<1>,
    pub v: Matrix<1>,
    pub o: Matrix<1>,
    pub gate: Matrix<1>,
    pub up: Matrix<1>,
    pub down: Matrix<1>,
}

#[derive(Clone, Debug)]
pub(crate) struct DraftWeights {
    pub fc: Matrix<1>,
    pub context: Spot,
    pub(super) layers: Vec<Layer>,
    pub last: Spot,
    pub projection: Spot,
    pub before: Spot,
    pub after: Spot,
}

impl DraftWeights {
    pub fn read(head: &Head, s: &Sizes) -> Result<Self, String> {
        let cards = head.rank.count() as i32;
        let (q, kv, mlp) = (Q / cards, 1024 / cards, MLP / cards);
        if s.width != H
            || s.words != WORDS
            || s.columns != PADDED / cards
            || s.layers.len() != 52
            || s.mlp != mlp
            || s.heads != q / 128
            || s.kv_heads != if cards == 1 { 2 } else { 1 }
            || s.theta != 500_000.
            || s.longest.0 != 1048576
        {
            return Err("the target and the Muse DFlash-2 geometry disagree".into());
        }
        let value = Value::Object(head.drafter.clone().ok_or("this pack has no drafter")?);
        check(&value.at("drafter")).map_err(|why| why.to_string())?;
        let all = Spot { on: On::Here, at: 0, bytes: head.data_bytes as u64 };
        let weights = Weights::new(head, all);
        let half = |name: &str, shape: &[usize]| {
            let w = head.weight(&format!("dflash2.{name}")).map_err(|why| why.to_string())?;
            if w.layout != Layout::Fp16 || w.shape != shape || w.bytes != 2 * shape.iter().product::<usize>() {
                return Err(format!("{} needs half weights of shape {shape:?}", w.name));
            }
            Ok(all.part(w.offset as u64, w.bytes as u64))
        };
        let layers = (0..5)
            .map(|i| {
                let norm = |name: &str, width| weights.vector(&format!("dflash2.layers.{i}.{name}.weight"), width);
                let matrix = |name: &str, out, width| weights.panels([(&format!("dflash2.layers.{i}.{name}.weight"), out)], width);
                let filter = |part: &str| -> Result<Filter, String> {
                    let prefix = format!("layers.{i}.{part}_conv");
                    Ok(Filter {
                        base: half(&format!("{prefix}.base_kernel"), &[2, 2, H as usize])?,
                        projection: half(&format!("{prefix}.kernel_projection.weight"), &[1664, H as usize])?,
                    })
                };
                Ok(Layer {
                    input: norm("input_layernorm", H)?,
                    after: norm("post_attention_layernorm", H)?,
                    attention: filter("attention")?,
                    mlp: filter("mlp")?,
                    q_norm: norm("self_attn.q_norm", 128)?,
                    k_norm: norm("self_attn.k_norm", 128)?,
                    q: matrix("self_attn.q_proj", q, H)?,
                    k: matrix("self_attn.k_proj", kv, H)?,
                    v: matrix("self_attn.v_proj", kv, H)?,
                    o: matrix("self_attn.o_proj", H, q)?,
                    gate: matrix("mlp.gate_proj", mlp, H)?,
                    up: matrix("mlp.up_proj", mlp, H)?,
                    down: matrix("mlp.down_proj", H, mlp)?,
                })
            })
            .collect::<Result<_, String>>()?;
        let book = |name: &str| half(&format!("candidate_selector.{name}_codebook"), &[s.columns as usize, 256]);
        Ok(Self {
            fc: weights.panels([("dflash2.fc.weight", H)], 5 * H)?,
            context: weights.vector("dflash2.hidden_norm.weight", H)?,
            layers,
            last: weights.vector("dflash2.norm.weight", H)?,
            projection: half("candidate_selector.hidden_projection.weight", &[256, H as usize])?,
            before: book("predecessor")?,
            after: book("successor")?,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DraftMemory {
    pub weights: DraftWeights,
    pub work: Work,
    pub window: Pool,
}

#[derive(Clone, Debug)]
pub(crate) struct Work {
    pub requests: Spot,
    pub angles: Spot,
    pub taps: Spot,
    pub path: Spot,
    pub from_common: Spot,
    pub from_window: Spot,
    pub anchor: Spot,
    pub extra: Spot,
    pub past: Spot,
    pub k: Spot,
    pub v: Spot,
    pub delta: Spot,
    pub gate: Spot,
    pub up: Spot,
    pub restore: Spot,
    pub partial: Spot,
    pub ids: Spot,
    pub scores: Spot,
    pub edges: Spot,
}

impl Work {
    pub const BEST: u64 = 4 * ROUND as u64;
    // Each block returns three numbers per row at most: a word, its parent and its chance. The root's three hold the count and the root.
    pub const ANSWER: u64 = Self::BEST + 12 * ROUND as u64;

    pub fn new(lay: &mut Lay, pass: i32) -> Self {
        let rows = ROUND as i32;
        Self {
            requests: lay.fit(d::Follow::requests_bytes(rows)),
            angles: lay.fit(d::Turn::angles_bytes(16, 8)),
            taps: lay.fit(d::Tap::taps_bytes(pass)),
            path: lay.fit(d::Follow::path_bytes(rows)),
            from_common: lay.fit(d::Follow::from_common_bytes(rows)),
            from_window: lay.fit(d::Follow::from_window_bytes(rows)),
            anchor: lay.fit(d::Follow::anchor_bytes(rows)),
            extra: lay.fit(d::Follow::extra_bytes(rows)),
            past: lay.fit(d::Join::past_bytes(rows)),
            k: lay.fit(d::Remember::k_bytes(rows)),
            v: lay.fit(d::Remember::v_bytes(rows)),
            delta: lay.fit(d::Project::output_bytes(rows, 1664)),
            gate: lay.fit(d::Product::gate_bytes(rows, MLP)),
            up: lay.fit(d::Product::up_bytes(rows, MLP)),
            restore: lay.fit(d::Product::restore_bytes(rows)),
            partial: lay.fit(d::Lists::partial_bytes(rows)),
            ids: lay.fit(d::Rank::ids_bytes(rows)),
            scores: lay.fit(d::Rank::scores_bytes(rows)),
            edges: lay.fit(d::Edges::edges_bytes(1, rows)),
        }
    }
}
