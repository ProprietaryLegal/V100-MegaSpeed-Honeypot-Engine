// SPDX-License-Identifier: Apache-2.0
//! Muse Glimmer 1.5 30B and its optional DFlash2 drafter.
use crate::layout::Split::*;
use crate::plan::{Plan, Section, Source};
use crate::{Rank, integer, invalid, wrong};
use json::At;
use std::collections::BTreeMap;
use std::io::Result;

pub(crate) const FAMILY: &str = "muse_glimmer";
const H: usize = 6656;
const MLP: usize = 19968;
const HEAD: usize = 128;
const QUERY: usize = 32 * HEAD;
const VOCAB: usize = 202048;
const PADDED: usize = VOCAB.next_multiple_of(256);
const LAYERS: usize = 52;
const DRAFT: usize = 5;
const SELECTOR: usize = 256;

fn dimensions(config: &At<'_>, layers: usize, kv: usize) -> Result<()> {
    for (key, want) in [
        ("hidden_size", H),
        ("intermediate_size", MLP),
        ("head_dim", HEAD),
        ("num_attention_heads", 32),
        ("num_key_value_heads", kv),
        ("num_hidden_layers", layers),
        ("vocab_size", VOCAB),
    ] {
        let got = integer(config.field(key).map_err(wrong)?)?;
        if got != want {
            return Err(invalid(format!("{}.{} is {got}, expected {want}", config.way, key)));
        }
    }
    if config.field("layer_types").and_then(|v| v.list()).map_err(wrong)?.len() != layers {
        return Err(invalid(format!("{} needs {layers} layer types", config.way)));
    }
    Ok(())
}

fn outputs(s: &mut Section<'_, '_>, exact: &BTreeMap<String, u16>) -> Result<()> {
    s.projections(&[("self_attn.o_proj", H, QUERY, Inputs)], exact)?;
    s.projections(&[("mlp.gate_proj", MLP, H, Outputs), ("mlp.up_proj", MLP, H, Outputs)], exact)?;
    s.projections(&[("mlp.down_proj", H, MLP, Inputs)], exact)
}

pub(crate) fn describe<'a>(src: &'a Source, draft: Option<&'a Source>, rank: Rank, exact: &BTreeMap<String, u16>, pictures: bool) -> Result<Plan<'a>> {
    if !matches!(rank.count(), 1 | 2 | 4) {
        return Err(invalid("Muse runs on 1, 2 or 4 cards"));
    }
    let text = src.config.at("config").field("text_config").map_err(wrong)?;
    dimensions(&text, LAYERS, 2)?;
    if text.field("layer_rope_theta").and_then(|v| v.list()).map_err(wrong)?.len() != LAYERS {
        return Err(invalid("expected a RoPE setting per layer"));
    }
    let mut sizes = text.object().map_err(wrong)?.clone();
    sizes.set("padded_vocab_size", PADDED);
    let mut p = Plan::new(FAMILY, sizes, rank);
    let shared = Vocabulary { padded: PADDED, shared: true };
    let local = Vocabulary { padded: PADDED, shared: false };
    let table = src.checkpoint.get("model.language_model.embed_tokens.weight")?.extent.dtype;
    let half = matches!(table, crate::safetensors::Dtype::BF16 | crate::safetensors::Dtype::F16);
    if !half {
        p.section(src, "model.language_model.", "").rows(("embed_tokens", VOCAB, H, shared))?;
    }
    for i in 0..LAYERS {
        let input = format!("model.language_model.layers.{i}.");
        let out = format!("layers.{i}.");
        let mut s = p.section(src, &input, &out);
        for norm in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ] {
            s.half(norm, &[H], Whole)?;
        }
        s.projections(&[
            ("self_attn.q_proj", QUERY, H, Outputs),
            ("self_attn.gate_proj", QUERY, H, Outputs),
            ("self_attn.k_proj", 2 * HEAD, H, Heads(2)),
            ("self_attn.v_proj", 2 * HEAD, H, Heads(2)),
        ], exact)?;
        outputs(&mut s, exact)?;
    }
    p.section(src, "model.language_model.", "").half("norm.weight", &[H], Whole)?;
    p.section(src, "", "").projections(&[("lm_head", VOCAB, H, local)], exact)?;

    if let Some(d) = draft {
        let cfg = d.config.at("drafter");
        dimensions(&cfg, DRAFT, 8)?;
        let params = cfg.field("dflash_config").map_err(wrong)?;
        if integer(params.field("selector_rank").map_err(wrong)?)? != SELECTOR
            || integer(cfg.field("num_target_layers").map_err(wrong)?)? != LAYERS
            || params.field("target_layer_ids").and_then(|v| v.list()).map_err(wrong)?.len() != DRAFT
        {
            return Err(invalid("incompatible DFlash2 selector or target layers"));
        }
        p.drafter = Some(cfg.object().map_err(wrong)?.clone());
        let mut s = p.section(d, "", "dflash2.");
        s.panels(&[("fc", H, DRAFT * H, Whole)])?;
        s.half("hidden_norm.weight", &[H], Whole)?;
        s.half("norm.weight", &[H], Whole)?;
        s.half("candidate_selector.hidden_projection.weight", &[SELECTOR, H], Whole)?;
        for book in ["candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"] {
            s.half(book, &[VOCAB, SELECTOR], local)?;
        }
        for i in 0..DRAFT {
            let input = format!("layers.{i}.");
            let out = format!("dflash2.{input}");
            let mut s = p.section(d, &input, &out);
            for norm in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                s.half(norm, &[H], Whole)?;
            }
            for norm in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                s.half(norm, &[HEAD], Whole)?;
            }
            for conv in ["attention_conv", "mlp_conv"] {
                s.half(&format!("{conv}.base_kernel"), &[2, 2, H], Whole)?;
                s.half(&format!("{conv}.kernel_projection.weight"), &[1664, H], Whole)?;
            }
            s.panels(&[
                ("self_attn.q_proj", QUERY, H, Outputs),
                ("self_attn.k_proj", 8 * HEAD, H, Heads(8)),
                ("self_attn.v_proj", 8 * HEAD, H, Heads(8)),
            ])?;
            outputs(&mut s, &BTreeMap::new())?;
        }
    }
    // The replicated tail can live in one shared host allocation. Pictures
    // can stay on the device even when the exact table is on the host.
    if pictures {
        crate::muse_eyes::append(src, &mut p)?;
    }
    if half {
        p.section(src, "model.language_model.", "").half("embed_tokens.weight", &[VOCAB, H], shared)?;
    }
    Ok(p)
}
