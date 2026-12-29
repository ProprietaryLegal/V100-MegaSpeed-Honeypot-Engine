// SPDX-License-Identifier: Apache-2.0
//! IncoAI DFlash 2. Keep context local. Distribute output rows of the
//! large block matrices and the selector books in vocabulary order.
use super::{H, V};
use crate::layout::Split::{Outputs, Whole};
use crate::plan::{Plan, Source};
use crate::{invalid, wrong};
use json::{At, Object, Value, Wrong};
use std::io::Result;

pub const TAPS: [usize; 5] = [19, 23, 27, 31, 35];
pub const MASK: i32 = 248077;
pub const WINDOW: u32 = 2048;

fn dimensions(at: &At, fields: &[(&str, i32)]) -> std::result::Result<(), Wrong> {
    for &(name, want) in fields {
        let field = at.field(name)?;
        if field.whole::<i32>()? != want {
            return Err(field.wrong(format!("expected {want} for Qwen4 DFlash 2")));
        }
    }
    Ok(())
}

fn check(at: At) -> std::result::Result<(), Wrong> {
    dimensions(
        &at,
        &[
            ("hidden_size", H as i32),
            ("intermediate_size", 6144),
            ("num_hidden_layers", 5),
            ("head_dim", 128),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 2),
            ("vocab_size", V as i32),
            ("draft_vocab_size", V as i32),
            ("sliding_window", WINDOW as i32),
            ("block_size", 8),
            ("rope_theta", 10_000_000),
        ],
    )?;
    let spec = at.field("dflash_config")?;
    dimensions(
        &spec,
        &[
            ("block_size", 8),
            ("mask_token_id", MASK),
            ("conv_kernel_size", 2),
            ("conv_group_size", 16),
            ("selector_rank", 256),
            ("selector_top_k", 16),
        ],
    )?;
    let taps = spec.field("target_layer_ids")?;
    if taps
        .list()?
        .iter()
        .map(At::whole::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?
        != TAPS
    {
        return Err(taps.wrong(format!("expected target layer outputs {TAPS:?}")));
    }
    let names = |key| {
        at.field(key)?
            .list()?
            .iter()
            .map(At::text)
            .collect::<std::result::Result<Vec<_>, _>>()
    };
    let rope = at.field("rope_parameters")?;
    if names("architectures")? != ["DFlash2DraftModel"]
        || names("layer_types")? != ["sliding_attention"; 5]
        || !at.field("is_causal")?.yes()?
        || !at.field("use_sliding_window")?.yes()?
        || at.field("use_gemma_norm")?.yes()?
        || at.field("attention_bias")?.yes()?
        || at.field("hidden_act")?.text()? != "silu"
        || at.field("rms_norm_eps")?.real()? != 1e-6
        || !at.field("rope_is_neox_style")?.yes()?
        || rope.field("rope_type")?.text()? != "default"
        || rope.field("partial_rotary_factor")?.real()? != 1.
        || rope.field("rope_theta")?.real()? != 10_000_000.
        || spec.field("attention_mode")?.text()? != "gqa"
        || spec.field("output_multiplier")?.real()? != 1.
        || spec.may("final_logit_softcapping")?.is_some()
    {
        return Err(
            at.wrong("expected causal IncoAI DFlash 2 with full NeoX rotation and raw logits")
        );
    }
    Ok(())
}

pub fn validate(config: &Object) -> Result<()> {
    check(Value::Object(config.clone()).at("drafter")).map_err(wrong)
}

/// The packer and ordered reader visit exactly the same planes. A split
/// divides the leading dimension into consecutive, equally sized ranges.
pub fn planes<E>(
    mut take: impl FnMut(&str, &[usize], bool) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    take("fc.weight", &[H, H * TAPS.len()], false)?;
    take("hidden_norm.weight", &[H], false)?;
    for i in 0..5 {
        let mut layer =
            |name: &str, shape: &[usize], split| take(&format!("layers.{i}.{name}"), shape, split);
        for name in ["input_layernorm", "post_attention_layernorm"] {
            layer(&format!("{name}.weight"), &[H], false)?;
        }
        for part in ["attention", "mlp"] {
            layer(&format!("{part}_conv.base_kernel"), &[2, 2, H], false)?;
            layer(
                &format!("{part}_conv.kernel_projection.weight"),
                &[512, H],
                false,
            )?;
        }
        for key in ["q", "k"] {
            layer(&format!("self_attn.{key}_norm.weight"), &[128], false)?;
        }
        for key in ["k", "v"] {
            layer(&format!("self_attn.{key}_proj.weight"), &[256, H], false)?;
        }
        for key in ["q", "o"] {
            layer(&format!("self_attn.{key}_proj.weight"), &[H, H], true)?;
        }
        for key in ["gate", "up"] {
            layer(&format!("mlp.{key}_proj.weight"), &[6144, H], true)?;
        }
        layer("mlp.down_proj.weight", &[H, 6144], true)?;
    }
    take("norm.weight", &[H], false)?;
    take(
        "candidate_selector.hidden_projection.weight",
        &[256, H],
        false,
    )?;
    for key in ["predecessor", "successor"] {
        take(
            &format!("candidate_selector.{key}_codebook"),
            &[V, 256],
            true,
        )?;
    }
    Ok(())
}

pub(super) fn append<'a>(plan: &mut Plan<'a>, source: &'a Source, form: super::Form) -> Result<()> {
    let config = source.config.at("drafter").object().map_err(wrong)?;
    validate(config)?;
    plan.drafter = Some(config.clone());
    let start = plan.pieces.len();
    let mut part = plan.section(source, "", "dflash2.");
    planes(|name, shape, split| {
        part.half(name, shape, if split { Outputs } else { Whole })?;
        if form != super::Form::Rows && shape.len() == 2 && !name.starts_with("candidate_selector.") {
            let key = name.strip_suffix(".weight").ok_or_else(|| invalid(format!("invalid DFlash matrix {name}")))?;
            part.qwen(&format!("{key}.qpn8"), super::Packing::Dense)?;
        }
        Ok::<_, std::io::Error>(())
    })?;
    if source.checkpoint.iter().len() != plan.pieces.len() - start {
        return Err(invalid("unexpected extra IncoAI weights"));
    }
    Ok(())
}
