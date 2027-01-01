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

/// Static shape of a Qwen4 DFlash 2 drafter, read once from the pack config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub taps: &'static [usize],
    pub kv_heads: usize,
    pub block: usize,
    pub sliding: bool,
}

pub const INCOAI: Shape = Shape {
    taps: &[19, 23, 27, 31, 35],
    kv_heads: 2,
    block: 8,
    sliding: true,
};

pub const PREXON: Shape = Shape {
    taps: &[1, 14, 19, 23, 27, 31, 34, 35, 38, 39],
    kv_heads: 4,
    block: 5,
    sliding: false,
};

impl Shape {
    pub fn read(config: &Object) -> Result<Self> {
        check(Value::Object(config.clone()).at("drafter")).map_err(wrong)
    }

    pub const fn kv_width(self) -> usize {
        self.kv_heads * 128
    }

    pub const fn steps(self) -> u32 {
        (self.block - 1) as u32
    }

    pub const fn tap_bytes(self) -> u64 {
        self.taps.len() as u64 * H as u64 * 2
    }

    pub const fn ring_bytes(self, slots: u32) -> u64 {
        slots as u64 * 5 * 2 * self.kv_width() as u64 * 2
    }
}

fn dimensions(at: &At, fields: &[(&str, i32)]) -> std::result::Result<(), Wrong> {
    for &(name, want) in fields {
        let field = at.field(name)?;
        if field.whole::<i32>()? != want {
            return Err(field.wrong(format!("expected {want} for Qwen4 DFlash 2")));
        }
    }
    Ok(())
}

fn check(at: At) -> std::result::Result<Shape, Wrong> {
    dimensions(
        &at,
        &[
            ("hidden_size", H as i32),
            ("intermediate_size", 6144),
            ("num_hidden_layers", 5),
            ("head_dim", 128),
            ("num_attention_heads", 16),
            ("vocab_size", V as i32),
            ("draft_vocab_size", V as i32),
            ("sliding_window", WINDOW as i32),
            ("rope_theta", 10_000_000),
        ],
    )?;
    let spec = at.field("dflash_config")?;
    dimensions(
        &spec,
        &[
            ("mask_token_id", MASK),
            ("conv_kernel_size", 2),
            ("conv_group_size", 16),
            ("selector_rank", 256),
            ("selector_top_k", 16),
        ],
    )?;
    let kv_heads = at.field("num_key_value_heads")?.whole::<usize>()?;
    let block = at.field("block_size")?.whole::<usize>()?;
    let spec_block = spec.field("block_size")?.whole::<usize>()?;
    let taps: Vec<usize> = spec
        .field("target_layer_ids")?
        .list()?
        .iter()
        .map(At::whole::<usize>)
        .collect::<std::result::Result<_, _>>()?;
    let names = |key| {
        at.field(key)?
            .list()?
            .iter()
            .map(At::text)
            .collect::<std::result::Result<Vec<_>, _>>()
    };
    let layer_types = names("layer_types")?;
    let sliding = at.field("use_sliding_window")?.yes()?;
    let shape = [INCOAI, PREXON]
        .into_iter()
        .find(|s| {
            let kind = if s.sliding { "sliding_attention" } else { "full_attention" };
            s.kv_heads == kv_heads
                && s.block == block
                && s.block == spec_block
                && s.taps == taps.as_slice()
                && s.sliding == sliding
                && layer_types.iter().all(|&t| t == kind)
                && layer_types.len() == 5
        })
        .ok_or_else(|| at.wrong("unsupported Qwen4 DFlash 2 drafter shape"))?;
    let rope = at.field("rope_parameters")?;
    if names("architectures")? != ["DFlash2DraftModel"]
        || !at.field("is_causal")?.yes()?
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
            at.wrong("expected causal Qwen4 DFlash 2 with full NeoX rotation and raw logits")
        );
    }
    Ok(shape)
}

pub fn validate(config: &Object) -> Result<()> {
    Shape::read(config).map(|_| ())
}

/// The packer and ordered reader visit exactly the same planes for a drafter shape. A split
/// divides the leading dimension into consecutive, equally sized ranges.
pub fn planes_of<E>(
    shape: Shape,
    mut take: impl FnMut(&str, &[usize], bool) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    take("fc.weight", &[H, H * shape.taps.len()], false)?;
    take("hidden_norm.weight", &[H], false)?;
    for i in 0..5 {
        let mut layer =
            |name: &str, dims: &[usize], split| take(&format!("layers.{i}.{name}"), dims, split);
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
            layer(&format!("self_attn.{key}_proj.weight"), &[shape.kv_width(), H], false)?;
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

pub fn planes<E>(
    take: impl FnMut(&str, &[usize], bool) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    planes_of(INCOAI, take)
}

pub(super) fn append<'a>(plan: &mut Plan<'a>, source: &'a Source, form: super::Form) -> Result<()> {
    let config = source.config.at("drafter").object().map_err(wrong)?;
    let shape = Shape::read(config)?;
    plan.drafter = Some(config.clone());
    let start = plan.pieces.len();
    let mut part = plan.section(source, "", "dflash2.");
    planes_of(shape, |name, dims, split| {
        part.half(name, dims, if split { Outputs } else { Whole })?;
        if form != super::Form::Rows && dims.len() == 2 && !name.starts_with("candidate_selector.") {
            let key = name.strip_suffix(".weight").ok_or_else(|| invalid(format!("invalid DFlash matrix {name}")))?;
            part.qwen(&format!("{key}.qpn8"), super::Packing::Dense)?;
        }
        Ok::<_, std::io::Error>(())
    })?;
    if source.checkpoint.iter().len() != plan.pieces.len() - start {
        return Err(invalid("unexpected extra DFlash 2 weights"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config(shape: Shape) -> Object {
        let kind = if shape.sliding { "sliding_attention" } else { "full_attention" };
        let val = json::object! {
            "hidden_size" => H,
            "intermediate_size" => 6144usize,
            "num_hidden_layers" => 5usize,
            "head_dim" => 128usize,
            "num_attention_heads" => 16usize,
            "num_key_value_heads" => shape.kv_heads,
            "vocab_size" => V,
            "draft_vocab_size" => V,
            "sliding_window" => WINDOW,
            "block_size" => shape.block,
            "rope_theta" => 10_000_000usize,
            "architectures" => vec!["DFlash2DraftModel"],
            "layer_types" => vec![kind; 5],
            "is_causal" => true,
            "use_sliding_window" => shape.sliding,
            "use_gemma_norm" => false,
            "attention_bias" => false,
            "hidden_act" => "silu",
            "rms_norm_eps" => 1e-6_f64,
            "rope_is_neox_style" => true,
            "rope_parameters" => json::object! {
                "rope_type" => "default",
                "partial_rotary_factor" => 1.0_f64,
                "rope_theta" => 10_000_000.0_f64,
            },
            "dflash_config" => json::object! {
                "block_size" => shape.block,
                "target_layer_ids" => shape.taps.to_vec(),
                "mask_token_id" => MASK,
                "conv_kernel_size" => 2usize,
                "conv_group_size" => 16usize,
                "selector_rank" => 256usize,
                "selector_top_k" => 16usize,
                "attention_mode" => "gqa",
                "output_multiplier" => 1.0_f64,
                "final_logit_softcapping" => Value::Null,
            },
        };
        match val {
            Value::Object(obj) => obj,
            _ => unreachable!(),
        }
    }

    #[test]
    fn incoai_and_prexon_shapes_validate_and_reject_mismatches() {
        assert_eq!(Shape::read(&base_config(INCOAI)).unwrap(), INCOAI);
        assert_eq!(Shape::read(&base_config(PREXON)).unwrap(), PREXON);
        let mut bad = base_config(PREXON);
        bad.set("num_key_value_heads", 2usize);
        assert!(Shape::read(&bad).is_err());

        let collect = |s: Shape| {
            let mut out = Vec::new();
            planes_of(s, |name, dims, split| {
                out.push((name.to_owned(), dims.to_vec(), split));
                Ok::<_, ()>(())
            })
            .unwrap();
            out
        };
        let p_inc = collect(INCOAI);
        let p_pre = collect(PREXON);
        assert_eq!(p_inc.len(), 81);
        assert_eq!(p_pre.len(), 81);
        assert_eq!(p_inc[0], ("fc.weight".into(), vec![2048, 10240], false));
        assert_eq!(p_pre[0], ("fc.weight".into(), vec![2048, 20480], false));
        assert!(p_pre.iter().any(|(n, d, s)| n == "layers.0.self_attn.k_proj.weight" && d == &[512, 2048] && !s));
        assert!(p_inc.iter().any(|(n, d, s)| n == "layers.0.self_attn.k_proj.weight" && d == &[256, 2048] && !s));
        // If the real Prexon v15 directory is passed via PREXON_V15, validate its config.json and safetensors 1:1.
        if let Some(dir) = std::env::var_os("PREXON_V15") {
            let dir = std::path::PathBuf::from(dir);
            let raw = std::fs::read(dir.join("config.json")).unwrap();
            let parsed = json::parse(&raw).unwrap();
            let obj = parsed.at("drafter").object().unwrap();
            assert_eq!(Shape::read(obj).unwrap(), PREXON);
            let ckpt = crate::safetensors::Checkpoint::open(&dir).unwrap();
            assert_eq!(ckpt.iter().len(), p_pre.len());
            for (name, dims, _) in &p_pre {
                let t = ckpt.get(name).unwrap();
                assert_eq!(&t.extent.shape, dims, "shape mismatch on {name}");
            }
        }
    }
}
