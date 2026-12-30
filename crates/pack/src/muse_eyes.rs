// SPDX-License-Identifier: Apache-2.0
//! The optional final section of a Muse rank. Replicate the complete encoder so its
//! rows are independent of the partition of the language model.
use crate::layout::{Piece, Split::Whole};
use crate::plan::{Plan, Source};
use crate::safetensors::{Dtype, Tensor};
use crate::{ALIGN, Head, Layout, Weight, integer, invalid, wrong};
use json::At;
use std::io::Result;
use std::path::Path;
use std::sync::LazyLock;

const D: usize = 1536;
const FF: usize = 8960;

/// Same format and assets as `pack_checkpoint`, with the Muse picture weights.
pub fn pack_with_pictures(
    source: &Path,
    drafter: Option<&Path>,
    output: &Path,
    cards: usize,
    workers: usize,
) -> Result<Vec<Head>> {
    crate::write::build(source, drafter, output, cards, workers, true)
}

fn settings(root: &At<'_>) -> Result<()> {
    let v = root.field("vision_config").map_err(wrong)?;
    for (section, fields) in [
        (root, &[("out_hidden_size", 6144), ("projector_hidden_size", 4096), ("image_token_id", 200092)][..]),
        (
            &v,
            &[
                ("num_hidden_layers", 50),
                ("hidden_size", D),
                ("intermediate_size", FF),
                ("num_attention_heads", 16),
                ("patch_size", 14),
                ("patch_temporal", 2),
                ("pos_emb_height", 32),
                ("pos_emb_width", 32),
                ("merge_size", 2),
            ][..],
        ),
    ] {
        for &(name, want) in fields {
            if integer(section.field(name).map_err(wrong)?)? != want {
                return Err(invalid(format!("{}.{name} must be {want}", section.way)));
            }
        }
    }
    let rope = v.field("rope_parameters").map_err(wrong)?;
    let text = root.field("text_config").map_err(wrong)?;
    if v.field("hidden_act").and_then(|a| a.text()).map_err(wrong)? != "gelu"
        || root.field("projector_hidden_act").and_then(|a| a.text()).map_err(wrong)? != "gelu"
        || v.field("layer_norm_eps").and_then(|a| a.real()).map_err(wrong)? != 1e-5
        || text.field("rms_norm_eps").and_then(|a| a.real()).map_err(wrong)? != 1e-5
        || !v.field("use_ij_pos_encoding").and_then(|a| a.yes()).map_err(wrong)?
        || rope.field("rope_theta").and_then(|a| a.real()).map_err(wrong)? != 10000.0
        || !matches!(rope.field("rope_type").and_then(|a| a.text()).map_err(wrong)?, "default" | "axial")
    {
        return Err(invalid("Muse pictures need GELU, epsilon 1e-5 and axial RoPE at 10000"));
    }
    let layers = v.field("layer_types").and_then(|a| a.list()).map_err(wrong)?;
    if layers.len() != 50 {
        return Err(invalid("expected 50 vision layer types"));
    }
    for (i, layer) in layers.iter().enumerate() {
        let want = if i % 4 == 3 || i == 49 { "full_attention" } else { "window_attention" };
        if layer.text().map_err(wrong)? != want {
            return Err(invalid(format!("{} must be {want}", layer.way)));
        }
    }
    Ok(())
}

fn quantized(cfg: &At<'_>, name: &str, algo: &str, group: usize) -> Result<()> {
    let q = cfg.field(&format!("model.{name}")).map_err(wrong)?;
    if q.field("quant_algo").and_then(|a| a.text()).map_err(wrong)? != algo
        || integer(q.field("group_size").map_err(wrong)?)? != group
    {
        return Err(invalid(format!("{name} needs {algo} in groups of {group}")));
    }
    Ok(())
}

fn mx<'a>(src: &'a Source, plan: &mut Plan<'a>, cfg: &At<'_>, name: String, width: usize) -> Result<()> {
    quantized(cfg, &name, "MXFP8", 32)?;
    let name = format!("{name}.weight");
    let codes = src.checkpoint.get(&format!("model.{name}"))?;
    let scales = src.checkpoint.get(&format!("model.{name}_scale_inv"))?;
    if codes.extent.dtype != Dtype::E4M3
        || codes.extent.shape != [D, width]
        || scales.extent.dtype != Dtype::U8
        || scales.extent.shape != [D, width / 32]
    {
        return Err(invalid(format!("{name} needs E4M3 [{D},{width}] and U8 scales [{D},{}]", width / 32)));
    }
    let offset = plan.end().checked_next_multiple_of(ALIGN).ok_or_else(|| invalid("vision offset overflow"))?;
    let weight = Weight { name, layout: Layout::Fp16, shape: vec![D, width], offset, bytes: 2 * D * width };
    plan.pieces.push(Piece::mxfp8(weight, codes, scales));
    Ok(())
}

/// The encoder as the original has it, all in BF16, or as the NVFP4 release has it: MXFP8, and NVFP4 for the feed-forward's way up.
/// MXFP8 is opened to FP16 here, so only that one matrix differs in a pack.
pub(crate) fn append<'a>(src: &'a Source, p: &mut Plan<'a>) -> Result<()> {
    let tensors = src.checkpoint.iter().filter(|(k, _)| k.starts_with("model.vision_")).count();
    if p.family != crate::muse::FAMILY || !matches!(tensors, 809 | 1159) {
        return Err(invalid(format!("expected the 809 vision tensors of Muse Glimmer 1.5 or the 1159 of its NVFP4 release, not {tensors}")));
    }
    let root = src.config.at("config");
    settings(&root)?;
    let quantized_layers = match tensors {
        809 => None,
        _ => Some(root.field("quantization_config").and_then(|q| q.field("quantized_layers")).map_err(wrong)?),
    };
    let mut section = p.section(src, "model.vision_tower.", "vision_tower.");
    section.half("patch_embedder.patch_embedding.weight", &[D, 1176], Whole)?;
    section.half("patch_embedder.position_embedding_table.weight", &[1024, D], Whole)?;
    for name in ["ln_pre.weight", "ln_pre.bias", "ln_post.weight", "ln_post.bias"] {
        section.half(name, &[D], Whole)?;
    }
    for i in 0..50 {
        let prefix = format!("vision_tower.layers.{i}.");
        // The QKV multiply consumes three adjacent weights and three adjacent biases.
        for part in ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc2"] {
            let width = if part == "mlp.fc2" { FF } else { D };
            match &quantized_layers {
                Some(cfg) => mx(src, p, cfg, format!("{prefix}{part}"), width)?,
                None => p.section(src, "model.", "").half(&format!("{prefix}{part}.weight"), &[D, width], Whole)?,
            }
        }
        let input = format!("model.{prefix}");
        let mut s = p.section(src, &input, &prefix);
        for key in [
            "attn.q_proj.bias",
            "attn.k_proj.bias",
            "attn.v_proj.bias",
            "attn.proj.bias",
            "mlp.fc2.bias",
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
        ] {
            s.half(key, &[D], Whole)?;
        }
        match &quantized_layers {
            Some(cfg) => {
                quantized(cfg, &format!("{prefix}mlp.fc1"), "W4A16_NVFP4", 16)?;
                s.panels(&[("mlp.fc1", FF, D, Whole)])?;
            }
            None => s.half("mlp.fc1.weight", &[FF, D], Whole)?,
        }
        s.half("mlp.fc1.bias", &[FF], Whole)?;
    }
    let mut s = p.section(src, "model.", "");
    s.half("vision_adapter.fc1.weight", &[4096, 6144], Whole)?;
    s.half("vision_adapter.fc2.weight", &[4096, 4096], Whole)?;
    s.half("vision_projection.weight", &[6656, 4096], Whole)?;
    p.pictures = true;
    Ok(())
}

// E4M3FN has at most four significant bits. Scaling by a power of two still
// fits BF16 exactly throughout the range that can round to nonzero FP16.
fn product(code: u8, scale: u8) -> u16 {
    let abs = code & 127;
    if abs == 127 || scale == 255 {
        return 0x7e00;
    }
    let e = abs >> 3;
    let m = if e == 0 { abs } else { 8 + (abs & 7) };
    let power = i32::from(e.max(1)) - 10 + i32::from(scale) - 127;
    if m == 0 || power < -28 {
        return u16::from(code & 128) << 8;
    }
    let value = f32::from(m) * 2.0f32.powi(power);
    crate::layout::half((value.to_bits() >> 16) as u16) | (u16::from(code & 128) << 8)
}

static PRODUCTS: LazyLock<Vec<[u16; 256]>> =
    LazyLock::new(|| (0..=255u8).map(|scale| std::array::from_fn(|code| product(code as u8, scale))).collect());

pub(crate) fn fill(
    codes: Tensor<'_>,
    scales: Tensor<'_>,
    offset: usize,
    dst: &mut [u8],
    scratch: &mut Vec<u8>,
) -> Result<()> {
    // Rank blocks and tensor starts are both multiples of 64 bytes (one output group).
    if !offset.is_multiple_of(64) || !dst.len().is_multiple_of(64) {
        return Err(invalid("partial MXFP8 group in rank block"));
    }
    let count = dst.len() / 2;
    scratch.resize(count + count / 32, 0);
    let (values, powers) = scratch.split_at_mut(count);
    codes.read_at(offset / 2, values)?;
    scales.read_at(offset / 64, powers)?;
    let groups = dst.as_chunks_mut::<64>().0.iter_mut().zip(values.as_chunks::<32>().0);
    for ((bytes, chunk), &power) in groups.zip(powers.iter()) {
        let table = &PRODUCTS[power as usize];
        for (out, &code) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(chunk) {
            let bits = table[code as usize];
            if bits & 0x7c00 == 0x7c00 {
                return Err(invalid(format!("MXFP8 code {code}, scale {power} is not finite in FP16")));
            }
            *out = bits.to_le_bytes();
        }
    }
    Ok(())
}

#[test]
fn powers_of_two_and_ties() {
    // 1, -1, 2^-9, 448, 2^-25 and 3 × 2^-25.
    for (code, scale, bits) in [
        (56, 127, 0x3c00),
        (184, 127, 0xbc00),
        (1, 127, 0x1800),
        (126, 127, 0x5f00),
        (56, 102, 0),
        (68, 102, 2),
        (128, 127, 0x8000),
    ] {
        assert_eq!(product(code, scale), bits);
    }
    assert_eq!(product(127, 127), 0x7e00);
    assert_eq!(product(1, 255), 0x7e00);
}
