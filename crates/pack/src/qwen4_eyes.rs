// SPDX-License-Identifier: Apache-2.0
//! One tower beside the text ranks. Its fingerprint binds it to exactly this pack.
use crate::layout::Split::Whole;
use crate::plan::{Plan, Source};
use crate::qwen4::FAMILY;
use crate::{ALIGN, Crc32c, Head, Layout, Pack, Rank, STEP, Weight, integer, invalid, wrong};
use std::io::{Error, ErrorKind, Result};
use std::path::Path;

pub const FILE: &str = "pictures.hpk";
pub const BLOCKS: usize = 27;
pub const IMAGE: u32 = 248056;
const D: usize = 1152;
const FF: usize = 4304;

/// The file has no per-card split. Each weight keeps its checkpoint name and axes.
fn shapes() -> Vec<(String, Vec<usize>)> {
    let mut out = Vec::new();
    let mut add = |name: &str, shape: &[usize]| out.push((format!("model.visual.{name}"), shape.to_vec()));
    add("patch_embed.proj.weight", &[D, 3, 2, 16, 16]);
    add("patch_embed.proj.bias", &[D]);
    add("pos_embed.weight", &[2304, D]);
    for i in 0..BLOCKS {
        for (name, shape) in [
            ("norm1.weight", &[D][..]), ("norm1.bias", &[D]), ("attn.qkv.weight", &[3 * D, D]),
            ("attn.qkv.bias", &[3 * D]), ("attn.proj.weight", &[D, D]), ("attn.proj.bias", &[D]),
            ("norm2.weight", &[D]), ("norm2.bias", &[D]), ("mlp.linear_fc1.weight", &[FF, D]),
            ("mlp.linear_fc1.bias", &[FF]), ("mlp.linear_fc2.weight", &[D, FF]), ("mlp.linear_fc2.bias", &[D]),
        ] {
            add(&format!("blocks.{i}.{name}"), shape);
        }
    }
    add("merger.norm.weight", &[D]);
    add("merger.norm.bias", &[D]);
    add("merger.linear_fc1.weight", &[4 * D, 4 * D]);
    add("merger.linear_fc1.bias", &[4 * D]);
    add("merger.linear_fc2.weight", &[2048, 4 * D]);
    add("merger.linear_fc2.bias", &[2048]);
    out
}

fn settings(source: &Source, first: &Pack) -> Result<json::Object> {
    let config = source.config.at("config");
    let v = config.field("vision_config").map_err(wrong)?;
    if config.field("model_type").and_then(|x| x.text()).map_err(wrong)? != FAMILY
        || first.head().family != FAMILY
        || v.field("hidden_act").and_then(|x| x.text()).map_err(wrong)? != "gelu_pytorch_tanh"
        || !v.field("deepstack_visual_indexes").and_then(|x| x.list()).map_err(wrong)?.is_empty()
    {
        return Err(invalid("expected the Qwen4 MoE picture tower and text pack"));
    }
    for (at, name, expected) in [
        (&config, "image_token_id", IMAGE as usize), (&config, "vision_start_token_id", 248053), (&config, "vision_end_token_id", 248054),
        (&v, "depth", BLOCKS), (&v, "hidden_size", D), (&v, "intermediate_size", FF), (&v, "num_heads", 16),
        (&v, "patch_size", 16), (&v, "in_channels", 3), (&v, "temporal_patch_size", 2), (&v, "spatial_merge_size", 2),
        (&v, "num_position_embeddings", 2304), (&v, "out_hidden_size", 2048),
    ] {
        let got = integer(at.field(name).map_err(wrong)?)?;
        if got != expected {
            return Err(invalid(format!("{}.{name} is {got}, expected {expected}", at.way)));
        }
    }
    // Check the release against the unsharded input table, including the picture delimiters.
    let name = "embed_tokens.weight";
    let src = source.checkpoint.get(&format!("model.language_model.{name}"))?;
    let dst = first.head().weight(name)?;
    if src.extent.dtype != crate::safetensors::Dtype::BF16 || src.extent.shape != [248320, 2048] || dst.shape != src.extent.shape || dst.layout != Layout::Fp16 {
        return Err(invalid("expected Qwen4 BF16 text embeddings and their packed halves"));
    }
    let offset = 248053 * 4096;
    let mut theirs = vec![0; 4 * 4096];
    src.read_at(offset, &mut theirs)?;
    for pair in theirs.as_chunks_mut::<2>().0 {
        *pair = crate::layout::half(u16::from_le_bytes(*pair)).to_le_bytes();
    }
    let mut ours = vec![0; theirs.len()];
    first.read_at(dst.offset + offset, &mut ours)?;
    if theirs != ours {
        return Err(invalid("Qwen4 picture tokens differ from this text pack"));
    }
    Ok(v.object().map_err(wrong)?.clone())
}

pub fn write(source: &Path, folder: &Path, workers: usize) -> Result<Head> {
    let dest = folder.join(FILE);
    match dest.symlink_metadata() {
        Ok(_) => return Err(Error::new(ErrorKind::AlreadyExists, format!("{} exists", dest.display()))),
        Err(e) if e.kind() == ErrorKind::NotFound => (),
        Err(e) => return Err(e),
    }
    let first = Pack::open(folder.join("rank0.hpk"))?;
    let source = Source::open(source)?;
    let mut plan = Plan::new(FAMILY, settings(&source, &first)?, Rank::new(0, 1)?);
    plan.pictures = true;
    let mut section = plan.section(&source, "", "");
    for (name, shape) in shapes() {
        section.half(&name, &shape, Whole)?;
    }
    let partial = folder.join("pictures.partial");
    let head = crate::write::write_rank(plan, &first.head().fingerprint, &partial, workers, Crc32c::new()?)?;
    std::fs::rename(partial, dest)?;
    std::fs::File::open(folder)?.sync_all()?;
    Ok(head)
}

/// Only an absent file means text alone. A broken link or a tower for another pack is an error.
pub fn open(folder: &Path, text: &Head) -> Result<Option<Pack>> {
    let path = folder.join(FILE);
    match path.symlink_metadata() {
        Ok(_) => (),
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    }
    let file = Pack::open(path)?;
    let head = file.head();
    let mut end = 0;
    let expected = shapes().into_iter().map(|(name, shape)| {
        let layout = Layout::Fp16;
        let bytes = layout.bytes(&shape).expect("known tower shape");
        let offset = usize::next_multiple_of(end, ALIGN);
        end = offset + bytes;
        Weight { name, layout, shape, offset, bytes }
    }).collect::<Vec<_>>();
    if head.family != FAMILY || text.family != FAMILY || !head.pictures || head.drafter.is_some()
        || head.rank != Rank::new(0, 1)? || head.fingerprint != text.fingerprint
        || head.tensors != expected || head.data_bytes != end.next_multiple_of(STEP)
    {
        return Err(invalid("pictures.hpk does not match this Qwen4 text pack or tower"));
    }
    Ok(Some(file))
}
