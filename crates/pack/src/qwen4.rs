// SPDX-License-Identifier: Apache-2.0
//! Qwen4-35B-A3B. The host looks up sixteen short rows per token. Keep the
//! large table once beside the images and bind its checksums into every head.
use crate::fingerprint::fingerprint;
use crate::layout::Split::{Inputs, Outputs, Whole};
use crate::plan::{Plan, Section, Source};
use crate::safetensors::{Dtype, Tensor};
use crate::{Head, Rank, invalid, wrong};
use json::{Object, Value};
use std::fs::{self, File};
use std::io::{Result, Write};
use std::path::Path;

#[path = "qwen4_draft.rs"]
pub mod draft;
#[path = "qwen4_panels.rs"]
pub(crate) mod panels;
use panels::Packing;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    Rows,
    Panels,
    Dual,
}

impl Form {
    fn marker(self) -> u8 {
        match self {
            Self::Rows => 0,
            Self::Panels => 1,
            Self::Dual => 2,
        }
    }
}

pub const FAMILY: &str = "qwen4_moe";
pub const TABLE: &str = "ple.fp8";
pub fn host_tables() -> Object {
    let mut tables = Object::default();
    tables.set(TABLE, SHARDS * SHARD_BYTES);
    tables
}
pub const SHARDS: usize = 128;
pub const SHARD_BYTES: usize = 1_250_028 * 128;
const ROOT: &str = "model.language_model.";
const LEX: &str = "model.language_model.layers.1.ple.ple_embedding.";
const H: usize = 2048;
const W: usize = 8192;
const I: usize = 512;
const V: usize = 248320;
const E: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    Delta,
    Indexed,
}

/// The sizes shared between the writer and the family. These doors are
/// specialized, so reject an incompatible head before any allocation.
#[derive(Clone, Debug, PartialEq)]
pub struct Sizes {
    pub layers: [Mixer; 40],
    pub vocab: u32,
    pub longest: u32,
    pub theta: f32,
    pub eos: u32,
    pub scale: f32,
    pub multipliers: [i64; 3],
    pub offsets: [i64; 16],
    pub moduli: [i64; 16],
    pub checksums: [u32; SHARDS],
}

fn array<T: TryFrom<i64>, const N: usize>(obj: &Object, name: &str) -> Result<[T; N]> {
    let raw = obj.get(name).ok_or_else(|| invalid(format!("missing {name}")))?;
    let values = raw.at(name).list().map_err(wrong)?.into_iter().map(|n| n.whole::<T>().map_err(wrong)).collect::<Result<Vec<_>>>()?;
    values.try_into().map_err(|_| invalid(format!("expected {N} entries in {name}")))
}

impl Sizes {
    pub fn read(obj: &Object) -> Result<Self> {
        let root = Value::Object(obj.clone());
        let text = root.at("text_config");
        if text.field("model_type").and_then(|v| v.text()).map_err(wrong)? != "qwen4_moe_text"
            || text.field("mamba_ssm_dtype").and_then(|v| v.text()).map_err(wrong)? != "float32"
        {
            return Err(invalid("expected Qwen4 MoE text with FP32 recurrent state"));
        }
        let number = |key| text.field(key).and_then(|n| n.whole::<u32>()).map_err(wrong);
        for (key, expected) in [
            ("hidden_size", 2048),
            ("vocab_size", 248320),
            ("num_hidden_layers", 40),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 2),
            ("head_dim", 256),
            ("full_attention_interval", 4),
            ("hc_count", 4),
            ("hc_lowrank", 256),
            ("linear_num_key_heads", 16),
            ("linear_num_value_heads", 32),
            ("linear_key_head_dim", 128),
            ("linear_value_head_dim", 128),
            ("linear_conv_kernel_dim", 4),
            ("indexer_budget", 2048),
            ("indexer_compress_ratio", 4),
            ("indexer_head_dim", 128),
            ("indexer_kv_heads", 1),
            ("indexer_n_heads", 4),
            ("num_experts", 256),
            ("num_experts_per_tok", 8),
            ("moe_intermediate_size", 512),
            ("shared_expert_intermediate_size", 512),
            ("ple_embed_dim", 2048),
            ("ple_conv_kernel_size", 4),
            ("ngram_size", 3),
            ("heads_per_ngram", 8),
            ("split_ngram_parts", 128),
            ("max_position_embeddings", 1048576),
            ("eos_token_id", 248044),
        ] {
            if number(key)? != expected {
                return Err(invalid(format!("Qwen4 requires {key}={expected}")));
            }
        }
        let rope = text.field("rope_parameters").map_err(wrong)?;
        let theta = rope.field("rope_theta").and_then(|n| n.real()).map_err(wrong)?;
        if theta != 10_000_000.0
            || rope.field("partial_rotary_factor").and_then(|n| n.real()).map_err(wrong)? != 0.25
            || rope.field("rope_type").and_then(|v| v.text()).map_err(wrong)? != "default"
            || text.field("rms_norm_eps").and_then(|n| n.real()).map_err(wrong)? != 1e-6
            || text.field("hidden_act").and_then(|n| n.text()).map_err(wrong)? != "silu"
            || text.field("output_gate_type").and_then(|n| n.text()).map_err(wrong)? != "sigmoid"
            || text.field("attention_bias").and_then(|n| n.yes()).map_err(wrong)?
            || text.field("tie_word_embeddings").and_then(|n| n.yes()).map_err(wrong)?
            || obj.get("norm_topk_prob").is_some_and(|v| v != &Value::Bool(true))
            || array::<u32, 1>(obj, "ple_layer_ids")? != [2]
        {
            return Err(invalid("incompatible Qwen4 rotation, norm, gates or embedding"));
        }
        let types = text.field("layer_types").and_then(|v| v.list()).map_err(wrong)?;
        let mut layers = [Mixer::Delta; 40];
        if types.len() != layers.len() {
            return Err(invalid("expected 40 layer types"));
        }
        for (i, ty) in types.iter().enumerate() {
            layers[i] = match (i % 4, ty.text().map_err(wrong)?) {
                (3, "full_attention") => Mixer::Indexed,
                (0..=2, "linear_attention") => Mixer::Delta,
                _ => return Err(invalid(format!("wrong Qwen4 mixer at layer {i}"))),
            };
        }
        let scale = text.field("ple_scale").and_then(|v| v.real()).map_err(wrong)?;
        let offsets = array::<i64, 16>(obj, "ngram_heads_offsets")?;
        let moduli = array::<i64, 16>(obj, "ngram_heads_vocab_sizes")?;
        let multipliers = array::<i64, 3>(obj, "layer_multipliers")?;
        let mut start = 0;
        for (&offset, &count) in offsets.iter().zip(&moduli) {
            if offset != start || count <= 0 || count > (SHARDS * SHARD_BYTES / 128) as i64 - start {
                return Err(invalid("PLE head outside table or non-contiguous"));
            }
            start += count;
        }
        if scale != 0.005126953125 || multipliers.iter().any(|&m| m <= 0 || m.checked_mul(V as i64 - 1).is_none()) {
            return Err(invalid("invalid PLE scale or multipliers"));
        }
        Ok(Self {
            layers,
            vocab: number("vocab_size")?,
            longest: number("max_position_embeddings")?,
            theta: theta as f32,
            eos: number("eos_token_id")?,
            scale: scale as f32,
            multipliers,
            offsets,
            moduli,
            checksums: array(obj, "ple_crc32c")?,
        })
    }
}

fn hc(s: &mut Section<'_, '_>, name: &str, inject: bool, form: Form) -> Result<()> {
    s.half(&format!("{name}.hc_norm.weight"), &[W], Whole)?;
    s.half(&format!("{name}.input_mix_weight_down.weight"), &[256, W], Whole)?;
    if form != Form::Rows {
        if inject {
            s.half(&format!("{name}.block_inject_weight.weight"), &[4, W], Whole)?;
        }
        s.qwen(&format!("{name}.down.m8"), Packing::Down { inject })?;
    }
    s.half(&format!("{name}.input_mix_weight_up.weight"), &[W, 256], Whole)?;
    if form != Form::Rows {
        s.qwen(&format!("{name}.up.m8"), Packing::Up)?;
    } else if inject {
        s.half(&format!("{name}.block_inject_weight.weight"), &[4, W], Whole)?;
    }
    Ok(())
}

fn mixer(s: &mut Section<'_, '_>, kind: Mixer, form: Form) -> Result<()> {
    match kind {
        Mixer::Delta => {
            // These rows form one [12352,H] projection.
            for (key, rows) in [("qkv", W), ("z", 4096)] {
                s.half(&format!("linear_attn.in_proj_{key}.weight"), &[rows, H], Whole)?;
            }
            if form != Form::Rows {
                s.qwen("linear_attn.in_proj.qpn8", Packing::Delta)?;
                if form == Form::Dual {
                    s.half("linear_attn.in_proj_qkv.weight", &[W, H], Whole)?;
                    s.half("linear_attn.in_proj_z.weight", &[4096, H], Whole)?;
                }
            }
            for key in ["b", "a"] {
                s.half(&format!("linear_attn.in_proj_{key}.weight"), &[32, H], Whole)?;
            }
            s.half("linear_attn.conv1d.weight", &[W, 1, 4], Whole)?;
            s.half("linear_attn.A_log", &[32], Whole)?;
            s.half("linear_attn.dt_bias", &[32], Whole)?;
            s.half("linear_attn.norm.weight", &[128], Whole)?;
            s.half("linear_attn.out_proj.weight", &[H, 4096], Whole)?;
            if form != Form::Rows {
                s.qwen("linear_attn.out_proj.qpn8", Packing::Dense)?;
                if form == Form::Dual {
                    s.half("linear_attn.out_proj.weight", &[H, 4096], Whole)?;
                }
            }
        }
        Mixer::Indexed => {
            for (key, rows) in [("q_proj", W), ("k_proj", 512), ("v_proj", 512), ("indexer.index_qk_proj", 640)] {
                s.half(&format!("self_attn.{key}.weight"), &[rows, H], Whole)?;
            }
            if form != Form::Rows {
                s.qwen("self_attn.in_proj.qpn8", Packing::Indexed)?;
                if form == Form::Dual {
                    for (key, rows) in [("q_proj", W), ("k_proj", 512), ("v_proj", 512), ("indexer.index_qk_proj", 640)] {
                        s.half(&format!("self_attn.{key}.weight"), &[rows, H], Whole)?;
                    }
                }
            }
            for key in ["q", "k"] {
                s.half(&format!("self_attn.{key}_norm.weight"), &[256], Whole)?;
                s.half(&format!("self_attn.indexer.{key}_layernorm.weight"), &[128], Whole)?;
            }
            s.half("self_attn.o_proj.weight", &[H, 4096], Whole)?;
            if form != Form::Rows {
                s.qwen("self_attn.o_proj.qpn8", Packing::Dense)?;
                if form == Form::Dual {
                    s.half("self_attn.o_proj.weight", &[H, 4096], Whole)?;
                }
            }
        }
    }
    Ok(())
}

fn router_and_shared(s: &mut Section<'_, '_>) -> Result<()> {
    s.half("mlp.gate.weight", &[E, H], Whole)?;
    s.half("mlp.shared_expert_gate.weight", &[1, H], Whole)?;
    for key in ["gate", "up"] {
        s.half(&format!("mlp.shared_expert.{key}_proj.weight"), &[I, H], Whole)?;
    }
    s.half("mlp.shared_expert.down_proj.weight", &[H, I], Whole)
}

fn experts(s: &mut Section<'_, '_>) -> Result<()> {
    let w13: Vec<_> = (0..E).flat_map(|e| ["gate", "up"].map(|p| format!("mlp.experts.{e}.{p}_proj"))).collect();
    let w2: Vec<_> = (0..E).map(|e| format!("mlp.experts.{e}.down_proj")).collect();
    s.panels(&w13.iter().map(|n| (n.as_str(), I, H, Outputs)).collect::<Vec<_>>())?;
    s.panels(&w2.iter().map(|n| (n.as_str(), H, I, Inputs)).collect::<Vec<_>>())
}

fn describe<'a>(src: &'a Source, obj: Object, sizes: &Sizes, rank: Rank, form: Form) -> Result<Plan<'a>> {
    let mut p = Plan::new(FAMILY, obj, rank);
    p.section(src, ROOT, "").half("embed_tokens.weight", &[V, H], Whole)?;
    for (i, &kind) in sizes.layers.iter().enumerate() {
        let name = format!("layers.{i}.");
        let input = format!("{ROOT}{name}");
        let mut s = p.section(src, &input, &name);
        if i == 1 {
            s.half("ple.key_proj.weight", &[W, H], Whole)?;
            s.half("ple.value_proj.weight", &[H, H], Whole)?;
            for what in ["key", "query", "conv"] {
                s.half(&format!("ple.norm_{what}.weight"), &[W], Whole)?;
            }
            s.half("ple.conv1d.weight", &[W, 1, 4], Whole)?;
        }
        hc(&mut s, "attn_hyper_connection", true, form)?;
        mixer(&mut s, kind, form)?;
        hc(&mut s, "mlp_hyper_connection", true, form)?;
        router_and_shared(&mut s)?;
        let start = p.pieces.len();
        experts(&mut p.section(src, &input, &name))?;
        // The generic W13 kernel takes only one scale per expert.
        for [gate, up] in p.pieces[start..start + E * 2].as_chunks::<2>().0 {
            if gate.weight.layout.global_scale() != up.weight.layout.global_scale() {
                return Err(invalid(format!("gate/up scales disagree for {}", gate.weight.name)));
            }
        }
    }
    hc(&mut p.section(src, ROOT, ""), "hyper_connection_mixer", false, form)?;
    if form != Form::Rows {
        let mut s = p.section(src, "", "");
        s.half("lm_head.weight", &[V, H], Outputs)?;
        s.qwen("lm_head.qpn4", Packing::Head)?;
    }
    p.section(src, "", "").half("lm_head.weight", &[V, H], Outputs)?;
    Ok(p)
}

fn lexical<'a>(src: &'a Source, sizes: &mut Object) -> Result<Vec<Tensor<'a>>> {
    let get = |name: &str, dtype, shape: &[usize]| {
        let t = src.checkpoint.get(&format!("{LEX}{name}"))?;
        if t.extent.dtype != dtype || t.extent.shape != shape {
            return Err(invalid(format!("wrong PLE shape or type for {name}")));
        }
        Ok(t)
    };
    for (key, n) in [("layer_multipliers", 3), ("ngram_heads_offsets", 16), ("ngram_heads_vocab_sizes", 16)] {
        let mut bytes = vec![0; 8 * n];
        get(key, Dtype::I64, &[n])?.read_at(0, &mut bytes)?;
        sizes.set(key, bytes.as_chunks::<8>().0.iter().copied().map(i64::from_le_bytes).collect::<Vec<_>>());
    }
    let mut bytes = [0; 4];
    get("ngram_embedding.weight_scale", Dtype::F32, &[1])?.read_at(0, &mut bytes)?;
    let scale = f32::from_le_bytes(bytes);
    if !scale.is_finite() {
        return Err(invalid("nonfinite PLE scale"));
    }
    sizes.set("ple_scale", f64::from(scale));
    (0..SHARDS).map(|i| get(&format!("ngram_embedding.shard_{i}.weight"), Dtype::E4M3, &[1250028, 128])).collect()
}

/// The stock writer expects four assets at the root. Qwen ships three
/// under tokenizer-compat, and has a fifth, host-only weight file.
pub(crate) fn build(main: &Source, draft: Option<&Source>, paths: (&Path, &Path), cards: usize, workers: usize, form: Form) -> Result<Vec<Head>> {
    if !matches!(cards, 1 | 2 | 4) {
        return Err(invalid("Qwen4 text target expects 1, 2 or 4 ranks"));
    }
    let (source, output) = paths;
    let mut obj = main.config.at("config").field("text_config").and_then(|t| t.object()).map_err(wrong)?.clone();
    let shards = lexical(main, &mut obj)?;
    obj.set("host_tables", host_tables());
    obj.set("ple_crc32c", vec![0u32; SHARDS]);
    let sizes = Sizes::read(&obj)?;
    if form != Form::Rows {
        obj.set("qwen_panels", form.marker());
    }
    let mut plans = (0..cards).map(|r| describe(main, obj.clone(), &sizes, Rank::new(r, cards)?, form)).collect::<Result<Vec<_>>>()?;
    if let Some(source) = draft {
        for plan in &mut plans {
            draft::append(plan, source, form)?;
        }
    }
    let mut assets = Vec::new();
    for name in ["tokenizer.json", "chat_template.jinja", "tokenizer_config.json", "generation_config.json"] {
        let dir = if name == "generation_config.json" { source.to_path_buf() } else { source.join("tokenizer-compat") };
        let data = fs::read(dir.join(name))?;
        if data.is_empty() {
            return Err(invalid(format!("empty {name}")));
        }
        assets.push((name, data));
    }
    let digest = match form {
        Form::Rows => fingerprint(main, draft, &assets, workers)?,
        Form::Panels | Form::Dual => {
            // A prompt cached under FP16 must not be restored under INT8.
            let mut inputs = assets.clone();
            inputs.push(("qwen_panels", vec![form.marker()]));
            fingerprint(main, draft, &inputs, workers)?
        }
    };
    crate::write::finish(output, plans, assets, digest, workers, |output, crc, plans| {
        let mut host = File::create_new(output.join(TABLE))?;
        let mut checksums = Vec::with_capacity(SHARDS);
        let mut buffer = vec![0; SHARD_BYTES];
        for shard in shards {
            shard.read_at(0, &mut buffer)?;
            checksums.push(crc.checksum(&buffer));
            host.write_all(&buffer)?;
        }
        host.sync_all()?;
        for plan in plans {
            plan.sizes.set("ple_crc32c", checksums.clone());
        }
        Ok(())
    })
}

/// The panel profile is explicit until the serving doors are registered.
pub fn pack_panels(source: &Path, drafter: Option<&Path>, output: &Path, cards: usize, workers: usize) -> Result<Vec<Head>> {
    pack_profile(source, drafter, output, cards, workers, Form::Panels)
}

/// Retain the target's FP16 rows for prompt passes.
pub fn pack_dual(source: &Path, drafter: Option<&Path>, output: &Path, cards: usize, workers: usize) -> Result<Vec<Head>> {
    pack_profile(source, drafter, output, cards, workers, Form::Dual)
}

fn pack_profile(source: &Path, drafter: Option<&Path>, output: &Path, cards: usize, workers: usize, form: Form) -> Result<Vec<Head>> {
    if workers == 0 || workers > std::thread::available_parallelism()?.get() || !matches!(cards, 1 | 2 | 4) {
        return Err(invalid("expected an available worker count and 1, 2 or 4 Qwen4 ranks"));
    }
    if output.try_exists()? {
        return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, format!("{} exists", output.display())));
    }
    let main = Source::open(source)?;
    if main.config.at("config").field("model_type").and_then(|x| x.text()).map_err(wrong)? != FAMILY {
        return Err(invalid("--qwen-panels requires a Qwen4 checkpoint"));
    }
    let draft = drafter.map(Source::open).transpose()?;
    build(&main, draft.as_ref(), (source, output), cards, workers, form)
}
