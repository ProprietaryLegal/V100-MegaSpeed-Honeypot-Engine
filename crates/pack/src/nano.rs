// SPDX-License-Identifier: Apache-2.0
//! Mistral 5 Nano preview. A rank stripes the intermediate width, never
//! the expert IDs. Each group of 512 code planes or scales stays contiguous.
use crate::safetensors::{Checkpoint, Dtype, Tensor};
use crate::{ALIGN, Rank, STEP, invalid, wrong};
use json::{Object, Value};
use std::io::Result;

mod rows;
pub use rows::pack_rows;

pub const FAMILY: &str = "mistral5";
const ORDER: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
const D: usize = 3072;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    Gdp,
    Dsa,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    None,
    Dense(usize),
    Experts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub index: usize,
    pub mixer: Mixer,
    pub feed: Feed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub blocks: Vec<Block>,
    pub longest: u32,
    pub vocab: u32,
    pub depth: u32,
}

impl Sizes {
    pub fn read(obj: &Object) -> Result<Self> {
        let value = Value::Object(obj.clone());
        let root = value.at("params");
        let get = |path: &str| path.split('.').try_fold(value.at("params"), |o, k| o.field(k)).map_err(wrong);
        for (key, expected) in [
            ("dim", D),
            ("n_layers", 72),
            ("n_heads", 16),
            ("head_dim", 256),
            ("n_kv_heads", 1),
            ("vocab_size", 262144),
            ("hidden_dim", 12288),
            ("max_position_embeddings", 1048576),
            ("gdp.n_qk_heads", 24),
            ("gdp.n_v_heads", 24),
            ("gdp.qk_head_dim", 128),
            ("gdp.v_head_dim", 64),
            ("gdp.conv_kernel_size", 4),
            ("gdp.num_householder", 3),
            ("moe.num_experts", 512),
            ("moe.num_experts_per_tok", 10),
            ("moe.expert_latent_dim", 768),
            ("moe.expert_hidden_dim", 4096),
            ("moe.num_expert_groups", 1),
            ("moe.num_shared_experts", 1),
            ("mtp.n_layers", 1),
            ("mtp.depth", 3),
            ("quantization.block_size_in", 32),
            ("quantization.block_size_out", 1),
        ] {
            if crate::integer(get(key)?)? != expected {
                return Err(invalid(format!("expected {key}={expected}")));
            }
        }
        for p in ["dsa", "mtp.dsa"] {
            let d = get(p)?;
            for (k, n) in [("topk", 2048), ("head_dim", 128), ("n_heads", 4), ("rope_head_dim", 0)] {
                if crate::integer(d.field(k).map_err(wrong)?)? != n {
                    return Err(invalid(format!("expected {p}.{k}={n}")));
                }
            }
            if d.field("norm_eps").and_then(|e| e.real()).map_err(wrong)? != 1e-6 {
                return Err(invalid(format!("wrong {p} epsilon")));
            }
        }
        for (key, expected) in [
            ("norm_eps", 1e-5),
            ("moe.routed_scale", 3.16),
            ("squared_relu_tanh_clamp_scale", 16.),
            ("residual.wide_residual.num_residuals", 3.),
            ("residual.wide_residual.retention.max_forget", 0.1),
        ] {
            if get(key)?.real().map_err(wrong)? != expected {
                return Err(invalid(format!("expected {key}={expected}")));
            }
        }
        for (key, expected) in [
            ("nope", "nope"),
            ("mtp.nope", "nope"),
            ("mtp.norm_strategy", "megatron"),
            ("mtp.target_activation_layers", "-1"),
            ("gdp.output_gate", "mamba2"),
            ("gdp.decay.activation", "softplus"),
            ("moe.renorm_strategy", "NORMALIZED_SIGMOID"),
            ("moe.router_bias_space", "score"),
            ("ffn_type", "squared_relu"),
            ("moe.experts_fake_quant", "mxfp4"),
            ("hybrid_layer_pattern", ORDER),
            ("layer_naming_convention", "megatron"),
            ("quantization.qformat_weight", "fp8_e4m3"),
        ] {
            if get(key)?.text().map_err(wrong)? != expected {
                return Err(invalid(format!("expected {key}={expected}")));
            }
        }
        for (key, expected) in [
            ("tied_embeddings", false),
            ("unemb_logits_in_fp32", true),
            ("moe.expert_latent_rms_norm", true),
            ("moe.use_load_balancing_bias", true),
            ("moe.shortcut_moe_pos1", true),
            ("mtp.is_moe", true),
            ("mtp.shortcut_moe", true),
            ("residual.wide_residual.wide_embedding", false),
            ("converted.PackMxfp4RoutedExperts", true),
            ("quantization.use_ue8m0_for_qscales", true),
            ("dsa.ssmax_scaling", false),
            ("mtp.dsa.ssmax_scaling", false),
            ("ssmax_scaling", false),
        ] {
            if get(key)?.yes().map_err(wrong)? != expected {
                return Err(invalid(format!("expected {key}={expected}")));
            }
        }
        let pattern = root
            .field("hybrid_layer_pattern")
            .and_then(|p| p.text())
            .map_err(wrong)?
            .as_bytes();
        let sharing = get("dsa.sharing")?.text().map_err(wrong)?;
        if !sharing
            .split(',')
            .eq(pattern.iter().map(|&c| if c == b'*' { "full" } else { "off" }))
        {
            return Err(invalid("unexpected DSA sharing pattern"));
        }
        let mut blocks = Vec::new();
        for (i, &c) in pattern.iter().enumerate() {
            let mixer = match c {
                b'M' => Mixer::Gdp,
                b'*' => Mixer::Dsa,
                _ => continue,
            };
            let feed = match pattern.get(i + 1) {
                Some(b'E') => Feed::Experts,
                Some(b'-') => Feed::Dense(i + 1),
                _ => Feed::None,
            };
            blocks.push(Block { index: i, mixer, feed });
        }
        if let Some(test) = obj.get("test_layers") {
            if test.at("test_layers").whole::<usize>().map_err(wrong)? != 7 {
                return Err(invalid("only the seven-position Nano cut is defined"));
            }
            blocks.retain(|b| b.index < 7);
        }
        Ok(Self {
            blocks,
            longest: get("max_position_embeddings")?.whole().map_err(wrong)?,
            vocab: get("vocab_size")?.whole().map_err(wrong)?,
            depth: get("mtp.depth")?.whole().map_err(wrong)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    Half,
    Float,
    Codes,
    Scales,
}
use Storage::*;

impl Storage {
    fn dtype(self) -> Dtype {
        match self {
            Half => Dtype::BF16,
            Float => Dtype::F32,
            Codes | Scales => Dtype::U8,
        }
    }

    fn bytes(self, n: usize) -> usize {
        match self {
            Half => 2 * n,
            Float => 4 * n,
            Codes => n / 2,
            Scales => n,
        }
    }
}

#[derive(Clone, Copy)]
enum Cut {
    All,
    Rows,
    Columns,
}
use Cut::*;

/// Dimensions are logical elements. Only Codes packs two per byte.
#[derive(Clone, Debug)]
pub struct Plane {
    pub name: String,
    pub storage: Storage,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub bytes: usize,
    source: Vec<usize>,
    start: usize,
    stride: usize,
    width: usize,
}

impl Plane {
    pub fn tensor<'a>(&self, checkpoint: &'a Checkpoint) -> Result<Tensor<'a>> {
        let t = checkpoint.get(&self.name)?;
        if t.extent.dtype != self.storage.dtype() || t.extent.shape != self.source {
            return Err(invalid(format!(
                "{} expected {:?} {:?}, got {:?} {:?}",
                self.name,
                self.storage.dtype(),
                self.source,
                t.extent.dtype,
                t.extent.shape
            )));
        }
        Ok(t)
    }

    /// The block writer can split a matrix in the middle of any row.
    pub fn fill(&self, src: Tensor<'_>, offset: usize, dst: &mut [u8], scratch: &mut Vec<u8>) -> Result<()> {
        if dst.is_empty()
            || offset > self.bytes
            || dst.len() > self.bytes - offset
            || (self.storage == Half && !(offset | dst.len()).is_multiple_of(2))
        {
            return Err(invalid(format!("invalid block within {}", self.name)));
        }
        if self.width == self.stride {
            src.read_at(self.start + offset, dst)?;
        } else {
            let first = offset / self.width;
            let left = offset % self.width;
            let rows = (left + dst.len()).div_ceil(self.width);
            // Read the intervening columns once instead of one system call per row.
            scratch.resize((rows - 1) * self.stride + self.width, 0);
            src.read_at(self.start + first * self.stride, scratch)?;
            for (i, row) in scratch.chunks(self.stride).enumerate() {
                let begin = i * self.width;
                let a = left.max(begin);
                let b = (left + dst.len()).min(begin + self.width);
                dst[a - left..b - left].copy_from_slice(&row[a - begin..b - begin]);
            }
        }
        if self.storage == Half {
            for word in dst.as_chunks_mut::<2>().0 {
                let h = crate::layout::half(u16::from_le_bytes(*word));
                if h & 0x7c00 == 0x7c00 {
                    return Err(invalid(format!("{} cannot fit in FP16", self.name)));
                }
                *word = h.to_le_bytes();
            }
        } else if self.storage == Scales && dst.contains(&255) {
            return Err(invalid(format!("invalid UE8M0 in {}", self.name)));
        }
        Ok(())
    }
}

pub struct Image {
    pub planes: Vec<Plane>,
    pub bytes: usize,
    rank: Rank,
}

impl Image {
    pub fn new(sizes: &Sizes, rank: Rank) -> Result<Self> {
        if !matches!(rank.count(), 2 | 4) {
            return Err(invalid("Nano requires two or four ranks"));
        }
        if sizes.blocks.len() == 4 && rank.count() != 2 {
            return Err(invalid("Nano cut requires exactly two ranks"));
        }
        let mut p = Self {
            planes: Vec::new(),
            bytes: 0,
            rank,
        };
        p.half("tok_embeddings.weight", &[262144, D], Rows);
        for b in &sizes.blocks {
            let prefix = format!("layers.{}.", b.index);
            p.connection(&prefix, "attention");
            match b.mixer {
                Mixer::Gdp => p.gdp(&prefix),
                Mixer::Dsa => p.dsa(&prefix),
            }
            match b.feed {
                Feed::None => (),
                Feed::Dense(i) => {
                    let pre = format!("layers.{i}.");
                    p.connection(&pre, "ffn");
                    p.ffn(&pre, "ffn.ffn", 12288);
                }
                Feed::Experts => {
                    p.connection(&prefix, "ffn");
                    p.half(&format!("{prefix}shortcut_moe_reader.read_logit"), &[3], All);
                    p.experts(&prefix);
                }
            }
        }
        p.half("wide_residual_readout.read_logit", &[3], All);
        p.half("norm.weight", &[D], All);
        p.half("output.weight", &[262144, D], Rows);
        for key in [
            "mtp_norm_e",
            "mtp_norm_h",
            "mtp_norm",
            "mtp_layers.0.attention_norm",
            "mtp_layers.0.ffn_norm",
        ] {
            p.half(&format!("{key}.weight"), &[D], All);
        }
        p.half("mtp_linear.weight", &[D, 2 * D], All);
        p.dsa("mtp_layers.0.");
        p.experts("mtp_layers.0.");
        p.bytes = p.bytes.next_multiple_of(STEP);
        Ok(p)
    }

    pub fn check(&self, c: &Checkpoint) -> Result<()> {
        for plane in &self.planes {
            plane.tensor(c)?;
        }
        Ok(())
    }

    fn add(&mut self, name: String, dims: &[usize], storage: Storage, cut: Cut) {
        let mut source = dims.to_vec();
        if storage == Codes {
            source[1] /= 2;
        }
        let mut shape = dims.to_vec();
        let (rank, n) = (self.rank.index(), self.rank.count());
        let stride = storage.bytes(dims.get(1).copied().unwrap_or(1));
        let start = match cut {
            All => 0,
            Rows => {
                shape[0] /= n;
                rank * shape[0] * stride
            }
            Columns => {
                shape[1] /= n;
                rank * (stride / n)
            }
        };
        let width = storage.bytes(shape.get(1).copied().unwrap_or(1));
        let bytes = width * shape[0];
        let offset = self.bytes.next_multiple_of(ALIGN);
        self.planes.push(Plane {
            name,
            storage,
            shape,
            offset,
            bytes,
            source,
            start,
            stride,
            width,
        });
        self.bytes = offset + bytes;
    }

    fn half(&mut self, name: &str, dims: &[usize], cut: Cut) {
        self.add(name.into(), dims, Half, cut);
    }

    fn connection(&mut self, p: &str, part: &str) {
        for name in ["reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"] {
            self.half(&format!("{p}{part}_connection.{name}"), &[3], All);
        }
        self.half(&format!("{p}{part}_norm.weight"), &[D], All);
    }

    fn gdp(&mut self, p: &str) {
        for (key, n) in [
            ("wq", 3072),
            ("wk", 9216),
            ("wv", 4608),
            ("wo_gate", 1536),
            ("w_decay", 24),
            ("w_beta", 72),
        ] {
            self.half(&format!("{p}attention.{key}.weight"), &[n, D], Rows);
        }
        for (key, n) in [("q", 3072), ("k", 9216), ("v", 4608)] {
            self.half(&format!("{p}attention.{key}_conv1d.weight"), &[n, 4], Rows);
        }
        for key in ["A_log", "dt_bias"] {
            self.half(&format!("{p}attention.decay.{key}"), &[24], Rows);
        }
        self.half(&format!("{p}attention.o_norm.weight"), &[1536], Rows);
        self.half(&format!("{p}attention.wo.weight"), &[D, 1536], Columns);
    }

    fn dsa(&mut self, p: &str) {
        for (key, n) in [
            ("wq", 4096),
            ("wk", 256),
            ("wv", 256),
            ("indexer.wk", 128),
            ("indexer.weights_proj", 4),
            ("indexer.wq_b", 512),
        ] {
            self.half(
                &format!("{p}attention.{key}.weight"),
                &[n, D],
                if key == "wq" { Rows } else { All },
            );
        }
        for (key, n) in [("q_input_norm", D), ("k_norm", 128)] {
            for suffix in ["weight", "bias"] {
                self.half(&format!("{p}attention.indexer.{key}.{suffix}"), &[n], All);
            }
        }
        self.half(&format!("{p}attention.wo.weight"), &[D, 4096], Columns);
    }

    fn ffn(&mut self, p: &str, key: &str, n: usize) {
        self.half(&format!("{p}{key}.w1.weight"), &[n, D], Rows);
        self.half(&format!("{p}{key}.w2.weight"), &[D, n], Columns);
    }

    fn experts(&mut self, p: &str) {
        self.half(&format!("{p}shortcut_moe_pre_norm.weight"), &[D], All);
        self.half(&format!("{p}gate.weight"), &[512, D], All);
        self.add(format!("{p}router_biases"), &[512], Float, All);
        self.half(&format!("{p}routed_expert_down_proj.weight"), &[768, D], All);
        self.half(&format!("{p}routed_expert_norm.weight"), &[768], All);
        self.half(&format!("{p}routed_expert_up_proj.weight"), &[D, 768], All);
        self.ffn(p, "shared_experts", 4096);
        for (proj, n, k, cut) in [("w1", 4096, 768, Rows), ("w2", 768, 4096, Columns)] {
            for (suffix, storage, width) in [("weight", Codes, k), ("weight_scale", Scales, k / 32)] {
                for e in 0..512 {
                    self.add(format!("{p}experts.{e}.{proj}.{suffix}"), &[n, width], storage, cut);
                }
            }
        }
    }
}

/// A two-card cut keeps the actual embeddings, head, first GDP and DSA,
/// their dense and routed blocks, and the complete MTP.
pub fn trial(source: &std::path::Path, output: &std::path::Path, workers: usize) -> Result<Vec<crate::Head>> {
    if workers == 0 || workers > std::thread::available_parallelism()?.get() {
        return Err(invalid("invalid worker count for test pack"));
    }
    transform(source, output, Extent::ThroughFirstExperts, workers)
}

enum Extent {
    Full(usize),
    ThroughFirstExperts,
}

pub(crate) fn build(
    source: &std::path::Path,
    output: &std::path::Path,
    cards: usize,
    workers: usize,
) -> Result<Vec<crate::Head>> {
    transform(source, output, Extent::Full(cards), workers)
}

fn transform(source: &std::path::Path, output: &std::path::Path, extent: Extent, workers: usize) -> Result<Vec<crate::Head>> {
    use crate::{
        fingerprint::fingerprint,
        layout::Piece,
        plan::{Plan, Source},
    };
    use std::fs;
    let raw = fs::read(source.join("params.json"))?;
    let config = json::parse(&raw).map_err(wrong)?;
    let mut params = config.at("params").object().map_err(wrong)?.clone();
    if params.get("test_layers").is_some() {
        return Err(invalid("test_layers may only be set by nano-cut"));
    }
    let cards = match extent {
        Extent::Full(n) => n,
        Extent::ThroughFirstExperts => {
            params.set("test_layers", 7u32);
            2
        }
    };
    let sizes = Sizes::read(&params)?;
    let draft = config
        .at("params")
        .field("mtp")
        .and_then(|m| m.object())
        .map_err(wrong)?
        .clone();
    let main = Source {
        raw,
        config,
        checkpoint: Checkpoint::open(source)?,
        config_name: "params.json",
        bases: Default::default(),
    };
    let mut plans = Vec::new();
    for i in 0..cards {
        let rank = Rank::new(i, cards)?;
        let mut plan = Plan::new(FAMILY, params.clone(), rank);
        plan.drafter = Some(draft.clone());
        for plane in Image::new(&sizes, rank)?.planes {
            let tensor = plane.tensor(&main.checkpoint)?;
            plan.pieces.push(Piece::stripe(plane, tensor));
        }
        plans.push(plan);
    }
    let asset = fs::read(source.join("tekken.json"))?;
    if asset.is_empty() {
        return Err(invalid("empty tekken.json"));
    }
    let assets = vec![("tekken.json", asset)];
    let digest = fingerprint(&main, None, &assets, workers)?;
    crate::write::finish(output, plans, assets, digest, workers, |_, _, _| Ok(()))
}
