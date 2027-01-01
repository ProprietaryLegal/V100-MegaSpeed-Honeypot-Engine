// SPDX-License-Identifier: Apache-2.0
//! DeepSeek 1214 text. Preserve the publisher's codes and scales. Four
//! neighbouring ranks share a layer. The expert selection is independent
//! of placement. Only the EXL3 experts require a second checkpoint.
//! The fast round (planes.rs) uses published panels. A two-board cut keeps
//! the target panels in the original twelve files, separate from the card images.
use crate::planes::{Bundle, Published, Quarters};
use crate::safetensors::{Checkpoint, Dtype, Tensor};
use crate::{ALIGN, Head, Rank, STEP, invalid, wrong};
use json::{Object, Value};
use std::collections::BTreeMap;
use std::io::Result;
use std::ops::Range;

pub mod exl3;
pub mod recut;
pub mod words;

pub const FAMILY: &str = "deepseek_v41";
pub const TABLES: [usize; 2] = [384006168, 384016682];
pub const VOCAB: usize = 129280;
const H: usize = 5120;
const I: usize = 2304;
const OWNERS: [usize; 4] = [2, 8, 14, 20];
const INDEX: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];

/// One TP4 lane as the pack has it, with one scale per 32 columns. Two matrices go up and one down. In memory: words.rs.
pub const QUARTER: usize = 3 * H * (I / 4) * 17 / 32;
pub const ROUTED: usize = 40 * 384 * 4 * QUARTER;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Window,
    Pairs { owner: usize },
    Full { refresh: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub layers: [Attention; 40],
    pub longest: u32,
    pub vocab: u32,
    pub eos: u32,
}

impl Sizes {
    /// Check the donor's own text and scale configuration as well as its
    /// codebook. An identically shaped stream with another codebook is wrong.
    pub fn check_mia(&self, config: &Value) -> Result<()> {
        let d = config.at("donor");
        let q = d.field("quantization_config").map_err(wrong)?;
        for (k, expected) in [
            ("quant_method", "exl3"),
            ("codebook", "mul1"),
            ("version", "1.7.1"),
        ] {
            if q.field(k).and_then(|a| a.text()).map_err(wrong)? != expected {
                return Err(invalid(format!("Mia v3 requires {k}={expected}")));
            }
        }
        if q.field("avg_bits").and_then(|v| v.real()).map_err(wrong)? != 2.92 {
            return Err(invalid("expected Mia v3 2.92 bpw"));
        }
        let mut original = d.object().map_err(wrong)?.clone();
        let q = q
            .field("original_quantization_config")
            .and_then(|v| v.object())
            .map_err(wrong)?;
        original.set("quantization_config", Value::Object(q.clone()));
        if Self::read(&original)? != *self {
            return Err(invalid("Mia text dimensions differ from the target"));
        }
        Ok(())
    }

    pub fn read(obj: &Object) -> Result<Self> {
        let root = Value::Object(obj.clone());
        let cfg = root.at("config");
        let t = cfg.field("text_config").map_err(wrong)?;
        let q = cfg.field("quantization_config").map_err(wrong)?;
        let rope = t.field("rope_scaling").map_err(wrong)?;
        let number = |v: &json::At<'_>, key: &str| {
            v.field(key).and_then(|a| a.whole::<u32>()).map_err(wrong)
        };
        for (v, k, value) in [
            (&cfg, "model_type", FAMILY),
            (&t, "model_type", "deepseek_v41_text"),
            (&t, "hidden_act", "silu"),
            (&t, "scoring_func", "sqrtsoftplus"),
            (&t, "topk_method", "noaux_tc"),
            (&rope, "rope_type", "yarn"),
            (&q, "quant_method", "fp8"),
            (&q, "expert_dtype", "fp4"),
            (&q, "scale_fmt", "ue8m0"),
            (&q, "activation_scheme", "dynamic"),
        ] {
            if v.field(k).and_then(|a| a.text()).map_err(wrong)? != value {
                return Err(invalid(format!("expected {k}={value}")));
            }
        }
        for (v, fields) in [
            (
                &cfg,
                &[
                    ("bos_token_id", 0),
                    ("eos_token_id", 1),
                    ("pad_token_id", 2),
                    ("image_token_id", 129264),
                ][..],
            ),
            (
                &rope,
                &[
                    ("factor", 16),
                    ("original_max_position_embeddings", 65536),
                    ("beta_fast", 32),
                    ("beta_slow", 1),
                ],
            ),
            (
                &t,
                &[
                    ("hidden_size", 5120),
                    ("vocab_size", 129280),
                    ("max_position_embeddings", 1048576),
                    ("moe_intermediate_size", 2304),
                    ("num_hidden_layers", 40),
                    ("num_attention_heads", 64),
                    ("num_key_value_heads", 1),
                    ("head_dim", 512),
                    ("qk_rope_head_dim", 64),
                    ("q_lora_rank", 1280),
                    ("o_lora_rank", 1024),
                    ("o_groups", 8),
                    ("rope_theta", 10000),
                    ("compress_rope_theta", 160000),
                    ("n_routed_experts", 384),
                    ("n_shared_experts", 1),
                    ("num_experts_per_tok", 6),
                    ("sliding_window", 128),
                    ("index_n_heads", 32),
                    ("index_head_dim", 128),
                    ("index_topk", 512),
                    ("candidate_source_layer_id", 20),
                    ("candidate_topk_blocks", 2048),
                    ("candidate_block_size", 8),
                    ("hc_mult", 4),
                    ("hc_sinkhorn_iters", 20),
                    ("engram_max_ngram_size", 4),
                    ("engram_vocab_size", 16000000),
                    ("engram_n_heads", 8),
                    ("engram_head_dim", 256),
                    ("engram_pad_token_id", 2),
                    ("engram_compressed_vocab_size", 99092),
                    ("num_nextn_predict_layers", 3),
                    ("dspark_block_size", 5),
                    ("dspark_noise_token_id", 128799),
                    ("dspark_markov_rank", 256),
                    ("dspark_n_routed_experts", 128),
                    ("dspark_num_experts_per_tok", 3),
                ],
            ),
        ] {
            for &(k, value) in fields {
                if number(v, k)? != value {
                    return Err(invalid(format!("1214 requires {k}={value}")));
                }
            }
        }
        for (k, val) in [
            ("attention_bias", false),
            ("tie_word_embeddings", false),
            ("norm_topk_prob", true),
        ] {
            if t.field(k).and_then(|a| a.yes()).map_err(wrong)? != val {
                return Err(invalid(format!("expected {k}={val}")));
            }
        }
        for (k, val) in [
            ("swiglu_limit", 10.),
            ("hc_eps", 1e-6),
            ("rms_norm_eps", 1e-20),
            ("routed_scaling_factor", 1.5),
            ("attention_dropout", 0.),
        ] {
            if t.field(k).and_then(|a| a.real()).map_err(wrong)? != val {
                return Err(invalid(format!("expected {k}={val}")));
            }
        }
        let ratios: Vec<usize> = (0..43)
            .map(|i| match i {
                2..20 => 2,
                20..40 => 1,
                _ => 0,
            })
            .collect();
        for (v, k, want) in [
            (&t, "compress_ratios", &ratios[..]),
            (&q, "weight_block_size", &[32, 32]),
            (&t, "kv_source_layer_ids", &OWNERS),
            (&t, "index_source_layer_ids", &INDEX),
            (&t, "engram_layer_ids", &[1, 14]),
            (&t, "engram_num_embeddings", &TABLES),
            (&t, "dspark_target_layer_ids", &[37, 38, 39]),
        ] {
            if crate::dimensions(v.field(k).map_err(wrong)?)? != want {
                return Err(invalid(format!("wrong {k} for 1214")));
            }
        }
        let layers = std::array::from_fn(|i| match ratios[i] {
            0 => Attention::Window,
            2 => Attention::Pairs {
                owner: 2 + 6 * ((i - 2) / 6),
            },
            _ => Attention::Full {
                refresh: INDEX.contains(&i),
            },
        });
        Ok(Self {
            layers,
            longest: number(&t, "max_position_embeddings")?,
            vocab: number(&t, "vocab_size")?,
            eos: number(&cfg, "eos_token_id")?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Experts {
    Mx = 0,
    Nv = 1,
    Trellis40 = 40,
    Trellis48 = 48,
}

impl Experts {
    fn mia(i: usize) -> Self {
        if (18..26).contains(&i) {
            Self::Trellis40
        } else {
            Self::Trellis48
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Mx => "mx4",
            Self::Nv => "nvfp4",
            Self::Trellis40 | Self::Trellis48 => "exl3",
        }
    }
    fn mask(self, e: usize) -> u32 {
        match self {
            Self::Mx | Self::Nv => 15,
            Self::Trellis40 | Self::Trellis48 => 1 << (e % 4),
        }
    }
}

/// Every target expert has an explicit format. The three drafter layers
/// stay in the original form. A partial selection must never look complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choices(Vec<Experts>);

impl Choices {
    pub fn published() -> Self {
        Self(vec![Experts::Mx; 40 * 384])
    }

    /// Explicit choice for the two-board estimate and processor checks.
    pub fn mia() -> Self {
        Self(
            (0..40)
                .flat_map(|i| std::iter::repeat_n(Experts::mia(i), 384))
                .collect(),
        )
    }

    pub fn read(path: &std::path::Path) -> Result<Self> {
        if !path.try_exists()? {
            return Ok(Self::published());
        }
        Self::parse(&std::fs::read_to_string(path)?)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let mut result = vec![None; 40 * 384];
        for (n, line) in text.lines().enumerate() {
            let mut fields = line.split_ascii_whitespace();
            let bad = || {
                invalid(format!(
                    "invalid expert selection on line {}: {line}",
                    n + 1
                ))
            };
            let mut number = || {
                fields
                    .next()
                    .ok_or_else(bad)?
                    .parse::<usize>()
                    .map_err(|_| bad())
            };
            let (i, e) = (number()?, number()?);
            if i >= 40 || e >= 384 {
                return Err(bad());
            }
            let form = match fields.next() {
                Some("mx4") => Experts::Mx,
                Some("nvfp4") => Experts::Nv,
                Some("exl3") => Experts::mia(i),
                _ => return Err(bad()),
            };
            if fields.next().is_some() || result[i * 384 + e].replace(form).is_some() {
                return Err(bad());
            }
        }
        result
            .into_iter()
            .enumerate()
            .map(|(k, value)| {
                value
                    .ok_or_else(|| invalid(format!("missing layer {} expert {}", k / 384, k % 384)))
            })
            .collect::<Result<_>>()
            .map(Self)
    }

    /// Recover the choices once from the first rank of each board. The
    /// family regenerates and checks every row and address on all ranks.
    pub fn from_heads(heads: &[&Head]) -> Result<Self> {
        use std::fmt::Write;
        for head in heads {
            if Arrays::of(head)? != Arrays::Published {
                return Ok(Self::published());
            }
        }
        let mut text = String::new();
        for h in heads.iter().step_by(4) {
            let lines = h
                .sizes
                .get("expert_lines")
                .ok_or_else(|| invalid("missing expert table"))?
                .at("expert_lines")
                .text()
                .map_err(wrong)?;
            for row in lines.lines() {
                let mut fields = row.split_ascii_whitespace();
                let Some(i) = fields.next() else {
                    return Err(invalid("empty expert line"));
                };
                if i.parse::<usize>().map_err(wrong)? < 40 {
                    let (Some(e), Some(form)) = (fields.next(), fields.next()) else {
                        return Err(invalid("short expert line"));
                    };
                    writeln!(text, "{i} {e} {form}").unwrap();
                }
            }
        }
        Self::parse(&text)
    }

    pub fn recipe(&self) -> String {
        use std::fmt::Write;
        let mut recipe = String::new();
        for (j, form) in self.0.iter().enumerate() {
            writeln!(recipe, "{} {} {}", j / 384, j % 384, form.label()).unwrap();
        }
        recipe
    }
    pub fn needs_mia(&self) -> bool {
        self.0
            .iter()
            .any(|f| matches!(f, Experts::Trellis40 | Experts::Trellis48))
    }
    fn expert(&self, layer: usize, e: usize) -> Experts {
        if layer < 40 {
            self.0[layer * 384 + e]
        } else {
            Experts::Mx
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertLine {
    pub form: Experts,
    pub ranks: u32,
    /// Local byte range relative to the shared expert at the start of the bank.
    pub local: Option<Range<usize>>,
}

impl ExpertLine {
    pub fn words(&self) -> [u32; 4] {
        let (address, size) = self.local.as_ref().map_or((0, 0), |r| (r.start, r.len()));
        [
            self.form as u32,
            u32::try_from(address).expect("bank offset"),
            u32::try_from(size).expect("expert bytes"),
            self.ranks,
        ]
    }
}

/// Maximum trellis words accepted by `experts.exl3_read` and `experts.crew_six` (`kernels/experts/doors.def`).
pub const MAX_EXL3_WORDS: usize = 536_870_912;

/// Per-layer resident expert counts and trellis length on one card of an eight-card EXL3 pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerExl3 {
    pub native: usize,
    pub held: usize,
    pub tr_words: usize,
}

impl LayerExl3 {
    pub fn check(self) -> Result<()> {
        if self.native + self.held != exl3::EXPERTS {
            return Err(invalid(format!(
                "EXL3 layer counts {} native + {} held != {}",
                self.native,
                self.held,
                exl3::EXPERTS
            )));
        }
        if self.native == 0 {
            return Err(invalid(format!(
                "EXL3 layer has 0 native experts; 1..={} is wanted",
                exl3::EXPERTS - 1
            )));
        }
        if self.held == 0 {
            return Err(invalid(format!(
                "EXL3 layer has 0 held EXL3 experts; 1..={} is wanted",
                exl3::EXPERTS - 1
            )));
        }
        if !(1..=MAX_EXL3_WORDS).contains(&self.tr_words) {
            return Err(invalid(format!(
                "EXL3 layer has {} trellis words; 1..={MAX_EXL3_WORDS} is wanted",
                self.tr_words
            )));
        }
        exl3::NativeSpans::new(self.native)?;
        exl3::BankSpans::new(self.held, self.tr_words)?;
        Ok(())
    }

    fn parse_head(head: &Head, stage: Stage) -> Result<BTreeMap<usize, Self>> {
        let text = head
            .sizes
            .get("exl3_layers")
            .ok_or_else(|| invalid("missing exl3_layers table"))?
            .at("exl3_layers")
            .text()
            .map_err(wrong)?;
        let mut out = BTreeMap::new();
        for (n, line) in text.lines().enumerate() {
            let mut fields = line.split_ascii_whitespace();
            let bad = || invalid(format!("invalid exl3_layers line {}: {line}", n + 1));
            let mut num = || fields.next().ok_or_else(bad)?.parse::<usize>().map_err(|_| bad());
            let (layer, native, held, tr_words) = (num()?, num()?, num()?, num()?);
            if fields.next().is_some() || !stage.layers().contains(&layer) {
                return Err(bad());
            }
            let spec = Self { native, held, tr_words };
            spec.check()?;
            if out.insert(layer, spec).is_some() {
                return Err(invalid(format!("duplicate exl3_layers entry for layer {layer}")));
            }
        }
        for i in stage.layers() {
            if !out.contains_key(&i) {
                return Err(invalid(format!("missing exl3_layers entry for layer {i}")));
            }
        }
        Ok(out)
    }
}

/// In which form a rank's file has the weights that are no routed expert's: as published, for the programs that every faster one is
/// compared with, or as the fast round reads them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arrays {
    Published,
    Both,
    Fast,
    /// Eight-card resident mixed native (`words.rs`) + four-part EXL3 (`exl3-8r-v3`), zero host experts.
    Exl3,
}

impl Arrays {
    fn of(head: &Head) -> Result<Self> {
        let Some(number) = head.sizes.get("planes") else { return Ok(Self::Published) };
        match number.at("planes").whole::<u32>().map_err(wrong)? {
            1 => Ok(Self::Both),
            2 if head.sizes.get("exl3_layers").is_some() => Ok(Self::Exl3),
            2 => Ok(Self::Fast),
            other => Err(invalid(format!("this pack has its arrays in form {other}, this program knows 1 and 2"))),
        }
    }
    fn describe(self, config: &mut Object) {
        match self {
            Self::Published => {}
            Self::Both => config.set("planes", 1),
            Self::Fast | Self::Exl3 => config.set("planes", 2),
        }
    }
}

pub fn host_tables() -> Object {
    let mut tables = Object::default();
    tables.set("token-map.bin", 4 * VOCAB);
    for (i, rows) in [1, 14].into_iter().zip(TABLES) {
        for (field, width) in [("weight", 256), ("scale", 8)] {
            tables.set(format!("layers.{i}.engram.embed.{field}"), rows * width);
        }
    }
    tables
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Only,
    X,
    Y,
    P,
    First,
    Last,
}

pub const DEFAULT_YP: usize = 28;
pub const BALANCED_YP: usize = 29;

fn parse_yp(head: &Head, stage: Stage) -> Result<usize> {
    let Some(value) = head.sizes.get("stage_layers") else {
        return Ok(DEFAULT_YP);
    };
    let text = value.at("stage_layers").text().map_err(wrong)?;
    let mut parts = text.split_ascii_whitespace();
    let bad = || invalid(format!("invalid stage_layers {text:?} on rank {}", head.rank.index()));
    let start: usize = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
    let end: usize = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
    if parts.next().is_some() {
        return Err(bad());
    }
    if head.rank.count() == 12 && stage.layers_at(BALANCED_YP) == (start..end) && (start..end) != stage.layers() {
        return Ok(BALANCED_YP);
    }
    Err(bad())
}

impl Stage {
    pub fn of(rank: Rank) -> Result<Self> {
        match (rank.count(), rank.index() / 4) {
            (4, 0) => Ok(Self::Only),
            (12, 0) => Ok(Self::X),
            (12, 1) => Ok(Self::Y),
            (12, 2) => Ok(Self::P),
            (8, 0) => Ok(Self::First),
            (8, 1) => Ok(Self::Last),
            _ => Err(invalid("1214 needs one, two or three boards of four")),
        }
    }
    pub fn layers(self) -> Range<usize> {
        self.layers_at(DEFAULT_YP)
    }
    pub fn layers_at(self, yp: usize) -> Range<usize> {
        match self {
            Self::Only => 0..40,
            Self::X => 0..14,
            Self::Y => 14..yp,
            Self::P => yp..40,
            Self::First => 0..20,
            Self::Last => 20..40,
        }
    }
}

/// The scalar beside each EXL3 trellis selects the exact mul1 codebook.
/// Check the bits directly. The signed checkpoint integer is negative.
pub fn check_marker(marker: [u8; 4]) -> Result<()> {
    if u32::from_le_bytes(marker) != 0x83dc_d12d {
        return Err(invalid("expected the EXL3 mul1 multiplier 0x83dcd12d"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Original,
    NvScales,
    Mia,
    /// An expert's codes or scales, 32 outputs to a panel (layout.rs).
    Panel { codes: bool },
    Made(Bundle),
    /// Packed resident native (`words.rs`) or four-part EXL3 (`exl3-8r-v3`) layer bank.
    Exl3,
}
#[derive(Debug, Clone)]
pub struct Stripe {
    pub name: String,
    pub offset: usize,
    pub source: Source,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    first: usize,
    stride: usize,
    width: usize,
    rows: usize,
}
impl Stripe {
    pub fn bytes(&self) -> usize {
        self.rows
            * self.width
            * if self.source == Source::NvScales {
                2
            } else {
                1
            }
    }
    pub fn tensor<'a>(
        &self,
        original: &'a Checkpoint,
        mia: Option<&'a Checkpoint>,
    ) -> Result<Tensor<'a>> {
        let src = match self.source {
            Source::Original | Source::NvScales | Source::Panel { .. } => original,
            Source::Made(_) | Source::Exl3 => return Err(invalid(format!("{} is made of several tensors", self.name))),
            Source::Mia => {
                mia.ok_or_else(|| invalid("selected EXL3 expert needs the Mia v3 checkpoint"))?
            }
        };
        let t = src.get(&self.name)?;
        if t.extent.dtype != self.dtype || t.extent.shape != self.shape {
            return Err(invalid(format!(
                "{} expected {:?} {:?}, found {:?} {:?}",
                self.name, self.dtype, self.shape, t.extent.dtype, t.extent.shape
            )));
        }
        Ok(t)
    }
    /// Where it is read: the target's experts may lie beside the checkpoint, cut for this card.
    fn place<'a>(self, lane: usize, original: &'a Checkpoint, beside: Option<&'a Quarters>) -> (Self, &'a Checkpoint) {
        match (self.source, beside) {
            (Source::Panel { .. }, Some(Quarters(cut))) if self.name.starts_with("layers.") => {
                (Self { shape: vec![self.rows, self.width], first: 0, stride: self.width, ..self }, &cut[lane])
            }
            _ => (self, original),
        }
    }
    /// The block writer may cut through the middle of a code, row or tile.
    pub fn read(&self, t: Tensor<'_>, at: usize, dst: &mut [u8]) -> Result<()> {
        self.read_with(t, at, dst, &mut Vec::new())
    }

    /// Pack several source rows per read for input-column cuts. A stream of
    /// individual scale bytes costs millions of preads even on a short pass.
    pub fn read_with(
        &self,
        t: Tensor<'_>,
        at: usize,
        dst: &mut [u8],
        scratch: &mut Vec<u8>,
    ) -> Result<()> {
        if at > self.bytes() || dst.len() > self.bytes() - at {
            return Err(invalid(format!("outside stripe {}", self.name)));
        }
        if let Source::Panel { codes } = self.source {
            crate::layout::panels(t, self.first, (self.stride, self.width), codes, at, dst, scratch)?;
            // six_moe makes a scale a FP16 number in one step, and FP16 begins there.
            return match dst.iter().find(|s| !codes && !(99..=128).contains(*s)) {
                Some(s) => Err(invalid(format!("{}: a scale of 2^{}, the fast round takes 2^-28 to 2", self.name, i32::from(*s) - 127))),
                None => Ok(()),
            };
        }
        if dst.is_empty() || self.source != Source::NvScales {
            return self.slice(t, at, dst, scratch);
        }
        // Each original scale covers two consecutive NVFP4 groups. Read
        // just once and expand backwards, including odd block boundaries.
        let n = (dst.len() + at % 2).div_ceil(2);
        self.slice(t, at / 2, &mut dst[..n], scratch)?;
        for j in (0..dst.len()).rev() {
            let x = dst[(j + at % 2) / 2];
            dst[j] = match x {
                110..=112 => 1 << (x - 110),
                113..=127 => (x - 112) << 3,
                _ => {
                    return Err(invalid(format!(
                        "{}: E8M0 {x} cannot be represented exactly by NVFP4 × 2^-8",
                        self.name
                    )));
                }
            };
        }
        Ok(())
    }

    fn slice(
        &self,
        t: Tensor<'_>,
        mut at: usize,
        mut dst: &mut [u8],
        scratch: &mut Vec<u8>,
    ) -> Result<()> {
        if self.width == self.stride {
            return t.read_at(self.first + at, dst);
        }
        let tile = (1usize << 20).div_ceil(self.stride);
        while !dst.is_empty() {
            let first = at / self.width;
            let count = (at + dst.len()).div_ceil(self.width).min(first + tile) - first;
            let span = (count - 1) * self.stride + self.width;
            scratch.resize(span, 0);
            t.read_at(self.first + first * self.stride, scratch)?;
            for source in scratch.chunks(self.stride) {
                let col = at % self.width;
                let n = (self.width - col).min(dst.len());
                dst[..n].copy_from_slice(&source[col..col + n]);
                at += n;
                dst = &mut dst[n..];
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Cut {
    Whole,
    Rows,
    Cols,
}
use Cut::*;
use Dtype::{BF16, E4M3, E8M0, F32, I8};

#[derive(Debug, Clone)]
pub struct Image {
    pub rank: Rank,
    pub stage: Stage,
    pub layers: Range<usize>,
    pub stripes: Vec<Stripe>,
    pub spans: BTreeMap<String, Range<usize>>,
    pub banks: BTreeMap<usize, Vec<ExpertLine>>,
    pub exl3: BTreeMap<usize, LayerExl3>,
    pub arrays: Arrays,
    lookup: BTreeMap<String, usize>,
}
impl Image {
    /// Whether the fast round can run. It takes the routed experts as panels, the target's and the drafter's.
    pub fn planes(&self) -> bool {
        self.arrays != Arrays::Published
    }

    /// One or two boards with planes keep the target panels in host memory, except resident EXL3 packs.
    pub fn offloaded(&self) -> bool {
        self.planes() && self.arrays != Arrays::Exl3 && matches!(self.rank.count(), 4 | 8)
    }

    fn end(&self) -> usize {
        self.stripes.last().map_or(0, |s| s.offset + s.bytes())
    }
    pub fn bytes(&self) -> usize {
        self.end().next_multiple_of(STEP)
    }
    pub fn get(&self, key: &str) -> Result<&Stripe> {
        self.lookup
            .get(key)
            .map(|&i| &self.stripes[i])
            .ok_or_else(|| invalid(format!("rank {} lacks {key}", self.rank.index())))
    }
    pub fn check(&self, original: &Checkpoint, mia: Option<&Checkpoint>) -> Result<()> {
        self.check_headers(original, mia)?;
        for s in &self.stripes {
            if s.source == Source::Mia && s.dtype == Dtype::I32 {
                let mut marker = [0; 4];
                s.tensor(original, mia)?.read_at(0, &mut marker)?;
                check_marker(marker).map_err(|e| invalid(format!("{}: {e}", s.name)))?;
            }
        }
        Ok(())
    }
    fn check_headers(&self, original: &Checkpoint, mia: Option<&Checkpoint>) -> Result<()> {
        for s in self.stripes.iter().filter(|s| !matches!(s.source, Source::Made(_) | Source::Panel { .. } | Source::Exl3)) {
            s.tensor(original, mia)?;
        }
        for (i, n) in [1, 14].into_iter().zip(TABLES) {
            for (kind, d, k) in [("weight", E4M3, 256), ("scale", E8M0, 8)] {
                let name = format!("layers.{i}.engram.embed.{kind}");
                let t = original.get(&name)?;
                if t.extent.dtype != d || t.extent.shape != [n, k] {
                    return Err(invalid(format!("bad {name}")));
                }
            }
        }
        Ok(())
    }
    pub fn describe_head(&self, config: &mut Object) {
        use std::fmt::Write;
        let mut lines = String::new();
        for (i, bank) in &self.banks {
            for (e, entry) in bank.iter().enumerate() {
                let [form, at, bytes, mask] = entry.words();
                writeln!(
                    lines,
                    "{i} {e} {} {form} {at} {bytes} {mask}",
                    entry.form.label()
                )
                .unwrap();
            }
        }
        self.arrays.describe(config);
        config.set("expert_lines", lines);
        if self.arrays == Arrays::Exl3 {
            let mut exl3_lines = String::new();
            for (&i, spec) in &self.exl3 {
                writeln!(exl3_lines, "{i} {} {} {}", spec.native, spec.held, spec.tr_words).unwrap();
            }
            config.set("exl3_layers", exl3_lines);
        }
        let mut tables = host_tables();
        if self.offloaded() {
            tables.set("routed", ROUTED);
        }
        config.set("host_tables", tables);
        if self.layers != self.stage.layers() {
            config.set("stage_layers", format!("{} {}", self.layers.start, self.layers.end));
        }
    }
    pub fn verify(&self, head: &Head) -> Result<()> {
        let mut expected = head.sizes.clone();
        self.describe_head(&mut expected);
        if self.layers == self.stage.layers() && head.sizes.get("stage_layers").is_some() {
            return Err(invalid(format!(
                "unexpected stage_layers on default-cut rank {}",
                self.rank.index()
            )));
        }
        if expected != head.sizes {
            return Err(invalid(format!(
                "wrong expert placement or host tables on rank {}",
                self.rank.index()
            )));
        }
        if head.family != FAMILY
            || head.pictures
            || head.drafter.is_some()
            || head.rank != self.rank
            || head.data_bytes != self.bytes()
            || head.tensors.len() != self.stripes.len()
        {
            return Err(invalid("wrong 1214 rank metadata"));
        }
        for (w, s) in head.tensors.iter().zip(&self.stripes) {
            if w.layout != crate::Layout::Native
                || w.name != s.name
                || w.offset != s.offset
                || w.bytes != s.bytes()
                || w.shape != [s.bytes()]
            {
                return Err(invalid(format!(
                    "expected stripe {} at {} length {}",
                    s.name,
                    s.offset,
                    s.bytes()
                )));
            }
        }
        Ok(())
    }

    fn array(&mut self, name: String, dtype: Dtype, shape: &[usize], cut: Cut, source: Source) {
        let n = shape.first().copied().unwrap_or(1);
        let stride = shape.iter().product::<usize>() / n
            * match dtype {
                BF16 | Dtype::F16 | Dtype::I16 => 2,
                F32 | Dtype::I32 => 4,
                _ => 1,
            };
        let r = self.rank.index() % 4;
        let (rows, width, first) = match cut {
            Whole => (n, stride, 0),
            Rows => (n / 4, stride, r * (n / 4) * stride),
            Cols => (n, stride / 4, r * (stride / 4)),
        };
        assert!(
            self.lookup
                .insert(name.clone(), self.stripes.len())
                .is_none()
        );
        self.stripes.push(Stripe {
            name,
            dtype,
            shape: shape.to_vec(),
            offset: self.end().next_multiple_of(ALIGN),
            source,
            rows,
            width,
            first,
            stride,
        });
    }
    fn add(&mut self, name: &str, d: Dtype, s: &[usize], cut: Cut) {
        self.array(name.into(), d, s, cut, Source::Original);
    }
    fn f(&mut self, name: &str, n: usize, k: usize, cut: Cut) {
        self.add(&format!("{name}.weight"), E4M3, &[n, k], cut);
        self.add(&format!("{name}.scale"), E8M0, &[n / 32, k / 32], cut);
    }
    fn made(&mut self, bundle: Bundle) {
        self.group(&bundle.name(), |s| s.array(bundle.name(), Dtype::U8, &[1, bundle.bytes()], Whole, Source::Made(bundle)));
    }
    /// All codes of a kind lie together, then all scales: an expert's place is its number.
    fn panels(&mut self, name: &str, p: &str, experts: usize, matrices: &[(&str, usize, usize, Cut)]) {
        self.group(name, |s| {
            for codes in [true, false] {
                for (e, (w, n, k, cut)) in (0..experts).flat_map(|e| matrices.iter().map(move |m| (e, *m))) {
                    let (part, d, width) = if codes { ("weight", I8, k / 2) } else { ("scale", E8M0, k / 32) };
                    s.array(format!("{p}.ffn.experts.{e}.{w}.{part}"), d, &[n, width], cut, Source::Panel { codes });
                }
            }
        });
    }
    fn group(&mut self, name: &str, f: impl FnOnce(&mut Self)) {
        let at = self.end().next_multiple_of(ALIGN);
        f(self);
        assert!(self.spans.insert(name.into(), at..self.end()).is_none());
    }

    fn layer(&mut self, i: usize, kind: Attention, choices: &Choices) {
        let p = if i < 40 {
            format!("layers.{i}")
        } else {
            format!("mtp.{}", i - 40)
        };
        for part in ["attn", "ffn"] {
            self.group(&format!("{i}.{part}"), |s| {
                s.add(&format!("{p}.hc_{part}_fn"), F32, &[24, 20480], Whole);
                s.add(&format!("{p}.hc_{part}_scale"), F32, &[3], Whole);
                s.add(&format!("{p}.hc_{part}_base"), F32, &[24], Whole);
                s.add(&format!("{p}.{part}_norm.weight"), BF16, &[H], Whole);
            });
        }
        let published = matches!(self.arrays, Arrays::Published | Arrays::Both);
        if published {
            self.published_attention(i, &p, kind);
        }
        let experts = if i < 40 { 384 } else { 128 };
        let matrices = [("w1", I, H, Rows), ("w3", I, H, Rows), ("w2", H, I, Cols)];
        // The drafter's fast router lies in `spark_open`'s bundle.
        if published || i < 40 {
            self.group(&format!("{i}.router"), |s| {
                s.add(&format!("{p}.ffn.gate.weight"), BF16, &[experts, H], Whole)
            });
            self.group(&format!("{i}.bias"), |s| {
                s.add(&format!("{p}.ffn.gate.bias"), F32, &[experts], Whole)
            });
        }
        if published {
            self.published_experts(i, &p, matrices, choices);
        }
        if !self.planes() {
            return;
        }
        if i < 40 && self.arrays == Arrays::Exl3 {
            let spec = self.exl3[&i];
            let native_bytes = exl3::NativeSpans::new(spec.native).expect("checked native span").total;
            let exl3_bytes = exl3::BankSpans::new(spec.held, spec.tr_words).expect("checked EXL3 span").total;
            self.group(&format!("{i}.native"), |s| {
                s.array(format!("{i}.native"), Dtype::U8, &[1, native_bytes], Whole, Source::Exl3)
            });
            self.group(&format!("{i}.exl3"), |s| {
                s.array(format!("{i}.exl3"), Dtype::U8, &[1, exl3_bytes], Whole, Source::Exl3)
            });
        } else if i >= 40 || !self.offloaded() {
            self.panels(&format!("{i}.up"), &p, experts, &matrices[..2]);
            self.panels(&format!("{i}.down"), &p, experts, &matrices[2..]);
        }
        if i >= 40 {
            self.made(Bundle::Guess(i));
            self.made(Bundle::Open(i));
            return;
        }
        self.made(Bundle::Latent(i));
        self.made(Bundle::Out(i));
        self.made(Bundle::Shared(i));
        if OWNERS.contains(&i) {
            self.made(Bundle::Compress(i));
        }
        if INDEX.contains(&i) {
            self.made(Bundle::Index(i));
        }
    }

    fn published_attention(&mut self, i: usize, p: &str, kind: Attention) {
        let a = format!("{p}.attn");
        self.group(&format!("{i}.latent"), |s| {
            s.f(&format!("{a}.wq_a"), 1280, H, Whole);
            s.add(&format!("{a}.q_norm.weight"), BF16, &[1280], Whole);
            s.f(&format!("{a}.wq_b"), 32768, 1280, Rows);
            s.group(&format!("{i}.window"), |s| {
                s.f(&format!("{a}.wkv"), 512, H, Whole);
                s.add(&format!("{a}.kv_norm.weight"), BF16, &[512], Whole);
            });
        });
        self.group(&format!("{i}.out"), |s| {
            s.add(&format!("{a}.attn_sink"), F32, &[64], Rows);
            s.f(&format!("{a}.wo_a"), 8192, 4096, Rows);
            s.f(&format!("{a}.wo_b"), H, 8192, Cols);
        });
        if OWNERS.contains(&i) {
            self.group(&format!("{i}.compress"), |s| {
                s.add(
                    &format!("{a}.compressor.wkv.weight"),
                    BF16,
                    &[512, H],
                    Whole,
                );
                if matches!(kind, Attention::Pairs { .. }) {
                    s.add(
                        &format!("{a}.compressor.wgate.weight"),
                        BF16,
                        &[512, H],
                        Whole,
                    );
                }
                s.add(&format!("{a}.compressor.norm.weight"), BF16, &[512], Whole);
                s.add(&format!("{a}.indexer.wk.weight"), BF16, &[128, 512], Whole);
                s.add(&format!("{a}.indexer.k_norm.weight"), BF16, &[128], Whole);
            });
        }
        if INDEX.contains(&i) {
            self.group(&format!("{i}.index"), |s| {
                s.f(&format!("{a}.indexer.wq_b"), 4096, 1280, Whole);
                s.add(
                    &format!("{a}.indexer.weights_proj.weight"),
                    BF16,
                    &[32, H],
                    Whole,
                );
            });
        }
    }

    /// The shared expert, and the others where no panels hold them.
    fn published_experts(&mut self, i: usize, p: &str, matrices: [(&str, usize, usize, Cut); 3], choices: &Choices) {
        let experts = if i < 40 { 384 } else { 128 };
        self.group(&format!("{i}.bank"), |s| {
            let bank = s.end().next_multiple_of(ALIGN);
            let mut lines = Vec::with_capacity(experts);
            for (w, n, k, cut) in matrices {
                s.f(&format!("{p}.ffn.shared_experts.{w}"), n, k, cut);
            }
            if s.planes() {
                return;
            }
            for e in 0..experts {
                let form = choices.expert(i, e);
                let ranks = form.mask(e);
                if ranks & (1 << (s.rank.index() % 4)) == 0 {
                    lines.push(ExpertLine {
                        form,
                        ranks,
                        local: None,
                    });
                    continue;
                }
                let at = s.end().next_multiple_of(ALIGN) - bank;
                for (w, n, k, cut) in matrices {
                    let base = format!("{p}.ffn.experts.{e}.{w}");
                    match form {
                        Experts::Mx | Experts::Nv => {
                            s.add(&format!("{base}.weight"), I8, &[n, k / 2], cut);
                            let scales = if form == Experts::Nv {
                                Source::NvScales
                            } else {
                                Source::Original
                            };
                            s.array(format!("{base}.scale"), E8M0, &[n, k / 32], cut, scales);
                        }
                        Experts::Trellis40 | Experts::Trellis48 => {
                            for (key, d, shape) in [
                                ("suh", Dtype::F16, vec![k]),
                                ("svh", Dtype::F16, vec![n]),
                                ("mul1", Dtype::I32, vec![]),
                                ("trellis", Dtype::I16, vec![k / 16, n / 16, form as usize]),
                            ] {
                                s.array(format!("{base}.{key}"), d, &shape, Whole, Source::Mia);
                            }
                        }
                    }
                }
                lines.push(ExpertLine {
                    form,
                    ranks,
                    local: Some(at..s.end() - bank),
                });
            }
            assert!(s.banks.insert(i, lines).is_none());
        });
    }

    pub fn new(sizes: &Sizes, rank: Rank) -> Result<Self> {
        Self::with_choices(sizes, rank, &Choices::published())
    }

    /// The twelve-card layout or the resident part of a smaller cut. That part has the arrays of the fast round alone: what
    /// they leave free on a card holds experts.
    pub fn with_planes(sizes: &Sizes, rank: Rank) -> Result<Self> {
        Self::with_planes_cut(sizes, rank, DEFAULT_YP)
    }

    /// As a pack with the fast round's arrays describes itself, with an explicit Y/P cut (28 or 29 on twelve cards).
    pub fn with_planes_cut(sizes: &Sizes, rank: Rank, yp: usize) -> Result<Self> {
        let arrays = if rank.count() == 12 { Arrays::Both } else { Arrays::Fast };
        Self::describe_cut(sizes, rank, yp, &Choices::published(), arrays, BTreeMap::new())
    }

    /// Eight-card resident mixed native (`words.rs`) + four-part EXL3 (`exl3-8r-v3`), with no experts in host memory.
    pub fn with_exl3(sizes: &Sizes, rank: Rank, layers: BTreeMap<usize, LayerExl3>) -> Result<Self> {
        if rank.count() != 8 {
            return Err(invalid("resident EXL3 1214 placement requires eight cards"));
        }
        let stage = Stage::of(rank)?;
        if layers.len() != stage.layers().len() {
            return Err(invalid(format!(
                "rank {} expects {} EXL3 layer specs, got {}",
                rank.index(),
                stage.layers().len(),
                layers.len()
            )));
        }
        for i in stage.layers() {
            let spec = layers
                .get(&i)
                .ok_or_else(|| invalid(format!("rank {} missing EXL3 spec for layer {i}", rank.index())))?;
            spec.check()?;
        }
        Self::describe(sizes, rank, &Choices::published(), Arrays::Exl3, layers)
    }

    pub fn with_choices(sizes: &Sizes, rank: Rank, choices: &Choices) -> Result<Self> {
        Self::describe(sizes, rank, choices, Arrays::Published, BTreeMap::new())
    }

    /// As a pack is written now: with the arrays of the fast round wherever its programs can use them, and then cut so that
    /// the three boards take equally long (14 / 29 / 40).
    pub fn written(sizes: &Sizes, rank: Rank, choices: &Choices) -> Result<Self> {
        let planes = rank.count() == 12 && *choices == Choices::published();
        let (arrays, yp) = if planes { (Arrays::Both, BALANCED_YP) } else { (Arrays::Published, DEFAULT_YP) };
        Self::describe_cut(sizes, rank, yp, choices, arrays, BTreeMap::new())
    }

    /// As this head's pack was written.
    pub fn of_head(sizes: &Sizes, head: &Head, choices: &Choices) -> Result<Self> {
        let arrays = Arrays::of(head)?;
        let stage = Stage::of(head.rank)?;
        let yp = parse_yp(head, stage)?;
        if arrays == Arrays::Exl3 {
            let layers = LayerExl3::parse_head(head, stage)?;
            return Self::with_exl3(sizes, head.rank, layers);
        }
        Self::describe_cut(sizes, head.rank, yp, choices, arrays, BTreeMap::new())
    }

    fn describe(
        sizes: &Sizes,
        rank: Rank,
        choices: &Choices,
        arrays: Arrays,
        exl3: BTreeMap<usize, LayerExl3>,
    ) -> Result<Self> {
        Self::describe_cut(sizes, rank, DEFAULT_YP, choices, arrays, exl3)
    }

    pub(crate) fn describe_cut(
        sizes: &Sizes,
        rank: Rank,
        yp: usize,
        choices: &Choices,
        arrays: Arrays,
        exl3: BTreeMap<usize, LayerExl3>,
    ) -> Result<Self> {
        let stage = Stage::of(rank)?;
        if yp != DEFAULT_YP && !(rank.count() == 12 && yp == BALANCED_YP) {
            return Err(invalid(format!("unsupported 1214 Y/P cut {yp} for {} cards", rank.count())));
        }
        let layers = stage.layers_at(yp);
        let (published, planes) = (matches!(arrays, Arrays::Published | Arrays::Both), arrays != Arrays::Published);
        if planes && *choices != Choices::published() {
            return Err(invalid("panels hold the published experts"));
        }
        if stage == Stage::Only && !planes {
            return Err(invalid("four-card 1214 requires the native panels of a recut pack"));
        }
        let mut s = Self {
            rank,
            stage,
            layers: layers.clone(),
            stripes: vec![],
            lookup: BTreeMap::new(),
            spans: BTreeMap::new(),
            banks: BTreeMap::new(),
            exl3,
            arrays,
        };
        if stage != Stage::Y {
            s.group("embed", |s| s.add("embed.weight", BF16, &[VOCAB, H], Whole));
        }
        if layers.start == 0 {
            for i in [1, 14] {
                let a = format!("layers.{i}.engram");
                if published {
                    s.group(&format!("{i}.engram"), |s| {
                        s.f(&format!("{a}.wkv"), 25600, 6144, Whole);
                        s.add(&format!("{a}.q_weight"), BF16, &[4, H], Whole);
                        s.add(&format!("{a}.k_weight"), BF16, &[4, H], Whole);
                    });
                }
                if planes {
                    s.made(Bundle::Engram(i));
                }
            }
        }
        for i in layers.clone() {
            s.layer(i, sizes.layers[i], choices);
        }
        if layers.end == 40 {
            if published {
                s.group("norm", |s| s.add("norm.weight", BF16, &[H], Whole));
                s.group("head", |s| s.add("head.weight", BF16, &[VOCAB, H], Whole));
                s.group("context", |s| {
                    s.f("mtp.0.main_proj", H, H * 3, Whole);
                    s.add("mtp.0.main_norm.weight", BF16, &[H], Whole);
                });
            }
            for i in 40..43 {
                s.layer(i, Attention::Window, choices);
            }
            if published {
                s.group("markov", |s| {
                    s.add("mtp.2.norm.weight", BF16, &[H], Whole);
                    s.add("mtp.2.markov_head.embed.weight", BF16, &[VOCAB, 256], Whole);
                    s.add("mtp.2.markov_head.head.weight", BF16, &[VOCAB, 256], Whole);
                    s.add("mtp.2.confidence_head.proj.weight", BF16, &[1, 5376], Whole);
                });
            }
            if planes {
                for b in [Bundle::Context, Bundle::Head, Bundle::Norm, Bundle::Markov] {
                    s.made(b);
                }
            }
        }
        Ok(s)
    }
}
// Explicit EXL3 choices use the second checkpoint. The three draft layers
// always come from the main checkpoint.
use crate::{Crc32c, Layout, Weight, layout::Piece, plan::Plan, plan::Source as Input};
use std::{
    fs::{self, File},
    io::Write,
    os::unix::fs::MetadataExt,
    path::Path,
};

impl Image {
    /// Exercise the actual full-rank head codec before a data write. As in
    /// write_rank, reserve the longest CRC strings. Never publish this head.
    pub fn reserved_head(&self, mut config: Object, index_digest: &str) -> Result<Head> {
        self.describe_head(&mut config);
        let description = Head {
            family: FAMILY.into(),
            sizes: config,
            rank: self.rank,
            drafter: None,
            pictures: false,
            tokenizer: "tokenizer.json".into(),
            chat_form: "chat_template.jinja".into(),
            fingerprint: index_digest.into(),
            data_bytes: self.bytes(),
            crc32c: vec![u32::MAX; self.bytes().div_ceil(crate::BLOCK)],
            tensors: self.weights(),
        };
        let json = description.json().to_string();
        crate::format::head_bytes(json.len())?;
        Head::parse(json.as_bytes())
    }

    pub fn weights(&self) -> Vec<Weight> {
        self.stripes
            .iter()
            .map(|s| Weight {
                name: s.name.clone(),
                layout: Layout::Native,
                offset: s.offset,
                bytes: s.bytes(),
                shape: vec![s.bytes()],
            })
            .collect()
    }
    /// One stripe of a pack with planes, as the writer lays it. For tests.
    pub fn read_expert(&self, stripe: &Stripe, original: &Checkpoint, beside: Option<&Quarters>, dst: &mut [u8]) -> Result<()> {
        let (stripe, from) = stripe.clone().place(self.rank.index() % 4, original, beside);
        stripe.read(stripe.tensor(from, None)?, 0, dst)
    }
    fn into_plan<'a>(
        self,
        obj: Object,
        original: &'a Checkpoint,
        mia: Option<&'a Checkpoint>,
        beside: Option<&'a Quarters>,
    ) -> Result<Plan<'a>> {
        self.check(original, mia)?;
        let mut plan = Plan::new(FAMILY, obj, self.rank);
        self.describe_head(&mut plan.sizes);
        let lane = self.rank.index() % 4;
        for (weight, stripe) in self.weights().into_iter().zip(self.stripes) {
            let piece = if let Source::Made(bundle) = stripe.source {
                Piece::made(weight, bundle, lane, Published(original))
            } else {
                let (stripe, from) = stripe.place(lane, original, beside);
                Piece::native(weight, stripe.tensor(from, mia)?, stripe)
            };
            plan.pieces.push(piece);
        }
        Ok(plan)
    }
}

struct Inputs {
    sizes: Sizes,
    choices: Choices,
    config: Object,
    assets: Vec<(&'static str, Vec<u8>)>,
}

fn inputs(src: &Path, main: &Input, donor: Option<&Input>) -> Result<Inputs> {
    let mut obj = main.config.at("config").object().map_err(wrong)?.clone();
    let sizes = Sizes::read(&obj)?;
    let choices = Choices::read(&src.join("experts.tsv"))?;
    if choices.needs_mia() != donor.is_some() {
        return Err(invalid(
            "supply a Mia v3 donor exactly when experts.tsv selects exl3",
        ));
    }
    if let Some(experts) = donor {
        sizes.check_mia(&experts.config)?;
    }
    let mut assets = Vec::new();
    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "token-map.bin",
    ] {
        let bytes = fs::read(src.join(name))?;
        if bytes.is_empty() || (name == "token-map.bin" && bytes.len() != 4 * VOCAB) {
            return Err(invalid(format!("invalid {name}")));
        }
        assets.push((name, bytes));
    }
    let crc = Crc32c::new()?;
    obj.set("map_crc32c", crc.checksum(&assets[3].1));
    assets.push(("experts.tsv", choices.recipe().into_bytes()));
    Ok(Inputs {
        sizes,
        choices,
        config: obj,
        assets,
    })
}

/// Check the proposed placement before committing hundreds of GB of disk.
/// A reserved header has no payload checksums and must never be published.
pub fn preflight(src: &Path, mia: Option<&Path>, cards: usize) -> Result<Vec<Head>> {
    if !matches!(cards, 8 | 12) {
        return Err(invalid("expected 8 or 12 ranks"));
    }
    let main = Input::open(src)?;
    let donor = mia.map(Input::open).transpose()?;
    let Inputs {
        sizes,
        choices,
        config,
        ..
    } = inputs(src, &main, donor.as_ref())?;
    let index = fs::read(src.join("model.safetensors.index.json"))?;
    let digest = crate::sha256(&index).map(|b| format!("{b:02x}")).concat();
    (0..cards)
        .map(|rank| {
            let image = Image::written(&sizes, Rank::new(rank, cards)?, &choices)?;
            image.check_headers(&main.checkpoint, donor.as_ref().map(|d| &d.checkpoint))?;
            image.reserved_head(config.clone(), &digest)
        })
        .collect()
}

/// The experts of every layer that stay in the model's own four bits: `{"layers": {"0": {"ids": [4, 10]}}}`, as the published eight-card build lists them.
fn natives_of(list: &Path) -> Result<Vec<Vec<u16>>> {
    let all = json::parse(&fs::read(list)?).map_err(wrong)?;
    let layers = all.at("list").field("layers").map_err(wrong)?;
    (0..40)
        .map(|i| {
            let ids = layers.field(&i.to_string()).and_then(|layer| layer.field("ids")).and_then(|ids| ids.list()).map_err(wrong)?;
            ids.iter().map(|id| id.whole::<u16>().map_err(wrong)).collect()
        })
        .collect()
}

/// Build an eight-card resident mixed native (`words.rs`) + four-part EXL3 (`exl3-8r-v3`) pack.
/// `banks_dir` holds `L<layer>-tp<card>.safetensors` for layers `00..40` and cards `0..4`.
/// Every expert that a layer's EXL3 bank lacks, or that `natives` names, is packed as a native `words.rs` quarter.
pub fn pack_exl3(
    source: &Path,
    banks_dir: &Path,
    natives: Option<&Path>,
    output: &Path,
    cards: usize,
    workers: usize,
) -> Result<Vec<Head>> {
    if cards != 8 {
        return Err(invalid("--exl3 requires eight cards"));
    }
    if workers == 0 || workers > std::thread::available_parallelism()?.get() {
        return Err(invalid("thread count outside available processors"));
    }
    if output.try_exists()? {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!("{} exists", output.display()),
        ));
    }
    let main = Input::open(source)?;
    let Inputs { sizes, config: obj, assets, .. } = inputs(source, &main, None)?;

    let chosen = natives.map(natives_of).transpose()?;
    // Open and validate all 40 * 4 EXL3 bank files; verify all 4 ranks agree on expert set & widths per layer.
    let mut layer_files: Vec<[Option<exl3::BankFile>; 4]> = (0..40).map(|_| [None, None, None, None]).collect();
    let mut layer_native: Vec<Vec<u16>> = Vec::with_capacity(40);
    for (i, slot) in layer_files.iter_mut().enumerate() {
        for (r, entry) in slot.iter_mut().enumerate() {
            let left_out = chosen.as_ref().map_or(&[][..], |chosen| &chosen[i]);
            *entry = Some(exl3::BankFile::without(&banks_dir.join(format!("L{i:02}-tp{r}.safetensors")), r, left_out)?);
        }
        let b0 = slot[0].as_ref().unwrap();
        for (r, entry) in slot.iter().enumerate().skip(1) {
            let br = entry.as_ref().unwrap();
            if br.local() != b0.local() || br.widths() != b0.widths() {
                return Err(invalid(format!("layer {i} rank {r} EXL3 bank disagrees with rank 0")));
            }
        }
        layer_native.push(b0.native_ids());
    }
    let list = natives.map(File::open).transpose()?;
    let bank_files: Vec<(String, &File)> = layer_files
        .iter()
        .enumerate()
        .flat_map(|(i, slot)| {
            slot.iter()
                .enumerate()
                .map(move |(r, bf)| (format!("L{i:02}-tp{r}.safetensors"), bf.as_ref().unwrap().file()))
        })
        .chain(list.iter().map(|file| ("official-experts.json".to_string(), file)))
        .collect();
    let digest = crate::fingerprint::with_files(&main, None, &assets, &bank_files, workers)?;

    let mut plans = Vec::with_capacity(8);
    for rank in 0..8 {
        let r = Rank::new(rank, 8)?;
        let stage = Stage::of(r)?;
        let lane = rank % 4;
        let mut specs = BTreeMap::new();
        for i in stage.layers() {
            let bf = layer_files[i][lane].as_ref().unwrap();
            specs.insert(
                i,
                LayerExl3 {
                    native: layer_native[i].len(),
                    held: bf.held(),
                    tr_words: bf.tr_words(),
                },
            );
        }
        let image = Image::with_exl3(&sizes, r, specs)?;
        image.check_headers(&main.checkpoint, None)?;
        let mut plan = Plan::new(FAMILY, obj.clone(), r);
        image.describe_head(&mut plan.sizes);
        for (weight, stripe) in image.weights().into_iter().zip(image.stripes) {
            let piece = match stripe.source {
                Source::Made(bundle) => Piece::made(weight, bundle, lane, Published(&main.checkpoint)),
                Source::Exl3 => {
                    let (layer_str, kind) = stripe
                        .name
                        .split_once('.')
                        .ok_or_else(|| invalid(format!("bad EXL3 stripe name {}", stripe.name)))?;
                    let i: usize = layer_str.parse().map_err(wrong)?;
                    match kind {
                        "native" => Piece::exl3_native(
                            weight,
                            exl3::NativeLayer::new(i, lane, &layer_native[i], &main.checkpoint)?,
                        ),
                        "exl3" => {
                            let bf = layer_files[i][lane]
                                .take()
                                .ok_or_else(|| invalid(format!("duplicate EXL3 bank take L{i}-tp{lane}")))?;
                            Piece::exl3_bank(weight, bf)
                        }
                        _ => return Err(invalid(format!("unknown EXL3 stripe {}", stripe.name))),
                    }
                }
                _ => Piece::native(weight, stripe.tensor(&main.checkpoint, None)?, stripe),
            };
            plan.pieces.push(piece);
        }
        plans.push(plan);
    }

    crate::write::finish(output, plans, assets, digest, workers, |out, crc, plans| {
        let host = out.join("engram");
        fs::create_dir(&host)?;
        let mut sums = vec![];
        let mut buf = vec![0; 64 << 20];
        for shard in [47, 48] {
            let name = format!("model-{shard:05}-of-00048.safetensors");
            let mut input = File::open(src_path(source, &name))?;
            let len = input.metadata()?.len() as usize;
            let near = input.metadata()?.dev() == fs::metadata(&host)?.dev();
            let mut dest = if near {
                fs::hard_link(fs::canonicalize(src_path(source, &name))?, host.join(&name))?;
                None
            } else {
                Some(File::create_new(host.join(&name))?)
            };
            for at in (0..len).step_by(buf.len()) {
                let n = (len - at).min(buf.len());
                std::io::Read::read_exact(&mut input, &mut buf[..n])?;
                sums.push(crc.checksum(&buf[..n]));
                if let Some(dest) = &mut dest {
                    dest.write_all(&buf[..n])?;
                }
            }
            if let Some(dest) = dest {
                dest.sync_all()?;
            }
        }
        File::open(host)?.sync_all()?;
        for plan in plans {
            plan.sizes.set("host_crc32c", sums.clone());
        }
        Ok(())
    })
}

fn src_path(dir: &Path, name: &str) -> std::path::PathBuf {
    dir.join(name)
}

pub(crate) fn build(
    main: &Input,
    donor: Option<&Input>,
    paths: (&Path, &Path),
    ranks: std::ops::Range<usize>,
    workers: usize,
) -> Result<Vec<Head>> {
    let (src, out) = paths;
    let (cards, whole) = (ranks.end, ranks.start == 0);
    let Inputs {
        sizes,
        choices,
        config: obj,
        assets,
    } = inputs(src, main, donor)?;
    let beside = Quarters::open(src)?;
    if beside.is_some() && (cards, &choices) != (12, &Choices::published()) {
        return Err(invalid("experts576 holds the published experts as twelve cards take them"));
    }
    let mut plans = Vec::new();
    for rank in ranks {
        let image = Image::written(&sizes, Rank::new(rank, cards)?, &choices)?;
        plans.push(image.into_plan(obj.clone(), &main.checkpoint, donor.map(|d| &d.checkpoint), beside.as_ref())?);
    }
    let more = beside.as_ref().map_or(vec![], Quarters::files);
    let digest = crate::fingerprint::with_files(main, donor, &assets, &more, workers)?;
    crate::write::finish(out, plans, assets, digest, workers, |out, crc, plans| {
        // Keep the original two host shards, once: they lie with the first rank. Cover complete files,
        // including shape and offset metadata, with a CRC per 64 MiB.
        let host = out.join("engram");
        if whole {
            fs::create_dir(&host)?;
        }
        let mut sums = vec![];
        let mut buf = vec![0; 64 << 20];
        for shard in [47, 48] {
            let name = format!("model-{shard:05}-of-00048.safetensors");
            let mut input = File::open(src.join(&name))?;
            let len = input.metadata()?.len() as usize;
            // 203 GB: on one drive a second name for the same file is enough.
            let near = whole && input.metadata()?.dev() == fs::metadata(&host)?.dev();
            let mut dest = if !whole {
                None
            } else if near {
                fs::hard_link(fs::canonicalize(src.join(&name))?, host.join(name))?;
                None
            } else {
                Some(File::create_new(host.join(name))?)
            };
            for at in (0..len).step_by(buf.len()) {
                let n = (len - at).min(buf.len());
                std::io::Read::read_exact(&mut input, &mut buf[..n])?;
                sums.push(crc.checksum(&buf[..n]));
                if let Some(dest) = &mut dest {
                    dest.write_all(&buf[..n])?;
                }
            }
            if let Some(dest) = dest {
                dest.sync_all()?;
            }
        }
        if whole {
            File::open(host)?.sync_all()?;
        }
        for plan in plans {
            plan.sizes.set("host_crc32c", sums.clone());
        }
        Ok(())
    })
}

/// Test surface only. Use the real writer and loader on a bounded subset.
/// The distinct family prevents loading a partial image as a complete model.
pub fn sample(src: &Path, mia: Option<&Path>, out: &Path, index_digest: &str) -> Result<()> {
    let main = Input::open(src)?;
    let donor = mia.map(Input::open).transpose()?;
    let obj = main.config.at("config").object().map_err(wrong)?.clone();
    let sizes = Sizes::read(&obj)?;
    if let Some(experts) = &donor {
        sizes.check_mia(&experts.config)?;
    }
    let cards = if donor.is_some() { 8 } else { 12 };
    let choices = if donor.is_some() {
        Choices::mia()
    } else {
        Choices::published()
    };
    let crc = Crc32c::new()?;
    fs::create_dir(out)?;
    for index in (0..cards).step_by(4) {
        let image = Image::with_choices(&sizes, Rank::new(index, cards)?, &choices)?;
        let mut plan = image.into_plan(
            obj.clone(),
            &main.checkpoint,
            donor.as_ref().map(|x| &x.checkpoint),
            None,
        )?;
        plan.family = "deepseek_1214_sample";
        let mut end = 0;
        plan.pieces.retain_mut(|piece| {
            let w = &mut piece.weight;
            if ![
                "layers.0.",
                "layers.1.",
                "layers.2.",
                "layers.14.",
                "layers.20.",
                "layers.24.",
                "layers.28.",
                "mtp.0.",
                "mtp.2.",
            ]
            .iter()
            .any(|p| w.name.starts_with(p))
                || (w.name.contains(".experts.") && !w.name.contains(".experts.0."))
            {
                return false;
            }
            w.offset = usize::next_multiple_of(end, ALIGN);
            end = w.offset + w.bytes;
            true
        });
        let path = out.join(format!("sample{index}.hpk"));
        crate::write::write_rank(plan, index_digest, &path, 1, crc)?;
        let file = crate::Pack::open(path)?;
        let mut room = vec![0; crate::BLOCK + crate::PAGE];
        let buf = crate::aligned(&mut room, crate::BLOCK)?;
        file.with_blocks(1, &mut [buf], |blocks| {
            for block in blocks {
                block?;
            }
            Ok(())
        })?;
    }
    Ok(())
}
