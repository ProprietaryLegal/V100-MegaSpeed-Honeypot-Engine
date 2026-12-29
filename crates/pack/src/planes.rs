// SPDX-License-Identifier: Apache-2.0
//! DeepSeek's weights as the fast programs of a round read them (kernels/attention/latent_*, kernels/experts/six*, kernels/draft/spark_*).
//! They come from the publisher's tensors. The attention, the shared expert and the projection of the word groups are rounded to Q8_0 and Q5_K
//! (ggml.rs), as PLI Labs' twelve-card build serves them.
//! The orders are that build's: v41lean6_bind.py, v41slims_bind.py, v41downq_bind.py, v41keys6_bind.py, draft_pack.py, draft_tokens.py and
//! tail6.py in engine 4784adc3 and PLI Labs' twelve-card build e1bc3acc (Apache-2.0, vLLM contributors). `tests/planes.py` holds them against its own.
use crate::ggml;
use crate::layout::half;
use crate::safetensors::{Checkpoint, Dtype, Extent};
use crate::{ALIGN, invalid, wrong};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Result;
use std::ops::Range;
use std::path::Path;

const H: usize = 5120;
const VOCAB: usize = 129280;
/// This card's part of the vocabulary.
const WORDS: usize = VOCAB / 4;
const EXPERT: usize = 2304;
const MARKOV: usize = 256;

/// One contiguous span: some arrays, each at the next multiple of 256 bytes. The numbers are layers; 40 to 42 are the drafter's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bundle {
    /// `latent_split`, the key norm, `latent_query`.
    Latent(usize),
    /// The sink, `latent_groups`, `latent_back`.
    Out(usize),
    /// `latent_ask`.
    Index(usize),
    /// `latent_pair` (`latent_single` at layer 20) and `latent_keys`.
    Compress(usize),
    /// The shared one of `six_moe`.
    Shared(usize),
    /// A quarter of the projection, then the gate's two weights as one product.
    Engram(usize),
    /// `spark_attend`.
    Guess(usize),
    /// `spark_open`, then the shared expert's third matrix.
    Open(usize),
    /// `spark_context`.
    Context,
    /// This card's quarter of the vocabulary, inputs first.
    Head,
    Norm,
    /// The drafter's last norm, `spark_chain_four`, the confidence.
    Markov,
}

const fn eight(n: usize, k: usize) -> usize {
    n * k + n * k / 8
}
const fn five(n: usize, k: usize) -> usize {
    n * k / 2 + n * k / 4
}
/// With both arrays rounded up.
const fn dense(n: usize, k: usize) -> usize {
    (n * k).next_multiple_of(ALIGN) + (n * k / 1024).next_multiple_of(ALIGN)
}

impl Bundle {
    pub fn name(self) -> String {
        match self {
            Self::Latent(i) | Self::Guess(i) => format!("{i}.six.latent"),
            Self::Out(i) => format!("{i}.six.out"),
            Self::Index(i) => format!("{i}.six.index"),
            Self::Compress(i) => format!("{i}.six.compress"),
            Self::Shared(i) => format!("{i}.six.shared"),
            Self::Engram(i) => format!("{i}.six.engram"),
            Self::Open(i) => format!("{i}.six.open"),
            Self::Context => "six.context".into(),
            Self::Head => "six.head".into(),
            Self::Norm => "six.norm".into(),
            Self::Markov => "six.markov".into(),
        }
    }

    pub fn bytes(self) -> usize {
        match self {
            Self::Latent(_) => eight(1280, H) + eight(512, H) + 4 * (1280 + 512) + five(8192, 1280),
            Self::Out(_) => 256 + 2 * five(1024, 4096) + five(H, 2048),
            Self::Index(_) => 2 * 1024 * 1280 + 2 * 8 * H,
            Self::Compress(i) => (if i == 20 { 2 } else { 4 }) * 512 * H + 4 * (512 + 128 * 512 + 128),
            Self::Shared(_) => 2 * five(576, H) + 160 * 18 * 32 * 28,
            Self::Engram(_) => five(6400, 6144) + 4 * 4 * H,
            Self::Guess(_) => {
                dense(1280, H) + dense(512, H) + dense(8192, 1280) + 2 * dense(1024, 4096) + dense(H, 2048) + 4 * (1280 + 512) + 256
            }
            Self::Open(_) => 2 * dense(576, H) + 4 * 128 * H + 512 + dense(H, 576),
            Self::Context => 2 * 9 * 512 * H + 4 * 3 * 512,
            Self::Head => 2 * H * WORDS,
            Self::Norm => 4 * H,
            Self::Markov => 4 * H + WORDS * (128 + 16 + 2 * MARKOV) + VOCAB * (2 * MARKOV + 16 + 4) + 4 * (H + MARKOV),
        }
    }

    /// All its bytes for one of a board's four cards.
    pub fn make(self, lane: usize, from: Published<'_>) -> Result<Vec<u8>> {
        let mut out = Arrays(Vec::with_capacity(self.bytes()));
        // This card's part of `of` rows or columns.
        let mine = |of: usize| lane * (of / 4)..(lane + 1) * (of / 4);
        let five = |m: String, n: usize, k: usize, rows: Range<usize>| Ok::<_, std::io::Error>(ggml::q5(&from.fp8(&m, n, k, rows)?));
        match self {
            Self::Latent(i) => {
                let p = format!("layers.{i}.attn.");
                for (m, n) in [("wq_a", 1280), ("wkv", 512)] {
                    out.all(q8(&ggml::q8(&from.fp8(&format!("{p}{m}"), n, H, 0..n)?), H));
                }
                out.floats(&from.floats(&format!("{p}q_norm.weight"), &[1280])?);
                out.floats(&from.floats(&format!("{p}kv_norm.weight"), &[512])?);
                out.all(q5(&five(format!("{p}wq_b"), 32768, 1280, mine(32768))?, 1280)?);
            }
            Self::Out(i) => {
                let p = format!("layers.{i}.attn.");
                out.floats(&from.floats(&format!("{p}attn_sink"), &[64])?[mine(64)]);
                for group in [2 * lane, 2 * lane + 1] {
                    out.all(q5(&five(format!("{p}wo_a"), 8192, 4096, group * 1024..(group + 1) * 1024)?, 4096)?);
                }
                // A card's columns are whole blocks.
                let whole = from.fp8(&format!("{p}wo_b"), H, 8192, 0..H)?;
                out.all(q5(&ggml::q5(&columns(&whole, H, mine(8192))), 2048)?);
            }
            Self::Index(i) => {
                let p = format!("layers.{i}.attn.indexer.");
                out.halves(&from.fp8(&format!("{p}wq_b"), 4096, 1280, mine(4096))?);
                let weights = from.floats(&format!("{p}weights_proj.weight"), &[32, H])?;
                out.halves(&weights[8 * H * lane..8 * H * (lane + 1)]);
            }
            Self::Compress(i) => {
                let p = format!("layers.{i}.attn.");
                let kv = from.raw(&format!("{p}compressor.wkv.weight"), Dtype::BF16, &[512, H], 0..512)?;
                if i == 20 {
                    out.array(&kv.as_chunks::<2>().0.iter().flat_map(|w| half(u16::from_le_bytes(*w)).to_le_bytes()).collect::<Vec<_>>());
                } else {
                    let gate = from.raw(&format!("{p}compressor.wgate.weight"), Dtype::BF16, &[512, H], 0..512)?;
                    out.array(&pair(&[kv, gate].concat()));
                }
                out.floats(&from.floats(&format!("{p}compressor.norm.weight"), &[512])?);
                // By way of FP16, as the reference has it.
                let wk = from.floats(&format!("{p}indexer.wk.weight"), &[128, 512])?;
                out.floats(&keys(&wk.into_iter().map(through_half).collect::<Vec<_>>()));
                out.floats(&from.floats(&format!("{p}indexer.k_norm.weight"), &[128])?);
            }
            Self::Shared(i) => {
                let p = format!("layers.{i}.ffn.shared_experts.");
                for m in ["w1", "w3"] {
                    out.all(q5(&five(format!("{p}{m}"), EXPERT, H, mine(EXPERT))?, H)?);
                }
                out.all(third(&five(format!("{p}w2"), H, EXPERT, 0..H)?, lane)?);
            }
            Self::Engram(i) => {
                out.all(q5(&five(format!("layers.{i}.engram.wkv"), 5 * H, 6144, mine(5 * H))?, 6144)?);
                let [q, k] = ["q", "k"].map(|m| from.floats(&format!("layers.{i}.engram.{m}_weight"), &[4, H]));
                out.floats(&q?.iter().zip(k?).map(|(q, k)| q * k).collect::<Vec<_>>());
            }
            Self::Guess(i) => {
                let p = format!("mtp.{}.attn.", i - 40);
                for (m, n, k, rows) in [("wq_a", 1280, H, 0..1280), ("wkv", 512, H, 0..512), ("wq_b", 32768, 1280, mine(32768))] {
                    out.all(from.dense8(&format!("{p}{m}"), n, k, rows, 0..k)?);
                }
                for group in [2 * lane, 2 * lane + 1] {
                    out.all(from.dense8(&format!("{p}wo_a"), 8192, 4096, group * 1024..(group + 1) * 1024, 0..4096)?);
                }
                out.all(from.dense8(&format!("{p}wo_b"), H, 8192, 0..H, mine(8192))?);
                out.floats(&from.floats(&format!("{p}q_norm.weight"), &[1280])?);
                out.floats(&from.floats(&format!("{p}kv_norm.weight"), &[512])?);
                out.floats(&from.floats(&format!("{p}attn_sink"), &[64])?[mine(64)]);
            }
            Self::Open(i) => {
                let p = format!("mtp.{}.ffn.", i - 40);
                for m in ["w1", "w3"] {
                    out.all(from.dense8(&format!("{p}shared_experts.{m}"), EXPERT, H, mine(EXPERT), 0..H)?);
                }
                out.floats(&from.floats(&format!("{p}gate.weight"), &[128, H])?);
                out.floats(&from.floats(&format!("{p}gate.bias"), &[128])?);
                out.all(from.dense8(&format!("{p}shared_experts.w2"), H, EXPERT, 0..H, mine(EXPERT))?);
            }
            Self::Context => {
                let main = from.fp8("mtp.0.main_proj", H, 3 * H, 0..H)?;
                let scale = from.floats("mtp.0.main_norm.weight", &[H])?;
                let mut keys = Vec::new();
                for i in 0..3 {
                    let mut kv = from.fp8(&format!("mtp.{i}.attn.wkv"), 512, H, 0..512)?;
                    kv.chunks_mut(H).flatten().zip(scale.iter().cycle()).for_each(|(w, s)| *w *= s);
                    keys.push(kv);
                }
                out.array(&context(&keys.concat(), &main));
                for i in 0..3 {
                    out.floats(&from.floats(&format!("mtp.{i}.attn.kv_norm.weight"), &[512])?);
                }
            }
            Self::Head => out.array(&turned(&from.raw("head.weight", Dtype::BF16, &[VOCAB, H], mine(VOCAB))?, H)),
            Self::Norm => out.floats(&from.floats("norm.weight", &[H])?),
            Self::Markov => {
                out.floats(&from.floats("mtp.2.norm.weight", &[H])?);
                let head = from.raw("mtp.2.markov_head.head.weight", Dtype::BF16, &[VOCAB, MARKOV], mine(VOCAB))?;
                out.all(rough(&widened(&head)));
                out.array(&head);
                let embed = widened(&from.raw("mtp.2.markov_head.embed.weight", Dtype::BF16, &[VOCAB, MARKOV], 0..VOCAB)?);
                let embed: Vec<_> = embed.into_iter().map(through_half).collect();
                out.halves(&embed);
                out.all(rounded(&embed));
                out.floats(&from.floats("mtp.2.confidence_head.proj.weight", &[1, H + MARKOV])?);
            }
        }
        let out = out.0;
        if out.len().next_multiple_of(ALIGN) != self.bytes() {
            return Err(invalid(format!("{} has {} bytes, expected {}", self.name(), out.len(), self.bytes())));
        }
        Ok(out)
    }
}

/// Arrays one behind the other, each at the next multiple of 256 bytes.
struct Arrays(Vec<u8>);
impl Arrays {
    fn array(&mut self, a: &[u8]) {
        self.0.resize(self.0.len().next_multiple_of(ALIGN), 0);
        self.0.extend_from_slice(a);
    }
    fn all<const N: usize>(&mut self, arrays: [Vec<u8>; N]) {
        arrays.iter().for_each(|a| self.array(a));
    }
    fn floats(&mut self, values: &[f32]) {
        self.array(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    }
    fn halves(&mut self, values: &[f32]) {
        self.array(&values.iter().flat_map(|v| halved(*v).to_le_bytes()).collect::<Vec<_>>());
    }
}

/// The publisher's tensors as numbers.
#[derive(Clone, Copy)]
pub struct Published<'a>(pub &'a Checkpoint);

/// `experts576` beside a checkpoint without routed experts: the folder in which the twelve-card build keeps each card's quarter of them.
pub struct Quarters(pub [Checkpoint; 4]);

impl Quarters {
    pub fn open(source: &Path) -> Result<Option<Self>> {
        let folder = source.join("experts576");
        if !folder.try_exists()? {
            return Ok(None);
        }
        let [a, b, c, d] = std::array::from_fn(|lane| quarter(&folder, lane));
        Ok(Some(Self([a?, b?, c?, d?])))
    }

    /// Every file, by a name of its own.
    pub(crate) fn files(&self) -> Vec<(String, &File)> {
        self.0.iter().flat_map(|c| &c.files).map(|(name, file)| (format!("experts576/{name}"), file)).collect()
    }
}

/// One card's quarter of the target's experts. A layer has two files, of often and of seldom used experts, each with a receipt that names
/// them; an expert is a record of gate, up and down, each its codes and then its scales, row by row as published.
fn quarter(folder: &Path, lane: usize) -> Result<Checkpoint> {
    const PARTS: [(&str, usize, usize); 3] = [("w1", EXPERT / 4, H), ("w3", EXPERT / 4, H), ("w2", H, EXPERT / 4)];
    let (mut files, mut entries) = (BTreeMap::new(), BTreeMap::new());
    for layer in 0..40 {
        let mut seen = 0;
        for part in ["hot", "cold"] {
            let name = format!("L{layer:02}-r{lane}-{part}.bin");
            let receipt = json::parse(&std::fs::read(folder.join(format!("{name}.receipt")))?).map_err(wrong)?;
            let experts = crate::dimensions(receipt.at("receipt").field("expert_ids").map_err(wrong)?)?;
            let mut offset = 0;
            for e in &experts {
                for (w, n, k) in PARTS {
                    for (kind, dtype, width) in [("weight", Dtype::I8, k / 2), ("scale", Dtype::E8M0, k / 32)] {
                        let extent = Extent { dtype, shape: vec![n, width], offset, bytes: n * width };
                        offset += extent.bytes;
                        entries.insert(format!("layers.{layer}.ffn.experts.{e}.{w}.{kind}"), (name.clone(), extent));
                    }
                }
            }
            let file = File::open(folder.join(&name))?;
            if file.metadata()?.len() != offset as u64 {
                return Err(invalid(format!("{name} does not hold the {} experts of its receipt", experts.len())));
            }
            seen += experts.len();
            files.insert(name, file);
        }
        if seen != 384 || entries.len() != 6 * 384 * (layer + 1) {
            return Err(invalid(format!("layer {layer}, lane {lane}: {seen} experts, each must be there once")));
        }
    }
    Checkpoint::of(files, entries)
}

impl Published<'_> {
    fn raw(&self, name: &str, dtype: Dtype, shape: &[usize], rows: Range<usize>) -> Result<Vec<u8>> {
        let t = self.0.get(name)?;
        if t.extent.dtype != dtype || t.extent.shape != shape {
            return Err(invalid(format!("{name} is {:?} {:?}, expected {dtype:?} {shape:?}", t.extent.dtype, t.extent.shape)));
        }
        let stride = t.extent.bytes / shape[0];
        let mut data = vec![0; rows.len() * stride];
        t.read_at(rows.start * stride, &mut data)?;
        Ok(data)
    }
    /// A small tensor in BF16 or FP32, whole.
    fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        if self.0.get(name)?.extent.dtype == Dtype::BF16 {
            return Ok(widened(&self.raw(name, Dtype::BF16, shape, 0..shape[0])?));
        }
        let raw = self.raw(name, Dtype::F32, shape, 0..shape[0])?;
        Ok(raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }
    /// Codes [rows][k] and scales [rows / 32][k / 32] of an FP8 matrix.
    fn codes(&self, name: &str, n: usize, k: usize, rows: Range<usize>) -> Result<(Vec<u8>, Vec<u8>)> {
        let scales = rows.start / 32..rows.end / 32;
        let codes = self.raw(&format!("{name}.weight"), Dtype::E4M3, &[n, k], rows)?;
        let scales = self.raw(&format!("{name}.scale"), Dtype::E8M0, &[n / 32, k / 32], scales)?;
        if codes.iter().any(|c| c & 127 == 127) || scales.contains(&255) {
            return Err(invalid(format!("{name} holds a NaN")));
        }
        Ok((codes, scales))
    }
    fn fp8(&self, name: &str, n: usize, k: usize, rows: Range<usize>) -> Result<Vec<f32>> {
        let (codes, scales) = self.codes(name, n, k, rows)?;
        let blocks = k / 32;
        Ok(codes.iter().enumerate().map(|(at, &c)| e4m3(c) * e8m0(scales[at / k / 32 * blocks + at % k / 32])).collect())
    }
    fn dense8(&self, name: &str, n: usize, k: usize, rows: Range<usize>, cols: Range<usize>) -> Result<[Vec<u8>; 2]> {
        let (codes, scales) = self.codes(name, n, k, rows.clone())?;
        dense8(&columns(&codes, rows.len(), cols.clone()), &columns(&scales, rows.len() / 32, cols.start / 32..cols.end / 32), cols.len())
            .map_err(|e| invalid(format!("{name}: {e}")))
    }
}

fn columns<T: Copy>(m: &[T], rows: usize, cols: Range<usize>) -> Vec<T> {
    m.chunks(m.len() / rows).flat_map(|row| &row[cols.clone()]).copied().collect()
}

fn widened(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<2>().0.iter().map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)).collect()
}
fn e8m0(b: u8) -> f32 {
    2f32.powi(i32::from(b) - 127)
}
fn e4m3(b: u8) -> f32 {
    let (e, m) = (i32::from(b >> 3 & 15), f32::from(b & 7));
    let v = if e == 0 { m * 2f32.powi(-9) } else { (8. + m) * 2f32.powi(e - 10) };
    if b & 128 != 0 { -v } else { v }
}
pub(crate) fn unhalved(b: [u8; 2]) -> f32 {
    let b = u16::from_le_bytes(b);
    let (e, m) = (i32::from(b >> 10 & 31), f32::from(b & 1023));
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => f32::NAN,
        _ => (1024. + m) * 2f32.powi(e - 25),
    };
    if b & 0x8000 != 0 { -v } else { v }
}
/// To the nearest FP16, halfway to the even one.
pub(crate) fn halved(v: f32) -> u16 {
    let (sign, a) = ((v.to_bits() >> 16 & 0x8000) as u16, v.abs());
    let bits = if a < 2f32.powi(-14) {
        (a * 2f32.powi(24)).round_ties_even() as u16
    } else {
        // The fraction's last 13 bits go; a carry into the exponent is right as it is.
        let b = a.to_bits() - (112 << 23);
        let rest = b & 8191;
        (b >> 13).saturating_add(u32::from(rest > 4096 || rest == 4096 && b >> 13 & 1 == 1)).min(0x7c00) as u16
    };
    if v.is_nan() { 0x7e00 } else { sign | bits }
}

fn through_half(v: f32) -> f32 {
    unhalved(halved(v).to_le_bytes())
}

/// The column of its tile of 32 that a lane of a warp holds, as the tensor cores take them.
fn place(lane: usize) -> usize {
    8 * (lane >> 2 & 3) + (lane & 3) + 4 * (lane >> 4)
}

/// Q8_0 rows: codes [n/32][k/128][4 steps][2 halves][32 lanes][16], scales as FP16 [n/32][k/128][32 lanes][4 steps], each twice.
pub fn q8(raw: &[u8], k: usize) -> [Vec<u8>; 2] {
    let stride = k / 32 * 34;
    let (mut codes, mut scales) = (Vec::with_capacity(raw.len()), Vec::new());
    for tile in raw.chunks(32 * stride) {
        let block = |lane: usize, b: usize| &tile[place(lane) * stride + 34 * b..][..34];
        for group in (0..k / 32).step_by(4) {
            for half in 0..8 {
                for lane in 0..32 {
                    codes.extend_from_slice(&block(lane, group + half / 2)[2 + half % 2 * 16..][..16]);
                }
            }
            for lane in 0..32 {
                for step in 0..4 {
                    let scale = &block(lane, group + step)[..2];
                    scales.extend_from_slice(scale);
                    scales.extend_from_slice(scale);
                }
            }
        }
    }
    [codes, scales]
}

/// Q5_K rows taken apart: a code of five bits for each weight, step and offset for every 32 of them. A weight is code x step + offset.
struct Groups {
    codes: Vec<u8>,
    scales: Vec<[f32; 2]>,
}
fn groups(raw: &[u8]) -> Groups {
    let blocks = raw.as_chunks::<176>().0;
    let (mut codes, mut scales) = (Vec::with_capacity(256 * blocks.len()), Vec::with_capacity(8 * blocks.len()));
    for b in blocks {
        let (d, least, s) = (unhalved([b[0], b[1]]), unhalved([b[2], b[3]]), &b[4..16]);
        for g in 0..8 {
            // Six bits each: the first four lie in a byte of their own, whose upper two bits belong to the last four.
            let six = |at: usize, third: u8| if g < 4 { s[at + g] & 63 } else { third | s[at + g - 4] >> 2 & 48 };
            let last = s[8 + g % 4];
            scales.push([f32::from(six(0, last & 15)) * d, -(f32::from(six(4, last >> 4)) * least)]);
        }
        for w in 0..256 {
            let low = b[48 + w / 64 * 32 + w % 32] >> (w % 64 / 32 * 4) & 15;
            codes.push(low | (b[16 + w % 32] >> (w / 32) & 1) << 4);
        }
    }
    Groups { codes, scales }
}

/// Q5_K rows: low bits [n/32][k/128][4 steps][32 lanes][4 words], fifth bits [n/32][k/128][32 lanes][4 steps] words, and step and
/// offset in FP16 [n/32][k/128][32 lanes][4 steps][2]. Weight 8 c + 2 i + p of a step has bits 16 p + 4 i on in word c, its fifth bit is
/// bit 16 p + 4 c + i.
pub fn q5(raw: &[u8], k: usize) -> Result<[Vec<u8>; 3]> {
    let Groups { codes, scales } = groups(raw);
    let (mut low, mut high, mut pairs) = (Vec::with_capacity(codes.len() / 2), Vec::new(), Vec::new());
    if !scales.iter().all(|[step, offset]| (0. ..0.0625).contains(step) && offset.is_finite()) {
        return Err(invalid("a Q5_K step is not below 1/16"));
    }
    for (tile, scales) in codes.chunks(32 * k).zip(scales.chunks(k)) {
        let step = |lane: usize, s: usize| &tile[place(lane) * k + 32 * s..][..32];
        for group in (0..k / 32).step_by(4) {
            for s in 0..4 {
                for lane in 0..32 {
                    for word in step(lane, group + s).as_chunks::<8>().0 {
                        let bits = |(j, c): (usize, &u8)| u32::from(c & 15) << (16 * (j % 2) + 4 * (j / 2));
                        low.extend(word.iter().enumerate().map(bits).sum::<u32>().to_le_bytes());
                    }
                }
            }
            for lane in 0..32 {
                for s in 0..4 {
                    let bits = |(j, c): (usize, &u8)| u32::from(c >> 4) << (16 * (j % 2) + j / 2);
                    high.extend(step(lane, group + s).iter().enumerate().map(bits).sum::<u32>().to_le_bytes());
                    pairs.extend(scales[place(lane) * (k / 32) + group + s].iter().flat_map(|v| halved(*v).to_le_bytes()));
                }
            }
        }
    }
    Ok([low, high, pairs])
}

/// The shared expert's third matrix for `six_moe`: a card's 576 columns of [5120, 2304] as three planes [160 tiles][18 groups][32 lanes].
/// Places 6 w to 6 w + 5 lie in word w from bit 2 on, places 30 and 31 in the words' lowest two bits; step x 2^130 and offset are FP32.
pub fn third(raw: &[u8], lane: usize) -> Result<[Vec<u8>; 3]> {
    let Groups { codes, scales } = groups(raw);
    let (mut low, mut pairs, mut top) = (Vec::new(), Vec::new(), Vec::new());
    for tile in 0..H / 32 {
        for group in 18 * lane..18 * (lane + 1) {
            for l in 0..32 {
                let at = (tile * 32 + place(l)) * (EXPERT / 32) + group;
                let c: [u32; 32] = std::array::from_fn(|j| codes[32 * at + j].into());
                let mut words: [u32; 5] = std::array::from_fn(|w| (0..6).map(|s| c[6 * w + s] << (2 + 5 * s)).sum());
                let ends = [c[30] & 3, c[30] >> 2 & 3, c[30] >> 4 | (c[31] & 1) << 1, c[31] >> 1 & 3, c[31] >> 3];
                words.iter_mut().zip(ends).for_each(|(w, e)| *w |= e);
                low.extend(words[..4].iter().flat_map(|w| w.to_le_bytes()));
                top.extend(words[4].to_le_bytes());
                let [step, offset] = scales[at];
                if step.abs() >= 0.25 {
                    return Err(invalid(format!("a step of {step}, six_moe takes less than 1/4")));
                }
                // 2^130 is no FP32 number.
                pairs.extend((step * 2f32.powi(65) * 2f32.powi(65)).to_le_bytes());
                pairs.extend(offset.to_le_bytes());
            }
        }
    }
    Ok([low, pairs, top])
}

/// Dense8: codes [n/32][k/16][32 lanes][16], the scales as they are.
pub fn dense8(codes: &[u8], scales: &[u8], k: usize) -> Result<[Vec<u8>; 2]> {
    // Bytes 0 and 2 of a word are one pair of neighbours, bytes 1 and 3 the next.
    const ORDER: [usize; 16] = [0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15];
    if scales.iter().any(|s| !(1..=246).contains(s)) {
        return Err(invalid("Dense8 takes scales from 2^-126 to 2^119"));
    }
    let mut out = Vec::with_capacity(codes.len());
    for tile in codes.chunks(32 * k) {
        for group in (0..k).step_by(16) {
            for lane in 0..32 {
                let row = &tile[place(lane) * k + group..][..16];
                out.extend(ORDER.map(|j| row[j]));
            }
        }
    }
    Ok([out, scales.to_vec()])
}

/// Wkv over Wgate, BF16 [1024][5120], seen as [64, 8, 2, 2, 10, 8, 4, 8] with its axes in the order 0 3 5 2 4 6 1 7.
fn pair(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    for at in 0..64 * 2 * 8 * 2 * 10 * 4 * 8 {
        let (rest, i1) = (at / 8, at % 8);
        let (rest, i6) = (rest / 4, rest % 4);
        let (rest, i4) = (rest / 10, rest % 10);
        let (rest, i2) = (rest / 2, rest % 2);
        let (rest, i5) = (rest / 8, rest % 8);
        let (i0, i3) = (rest / 2, rest % 2);
        let from = ((i0 * 8 + i1) * 2 + i2) * H + ((i3 * 10 + i4) * 8 + i5) * 32 + i6 * 8;
        out.extend_from_slice(&raw[2 * from..2 * from + 16]);
    }
    out
}

/// The index's key matrix [128][512], seen as [8, 4, 4, 2, 16, 16] with its axes in the order 0 1 4 3 5 2.
fn keys(m: &[f32]) -> Vec<f32> {
    let at = |i0: usize, i1: usize, i4: usize, i3: usize, i5: usize, i2: usize| ((i0 * 4 + i1) * 4 + i2) * 512 + (i3 * 16 + i4) * 16 + i5;
    let mut out = Vec::with_capacity(m.len());
    for (i0, i1) in (0..32).map(|i| (i / 4, i % 4)) {
        for i4 in 0..16 {
            for (i3, i5) in (0..32).map(|i| (i / 16, i % 16)) {
                out.extend((0..4).map(|i2| m[at(i0, i1, i4, i3, i5, i2)]));
            }
        }
    }
    out
}

/// keys [3 x 512][5120] x main [5120][3 x 5120], rounded once to FP16: [3 layers][3 taps][16 tiles][640 groups][32 lanes][8]. The products
/// are exact in FP32, the sums are FP64.
fn context(keys: &[f32], main: &[f32]) -> Vec<u8> {
    let tile = |rows: &[f32]| -> Vec<u16> {
        let mut out = vec![0; 32 * 3 * H];
        let mut sums = vec![0f64; 3 * H];
        for lane in 0..32 {
            sums.fill(0.);
            for (&a, row) in rows[place(lane) * H..][..H].iter().zip(main.chunks(3 * H)) {
                sums.iter_mut().zip(row).for_each(|(s, b)| *s += f64::from(a * b));
            }
            for (k, s) in sums.iter().enumerate() {
                // Tap by tap, eight neighbours of a lane together.
                out[k / 8 * 256 + lane * 8 + k % 8] = halved(*s as f32);
            }
        }
        out
    };
    let tiles: Vec<_> = std::thread::scope(|s| {
        let threads: Vec<_> = keys.chunks(32 * H).map(|rows| s.spawn(move || tile(rows))).collect();
        threads.into_iter().map(|t| t.join().expect("a tile of the context")).collect()
    });
    let mut out = Vec::with_capacity(2 * 9 * 512 * H);
    for layer in tiles.chunks(16) {
        for tap in 0..3 {
            for tile in layer {
                out.extend(tile[tap * 32 * H..][..32 * H].iter().flat_map(|h| h.to_le_bytes()));
            }
        }
    }
    out
}

/// BF16 rows of k as FP16 [k][rows].
fn turned(raw: &[u8], k: usize) -> Vec<u8> {
    let rows = raw.len() / 2 / k;
    let mut out = vec![0; raw.len()];
    for (block, to) in out.chunks_mut(2 * 64 * rows).enumerate() {
        for row in 0..rows {
            let from = &raw[2 * (row * k + 64 * block)..];
            for col in 0..to.len() / 2 / rows {
                let v = half(u16::from_le_bytes([from[2 * col], from[2 * col + 1]]));
                to[2 * (col * rows + row)..][..2].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

fn length(v: impl Iterator<Item = f64>) -> f64 {
    v.map(|x| x * x).sum::<f64>().sqrt()
}
/// Lengths are rounded up: they are bounds.
const UP: f64 = 1. + 1e-6;

/// Rows of 256 in four bits (value + 8, dimensions 8 j + i and 8 j + i + 4 in byte 4 j + i), and for each row the scale, the length of what is
/// left out, the larger of both lengths, and 0. The scale of a row is the one of 24 that leaves the least.
fn rough(rows: &[f32]) -> [Vec<u8>; 2] {
    let (mut codes, mut bounds) = (Vec::with_capacity(rows.len() / 2), Vec::new());
    for row in rows.as_chunks::<MARKOV>().0 {
        let w = row.map(f64::from);
        let top = w.iter().fold(1e-30, |a: f64, v| a.max(v.abs()));
        let code = |v: f64, s: f64| (v / s).round_ties_even().clamp(-8., 7.);
        let mut best = (f64::INFINITY, top / 7.);
        for step in 0..24 {
            let s = top / 7. * (1.12 - 0.03 * f64::from(step));
            let left = w.iter().map(|&v| (v - code(v, s) * s).powi(2)).sum();
            if left < best.0 {
                best = (left, s);
            }
        }
        let scale = best.1 as f32;
        let q = w.map(|v| code(v, scale.into()));
        let near = q.map(|q| q * f64::from(scale));
        let lengths = [length(w.iter().zip(near).map(|(w, n)| w - n)), length(w.into_iter()).max(length(near.into_iter()))];
        for v in [scale, (lengths[0] * UP) as f32, (lengths[1] * UP) as f32, 0.] {
            bounds.extend(v.to_le_bytes());
        }
        let q = q.map(|q| (q + 8.) as u8);
        codes.extend((0..MARKOV / 2).map(|b| q[b / 4 * 8 + b % 4] | q[b / 4 * 8 + b % 4 + 4] << 4));
    }
    [codes, bounds]
}

/// For each row of 256 its scale to eight bits, the reciprocal, its length and the sum of its rounded values; then the length of what is left out.
fn rounded(rows: &[f32]) -> [Vec<u8>; 2] {
    let (mut table, mut error) = (Vec::new(), Vec::new());
    for row in rows.as_chunks::<MARKOV>().0 {
        let scale = row.iter().fold(1e-20, |a: f32, v| a.max(v.abs())) / 127.;
        let inverse = 1. / scale;
        let e8 = row.map(|v| (v * inverse).round_ties_even());
        let left = length(row.iter().zip(e8).map(|(v, e)| f64::from(*v) - f64::from(e) * f64::from(scale)));
        for v in [scale, inverse, (length(row.iter().map(|v| f64::from(*v))) * UP) as f32, e8.iter().sum()] {
            table.extend(v.to_le_bytes());
        }
        error.extend(((left * UP) as f32).to_le_bytes());
    }
    [table, error]
}
