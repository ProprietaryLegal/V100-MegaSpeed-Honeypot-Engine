// SPDX-License-Identifier: Apache-2.0
// PLI Labs V-12 7cc56eb3, pack/dense.py and pack/draft.py. CPU conversion
// in Rust, with one final rounding for the table and recurrent head.
use super::{H, TP, VOCAB, require};
use crate::layout::{Piece, Split, half};
use crate::plan::Plan;
use crate::safetensors::{Checkpoint, Dtype, Tensor};
use crate::write::parallel;
use crate::{Layout, invalid};
use std::io::Result;

const RANK: usize = 256;
const WORDS: usize = VOCAB / TP;

fn value(bytes: &[u8; 2]) -> f64 {
    f32::from_bits(u32::from(u16::from_le_bytes(*bytes)) << 16) as f64
}

// Going by way of f32 would round values just beside a midpoint twice.
fn rounded(value: f64) -> Result<[u8; 2]> {
    let magnitude = value.abs();
    if !value.is_finite() || magnitude >= 65520.0 {
        return Err(invalid(format!("{value} leaves the FP16 range")));
    }
    let bits = magnitude.to_bits();
    let unsigned = if bits >> 52 < 1009 {
        (magnitude * 16_777_216.0).round_ties_even() as u16
    } else {
        let nearest = bits + (1 << 41) - 1 + ((bits >> 42) & 1);
        ((nearest >> 42) - (1008 << 10)) as u16
    };
    Ok((unsigned | ((value.to_bits() >> 48) as u16 & 0x8000)).to_le_bytes())
}

fn raw(src: &Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
    let input = require(src, name, Dtype::BF16, shape)?;
    let mut data = vec![0; input.extent.bytes];
    input.read_at(0, &mut data)?;
    Ok(data)
}

fn doubles(src: &Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<f64>> {
    let data = raw(src, name, shape)?;
    Ok(data.as_chunks::<2>().0.iter().map(value).collect())
}

fn halves(src: &Checkpoint, name: &str, rows: usize, width: usize) -> Result<Vec<u8>> {
    let mut data = raw(src, name, &[rows, width])?;
    for bytes in data.as_chunks_mut::<2>().0 {
        let bits = half(u16::from_le_bytes(*bytes));
        if bits & 0x7c00 == 0x7c00 {
            return Err(invalid(format!("{name} leaves the FP16 range")));
        }
        *bytes = bits.to_le_bytes();
    }
    Ok(data)
}

fn held(plan: &mut Plan<'_>, name: &str, layout: Layout, shape: &[usize], data: Vec<u8>) -> Result<()> {
    let weight = plan.next(name.to_owned(), layout, shape.to_vec())?;
    if data.len() != weight.bytes {
        return Err(invalid(format!(
            "{name} made {} bytes, expected {}",
            data.len(),
            weight.bytes
        )));
    }
    plan.pieces.push(Piece::held(weight, data));
    Ok(())
}

fn constant(plans: &mut [Plan<'_>], src: &Checkpoint, from: &str, to: &str, n: usize) -> Result<()> {
    let data: Vec<u8> = doubles(src, from, &[n])?
        .into_iter()
        .flat_map(|v| (v as f32).to_le_bytes())
        .collect();
    for plan in plans {
        held(plan, to, Layout::Fp32, &[n], data.clone())?;
    }
    Ok(())
}

fn embed(input: Tensor<'_>, norm: &[f64], first: usize, rows: usize) -> Result<[Vec<u8>; TP]> {
    let mut bytes = vec![0; rows * H * 2];
    input.read_at(first * H * 2, &mut bytes)?;
    let mut parts = std::array::from_fn(|_| Vec::with_capacity(rows * H / TP * 2));
    for row in bytes.chunks_exact(H * 2) {
        let values = row.as_chunks::<2>().0;
        let sum = values.iter().map(|x| value(x).powi(2)).sum::<f64>();
        let factor = (sum / H as f64 + 1e-6).sqrt().recip();
        for (i, (x, w)) in values.iter().zip(norm).enumerate() {
            parts[i / (H / TP)].extend_from_slice(&rounded(value(x) * factor * w)?);
        }
    }
    Ok(parts)
}

fn embedding(plans: &mut [Plan<'_>], main: &Checkpoint, workers: usize) -> Result<()> {
    let input = require(main, "model.llm.embed.weight", Dtype::BF16, &[VOCAB, H])?;
    let norm = doubles(main, "model.llm.embed_norm.weight", &[H])?;
    const BATCH: usize = 512;
    let parts = parallel(workers, VOCAB.div_ceil(BATCH), |i, _: &mut ()| {
        let first = i * BATCH;
        embed(input, &norm, first, BATCH.min(VOCAB - first))
    })?;
    for r in 0..TP {
        let mut data = Vec::with_capacity(VOCAB * H / TP * 2);
        for batch in &parts {
            data.extend_from_slice(&batch[r]);
        }
        held(&mut plans[r], "embed.table", Layout::Fp16, &[VOCAB, H / TP], data.clone())?;
        held(&mut plans[2 * TP + r], "embed.table", Layout::Fp16, &[VOCAB, H / TP], data)?;
    }
    Ok(())
}

struct Fold {
    weights: Vec<f64>,
    bias: Vec<f64>,
}

impl Fold {
    fn open(src: &Checkpoint) -> Result<Self> {
        Ok(Self {
            weights: doubles(src, "markov_head.hidden_out.weight", &[H, RANK])?,
            bias: doubles(src, "markov_head.hidden_out.bias", &[H])?,
        })
    }

    /// A strip of vocabulary rows shares each incoming projection row.
    fn rows(&self, head: Tensor<'_>, start: usize, rows: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut input = vec![0; rows * H * 2];
        head.read_at(start * H * 2, &mut input)?;
        let mut products = vec![[0.0; RANK]; rows];
        let mut biases = vec![0.0; rows];
        for (k, w) in self.weights.as_chunks::<RANK>().0.iter().enumerate() {
            for ((row, sum), bias) in input.chunks_exact(H * 2).zip(&mut products).zip(&mut biases) {
                let x = value(&row.as_chunks::<2>().0[k]);
                *bias += self.bias[k] * x;
                for (y, c) in sum.iter_mut().zip(w) {
                    *y += c * x;
                }
            }
        }
        let mut data = Vec::with_capacity(rows * RANK * 2);
        for &x in products.as_flattened() {
            data.extend_from_slice(&rounded(x)?);
        }
        let bias = biases.into_iter().flat_map(|x| (x as f32).to_le_bytes()).collect();
        Ok((data, bias))
    }
}

fn heads<'a>(plans: &mut [Plan<'a>], main: &'a Checkpoint, draft: &Checkpoint, workers: usize) -> Result<()> {
    let head = require(main, "model.llm.unembed.weight", Dtype::BF16, &[VOCAB, H])?;
    let query = require(main, "model.llm.attn_res.output_query", Dtype::F32, &[H])?;
    let fold = Fold::open(draft)?;
    for (r, plan) in plans.iter_mut().enumerate() {
        let rank = crate::Rank::new(r, TP)?;
        let weight = plan.next("head.head".into(), Layout::Fp16, vec![WORDS, H])?;
        plan.pieces
            .push(Piece::new(weight, head, &Split::Outputs.select(rank, VOCAB, H)?)?);
        let weight = plan.next("head.output_query".into(), Layout::Fp32, vec![H])?;
        plan.pieces
            .push(Piece::new(weight, query, &Split::Whole.select(rank, H, 1)?)?);
        const BATCH: usize = 16;
        let parts = parallel(workers, WORDS.div_ceil(BATCH), |i, _: &mut ()| {
            fold.rows(head, r * WORDS + i * BATCH, BATCH.min(WORDS - i * BATCH))
        })?;
        let mut data = Vec::with_capacity(WORDS * RANK * 2);
        let mut bias = Vec::with_capacity(WORDS * 4);
        for (values, extra) in parts {
            data.extend(values);
            bias.extend(extra);
        }
        held(plan, "draft.fold", Layout::Fp16, &[WORDS, RANK], data)?;
        held(plan, "draft.fold_bias", Layout::Fp32, &[WORDS], bias)?;
    }
    constant(plans, main, "model.llm.norm.weight", "head.norm", H)
}

fn layer(plans: &mut [Plan<'_>], src: &Checkpoint, i: usize) -> Result<()> {
    let prefix = format!("layers.{i}");
    let name = |field: &str| format!("draft.D{i}.{field}");
    // Outputs are concatenated after splitting each individual product.
    for (field, sources) in [
        (
            "context",
            &[("self_attn.k_proj_ctx", 1024), ("self_attn.v_proj_ctx", 1024)][..],
        ),
        (
            "wide",
            &[
                ("self_attn.q_proj", 6144),
                ("self_attn.k_proj", 1024),
                ("self_attn.v_proj", 1024),
            ][..],
        ),
        ("gate_up", &[("mlp.gate_proj", 18432), ("mlp.up_proj", 18432)][..]),
    ] {
        let mut parts: [Vec<u8>; TP] = Default::default();
        let mut rows = 0;
        for &(matrix, n) in sources {
            let data = halves(src, &format!("{prefix}.{matrix}.weight"), n, H)?;
            rows += n / TP;
            for (part, piece) in parts.iter_mut().zip(data.chunks_exact(data.len() / TP)) {
                part.extend_from_slice(piece);
            }
        }
        for (plan, part) in plans.iter_mut().zip(parts) {
            held(plan, &name(field), Layout::Fp16, &[rows, H], part)?;
        }
    }
    for (field, matrix, width) in [("out", "self_attn.o_proj", 6144), ("down", "mlp.down_proj", 18432)] {
        let data = halves(src, &format!("{prefix}.{matrix}.weight"), H, width)?;
        for (r, plan) in plans.iter_mut().enumerate() {
            let span = 2 * width / TP;
            let mut part = Vec::with_capacity(H * span);
            for row in data.chunks_exact(2 * width) {
                part.extend_from_slice(&row[r * span..(r + 1) * span]);
            }
            held(plan, &name(field), Layout::Fp16, &[H, width / TP], part)?;
        }
    }
    for (field, key, n) in [
        ("attn_norm", "input_layernorm", H),
        ("mlp_norm", "post_attention_layernorm", H),
        ("context_norm", "dflare_norm", H),
        ("q_norm", "self_attn.q_norm", 128),
        ("k_norm", "self_attn.k_norm", 128),
        ("context_k_norm", "self_attn.k_norm_ctx", 128),
    ] {
        constant(plans, src, &format!("{prefix}.{key}.weight"), &name(field), n)?;
    }
    Ok(())
}

fn recurrent(plans: &mut [Plan<'_>], src: &Checkpoint) -> Result<()> {
    let w1 = halves(src, "markov_head.markov_w1.weight", VOCAB, RANK)?;
    let projection = halves(src, "markov_head.rnn_proj.weight", 768, 2 * RANK + 2 * H)?;
    let mut step = Vec::new();
    let mut given = Vec::new();
    for row in projection.chunks_exact(4 * (RANK + H)) {
        step.extend_from_slice(&row[..4 * RANK]);
        given.extend_from_slice(&row[4 * RANK..]);
    }
    let mut shares = Vec::new();
    for row in doubles(src, "fuse_weight", &[6, 8])?.chunks_exact(8) {
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denominator: f64 = row.iter().map(|x| (x - max).exp()).sum();
        for x in row {
            shares.extend_from_slice(&(((x - max).exp() / denominator) as f32).to_le_bytes());
        }
    }
    for plan in plans.iter_mut() {
        held(plan, "draft.w1", Layout::Fp16, &[VOCAB, RANK], w1.clone())?;
        held(plan, "draft.rnn_step", Layout::Fp16, &[768, 2 * RANK], step.clone())?;
        held(plan, "draft.rnn_given", Layout::Fp16, &[768, 2 * H], given.clone())?;
        held(plan, "draft.shares", Layout::Fp32, &[6, 8], shares.clone())?;
    }
    for (key, name, n) in [
        ("norm.weight", "norm", H),
        ("mask_embed", "mask_embed", H),
        ("markov_head.dflare_norm.weight", "markov_norm", H),
        ("markov_head.rnn_proj.bias", "rnn_bias", 768),
    ] {
        constant(plans, src, key, &format!("draft.{name}"), n)?;
    }
    Ok(())
}

pub(super) fn append<'a>(plans: &mut [Plan<'a>], main: &'a Checkpoint, draft: &'a Checkpoint, workers: usize) -> Result<()> {
    embedding(plans, main, workers)?;
    let last = &mut plans[2 * TP..];
    heads(last, main, draft, workers)?;
    for i in 0..5 {
        layer(last, draft, i)?;
    }
    recurrent(last, draft)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_rounds_once() {
        // The representable values on either side are 1 and 1 + 2^-10.
        let mid = 1.0 + 2.0f64.powi(-11);
        for (value, expected) in [
            (mid, 0x3c00),
            (mid.next_up(), 0x3c01),
            (-mid.next_up(), 0xbc01),
            (2.0f64.powi(-25), 0),
            (2.0f64.powi(-25).next_up(), 1),
            (65504.0, 0x7bff),
        ] {
            assert_eq!(u16::from_le_bytes(rounded(value).unwrap()), expected);
        }
        for invalid in [65520.0, f64::INFINITY, f64::NAN] {
            assert!(rounded(invalid).is_err());
        }
    }

    #[test]
    #[ignore = "needs the published NVFP4 checkpoint and V-12 files"]
    fn public_ends() -> Result<()> {
        use super::super::{source, tests::input};
        let root = input("INKLING_CHECKPOINT");
        let base = input("INKLING_BASE");
        let main = source(&root)?;
        let draft = Checkpoint::open(root.join("mtp.safetensors"))?;
        let input = main.checkpoint.get("model.llm.embed.weight")?;
        let norm = doubles(&main.checkpoint, "model.llm.embed_norm.weight", &[H])?;
        let head = main.checkpoint.get("model.llm.unembed.weight")?;
        let fold = Fold::open(&draft)?;
        for r in 0..TP {
            let table = Checkpoint::shard(&base.join(format!("embed.r{r}")))?;
            let reference = Checkpoint::shard(&base.join(format!("draft.r{r}")))?;
            for local in [0, WORDS - 16] {
                let first = WORDS * r + local;
                let columns = embed(input, &norm, first, 16)?;
                let (projection, extra) = fold.rows(head, first, 16)?;
                for (tensor, row, got) in [
                    (table.get("table")?, first, &columns[r]),
                    (reference.get("fold")?, local, &projection),
                    (reference.get("fold_bias")?, local, &extra),
                ] {
                    let mut expected = vec![0; got.len()];
                    tensor.read_at(row * got.len() / 16, &mut expected)?;
                    assert!(
                        *got == expected,
                        "{} rank {r} row {row} shape {:?}",
                        tensor.shard,
                        tensor.extent.shape
                    );
                }
            }
        }
        Ok(())
    }
}
