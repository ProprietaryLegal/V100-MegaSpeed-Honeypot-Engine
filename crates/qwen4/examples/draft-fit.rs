// SPDX-License-Identifier: Apache-2.0
//! Check the target taps, first filter, rotation, selector and proposal against the compiled draft ABI.
use doors::draft;
use pack::safetensors::{Checkpoint, Dtype};
use std::path::PathBuf;

fn main() -> Result<(), String> {
    let folder = PathBuf::from(std::env::args_os().nth(1).ok_or("give the IncoAI folder")?);
    let cfg = std::fs::read(folder.join("config.json")).map_err(|e| e.to_string())?;
    let cfg = json::parse(&cfg).map_err(|e| e.to_string())?;
    let config = cfg.at("config");
    let number = |k: &str| config.field(k).and_then(|n| n.whole::<u64>()).map_err(|e| e.to_string());
    let hidden = number("hidden_size")?;
    let vocab = number("vocab_size")?;
    let head = number("head_dim")?;
    let q = number("num_attention_heads")?;
    let kv = number("num_key_value_heads")?;
    let d = config.field("dflash_config").map_err(|e| e.to_string())?;
    let taps = d.field("target_layer_ids").and_then(|v| v.list()).map_err(|e| e.to_string())?;
    let taps = taps.iter().map(|v| v.whole::<u64>()).collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let file = Checkpoint::open(&folder).map_err(|e| e.to_string())?;
    let bytes = |name: &str| -> Result<u64, String> {
        let t = file.get(name).map_err(|e| e.to_string())?.extent;
        if t.dtype != Dtype::BF16 {
            return Err(format!("{name} is not BF16"));
        }
        Ok(t.bytes as u64)
    };
    if bytes("fc.weight")? != 2 * hidden * hidden * taps.len() as u64 {
        return Err("fc does not match the taps".into());
    }
    println!("target taps {taps:?}, {} bytes per token of draft KV", 2 * 2 * number("num_hidden_layers")? * kv * head);
    let (h, v, queries, keys) = (hidden as i32, vocab as i32, q as i32, kv as i32);
    if (hidden, vocab, q, kv, head) != (2048, 248320, 16, 2, 128) || taps != [19, 23, 27, 31, 35] {
        return Err("expected IncoAI Qwen4 GQA and target layers".into());
    }
    let mut wrong = Vec::new();
    for (door, need, have) in [
        ("tap", 2 * hidden, draft::SizedTap::input_bytes(1, h)),
        ("features", 2 * hidden * taps.len() as u64, draft::HalfFeatures::taps_bytes(1, h)),
        ("fc", bytes("fc.weight")?, draft::HalfFeatures::weight_bytes(h)),
        ("filter", bytes("layers.0.attention_conv.base_kernel")?, draft::SizedFilter::base_bytes(h)),
        ("turn Q", 2 * 8 * q * head, draft::SizedTurn::q_bytes(1, 8, queries)),
        ("turn K", 2 * 8 * kv * head, draft::SizedTurn::k_bytes(1, 8, keys)),
        ("rank", 2 * vocab, draft::SizedRank::logits_bytes(1, v)),
        ("edges", bytes("candidate_selector.predecessor_codebook")?, draft::SizedEdges::before_bytes(v)),
        ("propose", 4 * (2 + 3 * 7), draft::Propose::answer_bytes(1, 7)),
    ] {
        let have = have.ok_or_else(|| format!("invalid {door} dimensions"))?;
        println!("{door} needs {need} bytes, ABI specifies {have}");
        if have != need {
            wrong.push(door)
        }
    }
    if !wrong.is_empty() {
        return Err(format!("incompatible draft doors: {}", wrong.join(", ")));
    }
    Ok(())
}
