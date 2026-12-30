// SPDX-License-Identifier: Apache-2.0
//! Inkling 2 Small NVFP4, PLI Labs V-12 at 7cc56eb3. One HPK per card.
//! CPU conversion from the published checkpoint plus the calibrated 8/9-bit
//! files and the two-bit head. No base pack is needed to build the ranks.
mod ends;
mod experts;

pub(crate) use experts::Experts;
pub use experts::{EXPERT_BYTES, Expert};

use crate::layout::{Piece, Split};
use crate::plan::{Plan, Source};
use crate::safetensors::{Checkpoint, Dtype, Tensor};
use crate::{Head, Layout, Rank, invalid, wrong};
use std::collections::BTreeMap;
use std::fs;
use std::io::Result;
use std::path::Path;

pub const FAMILY: &str = "inkling2";
pub const CARDS: usize = 12;
pub const TP: usize = 4;
pub const CUT: [usize; 4] = [0, 17, 33, 48];
const H: usize = 4608;
const VOCAB: usize = 201024;

// btbtyler09 b3ad9ef. The published total includes 4,032 bytes that do
// not belong to any tensor. Only this exact index has the correction.
const INDEX: &str = "4b55b7eaad6cf53504721739501a4c22674bcf23549f39438b92d7258ff7d7b8";
const PAYLOAD: usize = 344_191_758_720;
const CONFIG: &str = "921e74afc6a0092e51023bd69722e82bc639e4544cdf2bd189f1d423014e8616";

fn source(root: &Path) -> Result<Source> {
    let raw = std::fs::read(root.join("config.json"))?;
    if crate::sha256(&raw).iter().map(|b| format!("{b:02x}")).collect::<String>() != CONFIG {
        return Err(invalid("expected the Inkling 2 Small NVFP4 b3ad9ef configuration"));
    }
    let config = json::parse(&raw).map_err(wrong)?;
    let checkpoint = Checkpoint::pinned(&root.join("model.safetensors.index.json"), INDEX, PAYLOAD)?;
    Ok(Source {
        checkpoint,
        raw,
        config,
        config_name: "config.json",
        bases: Default::default(),
    })
}

fn require<'a>(src: &'a Checkpoint, name: &str, dtype: Dtype, shape: &[usize]) -> Result<Tensor<'a>> {
    let tensor = src.get(name)?;
    let extent = tensor.extent;
    if extent.dtype != dtype || extent.shape != shape {
        return Err(invalid(format!(
            "{name} is {:?} {:?}, expected {dtype:?} {shape:?}",
            extent.dtype, extent.shape
        )));
    }
    Ok(tensor)
}

fn calibrated<'a>(plan: &mut Plan<'a>, src: &'a Checkpoint, prefix: &str, fields: &[(&str, Dtype, &[usize])]) -> Result<()> {
    if src.iter().len() != fields.len() {
        return Err(invalid(format!(
            "wrong number of fields in {prefix} on rank {}",
            plan.rank.index()
        )));
    }
    for &(name, dtype, shape) in fields {
        let tensor = require(src, name, dtype, shape)?;
        let layout = match dtype {
            Dtype::F16 => Layout::Fp16,
            Dtype::F32 => Layout::Fp32,
            Dtype::U8 => Layout::Native,
            _ => return Err(invalid("unsupported calibration format")),
        };
        let weight = plan.next(format!("{prefix}.{name}"), layout, shape.to_vec())?;
        let slice = Split::Whole.select(plan.rank, shape[0], 1)?;
        plan.pieces.push(Piece::new(weight, tensor, &slice)?);
    }
    Ok(())
}

fn dense<'a>(plan: &mut Plan<'a>, src: &'a Checkpoint, layer: usize) -> Result<()> {
    use Dtype::{F16, F32, U8};
    let global = layer % 6 == 5;
    let wide = if global { 18_447_296 } else { 18_216_768 };
    let inputs = [if global { 3 } else { 1 }, H];
    let width = [wide];
    let mut fields: Vec<(&str, Dtype, &[usize])> = vec![
        ("out.9", U8, &[8_202_240]),
        ("wide.8", U8, &width),
        ("router", F16, &[384, H]),
        ("rel_proj", F32, &[16, 1024]),
        ("attn_taps", F32, &[4, H]),
        ("mlp_taps", F32, &[4, H]),
        ("mlp_query", F32, &[H]),
        ("mlp_norm", F32, &[H]),
        ("attn_norm", F32, &inputs),
        ("router_bias", F32, &[384]),
        ("up_gs", F32, &[384]),
        ("down_gs", F32, &[384]),
        ("k_taps", F32, &[4, 256]),
        ("v_taps", F32, &[4, 256]),
        ("q_scale", F32, &[12, 128]),
        ("r_scale", F32, &[12, 16]),
    ];
    if layer != 0 {
        fields.push(("attn_query", F32, &inputs));
    }
    calibrated(plan, src, &format!("layers.{layer}"), &fields)
}

fn ranking<'a>(plan: &mut Plan<'a>, src: &'a Checkpoint) -> Result<()> {
    calibrated(
        plan,
        src,
        "rank",
        &[
            ("mend", Dtype::F32, &[50272, 2]),
            ("size", Dtype::F16, &[H]),
            ("small", Dtype::U8, &[58_982_400]),
        ],
    )
}

struct Calibration {
    files: BTreeMap<String, Checkpoint>,
}

impl Calibration {
    fn open(folder: &Path) -> Result<Self> {
        let mut files = BTreeMap::new();
        for r in 0..TP {
            for name in (0..48).map(|i| format!("L{i:02}r{r}.dense")).chain([format!("rank.r{r}")]) {
                files.insert(name.clone(), Checkpoint::shard(&folder.join(name))?);
            }
        }
        Ok(Self { files })
    }
}

fn plans<'a>(main: &'a Source, calibration: &'a Calibration) -> Result<Vec<Plan<'a>>> {
    let config = main.config.at("config");
    let mut sizes = config.field("text_config").and_then(|v| v.object()).map_err(wrong)?.clone();
    let mtp = config.field("mtp_config").and_then(|v| v.object()).map_err(wrong)?.clone();
    sizes.set("eos_token_id", 200006);
    sizes.set("cut", CUT.to_vec());
    sizes.set("tp", TP);
    sizes.set("wide_bits", 8);
    sizes.set("out_bits", 9);
    sizes.set("kv_bits", 8);
    let mut plans = Vec::with_capacity(CARDS);
    for k in 0..CARDS {
        let (stage, r) = (k / TP, k % TP);
        let mut plan = Plan::new(FAMILY, sizes.clone(), Rank::new(k, CARDS)?);
        plan.drafter = Some(mtp.clone());
        for layer in CUT[stage]..CUT[stage + 1] {
            experts::append(&mut plan, &main.checkpoint, layer)?;
            let file = &calibration.files[&format!("L{layer:02}r{r}.dense")];
            dense(&mut plan, file, layer).map_err(|e| invalid(format!("layer {layer}, rank {k}: {e}")))?;
        }
        if stage == 2 {
            ranking(&mut plan, &calibration.files[&format!("rank.r{r}")])?;
        }
        plans.push(plan);
    }
    Ok(plans)
}

/// Build the twelve ranks from the original, unmodified release directory.
/// Its main index intentionally omits the drafter.
pub fn pack(root: &Path, calibration: Option<&Path>, output: &Path, cards: usize, workers: usize) -> Result<Vec<Head>> {
    if cards != CARDS {
        return Err(invalid("Inkling 2 Small needs twelve cards, four per stage"));
    }
    if workers == 0 || workers > std::thread::available_parallelism()?.get() {
        return Err(invalid("thread count outside available processors"));
    }
    if output.try_exists()? {
        return Err(invalid(format!("{} exists", output.display())));
    }
    let main = source(root)?;
    let draft = Checkpoint::open(root.join("mtp.safetensors"))?;
    let calibration =
        Calibration::open(calibration.ok_or_else(|| invalid("Inkling needs its calibrated dense and ranking files"))?)?;
    let mut plans = plans(&main, &calibration)?;
    let mut assets = Vec::new();
    for name in ["tokenizer.json", "chat_template.jinja", "tokenizer_config.json"] {
        let data = fs::read(root.join(name))?;
        if data.is_empty() {
            return Err(invalid(format!("empty {name}")));
        }
        assets.push((name, data));
    }
    let mut files = vec![("mtp.safetensors".to_owned(), &draft.files["mtp.safetensors"])];
    for (name, shard) in &calibration.files {
        files.push((format!("calibration/{name}"), &shard.files[name]));
    }
    eprintln!("Inkling: fingerprinting the checkpoint, drafter and calibration");
    let fingerprint = crate::fingerprint::with_files(&main, None, &assets, &files, workers)?;
    eprintln!("Inkling: preparing both tables, head and five draft layers");
    ends::append(&mut plans, &main.checkpoint, &draft, workers)?;
    eprintln!("Inkling: writing twelve ranks");
    crate::write::finish(output, plans, assets, fingerprint, workers, |_, _, _| Ok(()))
}

#[cfg(test)]
mod tests;
