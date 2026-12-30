// SPDX-License-Identifier: Apache-2.0
//! All that DeepSeek needs to see, in one file beside a pack's cards: the tower, the two layers from it to the text model, and for every layer of the text the bias with which
//! a picture's rows choose their experts. The files of the cards stay as they are, so a pack of 333 GB learns to see with 0.97 GB more, and the same file serves any number of
//! cards. The three biases of the drafter's layers stay out: the maker's own code drafts without them.
use crate::layout::{Piece, Split::Whole};
use crate::plan::{Plan, Source};
use crate::safetensors::Dtype;
use crate::{ALIGN, Crc32c, Head, Layout, Pack, Rank, STEP, Weight, integer, invalid, wrong};
use json::At;
use std::io::{Error, ErrorKind, Result};
use std::path::Path;

pub const FILE: &str = "pictures.hpk";
/// The word that stands for every row of a picture in the maker's text.
pub const WORD: usize = 129264;
/// Of the text model.
pub const LAYERS: usize = 40;
/// Of the tower.
pub const BLOCKS: usize = 32;
/// Widths of the tower's rows, of its blocks' second half and of the text's rows; experts of a layer.
const D: usize = 1024;
const FF: usize = 2816;
const H: usize = 5120;
const EXPERTS: usize = 384;

/// Bytes of one layer's bias.
pub const BIAS: usize = 4 * EXPERTS;
/// The bias with which a picture's rows choose their experts in this layer of the text.
pub fn bias(layer: usize) -> String {
    format!("layers.{layer}.ffn.gate.bias_vl")
}

fn settings(config: &At<'_>) -> Result<()> {
    let v = config.field("vision_config").map_err(wrong)?;
    let fields = [
        ("num_hidden_layers", BLOCKS), ("hidden_size", D), ("num_attention_heads", 16), ("intermediate_size", FF), ("patch_size", 14), ("rope_theta", 10000), ("downsample_ratio", 3),
        ("max_image_tokens", 1024), ("min_pixels", 295936),
    ];
    let right = |at: &At<'_>, name: &str, want| match integer(at.field(name).map_err(wrong)?)? {
        n if n == want => Ok(()),
        n => Err(invalid(format!("{}.{name} is {n}, {want} is wanted", at.way))),
    };
    right(config, "image_token_id", WORD)?;
    fields.into_iter().try_for_each(|(name, want)| right(&v, name, want))?;
    match v.field("max_wh_ratio").map_err(wrong)?.value {
        json::Value::Null => Ok(()),
        _ => Err(invalid("a limit to a picture's sides, which this engine does not know")),
    }
}

/// Every weight of the file, in its order, with the maker's names and shapes.
fn weights() -> Vec<(String, Layout, Vec<usize>)> {
    let half = |name: &str, shape: &[usize]| (name.to_string(), Layout::Fp16, shape.to_vec());
    let mut all = vec![half("vision.patch_embed.proj.weight", &[D, 3 * 14 * 14]), half("vision.patch_embed.proj.bias", &[D])];
    for i in 0..BLOCKS {
        let block = [
            ("norm1.weight", &[D][..]), ("attn.wqkv.weight", &[3 * D, D]), ("attn.wqkv.bias", &[3 * D]), ("attn.wo.weight", &[D, D]), ("attn.wo.bias", &[D]),
            ("norm2.weight", &[D]), ("mlp.w1.weight", &[2 * FF, D]), ("mlp.w2.weight", &[D, FF]),
        ];
        all.extend(block.map(|(name, shape)| half(&format!("vision.blocks.{i}.{name}"), shape)));
    }
    all.push(half("vision.norm.weight", &[D]));
    all.extend([("aligner.w1.weight", &[H, 9 * D][..]), ("aligner.w1.bias", &[H]), ("aligner.w2.weight", &[H, H]), ("aligner.w2.bias", &[H])].map(|(name, shape)| half(name, shape)));
    all.extend(["image_start", "image_newline", "image_end"].map(|name| half(name, &[H])));
    all.extend((0..LAYERS).map(|layer| (bias(layer), Layout::Fp32, vec![EXPERTS])));
    all
}

/// Where each weight lies in the file's data, and how long that is. `open` takes no other file, so a card can be planned before there is one.
pub fn places() -> (Vec<Weight>, usize) {
    let mut end = 0usize;
    let all = weights().into_iter().map(|(name, layout, shape)| {
        let bytes = layout.bytes(&shape).expect("a weight of the tower has a size");
        let offset = end.next_multiple_of(ALIGN);
        end = offset + bytes;
        Weight { name, layout, shape, offset, bytes }
    });
    (all.collect(), end.next_multiple_of(STEP))
}

fn plan(source: &Source) -> Result<Plan<'_>> {
    let config = source.config.at("config");
    settings(&config)?;
    let mut sizes = json::Object::default();
    for name in ["vision_config", "image_token_id"] {
        sizes.set(name, config.field(name).map_err(wrong)?.value.clone());
    }
    let mut plan = Plan::new(crate::deepseek::FAMILY, sizes, Rank::new(0, 1)?);
    plan.pictures = true;
    for (name, layout, shape) in weights() {
        if layout == Layout::Fp16 {
            plan.section(source, "", "").half(&name, &shape, Whole)?;
            continue;
        }
        let tensor = source.checkpoint.get(&name)?;
        if tensor.extent.dtype != Dtype::F32 || tensor.extent.shape != shape {
            return Err(invalid(format!("{name} is {:?} {:?}, F32 {shape:?} is wanted", tensor.extent.dtype, tensor.extent.shape)));
        }
        let weight = Weight { offset: plan.end().next_multiple_of(ALIGN), bytes: layout.bytes(&shape)?, name, layout, shape };
        plan.pieces.push(Piece::new(weight, tensor, &Whole.select(plan.rank, EXPERTS, 1)?)?);
    }
    Ok(plan)
}

/// Writes the file beside the cards of `pack`, from the checkpoint that the pack was made of or another form of the same release.
pub fn write(source: &Path, pack: &Path, workers: usize) -> Result<Head> {
    let checkpoint = Source::open(source)?;
    let first = Pack::open(pack.join("rank0.hpk"))?;
    belongs(&checkpoint, &first)?;
    if pack.join(FILE).try_exists()? {
        return Err(Error::new(ErrorKind::AlreadyExists, format!("{} exists", pack.join(FILE).display())));
    }
    let partial = pack.join("pictures.partial");
    let head = crate::write::write_rank(plan(&checkpoint)?, &first.head().fingerprint, &partial, workers, Crc32c::new()?)?;
    std::fs::rename(partial, pack.join(FILE))?;
    std::fs::File::open(pack)?.sync_all()?;
    Ok(head)
}

/// Whether the pack is of the same release as this checkpoint. To hash both again takes the drive minutes, so it compares to the bit what the first card's layers choose their experts with:
/// the same model comes with its experts in more than one form, and this is the same in all of them.
fn belongs(source: &Source, first: &Pack) -> Result<()> {
    let head = first.head();
    if head.family != crate::deepseek::FAMILY {
        return Err(invalid(format!("pictures of DeepSeek beside a pack of {:?}", head.family)));
    }
    let mut looked = 0;
    for weight in head.tensors.iter().filter(|w| w.name.starts_with("layers.") && w.name.ends_with(".ffn.gate.bias")) {
        let (mut theirs, mut ours) = (vec![0; weight.bytes], vec![0; weight.bytes]);
        source.checkpoint.get(&weight.name)?.read_at(0, &mut theirs)?;
        first.read_at(weight.offset, &mut ours)?;
        if theirs != ours {
            return Err(invalid(format!("the pack is of another release: its {} differs", weight.name)));
        }
        looked += 1;
    }
    if looked == 0 { Err(invalid("the first card of the pack has no layer to compare")) } else { Ok(()) }
}

/// The file beside this pack's cards, if it has one. Then it reads pictures. A file of another pack is an error, not none.
pub fn open(folder: &Path, pack: &Head) -> Result<Option<Pack>> {
    let path = folder.join(FILE);
    let said = |e: Error| Error::new(e.kind(), format!("{}: {e}", path.display()));
    // A cut may link to the original tower. A broken link still names a required file.
    match path.symlink_metadata() {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(said(e)),
        Ok(_) => (),
    }
    let file = Pack::open(&path).map_err(said)?;
    let head = file.head();
    let right = head.family == crate::deepseek::FAMILY && head.pictures && head.drafter.is_none() && head.rank == Rank::new(0, 1)?;
    if !right || head.fingerprint != pack.fingerprint {
        return Err(said(invalid("not this pack's pictures")));
    }
    if (&head.tensors, head.data_bytes) != (&places().0, places().1) {
        return Err(said(invalid("other weights than this engine's tower has, or in other places")));
    }
    Ok(Some(file))
}
