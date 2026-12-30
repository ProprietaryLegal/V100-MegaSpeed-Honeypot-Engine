// SPDX-License-Identifier: Apache-2.0
//! The sizes of the model, by the names its checkpoint gives them.

use json::{At, Wrong};
use units::Pos;

/// How far back a layer sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// The last [`WINDOW`] rows; queries and keys are turned by their place.
    Window,
    /// The whole chat; no places.
    All,
}

/// The kernels for a window are built for this one, and all of them for heads of 128.
pub const WINDOW: u32 = 2048;
pub const HEAD: i32 = 128;

/// Only the thirteen global layers change their cache format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cache {
    #[default]
    Half,
    Eight,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sizes {
    pub cache: Cache,
    pub layers: Vec<Reach>,
    pub width: i32,
    pub mlp: i32,
    pub heads: i32,
    pub kv_heads: i32,
    /// Words that exist.
    pub words: i32,
    /// Rows of the table of words and columns of the head: the words, filled up to whole panels.
    pub columns: i32,
    pub longest: Pos,
    /// Of the norms in front of a part, and of the last one.
    pub eps: f32,
    /// Of the norms behind a part.
    pub post_eps: f32,
    /// Of the scores in attention.
    pub attention: f32,
    pub theta: f64,
    /// Scores of words are multiplied by `output`, then bent to lie below `cap`.
    pub output: f32,
    pub cap: f32,
}

impl Sizes {
    pub fn read(at: &At) -> Result<Sizes, Wrong> {
        let whole = |name: &str| at.field(name)?.whole::<i32>();
        let real = |name: &str| at.field(name)?.real();
        let only = |name: &str, wanted: i32| match whole(name)? {
            has if has == wanted => Ok(()),
            has => Err(at.field(name)?.wrong(format!("is {has}; our kernels are built for {wanted}"))),
        };
        only("head_dim", HEAD)?;
        only("sliding_window", WINDOW as i32)?;
        let layers: Vec<Reach> = at.field("layer_types")?.list()?.iter().map(|layer| match layer.text()? {
            "sliding_attention" => Ok(Reach::Window),
            "full_attention" => Ok(Reach::All),
            other => Err(layer.wrong(format!("is {other}, a sort of layer this family does not have"))),
        }).collect::<Result<_, _>>()?;
        let count = at.field("num_hidden_layers")?;
        if count.whole::<usize>()? != layers.len() || layers.is_empty() {
            return Err(count.wrong(format!("does not fit the {} layers of `layer_types`", layers.len())));
        }
        let rope = at.field("rope_parameters")?;
        let theta = rope.field("rope_theta")?.real()?;
        let rotations = at.field("layer_rope_theta")?;
        let values = rotations.list()?;
        if values.len() != layers.len() {
            return Err(rotations.wrong(format!("expected one setting for each of {} layers", layers.len())));
        }
        for (layer, reach) in values.iter().zip(&layers) {
            let wanted = if *reach == Reach::Window { theta } else { 0.0 };
            if layer.real()? != wanted {
                return Err(layer.wrong(format!("is not {wanted}, which such a layer has")));
            }
        }
        Ok(Sizes {
            cache: Cache::Half,
            layers,
            width: whole("hidden_size")?,
            mlp: whole("intermediate_size")?,
            heads: whole("num_attention_heads")?,
            kv_heads: whole("num_key_value_heads")?,
            words: whole("vocab_size")?,
            columns: whole("padded_vocab_size")?,
            longest: Pos(at.field("max_position_embeddings")?.whole()?),
            eps: real("rms_norm_eps")? as f32,
            post_eps: real("post_norm_eps")? as f32,
            attention: real("qk_scale_factor")? as f32 / (HEAD as f32).sqrt(),
            theta,
            output: real("output_multiplier")? as f32,
            cap: real("final_logit_softcapping")? as f32,
        })
    }

    /// Columns of all query heads, and of all heads of keys.
    pub fn q(&self) -> i32 {
        self.heads * HEAD
    }
    pub fn kv(&self) -> i32 {
        self.kv_heads * HEAD
    }
    pub fn count(&self, reach: Reach) -> usize {
        self.layers.iter().filter(|layer| **layer == reach).count()
    }
}
