// SPDX-License-Identifier: Apache-2.0
//! What the attention of a long pass by rows (`attention_nano_pass`) needs besides a card's pack. The card that keeps a row makes all sixteen of its queries, and of their matrix a pack holds
//! a quarter: `bind` brings the whole one from the packs of all four cards. The index's queries stand behind a norm of their own; its weights go into their matrix once, at the start.
use crate::family::Nano;
use crate::pass::Cut;
use crate::{Mixer, Share};
use doors::attention::{NanoPass, NanoPassAsks};
use model::{Lay, Spot, Step};
use pack::Pack;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use units::PAGE;

#[derive(Clone, Copy)]
pub(crate) struct Heads {
    /// The four cards' quarters of `wq`, one behind the other.
    pub queries: Spot,
    pub asks: Spot,
    pub turns: Spot,
}

pub(crate) struct ByRows {
    /// The layers with attention, in their order: the first part of their weights' names.
    layers: Vec<(String, Heads)>,
    /// `bind` has brought the whole matrices.
    bound: bool,
}

impl ByRows {
    /// So many lists of positions lie in the launch's work space: one for each block of its attention.
    pub const LISTS: u64 = 160 * 16384 * 4;

    pub fn new(lay: &mut Lay, model: &Nano) -> Self {
        let layers = model.sizes.blocks.iter().filter(|b| b.mixer == Mixer::Dsa).map(|b| {
            let name = format!("layers.{}.attention.", b.index);
            let heads = Heads {
                queries: lay.take(4 * model.weight(&format!("{name}wq.weight")).bytes),
                asks: lay.fit(NanoPassAsks::asks_bytes()),
                turns: lay.fit(NanoPassAsks::turns_bytes()),
            };
            (name, heads)
        });
        Self { layers: layers.collect(), bound: false }
    }

    /// The whole matrices are there.
    pub fn bound(&self) -> bool {
        self.bound
    }

    /// What `begin` makes and every round finds.
    pub fn made(&self) -> impl Iterator<Item = Spot> {
        self.layers.iter().flat_map(|(_, h)| [h.asks, h.turns])
    }
}

impl Share {
    pub(crate) fn bind_heads(&mut self, folder: &Path) -> Result<(), String> {
        let Some(by_rows) = &mut self.by_rows else { return Ok(()) };
        let mut whole = vec![Vec::new(); by_rows.layers.len()];
        for card in 0..self.rank.count() {
            let file = folder.join(format!("rank{card}.hpk"));
            let wrong = |e: &dyn std::fmt::Display| format!("{}: {e}", file.display());
            let data = Pack::open(&file).map_err(|e| wrong(&e))?.data_offset() as u64;
            let open = File::open(&file).map_err(|e| wrong(&e))?;
            for ((name, _), matrix) in by_rows.layers.iter().zip(&mut whole) {
                let quarter = self.weights[&format!("{name}wq.weight")];
                let start = matrix.len();
                matrix.resize(start + quarter.bytes as usize, 0);
                open.read_exact_at(&mut matrix[start..], data + quarter.at).map_err(|e| wrong(&e))?;
            }
        }
        self.plan.fixed.extend(by_rows.layers.iter().zip(whole).map(|((_, heads), matrix)| (heads.queries, matrix)));
        by_rows.bound = true;
        Ok(())
    }

    /// All of a long pass's attention, of the layer that is number `layer` among those with one. `input`: the rows that the card keeps, before their norm, and `sizes` their squares.
    pub(crate) fn attend_rows(&self, layer: usize, cut: Cut, input: Spot, sizes: Spot) -> Step {
        let (name, heads) = &self.by_rows.as_ref().expect("cards with whole matrices").layers[layer];
        let index = format!("{name}indexer.");
        let cache = |card: usize| Some(Spot { on: self.peer(card).on, ..self.cache[layer] });
        NanoPass {
            rank: self.rank.index() as i32,
            cards: 4,
            stride: self.stride,
            box0: Some(self.peer(0)),
            box1: Some(self.peer(1)),
            box2: Some(self.peer(2)),
            box3: Some(self.peer(3)),
            rows: cut.rows,
            first: cut.first,
            own: cut.own,
            pages: self.columns as i32,
            slots: (self.pages * PAGE) as i32,
            chats: self.slots.len() as i32,
            where_at: self.positions,
            places: self.places,
            table: self.table,
            input,
            sizes,
            queries: heads.queries,
            keys: self.packed(name, "wk.weight", "wv.weight"),
            index: self.packed(&index, "wk.weight", "weights_proj.weight"),
            asks: heads.asks,
            turns: heads.turns,
            kw: self.weights[&format!("{index}k_norm.weight")],
            kb: self.weights[&format!("{index}k_norm.bias")],
            cache0: cache(0),
            cache1: cache(1),
            cache2: cache(2),
            cache3: cache(3),
            q: self.projected,
            iq: self.iq,
            known: self.raw,
            picked: self.picked,
            lists: self.scores,
            sheet: self.mid,
            output: self.mixed,
        }
        .into()
    }

    /// The norm in front of the index's queries goes into their matrix.
    pub(crate) fn fold_asks(&self) -> Vec<Step> {
        let weight = |name: &str, part: &str| self.weights[&format!("{name}indexer.{part}")];
        let layers = self.by_rows.iter().flat_map(|b| &b.layers);
        layers
            .map(|(name, heads)| {
                NanoPassAsks {
                    matrix: weight(name, "wq_b.weight"),
                    weight: weight(name, "q_input_norm.weight"),
                    bias: weight(name, "q_input_norm.bias"),
                    asks: heads.asks,
                    turns: heads.turns,
                }
                .into()
            })
            .collect()
    }
}
