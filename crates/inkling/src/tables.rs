// SPDX-License-Identifier: Apache-2.0
//! V-12 7cc56eb3, engine/kernels.py and round/board.py. The last mix on
//! one stage needs five small arrays belonging to the next. Bring them in
//! when binding the packs. No transfer of learned weights during a round.
use crate::{Stage, global};
use doors::{attention::InkTable, links::InkMix};
use model::{Launch, Lay, On, Spot};
use pack::{
    Head, Layout, Pack, Rank,
    inkling::{FAMILY, TP},
};
use std::path::Path;

const H: usize = 4608;

#[derive(Debug, Clone, Copy)]
pub struct LayerTables {
    pub attention: Spot,
    pub experts: Spot,
    pub next: Spot,
}

#[derive(Debug)]
struct Input {
    name: String,
    shape: Vec<usize>,
    to: Spot,
}

#[derive(Debug)]
enum Exit {
    Board {
        rank: Rank,
        fingerprint: String,
        fields: Box<[Input; 5]>,
        after: Spot,
    },
    Head,
}

#[derive(Debug)]
pub struct Tables {
    stage: Stage,
    layers: Vec<LayerTables>,
    exit: Exit,
    load: Vec<Launch>,
}

fn field(head: &Head, name: &str, shape: &[usize]) -> Result<(u64, u64), String> {
    let w = head.weight(name).map_err(|e| e.to_string())?;
    if w.layout != Layout::Fp32
        || w.shape != shape
        || w.bytes != 4 * shape.iter().product::<usize>()
        || w.offset
            .checked_add(w.bytes)
            .is_none_or(|end| end > head.data_bytes)
    {
        return Err(format!(
            "rank {} needs {name} in FP32 {shape:?}",
            head.rank.index()
        ));
    }
    Ok((w.offset as u64, w.bytes as u64))
}

fn mix(
    memory: &mut Lay,
    load: &mut Vec<Launch>,
    asks: i32,
    taps: Spot,
    query: Spot,
    gain: Spot,
) -> Result<Spot, String> {
    let table = memory.fit(InkMix::table_bytes(asks));
    let door = InkMix {
        asks,
        taps,
        query,
        gain,
        table,
    };
    door.check()?;
    load.push(door.into());
    Ok(table)
}

impl Tables {
    pub fn place(head: &Head, weights: Spot, memory: &mut Lay) -> Result<Self, String> {
        if head.family != FAMILY
            || weights.on != On::Here
            || weights.bytes != head.data_bytes as u64
            || weights
                .at
                .checked_add(weights.bytes)
                .is_none_or(|end| end > memory.used())
        {
            return Err("expected local Inkling weights before the layer tables".into());
        }
        let (stage, _) = Stage::split(head.rank)?;
        let mut layers = Vec::new();
        let mut load = Vec::new();
        let mut exit = Exit::Head;
        let local = |name: &str, shape: &[usize]| {
            field(head, name, shape).map(|(at, bytes)| weights.part(at, bytes))
        };
        for l in stage.layers() {
            let now = |key: &str, shape: &[usize]| local(&format!("layers.{l}.{key}"), shape);
            let attention = memory.fit(InkTable::table_bytes());
            let table = InkTable {
                q_scale: now("q_scale", &[12, 128])?,
                r_scale: now("r_scale", &[12, 16])?,
                rel_proj: now("rel_proj", &[16, 1024])?,
                k_taps: now("k_taps", &[4, 256])?,
                v_taps: now("v_taps", &[4, 256])?,
                table: attention,
            };
            table.check()?;
            load.push(table.into());
            let experts = mix(
                memory,
                &mut load,
                1,
                now("attn_taps", &[4, H])?,
                now("mlp_query", &[H])?,
                now("mlp_norm", &[H])?,
            )?;
            let taps = now("mlp_taps", &[4, H])?;
            let n = l + 1;
            let asks = if global(n) { 3 } else { 1 };
            let shape = [asks as usize, H];
            let next = if stage.layers().contains(&n) {
                mix(
                    memory,
                    &mut load,
                    asks,
                    taps,
                    local(&format!("layers.{n}.attn_query"), &shape)?,
                    local(&format!("layers.{n}.attn_norm"), &shape)?,
                )?
            } else if stage == Stage::Last {
                mix(
                    memory,
                    &mut load,
                    1,
                    taps,
                    local("head.output_query", &[H])?,
                    local("head.norm", &[H])?,
                )?
            } else {
                let fields = Box::new(
                    [
                        ("attn_query", shape.to_vec()),
                        ("attn_norm", shape.to_vec()),
                        ("attn_taps", vec![4, H]),
                        ("mlp_query", vec![H]),
                        ("mlp_norm", vec![H]),
                    ]
                    .map(|(key, shape)| Input {
                        name: format!("layers.{n}.{key}"),
                        to: memory.take(4 * shape.iter().product::<usize>() as u64),
                        shape,
                    }),
                );
                let next = mix(memory, &mut load, asks, taps, fields[0].to, fields[1].to)?;
                let after = mix(
                    memory,
                    &mut load,
                    1,
                    fields[2].to,
                    fields[3].to,
                    fields[4].to,
                )?;
                exit = Exit::Board {
                    rank: Rank::new(head.rank.index() + TP, head.rank.count())
                        .map_err(|e| e.to_string())?,
                    fingerprint: head.fingerprint.clone(),
                    fields,
                    after,
                };
                next
            };
            layers.push(LayerTables {
                attention,
                experts,
                next,
            });
        }
        Ok(Self {
            stage,
            layers,
            exit,
            load,
        })
    }

    /// Append these bytes to Plan.fixed before loading the local card.
    pub fn bind(&self, folder: &Path) -> Result<Vec<(Spot, Vec<u8>)>, String> {
        let Exit::Board {
            rank,
            fingerprint,
            fields,
            ..
        } = &self.exit
        else {
            return Ok(Vec::new());
        };
        let path = folder.join(format!("rank{}.hpk", rank.index()));
        let source = Pack::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let head = source.head();
        if head.family != FAMILY || head.rank != *rank || head.fingerprint != *fingerprint {
            return Err(format!(
                "{} is from the wrong rank or checkpoint",
                path.display()
            ));
        }
        fields
            .iter()
            .map(|f| {
                field(head, &f.name, &f.shape)?;
                let data = source
                    .weight(&f.name)
                    .map_err(|e| format!("{} {}: {e}", path.display(), f.name))?;
                Ok((f.to, data))
            })
            .collect()
    }

    pub fn load(&self) -> Vec<Launch> {
        self.load.clone()
    }

    pub fn layer(&self, layer: usize) -> Result<LayerTables, String> {
        let range = self.stage.layers();
        if !range.contains(&layer) {
            return Err(format!("layer {layer} outside {range:?}"));
        }
        Ok(self.layers[layer - range.start])
    }

    /// An exit before another stage also computes the first expert scores there.
    pub fn outgoing(&self) -> Option<Spot> {
        match self.exit {
            Exit::Head => None,
            Exit::Board { after, .. } => Some(after),
        }
    }
}
