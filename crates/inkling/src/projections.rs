// SPDX-License-Identifier: Apache-2.0
//! The reader multiplies in halves. The writer takes the packed bytes directly.
//! V-12 7cc56eb3 keeps both forms on the middle stage and only one FP16
//! scratch matrix on the outer stages. One prompt stream owns that scratch.
use crate::{Stage, global};
use doors::multiply::{InkOpenGlobal, InkOpenLocal, InkOpenOut, InkWide};
use model::{Launch, Lay, On, Spot};
use pack::{Head, Layout, inkling::FAMILY};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Product {
    Wide,
    Out,
}

impl Product {
    fn bytes(self, layer: usize) -> (u64, u64) {
        let (packed, opened) = match self {
            Self::Wide if global(layer) => {
                (InkOpenGlobal::matrix_bytes(), InkOpenGlobal::opened_bytes())
            }
            Self::Wide => (InkOpenLocal::matrix_bytes(), InkOpenLocal::opened_bytes()),
            Self::Out => (InkOpenOut::matrix_bytes(), InkOpenOut::opened_bytes()),
        };
        (packed.unwrap(), opened.unwrap())
    }
}

#[derive(Clone, Copy, Debug)]
struct Matrix {
    packed: Spot,
    opened: Spot,
}

impl Matrix {
    fn open(self, layer: usize, side: Product, head: Option<Spot>) -> Launch {
        let Self {
            packed: matrix,
            opened,
        } = self;
        match side {
            Product::Wide if global(layer) => InkOpenGlobal {
                head,
                matrix,
                opened,
            }
            .into(),
            Product::Wide => InkOpenLocal {
                head,
                matrix,
                opened,
            }
            .into(),
            Product::Out => InkOpenOut {
                head,
                matrix,
                opened,
            }
            .into(),
        }
    }
}

#[derive(Debug)]
pub struct Projections {
    stage: Stage,
    pairs: Vec<[Matrix; 2]>,
}

impl Projections {
    pub fn from_pack(head: &Head, weights: Spot, memory: &mut Lay) -> Result<Self, String> {
        if head.family != FAMILY
            || weights.bytes != head.data_bytes as u64
            || weights.on != On::Here
        {
            return Err("expected the local Inkling weight block".into());
        }
        let (stage, _) = Stage::split(head.rank)?;
        let mut pairs = Vec::new();
        for layer in stage.layers() {
            let field = |name: &str| -> Result<Spot, String> {
                let w = head
                    .weight(&format!("layers.{layer}.{name}"))
                    .map_err(|e| e.to_string())?;
                if w.layout != Layout::Native
                    || w.shape != [w.bytes]
                    || w.offset
                        .checked_add(w.bytes)
                        .is_none_or(|n| n > head.data_bytes)
                {
                    return Err(format!("wrong packed matrix {}", w.name));
                }
                Ok(weights.part(w.offset as u64, w.bytes as u64))
            };
            pairs.push([field("wide.8")?, field("out.9")?]);
        }
        Self::place(stage, &pairs, memory)
    }

    /// One pair of calibrated byte ranges per layer in stage order, wide then out.
    pub fn place(stage: Stage, pairs: &[[Spot; 2]], memory: &mut Lay) -> Result<Self, String> {
        if stage.layers().len() != pairs.len() {
            return Err(format!("wrong number of projection pairs for {stage:?}"));
        }
        for (layer, pair) in stage.layers().zip(pairs) {
            for side in [Product::Wide, Product::Out] {
                let matrix = pair[side as usize];
                if matrix.on != On::Here
                    || matrix.bytes != side.bytes(layer).0
                    || !matrix.at.is_multiple_of(16)
                    || matrix.end() > memory.used()
                {
                    return Err(format!(
                        "layer {layer}: wrong {side:?} projection {matrix:?}"
                    ));
                }
            }
        }
        let shared = (stage != Stage::Middle).then(|| memory.fit(InkOpenGlobal::opened_bytes()));
        let pairs = stage
            .layers()
            .zip(pairs)
            .map(|(layer, pair)| {
                [Product::Wide, Product::Out].map(|side| {
                    let bytes = side.bytes(layer).1;
                    let opened = match shared {
                        Some(room) => room.part(0, bytes),
                        None => memory.take(bytes),
                    };
                    Matrix {
                        packed: pair[side as usize],
                        opened,
                    }
                })
            })
            .collect();
        Ok(Self { stage, pairs })
    }

    fn get(&self, layer: usize, side: Product) -> Result<Matrix, String> {
        let layers = self.stage.layers();
        if !layers.contains(&layer) {
            return Err(format!("layer {layer} outside {layers:?}"));
        }
        Ok(self.pairs[layer - layers.start][side as usize])
    }

    pub fn packed(&self, layer: usize, side: Product) -> Result<Spot, String> {
        Ok(self.get(layer, side)?.packed)
    }

    /// Once, after loading the HPK.
    pub fn load(&self) -> Vec<Launch> {
        if self.stage != Stage::Middle {
            return Vec::new();
        }
        self.stage
            .layers()
            .zip(&self.pairs)
            .flat_map(|(layer, pair)| {
                [Product::Wide, Product::Out]
                    .map(|side| pair[side as usize].open(layer, side, None))
            })
            .collect()
    }

    /// Submit the optional open immediately before the prompt product.
    pub fn read(
        &self,
        layer: usize,
        side: Product,
        head: Spot,
    ) -> Result<(Option<Launch>, Spot), String> {
        let matrix = self.get(layer, side)?;
        let open = (self.stage != Stage::Middle).then(|| matrix.open(layer, side, Some(head)));
        Ok((open, matrix.opened))
    }

    /// The lone projection before the middle stage's first global attention.
    pub fn first_wide(
        &self,
        head: Spot,
        [xq, xk, xv]: [Spot; 3],
        wide: Spot,
    ) -> Result<InkWide, String> {
        let matrix = self.packed(17, Product::Wide)?;
        let door = InkWide {
            head,
            matrix,
            xq,
            xk,
            xv,
            wide,
        };
        door.check()?;
        Ok(door)
    }
}
