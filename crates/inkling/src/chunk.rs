// SPDX-License-Identifier: Apache-2.0
//! PLI Labs V-12 7cc56eb3, chunk/plan.py. Record prompt work and both copy
//! queues. Signals used across chunks keep their names when the size changes.
use super::{Stage, global};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    rows: usize,
    layers_per_graph: usize,
}

impl TryFrom<usize> for Chunk {
    type Error = String;

    fn try_from(rows: usize) -> Result<Self, String> {
        let layers_per_graph = match rows {
            64 => 48,
            256 => 9,
            512 => 6,
            1024 => 4,
            2048 => 2,
            4096 => 1,
            _ => return Err(format!("no Inkling recording for {rows} prompt rows")),
        };
        Ok(Self { rows, layers_per_graph })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Parcel {
    State { blocks: Range<usize>, features: Range<usize> },
    Ahead,
    Partial,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyPart {
    pub number: usize,
    pub behind: usize,
    pub data: Parcel,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    Layers(Range<usize>),
    Receive(CopyPart),
    Send(CopyPart),
    /// On the prompt's last chunk only.
    Last,
}

impl Action {
    pub fn queue(&self) -> usize {
        match self {
            Self::Layers(_) | Self::Last => 0,
            Self::Receive(_) => 1,
            Self::Send(_) => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Age {
    Current,
    Previous,
    TwoBack,
}

impl Age {
    pub fn back(self) -> usize {
        self as usize
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Wait {
    pub signal: usize,
    pub age: Age,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Piece {
    pub stage: Stage,
    pub action: Action,
    pub signal: Option<usize>,
    pub waits: Vec<Wait>,
}

struct Border {
    first: usize,
    parcels: Vec<CopyPart>,
    whole: usize,
}

impl Border {
    fn new(stage: Stage, first: usize) -> Self {
        let mut parcels = Vec::new();
        let mut blocks = 0;
        let mut features = 0;
        // The first parcel also carries the incoming blocks and taps.
        for behind in stage.layers().filter(|&i| global(i)) {
            let end = (behind + 1) / 6;
            parcels.push(CopyPart {
                number: parcels.len(),
                behind,
                data: Parcel::State {
                    blocks: blocks..end + 1,
                    features: features..end,
                },
            });
            blocks = end + 1;
            features = end;
        }
        let whole = parcels.last().unwrap().behind + 1;
        for data in [Parcel::Ahead, Parcel::Partial] {
            parcels.push(CopyPart {
                number: parcels.len(),
                behind: stage.layers().end - 1,
                data,
            });
        }
        Self { first, parcels, whole }
    }

    fn landed(&self) -> usize {
        self.first + self.parcels.len()
    }

    fn receive(&self, pieces: &mut Vec<Piece>, stage: Stage) {
        for p in &self.parcels {
            let mut waits = vec![Wait {
                signal: self.first + p.number,
                age: Age::Current,
            }];
            if p.number == 0 {
                // Graph zero consumed the previous chunk's landing buffers.
                waits.push(Wait {
                    signal: stage.layers().start,
                    age: Age::Previous,
                });
            }
            pieces.push(Piece {
                stage,
                action: Action::Receive(p.clone()),
                signal: (p.data == Parcel::Partial).then(|| self.landed()),
                waits,
            });
        }
    }

    fn send(&self, pieces: &mut Vec<Piece>, stage: Stage, graphs: &[Range<usize>]) {
        for p in &self.parcels {
            let mut waits = Vec::new();
            if p.data != Parcel::Partial {
                let graph = graphs.partition_point(|g| g.end <= p.behind);
                waits.push(Wait {
                    signal: stage.layers().start + graph,
                    age: Age::Current,
                });
            }
            if p.number == 0 {
                // Two places in the host ring. Wait before reusing this one.
                waits.push(Wait {
                    signal: self.landed(),
                    age: Age::TwoBack,
                });
            }
            pieces.push(Piece {
                stage,
                action: Action::Send(p.clone()),
                signal: Some(self.first + p.number),
                waits,
            });
        }
    }
}

impl Chunk {
    pub fn rows(self) -> usize {
        self.rows
    }

    /// Balance the graphs up to the last complete parcel. The remaining
    /// layers can run while the parcel crosses to the next stage.
    fn cut(self, stage: Stage, outgoing: Option<&Border>) -> Vec<Range<usize>> {
        let layers = stage.layers();
        let whole = outgoing.map_or(layers.end, |b| b.whole);
        let count = whole - layers.start;
        let many = count.div_ceil(self.layers_per_graph);
        let edge = |i: usize| layers.start + (count * i).div_ceil(many);
        let mut graphs: Vec<_> = (0..many).map(|i| edge(i)..edge(i + 1)).collect();
        for start in (whole..layers.end).step_by(self.layers_per_graph) {
            graphs.push(start..layers.end.min(start + self.layers_per_graph));
        }
        graphs
    }

    pub fn pieces(self) -> Vec<Piece> {
        let a = Border::new(Stage::First, 48);
        let b = Border::new(Stage::Middle, a.landed() + 1);
        let mut pieces = Vec::new();
        for (stage, incoming, outgoing) in [
            (Stage::First, None, Some(&a)),
            (Stage::Middle, Some(&a), Some(&b)),
            (Stage::Last, Some(&b), None),
        ] {
            if let Some(border) = incoming {
                border.receive(&mut pieces, stage);
            }
            let graphs = self.cut(stage, outgoing);
            for (i, layers) in graphs.iter().enumerate() {
                let mut waits = Vec::new();
                if let Some(border) = incoming
                    && i == 0
                {
                    waits.push(Wait {
                        signal: border.landed(),
                        age: Age::Current,
                    });
                }
                let last = i + 1 == graphs.len();
                if let Some(border) = outgoing
                    && (i == 0 || last)
                {
                    // Ahead is next to last on the copy queue. Only the
                    // final graph reuses the partial sum which follows it.
                    let signal = border.landed() - if last { 1 } else { 2 };
                    waits.push(Wait {
                        signal,
                        age: Age::Previous,
                    });
                }
                pieces.push(Piece {
                    stage,
                    action: Action::Layers(layers.clone()),
                    signal: Some(stage.layers().start + i),
                    waits,
                });
            }
            if let Some(border) = outgoing {
                border.send(&mut pieces, stage, &graphs);
            }
        }
        pieces.push(Piece {
            stage: Stage::Last,
            action: Action::Last,
            signal: None,
            waits: Vec::new(),
        });
        pieces
    }
}
