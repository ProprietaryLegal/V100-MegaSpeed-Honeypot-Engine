// SPDX-License-Identifier: Apache-2.0
//! Read the ordered planes once. A fused door must not span padding or a
//! neighbouring expert's data, even in an otherwise valid v1 pack.
use model::{Away, Lay, Spot};
use pack::{Head, Layout, Weight};
use crate::panels::{self, Product};

type Result<T> = std::result::Result<T, String>;

struct Cursor<'a> {
    all: Spot,
    away: &'a Away,
    data_bytes: usize,
    list: std::slice::Iter<'a, Weight>,
    end: usize,
}

impl<'a> Cursor<'a> {
    fn new(head: &'a Head, all: Spot, away: &'a Away) -> Result<Self> {
        let expected = (head.data_bytes as u64)
            .checked_sub(away.bytes())
            .ok_or("away exceeds pack data bytes")?;
        if all.bytes != expected {
            return Err(format!("weights spot has {} bytes, expected {expected}", all.bytes));
        }
        Ok(Self { all, away, data_bytes: head.data_bytes, list: head.tensors.iter(), end: 0 })
    }

    fn take(&mut self, name: &str, shape: &[usize], bytes: usize) -> Result<(Spot, Layout)> {
        let t = self.list.next().ok_or_else(|| format!("missing {name}"))?;
        if t.name != name
            || t.shape != shape
            || t.bytes != bytes
            || t.offset != self.end.next_multiple_of(pack::ALIGN)
            || t.offset.checked_add(bytes).is_none_or(|end| end > self.data_bytes)
        {
            return Err(format!("expected {name} {shape:?} ({bytes} bytes), got {t:?}"));
        }
        self.end = t.offset + bytes;
        let place = self.away.place(&(t.offset as u64..(t.offset + bytes) as u64));
        let spot = if place.is_empty() {
            Spot { on: doors::On::Here, at: 0, bytes: 0 }
        } else {
            if place.end - place.start != bytes as u64 {
                return Err(format!("{name} is partially away"));
            }
            self.all.part(place.start, bytes as u64)
        };
        Ok((spot, t.layout))
    }

    fn finish(&self) -> Result<()> {
        if self.list.len() != 0 || self.end.next_multiple_of(pack::STEP) != self.data_bytes {
            return Err("trailing weights or padding".into());
        }
        Ok(())
    }
}

pub struct Weights<'a> {
    pub fixed: Vec<(Spot, Vec<u8>)>,
    pub panels: Option<panels::Profile>,
    cursor: Cursor<'a>,
}

pub struct Mix {
    pub norm: Spot,
    pub down: Spot,
    pub up: Spot,
    pub read: Read,
}

pub enum Read {
    Rows(Option<Spot>),
    Packed { doors: panels::Doors, inject: bool },
}

#[derive(Clone, Copy)]
pub enum Projection {
    Rows(Spot),
    Packed { doors: panels::Doors, matrix: Spot, product: Product, prompt: Prompt },
}

#[derive(Clone, Copy)]
pub enum Prompt {
    Same,
    Half(Spot),
}

pub struct Plane {
    pub codes: Spot,
    pub scales: Spot,
    pub globals: Spot,
}

pub struct Experts {
    pub router: Spot,
    pub bypass: Spot,
    pub gate: Spot,
    pub up: Spot,
    pub down: Spot,
    pub w13: Plane,
    pub w2: Plane,
}

pub struct Lexical {
    pub key: Spot,
    pub value: Spot,
    pub nk: Spot,
    pub nq: Spot,
    pub nc: Spot,
    pub conv: Spot,
}

fn contiguous(spots: impl IntoIterator<Item = Spot>) -> Result<Spot> {
    let mut items = spots.into_iter();
    let mut all = items.next().ok_or("empty projection")?;
    for next in items {
        if next.at != all.end() {
            return Err("gap inside Qwen4 projection".into());
        }
        all.bytes += next.bytes;
    }
    Ok(all)
}

impl<'a> Weights<'a> {
    pub fn new(head: &'a Head, all: Spot, away: &'a Away) -> Result<Self> {
        Ok(Self { fixed: vec![], panels: panels::profile(head)?, cursor: Cursor::new(head, all, away)? })
    }

    pub fn finish(&self) -> Result<()> {
        self.cursor.finish()
    }

    pub fn half(&mut self, name: &str, shape: &[usize]) -> Result<Spot> {
        let (spot, layout) = self.cursor.take(name, shape, 2 * shape.iter().product::<usize>())?;
        if layout != Layout::Fp16 {
            return Err(format!("{name} must be FP16"));
        }
        Ok(spot)
    }

    pub fn native(&mut self, name: &str, bytes: usize) -> Result<Spot> {
        let (spot, layout) = self.cursor.take(name, &[bytes], bytes)?;
        if layout != Layout::Native {
            return Err(format!("{name} must be a native panel"));
        }
        Ok(spot)
    }

    pub fn eight(&mut self, key: &str, columns: usize, width: usize) -> Result<Spot> {
        self.native(&format!("{key}.qpn8"), columns * width * 65 / 64)
    }

    pub fn input(&mut self, base: &str, kind: pack::qwen4::Mixer) -> Result<Projection> {
        use pack::qwen4::Mixer;
        if let Some(panels::Profile { doors, prompts }) = self.panels {
            let columns = if kind == Mixer::Delta { 12288 } else { 9856 };
            let matrix = self.eight(&format!("{base}.in_proj"), columns, 2048)?;
            let prompt = match prompts {
                panels::Prompts::Panels => Prompt::Same,
                panels::Prompts::Half => Prompt::Half(self.half_input(base, kind)?),
            };
            let product = match kind {
                Mixer::Delta => Product::Delta {
                    ba: match prompt {
                        Prompt::Same => self.projection(base, &[("in_proj_b", 32), ("in_proj_a", 32)])?,
                        Prompt::Half(rows) => rows.part(12288 * 4096, 64 * 4096),
                    },
                },
                Mixer::Indexed => Product::Indexed,
            };
            return Ok(Projection::Packed { doors, matrix, product, prompt });
        }
        Ok(Projection::Rows(self.half_input(base, kind)?))
    }

    fn half_input(&mut self, base: &str, kind: pack::qwen4::Mixer) -> Result<Spot> {
        use pack::qwen4::Mixer;
        let parts = match kind {
            Mixer::Delta => [("in_proj_qkv", 8192), ("in_proj_z", 4096), ("in_proj_b", 32), ("in_proj_a", 32)],
            Mixer::Indexed => [("q_proj", 8192), ("k_proj", 512), ("v_proj", 512), ("indexer.index_qk_proj", 640)],
        };
        self.projection(base, &parts)
    }

    pub fn output(&mut self, key: &str) -> Result<Projection> {
        if let Some(panels::Profile { doors, prompts }) = self.panels {
            let matrix = self.eight(key, 2048, 4096)?;
            let prompt = match prompts {
                panels::Prompts::Panels => Prompt::Same,
                panels::Prompts::Half => Prompt::Half(self.half(&format!("{key}.weight"), &[2048, 4096])?),
            };
            return Ok(Projection::Packed { doors, matrix, product: Product::Dense, prompt });
        }
        Ok(Projection::Rows(self.half(&format!("{key}.weight"), &[2048, 4096])?))
    }

    fn projection(&mut self, base: &str, parts: &[(&str, usize)]) -> Result<Spot> {
        let rows = parts.iter().map(|(name, n)| self.half(&format!("{base}.{name}.weight"), &[*n, 2048]));
        contiguous(rows.collect::<Result<Vec<_>>>()?)
    }

    pub fn mix(&mut self, name: &str, inject: bool) -> Result<Mix> {
        let norm = self.half(&format!("{name}.hc_norm.weight"), &[8192])?;
        if let Some(panels::Profile { doors, .. }) = self.panels {
            return Ok(Mix {
                norm,
                down: self.native(&format!("{name}.down.m8"), (32 + usize::from(inject)) * 131072)?,
                up: self.native(&format!("{name}.up.m8"), 8192 * 256 * 2)?,
                read: Read::Packed { doors, inject },
            });
        }
        Ok(Mix {
            norm,
            down: self.half(&format!("{name}.input_mix_weight_down.weight"), &[256, 8192])?,
            up: self.half(&format!("{name}.input_mix_weight_up.weight"), &[8192, 256])?,
            read: Read::Rows(inject.then(|| self.half(&format!("{name}.block_inject_weight.weight"), &[4, 8192])).transpose()?),
        })
    }

    pub fn lexical(&mut self, name: &str) -> Result<Lexical> {
        Ok(Lexical {
            key: self.half(&format!("{name}.key_proj.weight"), &[8192, 2048])?,
            value: self.half(&format!("{name}.value_proj.weight"), &[2048, 2048])?,
            nk: self.half(&format!("{name}.norm_key.weight"), &[8192])?,
            nq: self.half(&format!("{name}.norm_query.weight"), &[8192])?,
            nc: self.half(&format!("{name}.norm_conv.weight"), &[8192])?,
            conv: self.half(&format!("{name}.conv1d.weight"), &[8192, 1, 4])?,
        })
    }

    pub fn experts(&mut self, lay: &mut Lay, name: &str, width: usize) -> Result<Experts> {
        Ok(Experts {
            router: self.half(&format!("{name}.gate.weight"), &[256, 2048])?,
            bypass: self.half(&format!("{name}.shared_expert_gate.weight"), &[1, 2048])?,
            gate: self.half(&format!("{name}.shared_expert.gate_proj.weight"), &[512, 2048])?,
            up: self.half(&format!("{name}.shared_expert.up_proj.weight"), &[512, 2048])?,
            down: self.half(&format!("{name}.shared_expert.down_proj.weight"), &[2048, 512])?,
            w13: self.plane(lay, name, &["gate", "up"], width, 2048)?,
            w2: self.plane(lay, name, &["down"], 2048, width)?,
        })
    }

    fn plane(&mut self, lay: &mut Lay, name: &str, parts: &[&str], n: usize, k: usize) -> Result<Plane> {
        let names = || (0..256).flat_map(|expert| parts.iter().map(move |p| format!("{name}.experts.{expert}.{p}_proj.weight")));
        let mut globals = Vec::with_capacity(256 * 4);
        let mut codes = Vec::new();
        for (i, key) in names().enumerate() {
            let (spot, layout) = self.cursor.take(&key, &[n, k], n * k / 2)?;
            let Layout::Qpn2 { global_scale } = layout else {
                return Err(format!("expected QPN2 {key}"));
            };
            let scale = global_scale.to_le_bytes();
            if !global_scale.is_finite() || global_scale <= 0.0 {
                return Err(format!("invalid scale {key}"));
            }
            if i % parts.len() == 0 {
                globals.extend_from_slice(&scale);
            } else if !globals.ends_with(&scale) {
                return Err(format!("gate/up scales disagree {key}"));
            }
            codes.push(spot);
        }
        let mut scales = Vec::new();
        for key in names() {
            let (spot, layout) = self.cursor.take(&format!("{key}_scale"), &[n, k / 16], n * k / 16)?;
            if layout != Layout::Qpn2Scales {
                return Err(format!("expected QPN2 scales {key}"));
            }
            scales.push(spot);
        }
        let here = lay.take(globals.len() as u64);
        self.fixed.push((here, globals));
        Ok(Plane { codes: contiguous(codes)?, scales: contiguous(scales)?, globals: here })
    }
}
