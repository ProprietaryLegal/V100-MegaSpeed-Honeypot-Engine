// SPDX-License-Identifier: Apache-2.0
//! Version 1. Offsets are always relative to the first byte copied to the card.
use crate::bases::WIDE;
use crate::{dimensions, elements, integer, invalid, leaf, wrong};
use json::{At, Value, object};
use std::collections::BTreeMap;
use std::io::Result;

pub const BLOCK: usize = 4 << 20;
pub const STEP: usize = 2 << 20;
pub const ALIGN: usize = 256;
pub(crate) const MAGIC: &[u8; 8] = b"HONEYPK\0";
pub(crate) const VERSION: u32 = 1;
pub(crate) const PREFIX: usize = 24;
const MAX_HEAD: usize = 64 << 20;

pub(crate) fn head_bytes(json_bytes: usize) -> Result<usize> {
    if json_bytes == 0 || json_bytes > MAX_HEAD - PREFIX {
        return Err(invalid(format!("invalid head length {json_bytes}")));
    }
    Ok((json_bytes + PREFIX).next_multiple_of(STEP))
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Rank {
    index: usize,
    count: usize,
}

impl Rank {
    pub fn new(index: usize, count: usize) -> Result<Self> {
        if index >= count {
            return Err(invalid(format!("rank {index} outside {count} cards")));
        }
        Ok(Self { index, count })
    }
    pub fn index(self) -> usize {
        self.index
    }
    pub fn count(self) -> usize {
        self.count
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Layout {
    Native,
    Fp12 { by: u16, parts: usize },
    Qpn8Strips,
    Fp16,
    Fp32,
    Mxfp4Rows,
    Mxfp4Scales,
    Qpn2 { global_scale: f32 },
    Qpn2Scales,
    /// A byte a row from which, with the codes, the scales can be told: those of all matrices of a fused group.
    Qpn2Bases,
    Nvfp4Rows { global_scale: f32 },
    Nvfp4RowsScales,
}

impl Layout {
    pub fn global_scale(self) -> Option<f32> {
        match self {
            Self::Qpn2 { global_scale } | Self::Nvfp4Rows { global_scale } => Some(global_scale),
            _ => None,
        }
    }

    /// Of NVFP4: whose scale i belongs to the eight bytes of codes from 8 i on, in rows and in panels alike.
    pub(crate) fn is_group_scales(self) -> bool {
        matches!(self, Self::Qpn2Scales | Self::Nvfp4RowsScales)
    }

    fn label(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Fp12 { .. } => "fp12",
            Self::Qpn8Strips => "qpn8_strips",
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
            Self::Mxfp4Rows => "mxfp4_rows",
            Self::Mxfp4Scales => "mxfp4_scales",
            Self::Qpn2 { .. } => "qpn2",
            Self::Qpn2Scales => "qpn2_scales",
            Self::Qpn2Bases => "qpn2_bases",
            Self::Nvfp4Rows { .. } => "nvfp4_rows",
            Self::Nvfp4RowsScales => "nvfp4_rows_scales",
        }
    }

    pub(crate) fn bytes(self, shape: &[usize]) -> Result<usize> {
        let count = elements(shape)?;
        if count == 0 || shape.is_empty() {
            return Err(invalid("empty weight"));
        }
        if let Some(scale) = self.global_scale()
            && (!scale.is_finite() || scale <= 0.0)
        {
            return Err(invalid(format!("invalid global scale {scale}")));
        }
        match (self, shape) {
            (Self::Native, [_]) => Ok(count),
            // Every pack must also run short rounds. Their shared scale array
            // holds 78 groups of 128 inputs per strip (multiply/strips.cuh).
            (Self::Qpn8Strips, [_, k]) if *k > 9984 =>
                Err(invalid(format!("W8 width {k} exceeds 9984 per card, use two or four cards for Muse down projections"))),
            (Self::Qpn8Strips, [n, k]) if n % 8 == 0 && k % 128 == 0 && (k % 512 == 0 || k % 384 == 0) =>
                (count / 64).checked_mul(65).ok_or_else(|| invalid("W8 size overflows")),
            (Self::Fp12 { parts, .. }, _) if !matches!(parts, 4 | 8 | 12 | 16) =>
                Err(invalid(format!("fp12 has {parts} parts, expected 4, 8, 12 or 16"))),
            (Self::Fp12 { by, parts }, [n, k]) if by <= 18 && n % 8 == 0
                && k % parts == 0 && (k / parts).is_multiple_of(32) =>
                (count / 2).checked_mul(3).ok_or_else(|| invalid("FP12 size overflows")),
            (Self::Fp16, _) => count.checked_mul(2).ok_or_else(|| invalid("FP16 size overflows")),
            (Self::Fp32, _) => count.checked_mul(4).ok_or_else(|| invalid("FP32 size overflows")),
            (Self::Mxfp4Rows, [_, k]) if k % 32 == 0 => Ok(count / 2),
            (Self::Mxfp4Scales, [_, _]) => Ok(count),
            (Self::Qpn2 { .. }, [n, k]) if n % 32 == 0 && k % 16 == 0 => Ok(count / 2),
            (Self::Qpn2Scales, [n, _]) if n % 32 == 0 => Ok(count),
            (Self::Qpn2Bases, [n]) if n % 32 == 0 => Ok(count),
            (Self::Nvfp4Rows { .. }, [_, k]) if k % 16 == 0 => Ok(count / 2),
            (Self::Nvfp4RowsScales, [_, _]) => Ok(count),
            _ => Err(invalid(format!("invalid {} shape {shape:?}", self.label()))),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Weight {
    pub name: String,
    pub layout: Layout,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub bytes: usize,
}

fn field<'a>(at: &At<'a>, key: &str) -> Result<At<'a>> {
    at.field(key).map_err(wrong)
}
fn text<'a>(at: &At<'a>, key: &str) -> Result<&'a str> {
    field(at, key)?.text().map_err(wrong)
}

impl Weight {
    fn parse(at: At<'_>) -> Result<Self> {
        let scale = || -> Result<f32> { Ok(field(&at, "global_scale")?.real().map_err(wrong)? as f32) };
        let layout = match text(&at, "layout")? {
            "native" => Layout::Native,
            "qpn8_strips" => Layout::Qpn8Strips,
            "fp12" => Layout::Fp12 {
                by: u16::try_from(integer(field(&at, "by")?)?).map_err(wrong)?,
                parts: integer(field(&at, "parts")?)?,
            },
            "fp16" => Layout::Fp16,
            "fp32" => Layout::Fp32,
            "mxfp4_rows" => Layout::Mxfp4Rows,
            "mxfp4_scales" => Layout::Mxfp4Scales,
            "qpn2" => Layout::Qpn2 { global_scale: scale()? },
            "qpn2_scales" => Layout::Qpn2Scales,
            "qpn2_bases" => Layout::Qpn2Bases,
            "nvfp4_rows" => Layout::Nvfp4Rows { global_scale: scale()? },
            "nvfp4_rows_scales" => Layout::Nvfp4RowsScales,
            other => return Err(invalid(format!("unknown layout {other}"))),
        };
        let fields = if matches!(layout, Layout::Fp12 { .. }) { 7 } else { 5 + usize::from(layout.global_scale().is_some()) };
        if at.object().map_err(wrong)?.len() != fields {
            return Err(invalid(format!("unexpected fields in {}", at.way)));
        }
        Ok(Self {
            name: text(&at, "name")?.to_owned(),
            layout,
            shape: dimensions(field(&at, "shape")?)?,
            offset: integer(field(&at, "offset")?)?,
            bytes: integer(field(&at, "bytes")?)?,
        })
    }

    fn json(&self) -> Value {
        let order = match self.layout {
            Layout::Fp12 { by, parts } => Some((usize::from(by), parts)),
            _ => None,
        };
        object! {
            "name" => self.name.clone(), "layout" => self.layout.label(), "shape" => self.shape.clone(),
            "offset" => self.offset, "bytes" => self.bytes,
            "global_scale" => json::Perhaps(self.layout.global_scale().map(f64::from)),
            "by" => json::Perhaps(order.map(|o| o.0)), "parts" => json::Perhaps(order.map(|o| o.1)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Head {
    pub family: String,
    pub sizes: json::Object,
    pub rank: Rank,
    pub drafter: Option<json::Object>,
    pub pictures: bool,
    pub tokenizer: String,
    pub chat_form: String,
    pub fingerprint: String,
    pub tensors: Vec<Weight>,
    pub data_bytes: usize,
    pub crc32c: Vec<u32>,
}

impl Head {
    pub fn weight(&self, name: &str) -> Result<&Weight> {
        self.tensors.iter().find(|t| t.name == name).ok_or_else(|| invalid(format!("pack lacks {name}")))
    }

    /// The fused group that a matrix in panels belongs to, and its place in it. The codes of a group lie behind each other; its scales part it from the next one.
    pub(crate) fn fused(&self, name: &str) -> Option<(&[Weight], usize)> {
        let codes = |t: &Weight| matches!(t.layout, Layout::Qpn2 { .. });
        let place = self.tensors.iter().position(|t| t.name == name && codes(t))?;
        let first = self.tensors[..place].iter().rposition(|t| !codes(t)).map_or(0, |other| other + 1);
        let end = self.tensors[place..].iter().position(|t| !codes(t)).map_or(self.tensors.len(), |more| place + more);
        Some((&self.tensors[first..end], place - first))
    }

    /// Where in the image the bases of a matrix lie, if it has any.
    pub fn bases(&self, name: &str) -> Option<std::ops::Range<usize>> {
        let (group, place) = self.fused(name)?;
        let all = self.weight(&format!("{}_bases", group[0].name)).ok()?;
        let first = all.offset + group[..place].iter().map(|matrix| matrix.shape[0]).sum::<usize>();
        Some(first..first + group[place].shape[0])
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.fingerprint.len() != 64 || !self.fingerprint.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(invalid("bad source fingerprint"));
        }
        if self.family.is_empty()
            || self.sizes.is_empty()
            || self.tensors.is_empty()
            || self.drafter.as_ref().is_some_and(json::Object::is_empty)
        {
            return Err(invalid("empty pack metadata"));
        }
        leaf(&self.tokenizer)?;
        leaf(&self.chat_form)?;
        if !self.data_bytes.is_multiple_of(STEP) || self.crc32c.len() != self.data_bytes.div_ceil(BLOCK) {
            return Err(invalid("invalid block count or data alignment"));
        }
        let mut names = BTreeMap::new();
        let mut end = 0usize;
        for t in &self.tensors {
            if t.name.is_empty() || names.insert(t.name.as_str(), t).is_some() {
                return Err(invalid(format!("empty or duplicate weight name {:?}", t.name)));
            }
            if end.checked_next_multiple_of(ALIGN) != Some(t.offset) || t.bytes != t.layout.bytes(&t.shape)? {
                return Err(invalid(format!("invalid offset or size for {}", t.name)));
            }
            end = t.offset.checked_add(t.bytes).ok_or_else(|| invalid("weight extent overflows"))?;
        }
        if end.checked_next_multiple_of(STEP) != Some(self.data_bytes) {
            return Err(invalid("weights do not fill data area"));
        }
        for t in &self.tensors {
            match t.layout {
                Layout::Qpn8Strips | Layout::Fp12 { .. } | Layout::Fp16 | Layout::Fp32 | Layout::Native => (),
                Layout::Mxfp4Rows => {
                    if !names.get(format!("{}_scale", t.name).as_str()).is_some_and(|s|
                        s.layout == Layout::Mxfp4Scales && s.shape == [t.shape[0], t.shape[1] / 32]) {
                        return Err(invalid(format!("wrong MXFP4 scales for {}", t.name)));
                    }
                }
                Layout::Mxfp4Scales => {
                    if !t.name.strip_suffix("_scale").and_then(|k| names.get(k))
                        .is_some_and(|w| w.layout == Layout::Mxfp4Rows) {
                        return Err(invalid(format!("orphan MXFP4 scales {}", t.name)));
                    }
                }
                Layout::Qpn2 { .. } | Layout::Nvfp4Rows { .. } => {
                    let scales = names
                        .get(format!("{}_scale", t.name).as_str())
                        .ok_or_else(|| invalid(format!("missing scales for {}", t.name)))?;
                    let expected = if matches!(t.layout, Layout::Qpn2 { .. }) {
                        Layout::Qpn2Scales
                    } else {
                        Layout::Nvfp4RowsScales
                    };
                    if scales.layout != expected || scales.shape != [t.shape[0], t.shape[1] / 16] {
                        return Err(invalid(format!("wrong scales for {}", t.name)));
                    }
                }
                Layout::Qpn2Bases => {
                    let fits = |all: &[Weight]| all.iter().all(|m| m.shape[1].is_multiple_of(WIDE)) && all.iter().map(|m| m.shape[0]).sum::<usize>() == t.shape[0];
                    if !t.name.strip_suffix("_bases").and_then(|first| self.fused(first)).is_some_and(|(all, place)| place == 0 && fits(all)) {
                        return Err(invalid(format!("{} are not the bases of a fused group", t.name)));
                    }
                }
                Layout::Qpn2Scales | Layout::Nvfp4RowsScales => {
                    if !t
                        .name
                        .strip_suffix("_scale")
                        .and_then(|key| names.get(key))
                        .is_some_and(|w| w.layout.global_scale().is_some())
                    {
                        return Err(invalid(format!("orphan scales {}", t.name)));
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn parse(raw: &[u8]) -> Result<Self> {
        let root = json::parse(raw).map_err(wrong)?;
        let h = root.at("head");
        let draft = field(&h, "drafter")?;
        let head = Self {
            family: text(&h, "family")?.to_owned(),
            sizes: field(&h, "sizes")?.object().map_err(wrong)?.clone(),
            rank: Rank::new(integer(field(&h, "rank")?)?, integer(field(&h, "cards")?)?)?,
            drafter: match draft.value {
                Value::Null => None,
                _ => Some(draft.object().map_err(wrong)?.clone()),
            },
            pictures: field(&h, "pictures")?.yes().map_err(wrong)?,
            tokenizer: text(&h, "tokenizer")?.to_owned(),
            chat_form: text(&h, "chat_form")?.to_owned(),
            fingerprint: text(&h, "fingerprint")?.to_owned(),
            tensors: field(&h, "tensors")?
                .list()
                .map_err(wrong)?
                .into_iter()
                .map(Weight::parse)
                .collect::<Result<_>>()?,
            data_bytes: integer(field(&h, "data_bytes")?)?,
            crc32c: field(&h, "crc32c")?
                .list()
                .map_err(wrong)?
                .into_iter()
                .map(|n| u32::try_from(integer(n)?).map_err(wrong))
                .collect::<Result<_>>()?,
        };
        head.validate()?;
        Ok(head)
    }

    pub fn json(&self) -> Value {
        object! {
            "family" => self.family.clone(),
            "sizes" => self.sizes.clone(),
            "cards" => self.rank.count,
            "rank" => self.rank.index,
            "drafter" => self.drafter.clone().map(Value::Object).unwrap_or(Value::Null),
            "pictures" => self.pictures,
            "tokenizer" => self.tokenizer.clone(),
            "chat_form" => self.chat_form.clone(),
            "fingerprint" => self.fingerprint.clone(),
            "data_bytes" => self.data_bytes,
            "tensors" => self.tensors.iter().map(Weight::json).collect::<Vec<_>>(),
            "crc32c" => self.crc32c.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_strips_fit_the_round_kernel() {
        // A full down projection has 19,968 inputs. Its W8 scales fit after a two- or four-way split.
        let down = |width| Layout::Qpn8Strips.bytes(&[6656, width]);
        for width in [9984, 4992] {
            assert_eq!(down(width).unwrap(), 6656 * width / 64 * 65);
        }
        assert!(down(19968).is_err());
    }

    #[test]
    fn fp12_parts_fit_the_multiply_door() {
        // The four-card O projection divides evenly into 32 parts, but the door accepts at most 16.
        let size = |parts| Layout::Fp12 { by: 0, parts }.bytes(&[6656, 1024]);
        assert_eq!(size(16).unwrap(), 6656 * 1024 * 3 / 2);
        assert!(size(32).is_err());
    }

    #[test]
    fn fp12_head_keeps_exponent_and_order() {
        let raw = br#"{"name":"q.weight","shape":[8,128],"layout":"fp12","by":4,"parts":4,"offset":0,"bytes":1536}"#;
        let value = json::parse(raw).unwrap();
        let weight = Weight::parse(value.at("q")).unwrap();
        assert_eq!(weight.json().at("q").field("by").unwrap().whole::<usize>().unwrap(), 4);
        assert_eq!(weight.json().at("q").field("parts").unwrap().whole::<usize>().unwrap(), 4);
        assert_eq!(weight.layout.bytes(&[8, 128]).unwrap(), 1536);
        for shape in [[7, 128], [8, 96], [8, 160]] {
            assert!(weight.layout.bytes(&shape).is_err());
        }
    }
}
