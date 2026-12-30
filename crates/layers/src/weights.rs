// SPDX-License-Identifier: Apache-2.0
//! Where a pack's weights lie on the card: its data part is the picture of that memory, so a place in the file is a place on the card.

use doors::Spot;
use pack::{Head, Layout, Weight};

/// A matrix in NVFP4, or `N` of them that one multiply takes together: their codes behind each other, and their scales.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix<const N: usize> {
    pub codes: Spot,
    pub scales: Spot,
    /// A byte a column from which, with the codes, its scales can be told (docs/formats.md, "Bases"). Not every quant has them.
    pub bases: Option<Spot>,
    /// The global scale of each.
    pub scale: [f32; N],
}

pub struct Weights<'a> {
    head: &'a Head,
    all: Spot,
}

impl<'a> Weights<'a> {
    /// `all`: where the pack's data part is laid.
    pub fn new(head: &'a Head, all: Spot) -> Self {
        assert_eq!(all.bytes, head.data_bytes as u64, "the place for the weights has another size than the pack's data");
        Weights { head, all }
    }

    /// Consume the pack in file order, checking all alignment gaps.
    pub fn cursor(&self) -> Cursor<'a> {
        Cursor { all: self.all, list: self.head.tensors.iter(), end: 0 }
    }

    fn spot(&self, weight: &Weight) -> Spot {
        self.all.part(weight.offset as u64, weight.bytes as u64)
    }

    /// The weight of this name, if it has this shape.
    fn weight(&self, name: &str, shape: &[i32]) -> Result<&'a Weight, String> {
        let weight = self.head.weight(name).map_err(|why| why.to_string())?;
        let same =
            weight.shape.len() == shape.len() && weight.shape.iter().zip(shape).all(|(has, wanted)| i32::try_from(*has) == Ok(*wanted));
        if same { Ok(weight) } else { Err(format!("{name} has the shape {:?}, {shape:?} is wanted", weight.shape)) }
    }

    /// A row of half numbers.
    pub fn vector(&self, name: &str, width: i32) -> Result<Spot, String> {
        let weight = self.weight(name, &[width])?;
        if weight.layout == Layout::Fp16 {
            Ok(self.spot(weight))
        } else {
            Err(format!("{name} is stored as {:?}, half numbers are wanted", weight.layout))
        }
    }

    /// Rows that are read one by one: a table of words.
    pub fn rows(&self, name: &str, rows: i32, width: i32) -> Result<Matrix<1>, String> {
        let codes = self.weight(name, &[rows, width])?;
        let Layout::Nvfp4Rows { global_scale } = codes.layout else {
            return Err(format!("{name} is stored as {:?}, NVFP4 row after row is wanted", codes.layout));
        };
        Ok(Matrix { codes: self.spot(codes), scales: self.spot(self.scales(name, rows, width)?), bases: None, scale: [global_scale] })
    }

    /// Matrices for the multiplies, in panels: name and columns of each. Several must lie behind each other without a gap.
    pub fn panels<const N: usize>(&self, matrices: [(&str, i32); N], width: i32) -> Result<Matrix<N>, String> {
        let (mut codes, mut scales, mut bases, mut scale): (Option<Spot>, Option<Spot>, Option<Spot>, _) = (None, None, None, [0.0; N]);
        let all = matrices.iter().all(|(name, _)| self.head.bases(name).is_some());
        for ((name, columns), scale) in matrices.into_iter().zip(&mut scale) {
            let weight = self.weight(name, &[columns, width])?;
            let Layout::Qpn2 { global_scale } = weight.layout else {
                return Err(format!("{name} is stored as {:?}, NVFP4 in panels is wanted", weight.layout));
            };
            *scale = global_scale;
            join(&mut codes, self.spot(weight), name)?;
            join(&mut scales, self.spot(self.scales(name, columns, width)?), name)?;
            if let Some(place) = self.head.bases(name).filter(|_| all) {
                join(&mut bases, self.all.part(place.start as u64, place.len() as u64), name)?;
            }
        }
        Ok(Matrix { codes: codes.expect("no matrix"), scales: scales.expect("no matrix"), bases, scale })
    }

    fn scales(&self, name: &str, rows: i32, width: i32) -> Result<&'a Weight, String> {
        self.weight(&format!("{name}_scale"), &[rows, width / 16])
    }
}

pub struct Cursor<'a> {
    all: Spot,
    list: std::slice::Iter<'a, Weight>,
    end: usize,
}

impl Cursor<'_> {
    pub fn take(&mut self, name: &str, shape: &[usize], bytes: usize) -> Result<(Spot, Layout), String> {
        let t = self.list.next().ok_or_else(|| format!("missing {name}"))?;
        if t.name != name
            || t.shape != shape
            || t.bytes != bytes
            || t.offset != self.end.next_multiple_of(pack::ALIGN)
            || t.offset.checked_add(bytes).is_none_or(|end| end as u64 > self.all.bytes)
        {
            return Err(format!("expected {name} {shape:?} ({bytes} bytes), got {t:?}"));
        }
        self.end = t.offset + bytes;
        Ok((self.all.part(t.offset as u64, bytes as u64), t.layout))
    }

    pub fn finish(&self) -> Result<(), String> {
        if self.list.len() != 0 || self.end.next_multiple_of(pack::STEP) as u64 != self.all.bytes {
            return Err("trailing weights or padding".into());
        }
        Ok(())
    }
}

fn join(all: &mut Option<Spot>, next: Spot, name: &str) -> Result<(), String> {
    match all {
        None => *all = Some(next),
        Some(all) if all.end() == next.at => all.bytes += next.bytes,
        Some(_) => return Err(format!("{name} does not lie right behind the matrix it is multiplied with")),
    }
    Ok(())
}
