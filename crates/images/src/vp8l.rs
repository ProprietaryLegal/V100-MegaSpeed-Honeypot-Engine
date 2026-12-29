// SPDX-License-Identifier: Apache-2.0
//! WebP lossless (RFC 9649 §3) and alpha planes (§2.7.1.2).
use crate::{Limits, Picture, Wrong, white};
use prefix::{Bits, Prefix};

mod prefix;
#[cfg(test)]
mod tests;
mod transform;

// The byte order lets the cache use the ARGB word directly.
type Pixel = [u8; 4];

pub(super) fn decode(data: &[u8], limits: Limits) -> Result<Picture, Wrong> {
    let mut bits = Bits::new(data);
    if bits.take(8)? != 0x2f {
        return Err(Wrong("bad VP8L signature"));
    }
    let width = bits.take(14)? + 1;
    let height = bits.take(14)? + 1;
    let pixels = limits.check(width, height)?;
    bits.take(1)?; // Alpha hint only.
    if bits.take(3)? != 0 {
        return Err(Wrong("unknown VP8L version"));
    }
    let bgra = transform::restore(&mut bits, width, height)?;
    let mut rgb = Vec::with_capacity(pixels * 3);
    for [b, g, r, a] in bgra {
        rgb.extend_from_slice(&[white(r, a), white(g, a), white(b, a)]);
    }
    Ok(Picture { width, height, rgb })
}

/// The caller has already admitted the lossy frame dimensions.
pub(super) fn alpha(data: &[u8], width: usize, height: usize) -> Result<Vec<u8>, Wrong> {
    let (&header, payload) = data.split_first().ok_or(Wrong("missing ALPH header"))?;
    // Only preprocessing levels 0 and 1 are defined. The upper two bits
    // are reserved and RFC 9649 requires readers to ignore them.
    if header & 0x20 != 0 {
        return Err(Wrong("unknown ALPH preprocessing"));
    }
    let mut plane: Vec<u8> = match header & 3 {
        0 if payload.len() == width * height => payload.to_vec(),
        0 => return Err(Wrong("wrong length for raw ALPH plane")),
        1 => transform::restore(&mut Bits::new(payload), width, height)?
            .into_iter()
            .map(|c| c[1])
            .collect(),
        _ => return Err(Wrong("unknown ALPH compression")),
    };
    let method = (header >> 2) & 3;
    if method != 0 {
        for i in 1..plane.len() {
            let p = if i < width {
                plane[i - 1]
            } else if i % width == 0 || method == 2 {
                plane[i - width]
            } else if method == 1 {
                plane[i - 1]
            } else {
                gradient(plane[i - 1], plane[i - width], plane[i - width - 1])
            };
            plane[i] = plane[i].wrapping_add(p);
        }
    }
    Ok(plane)
}

fn gradient(left: u8, above: u8, corner: u8) -> u8 {
    (i16::from(left) + i16::from(above) - i16::from(corner)).clamp(0, 255) as u8
}

struct Blocks {
    shift: usize,
    columns: usize,
    values: Vec<Pixel>,
}

impl Blocks {
    fn parse(bits: &mut Bits<'_>, width: usize, height: usize) -> Result<Self, Wrong> {
        let shift = 2 + bits.take(3)?;
        let columns = width.div_ceil(1 << shift);
        let rows = height.div_ceil(1 << shift);
        let values = unpack(bits, columns, rows, Level::Subimage)?;
        Ok(Self {
            shift,
            columns,
            values,
        })
    }
    fn at(&self, x: usize, y: usize) -> Pixel {
        self.values[(y >> self.shift) * self.columns + (x >> self.shift)]
    }
}

#[derive(PartialEq)]
enum Level {
    Main,
    Subimage,
}

fn group_id([_, green, red, _]: Pixel) -> usize {
    usize::from(u16::from_le_bytes([green, red]))
}

struct Group {
    green: Prefix,
    red: Prefix,
    blue: Prefix,
    alpha: Prefix,
    distance: Prefix,
}

fn groups(
    bits: &mut Bits<'_>,
    map: Option<&Blocks>,
    cache: usize,
) -> Result<Vec<Option<Group>>, Wrong> {
    // A sparse map can name group 65535 in a tiny image. Each group
    // requires five codes with at least four bits apiece.
    let last = map
        .and_then(|m| m.values.iter().copied().map(group_id).max())
        .unwrap_or(0);
    if !bits.has((last + 1) * 20) {
        return Err(Wrong("short VP8L group list"));
    }
    let mut used = vec![map.is_none(); last + 1];
    if let Some(blocks) = map {
        for &value in &blocks.values {
            used[group_id(value)] = true;
        }
    }
    // Validate all codes in stream order, keeping only the tables in use.
    let mut result = Vec::with_capacity(used.len());
    for needed in used {
        let group = Group {
            green: Prefix::parse(bits, 280 + cache)?,
            red: Prefix::parse(bits, 256)?,
            blue: Prefix::parse(bits, 256)?,
            alpha: Prefix::parse(bits, 256)?,
            distance: Prefix::parse(bits, 40)?,
        };
        result.push(needed.then_some(group));
    }
    Ok(result)
}

fn unpack(
    bits: &mut Bits<'_>,
    width: usize,
    height: usize,
    level: Level,
) -> Result<Vec<Pixel>, Wrong> {
    let (cache_bits, cache_size) = if bits.take(1)? == 0 {
        (0, 0)
    } else {
        let n = bits.take(4)?;
        if !(1..=11).contains(&n) {
            return Err(Wrong("invalid VP8L cache size"));
        }
        (n, 1 << n)
    };
    let mut cache = vec![[0; 4]; cache_size];
    let map = if level == Level::Main && bits.take(1)? != 0 {
        Some(Blocks::parse(bits, width, height)?)
    } else {
        None
    };
    let codes = groups(bits, map.as_ref(), cache_size)?;
    let count = width * height;
    let mut pixels = Vec::with_capacity(count);
    while pixels.len() < count {
        let start = pixels.len();
        let id = map
            .as_ref()
            .map_or(0, |m| group_id(m.at(start % width, start / width)));
        let group = codes[id].as_ref().ok_or(Wrong("missing VP8L group"))?;
        match group.green.read(bits)? {
            green @ 0..=255 => {
                let red = group.red.read(bits)?;
                let blue = group.blue.read(bits)?;
                let alpha = group.alpha.read(bits)?;
                pixels.push([blue as u8, green as u8, red as u8, alpha as u8]);
            }
            tag @ 256..=279 => {
                let len = bits.expand(tag - 256)?;
                let symbol = group.distance.read(bits)?;
                let gap = distance(bits.expand(symbol)?, width);
                if gap > start || len > count - start {
                    return Err(Wrong("VP8L copy outside image"));
                }
                for source in start - gap..start - gap + len {
                    pixels.push(pixels[source]);
                }
            }
            tag => pixels.push(cache[tag - 280]),
        }
        if cache_bits != 0 {
            for &pixel in &pixels[start..] {
                let hash = u32::from_le_bytes(pixel).wrapping_mul(0x1e35a7bd);
                cache[(hash >> (32 - cache_bits)) as usize] = pixel;
            }
        }
    }
    Ok(pixels)
}

fn distance(code: usize, width: usize) -> usize {
    // RFC 9649 §3.6.2.2, nearest neighbours in code order.
    #[rustfmt::skip]
    const NEAR:[(i8,i8);120]=[
        (0, 1),  (1, 0),  (1, 1),  (-1, 1), (0, 2),  (2, 0),  (1, 2),
        (-1, 2), (2, 1),  (-2, 1), (2, 2),  (-2, 2), (0, 3),  (3, 0),
        (1, 3),  (-1, 3), (3, 1),  (-3, 1), (2, 3),  (-2, 3), (3, 2),
        (-3, 2), (0, 4),  (4, 0),  (1, 4),  (-1, 4), (4, 1),  (-4, 1),
        (3, 3),  (-3, 3), (2, 4),  (-2, 4), (4, 2),  (-4, 2), (0, 5),
        (3, 4),  (-3, 4), (4, 3),  (-4, 3), (5, 0),  (1, 5),  (-1, 5),
        (5, 1),  (-5, 1), (2, 5),  (-2, 5), (5, 2),  (-5, 2), (4, 4),
        (-4, 4), (3, 5),  (-3, 5), (5, 3),  (-5, 3), (0, 6),  (6, 0),
        (1, 6),  (-1, 6), (6, 1),  (-6, 1), (2, 6),  (-2, 6), (6, 2),
        (-6, 2), (4, 5),  (-4, 5), (5, 4),  (-5, 4), (3, 6),  (-3, 6),
        (6, 3),  (-6, 3), (0, 7),  (7, 0),  (1, 7),  (-1, 7), (5, 5),
        (-5, 5), (7, 1),  (-7, 1), (4, 6),  (-4, 6), (6, 4),  (-6, 4),
        (2, 7),  (-2, 7), (7, 2),  (-7, 2), (3, 7),  (-3, 7), (7, 3),
        (-7, 3), (5, 6),  (-5, 6), (6, 5),  (-6, 5), (8, 0),  (4, 7),
        (-4, 7), (7, 4),  (-7, 4), (8, 1),  (8, 2),  (6, 6),  (-6, 6),
        (8, 3),  (5, 7),  (-5, 7), (7, 5),  (-7, 5), (8, 4),  (6, 7),
        (-6, 7), (7, 6),  (-7, 6), (8, 5),  (7, 7),  (-7, 7), (8, 6),
        (8, 7)
    ];
    if code > 120 {
        return code - 120;
    }
    let (x, y) = NEAR[code - 1];
    (i32::from(y) * width as i32 + i32::from(x)).max(1) as usize
}
