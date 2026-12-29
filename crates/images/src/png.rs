// SPDX-License-Identifier: Apache-2.0
//! PNG 3, sections 7–13. Sample values are used without gamma correction.
mod inflate;
use crate::{Limits, Picture, Wrong, orientation, white};

fn be(b: &[u8]) -> usize {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize
}
fn crc(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut v = i as u32;
            let mut k = 0;
            while k < 8 {
                v = (v >> 1) ^ if v & 1 == 0 { 0 } else { 0xedb88320 };
                k += 1;
            }
            table[i] = v;
            i += 1;
        }
        table
    };
    let mut c = !0u32;
    for &v in data {
        c = (c >> 8) ^ TABLE[(v ^ c as u8) as usize]
    }
    !c
}

struct Format<'a> {
    color: u8,
    depth: usize,
    bits: usize,
    palette: &'a [u8],
    key: &'a [u8],
}
impl Format<'_> {
    fn pixel(&self, row: &[u8], x: usize) -> Result<[u8; 3], Wrong> {
        let depth = self.depth;
        let offset = x * self.bits;
        let bytes = &row[offset / 8..];
        let sample = |i: usize| match depth {
            16 => u16::from_be_bytes([bytes[i * 2], bytes[i * 2 + 1]]),
            8 => u16::from(bytes[i]),
            _ => u16::from(bytes[0] >> (8 - depth - offset % 8)) & ((1 << depth) - 1),
        };
        let one = |i| (sample(i) >> depth.saturating_sub(8)) as u8;
        let key = self.key;
        let mut rgb;
        let alpha = match self.color {
            0 => {
                let g = sample(0);
                let v = if depth == 16 {
                    g.min(255) as u8
                } else {
                    (g * 255 / ((1 << depth) - 1)) as u8
                };
                rgb = [v; 3];
                if g.to_be_bytes() == key { 0 } else { 255 }
            }
            2 => {
                rgb = [one(0), one(1), one(2)];
                if key.len() == 6
                    && (0..3).all(|i| sample(i).to_be_bytes() == key[2 * i..2 * i + 2])
                {
                    0
                } else {
                    255
                }
            }
            3 => {
                let index = sample(0) as usize;
                let start = index * 3;
                let entry = self
                    .palette
                    .get(start..start + 3)
                    .ok_or(Wrong("PNG palette index out of range"))?;
                rgb = [entry[0], entry[1], entry[2]];
                key.get(index).copied().unwrap_or(255)
            }
            4 => {
                rgb = [one(0); 3];
                one(1)
            }
            6 => {
                rgb = [one(0), one(1), one(2)];
                one(3)
            }
            _ => return Err(Wrong("unknown PNG color")),
        };
        if alpha != 255 {
            for c in &mut rgb {
                *c = white(*c, alpha)
            }
        }
        Ok(rgb)
    }
}
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let da = i16::from(b) - i16::from(c);
    let db = i16::from(a) - i16::from(c);
    let dc = (da + db).abs();
    if da.abs() <= db.abs() && da.abs() <= dc {
        a
    } else if db.abs() <= dc {
        b
    } else {
        c
    }
}

fn unfilter(method: u8, row: &mut [u8], prev: &[u8], stride: usize) -> Result<(), Wrong> {
    match method {
        0 => {}
        1 => {
            for i in stride..row.len() {
                row[i] = row[i].wrapping_add(row[i - stride])
            }
        }
        2 => {
            for (v, &up) in row.iter_mut().zip(prev) {
                *v = v.wrapping_add(up)
            }
        }
        3 | 4 => {
            for i in 0..row.len() {
                let (left, ul) = if i < stride {
                    (0, 0)
                } else {
                    (row[i - stride], prev[i - stride])
                };
                let up = prev[i];
                let p = if method == 3 {
                    ((u16::from(left) + u16::from(up)) / 2) as u8
                } else {
                    paeth(left, up, ul)
                };
                row[i] = row[i].wrapping_add(p);
            }
        }
        _ => return Err(Wrong("unknown PNG row filter")),
    }
    Ok(())
}

const ADAM: &[(usize, usize, usize, usize)] = &[
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

pub(super) fn decode(data: &[u8], limits: Limits) -> Result<Picture, Wrong> {
    let mut tail = &data[8..];
    if tail.get(0..8) != Some(b"\0\0\0\rIHDR") || tail.len() < 25 {
        return Err(Wrong("missing PNG header"));
    }
    let width = be(&tail[8..]);
    let height = be(&tail[12..]);
    let n = limits.check(width, height)?;
    let depth = tail[16] as usize;
    let color = tail[17];
    let channels = match (color, depth) {
        (0, 1 | 2 | 4 | 8 | 16) | (3, 1 | 2 | 4 | 8) => 1,
        (2, 8 | 16) => 3,
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => return Err(Wrong("invalid PNG color or bit depth")),
    };
    if tail[18..20] != [0, 0] || tail[20] > 1 {
        return Err(Wrong("unsupported PNG header"));
    }
    let passes = if tail[20] == 1 {
        ADAM
    } else {
        &[(0, 0, 1, 1)][..]
    };
    let bits = depth * channels;
    let mut fmt = Format {
        depth,
        color,
        bits,
        palette: &[],
        key: &[],
    };
    let mut turn = 1;
    let mut compressed = Vec::new();
    enum Phase {
        Header,
        Before,
        Inside,
        After,
    }
    use Phase::*;
    let mut phase = Header;
    loop {
        let head = tail.get(..8).ok_or(Wrong("missing PNG chunk header"))?;
        let size = be(head);
        let chunk = tail.get(..size + 12).ok_or(Wrong("short PNG chunk"))?;
        tail = &tail[size + 12..];
        if crc(&chunk[4..8 + size]) as usize != be(&chunk[8 + size..]) {
            return Err(Wrong("PNG checksum mismatch"));
        }
        let bytes = &chunk[8..8 + size];
        let tag = &head[4..8];
        if !tag.iter().all(u8::is_ascii_alphabetic) || tag[2].is_ascii_lowercase() {
            return Err(Wrong("invalid PNG tag"));
        }
        if matches!(phase, Inside) && tag != b"IDAT" {
            phase = After
        }
        match tag {
            b"IHDR" if matches!(phase, Header) => phase = Before,
            b"PLTE"
                if matches!(phase, Before)
                    && fmt.palette.is_empty()
                    && fmt.key.is_empty()
                    && !matches!(color, 0 | 4)
                    && size != 0
                    && size.is_multiple_of(3)
                    && size <= 768
                    && (color != 3 || size / 3 <= 1 << depth) =>
            {
                fmt.palette = bytes
            }
            b"tRNS" => {
                if !matches!(phase, Before)
                    || !fmt.key.is_empty()
                    || !matches!((color, size), (0, 2) | (2, 6))
                        && !(color == 3 && size != 0 && size <= fmt.palette.len() / 3)
                {
                    return Err(Wrong("invalid PNG transparency"));
                }
                fmt.key = bytes;
            }
            b"eXIf" => turn = orientation(bytes)?,
            b"IDAT" if matches!(phase, Before | Inside) => {
                phase = Inside;
                compressed.extend_from_slice(bytes);
            }
            b"IEND" if matches!(phase, After) && size == 0 && tail.is_empty() => break,
            _ if tag[0].is_ascii_lowercase() => {}
            _ => return Err(Wrong("unknown or misplaced PNG chunk")),
        }
    }
    if color == 3 && fmt.palette.is_empty() {
        return Err(Wrong("missing PNG palette"));
    }
    let layout = passes.iter().filter_map(|&(x, y, dx, dy)| {
        if x >= width || y >= height {
            return None;
        }
        let w = (width - x).div_ceil(dx);
        let h = (height - y).div_ceil(dy);
        Some((x, y, dx, dy, w, h, (w * bits).div_ceil(8)))
    });
    let size = layout.clone().map(|(.., h, row)| h * (row + 1)).sum();
    let mut raw = inflate::unpack(&compressed, size)?;
    let mut rest = raw.as_mut_slice();
    let mut rgb = vec![0; n * 3];
    for (x, y, dx, dy, w, h, len) in layout {
        let zeros = vec![0; len];
        let mut prev = zeros.as_slice();
        for j in 0..h {
            let (line, next) = rest.split_at_mut(len + 1);
            rest = next;
            let (method, row) = line.split_at_mut(1);
            unfilter(method[0], row, prev, bits.div_ceil(8))?;
            let start = ((y + j * dy) * width + x) * 3;
            if dx == 1 && bits == 24 && fmt.key.is_empty() {
                rgb[start..start + len].copy_from_slice(row);
            } else {
                for i in 0..w {
                    let k = start + 3 * i * dx;
                    rgb[k..k + 3].copy_from_slice(&fmt.pixel(row, i)?);
                }
            }
            prev = row;
        }
    }
    Ok(Picture { width, height, rgb }.orient(turn))
}
