// SPDX-License-Identifier: Apache-2.0
//! GIF89a. Parse the stream through the trailer, rendering only frame one.
use crate::{Limits, Picture, Wrong};

fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8], Wrong> {
    data.split_off(..n).ok_or(Wrong("short GIF block"))
}
fn word(bytes: &[u8]) -> usize {
    usize::from(u16::from_le_bytes([bytes[0], bytes[1]]))
}
fn palette<'a>(tail: &mut &'a [u8], packed: u8) -> Result<&'a [u8], Wrong> {
    take(
        tail,
        if packed & 128 == 0 {
            0
        } else {
            6 << (packed & 7)
        },
    )
}
fn blocks(tail: &mut &[u8], keep: bool) -> Result<Vec<u8>, Wrong> {
    let mut bytes = vec![];
    loop {
        let n = take(tail, 1)?[0] as usize;
        if n == 0 {
            return Ok(bytes);
        }
        let block = take(tail, n)?;
        if keep {
            bytes.extend_from_slice(block)
        }
    }
}

fn unpack(data: &[u8], base: u8, size: usize) -> Result<Vec<u8>, Wrong> {
    if !(2..=8).contains(&base) {
        return Err(Wrong("bad GIF minimum code width"));
    }
    let clear = 1usize << base;
    let mut bits = base + 1;
    let mut next = clear + 2;
    // Every entry points back into the output and extends its prefix by
    // the first byte of the following word. The last entry can overlap.
    let mut dictionary = [(0usize, 0usize); 4096];
    let mut prev = None;
    let mut out = Vec::with_capacity(size);
    let mut pos = 0;
    while pos + bits as usize <= data.len() * 8 {
        let start = pos / 8;
        let mut word = 0usize;
        for &byte in data[start..].iter().take(3).rev() {
            word = word * 256 + byte as usize
        }
        let code = (word >> (pos % 8)) & ((1 << bits) - 1);
        pos += bits as usize;
        if code == clear {
            bits = base + 1;
            prev = None;
            next = clear + 2;
            continue;
        }
        if code == clear + 1 {
            if out.len() != size {
                return Err(Wrong("incomplete GIF frame"));
            }
            return Ok(out);
        }
        let at = out.len();
        if at >= size {
            return Err(Wrong("excess GIF pixels"));
        }
        if code < clear {
            out.push(code as u8)
        } else {
            let (first, end) = if code < next {
                dictionary[code]
            } else if code == next {
                (prev.ok_or(Wrong("no GIF prefix"))?, at + 1)
            } else {
                return Err(Wrong("invalid GIF dictionary code"));
            };
            if end - first > size - at {
                return Err(Wrong("overlong GIF word"));
            }
            out.extend_from_within(first..end.min(at));
            if end > at {
                out.push(out[first])
            }
        }
        if let Some(first) = prev
            && next < 4096
        {
            dictionary[next] = (first, at + 1);
            next += 1;
            if next == 1 << bits && bits < 12 {
                bits += 1
            }
        }
        prev = Some(at);
    }
    Err(Wrong("missing GIF end code"))
}

pub(super) fn decode(data: &[u8], limits: Limits) -> Result<Picture, Wrong> {
    let mut tail = &data[6..];
    let screen = take(&mut tail, 7)?;
    let (width, height) = (word(screen), word(&screen[2..]));
    let pixels = limits.check(width, height)?;
    let global = palette(&mut tail, screen[4])?;
    let mut transparent = None;
    let mut frame = None;
    loop {
        match take(&mut tail, 1)?[0] {
            0x3b => {
                if !tail.is_empty() {
                    return Err(Wrong("extra bytes after GIF trailer"));
                }
                return frame.ok_or(Wrong("no GIF picture"));
            }
            0x21 => {
                if take(&mut tail, 1)?[0] == 0xf9 {
                    let ext = take(&mut tail, 6)?;
                    if ext[0] != 4 || ext[5] != 0 {
                        return Err(Wrong("invalid GIF control block"));
                    }
                    transparent = (ext[1] & 1 != 0).then_some(ext[4]);
                } else {
                    blocks(&mut tail, false)?;
                }
            }
            0x2c => {
                let rect = take(&mut tail, 9)?;
                let (x, y, w, h) = (
                    word(rect),
                    word(&rect[2..]),
                    word(&rect[4..]),
                    word(&rect[6..]),
                );
                if w == 0 || h == 0 || x + w > width || y + h > height {
                    return Err(Wrong("GIF frame exceeds canvas"));
                }
                let local = palette(&mut tail, rect[8])?;
                let table = if local.is_empty() { global } else { local };
                let base = take(&mut tail, 1)?[0];
                let codes = blocks(&mut tail, frame.is_none())?;
                if frame.is_some() {
                    continue;
                }
                let indices = unpack(&codes, base, w * h)?;
                let mut rgb = vec![255; pixels * 3];
                if transparent.is_none() && (w != width || h != height) && !table.is_empty() {
                    for px in rgb.as_chunks_mut::<3>().0 {
                        px.copy_from_slice(&table[..3])
                    }
                }
                let passes = if rect[8] & 64 == 0 {
                    &[(0, 1)][..]
                } else {
                    &[(0, 8), (4, 8), (2, 4), (1, 2)][..]
                };
                let rows = passes
                    .iter()
                    .flat_map(|&(start, step)| (start..h).step_by(step));
                for (dy, row) in rows.zip(indices.chunks_exact(w)) {
                    let offset = ((y + dy) * width + x) * 3;
                    for (px, &entry) in rgb[offset..].as_chunks_mut::<3>().0.iter_mut().zip(row) {
                        if Some(entry) == transparent {
                            continue;
                        }
                        let i = entry as usize * 3;
                        px.copy_from_slice(
                            table
                                .get(i..i + 3)
                                .ok_or(Wrong("GIF palette index out of range"))?,
                        );
                    }
                }
                frame = Some(Picture { width, height, rgb });
            }
            _ => return Err(Wrong("unknown GIF block")),
        }
    }
}
