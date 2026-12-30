// SPDX-License-Identifier: Apache-2.0
//! Decode on the CPU before admitting a question to the desk.
#![forbid(unsafe_code)]

pub mod deepseek;
mod gif;
mod jpeg;
pub mod muse;
mod png;
pub mod qwen4;
mod resize;
mod vp8;
mod vp8l;
mod webp;
pub use resize::{Filter, scale};

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Wrong(pub &'static str);
impl std::fmt::Display for Wrong {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for Wrong {}

#[derive(Debug, Copy, Clone)]
pub struct Limits {
    pub max_bytes: usize,
    pub max_pixels: usize,
    pub max_side: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_bytes: 64 << 20,
            max_pixels: 32_000_000,
            max_side: 32768,
        }
    }
}
impl Limits {
    fn check(self, width: usize, height: usize) -> Result<usize, Wrong> {
        if width == 0 || height == 0 || width.max(height) > self.max_side.min(1 << 20) {
            return Err(Wrong("invalid or excessive image dimension"));
        }
        let n = width
            .checked_mul(height)
            .ok_or(Wrong("image size overflow"))?;
        if n > self.max_pixels.min(1 << 26) {
            return Err(Wrong("image exceeds pixel budget"));
        }
        Ok(n)
    }
}

/// Interleaved RGB8, top left first, already oriented and composited.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}
impl Picture {
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self, Wrong> {
        if rgb.len() != 3 * Limits::default().check(width, height)? {
            return Err(Wrong("RGB size mismatch"));
        }
        Ok(Self { width, height, rgb })
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        self.height
    }
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }
    fn orient(self, code: u8) -> Self {
        if code == 1 {
            return self;
        }
        let (w, h) = (self.width, self.height);
        let (width, height) = if code >= 5 { (h, w) } else { (w, h) };
        let mut rgb = vec![0; self.rgb.len()];
        for y in 0..h {
            for x in 0..w {
                let i = 3 * (y * w + x);
                let u = if matches!(code, 2 | 3 | 7 | 8) {
                    w - 1 - x
                } else {
                    x
                };
                let v = if matches!(code, 3 | 4 | 6 | 7) {
                    h - 1 - y
                } else {
                    y
                };
                let j = 3 * if code >= 5 { u * h + v } else { v * w + u };
                rgb[j..j + 3].copy_from_slice(&self.rgb[i..i + 3]);
            }
        }
        Self { width, height, rgb }
    }
}

fn white(c: u8, a: u8) -> u8 {
    255 - (((255 - u16::from(c)) * u16::from(a) + 127) / 255) as u8
}

fn orientation(data: &[u8]) -> Result<u8, Wrong> {
    let d = data.strip_prefix(b"Exif\0\0").unwrap_or(data);
    let big = match d.get(..4) {
        Some(b"MM\0*") => true,
        Some(b"II*\0") => false,
        _ => return Err(Wrong("invalid TIFF signature")),
    };
    let word = |i: usize| -> Result<usize, Wrong> {
        let bytes = d.get(i..i + 2).ok_or(Wrong("short EXIF field"))?;
        let pair = [bytes[0], bytes[1]];
        Ok(usize::from(if big {
            u16::from_be_bytes(pair)
        } else {
            u16::from_le_bytes(pair)
        }))
    };
    let long = |i| -> Result<usize, Wrong> {
        let (a, b) = (word(i)?, word(i + 2)?);
        Ok(if big { a << 16 | b } else { b << 16 | a })
    };
    let dir = long(4)?;
    if dir >= d.len() {
        return Err(Wrong("EXIF directory outside file"));
    }
    for k in 0..word(dir)? {
        let i = dir + 2 + k * 12;
        if word(i)? == 274 {
            if word(i + 2)? != 3 || long(i + 4)? != 1 {
                return Err(Wrong("invalid EXIF orientation type"));
            }
            return match word(i + 8)? {
                n @ 1..=8 => Ok(n as u8),
                _ => Err(Wrong("invalid EXIF orientation")),
            };
        }
    }
    Ok(1)
}

pub fn decode(data: &[u8], limits: Limits) -> Result<Picture, Wrong> {
    if data.len() > limits.max_bytes {
        return Err(Wrong("compressed image exceeds byte limit"));
    }
    match data {
        [0x89, b'P', b'N', b'G', 13, 10, 26, 10, ..] => png::decode(data, limits),
        [255, 216, ..] => jpeg::decode(data, limits),
        [b'G', b'I', b'F', b'8', b'7' | b'9', b'a', ..] => gif::decode(data, limits),
        [b'R', b'I', b'F', b'F', ..] => webp::decode(data, limits),
        _ => Err(Wrong("unknown or short image signature")),
    }
}
