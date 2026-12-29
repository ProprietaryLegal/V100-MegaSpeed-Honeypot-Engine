// SPDX-License-Identifier: Apache-2.0
use crate::{Limits, Picture, Wrong, orientation, vp8, vp8l, white};

fn le(b: &[u8]) -> usize {
    b.iter().rev().fold(0, |n, &v| n * 256 + v as usize)
}

pub(super) fn decode(data: &[u8], limits: Limits) -> Result<Picture, Wrong> {
    if data.get(8..12) != Some(b"WEBP") || le(&data[4..8]) != data.len() - 8 {
        return Err(Wrong("invalid WebP RIFF header or length"));
    }
    let mut tail = &data[12..];
    let mut canvas = None;
    let mut alpha = None;
    let mut image = None;
    let mut turn = 1;
    while !tail.is_empty() {
        let head = tail.get(..8).ok_or(Wrong("short WebP chunk header"))?;
        let n = le(&head[4..]);
        let body = tail.get(8..8 + n).ok_or(Wrong("short WebP chunk"))?;
        tail = tail
            .get(8 + n + (n & 1)..)
            .ok_or(Wrong("missing WebP padding"))?;
        match &head[..4] {
            b"VP8X" => {
                if canvas.is_some() || image.is_some() || body.len() != 10 {
                    return Err(Wrong("invalid extended WebP header"));
                }
                let (w, h) = (le(&body[4..7]) + 1, le(&body[7..]) + 1);
                limits.check(w, h)?;
                canvas = Some((w, h));
            }
            b"ANIM" | b"ANMF" => return Err(Wrong("animated WebP")),
            b"EXIF" => turn = orientation(body)?,
            b"ALPH" => {
                if alpha.is_some() || image.is_some() || canvas.is_none() {
                    return Err(Wrong("misplaced alpha plane"));
                }
                alpha = Some(body);
            }
            kind @ (b"VP8 " | b"VP8L") => {
                if image.is_some() {
                    return Err(Wrong("multiple WebP images"));
                }
                let mut pic = if kind == b"VP8 " {
                    vp8::decode(body, limits)?
                } else {
                    vp8l::decode(body, limits)?
                };
                if canvas.is_some_and(|size| size != (pic.width, pic.height)) {
                    return Err(Wrong("WebP canvas mismatch"));
                }
                if let Some(channel) = alpha.take() {
                    if kind == b"VP8L" {
                        return Err(Wrong("extra alpha plane on VP8L"));
                    }
                    let a = vp8l::alpha(channel, pic.width, pic.height)?;
                    for (px, opacity) in pic.rgb.as_chunks_mut::<3>().0.iter_mut().zip(a) {
                        for c in px {
                            *c = white(*c, opacity)
                        }
                    }
                }
                image = Some(pic);
            }
            _ => {}
        }
    }
    Ok(image.ok_or(Wrong("no WebP picture"))?.orient(turn))
}
