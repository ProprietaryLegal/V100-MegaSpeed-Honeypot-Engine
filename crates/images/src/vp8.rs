// SPDX-License-Identifier: Apache-2.0
//! The key-frame subset of RFC 6386. Keep prediction samples unfiltered
//! until all of the macroblocks that refer to them have been decoded.
mod bits;
mod filter;
mod pixels;
mod tables;

use crate::{Limits, Picture, Wrong};
use bits::{Bits, Header, Luma, Mode, Prediction};
use filter::Filter;
use pixels::{Plane, inverse};

fn le24(bytes: &[u8]) -> usize {
    bytes[0] as usize + ((bytes[1] as usize) << 8) + ((bytes[2] as usize) << 16)
}

fn partitions(mut data: &[u8], count: usize) -> Result<Vec<Bits<'_>>, Wrong> {
    let (lengths, payload) = data
        .split_at_checked((count - 1) * 3)
        .ok_or(Wrong("short VP8 partition directory"))?;
    data = payload;
    let mut out = Vec::with_capacity(count);
    for n in lengths.as_chunks::<3>().0 {
        let (part, rest) = data
            .split_at_checked(le24(n))
            .ok_or(Wrong("VP8 partition extends past end"))?;
        out.push(Bits::new(part));
        data = rest;
    }
    out.push(Bits::new(data));
    Ok(out)
}

#[derive(Clone, Default)]
struct Context {
    modes: [Mode; 4],
    // Four luma, two U, two V. Walsh coefficients refer back to
    // the preceding unsplit macroblock, even across split blocks.
    nonzero: [bool; 8],
    walsh: bool,
}

struct Tile<'a> {
    x: usize,
    y: usize,
    top: &'a mut Context,
    left: &'a mut Context,
}

impl Tile<'_> {
    fn reconstruct(
        &mut self,
        planes: &mut [Plane; 3],
        pred: Prediction,
        h: &Header,
        stream: &mut Bits<'_>,
    ) -> Result<Filter, Wrong> {
        let split = matches!(pred.y, Luma::Split(_));
        let mut inside = split;
        let mut dc = [0; 16];
        if let Luma::Whole(mode) = pred.y {
            let coarse =
                stream.coefficients(h, &pred, 1, &mut self.top.walsh, &mut self.left.walsh)?;
            dc = inverse(coarse, true);
            inside = self.top.walsh;
            planes[0].whole(self.x * 16, self.y * 16, 16, mode);
        }
        for (channel, plane) in planes.iter_mut().enumerate() {
            let (side, start, kind) = match channel {
                0 => (4, 0, if split { 3 } else { 0 }),
                1 => (2, 4, 2),
                _ => (2, 6, 2),
            };
            let x = self.x * side * 4;
            let y = self.y * side * 4;
            if channel != 0 {
                plane.whole(x, y, 8, pred.uv);
            }
            for j in 0..side {
                for i in 0..side {
                    let col = x + 4 * i;
                    let row = y + 4 * j;
                    let k = j * side + i;
                    let above = &mut self.top.nonzero[start + i];
                    let left = &mut self.left.nonzero[start + j];
                    let mut block = stream.coefficients(h, &pred, kind, above, left)?;
                    inside |= *above;
                    if channel == 0 {
                        match &pred.y {
                            Luma::Whole(_) => block[0] = dc[k],
                            Luma::Split(modes) => plane.small(col, row, modes[k]),
                        }
                    }
                    if *above || block[0] != 0 {
                        plane.add(col, row, block);
                    }
                }
            }
        }
        Ok(Filter::new(
            h.levels[pred.segment][usize::from(split)],
            inside,
        ))
    }
}

pub(super) fn decode(data: &[u8], limits: Limits) -> Result<Picture, Wrong> {
    if data.get(3..6) != Some(&[157, 1, 42]) || data.len() < 10 {
        return Err(Wrong("invalid VP8 key-frame header"));
    }
    let tag = le24(data);
    if tag & 0x19 != 16 {
        return Err(Wrong("unsupported VP8 frame type, visibility or version"));
    }
    let dimension = |n| usize::from(u16::from_le_bytes([data[n], data[n + 1]]) & 0x3fff);
    let (width, height) = (dimension(6), dimension(8));
    limits.check(width, height)?;
    let (first, body) = data[10..]
        .split_at_checked(tag >> 5)
        .ok_or(Wrong("short VP8 control partition"))?;
    let mut control = Bits::new(first);
    let h = control.header()?;
    let mut streams = partitions(body, h.partitions)?;
    let cols = width.div_ceil(16);
    let rows = height.div_ceil(16);
    let mut planes = [16, 8, 8].map(|s| Plane::new(s * cols, s * rows));
    let mut filters = Vec::with_capacity(cols * rows);
    let mut tops = vec![Context::default(); cols];
    for y in 0..rows {
        let mut left = Context::default();
        let stream = &mut streams[y % h.partitions];
        for (x, top) in tops.iter_mut().enumerate() {
            let pred = control.prediction(&h, &mut top.modes, &mut left.modes)?;
            let mut tile = Tile {
                x,
                y,
                top,
                left: &mut left,
            };
            filters.push(tile.reconstruct(&mut planes, pred, &h, stream)?);
        }
    }
    for (i, filter) in filters.iter().enumerate() {
        filter.apply(&mut planes, i % cols, i / cols, &h);
    }
    Ok(Picture {
        width,
        height,
        rgb: pixels::rgb(planes, width, height),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walsh_order() {
        // The third Walsh vector is (+ - - +), RFC 6386 section 14.3.
        let mut coefficients = [0; 16];
        coefficients[2] = 8;
        assert_eq!(
            inverse(coefficients, true).as_slice(),
            [1, -1, -1, 1].repeat(4)
        );
    }

    #[test]
    fn single_row() {
        // Pillow WEBP, RGB(107,19,210), default quality. RGB below from reopening the file.
        let bytes = [
            176, 1, 0, 157, 1, 42, 3, 0, 1, 0, 1, 64, 38, 37, 160, 2, 116, 186, 0, 4, 102, 128, 0,
            254, 245, 184, 127, 254, 231, 3, 254, 236, 159, 255, 108, 159, 250, 217, 255, 112, 102,
            125, 93, 127, 128, 0,
        ];
        let limits = Limits::default();
        let picture = decode(&bytes, limits).unwrap();
        assert_eq!((picture.width, picture.height), (3, 1));
        assert_eq!(picture.rgb, [107, 20, 209].repeat(3));
        assert!(decode(&bytes[..25], limits).is_err());
        let mut damaged = bytes;
        damaged[23..].fill(255);
        assert_eq!(
            decode(&damaged, limits),
            Err(Wrong("VP8 code outside arithmetic interval"))
        );
        assert!(
            decode(
                &bytes,
                Limits {
                    max_pixels: 2,
                    ..limits
                }
            )
            .is_err()
        );
    }
}
