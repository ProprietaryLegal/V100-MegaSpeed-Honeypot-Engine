// SPDX-License-Identifier: Apache-2.0
//! Eight-bit Huffman JPEG (ITU T.81 Annexes B, C, F and G).
use crate::{Limits, Picture, Wrong, orientation};
use bits::{Bits, Code};
use transform::samples;

mod bits;
#[cfg(test)]
mod tests;
mod transform;

type Read<T> = Result<T, Wrong>;

fn take<'a>(data: &mut &'a [u8], n: usize) -> Read<&'a [u8]> {
    data.split_off(..n).ok_or(Wrong("short JPEG segment"))
}

fn word(data: &[u8]) -> usize {
    usize::from(u16::from_be_bytes([data[0], data[1]]))
}

fn marker(data: &mut &[u8]) -> Read<u8> {
    if take(data, 1)?[0] != 255 {
        return Err(Wrong("missing JPEG marker"));
    }
    while data.first() == Some(&255) {
        *data = &data[1..];
    }
    Ok(take(data, 1)?[0])
}

pub(super) fn decode(mut data: &[u8], limits: Limits) -> Read<Picture> {
    if marker(&mut data)? != 0xd8 {
        return Err(Wrong("missing JPEG start"));
    }
    let mut frame = None;
    let mut tables = Tables::default();
    let mut turn = 1;
    let mut adobe = None;
    loop {
        let tag = marker(&mut data)?;
        if tag == 0xd9 {
            let image: Frame = frame.ok_or(Wrong("no JPEG frame"))?;
            return Ok(image.finish(adobe)?.orient(turn));
        }
        let length = word(take(&mut data, 2)?)
            .checked_sub(2)
            .ok_or(Wrong("invalid JPEG length"))?;
        let mut body = take(&mut data, length)?;
        match tag {
            0xc0..=0xc2 if frame.is_none() => {
                let coding = match tag {
                    0xc0 => Coding::Baseline,
                    0xc1 => Coding::Extended,
                    _ => Coding::Progressive,
                };
                frame = Some(Frame::new(body, limits, coding)?);
            }
            0xc4 if length != 0 => {
                while !body.is_empty() {
                    let id = take(&mut body, 1)?[0];
                    let slot = match id {
                        0..=3 => &mut tables.dc[id as usize],
                        16..=19 => &mut tables.ac[id as usize - 16],
                        _ => return Err(Wrong("invalid JPEG Huffman selector")),
                    };
                    *slot = Some(Code::new(&mut body)?);
                }
            }
            0xdb if length != 0 => {
                while !body.is_empty() {
                    let id = take(&mut body, 1)?[0];
                    if id & !0x13 != 0 {
                        return Err(Wrong("invalid JPEG quantizer selector"));
                    }
                    let mut table = [0; 64];
                    for q in &mut table {
                        *q = if id < 16 {
                            i32::from(take(&mut body, 1)?[0])
                        } else {
                            word(take(&mut body, 2)?) as i32
                        };
                        if *q == 0 {
                            return Err(Wrong("zero JPEG quantizer"));
                        }
                    }
                    tables.q[id as usize & 3] = Some(table);
                }
            }
            0xdd if length == 2 => tables.restart = word(body),
            0xda => frame
                .as_mut()
                .ok_or(Wrong("JPEG scan before frame"))?
                .scan(body, &mut data, &tables)?,
            0xe1 if body.starts_with(b"Exif\0\0") => turn = orientation(body)?,
            0xee if body.starts_with(b"Adobe") => {
                adobe = Some(*body.get(11).ok_or(Wrong("short Adobe marker"))?)
            }
            0xe0..=0xef | 0xfe => {}
            _ => return Err(Wrong("invalid or unsupported JPEG marker")),
        }
    }
}

type Block = [i32; 64];
#[derive(Default)]
struct Tables {
    q: [Option<Block>; 4],
    dc: [Option<Code>; 4],
    ac: [Option<Code>; 4],
    restart: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Coding {
    Baseline,
    Extended,
    Progressive,
}

struct Frame {
    width: usize,
    height: usize,
    horizontal: usize,
    vertical: usize,
    coding: Coding,
    planes: Vec<Plane>,
}

struct Plane {
    id: u8,
    h: usize,
    v: usize,
    q: usize,
    cols: usize, // includes MCU edge padding
    rows: usize,
    // -1 for coefficients not transmitted yet, otherwise lowest bit received.
    low: [i8; 64],
    storage: Storage,
}

enum Storage {
    Pending,
    Progressive {
        quant: Box<Block>,
        blocks: Vec<Block>,
    },
    Complete(Vec<u8>),
}

impl Frame {
    fn new(data: &[u8], limits: Limits, coding: Coding) -> Read<Self> {
        if data.len() < 6
            || data[0] != 8
            || !matches!(data[5], 1 | 3 | 4)
            || data.len() != 6 + 3 * data[5] as usize
        {
            return Err(Wrong("invalid JPEG frame or unsupported precision"));
        }
        let (width, height) = (word(&data[3..]), word(&data[1..]));
        limits.check(width, height)?;
        let mut planes = Vec::new();
        let (mut horizontal, mut vertical) = (1, 1);
        for item in data[6..].as_chunks::<3>().0 {
            let (id, h, v, q) = (
                item[0],
                (item[1] >> 4) as usize,
                (item[1] & 15) as usize,
                item[2] as usize,
            );
            if planes.iter().any(|p: &Plane| p.id == id)
                || !(1..=4).contains(&h)
                || !(1..=4).contains(&v)
                || q > 3
            {
                return Err(Wrong("invalid JPEG component"));
            }
            horizontal = horizontal.max(h);
            vertical = vertical.max(v);
            planes.push(Plane {
                id,
                h,
                v,
                q,
                cols: 0,
                rows: 0,
                low: [-1; 64],
                storage: Storage::Pending,
            });
        }
        for p in &mut planes {
            if !horizontal.is_multiple_of(p.h) || !vertical.is_multiple_of(p.v) {
                return Err(Wrong("unsupported fractional JPEG sampling"));
            }
            p.cols = width.div_ceil(horizontal * 8) * p.h;
            p.rows = height.div_ceil(vertical * 8) * p.v;
        }
        Ok(Self {
            width,
            height,
            horizontal,
            vertical,
            coding,
            planes,
        })
    }

    fn scan(&mut self, mut header: &[u8], data: &mut &[u8], t: &Tables) -> Read<()> {
        let n = take(&mut header, 1)?[0] as usize;
        if n == 0 || n > self.planes.len() || header.len() != 2 * n + 3 {
            return Err(Wrong("invalid JPEG scan count"));
        }
        let components = take(&mut header, 2 * n)?;
        let start = header[0] as usize;
        let end = header[1] as usize;
        let high = header[2] >> 4;
        let low = header[2] & 15;
        if self.coding == Coding::Progressive {
            if start > end
                || end > 63
                || (start == 0 && end != 0)
                || (start > 0 && n != 1)
                || high > 13
                || low > 13
                || (high != 0 && high != low + 1)
            {
                return Err(Wrong("invalid progressive JPEG band"));
            }
        } else if header != [0, 63, 0] {
            return Err(Wrong("invalid sequential JPEG band"));
        }

        let mut order = Vec::with_capacity(n);
        let mut cols = self.width.div_ceil(self.horizontal * 8);
        let mut rows = self.height.div_ceil(self.vertical * 8);
        let mut count = 0;
        for item in components.as_chunks::<2>().0 {
            let index = self
                .planes
                .iter()
                .position(|p| p.id == item[0])
                .ok_or(Wrong("unknown JPEG component"))?;
            let p = &mut self.planes[index];
            if start != 0 && p.low[0] < 0 {
                return Err(Wrong("JPEG AC before DC"));
            }
            for bit in &mut p.low[start..=end] {
                if *bit != if high == 0 { -1 } else { high as i8 } {
                    return Err(Wrong("duplicate or missing JPEG scan"));
                }
                *bit = low as i8;
            }
            let (d, a) = ((item[1] >> 4) as usize, (item[1] & 15) as usize);
            let max_table = if self.coding == Coding::Baseline {
                1
            } else {
                3
            };
            if d > max_table || a > max_table {
                return Err(Wrong("invalid JPEG entropy table id"));
            }
            let dc = t.dc[d].as_ref();
            let ac = t.ac[a].as_ref();
            let band = match (self.coding == Coding::Progressive, start, high) {
                (false, _, _) => Band::Whole(
                    dc.ok_or(Wrong("no JPEG DC table"))?,
                    ac.ok_or(Wrong("no JPEG AC table"))?,
                ),
                (_, 0, 0) => Band::Dc(dc.ok_or(Wrong("no JPEG DC table"))?),
                (_, 0, _) => Band::DcMore,
                (_, _, 0) => Band::Ac(ac.ok_or(Wrong("no JPEG AC table"))?),
                _ => Band::AcMore(ac.ok_or(Wrong("no JPEG AC table"))?),
            };
            if n == 1 {
                cols = (self.width * p.h).div_ceil(self.horizontal * 8);
                rows = (self.height * p.v).div_ceil(self.vertical * 8);
            } else {
                count += p.h * p.v;
                if count > 10 {
                    return Err(Wrong("too many blocks in JPEG MCU"));
                }
            }
            let quant = t.q[p.q]
                .as_ref()
                .ok_or(Wrong("no JPEG quantization table"))?;
            if matches!(p.storage, Storage::Pending) {
                p.storage = if self.coding == Coding::Progressive {
                    Storage::Progressive {
                        quant: Box::new(*quant),
                        blocks: vec![[0; 64]; p.cols * p.rows],
                    }
                } else {
                    Storage::Complete(vec![0; p.cols * p.rows * 64])
                };
            }
            order.push(Channel {
                index,
                band,
                quant,
                dc: 0,
            });
        }
        let mut bits = Bits::new(data);
        let mut eobs = 0usize;
        let mut left = t.restart;
        let mut rst = 0xd0;
        for y in 0..rows {
            for x in 0..cols {
                if t.restart != 0 {
                    if left == 0 {
                        bits.restart(rst, eobs)?;
                        rst = 0xd0 + ((rst + 1) & 7);
                        for c in &mut order {
                            c.dc = 0
                        }
                        left = t.restart;
                    }
                    left -= 1;
                }
                for channel in &mut order {
                    let p = &mut self.planes[channel.index];
                    let (h, v) = if n == 1 { (1, 1) } else { (p.h, p.v) };
                    for by in y * v..(y + 1) * v {
                        for bx in x * h..(x + 1) * h {
                            match &mut p.storage {
                                Storage::Complete(plane) => {
                                    let Band::Whole(dc, ac) = channel.band else {
                                        return Err(Wrong("JPEG scan order"));
                                    };
                                    let mut block = [0; 64];
                                    block[0] =
                                        bits.predict(dc, &mut channel.dc)? * channel.quant[0];
                                    bits.sequential(ac, &mut block, channel.quant)?;
                                    samples(&block, plane, p.cols, bx, by);
                                }
                                Storage::Progressive { blocks, .. } => {
                                    let block = &mut blocks[by * p.cols + bx];
                                    match channel.band {
                                        Band::Dc(dc) => {
                                            block[0] = bits.predict(dc, &mut channel.dc)? << low
                                        }
                                        Band::DcMore => block[0] |= bits.get(1)? << low,
                                        Band::Ac(ac) => {
                                            bits.first(ac, &mut block[start..=end], low, &mut eobs)?
                                        }
                                        Band::AcMore(ac) => bits.refine(
                                            ac,
                                            &mut block[start..=end],
                                            low,
                                            &mut eobs,
                                        )?,
                                        Band::Whole(..) => return Err(Wrong("JPEG scan order")),
                                    }
                                }
                                Storage::Pending => {
                                    return Err(Wrong("uninitialized JPEG component"));
                                }
                            }
                        }
                    }
                }
            }
        }
        *data = bits.finish(eobs)?;
        Ok(())
    }
}

struct Channel<'a> {
    index: usize,
    band: Band<'a>,
    quant: &'a Block,
    dc: i32,
}
enum Band<'a> {
    Whole(&'a Code, &'a Code),
    Dc(&'a Code),
    DcMore,
    Ac(&'a Code),
    AcMore(&'a Code),
}

struct Samples {
    data: Vec<u8>,
    stride: usize,
    width: usize,
    height: usize,
    dx: usize,
    dy: usize,
}

impl Samples {
    fn row(&self, y: usize, out: &mut [u8]) {
        let i = y / self.dy;
        let row = |i: usize| &self.data[i * self.stride..i * self.stride + self.width];
        let a = row(i);
        let b = row(if y & 1 == 0 {
            i.saturating_sub(1)
        } else {
            (i + 1).min(self.height - 1)
        });
        // Centred chroma: pixel centres sit one quarter and three quarters
        // between neighbouring samples. Round ties alternately up and down.
        match (self.dx, self.dy) {
            (1, 1) => out.copy_from_slice(a),
            (1, 2) => {
                for ((p, &v), &w) in out.iter_mut().zip(a).zip(b) {
                    *p = ((3 * u16::from(v) + u16::from(w) + 1 + (y & 1) as u16) >> 2) as u8;
                }
            }
            (2, 2) if self.width > 2 => interpolate::<true>(a, b, out),
            (2, 1) if self.width > 2 => interpolate::<false>(a, b, out),
            _ => {
                for (chunk, &v) in out.chunks_mut(self.dx).zip(a) {
                    chunk.fill(v)
                }
            }
        }
    }
}

// Separate the clipped edge samples so the interior can be vectorized.
fn interpolate<const VERTICAL: bool>(a: &[u8], b: &[u8], out: &mut [u8]) {
    let sample = |j: usize| {
        if VERTICAL {
            3 * u16::from(a[j]) + u16::from(b[j])
        } else {
            u16::from(a[j])
        }
    };
    let (left, right, shift) = if VERTICAL { (8, 7, 4) } else { (1, 2, 2) };
    let pair = |lo: u16, mid: u16, hi: u16| {
        [
            ((lo + 3 * mid + left) >> shift) as u8,
            ((hi + 3 * mid + right) >> shift) as u8,
        ]
    };
    let end = a.len() - 1;
    out[..2].copy_from_slice(&pair(sample(0), sample(0), sample(1)));
    let inner = out[2..2 * end].as_chunks_mut::<2>().0;
    for ((p, u), v) in inner
        .iter_mut()
        .zip(a.array_windows::<3>())
        .zip(b.array_windows::<3>())
    {
        let sample = |i: usize| {
            if VERTICAL {
                3 * u16::from(u[i]) + u16::from(v[i])
            } else {
                u16::from(u[i])
            }
        };
        *p = pair(sample(0), sample(1), sample(2));
    }
    let last = pair(sample(end - 1), sample(end), sample(end));
    let tail = &mut out[2 * end..];
    tail.copy_from_slice(&last[..tail.len()]);
}

#[inline]
fn ycc(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (cb, cr) = (i32::from(cb) - 128, i32::from(cr) - 128);
    let base = (i32::from(y) << 16) + 32768;
    [
        base + 91881 * cr,
        base - 22554 * cb - 46802 * cr,
        base + 116130 * cb,
    ]
    .map(|v| (v >> 16).clamp(0, 255) as u8)
}

impl Frame {
    fn finish(self, adobe: Option<u8>) -> Read<Picture> {
        let Self {
            width,
            height,
            horizontal,
            vertical,
            planes,
            ..
        } = self;
        let rgb_ids = planes.iter().map(|p| p.id).eq(*b"RGB");
        let mut channels = Vec::new();
        for p in planes {
            let data = match p.storage {
                Storage::Pending => return Err(Wrong("missing JPEG scan")),
                Storage::Complete(bytes) => bytes,
                Storage::Progressive { quant, blocks } => {
                    let mut bytes = vec![0; blocks.len() * 64];
                    for (i, block) in blocks.iter().enumerate() {
                        let mut coefficients = [0; 64];
                        for (k, &value) in block.iter().enumerate() {
                            if !(-1024..=1023).contains(&value) {
                                return Err(Wrong("invalid progressive JPEG coefficient"));
                            }
                            coefficients[transform::COLUMN[k]] = value * quant[k];
                        }
                        samples(&coefficients, &mut bytes, p.cols, i % p.cols, i / p.cols);
                    }
                    bytes
                }
            };
            let (dx, dy) = (horizontal / p.h, vertical / p.v);
            channels.push(Samples {
                stride: p.cols * 8,
                width: width.div_ceil(dx),
                height: height.div_ceil(dy),
                data,
                dx,
                dy,
            });
        }
        let mut rgb = vec![0; width * height * 3];
        let mut rows: [Vec<u8>; 4] = std::array::from_fn(|_| vec![0; width]);
        for (y, line) in rgb.chunks_exact_mut(width * 3).enumerate() {
            for (p, out) in channels.iter().zip(&mut rows) {
                p.row(y, out)
            }
            let [a, b, c, k] = &rows;
            match channels.len() {
                1 => {
                    for (pixel, &v) in line.as_chunks_mut::<3>().0.iter_mut().zip(a) {
                        pixel.fill(v)
                    }
                }
                3 if adobe == Some(0) || rgb_ids => {
                    for (x, pixel) in line.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        pixel.copy_from_slice(&[a[x], b[x], c[x]]);
                    }
                }
                3 => {
                    for (((pixel, &y), &u), &v) in
                        line.as_chunks_mut::<3>().0.iter_mut().zip(a).zip(b).zip(c)
                    {
                        pixel.copy_from_slice(&ycc(y, u, v));
                    }
                }
                4 => {
                    for (x, pixel) in line.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let inks = if adobe == Some(2) {
                            ycc(a[x], b[x], c[x]).map(|v| 255 - v)
                        } else {
                            [a[x], b[x], c[x]]
                        };
                        pixel.copy_from_slice(
                            &inks.map(|v| ((u16::from(v) * u16::from(k[x]) + 127) / 255) as u8),
                        );
                    }
                }
                _ => return Err(Wrong("invalid JPEG colour model")),
            }
        }
        Ok(Picture { width, height, rgb })
    }
}
