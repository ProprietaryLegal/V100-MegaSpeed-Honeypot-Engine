// SPDX-License-Identifier: Apache-2.0
//! RFC 1950 and 1951. The caller supplies the exact decompressed length.
use crate::Wrong;

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    #[inline]
    fn peek(&self) -> u32 {
        let bytes = &self.data[self.pos / 8..];
        let mut word = [0; 4];
        let n = bytes.len().min(4);
        word[..n].copy_from_slice(&bytes[..n]);
        u32::from_le_bytes(word) >> (self.pos & 7)
    }
    #[inline]
    fn skip(&mut self, n: usize) -> Result<(), Wrong> {
        self.pos += n;
        if self.pos > self.data.len() * 8 {
            return Err(Wrong("truncated deflate bits"));
        }
        Ok(())
    }
    #[inline]
    fn read(&mut self, n: usize) -> Result<usize, Wrong> {
        let bits = self.peek() as usize & ((1 << n) - 1);
        self.skip(n)?;
        Ok(bits)
    }
}

// An entry holds the symbol above its four-bit code length. Short codes
// occupy all their suffixes, so even a final partial word is readable.
struct Tree {
    table: Vec<u16>,
    mask: usize,
}
impl Tree {
    fn build(lengths: &[u8], complete: bool) -> Result<Self, Wrong> {
        let mut counts = [0usize; 16];
        for &len in lengths {
            if len != 0 {
                counts[len as usize] += 1
            }
        }
        let bits = *lengths
            .iter()
            .max()
            .ok_or(Wrong("empty deflate alphabet"))? as usize;
        let mut start = [0usize; 16];
        for k in 1..=bits {
            start[k] = (start[k - 1] + counts[k - 1]) * 2;
            if start[k] + counts[k] > 1 << k {
                return Err(Wrong("overfull deflate tree"));
            }
        }
        if (complete || bits > 1) && start[bits] + counts[bits] != 1 << bits {
            return Err(Wrong("incomplete deflate tree"));
        }
        let mut table = vec![0; 1 << bits];
        for (sym, &len) in lengths.iter().enumerate() {
            let k = len as usize;
            if k == 0 {
                continue;
            }
            let rev = start[k].reverse_bits() >> (usize::BITS as usize - k);
            start[k] += 1;
            for slot in table[rev..].iter_mut().step_by(1 << k) {
                *slot = (sym as u16) << 4 | u16::from(len);
            }
        }
        Ok(Self {
            table,
            mask: (1 << bits) - 1,
        })
    }
    #[inline]
    fn symbol(&self, b: &mut Bits) -> Result<usize, Wrong> {
        let entry = self.table[b.peek() as usize & self.mask];
        if entry == 0 {
            return Err(Wrong("unknown deflate code"));
        }
        b.skip((entry & 15) as usize)?;
        Ok((entry >> 4) as usize)
    }
}

fn dynamic(b: &mut Bits) -> Result<(Tree, Tree), Wrong> {
    let literals = b.read(5)? + 257;
    let distances = b.read(5)? + 1;
    if literals > 286 || distances > 32 {
        return Err(Wrong("deflate alphabet too large"));
    }
    let mut code = [0; 19];
    for &i in [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ]
    .iter()
    .take(b.read(4)? + 4)
    {
        code[i] = b.read(3)? as u8;
    }
    let alphabet = Tree::build(&code, true)?;
    let mut lengths = Vec::with_capacity(literals + distances);
    while lengths.len() < literals + distances {
        let (value, n) = match alphabet.symbol(b)? {
            16 => (
                *lengths.last().ok_or(Wrong("no length to repeat"))?,
                3 + b.read(2)?,
            ),
            17 => (0, 3 + b.read(3)?),
            18 => (0, 11 + b.read(7)?),
            v => (v as u8, 1),
        };
        if lengths.len() + n > literals + distances {
            return Err(Wrong("deflate repeat overruns alphabet"));
        }
        lengths.resize(lengths.len() + n, value);
    }
    if lengths[256] == 0 {
        return Err(Wrong("no end of block"));
    }
    Ok((
        Tree::build(&lengths[..literals], false)?,
        Tree::build(&lengths[literals..], false)?,
    ))
}
fn fixed() -> Result<(Tree, Tree), Wrong> {
    let mut sizes = [8; 288];
    sizes[144..256].fill(9);
    sizes[256..280].fill(7);
    Ok((Tree::build(&sizes, true)?, Tree::build(&[5; 32], true)?))
}

fn compressed(
    b: &mut Bits,
    (lit, dist): &(Tree, Tree),
    out: &mut [u8],
    at: &mut usize,
    window: usize,
) -> Result<(), Wrong> {
    loop {
        let sym = lit.symbol(b)?;
        let len = match sym {
            0..=255 => {
                *out.get_mut(*at).ok_or(Wrong("extra literal"))? = sym as u8;
                *at += 1;
                continue;
            }
            256 => return Ok(()),
            257..=264 => sym - 254,
            265..=284 => {
                let k = (sym - 261) / 4;
                3 + ((4 + (sym - 265) % 4) << k) + b.read(k)?
            }
            285 => 258,
            _ => return Err(Wrong("reserved deflate length")),
        };
        let distance = match dist.symbol(b)? {
            d @ 0..=3 => d + 1,
            d @ 4..=29 => {
                let k = d / 2 - 1;
                1 + ((2 + d % 2) << k) + b.read(k)?
            }
            _ => return Err(Wrong("reserved deflate distance")),
        };
        if distance > *at || distance > window || *at + len > out.len() {
            return Err(Wrong("invalid deflate copy"));
        }
        let start = *at - distance;
        if distance == 1 {
            let value = out[start];
            out[*at..*at + len].fill(value);
        } else {
            let mut done = 0;
            while done < len {
                let take = (distance + done).min(len - done);
                out.copy_within(start..start + take, *at + done);
                done += take;
            }
        }
        *at += len;
    }
}
pub(super) fn unpack(z: &[u8], size: usize) -> Result<Vec<u8>, Wrong> {
    if z.len() < 6
        || z[0] & 15 != 8
        || z[0] > 0x78
        || z[1] & 32 != 0
        || !u16::from_be_bytes([z[0], z[1]]).is_multiple_of(31)
    {
        return Err(Wrong("invalid zlib header"));
    }
    let mut b = Bits {
        data: &z[2..z.len() - 4],
        pos: 0,
    };
    let window = 256 << (z[0] >> 4);
    let mut out = vec![0; size];
    let mut at = 0;
    let mut fixed_codes = None;
    loop {
        let last = b.read(1)?;
        match b.read(2)? {
            0 => {
                b.skip((8 - b.pos % 8) % 8)?;
                let n = b.read(16)?;
                if n ^ b.read(16)? != 65535 || at + n > size {
                    return Err(Wrong("invalid stored length"));
                }
                let i = b.pos / 8;
                b.skip(n * 8)?;
                out[at..at + n].copy_from_slice(&b.data[i..i + n]);
                at += n;
            }
            1 => {
                let codes = fixed_codes
                    .get_or_insert_with(fixed)
                    .as_ref()
                    .map_err(|e| *e)?;
                compressed(&mut b, codes, &mut out, &mut at, window)?;
            }
            2 => {
                let codes = dynamic(&mut b)?;
                compressed(&mut b, &codes, &mut out, &mut at, window)?;
            }
            _ => return Err(Wrong("reserved deflate block")),
        }
        if last != 0 {
            break;
        }
    }
    if b.pos.div_ceil(8) != b.data.len() || at != size {
        return Err(Wrong("incorrect zlib data length"));
    }
    let (mut a, mut sum) = (1u32, 0u32);
    for chunk in out.chunks(5552) {
        for &x in chunk {
            a += u32::from(x);
            sum += a
        }
        a %= 65521;
        sum %= 65521;
    }
    if ((sum << 16) | a).to_be_bytes() != z[z.len() - 4..] {
        return Err(Wrong("zlib checksum mismatch"));
    }
    Ok(out)
}
