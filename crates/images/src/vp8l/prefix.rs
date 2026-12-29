// SPDX-License-Identifier: Apache-2.0
//! RFC 9649 §3.7. Read fixed fields low bit first and canonical codes high bit first.
use crate::Wrong;

pub(super) struct Bits<'a> {
    data: &'a [u8],
    buffered: u32,
    valid: usize,
}

impl<'a> Bits<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            buffered: 0,
            valid: 0,
        }
    }

    pub(super) fn has(&self, bits: usize) -> bool {
        self.data.len() >= bits.saturating_sub(self.valid).div_ceil(8)
    }

    // A lookup near the end may need fewer bits than the table width. Only
    // consume checks that the bits actually used were present in the file.
    #[inline]
    fn peek(&mut self, width: usize) -> u32 {
        while self.valid < width {
            let Some((&next, tail)) = self.data.split_first() else {
                break;
            };
            self.data = tail;
            self.buffered |= u32::from(next) << self.valid;
            self.valid += 8;
        }
        self.buffered & ((1 << width) - 1)
    }

    #[inline]
    fn consume(&mut self, width: usize) -> Result<(), Wrong> {
        self.valid = self
            .valid
            .checked_sub(width)
            .ok_or(Wrong("short VP8L bit stream"))?;
        self.buffered >>= width;
        Ok(())
    }

    #[inline]
    pub(super) fn take(&mut self, width: usize) -> Result<usize, Wrong> {
        let value = self.peek(width);
        self.consume(width)?;
        Ok(value as usize)
    }

    pub(super) fn expand(&mut self, symbol: usize) -> Result<usize, Wrong> {
        if symbol < 4 {
            return Ok(symbol + 1);
        }
        let bits = symbol / 2 - 1;
        Ok(((2 + symbol % 2) << bits) + self.take(bits)? + 1)
    }
}

pub(super) enum Prefix {
    Sole(usize),
    Many(Box<Codes>),
}

pub(super) struct Codes {
    width: usize,
    // Symbols occupy 12 bits (largest alphabet 2328). Length zero means
    // the code exceeds 8 bits and we need to look it up by length.
    short: Box<[u16]>,
    long: Box<[u16]>,
    ranges: [(u16, u16); 7],
}

impl Prefix {
    fn build(lengths: &[u8]) -> Result<Self, Wrong> {
        let mut counts = [0usize; 16];
        for &len in lengths {
            counts[len as usize] += 1;
        }
        if counts[1] == 1 && counts[0] + 1 == lengths.len() {
            let sole = lengths
                .iter()
                .position(|&n| n == 1)
                .ok_or(Wrong("missing VP8L symbol"))?;
            return Ok(Self::Sole(sole));
        }

        let mut codes = [0usize; 16];
        let mut next = 0;
        for depth in 1..=15 {
            next *= 2;
            codes[depth] = next;
            next += counts[depth];
            if next > 1 << depth {
                return Err(Wrong("oversubscribed VP8L tree"));
            }
        }
        if next != 1 << 15 {
            return Err(Wrong("incomplete VP8L tree"));
        }

        let width = usize::from(*lengths.iter().max().unwrap_or(&0)).min(8);
        let mut short = vec![0; 1 << width];
        let mut long = vec![0; counts[9..].iter().sum()];
        let mut ranges = [(0, 0); 7];
        let mut offsets = [0; 16];
        let mut start = 0;
        for depth in 9..=15 {
            offsets[depth] = start;
            ranges[depth - 9] = (codes[depth] as u16, start as u16);
            start += counts[depth];
        }
        for (symbol, &length) in lengths.iter().enumerate() {
            let depth = usize::from(length);
            if depth == 0 {
                continue;
            }
            if depth <= 8 {
                let bits = codes[depth].reverse_bits() >> (usize::BITS as usize - depth);
                for entry in short[bits..].iter_mut().step_by(1 << depth) {
                    *entry = (u16::from(length) << 12) | (symbol as u16);
                }
            } else {
                long[offsets[depth]] = symbol as u16;
                offsets[depth] += 1;
            }
            codes[depth] += 1;
        }
        Ok(Self::Many(Box::new(Codes {
            width,
            short: short.into_boxed_slice(),
            long: long.into_boxed_slice(),
            ranges,
        })))
    }

    pub(super) fn parse(bits: &mut Bits<'_>, alphabet: usize) -> Result<Self, Wrong> {
        let mut lengths = [0u8; 280 + 2048];
        let lengths = &mut lengths[..alphabet];
        if bits.take(1)? != 0 {
            let count = 1 + bits.take(1)?;
            let initial = 1 + bits.take(1)? * 7;
            for index in 0..count {
                let symbol = bits.take(if index == 0 { initial } else { 8 })?;
                *lengths
                    .get_mut(symbol)
                    .ok_or(Wrong("VP8L symbol out of range"))? = 1;
                if count == 1 {
                    return Ok(Self::Sole(symbol));
                }
            }
        } else {
            let mut sizes = [0; 19];
            let order = [
                17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            ];
            for &index in &order[..4 + bits.take(4)?] {
                sizes[index] = bits.take(3)? as u8;
            }
            let tree = Self::build(&sizes)?;
            let commands = if bits.take(1)? == 0 {
                alphabet
            } else {
                let n = 2 + 2 * bits.take(3)?;
                let size = 2 + bits.take(n)?;
                if size > alphabet {
                    return Err(Wrong("too many VP8L lengths"));
                }
                size
            };
            let mut previous = 8;
            let mut at = 0;
            for _ in 0..commands {
                if at == alphabet {
                    break;
                }
                let (size, run) = match tree.read(bits)? {
                    16 => (previous, 3 + bits.take(2)?),
                    17 => (0, 3 + bits.take(3)?),
                    18 => (0, 11 + bits.take(7)?),
                    n => (n as u8, 1),
                };
                if size != 0 {
                    previous = size;
                }
                lengths
                    .get_mut(at..at + run)
                    .ok_or(Wrong("VP8L length run exceeds alphabet"))?
                    .fill(size);
                at += run;
            }
        }
        Self::build(lengths)
    }

    #[inline]
    pub(super) fn read(&self, bits: &mut Bits<'_>) -> Result<usize, Wrong> {
        let table = match self {
            Self::Sole(value) => return Ok(*value),
            Self::Many(table) => table,
        };
        let entry = table.short[bits.peek(table.width) as usize];
        if entry != 0 {
            bits.consume(usize::from(entry >> 12))?;
            return Ok(usize::from(entry & 4095));
        }
        let high = bits.peek(15).reverse_bits();
        for (i, &(first, start)) in table.ranges.iter().enumerate() {
            let depth = 9 + i;
            let prefix = high >> (32 - depth);
            let end = table
                .ranges
                .get(i + 1)
                .map_or(table.long.len(), |pair| pair.1 as usize);
            if let Some(index) = prefix.checked_sub(u32::from(first)) {
                let offset = usize::from(start) + index as usize;
                if offset < end {
                    bits.consume(depth)?;
                    return Ok(usize::from(table.long[offset]));
                }
            }
        }
        Err(Wrong("invalid VP8L prefix"))
    }
}
