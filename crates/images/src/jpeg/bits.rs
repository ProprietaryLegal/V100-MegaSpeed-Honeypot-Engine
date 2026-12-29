// SPDX-License-Identifier: Apache-2.0
use super::{Block, Read, Wrong, marker, take};

// T.81 Annex C assigns the shortest codes first, in increasing numeric order.
const LOOK: usize = 10;
pub(super) struct Code {
    short: [(u8, u8); 1 << LOOK],
    first: [usize; 17],
    end: [usize; 17],
    offset: [usize; 17],
    symbols: Vec<u8>,
}
impl Code {
    pub(super) fn new(data: &mut &[u8]) -> Read<Self> {
        let counts = take(data, 16)?;
        let n = counts.iter().map(|&v| v as usize).sum();
        if n == 0 || n > 256 {
            return Err(Wrong("invalid JPEG Huffman symbol count"));
        }
        let mut table = Self {
            short: [(0, 0); 1 << LOOK],
            first: [0; 17],
            end: [0; 17],
            offset: [0; 17],
            symbols: take(data, n)?.to_vec(),
        };
        let mut next = 0;
        let mut pos = 0;
        for len in 1..=16 {
            table.first[len] = next;
            table.offset[len] = pos;
            let end = next + counts[len - 1] as usize;
            if end >= 1 << len {
                return Err(Wrong("oversubscribed JPEG Huffman tree"));
            }
            table.end[len] = end;
            for code in next..end {
                if len <= LOOK {
                    let shift = LOOK - len;
                    table.short[code << shift..(code + 1) << shift]
                        .fill((table.symbols[pos], len as u8));
                }
                pos += 1;
            }
            next = end * 2;
        }
        Ok(table)
    }
}

pub(super) struct Bits<'a> {
    data: &'a [u8],
    word: u64,
    have: u8,
}

impl<'a> Bits<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            word: 0,
            have: 0,
        }
    }

    // Keep the next bit at the high end. If the next six bytes contain no FF
    // they can all be appended without looking for a marker between them.
    #[inline]
    fn fill(&mut self) {
        if let Some(chunk) = self.data.first_chunk::<8>() {
            let batch = u64::from_be_bytes(*chunk) & !65535;
            let check = !batch;
            if check.wrapping_sub(0x0101010101010101) & batch & 0x8080808080808080 == 0 {
                self.word |= batch >> self.have;
                self.have += 48;
                self.data = &self.data[6..];
                return;
            }
        }
        self.bytes();
    }

    #[inline(never)]
    fn bytes(&mut self) {
        while self.have <= 56 {
            let Some(&byte) = self.data.first() else {
                break;
            };
            if byte == 255 {
                if self.data.get(1) != Some(&0) {
                    break;
                }
                self.data = &self.data[2..];
            } else {
                self.data = &self.data[1..]
            }
            self.word |= (byte as u64) << (56 - self.have);
            self.have += 8;
        }
    }

    pub(super) fn finish(&self, eobs: usize) -> Read<&'a [u8]> {
        if eobs != 0 || self.have >= 8 || self.word.leading_ones() < self.have as u32 {
            return Err(Wrong("invalid JPEG scan padding or run"));
        }
        Ok(self.data)
    }

    pub(super) fn restart(&mut self, expected: u8, eobs: usize) -> Read<()> {
        self.finish(eobs)?;
        if marker(&mut self.data)? != expected {
            return Err(Wrong("wrong JPEG restart marker"));
        }
        self.word = 0;
        self.have = 0;
        Ok(())
    }

    #[inline]
    fn symbol(&mut self, table: &Code) -> Read<u8> {
        if self.have < 16 {
            self.fill()
        }
        let (sym, n) = table.short[(self.word >> (64 - LOOK)) as usize];
        if n == 0 {
            return self.long(table);
        }
        self.have = self.have.checked_sub(n).ok_or(Wrong("short JPEG code"))?;
        self.word <<= n;
        Ok(sym)
    }

    #[inline(never)]
    fn long(&mut self, table: &Code) -> Read<u8> {
        for len in LOOK + 1..=16.min(self.have as usize) {
            let bits = (self.word >> (64 - len)) as usize;
            if (table.first[len]..table.end[len]).contains(&bits) {
                self.word <<= len;
                self.have -= len as u8;
                return Ok(table.symbols[table.offset[len] + bits - table.first[len]]);
            }
        }
        Err(Wrong("invalid JPEG code"))
    }

    #[inline]
    pub(super) fn get(&mut self, n: u8) -> Read<i32> {
        if self.have < n {
            self.fill()
        }
        self.have = self
            .have
            .checked_sub(n)
            .ok_or(Wrong("short JPEG coefficient"))?;
        let value = (self.word >> (64 - n)) as i32;
        self.word <<= n;
        Ok(value)
    }

    #[inline]
    fn signed(&mut self, n: u8) -> Read<i32> {
        let value = self.get(n)?;
        Ok(if value < 1 << (n - 1) {
            value + 1 - (1 << n)
        } else {
            value
        })
    }

    pub(super) fn predict(&mut self, table: &Code, dc: &mut i32) -> Read<i32> {
        let n = self.symbol(table)?;
        if n > 11 {
            return Err(Wrong("oversized JPEG DC category"));
        }
        if n > 0 {
            *dc += self.signed(n)?;
            if !(-1024..=1023).contains(dc) {
                return Err(Wrong("invalid JPEG predictor"));
            }
        }
        Ok(*dc)
    }

    #[inline]
    pub(super) fn sequential(
        &mut self,
        table: &Code,
        block: &mut Block,
        quant: &Block,
    ) -> Read<()> {
        let mut k = 1;
        while k < 64 {
            let symbol = self.symbol(table)?;
            let size = symbol & 15;
            if size == 0 {
                match symbol {
                    0 => break,
                    240 if k <= 48 => k += 16,
                    _ => return Err(Wrong("invalid JPEG zero run")),
                }
            } else {
                k += (symbol >> 4) as usize;
                if size > 10 || k >= 64 {
                    return Err(Wrong("invalid JPEG AC coefficient"));
                }
                block[super::transform::COLUMN[k]] = self.signed(size)? * quant[k];
                k += 1;
            }
        }
        Ok(())
    }

    fn run(&mut self, bits: u8) -> Read<usize> {
        let extra = if bits == 0 {
            0
        } else {
            self.get(bits)? as usize
        };
        Ok((1usize << bits) + extra - 1)
    }

    pub(super) fn first(
        &mut self,
        table: &Code,
        band: &mut [i32],
        low: u8,
        eobs: &mut usize,
    ) -> Read<()> {
        if *eobs > 0 {
            *eobs -= 1;
            return Ok(());
        }
        let mut i = 0;
        while i < band.len() {
            let symbol = self.symbol(table)?;
            let (skip, size) = (symbol >> 4, symbol & 15);
            if size == 0 {
                if skip != 15 {
                    *eobs = self.run(skip)?;
                    break;
                }
                i += 16;
                if i > band.len() {
                    return Err(Wrong("JPEG zero run past band"));
                }
            } else {
                i += skip as usize;
                if size > 10 || i >= band.len() {
                    return Err(Wrong("invalid progressive JPEG coefficient"));
                }
                band[i] = self.signed(size)? << low;
                i += 1;
            }
        }
        Ok(())
    }

    pub(super) fn refine(
        &mut self,
        table: &Code,
        band: &mut [i32],
        low: u8,
        eobs: &mut usize,
    ) -> Read<()> {
        let step = 1 << low;
        let mut i = 0;
        // G.1.2.3 counts only zeros toward a skip. Every nonzero encountered
        // on the way, including after an EOB, consumes one correction bit.
        while i < band.len() && *eobs == 0 {
            let symbol = self.symbol(table)?;
            let mut gap = symbol >> 4;
            let value = match symbol & 15 {
                0 if gap != 15 => {
                    *eobs = self.run(gap)? + 1;
                    break;
                }
                0 => 0,
                1 => {
                    if self.get(1)? == 0 {
                        -step
                    } else {
                        step
                    }
                }
                _ => return Err(Wrong("invalid JPEG refinement")),
            };
            loop {
                let x = band.get_mut(i).ok_or(Wrong("JPEG refinement past band"))?;
                i += 1;
                if *x != 0 {
                    if self.get(1)? != 0 {
                        *x += x.signum() * step
                    }
                } else if gap == 0 {
                    *x = value;
                    break;
                } else {
                    gap -= 1
                }
            }
        }
        if *eobs > 0 {
            *eobs -= 1;
            for x in &mut band[i..] {
                if *x != 0 && self.get(1)? != 0 {
                    *x += x.signum() * step
                }
            }
        }
        Ok(())
    }
}
