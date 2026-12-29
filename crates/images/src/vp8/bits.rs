// SPDX-License-Identifier: Apache-2.0
use super::tables::{AC, DC, MODES, TOKENS, UPDATES};
use crate::Wrong;

type Read<T> = Result<T, Wrong>;

// A VP8 partition is a separate arithmetic code. Normalize on demand,
// leaving the last symbol independent of trailing byte alignment.
pub(super) struct Bits<'a> {
    src: &'a [u8],
    bit: usize,
    range: u32,
    value: u32,
}

impl<'a> Bits<'a> {
    pub(super) fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            bit: 0,
            range: 255,
            value: 0,
        }
    }

    fn next(&mut self, p: u8) -> Read<bool> {
        if self.bit == 0 {
            self.value = *self.src.first().ok_or(Wrong("empty VP8 partition"))? as u32;
            // Each split and renormalization preserves value < range.
            // An invalid initial code would grow without bound on shifts.
            if self.value >= self.range {
                return Err(Wrong("VP8 code outside arithmetic interval"));
            }
            self.bit = 8;
        }
        while self.range < 128 {
            let byte = *self
                .src
                .get(self.bit >> 3)
                .ok_or(Wrong("short VP8 partition"))?;
            self.value = self.value * 2 + ((byte >> (7 - (self.bit & 7))) & 1) as u32;
            self.range *= 2;
            self.bit += 1;
        }
        let split = 1 + (((self.range - 1) * p as u32) >> 8);
        if self.value >= split {
            self.value -= split;
            self.range -= split;
            Ok(true)
        } else {
            self.range = split;
            Ok(false)
        }
    }

    fn number(&mut self, n: u8) -> Read<i32> {
        let mut value = 0;
        for _ in 0..n {
            value = 2 * value + i32::from(self.next(128)?);
        }
        Ok(value)
    }

    fn adjustment(&mut self, n: u8) -> Read<i32> {
        if !self.next(128)? {
            return Ok(0);
        }
        let value = self.number(n)?;
        Ok(if self.next(128)? { -value } else { value })
    }

    fn mode(&mut self, top: Mode, left: Mode) -> Read<Mode> {
        use Mode::*;
        let p = &MODES[top as usize * 10 + left as usize];
        Ok(if !self.next(p[0])? {
            Flat
        } else if !self.next(p[1])? {
            Gradient
        } else if !self.next(p[2])? {
            Vertical
        } else if !self.next(p[3])? {
            if !self.next(p[4])? {
                Horizontal
            } else if !self.next(p[5])? {
                DownRight
            } else {
                VerticalRight
            }
        } else if !self.next(p[6])? {
            DownLeft
        } else if !self.next(p[7])? {
            VerticalLeft
        } else if !self.next(p[8])? {
            HorizontalDown
        } else {
            HorizontalUp
        })
    }

    pub(super) fn prediction(
        &mut self,
        h: &Header,
        top: &mut [Mode; 4],
        left: &mut [Mode; 4],
    ) -> Read<Prediction> {
        use Mode::*;
        let segment = if let Some(p) = h.segment {
            let axis = self.next(p[0])? as usize;
            2 * axis + self.next(p[1 + axis])? as usize
        } else {
            0
        };
        let skip = match h.skip {
            Some(p) => self.next(p)?,
            None => false,
        };
        let y = if self.next(145)? {
            let mode = if self.next(156)? {
                if self.next(128)? {
                    Gradient
                } else {
                    Horizontal
                }
            } else if self.next(163)? {
                Vertical
            } else {
                Flat
            };
            left.fill(mode);
            top.fill(mode);
            Luma::Whole(mode)
        } else {
            let mut modes = [Flat; 16];
            for (row, l) in left.iter_mut().enumerate() {
                for (col, t) in top.iter_mut().enumerate() {
                    let mode = self.mode(*t, *l)?;
                    modes[4 * row + col] = mode;
                    *t = mode;
                    *l = mode;
                }
            }
            Luma::Split(modes)
        };
        let uv = if !self.next(142)? {
            Flat
        } else if !self.next(114)? {
            Vertical
        } else if !self.next(183)? {
            Horizontal
        } else {
            Gradient
        };
        Ok(Prediction {
            segment,
            skip,
            y,
            uv,
        })
    }

    pub(super) fn header(&mut self) -> Read<Header> {
        if self.next(128)? {
            return Err(Wrong("reserved VP8 color space"));
        }
        self.next(128)?; // Output clamping hint.
        let mut segment = None;
        let mut absolute = false;
        let mut quant = [0; 4];
        let mut strength = [0; 4];
        if self.next(128)? {
            let map = self.next(128)?;
            if self.next(128)? {
                absolute = self.next(128)?;
                for q in &mut quant {
                    *q = self.adjustment(7)?;
                }
                for s in &mut strength {
                    *s = self.adjustment(6)?;
                }
            }
            if map {
                let mut p = [255; 3];
                for x in &mut p {
                    if self.next(128)? {
                        *x = self.number(8)? as u8;
                    }
                }
                segment = Some(p);
            }
        }
        let simple = self.next(128)?;
        let level = self.number(6)?;
        let sharp = self.number(3)?;
        let mut delta = [0; 8];
        if self.next(128)? && self.next(128)? {
            for x in &mut delta {
                *x = self.adjustment(6)?;
            }
        }
        let partitions = 1 << self.number(2)?;
        let base = self.number(7)?;
        let dy = self.adjustment(4)?;
        let wy = self.adjustment(4)?;
        let wa = self.adjustment(4)?;
        let dc_uv = self.adjustment(4)?;
        let ac_uv = self.adjustment(4)?;
        let scales = quant.map(|v| {
            let q = v + if absolute { 0 } else { base };
            let index = |d: i32| (q + d).clamp(0, 127) as usize;
            [
                [DC[index(dy)], AC[index(0)]],
                [DC[index(wy)] * 2, (AC[index(wa)] * 155 / 100).max(8)],
                [DC[index(dc_uv)].min(132), AC[index(ac_uv)]],
            ]
        });
        let levels = strength.map(|s| {
            let whole = (s + if absolute { 0 } else { level }).clamp(0, 63) + delta[0];
            [whole.clamp(0, 63), (whole + delta[4]).clamp(0, 63)]
        });
        self.next(128)?; // Reuse across frames is irrelevant to stills.
        let mut weights = TOKENS;
        for (row, p) in weights.iter_mut().zip(UPDATES) {
            for (w, prob) in row.iter_mut().zip(p) {
                if self.next(prob)? {
                    *w = self.number(8)? as u8;
                }
            }
        }
        let skip = if self.next(128)? {
            Some(self.number(8)? as u8)
        } else {
            None
        };
        Ok(Header {
            segment,
            simple,
            sharp,
            levels,
            partitions,
            scales,
            weights,
            skip,
        })
    }

    fn magnitude(&mut self, p: &[u8; 11]) -> Read<i32> {
        if !self.next(p[2])? {
            return Ok(1);
        }
        if !self.next(p[3])? {
            return Ok(if !self.next(p[4])? {
                2
            } else {
                3 + self.next(p[5])? as i32
            });
        }
        let (base, extra): (i32, &[u8]) = if !self.next(p[6])? {
            if !self.next(p[7])? {
                (5, &[159])
            } else {
                (7, &[165, 145])
            }
        } else if !self.next(p[8])? {
            if !self.next(p[9])? {
                (11, &[173, 148, 140])
            } else {
                (19, &[176, 155, 140, 135])
            }
        } else if !self.next(p[10])? {
            (35, &[180, 157, 141, 134, 130])
        } else {
            (67, &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129])
        };
        let mut offset = 0;
        for &prob in extra {
            offset = 2 * offset + self.next(prob)? as i32;
        }
        Ok(base + offset)
    }

    pub(super) fn coefficients(
        &mut self,
        h: &Header,
        pred: &Prediction,
        plane: usize,
        above: &mut bool,
        left: &mut bool,
    ) -> Read<[i32; 16]> {
        let mut block = [0; 16];
        let mut context = *above as usize + *left as usize;
        *above = false;
        *left = false;
        if pred.skip {
            return Ok(block);
        }
        let factor = h.scales[pred.segment][if plane == 3 { 0 } else { plane }];
        let mut zero = false;
        const BAND: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];
        const SCAN: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
        for i in usize::from(plane == 0)..16 {
            let p = &h.weights[plane * 24 + BAND[i] * 3 + context];
            if !zero && !self.next(p[0])? {
                break;
            }
            zero = !self.next(p[1])?;
            if zero {
                context = 0;
                continue;
            }
            let value = self.magnitude(p)?;
            let signed = if self.next(128)? { -value } else { value };
            block[SCAN[i]] = (signed * factor[usize::from(i != 0)]) as i16 as i32;
            context = value.min(2) as usize;
            *above = true;
            *left = true;
        }
        Ok(block)
    }
}

pub(super) struct Header {
    segment: Option<[u8; 3]>,
    skip: Option<u8>,
    scales: [[[i32; 2]; 3]; 4],
    weights: [[u8; 11]; 96],
    pub simple: bool,
    pub sharp: i32,
    pub levels: [[i32; 2]; 4],
    pub partitions: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) enum Mode {
    #[default]
    Flat,
    Gradient,
    Vertical,
    Horizontal,
    DownLeft,
    DownRight,
    VerticalRight,
    VerticalLeft,
    HorizontalDown,
    HorizontalUp,
}

pub(super) enum Luma {
    Whole(Mode),
    Split([Mode; 16]),
}

pub(super) struct Prediction {
    pub segment: usize,
    pub skip: bool,
    pub y: Luma,
    pub uv: Mode,
}
