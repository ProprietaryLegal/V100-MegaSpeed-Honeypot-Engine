// SPDX-License-Identifier: Apache-2.0
//! A token may stop in the middle of UTF-8 or a JSON escape. The interval
//! tells a literal or a pattern whether any completion could match.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub(crate) enum Decode {
    #[default]
    Ready,
    Utf8 {
        bits: u32,
        remaining: u8,
        min: u32,
    },
    Escape,
    Hex {
        bits: u32,
        left: u8,
        high: Option<u32>,
    },
    Pair(u32),
    Low(u32),
}
pub(crate) enum Read {
    Char(char),
    Pending(u32, u32),
    Quote,
}
impl Decode {
    pub fn ready(self) -> bool {
        matches!(self, Self::Ready)
    }
    pub fn read(&mut self, b: u8, json: bool) -> Option<Read> {
        use Decode::*;
        use Read::*;
        let complete = |s: &mut Self, n| {
            *s = Ready;
            char::from_u32(n).map(Char)
        };
        let utf = |s: &mut Self, bits: u32, remaining: u8, min: u32| {
            if remaining == 0 {
                return if bits >= min { complete(s, bits) } else { None };
            }
            let lo = (bits << (remaining * 6)).max(min);
            let hi = (((bits + 1) << (remaining * 6)) - 1).min(0x10ffff);
            if lo > hi || lo >= 0xd800 && hi < 0xe000 {
                return None;
            }
            *s = Utf8 {
                bits,
                remaining,
                min,
            };
            Some(Pending(lo, hi))
        };
        match *self {
            Ready => match b {
                b'"' if json => Some(Quote),
                b'\\' if json => {
                    *self = Escape;
                    Some(Pending(0, 0x10ffff))
                }
                0..=31 if json => None,
                0..=127 => Some(Char(b as char)),
                0xc2..=0xdf => utf(self, (b & 31) as u32, 1, 128),
                0xe0..=0xef => utf(self, (b & 15) as u32, 2, 2048),
                0xf0..=0xf4 => utf(self, (b & 7) as u32, 3, 65536),
                _ => None,
            },
            Utf8 {
                bits,
                remaining,
                min,
            } if b & 0xc0 == 0x80 => utf(self, bits * 64 + (b & 63) as u32, remaining - 1, min),
            Escape => {
                if b == b'u' {
                    *self = Hex {
                        bits: 0,
                        left: 4,
                        high: None,
                    };
                    return Some(Pending(0, 0x10ffff));
                }
                let c = match b {
                    b'"' | b'/' | b'\\' => b,
                    b'n' => 10,
                    b't' => 9,
                    b'r' => 13,
                    b'b' => 8,
                    b'f' => 12,
                    _ => return None,
                };
                complete(self, c as u32)
            }
            Hex { bits, left, high } => {
                let bits = bits * 16 + (b as char).to_digit(16)?;
                let left = left - 1;
                let lo = bits << (left * 4);
                let hi = ((bits + 1) << (left * 4)) - 1;
                *self = Hex { bits, left, high };
                if let Some(base) = high {
                    if hi < 0xdc00 || lo > 0xdfff {
                        return None;
                    }
                    if left == 0 {
                        return complete(self, base + lo - 0xdc00);
                    }
                    return Some(Pending(
                        base + lo.max(0xdc00) - 0xdc00,
                        base + hi.min(0xdfff) - 0xdc00,
                    ));
                }
                if lo >= 0xdc00 && hi <= 0xdfff {
                    return None;
                }
                if lo >= 0xd800 && hi < 0xdc00 {
                    let base = 0x10000 + (lo - 0xd800) * 1024;
                    if left == 0 {
                        *self = Pair(base)
                    }
                    return Some(Pending(base, base + (hi - lo + 1) * 1024 - 1));
                }
                if left == 0 {
                    return complete(self, bits);
                }
                Some(Pending(
                    lo,
                    if lo <= 0xd800 && hi >= 0xd800 {
                        0x10ffff
                    } else {
                        hi
                    },
                ))
            }
            Pair(base) if b == b'\\' => {
                *self = Low(base);
                Some(Pending(base, base + 1023))
            }
            Low(base) if b == b'u' => {
                *self = Hex {
                    bits: 0,
                    left: 4,
                    high: Some(base),
                };
                Some(Pending(base, base + 1023))
            }
            _ => None,
        }
    }
}
