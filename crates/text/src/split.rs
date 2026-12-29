// SPDX-License-Identifier: Apache-2.0
//! Isolated splits in the order in the files. Work in offsets into the original UTF-8.

use crate::classes::{ASCII, RANGES};

const MUSE_0: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const QWEN4_0: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const DEEPSEEK41_0: &str = "\\p{N}{1,3}";
const DEEPSEEK41_1: &str = "[一-龥぀-ゟ゠-ヿ]+";
const DEEPSEEK41_2: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
const TEKKEN: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Split {
    MixedCase,
    Qwen,
    DeepSeek,
    Tekken,
}

impl Split {
    pub(crate) fn recognize(patterns: &[&str]) -> Option<Self> {
        match patterns {
            [MUSE_0] => Some(Self::MixedCase),
            [QWEN4_0] => Some(Self::Qwen),
            [DEEPSEEK41_0, DEEPSEEK41_1, DEEPSEEK41_2] => Some(Self::DeepSeek),
            [TEKKEN] => Some(Self::Tekken),
            _ => None,
        }
    }

    pub(crate) fn each<'a>(self, mut s: &'a str, mut take: impl FnMut(&'a str)) {
        if self == Self::DeepSeek {
            return deepseek(s, take);
        }
        while let Some(c) = first(s) {
            let n = if class(c) == NUMBER {
                match self {
                    Self::Qwen => c.len_utf8(),
                    Self::Tekken => {
                        // This pattern groups from the right. Count the run just once.
                        let count = s.chars().take_while(|&x| class(x) == NUMBER).count();
                        let mut left = count;
                        while left > 3 {
                            let group = (left - 1) % 3 + 1;
                            let p = width(s, group);
                            take(&s[..p]);
                            s = &s[p..];
                            left -= group;
                        }
                        width(s, left)
                    }
                    _ => s
                        .chars()
                        .take(3)
                        .take_while(|&x| class(x) == NUMBER)
                        .map(char::len_utf8)
                        .sum(),
                }
            } else {
                let n = if self == Self::Qwen {
                    qwen(s, c)
                } else {
                    mixed(s, c, self)
                };
                if n != 0 { n } else { marks_or_space(s, self) }
            };
            debug_assert!(n > 0);
            take(&s[..n]);
            s = &s[n..];
        }
    }
}

const UPPER: u8 = 1;
const LOWER: u8 = 2;
const BOTH: u8 = 3;
const MARK: u8 = 4;
const NUMBER: u8 = 5;
const SYMBOL: u8 = 6;

#[inline]
fn class(c: char) -> u8 {
    if c.is_ascii() {
        ASCII[c as usize]
    } else {
        let key = (c as u32) << 3 | 7;
        (RANGES[RANGES.partition_point(|&r| r <= key) - 1] & 7) as u8
    }
}

fn first(s: &str) -> Option<char> {
    s.chars().next()
}
fn width(s: &str, n: usize) -> usize {
    s.chars().take(n).map(char::len_utf8).sum()
}
fn run(s: &str, test: impl Fn(char) -> bool) -> usize {
    s.find(|c| !test(c)).unwrap_or(s.len())
}
fn line(c: char) -> bool {
    matches!(c, '\r' | '\n')
}
fn prefix(c: char) -> bool {
    !line(c) && !matches!(class(c), UPPER | LOWER | BOTH | NUMBER)
}

fn contraction(s: &str) -> usize {
    let Some(s) = s.strip_prefix('\'') else {
        return 0;
    };
    if s.starts_with('ſ') {
        return 3;
    }
    match s.as_bytes() {
        [b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D', ..] => 2,
        [b'r' | b'R' | b'v' | b'V', b'e' | b'E', ..] | [b'l' | b'L', b'l' | b'L', ..] => 3,
        _ => 0,
    }
}

fn qwen(s: &str, c: char) -> usize {
    let n = contraction(s);
    if n != 0 {
        return n;
    }
    letters(s, c, prefix(c))
}

fn letters(s: &str, c: char, leading: bool) -> usize {
    let start = if leading { c.len_utf8() } else { 0 };
    let n = run(&s[start..], |x| matches!(class(x), UPPER..=MARK));
    if n > 0 {
        start + n
    } else if class(c) == MARK {
        c.len_utf8()
    } else {
        0
    }
}

// The two alternatives overlap. Lo, Lm and marks can be in either half.
// The first alternative gives back the last such character if no lowercase follows.
fn capitals(s: &str) -> (usize, usize) {
    let mut i = 0;
    let mut shared = 0;
    while let Some(c) = first(&s[i..]) {
        match class(c) {
            UPPER => i += c.len_utf8(),
            BOTH | MARK => {
                i += c.len_utf8();
                shared = i;
            }
            LOWER => {
                let end = i + run(&s[i..], |x| matches!(class(x), LOWER..=MARK));
                return (end, end);
            }
            _ => break,
        }
    }
    (shared, i)
}

fn mixed(s: &str, c: char, kind: Split) -> usize {
    let lead = if prefix(c) { c.len_utf8() } else { 0 };
    let (first, second) = capitals(&s[lead..]);
    let n = if first > 0 {
        lead + first
    } else if class(c) == MARK {
        c.len_utf8()
    } else if second > 0 {
        lead + second
    } else {
        return 0;
    };
    if kind == Split::MixedCase {
        n + contraction(&s[n..])
    } else {
        n
    }
}

fn marks_or_space(s: &str, kind: Split) -> usize {
    let start = usize::from(s.starts_with(' '));
    let n = run(&s[start..], |x| match kind {
        Split::DeepSeek => class(x) == SYMBOL,
        Split::Qwen => !x.is_whitespace() && !matches!(class(x), UPPER..=NUMBER),
        _ => !x.is_whitespace() && !matches!(class(x), UPPER | LOWER | BOTH | NUMBER),
    });
    if n > 0 {
        let end = start + n;
        return end
            + run(&s[end..], |x| {
                line(x) || (x == '/' && matches!(kind, Split::MixedCase | Split::Tekken))
            });
    }
    let mut prev = 0;
    let mut end = 0;
    let mut last_line = 0;
    for c in s.chars().take_while(|x| x.is_whitespace()) {
        prev = end;
        end += c.len_utf8();
        if line(c) {
            last_line = end;
        }
    }
    if last_line > 0 {
        last_line
    } else if end < s.len() && prev > 0 {
        prev
    } else {
        end
    }
}

fn deepseek<'a>(mut s: &'a str, mut take: impl FnMut(&'a str)) {
    // A later Split may subdivide a previous match but cannot cross it.
    while let Some(c) = first(s) {
        let east = |c| matches!(c,'一'..='龥'|'\u{3040}'..='\u{30ff}');
        if class(c) == NUMBER {
            let n = s
                .chars()
                .take(3)
                .take_while(|&x| class(x) == NUMBER)
                .map(char::len_utf8)
                .sum();
            take(&s[..n]);
            s = &s[n..];
            continue;
        }
        let zone = east(c);
        let n = run(s, |x| class(x) != NUMBER && east(x) == zone);
        let mut part = &s[..n];
        let mut skipped = 0;
        while let Some(c) = first(&part[skipped..]) {
            let tail = &part[skipped..];
            let mut len = 0;
            if c.is_ascii_punctuation()
                && tail.as_bytes().get(1).is_some_and(u8::is_ascii_alphabetic)
            {
                len = 1 + run(&tail[1..], |x| x.is_ascii_alphabetic());
            }
            if len == 0 {
                len = letters(
                    tail,
                    c,
                    !line(c) && !matches!(class(c), UPPER | LOWER | BOTH | SYMBOL),
                );
            }
            if len == 0 {
                len = marks_or_space(tail, Split::DeepSeek);
            }
            if len == 0 {
                skipped += c.len_utf8();
                continue;
            }
            if skipped > 0 {
                take(&part[..skipped]);
            }
            take(&tail[..len]);
            part = &tail[len..];
            skipped = 0;
        }
        if skipped > 0 {
            take(part);
        }
        s = &s[n..];
    }
}
