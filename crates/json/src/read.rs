// SPDX-License-Identifier: Apache-2.0
//! The reader. One pass over the bytes, no byte left over.

use crate::{Number, Object, Value};
use std::collections::HashSet;
use std::fmt;

/// Lists and objects inside each other: deeper ones are refused, or a request could end the program by its depth.
const DEEPEST: usize = 128;

/// The text is not JSON.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Broken {
    /// How many bytes were read before.
    pub at: usize,
    pub what: &'static str,
}

impl fmt::Display for Broken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "not JSON at byte {}: {}", self.at, self.what)
    }
}
impl std::error::Error for Broken {}

pub fn parse(bytes: &[u8]) -> Result<Value, Broken> {
    let text = std::str::from_utf8(bytes).map_err(|e| Broken { at: e.valid_up_to(), what: "not UTF-8" })?;
    let mut reader = Reader { text, at: 0 };
    let value = reader.value(0)?;
    reader.space();
    if reader.at < text.len() { Err(reader.broken("something stands behind the end")) } else { Ok(value) }
}

/// So many bytes stand in front of the first that is no plain text: a quotation mark, a backslash or a control sign. A long conversation is nearly all plain text, so it goes
/// eight bytes at a time.
fn plain(bytes: &[u8]) -> usize {
    const EACH: u64 = u64::MAX / 255;
    const TOP: u64 = EACH << 7;
    // Marks the top bit of every byte that is less than `n`, up to 128. Above the lowest it may mark some that are not.
    let less = |x: u64, n: u8| x.wrapping_sub(EACH * u64::from(n)) & !x & TOP;
    let is = |x: u64, sign: u8| less(x ^ (EACH * u64::from(sign)), 1);
    let eights = bytes.as_chunks::<8>().0;
    for (k, eight) in eights.iter().enumerate() {
        let x = u64::from_le_bytes(*eight);
        let found = is(x, b'"') | is(x, b'\\') | less(x, 0x20);
        if found != 0 {
            return 8 * k + found.trailing_zeros() as usize / 8;
        }
    }
    let rest = 8 * eights.len();
    rest + bytes[rest..].iter().take_while(|b| !matches!(b, b'"' | b'\\' | 0..=0x1f)).count()
}

struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl Reader<'_> {
    fn broken(&self, what: &'static str) -> Broken {
        Broken { at: self.at, what }
    }
    fn next(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }
    fn space(&mut self) {
        while let Some(b' ' | b'\n' | b'\r' | b'\t') = self.next() {
            self.at += 1;
        }
    }
    fn takes(&mut self, sign: u8) -> bool {
        let there = self.next() == Some(sign);
        self.at += usize::from(there);
        there
    }
    fn word(&mut self, word: &str, value: Value) -> Result<Value, Broken> {
        if !self.text[self.at..].starts_with(word) {
            return Err(self.broken("no such word"));
        }
        self.at += word.len();
        Ok(value)
    }

    fn value(&mut self, depth: usize) -> Result<Value, Broken> {
        self.space();
        if depth == DEEPEST && matches!(self.next(), Some(b'[' | b'{')) {
            return Err(self.broken("too many lists and objects inside each other"));
        }
        match self.next() {
            None => Err(self.broken("it ends where a value is wanted")),
            Some(b'n') => self.word("null", Value::Null),
            Some(b't') => self.word("true", Value::Bool(true)),
            Some(b'f') => self.word("false", Value::Bool(false)),
            Some(b'"') => Ok(Value::Text(self.string()?)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(b'[') => self.list(depth),
            Some(b'{') => self.object(depth),
            Some(_) => Err(self.broken("no value begins like this")),
        }
    }

    fn list(&mut self, depth: usize) -> Result<Value, Broken> {
        self.at += 1;
        let mut list = vec![];
        self.space();
        if self.takes(b']') {
            return Ok(Value::List(list));
        }
        loop {
            list.push(self.value(depth + 1)?);
            self.space();
            if self.takes(b']') {
                return Ok(Value::List(list));
            }
            if !self.takes(b',') {
                return Err(self.broken("`,` or `]` is wanted"));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, Broken> {
        self.at += 1;
        let mut object: Vec<(String, Value)> = vec![];
        self.space();
        if self.takes(b'}') {
            return Ok(Value::Object(Object(object)));
        }
        loop {
            self.space();
            if self.next() != Some(b'"') {
                return Err(self.broken("a name is wanted"));
            }
            let name = self.string()?;
            self.space();
            if !self.takes(b':') {
                return Err(self.broken("`:` is wanted"));
            }
            object.push((name, self.value(depth + 1)?));
            self.space();
            if self.takes(b'}') {
                break;
            }
            if !self.takes(b',') {
                return Err(self.broken("`,` or `}` is wanted"));
            }
        }
        let mut names = HashSet::with_capacity(object.len());
        if object.iter().any(|(name, _)| !names.insert(name.as_str())) {
            return Err(self.broken("a name stands twice in one object"));
        }
        Ok(Value::Object(Object(object)))
    }

    fn digits(&mut self) -> Result<(), Broken> {
        let from = self.at;
        while let Some(b'0'..=b'9') = self.next() {
            self.at += 1;
        }
        if self.at == from { Err(self.broken("a digit is wanted")) } else { Ok(()) }
    }

    fn number(&mut self) -> Result<Value, Broken> {
        let from = self.at;
        self.takes(b'-');
        if !self.takes(b'0') {
            self.digits()?;
        }
        if self.takes(b'.') {
            self.digits()?;
        }
        if self.takes(b'e') || self.takes(b'E') {
            let _sign = self.takes(b'+') || self.takes(b'-');
            self.digits()?;
        }
        Ok(Value::Number(Number(self.text[from..self.at].into())))
    }

    fn string(&mut self) -> Result<String, Broken> {
        self.at += 1;
        let mut out = String::new();
        loop {
            let rest = &self.text.as_bytes()[self.at..];
            let plain = plain(rest);
            if plain == rest.len() {
                return Err(self.broken("a text without an end"));
            }
            out.push_str(&self.text[self.at..self.at + plain]);
            self.at += plain;
            match rest[plain] {
                b'"' => {
                    self.at += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.at += 1;
                    out.push(self.escaped()?);
                }
                _ => return Err(self.broken("a control sign inside a text")),
            }
        }
    }

    fn escaped(&mut self) -> Result<char, Broken> {
        let sign = self.next().ok_or_else(|| self.broken("a text without an end"))?;
        self.at += 1;
        Ok(match sign {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let first = self.four()?;
                let code = if (0xd800..0xdc00).contains(&first) {
                    if !(self.takes(b'\\') && self.takes(b'u')) {
                        return Err(self.broken("half a sign: the other half is missing"));
                    }
                    let second = self.four()?;
                    if !(0xdc00..0xe000).contains(&second) {
                        return Err(self.broken("half a sign: the other half is missing"));
                    }
                    0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                } else {
                    first
                };
                char::from_u32(code).ok_or_else(|| self.broken("half a sign: the first half is missing"))?
            }
            _ => return Err(self.broken("no such escape")),
        })
    }

    fn four(&mut self) -> Result<u32, Broken> {
        let four = self.text.as_bytes().get(self.at..self.at + 4).filter(|four| four.iter().all(u8::is_ascii_hexdigit));
        let four = four.ok_or_else(|| self.broken("four hexadecimal digits are wanted"))?;
        self.at += 4;
        Ok(four.iter().fold(0, |sum, b| sum * 16 + (*b as char).to_digit(16).expect("checked above")))
    }
}

#[cfg(test)]
mod tests {
    use super::plain;

    /// Every byte at every place of a short text, each with every other in front of it and behind it.
    #[test]
    fn plain_text_ends_where_a_look_at_each_byte_says() {
        let ends = |b: u8| b == 34 || b == 92 || b < 32; // RFC 8259: quotation mark, reverse solidus, control characters
        for length in 0..20 {
            for at in 0..length {
                for byte in 0..=255u8 {
                    for beside in [0, 31, 32, 33, 34, 35, 91, 92, 93, 127, 128, 159, 255] {
                        let mut text = vec![b'a'; length];
                        text[at] = byte;
                        if at + 1 < length {
                            text[at + 1] = beside;
                        }
                        let want = text.iter().position(|b| ends(*b)).unwrap_or(length);
                        assert_eq!(plain(&text), want, "{text:?}");
                    }
                }
            }
        }
    }
}
