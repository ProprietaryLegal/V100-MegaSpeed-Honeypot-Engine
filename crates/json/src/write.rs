// SPDX-License-Identifier: Apache-2.0
//! The writer: no spaces, signs beyond ASCII as they are.

use crate::Value;
use std::fmt::{self, Display, Write};

/// A text in quotation marks.
pub fn write_text(out: &mut impl Write, text: &str) -> fmt::Result {
    out.write_char('"')?;
    let mut from = 0;
    for (at, byte) in text.bytes().enumerate() {
        let sign = match byte {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            0x8 => "\\b",
            0xc => "\\f",
            0..=0x1f => "",
            _ => continue,
        };
        out.write_str(&text[from..at])?;
        if sign.is_empty() { write!(out, "\\u{byte:04x}")? } else { out.write_str(sign)? }
        from = at + 1;
    }
    out.write_str(&text[from..])?;
    out.write_char('"')
}

/// The digits of a whole number, at the end of `room`. Two at a time: a formatter takes several times as long.
pub(crate) fn digits(size: u64, room: &mut [u8; 20]) -> &[u8] {
    let (mut at, mut rest) = (room.len(), size);
    while rest >= 100 {
        at -= 2;
        let two = (rest % 100) as u8;
        room[at] = b'0' + two / 10;
        room[at + 1] = b'0' + two % 10;
        rest /= 100;
    }
    if rest >= 10 {
        at -= 1;
        room[at] = b'0' + (rest % 10) as u8;
        rest /= 10;
    }
    at -= 1;
    room[at] = b'0' + rest as u8;
    &room[at..]
}

/// A list of whole numbers, without a value for each of them: the words of a long conversation are a quarter of a million.
pub fn write_list(out: &mut String, numbers: impl ExactSizeIterator<Item = u32>) {
    let mut list = Vec::with_capacity(2 + 8 * numbers.len());
    list.push(b'[');
    for (k, number) in numbers.enumerate() {
        if k > 0 {
            list.push(b',');
        }
        list.extend_from_slice(digits(number.into(), &mut [0; 20]));
    }
    list.push(b']');
    out.push_str(std::str::from_utf8(&list).expect("digits and commas"));
}

/// A value and all that it holds.
fn write_value(out: &mut impl Write, value: &Value) -> fmt::Result {
    match value {
        Value::Null => out.write_str("null"),
        Value::Bool(yes) => out.write_str(if *yes { "true" } else { "false" }),
        Value::Number(number) => out.write_str(number.as_written()),
        Value::Text(text) => write_text(out, text),
        Value::List(list) => {
            out.write_char('[')?;
            for (k, value) in list.iter().enumerate() {
                if k > 0 {
                    out.write_char(',')?;
                }
                write_value(out, value)?;
            }
            out.write_char(']')
        }
        Value::Object(object) => {
            out.write_char('{')?;
            for (k, (name, value)) in object.0.iter().enumerate() {
                if k > 0 {
                    out.write_char(',')?;
                }
                write_text(out, name)?;
                out.write_char(':')?;
                write_value(out, value)?;
            }
            out.write_char('}')
        }
    }
}

impl Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_value(f, self)
    }
}

impl Value {
    /// The same as `to_string`, twice as fast for a long list: it goes straight into the text and not through a formatter.
    pub fn written(&self) -> String {
        let mut out = String::new();
        write_value(&mut out, self).expect("a string takes everything");
        out
    }
}
