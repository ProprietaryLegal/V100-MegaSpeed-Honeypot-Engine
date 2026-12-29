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

impl Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Null => f.write_str("null"),
            Value::Bool(yes) => write!(f, "{yes}"),
            Value::Number(number) => f.write_str(number.as_written()),
            Value::Text(text) => write_text(f, text),
            Value::List(list) => {
                f.write_char('[')?;
                for (k, value) in list.iter().enumerate() {
                    if k > 0 {
                        f.write_char(',')?;
                    }
                    value.fmt(f)?;
                }
                f.write_char(']')
            }
            Value::Object(object) => {
                f.write_char('{')?;
                for (k, (name, value)) in object.0.iter().enumerate() {
                    if k > 0 {
                        f.write_char(',')?;
                    }
                    write_text(f, name)?;
                    f.write_char(':')?;
                    value.fmt(f)?;
                }
                f.write_char('}')
            }
        }
    }
}
