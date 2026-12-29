// SPDX-License-Identifier: Apache-2.0
//! ATEM is not XML. Only names are entity-escaped. A literal parameter closing
//! tag in the payload is data unless another parameter or the invoke end follows.

use super::{Calls, Piece, envelope::Step};
use json::Value;

const INVOKE: &str = "<atem:invoke";
const PARAM: &str = "<atem:parameter";
const END_PARAM: &str = "</atem:parameter>";
const END_INVOKE: &str = "</atem:invoke>";
const END: &str = "</atem:function_calls>";

pub(super) enum Atem {
    Between,
    InCall { tool: String, first: bool },
    Parameter { tool: String, value: Payload },
    Broken,
}

impl Atem {
    pub(super) fn new() -> Self {
        Self::Between
    }

    pub(super) fn step(&mut self, s: &mut String, calls: &mut Calls, out: &mut Vec<Piece>) -> Step {
        if !matches!(self, Self::Parameter { .. }) {
            s.drain(..s.len() - s.trim_start().len());
        }
        match self {
            Self::Between => {
                if s.starts_with(END) {
                    s.drain(..END.len());
                    return Step::End;
                }
                let Some(i) = s.find('>') else {
                    return Step::More;
                };
                let name = attribute(&s[..i], INVOKE);
                s.drain(..=i);
                if let Some(name) = name {
                    let tool = calls.begin(&name, out);
                    out.push(Piece::Arguments("{".into()));
                    *self = Self::InCall { tool, first: true };
                } else {
                    *self = Self::Broken;
                }
            }
            Self::InCall { tool, first } => {
                if s.starts_with(END_INVOKE) {
                    s.drain(..END_INVOKE.len());
                    out.push(Piece::Arguments("}".into()));
                    out.push(Piece::CallEnds);
                    *self = Self::Between;
                } else {
                    let Some(i) = s.find('>') else {
                        return Step::More;
                    };
                    let key = attribute(&s[..i], PARAM);
                    if let Some(key) = key {
                        s.drain(..=i);
                        let mut fragment = if *first {
                            String::new()
                        } else {
                            String::from(",")
                        };
                        json::write_text(&mut fragment, &key).unwrap();
                        fragment.push(':');
                        let value = if is_string(calls, tool, &key) {
                            fragment.push('"');
                            Payload::String
                        } else {
                            Payload::ScalarOrJson { search: 0 }
                        };
                        out.push(Piece::Arguments(fragment));
                        *self = Self::Parameter {
                            tool: std::mem::take(tool),
                            value,
                        };
                    } else {
                        *self = Self::Broken;
                    }
                }
            }
            Self::Parameter { tool, value } => {
                if !value.consume(s, out) {
                    return Step::More;
                }
                *self = Self::InCall {
                    tool: std::mem::take(tool),
                    first: false,
                };
            }
            Self::Broken => {
                let Some(i) = s.find(END) else {
                    return Step::More;
                };
                s.drain(..i + END.len());
                return Step::End;
            }
        }
        Step::Again
    }
}

pub(super) enum Payload {
    String,
    ScalarOrJson { search: usize },
}

impl Payload {
    fn consume(&mut self, s: &mut String, out: &mut Vec<Piece>) -> bool {
        let from = match self {
            Self::String => 0,
            Self::ScalarOrJson { search } => *search,
        };
        let (n, closed) = boundary(s, from);
        let mut piece = String::new();
        match self {
            Self::String => {
                json::write_text(&mut piece, &s[..n]).unwrap();
                piece.remove(0);
                if !closed {
                    piece.pop();
                }
            }
            Self::ScalarOrJson { search } => {
                if !closed {
                    *search = n;
                    return false;
                }
                let raw = &s[..n];
                match json::parse(raw.as_bytes()) {
                    Ok(v) if !matches!(v, Value::Text(_)) => piece = v.to_string(),
                    _ => json::write_text(&mut piece, raw).unwrap(),
                }
            }
        }
        if !piece.is_empty() {
            out.push(Piece::Arguments(piece));
        }
        s.drain(..if closed { n + END_PARAM.len() } else { n });
        closed
    }
}

fn boundary(s: &str, mut from: usize) -> (usize, bool) {
    while let Some(offset) = s[from..].find(END_PARAM) {
        let i = from + offset;
        from = i + END_PARAM.len();
        let next = s[from..].trim_start();
        if next.starts_with(END_INVOKE) || next.starts_with(PARAM) {
            return (i, true);
        }
        if END_INVOKE.starts_with(next) || PARAM.starts_with(next) {
            return (i, false);
        }
    }
    (
        s.len() - super::overlap(s, std::iter::once(END_PARAM)),
        false,
    )
}

fn is_string(calls: &Calls, tool: &str, key: &str) -> bool {
    let Some(Value::Object(properties)) = calls
        .tools
        .iter()
        .find(|t| t.name == tool)
        .and_then(|t| t.parameters.get("properties"))
    else {
        return false;
    };
    properties.get(key).is_some_and(string_parameter)
}

fn string_parameter(schema: &Value) -> bool {
    let Value::Object(obj) = schema else {
        return false;
    };
    match obj.get("type") {
        Some(Value::Text(t)) => t == "string",
        Some(Value::List(options)) => options
            .iter()
            .any(|v| matches!(v,Value::Text(t) if t=="string")),
        _ => {
            matches!(obj.get("enum"),Some(Value::List(v)) if v.iter().all(|x|matches!(x,Value::Text(_))))
        }
    }
}

fn attribute(tag: &str, prefix: &str) -> Option<String> {
    let text = tag
        .strip_prefix(prefix)?
        .trim()
        .strip_prefix("name")?
        .trim_start()
        .strip_prefix('=')?
        .trim();
    let quote = text.chars().next()?;
    if !matches!(quote, '\'' | '"') {
        return None;
    }
    let name = text[1..].strip_suffix(quote)?;
    if name.is_empty() {
        return None;
    }
    Some(
        name.replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&"),
    )
}
