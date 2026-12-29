// SPDX-License-Identifier: Apache-2.0
//! Inkling writes a JSON envelope with name first, then an object of arguments.
//! Stream just that object, counting braces only outside JSON strings.

use super::{Calls, Piece, envelope::Step};
use json::Value;

pub(super) enum Invoke {
    Prefix(String),
    Args {
        depth: usize,
        quoted: bool,
        escape: bool,
        body: String,
    },
    Closing,
    Broken,
}

impl Invoke {
    pub(super) fn new(speaker: String) -> Self {
        Self::Prefix(speaker)
    }

    pub(super) fn step(&mut self, s: &mut String, calls: &mut Calls, out: &mut Vec<Piece>) -> Step {
        match self {
            Self::Prefix(speaker) => {
                let mut quoted = false;
                let mut escape = false;
                let mut open = false;
                let mut start = None;
                for (i, c) in s.char_indices() {
                    match c {
                        _ if escape => escape = false,
                        '\\' if quoted => escape = true,
                        '"' => quoted = !quoted,
                        '{' if !quoted && open => {
                            start = Some(i);
                            break;
                        }
                        '{' if !quoted => open = true,
                        _ => (),
                    }
                }
                let Some(i) = start else { return Step::More };
                let Some(name) = parsed_name(&s[..i]) else {
                    *self = Self::Broken;
                    return Step::Again;
                };
                if !speaker.is_empty() && speaker != &name {
                    *self = Self::Broken;
                    return Step::Again;
                }
                calls.begin(&name, out);
                s.drain(..i);
                *self = Self::Args {
                    depth: 0,
                    quoted: false,
                    escape: false,
                    body: String::new(),
                };
            }
            Self::Args {
                depth,
                quoted,
                escape,
                body,
            } => {
                let mut end = s.len();
                for (i, c) in s.char_indices() {
                    match c {
                        _ if *escape => *escape = false,
                        '\\' if *quoted => *escape = true,
                        '"' => *quoted = !*quoted,
                        '{' if !*quoted => *depth += 1,
                        '}' if !*quoted => {
                            *depth -= 1;
                            if *depth == 0 {
                                end = i + 1;
                                break;
                            }
                        }
                        _ => (),
                    }
                }
                let part: String = s.drain(..end).collect();
                body.push_str(&part);
                out.push(Piece::Arguments(part));
                if *depth == 0 {
                    *self = if matches!(json::parse(body.as_bytes()), Ok(Value::Object(_))) {
                        Self::Closing
                    } else {
                        Self::Broken
                    };
                }
            }
            Self::Closing => {
                s.drain(..s.len() - s.trim_start().len());
                if s.is_empty() {
                    return Step::More;
                }
                if s.starts_with('}') {
                    s.drain(..1);
                    out.push(Piece::CallEnds);
                    return Step::End;
                }
                *self = Self::Broken;
            }
            Self::Broken => {
                let Some(i) = s.find("<|end_message|>") else {
                    return Step::More;
                };
                s.drain(..i);
                return Step::End;
            }
        }
        Step::Again
    }
}

fn parsed_name(prefix: &str) -> Option<String> {
    let Value::Object(obj) = json::parse(format!("{prefix}null}}").as_bytes()).ok()? else {
        return None;
    };
    if obj.get("args") != Some(&Value::Null) {
        return None;
    }
    let Value::Text(name) = obj.get("name")? else {
        return None;
    };
    Some(name.clone())
}
