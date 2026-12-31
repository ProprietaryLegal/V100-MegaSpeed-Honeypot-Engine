// SPDX-License-Identifier: Apache-2.0
//! Inkling writes a JSON envelope with name first, then an object of arguments.
//! Stream just that object, counting braces only outside JSON strings.

use super::{Calls, Piece, envelope::Step};
use json::Value;

const END_MESSAGE: &str = "<|end_message|>";

/// Counts the braces of a JSON object, so its end is found while it comes and each character is looked at once. Within quotes a brace is text.
#[derive(Default)]
pub(super) struct Braces {
    depth: usize,
    quoted: bool,
    escape: bool,
}

impl Braces {
    /// True for the brace that closes the object.
    pub(super) fn closes(&mut self, c: char) -> bool {
        match c {
            _ if self.escape => self.escape = false,
            '\\' if self.quoted => self.escape = true,
            '"' => self.quoted = !self.quoted,
            '{' if !self.quoted => self.depth += 1,
            '}' if !self.quoted => {
                self.depth = self.depth.saturating_sub(1);
                return self.depth == 0;
            }
            _ => (),
        }
        false
    }
}

pub(super) enum Invoke {
    Prefix(String),
    Args { braces: Braces, raw: String, args_start: usize },
    Closing,
    Broken,
}

impl Invoke {
    pub(super) fn new(speaker: String) -> Self {
        Self::Prefix(speaker)
    }

    pub(super) fn end(&mut self, s: &mut String, out: &mut Vec<Piece>, eos: bool) {
        if !eos {
            return;
        }
        match self {
            Self::Args { raw, .. } => {
                raw.push_str(s);
                s.clear();
                out.push(Piece::CallBreaks(std::mem::take(raw)));
                *self = Self::Broken;
            }
            Self::Closing => {
                out.push(Piece::CallEnds);
                *self = Self::Broken;
            }
            Self::Prefix(_) | Self::Broken => {}
        }
    }

    pub(super) fn step(&mut self, s: &mut String, calls: &mut Calls, out: &mut Vec<Piece>) -> Step {
        match self {
            Self::Prefix(speaker) => {
                let limit = s.find(END_MESSAGE).unwrap_or(s.len());
                let mut quoted = false;
                let mut escape = false;
                let mut open = false;
                let mut start = None;
                for (i, c) in s[..limit].char_indices() {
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
                let Some(i) = start else {
                    if limit < s.len() {
                        *self = Self::Broken;
                        return Step::Again;
                    }
                    return Step::More;
                };
                let Some(name) = parsed_name(&s[..i]) else {
                    *self = Self::Broken;
                    return Step::Again;
                };
                if !speaker.is_empty() && speaker != &name {
                    *self = Self::Broken;
                    return Step::Again;
                }
                let raw: String = s.drain(..i).collect();
                let args_start = raw.len();
                calls.begin(&name, out);
                *self = Self::Args { braces: Braces::default(), raw, args_start };
            }
            Self::Args { braces, raw, args_start } => {
                // The end of the message is one only outside of quotes: within them its mark is text, as in a file about this very format. Its first letters may still become it.
                let undecided = s.len() - super::overlap(s, std::iter::once(END_MESSAGE));
                let (mut end, mut whole, mut cut) = (s.len(), false, false);
                for (i, c) in s.char_indices() {
                    if !braces.quoted && (i >= undecided || s[i..].starts_with(END_MESSAGE)) {
                        (end, cut) = (i, i < undecided);
                        break;
                    }
                    if braces.closes(c) {
                        (end, whole) = (i + 1, true);
                        break;
                    }
                }
                let part: String = s.drain(..end).collect();
                raw.push_str(&part);
                if cut || whole && !matches!(json::parse(&raw.as_bytes()[*args_start..]), Ok(Value::Object(_))) {
                    out.push(Piece::CallBreaks(std::mem::take(raw)));
                    *self = Self::Broken;
                } else {
                    if !part.is_empty() {
                        out.push(Piece::Arguments(part));
                    }
                    if !whole {
                        return Step::More;
                    }
                    *self = Self::Closing;
                }
            }
            Self::Closing => {
                s.drain(..s.len() - s.trim_start().len());
                if s.is_empty() {
                    return Step::More;
                }
                out.push(Piece::CallEnds);
                if s.starts_with('}') {
                    s.drain(..1);
                    return Step::End;
                }
                *self = Self::Broken;
            }
            Self::Broken => {
                let Some(i) = s.find(END_MESSAGE) else {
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
