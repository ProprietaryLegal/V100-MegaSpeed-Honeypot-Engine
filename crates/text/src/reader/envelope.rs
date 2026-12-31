// SPDX-License-Identifier: Apache-2.0
use super::{Calls, Dialect, Piece, atem::Atem, invoke::{Braces, Invoke}, overlap};

const START: &str = "<|start|>assistant";
const MESSAGE: &str = "<|message|>";
const MORE: &str = "<|eom|>";
const CALLS: &str = "<atem:function_calls>";
const MODEL: &str = "<|message_model|>";
const THINK: &str = "<|content_thinking|>";
const SAY: &str = "<|content_text|>";
const INVOKE: &str = "<|content_invoke_tool_json|>";
const END: &str = "<|end_message|>";

#[derive(Clone, Copy)]
enum Channel {
    Thinking,
    Text,
    Tool,
}
impl Channel {
    fn emit(self, s: &str, out: &mut Vec<Piece>) {
        if !s.is_empty() {
            out.push(match self {
                Self::Thinking => Piece::Thinking(s.into()),
                Self::Text | Self::Tool => Piece::Text(s.into()),
            });
        }
    }
}

enum State {
    MuseStart,
    MuseHeader,
    InklingHeader,
    NanoName,
    /// The tool, and how far the object of its arguments has been counted.
    NanoArgs { name: String, braces: Braces, counted: usize },
    Body(Channel),
    Functions(Atem),
    Json(Invoke),
    DeepSeek(Box<super::deepseek::Stream>),
}
pub(super) enum Step {
    More,
    Again,
    End,
}

pub(super) struct Envelope {
    pub(super) constrained: bool,
    dialect: Dialect,
    state: State,
    buf: String,
    calls: Calls,
}

impl Envelope {
    pub(super) fn new(dialect: Dialect, thinking: bool, calls: Calls) -> Self {
        let state = match dialect {
            Dialect::Muse => State::MuseStart,
            Dialect::DeepSeek => State::DeepSeek(Box::new(super::deepseek::Stream::new(thinking))),
            Dialect::Inkling | Dialect::Nano => State::Body(Channel::Text),
        };
        Self {
            constrained: false,
            dialect,
            state,
            buf: String::new(),
            calls,
        }
    }

    pub(super) fn holds_text(&self) -> bool {
        !self.buf.is_empty()
            || matches!(&self.state, State::NanoName | State::NanoArgs { .. })
            || matches!(&self.state, State::DeepSeek(s) if s.holds_text())
    }

    pub(super) fn feed(&mut self, s: &str, out: &mut Vec<Piece>) {
        if let State::DeepSeek(parser) = &mut self.state { return parser.feed(s, &mut self.calls, out); }
        self.buf.push_str(s);
        while !self.buf.is_empty() {
            match &mut self.state {
                State::DeepSeek(_) => unreachable!(),
                State::MuseStart => {
                    let lead = self.buf.trim_start_matches(' ');
                    if lead.is_empty()
                        || "to=".starts_with(lead)
                        || START.starts_with(lead)
                        || MESSAGE.starts_with(lead)
                    {
                        return;
                    }
                    self.state = if lead.starts_with("to=")
                        || lead.starts_with(START)
                        || lead.starts_with(MESSAGE)
                    {
                        State::MuseHeader
                    } else if CALLS.starts_with(lead) || lead.starts_with(CALLS) {
                        State::Body(Channel::Tool)
                    } else {
                        State::Body(Channel::Text)
                    };
                }
                State::MuseHeader => {
                    let Some(end) = self.buf.find(MESSAGE) else {
                        return;
                    };
                    let header = self.buf[..end].trim();
                    let to = header.strip_prefix(START).unwrap_or(header).trim();
                    let channel = match to {
                        "to=self" => Channel::Thinking,
                        "to=commentary" if self.constrained => Channel::Thinking,
                        "to=user" | "to=commentary" => Channel::Text,
                        _ => Channel::Tool,
                    };
                    self.buf.drain(..end + MESSAGE.len());
                    self.state = State::Body(channel);
                }
                State::NanoName => {
                    let Some(i) = self.buf.find("[ARGS]") else { return };
                    let name = self.buf[..i].to_owned();
                    if !self.calls.tools.iter().any(|t| t.name == name) {
                        Channel::Text.emit("[TOOL_CALLS]", out);
                        self.state = State::Body(Channel::Text);
                        continue;
                    }
                    self.buf.drain(..i + 6);
                    self.state = State::NanoArgs { name, braces: Braces::default(), counted: 0 };
                }
                State::NanoArgs { name, braces, counted } => {
                    let Some(end) = self.buf[*counted..].char_indices().find_map(|(i, c)| braces.closes(c).then_some(*counted + i + 1)) else {
                        *counted = self.buf.len();
                        return;
                    };
                    let name = std::mem::take(name);
                    if matches!(json::parse(&self.buf.as_bytes()[..end]), Ok(json::Value::Object(_))) {
                        self.calls.begin(&name, out);
                        out.push(Piece::Arguments(self.buf.drain(..end).collect()));
                        out.push(Piece::CallEnds);
                    } else {
                        // No call ever began. What the model wrote for one is text.
                        Channel::Text.emit(&format!("[TOOL_CALLS]{name}[ARGS]"), out);
                    }
                    self.state = State::Body(Channel::Text);
                }
                State::InklingHeader => {
                    let Some((i, mark)) = earliest(&self.buf, &[THINK, SAY, INVOKE, END]) else {
                        return;
                    };
                    let speaker = self.buf[..i].to_owned();
                    self.buf.drain(..i + mark.len());
                    self.state = self.inkling(mark, speaker);
                }
                State::Body(channel) => {
                    let channel = *channel;
                    let marks: &[&str] = match self.dialect {
                        Dialect::Muse
                            if matches!(channel, Channel::Tool) && !self.calls.tools.is_empty() =>
                        {
                            &[START, MORE, CALLS]
                        }
                        Dialect::Muse => &[START, MORE],
                        Dialect::DeepSeek => &[],
                        Dialect::Inkling => &[MODEL, THINK, SAY, INVOKE, END],
                        Dialect::Nano if matches!(channel, Channel::Thinking) => &["[/THINK]"],
                        Dialect::Nano if self.calls.tools.is_empty() => &["[THINK]"],
                        Dialect::Nano => &["[THINK]", "[TOOL_CALLS]"],
                    };
                    let Some((i, mark)) = earliest(&self.buf, marks) else {
                        let n = self.buf.len() - overlap(&self.buf, marks.iter().copied());
                        channel.emit(&self.buf[..n], out);
                        self.buf.drain(..n);
                        return;
                    };
                    channel.emit(&self.buf[..i], out);
                    if mark == START {
                        self.buf.drain(..i);
                        self.state = State::MuseHeader;
                    } else {
                        self.buf.drain(..i + mark.len());
                        self.state = match mark {
                            "[THINK]" => State::Body(Channel::Thinking),
                            "[/THINK]" => State::Body(Channel::Text),
                            "[TOOL_CALLS]" => State::NanoName,
                            MORE => State::MuseStart,
                            CALLS => State::Functions(Atem::new()),
                            MODEL => State::InklingHeader,
                            _ => self.inkling(mark, String::new()),
                        };
                    }
                }
                State::Functions(a) => match a.step(&mut self.buf, &mut self.calls, out) {
                    Step::More => return,
                    Step::Again => (),
                    Step::End => self.state = State::Body(Channel::Text),
                },
                State::Json(call) => match call.step(&mut self.buf, &mut self.calls, out) {
                    Step::More => return,
                    Step::Again => (),
                    Step::End => self.state = State::Body(Channel::Text),
                },
            }
        }
    }
    fn inkling(&self, mark: &str, speaker: String) -> State {
        match mark {
            THINK => State::Body(Channel::Thinking),
            INVOKE if !self.calls.tools.is_empty() => State::Json(Invoke::new(speaker)),
            _ => State::Body(Channel::Text),
        }
    }
    pub(super) fn end(&mut self, out: &mut Vec<Piece>, eos: bool) {
        match &mut self.state {
            State::DeepSeek(s) => s.end(&mut self.calls, out, eos),
            State::Body(channel) => channel.emit(&self.buf, out),
            State::MuseStart if !self.buf.starts_with("<|") => Channel::Text.emit(&self.buf, out),
            State::NanoName => {
                let held = format!("[TOOL_CALLS]{}", self.buf);
                self.buf.clear();
                Channel::Text.emit(&held, out);
                self.state = State::Body(Channel::Text);
            }
            State::NanoArgs { name, .. } => {
                let held = format!("[TOOL_CALLS]{name}[ARGS]{}", self.buf);
                self.buf.clear();
                Channel::Text.emit(&held, out);
                self.state = State::Body(Channel::Text);
            }
            State::Functions(a) => a.end(&mut self.buf, out, eos),
            State::Json(call) => call.end(&mut self.buf, out, eos),
            // No completion event for an incomplete header or a truncated call.
            _ => (),
        }
    }
}
fn earliest<'a>(s: &str, marks: &[&'a str]) -> Option<(usize, &'a str)> {
    marks
        .iter()
        .filter_map(|&mark| s.find(mark).map(|i| (i, mark)))
        .min_by_key(|p| p.0)
}
