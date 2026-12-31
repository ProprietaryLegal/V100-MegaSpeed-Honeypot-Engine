// SPDX-License-Identifier: Apache-2.0
//! A tool event cannot be recalled. Hold each possible invocation until it closes,
//! keeping its exact text in case a limit, a quote or a malformed value rules it out.
use super::{Calls, Piece};
use json::{Object, Value};

enum Phase {
    Thinking,
    Text,
    Block,
    Call(Invocation),
    Value(Invocation, Parameter),
    Between,
    Closed,
    Broken,
}
struct Invocation {
    name: String,
    args: Object,
    count: usize,
}
struct Parameter {
    name: String,
    string: Option<bool>,
    start: usize,
    examples: usize,
}
enum Tag<'a> {
    Block,
    Invoke(&'a str, bool),
    Parameter(&'a str, Option<bool>),
    EndValue,
    EndCall,
    EndBlock,
    Other,
}
fn named(s: &str) -> Option<(&str, &str)> {
    let (name, tail) = s.trim_start().strip_prefix("name=\"")?.split_once('"')?;
    (!name.is_empty() && !name.contains('\n')).then_some((name, tail.trim()))
}
fn tag(s: &str) -> Tag<'_> {
    let Some(body) = s.strip_suffix('>') else {
        return Tag::Other;
    };
    let (body, close) = if let Some(x) = body.strip_prefix("</｜DSML｜") {
        (x, true)
    } else if let Some(x) = body.strip_prefix("<｜DSML｜") {
        (x, false)
    } else {
        return Tag::Other;
    };
    match (body.trim(), close) {
        ("calls" | "tool_calls" | "tool_call" | "call", true) => Tag::EndBlock,
        ("calls" | "tool_calls" | "tool_call" | "call", false) => Tag::Block,
        ("invoke", true) => Tag::EndCall,
        ("parameter", true) => Tag::EndValue,
        (x, false) if x.starts_with("invoke ") => match named(&x[7..]) {
            Some((name, tail @ ("" | "/"))) => Tag::Invoke(name, tail == "/"),
            _ => Tag::Other,
        },
        (x, false) if x.starts_with("parameter ") => match named(&x[10..]) {
            Some((name, "")) => Tag::Parameter(name, None),
            Some((name, "string=\"true\"")) => Tag::Parameter(name, Some(true)),
            Some((name, "string=\"false\"")) => Tag::Parameter(name, Some(false)),
            _ => Tag::Other,
        },
        _ => Tag::Other,
    }
}
fn fields(schema: &Object) -> Option<&Object> {
    match schema.get("properties") {
        Some(Value::Object(x)) => Some(x),
        _ => None,
    }
}
impl Invocation {
    fn schema<'a>(&self, calls: &'a Calls) -> Option<&'a Object> {
        calls
            .tools
            .iter()
            .find(|t| t.name == self.name)
            .map(|t| &t.parameters)
    }
    fn value(&mut self, p: Parameter, body: &str, calls: &Calls) {
        let string=self.schema(calls).and_then(fields).and_then(|f|f.get(&p.name)).is_some_and(|v|
            matches!(v,Value::Object(o) if matches!(o.get("type"),Some(Value::Text(t)) if t=="string")));
        let parsed = if p.string.unwrap_or(string) {
            Value::Text(body.into())
        } else {
            match json::parse(body.as_bytes()) {
                Ok(Value::Number(n)) if !n.real().is_finite() => Value::Text(body.into()),
                Ok(v) => v,
                Err(_) => Value::Text(body.into()),
            }
        };
        self.count += 1;
        self.args.set(p.name, parsed);
    }
    fn complete(&self, calls: &Calls) -> bool {
        let Some(schema) = self.schema(calls) else {
            return true;
        };
        if self.count == 0 && fields(schema).is_some_and(|p| !p.is_empty()) {
            return false;
        }
        match schema.get("required") {
            Some(Value::List(keys)) => keys
                .iter()
                .all(|k| matches!(k,Value::Text(k) if self.args.get(k).is_some())),
            _ => true,
        }
    }
    fn send(self, calls: &mut Calls, out: &mut Vec<Piece>) {
        let properties = self.schema(calls).and_then(fields);
        let mut args = self.args;
        let first = args.iter().next();
        if self.count == 1
            && let Some(properties) = properties
            && let Some((key, value)) = first
            && matches!(key, "arguments" | "input")
            && properties.get(key).is_none()
        {
            let inner = match value {
                Value::Text(s) => json::parse(s.as_bytes()).ok(),
                v => Some(v.clone()),
            };
            if let Some(Value::Object(o)) = inner
                && o.iter().all(|(k, _)| properties.get(k).is_some())
            {
                args = o;
            }
        }
        calls.begin_exact(&self.name, out);
        out.push(Piece::Arguments(Value::Object(args).to_string()));
        out.push(Piece::CallEnds);
    }
}

pub(super) struct Stream {
    phase: Phase,
    pending: String,
    raw: String,
    fence: bool,
    ticks: usize,
    block_open: bool,
}
impl Stream {
    pub(super) fn new(thinking: bool) -> Self {
        Self {
            phase: if thinking {
                Phase::Thinking
            } else {
                Phase::Text
            },
            pending: String::new(),
            raw: String::new(),
            fence: false,
            ticks: 0,
            block_open: false,
        }
    }
    pub(super) fn holds_text(&self) -> bool {
        !self.raw.is_empty() || !self.pending.is_empty()
    }
    fn flush(&mut self, out: &mut Vec<Piece>) {
        if !self.raw.is_empty() {
            out.push(Piece::Text(std::mem::take(&mut self.raw)));
        }
    }
    fn plain(&mut self, s: &str, out: &mut Vec<Piece>) {
        if s.is_empty() {
            return;
        }
        match self.phase {
            Phase::Thinking => {
                out.push(Piece::Thinking(s.into()));
                return;
            }
            Phase::Value(..) => {
                self.raw.push_str(s);
                return;
            }
            Phase::Block | Phase::Call(_) | Phase::Between if s.trim().is_empty() => {
                self.raw.push_str(s);
                return;
            }
            Phase::Call(ref c) if c.count > 0 => {
                self.block_open = false;
                self.phase = Phase::Broken;
            }
            Phase::Broken => (),
            _ => {
                self.block_open = false;
                self.phase = Phase::Text;
            }
        }
        self.flush(out);
        for ch in s.chars() {
            if ch == '\u{60}' {
                self.ticks += 1;
                if self.ticks == 3 {
                    self.fence = !self.fence;
                    self.ticks = 0;
                }
            } else {
                self.ticks = 0
            }
        }
        out.push(Piece::Text(s.into()));
    }
    fn accept(&mut self, s: &str, calls: &mut Calls, out: &mut Vec<Piece>) {
        if matches!(self.phase, Phase::Thinking) {
            match s {
                "</think>" => self.phase = Phase::Text,
                "<think>" => (),
                _ => self.plain(s, out),
            }
            return;
        }
        let tag = tag(s);
        let phase = std::mem::replace(&mut self.phase, Phase::Text);
        if let Phase::Value(mut call, mut p) = phase {
            match tag {
                Tag::Block => p.examples += 1,
                Tag::EndBlock => p.examples = p.examples.saturating_sub(1),
                Tag::EndValue if p.examples == 0 => {
                    let start = p.start;
                    call.value(p, &self.raw[start..], calls);
                    self.raw.push_str(s);
                    self.phase = Phase::Call(call);
                    return;
                }
                _ => (),
            }
            self.raw.push_str(s);
            self.phase = Phase::Value(call, p);
            return;
        }
        if let Phase::Call(call) = phase {
            match tag {
                Tag::Parameter(name, string) => {
                    self.raw.push_str(s);
                    self.phase = Phase::Value(
                        call,
                        Parameter {
                            name: name.into(),
                            string,
                            start: self.raw.len(),
                            examples: 0,
                        },
                    );
                    return;
                }
                Tag::EndValue => {
                    self.raw.push_str(s);
                    self.phase = Phase::Call(call);
                    return;
                }
                Tag::EndCall | Tag::EndBlock | Tag::Block | Tag::Invoke(..) => {
                    if matches!(tag, Tag::Invoke(..))
                        && call.count == 0
                        && self.raw.trim_end().ends_with(s)
                    {
                        self.raw.push_str(s);
                        self.phase = Phase::Call(call);
                        return;
                    }
                    self.raw.clear();
                    call.send(calls, out);
                    self.phase = Phase::Between;
                }
                Tag::Other => {
                    self.phase = Phase::Call(call);
                    self.plain(s, out);
                    return;
                }
            }
        } else {
            self.phase = phase;
        }
        if matches!(self.phase, Phase::Broken) {
            self.plain(s, out);
            return;
        }
        let quoted = self.fence || self.ticks != 0;
        match tag {
            // Only lookalikes and bare invocations need the quoting check.
            Tag::Block if !calls.tools.is_empty() && (s == "<｜DSML｜ calls>" || !quoted) => {
                self.block_open = true;
                self.raw.push_str(s);
                self.phase = Phase::Block;
            }
            Tag::Invoke(name, short) => {
                if (!self.block_open && quoted) || !calls.tools.iter().any(|t| t.name == name) {
                    self.plain(s, out);
                    return;
                }
                let call = Invocation {
                    name: name.into(),
                    args: Object::default(),
                    count: 0,
                };
                // Until the call commits, the preceding separator may still
                // belong to the text of an interrupted or malformed call.
                if short {
                    self.raw.clear();
                    call.send(calls, out);
                    self.phase = Phase::Between;
                } else {
                    self.raw.push_str(s);
                    self.phase = Phase::Call(call);
                }
            }
            Tag::EndCall | Tag::EndValue | Tag::EndBlock
                if matches!(self.phase, Phase::Between | Phase::Closed) =>
            {
                self.raw.clear();
                if matches!(tag, Tag::EndBlock) {
                    self.block_open = false;
                    self.phase = Phase::Closed;
                }
            }
            _ => self.plain(s, out),
        }
    }
    pub(super) fn feed(&mut self, mut s: &str, calls: &mut Calls, out: &mut Vec<Piece>) {
        const MARKS: [&str; 4] = ["<think>", "</think>", "<｜DSML｜", "</｜DSML｜"];
        while !s.is_empty() {
            if self.pending.is_empty() {
                let n = s.find('<').unwrap_or(s.len());
                self.plain(&s[..n], out);
                s = &s[n..];
                if s.is_empty() {
                    return;
                }
            } else if s.starts_with('<') {
                let text = std::mem::take(&mut self.pending);
                self.plain(&text, out);
                continue;
            }
            let ch = s.chars().next().unwrap();
            s = &s[ch.len_utf8()..];
            self.pending.push(ch);
            if ch == '>' {
                let tag = std::mem::take(&mut self.pending);
                self.accept(&tag, calls, out);
            } else if !MARKS
                .iter()
                .any(|m| m.starts_with(&self.pending) || self.pending.starts_with(m))
            {
                let text = std::mem::take(&mut self.pending);
                self.plain(&text, out);
            }
        }
    }
    pub(super) fn end(&mut self, calls: &mut Calls, out: &mut Vec<Piece>, eos: bool) {
        let close = self.pending.starts_with("</");
        match std::mem::replace(&mut self.phase, Phase::Text) {
            Phase::Thinking if !self.pending.is_empty() => {
                out.push(Piece::Thinking(std::mem::take(&mut self.pending)))
            }
            Phase::Call(c)
                if eos
                    && (close || self.pending.is_empty())
                    && c.complete(calls)
                    && c.count > 0 =>
            {
                c.send(calls, out)
            }
            Phase::Between | Phase::Closed if close || self.pending.is_empty() => (),
            _ => {
                self.raw.push_str(&self.pending);
                self.flush(out);
            }
        }
    }
}
