// SPDX-License-Identifier: Apache-2.0
use crate::{
    decode::{Decode, Read},
    number::Number,
    pattern::{Pattern, Position},
    schema::{Id, Kind, Object, Schema, Text},
};
use std::sync::Arc;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Branch(Id, usize);
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StringState {
    decode: Decode,
    chars: usize,
    literal: usize,
    positions: Vec<Position>,
    format: String,
}
impl StringState {
    pub fn new(t: &Text) -> Self {
        Self {
            decode: Decode::Ready,
            chars: 0,
            literal: 0,
            positions: t.patterns.iter().map(|p| p.start()).collect(),
            format: String::new(),
        }
    }
    fn done(&self, t: &Text) -> bool {
        self.decode.ready()
            && self.chars >= t.length.min
            && t.exact.as_ref().is_none_or(|s| self.literal == s.len())
            && self.positions.iter().all(Position::end)
            && t.formats.iter().all(|f| f.valid(&self.format))
    }
    fn step(&mut self, t: &Text, b: u8, json: bool) -> Option<bool> {
        let read = self.decode.read(b, json)?;
        if matches!(read, Read::Quote) {
            return self.done(t).then_some(true);
        }
        let left = t.length.max.checked_sub(self.chars)?;
        if left == 0 {
            return None;
        }
        let required = if let Some(s) = &t.exact {
            Some(s[self.literal..].chars().next()?)
        } else {
            None
        };
        match read {
            Read::Char(c) => {
                if let Some(r) = required {
                    if c != r {
                        return None;
                    }
                    self.literal += c.len_utf8();
                }
                for (q, p) in self.positions.iter_mut().zip(&t.patterns) {
                    *q = p.step(q, c, left)?;
                    if self.chars < t.length.min
                        && !p.can_finish(q, t.length.min - self.chars - 1, left - 1)
                    {
                        return None;
                    }
                }
                if !t.formats.is_empty() {
                    self.format.push(c);
                    if !t.formats.iter().all(|f| f.prefix(&self.format)) {
                        return None;
                    }
                }
                if t.length.max != usize::MAX || self.chars < t.length.min {
                    self.chars += 1
                }
            }
            Read::Pending(a, b) => {
                if required.is_some_and(|r| {
                    !(a..=b).contains(&(r as u32))
                        || a == 0xd000 && b == 0x10ffff && (0xe000..0x10000).contains(&(r as u32))
                }) || !self
                    .positions
                    .iter()
                    .zip(&t.patterns)
                    .all(|(q, p)| p.possible(q, a, b, left))
                {
                    return None;
                }
            }
            Read::Quote => unreachable!(),
        }
        Some(false)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Place {
    First,
    After,
    Next,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Task {
    Lit(Arc<[u8]>, usize),
    Regex(Decode, Position),
    Space,
    Value(Id),
    Colon,
    Map(Branch, Vec<String>, Place),
    Key(Branch, Vec<String>, String, Decode),
    Array(Branch, usize, Place),
    String(Branch, StringState),
    Number(Branch, Number),
    User(usize),
    Guard(bool),
    Header,
    Talk(Decode, bool),
    Params(Branch, Arc<[String]>),
    Raw(Branch, StringState, usize),
}
pub(crate) type Stack = Vec<Task>;
pub(crate) type Paths = Vec<Stack>;
pub(crate) fn literal(s: &str) -> Task {
    Task::Lit(Arc::from(s.as_bytes()), 0)
}
pub(crate) fn white(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}
pub(crate) enum Language {
    Json,
    CompactJson,
    Choice(Paths),
    Regex(Pattern),
}
pub(crate) enum Muse {
    Final,
    Tool {
        open: String,
        direct: bool,
        xml: bool,
        params: Vec<(String, String)>,
    },
}
pub(crate) struct Program {
    pub schema: Schema,
    pub lang: Language,
    pub muse: Option<Muse>,
}
use Task::{
    Array, Colon, Guard, Header, Key, Lit, Map, Number as Numeric, Params, Raw, Regex, Space,
    String as Quoted, Talk, User, Value,
};
impl Program {
    pub(crate) fn compact(&self) -> bool {
        matches!(self.lang, Language::CompactJson)
    }
    fn xml(&self) -> bool {
        matches!(self.muse, Some(Muse::Tool { xml: true, .. }))
    }
    pub fn start(&self) -> Paths {
        if let Some(Muse::Tool { open, direct: true, .. }) = &self.muse {
            let tag = if self.xml() { literal(open) } else { literal(&format!(" {open}\n")) };
            return vec![vec![Guard(false), Params(Branch(self.schema.root, 0), Arc::default()), tag]];
        }
        if self.muse.is_some() {
            return vec![vec![Header]];
        }
        self.answer()
    }
    fn answer(&self) -> Paths {
        match &self.lang {
            Language::Choice(xs) => xs.clone(),
            Language::Regex(p) => vec![vec![Regex(Decode::Ready, p.start())]],
            Language::Json | Language::CompactJson if self.schema.live(self.schema.root) => {
                vec![vec![Space, Value(self.schema.root)]]
            }
            Language::Json | Language::CompactJson => vec![],
        }
    }
    fn kind(&self, k: Branch) -> &Kind {
        &self.schema.kinds(k.0)[k.1]
    }
    fn text(&self, k: Branch) -> &Text {
        let Kind::Str(t) = self.kind(k) else {
            unreachable!()
        };
        t
    }
    fn obj(&self, k: Branch) -> &Object {
        let Kind::Obj(o) = self.kind(k) else {
            unreachable!()
        };
        o
    }
    pub fn end(&self, s: &[Task]) -> bool {
        for t in s.iter().rev() {
            match t {
                Space | Guard(_) => (),
                Regex(d, p) if d.ready() && p.end() => (),
                Numeric(k, n) if matches!(self.kind(*k),Kind::Num(bounds) if n.end(bounds)) => (),
                _ => return false,
            }
        }
        true
    }
    fn room(&self, o: &Object, seen: &[std::string::String]) -> bool {
        seen.len() < o.count.max
            && (self.schema.live(o.extra)
                || o.names
                    .iter()
                    .any(|(n, id)| !seen.contains(n) && self.schema.live(*id)))
    }
    fn key_possible(
        &self,
        o: &Object,
        seen: &[std::string::String],
        key: &str,
        range: Option<(u32, u32)>,
    ) -> bool {
        let matches = |s: &str| {
            s.strip_prefix(key).is_some_and(|tail| {
                range.is_none_or(|(a, b)| {
                    tail.chars()
                        .next()
                        .is_some_and(|c| (a..=b).contains(&(c as u32)))
                })
            })
        };
        if o.count.max - seen.len() == o.missing(seen) {
            return o.required.iter().any(|n| !seen.contains(n) && matches(n));
        }
        self.schema.live(o.extra)
            || o.names
                .iter()
                .any(|(n, id)| matches(n) && self.schema.live(*id) && !seen.contains(n))
    }
    pub fn plain(&self, s: &[Task]) -> Option<usize> {
        if self.xml() && matches!(s.last(), Some(Raw(..))) {
            return None;
        }
        match s.last() {
            Some(Quoted(k, v) | Raw(k, v, _)) => {
                let t = self.text(*k);
                if !v.decode.ready() || t.exact.is_some() || !t.patterns.is_empty() || !t.formats.is_empty() {
                    return None;
                }
                if matches!(s.last(), Some(Raw(..))) && t.length.max != usize::MAX {
                    return None;
                }
                Some(t.length.max - v.chars)
            }
            Some(Key(k, seen, _, d)) => {
                let o = self.obj(*k);
                (d.ready()
                    && self.schema.live(o.extra)
                    && o.count.max - seen.len() > o.missing(seen))
                .then_some(usize::MAX)
            }
            Some(Talk(Decode::Ready, _)) => Some(usize::MAX),
            _ => None,
        }
    }
    // At a scalar boundary a literal enum only admits its next character,
    // an escape in JSON, or its closing delimiter when complete.
    pub fn exact_byte(&self, task: &Task, b: u8) -> bool {
        let (k, v, json) = match task {
            Quoted(k, v) => (k, v, true),
            Raw(k, v, _) => (k, v, false),
            _ => return true,
        };
        let Some(s) = &self.text(*k).exact else { return true };
        !v.decode.ready() || json && b == b'\\' ||
            b == s.as_bytes().get(v.literal).copied().unwrap_or(if json { b'"' } else if self.xml() { b'\n' } else { b'<' })
    }

    pub fn more_digits(&self, s: &[Task]) -> bool {
        matches!(s.last(), Some(Numeric(k,n)) if matches!(self.kind(*k),Kind::Num(b) if n.more_digits(b)))
    }
    pub fn advance(&self, paths: &[Stack], b: u8) -> Paths {
        let mut out = vec![];
        for path in paths {
            let mut s = path.clone();
            let quoted = matches!(s.last(), Some(Quoted(..) | Key(..)));
            if let Some(Guard(lt)) = s.first_mut() {
                let nested = matches!(self.muse, Some(Muse::Tool { .. }));
                if *lt && (b == b'|' || nested && b == b'/') {
                    continue;
                }
                *lt = b == b'<' && (!nested || quoted);
            }
            self.shift(s, b, &mut out)
        }
        out
    }
    fn shift(&self, mut s: Stack, b: u8, out: &mut Paths) {
        use Place::*;
        loop {
            let Some(task) = s.pop() else { return };
            match task {
                Space | Colon | Value(_) | Map(..) | Array(..) if self.compact() && white(b) => return,
                Guard(_) => return,
                User(i) => {
                    const OPEN: &[u8] = b"to=user<|message|>";
                    if b != OPEN[i] {
                        return;
                    }
                    if i + 1 < OPEN.len() {
                        s.push(User(i + 1))
                    } else {
                        for mut answer in self.answer() {
                            answer.insert(0, Guard(false));
                            out.push(answer)
                        }
                        return;
                    }
                }
                Space => {
                    if white(b) {
                        s.push(Space)
                    } else {
                        continue;
                    }
                }
                Colon => {
                    if white(b) {
                        s.push(Colon)
                    } else if b != b':' {
                        return;
                    }
                }
                Lit(bytes, i) => {
                    if bytes[i] != b {
                        return;
                    }
                    if i + 1 < bytes.len() {
                        s.push(Lit(bytes, i + 1))
                    }
                }
                Regex(mut d, mut q) => {
                    let Language::Regex(p) = &self.lang else {
                        unreachable!()
                    };
                    match d.read(b, false) {
                        Some(Read::Char(c)) => {
                            let Some(next) = p.step(&q, c, usize::MAX) else {
                                return;
                            };
                            q = next
                        }
                        Some(Read::Pending(a, z)) if p.possible(&q, a, z, usize::MAX) => (),
                        _ => return,
                    }
                    s.push(Regex(d, q))
                }
                Value(id) if white(b) => s.push(Value(id)),
                Value(id) => {
                    if matches!(b, b'[' | b'{')
                        && s.iter()
                            .filter(|t| matches!(t, Map(..) | Array(..)))
                            .count()
                            >= 128
                    {
                        return;
                    }
                    for (i, kind) in self.schema.kinds(id).iter().enumerate() {
                        let k = Branch(id, i);
                        let next = match (kind, b) {
                            (Kind::Null, b'n') => literal("ull"),
                            (Kind::Bool(true), b't') => literal("rue"),
                            (Kind::Bool(false), b'f') => literal("alse"),
                            (Kind::Obj(_), b'{') => Map(k, vec![], First),
                            (Kind::Array(_), b'[') => Array(k, 0, First),
                            (Kind::Str(t), b'"') => Quoted(k, StringState::new(t)),
                            (Kind::Num(bounds), b'-' | b'0'..=b'9') => {
                                let mut n = crate::number::Number::default();
                                if !n.step(b, bounds) {
                                    continue;
                                }
                                Numeric(k, n)
                            }
                            _ => continue,
                        };
                        s.push(next);
                        out.push(s.clone());
                        s.pop();
                    }
                    return;
                }
                Numeric(k, mut n) => {
                    let Kind::Num(bounds) = self.kind(k) else {
                        unreachable!()
                    };
                    if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                        if !n.step(b, bounds) {
                            return;
                        }
                        s.push(Numeric(k, n))
                    } else if n.end(bounds) {
                        continue;
                    } else {
                        return;
                    }
                }
                Quoted(k, mut v) => match v.step(self.text(k), b, true) {
                    Some(true) => (),
                    Some(false) => s.push(Quoted(k, v)),
                    None => return,
                },
                Map(k, seen, place) => {
                    let o = self.obj(k);
                    if white(b) {
                        s.push(Map(k, seen, place))
                    } else if b == b'}'
                        && place != Next
                        && seen.len() >= o.count.min
                        && o.missing(&seen) == 0
                    {
                    } else if self.room(o, &seen) {
                        match (b, place) {
                            (b',', After) => s.push(Map(k, seen, Next)),
                            (b'"', First | Next) => {
                                s.push(Key(k, seen, std::string::String::new(), Decode::Ready))
                            }
                            _ => return,
                        }
                    } else {
                        return;
                    }
                }
                Key(k, mut seen, mut name, mut decode) => {
                    let o = self.obj(k);
                    let range = match decode.read(b, true) {
                        Some(Read::Char(c)) => {
                            name.push(c);
                            None
                        }
                        Some(Read::Pending(a, z)) => Some((a, z)),
                        Some(Read::Quote) => {
                            let id = o.get(&name);
                            if seen.contains(&name) || !self.schema.live(id) {
                                return;
                            }
                            seen.push(name);
                            if o.missing(&seen) > o.count.max - seen.len() {
                                return;
                            }
                            s.extend([Map(k, seen, After), Value(id), Colon]);
                            out.push(s);
                            return;
                        }
                        None => return,
                    };
                    if !self.key_possible(o, &seen, &name, range) {
                        return;
                    }
                    s.push(Key(k, seen, name, decode))
                }
                Array(k, n, place) => {
                    let Kind::Array(a) = self.kind(k) else {
                        unreachable!()
                    };
                    if white(b) {
                        s.push(Array(k, n, place))
                    } else if b == b']' && place != Next && n >= a.count.min {
                    } else if n >= a.count.max || !self.schema.live(a.get(n)) {
                        return;
                    } else if place == After {
                        if b != b',' {
                            return;
                        }
                        s.push(Array(k, n, Next))
                    } else {
                        s.extend([Array(k, n + 1, After), Value(a.get(n))]);
                        continue;
                    }
                }
                Header | Talk(..) | Params(..) | Raw(..) => {
                    self.muse_step(s, task, b, out);
                    return;
                }
            }
            out.push(s);
            return;
        }
    }
}

pub(crate) const CLOSE: &str = "</atem:parameter>";
impl Program {
    fn muse_step(&self, mut s: Stack, task: Task, b: u8, out: &mut Paths) {
        match task {
            Header => {
                if b == b' ' {
                    s.push(Header);
                    out.push(s);
                    return;
                }
                for recipient in ["self", "commentary"] {
                    let mut branch = s.clone();
                    branch.extend([
                        Talk(Decode::Ready, false),
                        literal(&format!("to={recipient}<|message|>")),
                    ]);
                    self.shift(branch, b, out);
                }
                match self.muse.as_ref().unwrap() {
                    Muse::Final => {
                        s.push(User(0));
                        self.shift(s, b, out)
                    }
                    Muse::Tool { open, .. } => {
                        s.extend([
                            Guard(false),
                            Params(Branch(self.schema.root, 0), Arc::default()),
                            literal(open),
                        ]);
                        self.shift(s, b, out);
                    }
                }
            }
            Talk(mut d, lt) => {
                if lt && b == b'|' {
                    s.extend([Header, literal("eom|><|start|>assistant")])
                } else if d.read(b, false).is_some() {
                    s.push(Talk(d, b == b'<'))
                } else {
                    return;
                }
                out.push(s)
            }
            Params(k, seen) => {
                let Muse::Tool { params, direct, .. } = self.muse.as_ref().unwrap() else {
                    unreachable!()
                };
                let o = self.obj(k);
                if white(b) && !direct {
                    s.push(Params(k, seen));
                    out.push(s);
                    return;
                }
                if b != b'<' { return }
                if o.missing(&seen) == 0 && seen.len() >= o.count.min {
                    let mut branch = s.clone();
                    if self.xml() {
                        branch.push(literal("</function>\n"));
                    } else {
                        branch.extend([
                            literal("</atem:function_calls>"),
                            if *direct { literal("\n") } else { Space },
                            literal("</atem:invoke>"),
                        ]);
                    }
                    self.shift(branch, b, out)
                }
                if seen.len() >= o.count.max {
                    return;
                }
                for (name, tag) in params {
                    if seen.contains(name) || !self.key_possible(o, &seen, name, None) {
                        continue;
                    }
                    let id = o.get(name);
                    let mut used = seen.to_vec();
                    used.push(name.clone());
                    if o.missing(&used) > o.count.max - used.len() {
                        continue;
                    }
                    let mut branch = s.clone();
                    branch.push(Params(k, used.into()));
                    if *direct { branch.push(literal("\n")) }
                    if matches!(self.schema.kinds(id).first(), Some(Kind::Str(_))) {
                        for (i, kind) in self.schema.kinds(id).iter().enumerate() {
                            let Kind::Str(t) = kind else { unreachable!() };
                            let mut raw = branch.clone();
                            raw.extend([Raw(Branch(id, i), StringState::new(t), 0), literal(tag)]);
                            self.shift(raw, b, out)
                        }
                    } else {
                        if self.xml() {
                            branch.extend([literal("\n</parameter>"), Value(id), literal(tag)]);
                        } else {
                            branch.extend([literal(CLOSE), Space, Value(id), literal(tag)]);
                        }
                        self.shift(branch, b, out)
                    }
                }
            }
            Raw(k, mut v, matched) => {
                let t = self.text(k);
                if self.xml() {
                    const END: &str = "\n</parameter>";
                    if b == b'\n' && v.done(t) {
                        let mut closed = s.clone();
                        closed.push(literal(END));
                        self.shift(closed, b, out);
                    }
                    let n = if END.as_bytes().get(matched) == Some(&b) { matched + 1 } else { usize::from(b == b'\n') };
                    if n < END.len() && v.step(t, b, false).is_some() {
                        s.push(Raw(k, v, n));
                        out.push(s);
                    }
                    return;
                }
                if matched == 1 && b == b'|' {
                    return;
                }
                if b == b'<' && v.done(t) {
                    let mut branch = s.clone();
                    branch.push(literal(CLOSE));
                    self.shift(branch, b, out)
                }
                // A second tag right after an embedded end would make the
                // reader emit a different argument. Only the closing path lives.
                let n = if matched == CLOSE.len() && white(b) {
                    matched
                } else if CLOSE.as_bytes().get(matched) == Some(&b) {
                    matched + 1
                } else if b == b'<' {
                    if matched == CLOSE.len() {
                        return;
                    }
                    1
                } else {
                    0
                };
                if v.step(t, b, false).is_some() {
                    s.push(Raw(k, v, n));
                    out.push(s)
                }
            }
            _ => unreachable!(),
        }
    }
}
