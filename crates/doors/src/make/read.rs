// SPDX-License-Identifier: Apache-2.0
//! Reads a `doors.def`: one kind, its doors, their fields. The language is in docs/DESIGN.md.

use std::fmt;

pub struct Kind {
    pub name: String,
    pub doors: Vec<Door>,
}

pub struct Door {
    pub name: String,
    pub says: String,
    pub fields: Vec<Field>,
}

pub struct Field {
    pub name: String,
    pub says: String,
    pub what: What,
}

pub enum What {
    Number { of: Number, times: usize, range: Option<(String, String)> },
    Memory { use_: Use, maybe: bool, element: Element, size: Vec<Sum>, aligned: u64 },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Number {
    I32,
    U32,
    U64,
    F32,
    Bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// Read.
    In,
    /// Written, all of it.
    Out,
    /// Read, and written where it is.
    InOut,
    /// Work space: its content means nothing before and after.
    Work,
}

#[derive(Clone, Copy)]
pub struct Element {
    pub name: &'static str,
    pub bits: u64,
}

const ELEMENTS: [Element; 9] = [
    Element { name: "u4", bits: 4 },
    Element { name: "u8", bits: 8 },
    Element { name: "u16", bits: 16 },
    Element { name: "half", bits: 16 },
    Element { name: "u32", bits: 32 },
    Element { name: "i32", bits: 32 },
    Element { name: "f32", bits: 32 },
    Element { name: "u64", bits: 64 },
    Element { name: "f64", bits: 64 },
];

/// What stands in one pair of brackets.
pub enum Sum {
    Whole(u64),
    Field(String),
    Two(Box<Sum>, char, Box<Sum>),
    /// `up(a, b)`: a, rounded up to a multiple of b. `max(a, b)`, `min(a, b)`.
    Call(String, Box<Sum>, Box<Sum>),
}

pub struct Wrong {
    line: usize,
    what: String,
}

impl fmt::Display for Wrong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.what)
    }
}

pub fn read(text: &str) -> Result<Kind, Wrong> {
    let mut kind: Option<Kind> = None;
    for (k, line) in text.lines().enumerate() {
        let wrong = |what: String| Wrong { line: k + 1, what };
        let (line, note) = line.split_once('#').map_or((line, ""), |(line, note)| (line, note.trim()));
        let inside = line.starts_with([' ', '\t']);
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (word, rest) = line.split_once(char::is_whitespace).map_or((line, ""), |(word, rest)| (word, rest.trim()));
        match (&mut kind, inside, word) {
            (None, false, "kind") => kind = Some(Kind { name: name(rest).map_err(wrong)?, doors: vec![] }),
            (None, ..) => return Err(wrong("the first line names the kind: `kind norm`".into())),
            (Some(kind), false, "door") => {
                let (door, says) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
                let says = says.trim().strip_prefix('"').and_then(|s| s.strip_suffix('"')).filter(|s| !s.is_empty());
                let says = says.ok_or_else(|| wrong("a door says in quotation marks what it does".into()))?.into();
                let door = name(door).map_err(wrong)?;
                if kind.doors.iter().any(|d| d.name == door) {
                    return Err(wrong(format!("a second door `{door}`")));
                }
                kind.doors.push(Door { name: door, says, fields: vec![] });
            }
            (Some(kind), true, field) => {
                let door = kind.doors.last_mut().ok_or_else(|| wrong("a field without a door".into()))?;
                let field = Field { name: name(field).map_err(wrong)?, says: note.into(), what: what(rest).map_err(wrong)? };
                if door.fields.iter().any(|f| f.name == field.name) {
                    return Err(wrong(format!("a second field `{}`", field.name)));
                }
                door.fields.push(field);
            }
            _ => return Err(wrong(format!("`{word}` is not known here"))),
        }
    }
    let kind = kind.ok_or(Wrong { line: 0, what: "an empty file".into() })?;
    kind.doors.iter().try_for_each(|door| check(door).map_err(|what| Wrong { line: 0, what: format!("door {}: {what}", door.name) }))?;
    Ok(kind)
}

/// A name that is one in C and in Rust.
fn name(text: &str) -> Result<String, String> {
    const TAKEN: [&str; 16] = ["type", "in", "as", "use", "ref", "move", "match", "loop", "self", "mod", "fn", "int", "float", "short", "long", "register"];
    let good = text.starts_with(|c: char| c.is_ascii_lowercase()) && text.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    if good && !TAKEN.contains(&text) { Ok(text.into()) } else { Err(format!("`{text}` cannot be a name: small letters, digits, `_`, and no word of C or Rust")) }
}

/// Every name in a bracket is a whole number of the same door.
fn check(door: &Door) -> Result<(), String> {
    fn names<'a>(sum: &'a Sum, into: &mut Vec<&'a str>) {
        match sum {
            Sum::Whole(_) => {}
            Sum::Field(name) => into.push(name),
            Sum::Two(a, _, b) | Sum::Call(_, a, b) => {
                names(a, into);
                names(b, into);
            }
        }
    }
    if door.fields.is_empty() {
        return Err("it has no fields".into());
    }
    for field in &door.fields {
        let What::Memory { size, .. } = &field.what else { continue };
        let mut used = vec![];
        size.iter().for_each(|sum| names(sum, &mut used));
        for name in used {
            let whole = door.fields.iter().any(|f| f.name == name && matches!(f.what, What::Number { of: Number::I32 | Number::U32 | Number::U64, times: 1, .. }));
            if !whole {
                return Err(format!("the size of `{}` names `{name}`, which is no whole number of this door", field.name));
            }
        }
    }
    Ok(())
}

fn what(text: &str) -> Result<What, String> {
    let (first, rest) = text.split_once(char::is_whitespace).map_or((text, ""), |(a, b)| (a, b.trim()));
    let number = match first {
        "i32" => Some(Number::I32),
        "u32" => Some(Number::U32),
        "u64" => Some(Number::U64),
        "f32" => Some(Number::F32),
        "bool" => Some(Number::Bool),
        _ => None,
    };
    if let Some(of) = number {
        let (mut times, mut range) = (1, None);
        for part in rest.split_whitespace() {
            if let Some(n) = part.strip_prefix('x') {
                times = n.parse().ok().filter(|n| *n > 1).ok_or_else(|| format!("`{part}`: so many of them, as `x4`"))?;
            } else if let Some((from, to)) = part.split_once("..=") {
                if of == Number::Bool || from.parse::<f64>().is_err() || to.parse::<f64>().is_err() {
                    return Err(format!("`{part}` is no range"));
                }
                range = Some((from.into(), to.into()));
            } else {
                return Err(format!("`{part}` is not known behind a number"));
            }
        }
        return Ok(What::Number { of, times, range });
    }
    let (maybe, first, rest) = if first == "maybe" {
        let (first, rest) = rest.split_once(char::is_whitespace).ok_or("what may be there?")?;
        (true, first, rest.trim())
    } else {
        (false, first, rest)
    };
    let use_ = match first {
        "in" => Use::In,
        "out" => Use::Out,
        "inout" => Use::InOut,
        "work" => Use::Work,
        _ => return Err(format!("`{first}`: a field is a number (i32 u32 u64 f32 bool) or memory (in out inout work)")),
    };
    let open = rest.find('[').ok_or("memory needs its size in brackets")?;
    let element = rest[..open].trim();
    let element = *ELEMENTS.iter().find(|e| e.name == element).ok_or_else(|| format!("no element is called `{element}`"))?;
    let (sizes, aligned) = rest[open..].split_once('@').map_or((&rest[open..], None), |(sizes, a)| (sizes, Some(a.trim())));
    // The kernels read rows of half precision and codes in steps of 16 bytes.
    let usual = if element.bits < 32 { 16 } else { element.bits / 8 };
    let aligned = aligned.map_or(Ok(usual), |a| a.parse().ok().filter(|a: &u64| a.is_power_of_two()).ok_or(format!("`@{a}` is no alignment")))?;
    let mut size = vec![];
    let mut left = sizes.trim();
    while !left.is_empty() {
        let inside = left.strip_prefix('[').ok_or_else(|| format!("`{left}`: a bracket is wanted"))?;
        let (inside, behind) = inside.split_once(']').ok_or("a bracket stays open")?;
        size.push(sum(inside)?);
        left = behind.trim();
    }
    Ok(What::Memory { use_, maybe, element, size, aligned })
}

fn sum(text: &str) -> Result<Sum, String> {
    let mut reader = Signs { text, at: 0 };
    let sum = reader.sum()?;
    if reader.next().is_some() { Err(format!("`{text}`: something is left over")) } else { Ok(sum) }
}

struct Signs<'a> {
    text: &'a str,
    at: usize,
}

impl Signs<'_> {
    fn next(&mut self) -> Option<char> {
        let rest = &self.text[self.at..];
        let trimmed = rest.trim_start();
        self.at += rest.len() - trimmed.len();
        trimmed.chars().next()
    }
    fn takes(&mut self, sign: char) -> bool {
        let there = self.next() == Some(sign);
        self.at += if there { sign.len_utf8() } else { 0 };
        there
    }
    fn sum(&mut self) -> Result<Sum, String> {
        let mut left = self.product()?;
        while let Some(sign @ ('+' | '-')) = self.next() {
            self.at += 1;
            left = Sum::Two(Box::new(left), sign, Box::new(self.product()?));
        }
        Ok(left)
    }
    fn product(&mut self) -> Result<Sum, String> {
        let mut left = self.one()?;
        while let Some(sign @ ('*' | '/')) = self.next() {
            self.at += 1;
            left = Sum::Two(Box::new(left), sign, Box::new(self.one()?));
        }
        Ok(left)
    }
    fn one(&mut self) -> Result<Sum, String> {
        if self.takes('(') {
            let inside = self.sum()?;
            return if self.takes(')') { Ok(inside) } else { Err(format!("`{}`: `)` is missing", self.text)) };
        }
        self.next();
        let rest = &self.text[self.at..];
        let word = &rest[..rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(rest.len())];
        self.at += word.len();
        if word.is_empty() {
            return Err(format!("`{}`: a number or a name is wanted", self.text));
        }
        if word.starts_with(|c: char| c.is_ascii_digit()) {
            return word.parse().map(Sum::Whole).map_err(|_| format!("`{word}` is no whole number"));
        }
        if self.takes('(') {
            if !["up", "max", "min"].contains(&word) {
                return Err(format!("`{word}` is not known: up, max, min"));
            }
            let first = self.sum()?;
            let comma = self.takes(',');
            let second = self.sum()?;
            return if comma && self.takes(')') { Ok(Sum::Call(word.into(), Box::new(first), Box::new(second))) } else { Err(format!("`{word}` takes two numbers")) };
        }
        name(word).map(Sum::Field)
    }
}
