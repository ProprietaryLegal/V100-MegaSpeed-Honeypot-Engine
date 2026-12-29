// SPDX-License-Identifier: Apache-2.0
//! A rule is a union. Intersections distribute over unions. Child rules
//! live in a table so recursive references need no unfolding.
use crate::{
    format::Format,
    number::{Bounds, Decimal},
    pattern::Pattern,
};
use json::{At, Value, Wrong};
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};
type Result<T> = std::result::Result<T, Wrong>;
#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub(crate) struct Id(usize);
pub(crate) const ANY: Id = Id(0);
pub(crate) const NEVER: Id = Id(1);
#[derive(Clone, Copy, Debug)]
pub(crate) struct Count {
    pub min: usize,
    pub max: usize,
}
impl Default for Count {
    fn default() -> Self {
        Self {
            min: 0,
            max: usize::MAX,
        }
    }
}
impl Count {
    fn meet(self, b: Self) -> Self {
        Self {
            min: self.min.max(b.min),
            max: self.max.min(b.max),
        }
    }
    fn exact(n: usize) -> Self {
        Self { min: n, max: n }
    }
}
#[derive(Clone, Default)]
pub(crate) struct Text {
    pub length: Count,
    pub exact: Option<String>,
    pub patterns: Vec<Arc<Pattern>>,
    pub formats: Vec<Format>,
}
#[derive(Clone)]
pub(crate) struct Object {
    pub names: Vec<(String, Id)>,
    pub required: Vec<String>,
    pub extra: Id,
    pub count: Count,
}
impl Object {
    pub fn get(&self, k: &str) -> Id {
        self.names
            .iter()
            .find(|(key, _)| key == k)
            .map_or(self.extra, |p| p.1)
    }
    pub fn missing(&self, seen: &[String]) -> usize {
        self.required.iter().filter(|k| !seen.contains(k)).count()
    }
}
#[derive(Clone)]
pub(crate) struct List {
    pub items: Id,
    pub prefix: Vec<Id>,
    pub count: Count,
}
impl List {
    pub fn get(&self, i: usize) -> Id {
        self.prefix.get(i).copied().unwrap_or(self.items)
    }
}
#[derive(Clone)]
pub(crate) enum Kind {
    Null,
    Bool(bool),
    Str(Text),
    Num(Bounds),
    Obj(Object),
    Array(List),
}
type Rule = Vec<Kind>;
fn all() -> Rule {
    vec![
        Kind::Null,
        Kind::Bool(true),
        Kind::Bool(false),
        Kind::Str(Text::default()),
        Kind::Num(Bounds::default()),
        Kind::Obj(Object {
            names: vec![],
            required: vec![],
            extra: ANY,
            count: Count::default(),
        }),
        Kind::Array(List {
            items: ANY,
            prefix: vec![],
            count: Count::default(),
        }),
    ]
}

pub(crate) struct Schema {
    rules: Vec<Rule>,
    pub root: Id,
}
impl Schema {
    pub fn kinds(&self, id: Id) -> &[Kind] {
        &self.rules[id.0]
    }
    pub fn live(&self, id: Id) -> bool {
        !self.kinds(id).is_empty()
    }
    pub fn new(v: &Value) -> Result<Self> {
        let mut c = Compiler {
            root: v,
            rules: vec![all(), vec![]],
            places: HashMap::new(),
            pending: vec![],
            active: vec![],
            pairs: HashMap::new(),
            products: VecDeque::new(),
            disjoint: vec![],
        };
        let root = c.child(v.at("$"));
        while let Some((id, at)) = c.pending.pop() {
            c.rules[id.0] = c.read(at)?;
        }
        while let Some((id, a, b, at)) = c.products.pop_front() {
            c.rules[id.0] = c.meet(&c.rules[a.0].clone(), &c.rules[b.0].clone(), &at)?;
        }
        // Least fixed point. A cycle alone is not a finite JSON value.
        let mut live = vec![false; c.rules.len()];
        loop {
            let mut changed = false;
            for (i, r) in c.rules.iter().enumerate() {
                if !live[i] && r.iter().any(|k| k.live(&live)) {
                    live[i] = true;
                    changed = true
                }
            }
            if !changed {
                break;
            }
        }
        for r in &mut c.rules {
            r.retain(|k| k.live(&live))
        }
        for (id, at) in c.disjoint {
            if live[id.0] {
                return Err(at.wrong("cannot distinguish overlapping oneOf branches"));
            }
        }
        Ok(Self {
            rules: c.rules,
            root,
        })
    }
}
impl Kind {
    fn live(&self, live: &[bool]) -> bool {
        match self {
            Self::Obj(o) => {
                o.count.min <= o.count.max
                    && o.required.len() <= o.count.max
                    && o.required.iter().all(|k| live[o.get(k).0])
                    && (live[o.extra.0]
                        || o.names.iter().filter(|p| live[p.1.0]).count() >= o.count.min)
            }
            Self::Array(a) => {
                a.count.min <= a.count.max
                    && a.prefix.iter().take(a.count.min).all(|id| live[id.0])
                    && (a.count.min <= a.prefix.len() || live[a.items.0])
            }
            Self::Str(t) => {
                t.length.min <= t.length.max
                    && t.patterns
                        .iter()
                        .all(|p| p.can_finish(&p.start(), t.length.min, t.length.max))
                    && t.exact.as_ref().is_none_or(|s| {
                        let n = s.chars().count();
                        (t.length.min..=t.length.max).contains(&n)
                            && t.patterns.iter().all(|p| {
                                s.chars()
                                    .try_fold(p.start(), |q, c| p.step(&q, c, usize::MAX))
                                    .is_some_and(|q| q.end())
                            })
                            && t.formats.iter().all(|f| f.valid(s))
                    })
            }
            Self::Num(b) => !b.empty(),
            _ => true,
        }
    }
}
struct Compiler<'a> {
    root: &'a Value,
    rules: Vec<Rule>,
    places: HashMap<*const Value, Id>,
    pending: Vec<(Id, At<'a>)>,
    active: Vec<*const Value>,
    pairs: HashMap<(Id, Id), Id>,
    products: VecDeque<(Id, Id, Id, At<'a>)>,
    disjoint: Vec<(Id, At<'a>)>,
}
impl<'a> Compiler<'a> {
    fn put(&mut self, r: Rule) -> Id {
        let id = Id(self.rules.len());
        self.rules.push(r);
        id
    }
    fn child(&mut self, at: At<'a>) -> Id {
        match at.value {
            Value::Bool(true) => return ANY,
            Value::Bool(false) => return NEVER,
            _ => (),
        }
        let key = std::ptr::from_ref(at.value);
        if let Some(&i) = self.places.get(&key) {
            return i;
        }
        let i = self.put(vec![]);
        self.places.insert(key, i);
        self.pending.push((i, at));
        i
    }
    fn both(&mut self, a: Id, b: Id, at: &At<'a>) -> Id {
        if a == b || b == ANY || a == NEVER {
            return a;
        }
        if a == ANY || b == NEVER {
            return b;
        }
        let key = (a.min(b), a.max(b));
        if let Some(&id) = self.pairs.get(&key) {
            return id;
        }
        let id = self.put(vec![]);
        self.pairs.insert(key, id);
        self.products.push_back((id, a, b, at.clone()));
        id
    }
    fn meet(&mut self, left: &Rule, right: &Rule, at: &At<'a>) -> Result<Rule> {
        if left.len().saturating_mul(right.len()) > 65536 {
            return Err(at.wrong("too many intersections"));
        }
        use Kind::*;
        let mut result = vec![];
        for a in left {
            for b in right {
                result.push(match (a, b) {
                    (Null, Null) => Null,
                    (Bool(x), Bool(y)) if x == y => Bool(*x),
                    (Num(a), Num(b)) => {
                        let mut n = a.clone();
                        n.merge(b);
                        Num(n)
                    }
                    (Str(a), Str(b)) => {
                        if a.exact.is_some() && b.exact.is_some() && a.exact != b.exact {
                            continue;
                        }
                        let mut t = a.clone();
                        t.length = t.length.meet(b.length);
                        t.exact = t.exact.or_else(|| b.exact.clone());
                        t.patterns.extend_from_slice(&b.patterns);
                        t.formats.extend_from_slice(&b.formats);
                        Str(t)
                    }
                    (Array(a), Array(b)) => Array(List {
                        count: a.count.meet(b.count),
                        items: self.both(a.items, b.items, at),
                        prefix: (0..a.prefix.len().max(b.prefix.len()))
                            .map(|i| self.both(a.get(i), b.get(i), at))
                            .collect(),
                    }),
                    (Obj(a), Obj(b)) => {
                        let mut required = a.required.clone();
                        for k in &b.required {
                            if !required.contains(k) {
                                required.push(k.clone())
                            }
                        }
                        let mut names = vec![];
                        for (k, v) in &a.names {
                            names.push((k.clone(), self.both(*v, b.get(k), at)))
                        }
                        for (k, v) in &b.names {
                            if !a.names.iter().any(|p| p.0 == *k) {
                                names.push((k.clone(), self.both(a.extra, *v, at)))
                            }
                        }
                        Obj(Object {
                            names,
                            required,
                            extra: self.both(a.extra, b.extra, at),
                            count: a.count.meet(b.count),
                        })
                    }
                    _ => continue,
                })
            }
        }
        Ok(result)
    }
    fn literal(&mut self, at: At<'a>) -> Result<Kind> {
        Ok(match at.value {
            Value::Null => Kind::Null,
            Value::Bool(b) => Kind::Bool(*b),
            Value::Number(_) => {
                let n = decimal(&at)?;
                let mut b = Bounds::default();
                b.limit(n.clone(), true, false);
                b.limit(n, false, false);
                Kind::Num(b)
            }
            Value::Text(s) => Kind::Str(Text {
                exact: Some(s.clone()),
                ..Text::default()
            }),
            Value::List(v) => {
                let mut prefix = vec![];
                for a in at.list()? {
                    let k = self.literal(a)?;
                    prefix.push(self.put(vec![k]))
                }
                Kind::Array(List {
                    items: NEVER,
                    prefix,
                    count: Count::exact(v.len()),
                })
            }
            Value::Object(o) => {
                let mut names = vec![];
                let mut required = vec![];
                for (k, _) in o.iter() {
                    let value = self.literal(at.field(k)?)?;
                    names.push((k.to_owned(), self.put(vec![value])));
                    required.push(k.to_owned())
                }
                Kind::Obj(Object {
                    names,
                    required,
                    extra: NEVER,
                    count: Count::exact(o.len()),
                })
            }
        })
    }
    fn reference(&self, at: &At<'a>) -> Result<At<'a>> {
        let s = at.text()?;
        if s == "#" {
            return Ok(self.root.at("$"));
        }
        let mut target = self.root.at("$");
        let mut bytes = s
            .strip_prefix("#/")
            .ok_or_else(|| at.wrong("only local JSON pointers are supported"))?
            .bytes();
        let mut decoded = vec![];
        while let Some(b) = bytes.next() {
            if b == b'%' {
                let mut nibble = || {
                    bytes
                        .next()
                        .and_then(|b| (b as char).to_digit(16))
                        .ok_or_else(|| at.wrong("invalid percent escape"))
                };
                decoded.push((16 * nibble()? + nibble()?) as u8)
            } else {
                decoded.push(b)
            }
        }
        let pointer =
            std::str::from_utf8(&decoded).map_err(|_| at.wrong("invalid UTF-8 in pointer"))?;
        let mut parts = pointer.split('/');
        while let Some(container) = parts.next() {
            let missing = || at.wrong(format!("cannot resolve {s}"));
            let field = target.field(container).map_err(|_| missing())?;
            target = match container {
                "$defs" | "definitions" | "properties" => {
                    let raw = parts.next().ok_or_else(missing)?;
                    if raw.replace("~0", "").replace("~1", "").contains('~') {
                        return Err(at.wrong("invalid pointer escape"));
                    }
                    let k = raw.replace("~1", "/").replace("~0", "~");
                    field.field(&k).map_err(|_| missing())?
                }
                "prefixItems" | "oneOf" | "anyOf" | "allOf" => {
                    let token = parts.next().ok_or_else(missing)?;
                    let i = token.parse::<usize>().map_err(|_| missing())?;
                    if token != i.to_string() {
                        return Err(missing());
                    }
                    field.list()?.into_iter().nth(i).ok_or_else(missing)?
                }
                "items" | "additionalProperties" => field,
                _ => return Err(at.wrong("reference does not target a supported schema")),
            }
        }
        Ok(target)
    }
    fn read(&mut self, at: At<'a>) -> Result<Rule> {
        if let Value::Bool(b) = at.value {
            return Ok(if *b { all() } else { vec![] });
        }
        let key = std::ptr::from_ref(at.value);
        if self.active.contains(&key) || self.active.len() >= 128 {
            return Err(at.wrong("cyclic or too deep reference without a child value"));
        }
        self.active.push(key);
        let mut types = vec![];
        let mut object = Object {
            names: vec![],
            required: vec![],
            extra: ANY,
            count: Count::default(),
        };
        let mut list = List {
            items: ANY,
            prefix: vec![],
            count: Count::default(),
        };
        let mut text = Text::default();
        let mut number = Bounds::default();
        let mut clauses = vec![];
        for (name, _) in at.object()?.iter() {
            let f = at.field(name)?;
            match name {
                "title" | "description" | "$comment" => {
                    f.text()?;
                }
                "default" | "examples" | "deprecated" | "readOnly" | "writeOnly" => (),
                "$schema" if f.text()? == "https://json-schema.org/draft/2020-12/schema" => (),
                "$defs" | "definitions" | "properties" => {
                    for (k, _) in f.object()?.iter() {
                        let id = self.child(f.field(k)?);
                        if name == "properties" {
                            object.names.push((k.to_string(), id))
                        }
                    }
                }
                "type" => {
                    let fields = if matches!(f.value, Value::List(_)) {
                        nonempty(&f)?
                    } else {
                        vec![f.clone()]
                    };
                    for t in fields {
                        let kind = t.text()?;
                        if !matches!(
                            kind,
                            "array"
                                | "object"
                                | "number"
                                | "integer"
                                | "null"
                                | "string"
                                | "boolean"
                        ) || types.contains(&kind)
                        {
                            return Err(t.wrong("unknown or repeated type"));
                        }
                        types.push(kind);
                    }
                }
                "required" => {
                    for t in f.list()? {
                        let k = t.text()?.to_owned();
                        if object.required.contains(&k) {
                            return Err(t.wrong("duplicate required name"));
                        }
                        object.required.push(k);
                    }
                }
                "additionalProperties" => object.extra = self.child(f),
                "minProperties" => object.count.min = f.whole()?,
                "maxProperties" => object.count.max = f.whole()?,
                "items" => list.items = self.child(f),
                "prefixItems" => {
                    list.prefix = nonempty(&f)?.into_iter().map(|a| self.child(a)).collect()
                }
                "minItems" => list.count.min = f.whole()?,
                "maxItems" => list.count.max = f.whole()?,
                "minLength" => text.length.min = f.whole()?,
                "maxLength" => text.length.max = f.whole()?,
                "pattern" => text.patterns.push(Arc::new(
                    Pattern::new(f.text()?, true).map_err(|e| f.wrong(e))?,
                )),
                "format" => {
                    let (fmt, p) =
                        Format::read(f.text()?).ok_or_else(|| f.wrong("unsupported format"))?;
                    text.formats.push(fmt);
                    text.patterns
                        .push(Arc::new(Pattern::new(&p, false).map_err(|e| f.wrong(e))?))
                }
                "minimum" | "exclusiveMinimum" | "maximum" | "exclusiveMaximum" => number.limit(
                    decimal(&f)?,
                    name.ends_with("inimum"),
                    name.starts_with("exclusive"),
                ),
                "const" => clauses.push(vec![self.literal(f)?]),
                "enum" => clauses.push(
                    f.list()?
                        .into_iter()
                        .map(|x| self.literal(x))
                        .collect::<Result<_>>()?,
                ),
                "$ref" => clauses.push(self.read(self.reference(&f)?)?),
                "allOf" => {
                    for a in nonempty(&f)? {
                        clauses.push(self.read(a)?)
                    }
                }
                "anyOf" | "oneOf" => {
                    let mut union = vec![];
                    for a in nonempty(&f)? {
                        let next = self.read(a.clone())?;
                        if name == "oneOf" && !union.is_empty() {
                            let overlap = self.meet(&union, &next, &a)?;
                            let id = self.put(overlap);
                            self.disjoint.push((id, a));
                        }
                        union.extend(next);
                        if union.len() > 65536 {
                            return Err(f.wrong("too many alternatives"));
                        }
                    }
                    clauses.push(union)
                }
                _ => return Err(f.wrong("unsupported JSON Schema keyword or dialect")),
            }
        }
        let mut r = vec![];
        let has = |t| types.is_empty() || types.contains(&t);
        if has("object") {
            r.push(Kind::Obj(object))
        }
        if has("array") {
            r.push(Kind::Array(list))
        }
        if has("string") {
            r.push(Kind::Str(text))
        }
        if has("null") {
            r.push(Kind::Null)
        }
        if has("boolean") {
            r.extend([Kind::Bool(false), Kind::Bool(true)])
        }
        if has("number") || has("integer") {
            number.integer = !has("number");
            r.push(Kind::Num(number))
        }
        for c in clauses {
            r = self.meet(&r, &c, &at)?
        }
        self.active.pop();
        Ok(r)
    }
}
fn nonempty<'a>(a: &At<'a>) -> Result<Vec<At<'a>>> {
    let v = a.list()?;
    if v.is_empty() {
        Err(a.wrong("empty list"))
    } else {
        Ok(v)
    }
}
fn decimal(a: &At<'_>) -> Result<Decimal> {
    let Value::Number(n) = a.value else {
        return Err(a.wrong("number required"));
    };
    Decimal::parse(n.as_written()).ok_or_else(|| a.wrong("decimal exponent out of range"))
}
