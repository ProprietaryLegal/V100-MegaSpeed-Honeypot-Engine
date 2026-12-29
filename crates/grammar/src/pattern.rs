// SPDX-License-Identifier: Apache-2.0
//! Thompson machine. Positions are the consuming edges reachable without input.
use std::collections::VecDeque;

type Set = Vec<(u32, u32)>;
const LAST: u32 = 0x10ffff;
fn inverse(mut set: Set) -> Set {
    set.sort_unstable();
    let mut from = 0;
    let mut out = vec![];
    for (lo, hi) in set {
        if from < lo {
            out.push((from, lo - 1));
        }
        from = from.max(hi + 1);
    }
    if from <= LAST {
        out.push((from, LAST))
    }
    out
}
fn single(c: char) -> Set {
    vec![(c as u32, c as u32)]
}

enum Expr {
    Match(Set),
    Chain(Vec<Expr>),
    Either(Vec<Expr>),
    Repeat(Box<Expr>, usize, Option<usize>),
}
struct Parser {
    chars: Vec<char>,
    pos: usize,
}
type Result<T> = std::result::Result<T, &'static str>;
impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
    fn next(&mut self) -> Result<char> {
        let c = self.peek().ok_or("unexpected end of expression")?;
        self.pos += 1;
        Ok(c)
    }
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn count(&mut self) -> Result<usize> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1
        }
        self.chars[start..self.pos]
            .iter()
            .collect::<String>()
            .parse()
            .map_err(|_| "bad repetition count")
    }
    fn escape(&mut self) -> Result<Set> {
        let c = self.next()?;
        let set = match c {
            'd' | 'D' => vec![(48, 57)],
            'w' | 'W' => vec![(48, 57), (65, 90), (95, 95), (97, 122)],
            's' | 'S' => vec![
                (9, 13),
                (32, 32),
                (160, 160),
                (0x1680, 0x1680),
                (0x2000, 0x200a),
                (0x2028, 0x2029),
                (0x202f, 0x202f),
                (0x205f, 0x205f),
                (0x3000, 0x3000),
                (0xfeff, 0xfeff),
            ],
            'n' => single('\n'),
            'r' => single('\r'),
            't' => single('\t'),
            'v' => single('\x0b'),
            'f' => single('\x0c'),
            'x' | 'u' => {
                let mut v = 0;
                for _ in 0..if c == 'u' { 4 } else { 2 } {
                    v = v * 16 + self.next()?.to_digit(16).ok_or("bad hex escape")?
                }
                single(char::from_u32(v).ok_or("use a Unicode scalar instead of a surrogate")?)
            }
            c if c.is_ascii_punctuation() => single(c),
            _ => return Err("unsupported escape or backreference"),
        };
        Ok(if c.is_ascii_uppercase() {
            inverse(set)
        } else {
            set
        })
    }
    fn member(&mut self) -> Result<Set> {
        if self.eat('\\') {
            self.escape()
        } else {
            Ok(single(self.next()?))
        }
    }
    fn class(&mut self) -> Result<Set> {
        let invert = self.eat('^');
        let mut set = vec![];
        while !self.eat(']') {
            let left = self.member()?;
            if self.peek() == Some('-') && self.chars.get(self.pos + 1) != Some(&']') {
                self.pos += 1;
                let right = self.member()?;
                match (&left[..], &right[..]) {
                    ([(a, b)], [(c, d)]) if a == b && c == d && a <= c => set.push((*a, *c)),
                    _ => return Err("bad character range"),
                }
            } else {
                set.extend(left)
            }
        }
        Ok(if invert { inverse(set) } else { set })
    }
    fn expr(&mut self, depth: usize) -> Result<Expr> {
        if depth > 128 {
            return Err("expression nesting exceeds 128");
        }
        let mut alternatives = vec![];
        loop {
            let mut seq = vec![];
            while !matches!(self.peek(), None | Some('|' | ')')) {
                let part = match self.next()? {
                    '(' => {
                        if self.eat('?') && !self.eat(':') {
                            return Err("unsupported group or lookaround");
                        }
                        let x = self.expr(depth + 1)?;
                        if !self.eat(')') {
                            return Err("unclosed group");
                        }
                        x
                    }
                    '[' => Expr::Match(self.class()?),
                    '.' => Expr::Match(inverse(vec![(10, 10), (13, 13), (0x2028, 0x2029)])),
                    '\\' => Expr::Match(self.escape()?),
                    '^' | '$' => return Err("anchors must surround the whole expression"),
                    '*' | '+' | '?' | '{' | '}' | ']' => return Err("unexpected metacharacter"),
                    c => Expr::Match(single(c)),
                };
                let (min, max) = if self.eat('*') {
                    (0, None)
                } else if self.eat('+') {
                    (1, None)
                } else if self.eat('?') {
                    (0, Some(1))
                } else if self.eat('{') {
                    let n = self.count()?;
                    let max = if !self.eat(',') {
                        Some(n)
                    } else if self.peek() == Some('}') {
                        None
                    } else {
                        Some(self.count()?)
                    };
                    if !self.eat('}') || max.is_some_and(|m| m < n) {
                        return Err("bad repetition");
                    }
                    (n, max)
                } else {
                    seq.push(part);
                    continue;
                };
                self.eat('?');
                seq.push(Expr::Repeat(Box::new(part), min, max));
            }
            alternatives.push(Expr::Chain(seq));
            if !self.eat('|') {
                break;
            }
        }
        Ok(Expr::Either(alternatives))
    }
}

#[derive(Default)]
struct Node {
    eps: Vec<usize>,
    edges: Vec<(Set, usize)>,
}
pub(crate) struct Pattern {
    nodes: Vec<Node>,
    distance: Vec<usize>,
}
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub(crate) struct Position(Vec<usize>);
impl Pattern {
    fn node(&mut self) -> Result<usize> {
        if self.nodes.len() >= 65536 {
            return Err("expression exceeds 65536 instructions");
        }
        self.nodes.push(Node::default());
        Ok(self.nodes.len() - 1)
    }
    fn build(&mut self, x: &Expr, start: usize, end: usize) -> Result<()> {
        match x {
            Expr::Match(set) => {
                if !set.is_empty() {
                    self.nodes[start].edges.push((set.clone(), end))
                }
            }
            Expr::Either(parts) => {
                for p in parts {
                    // Repeating the first atom must not re-enter its siblings.
                    let entry = self.node()?;
                    self.nodes[start].eps.push(entry);
                    self.build(p, entry, end)?
                }
            }
            Expr::Chain(parts) => {
                let mut from = start;
                for p in parts {
                    let next = self.node()?;
                    self.build(p, from, next)?;
                    from = next;
                }
                self.nodes[from].eps.push(end);
            }
            Expr::Repeat(p, min, max) => {
                let mut i = start;
                for _ in 0..*min {
                    let j = self.node()?;
                    self.build(p, i, j)?;
                    i = j;
                }
                if let Some(n) = max {
                    for _ in *min..*n {
                        self.nodes[i].eps.push(end);
                        let j = self.node()?;
                        self.build(p, i, j)?;
                        i = j;
                    }
                } else {
                    let j = self.node()?;
                    self.nodes[i].eps.push(j);
                    self.build(p, j, i)?;
                }
                self.nodes[i].eps.push(end);
            }
        }
        Ok(())
    }
    pub fn new(s: &str, search: bool) -> Result<Self> {
        let mut p = Parser {
            chars: s.chars().collect(),
            pos: 0,
        };
        let anchored = p.eat('^');
        let end = p.chars.last() == Some(&'$')
            && p.chars
                .iter()
                .rev()
                .skip(1)
                .take_while(|&&c| c == '\\')
                .count()
                % 2
                == 0;
        if end {
            p.chars.pop();
        }
        let body = p.expr(0)?;
        if p.peek().is_some() {
            return Err("unmatched parenthesis");
        }
        if search && (anchored || end) && matches!(&body,Expr::Either(xs) if xs.len()>1) {
            return Err("group alternatives inside anchors");
        }
        let mut out = Self {
            nodes: vec![Node::default(), Node::default()],
            distance: vec![],
        };
        out.build(&body, 0, 1)?;
        if search && !anchored {
            out.nodes[0].edges.push((vec![(0, LAST)], 0))
        }
        if search && !end {
            out.nodes[1].edges.push((vec![(0, LAST)], 1))
        }
        let mut prev = vec![vec![]; out.nodes.len()];
        for (i, n) in out.nodes.iter().enumerate() {
            for &j in &n.eps {
                prev[j].push((i, 0))
            }
            for (_, j) in &n.edges {
                prev[*j].push((i, 1))
            }
        }
        out.distance = vec![usize::MAX; prev.len()];
        out.distance[1] = 0;
        let mut queue = VecDeque::from([1]);
        while let Some(j) = queue.pop_front() {
            for &(i, cost) in &prev[j] {
                let d = out.distance[j] + cost;
                if d < out.distance[i] {
                    out.distance[i] = d;
                    queue.push_back(i)
                }
            }
        }
        Ok(out)
    }
    fn closure(&self, mut ids: Vec<usize>) -> Position {
        let mut k = 0;
        while k < ids.len() {
            for &i in &self.nodes[ids[k]].eps {
                if !ids.contains(&i) {
                    ids.push(i)
                }
            }
            k += 1;
        }
        ids.retain(|&i| i == 1 || !self.nodes[i].edges.is_empty());
        ids.sort_unstable();
        ids.dedup();
        Position(ids)
    }
    pub fn start(&self) -> Position {
        self.closure(vec![0])
    }
    pub fn possible(&self, p: &Position, lo: u32, hi: u32, left: usize) -> bool {
        p.0.iter().any(|&i| {
            self.nodes[i].edges.iter().any(|(set, j)| {
                self.distance[*j] < left && set.iter().any(|&(a, b)| lo <= b && hi >= a)
            })
        })
    }
    pub fn step(&self, p: &Position, c: char, left: usize) -> Option<Position> {
        let mut next = vec![];
        for &i in &p.0 {
            for (set, j) in &self.nodes[i].edges {
                if self.distance[*j] < left
                    && set.iter().any(|&(a, b)| (a..=b).contains(&(c as u32)))
                {
                    next.push(*j)
                }
            }
        }
        if next.is_empty() {
            None
        } else {
            Some(self.closure(next))
        }
    }
    // Follow exactly the still required number of scalars, then the
    // shortest way out. A repeated frontier lets us skip whole cycles.
    pub fn can_finish(&self, p: &Position, need: usize, left: usize) -> bool {
        if need > left {
            return false;
        }
        let enough = |q: &Position, n: usize| {
            q.0.iter().any(|&i| {
                self.distance[i] != usize::MAX
                    && (need.saturating_sub(n)..=left - n).contains(&self.distance[i])
            })
        };
        if enough(p, 0) {
            return true;
        }
        if need == 0 {
            return false;
        }
        let mut seen = std::collections::HashMap::new();
        let mut q = p.clone();
        let mut n = 0;
        while n < need {
            if let Some(prev) = seen.insert(q.clone(), n) {
                n += (need - n) / (n - prev) * (n - prev);
                if n == need {
                    break;
                }
            }
            let next =
                q.0.iter()
                    .flat_map(|&i| self.nodes[i].edges.iter().map(|(_, j)| *j))
                    .collect();
            q = self.closure(next);
            n += 1;
            if q.0.is_empty() {
                return false;
            }
            if enough(&q, n) {
                return true;
            }
        }
        enough(&q, n)
    }
}
impl Position {
    pub fn end(&self) -> bool {
        self.0.contains(&1)
    }
}
