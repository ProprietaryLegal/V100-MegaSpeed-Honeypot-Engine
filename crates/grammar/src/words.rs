// SPDX-License-Identifier: Apache-2.0
use crate::{
    decode::{Decode, Read},
    machine::{Muse, Place, Program, Stack, Task, white},
};
use std::sync::Arc;
use text::Tokenizer;
use units::Word;

/// One vocabulary per model. Cloning it shares the spelling table and tries.
#[derive(Clone)]
pub struct Words(Arc<Table>);
struct Table {
    bytes: Vec<u8>,
    offsets: Vec<usize>,
    full: Trie,
    edges: Trie,
    plain: [Vec<u64>; 5],
    raw: Vec<u64>,
    tags: [Vec<u64>; 3],
    crossing: Trie,
    angled: Trie,
    lengths: Vec<(usize, Vec<u64>)>,
}
struct Trie(Vec<Edge>, Vec<Word>);
struct Edge {
    byte: u8,
    skip: usize,
    digit_end: Option<usize>,
    term: std::ops::Range<usize>,
}
struct Vocab<'a> {
    sorted: Vec<(&'a [u8], Word)>,
}
impl Trie {
    fn build(v: &Vocab<'_>) -> Self {
        let mut t = Self(vec![], v.sorted.iter().map(|p| p.1).collect());
        t.add(&v.sorted, 0, 0);
        t
    }
    fn add(&mut self, mut group: &[(&[u8], Word)], depth: usize, mut start: usize) {
        while !group.is_empty() {
            let byte = group[0].0[depth];
            let n = group.partition_point(|(s, _)| s[depth] == byte);
            let same = &group[..n];
            let term = same.partition_point(|(s, _)| s.len() == depth + 1);
            let i = self.0.len();
            self.0.push(Edge {
                byte,
                skip: 0,
                digit_end: (byte.is_ascii_digit()
                    && same
                        .iter()
                        .all(|(s, _)| s[depth..].iter().all(u8::is_ascii_digit)))
                .then_some(start + n),
                term: start..start + term,
            });
            if n > term {
                self.add(&same[term..], depth + 1, start + term)
            }
            self.0[i].skip = self.0.len();
            start += n;
            group = &group[n..]
        }
    }
    fn walk(&self, range: std::ops::Range<usize>, p: &Program, paths: &[Stack], mask: &mut [u64]) {
        if paths.len() > 1 {
            for s in paths { self.walk(range.clone(), p, std::slice::from_ref(s), mask) }
            return;
        }
        let s = &paths[0];
        // Within a tool tag no byte can change the guard. Walk the
        // literal without cloning the stack or its parameter-name sets.
        if let Some(Task::Lit(bytes, pos)) = s.last()
            && matches!(p.muse, Some(Muse::Tool { .. }))
            && matches!(s.first(), Some(Task::Guard(false)))
        {
            let mut i = range.start;
            let mut end = range.end;
            for &b in &bytes[*pos..] {
                while i < end && self.0[i].byte < b { i = self.0[i].skip }
                if i == end || self.0[i].byte != b { return }
                for w in &self.1[self.0[i].term.clone()] {
                    mask[w.0 as usize / 64] |= 1 << (w.0 % 64);
                }
                end = self.0[i].skip;
                i += 1;
            }
            if i < end {
                let mut tail = s.clone();
                tail.pop();
                self.walk(i..end, p, &[tail], mask);
            }
            return;
        }
        let mut i = range.start;
        while i < range.end {
            let edge = &self.0[i];
            let b = edge.byte;
            // Number words often fill entire subtrees. Once past the
            // leading zero rule, every digit in these subtrees is legal.
            if let Some(end) = edge.digit_end
                && paths.iter().any(|s| p.more_digits(s))
            {
                for w in &self.1[edge.term.start..end] {
                    let word = w.0 as usize;
                    mask[word / 64] |= 1 << (word % 64);
                }
                i = edge.skip;
                continue;
            }
            if paths.len() != 1
                || paths[0].last().is_some_and(|t| match t {
                    t @ (Task::String(..) | Task::Raw(..)) => p.exact_byte(t, b),
                    Task::Lit(bytes, pos) => bytes[*pos] == b,
                    Task::Space => paths[0].len() > 1 || crate::machine::white(b),
                    Task::Colon => crate::machine::white(b) || b == b':',
                    Task::Header => matches!(b, b' ' | b't'),
                    Task::Params(..) => b == b'<' || white(b) && !matches!(p.muse, Some(Muse::Tool { direct: true, .. })),
                    Task::Map(_, _, Place::After) => white(b) || matches!(b, b',' | b'}'),
                    Task::Map(..) => white(b) || matches!(b, b'"' | b'}'),
                    Task::Array(_, _, Place::After) => white(b) || matches!(b, b',' | b']'),
                    Task::Array(..) | Task::Value(_) => {
                        white(b)
                            || matches!(
                                b,
                                b']' | b'n' | b'f' | b't' | b'{' | b'[' | b'"' | b'-' | b'0'..=b'9'
                            )
                    }
                    Task::Number(..) => {
                        white(b)
                            || matches!(
                                b,
                                b'0'..=b'9'
                                    | b'-'
                                    | b'+'
                                    | b'e'
                                    | b'E'
                                    | b'.'
                                    | b','
                                    | b'}'
                                    | b']'
                                    | b'<'
                            )
                    }
                    _ => true,
                })
            {
                // Structural whitespace leaves the stack unchanged.
                let next;
                let live = if white(b) && !p.compact()
                    && paths.iter().all(|s| {
                        matches!(
                            s.last(),
                            Some(
                                Task::Value(_)
                                    | Task::Map(..)
                                    | Task::Array(..)
                                    | Task::Space
                                    | Task::Colon
                                    | Task::Params(..)
                            )
                        )
                    }) {
                    paths
                } else {
                    next = p.advance(paths, b);
                    &next
                };
                if !live.is_empty() {
                    for w in &self.1[edge.term.clone()] {
                        let word = w.0 as usize;
                        mask[word / 64] |= 1 << (word % 64)
                    }
                    if edge.skip > i + 1 {
                        self.walk(i + 1..edge.skip, p, live, mask)
                    }
                }
            }
            i = edge.skip
        }
    }
}
impl Words {
    pub fn new(tok: &Tokenizer) -> Self {
        let len = tok.vocab_size();
        let mut bytes = vec![];
        let mut offsets = vec![0];
        let mut raw = vec![0; len.div_ceil(64)];
        let mut tags: [Vec<u64>; 3] = std::array::from_fn(|_| raw.clone());
        let mut crossing = Vocab { sorted: vec![] };
        let mut plain: [Vec<u64>; 5] = std::array::from_fn(|_| vec![0; len.div_ceil(64)]);
        let mut all = Vocab {
            sorted: Vec::with_capacity(len),
        };
        for i in 0..len {
            let w = Word(i.try_into().unwrap());
            let s = tok.bytes(w).unwrap();
            bytes.extend(s);
            offsets.push(bytes.len());
            if !s.is_empty() {
                all.sorted.push((s, w))
            }
        }
        all.sorted.sort_unstable_by_key(|p| p.0);
        let full = Trie::build(&all);
        let mut sizes = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        let mut angle = Vocab { sorted: vec![] };
        all.sorted.retain(|&(s, w)| {
            let i = w.0 as usize;
            let valid = s.iter().copied().scan(Decode::Ready, |d, b| Some(d.read(b, false).is_some())).all(|v| v);
            let control = s.windows(2).any(|pair| pair == b"<|");
            if s.starts_with(b"|") || control {
                angle.sorted.push((s, w));
            } else if valid {
                raw[i / 64] |= 1 << (i % 64);
            }
            // A close can still be part of raw text. Let the parser decide
            // if another tag follows it, even across word boundaries.
            let close = crate::machine::CLOSE.as_bytes();
            let tail = &s[s.iter().take_while(|&&c| white(c)).count()..];
            let another = !tail.is_empty() && (close.starts_with(tail) || tail.starts_with(close));
            if another || s.iter().enumerate().any(|(i, &b)| b == b'>' && s[i+1..].iter().copied().find(|&c| !white(c)) == Some(b'<') &&
                (close.ends_with(&s[..=i]) || s[..=i].ends_with(close))) {
                crossing.sorted.push((s, w));
            } else if valid && !control {
                let bit = 1 << (i % 64);
                tags[0][i / 64] |= bit;
                if !s.starts_with(b"|") { tags[1][i / 64] |= bit }
                if s.iter().copied().find(|&b| !white(b)) != Some(b'<') { tags[2][i / 64] |= bit }
            }
            let mut d = Decode::Ready;
            let mut chars = 0;
            for &b in s {
                match d.read(b, true) {
                    Some(Read::Quote) => return true,
                    None => return false,
                    Some(Read::Char(_)) => chars += 1,
                    _ => (),
                }
            }
            // The last partial scalar still needs a place.
            sizes
                .entry(chars + usize::from(!d.ready()))
                .or_default()
                .push(i);
            plain[0][i / 64] |= 1 << (i % 64);
            // Control prefixes may begin in the previous word.
            if !s.windows(2).any(|w| w == b"<|") {
                plain[1][i / 64] |= 1 << (i % 64);
                if !s.starts_with(b"|") {
                    plain[2][i / 64] |= 1 << (i % 64)
                }
                if !s.windows(2).any(|w| w == b"</") {
                    plain[3][i / 64] |= 1 << (i % 64);
                    if !matches!(s[0], b'|' | b'/') {
                        plain[4][i / 64] |= 1 << (i % 64)
                    }
                }
            }
            false
        });
        let edges = Trie::build(&all);
        let angled = Trie::build(&angle);
        let mut cumulative = vec![0; len.div_ceil(64)];
        let mut lengths = vec![(0, cumulative.clone())];
        for (n, ids) in sizes {
            for i in ids {
                cumulative[i / 64] |= 1 << (i % 64)
            }
            lengths.push((n, cumulative.clone()))
        }
        Self(Arc::new(Table {
            bytes,
            offsets,
            full,
            edges,
            plain,
            raw,
            tags,
            crossing: Trie::build(&crossing),
            angled,
            lengths,
        }))
    }
    pub fn mask_len(&self) -> usize {
        self.0.plain[0].len()
    }
    pub fn storage_bytes(&self) -> usize {
        let t = &self.0;
        t.lengths
            .iter()
            .map(|(_, v)| v.capacity() * 8)
            .sum::<usize>()
            + t.lengths.capacity() * size_of::<(usize, Vec<u64>)>()
            + t.bytes.capacity()
            + t.offsets.capacity() * size_of::<usize>()
            + (t.plain.iter().map(Vec::capacity).sum::<usize>() + t.raw.capacity() + t.tags.iter().map(Vec::capacity).sum::<usize>()) * 8
            + (t.full.0.capacity() + t.edges.0.capacity() + t.angled.0.capacity() + t.crossing.0.capacity())
                * size_of::<Edge>()
            + (t.full.1.capacity() + t.edges.1.capacity() + t.angled.1.capacity() + t.crossing.1.capacity())
                * size_of::<Word>()
    }
    pub(crate) fn bytes(&self, w: Word) -> Option<&[u8]> {
        let i = w.0 as usize;
        let t = &self.0;
        let end = *t.offsets.get(i + 1)?;
        (end > t.offsets[i]).then(|| &t.bytes[t.offsets[i]..end])
    }
    pub(crate) fn fill(&self, p: &Program, paths: &[Stack], mask: &mut [u64]) {
        let t = &self.0;
        mask.fill(0);
        for s in paths {
            let trie = if let Some(left) = p.plain(s) {
                let (base, trie) = if let Some(Task::Raw(_, _, n)) = s.last() {
                    let slot = if *n == crate::machine::CLOSE.len() { 2 } else { usize::from(*n == 1) };
                    (&t.tags[slot], &t.crossing)
                } else if matches!(s.last(), Some(Task::Talk(..))) {
                    (&t.raw, &t.angled)
                } else {
                    let slot = match s.first() {
                        Some(Task::Guard(lt)) => {
                            1 + usize::from(*lt)
                                + 2 * usize::from(matches!(p.muse, Some(Muse::Tool { .. })))
                        }
                        _ => 0,
                    };
                    (&t.plain[slot], &t.edges)
                };
                let n = t.lengths.partition_point(|(n, _)| *n <= left);
                if n < t.lengths.len() {
                    for ((m, b), allowed) in mask.iter_mut().zip(base).zip(&t.lengths[n - 1].1) {
                        *m |= b & allowed
                    }
                } else {
                    for (m, b) in mask.iter_mut().zip(base) {
                        *m |= *b
                    }
                }
                trie
            } else {
                &t.full
            };
            trie.walk(0..trie.0.len(), p, std::slice::from_ref(s), mask);
        }
    }
}
