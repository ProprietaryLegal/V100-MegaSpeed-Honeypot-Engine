// SPDX-License-Identifier: Apache-2.0
//! One BPE machine. Hugging Face ranks pairs; Tekken ranks their concatenated bytes.

mod load;

use crate::passages::Passages;
use crate::split::Split;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::hash::BuildHasher;
use std::path::Path;
use std::sync::Arc;
use units::Word;

#[derive(Debug)]
pub struct Tokenizer {
    split: Split,
    rules: Rules,
    byte: [Word; 256],
    vocab: HashMap<Arc<[u8]>, Word>,
    spelling: Vec<Arc<[u8]>>,
    special: Vec<bool>,
    added: Added,
    bos: Option<Word>,
    passages: Passages,
}

#[derive(Debug)]
enum Rules {
    Pairs {
        pairs: HashMap<(Word, Word), Merge>,
        direct: bool,
    },
    Ranks,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Rank(u32);

#[derive(Clone, Copy, Debug)]
struct Merge {
    rank: Rank,
    word: Word,
}

#[derive(Debug, PartialEq, Eq)]
pub struct UnknownWord(pub Word);
impl fmt::Display for UnknownWord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "word {} is outside the vocabulary", self.0.0)
    }
}
impl std::error::Error for UnknownWord {}

impl Tokenizer {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, json::Wrong> {
        let path = path.as_ref();
        let data = std::fs::read(path).map_err(|e| json::Wrong {
            way: path.display().to_string(),
            what: e.to_string(),
        })?;
        Self::from_bytes(&data).map_err(|e| json::Wrong {
            way: format!("{}: {}", path.display(), e.way),
            what: e.what,
        })
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, json::Wrong> {
        let value = json::parse(data).map_err(|err| json::Wrong {
            way: "tokenizer".into(),
            what: err.to_string(),
        })?;
        load::read(value.at("tokenizer"))
    }

    pub fn vocab_size(&self) -> usize {
        self.spelling.len()
    }

    /// The split stage alone, before byte mapping, without extracting added words.
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut result = Vec::new();
        self.split.each(text, |s| result.push(s));
        result
    }

    pub fn added_word(&self, mark: &str) -> Option<Word> {
        self.added
            .longest(mark.as_bytes())
            .filter(|(n, _)| *n == mark.len())
            .map(|(_, w)| w)
    }

    /// As for a rendered chat, added words are recognized, but no extra BOS is inserted.
    pub fn encode(&self, text: &str) -> Vec<Word> {
        self.words(text, false, true)
    }

    /// Apply the file's single-sequence post-processor too.
    pub fn encode_with_special_tokens(&self, text: &str) -> Vec<Word> {
        self.words(text, true, true)
    }

    /// Encode untrusted text with all control spellings treated literally.
    pub fn encode_ordinary(&self, text: &str) -> Vec<Word> {
        self.words(text, false, false)
    }

    fn words(&self, mut text: &str, post: bool, extract: bool) -> Vec<Word> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        if post && let Some(bos) = self.bos {
            out.push(bos);
        }
        let mut work = Work::default();
        while extract && let Some((at, len, word)) = self.added.first(text) {
            self.segment(&text[..at], &mut out, &mut work);
            out.push(word);
            text = &text[at + len..];
        }
        self.segment(text, &mut out, &mut work);
        out
    }

    /// What lies between two control words.
    fn segment(&self, s: &str, out: &mut Vec<Word>, work: &mut Work) {
        self.passages.words(s, out, |out| self.fresh(s, out, work));
    }

    fn fresh(&self, s: &str, out: &mut Vec<Word>, work: &mut Work) {
        // A split is independent of its neighbours. For long passages remember
        // recent splits by their range in this answer.
        type Seen<'a> = (&'a str, std::ops::Range<usize>);
        let mut recent = (s.len() >= 32 * 1024).then(|| vec![None::<Seen<'_>>; 4096]);
        self.split.each(s, |part| {
            let bytes = part.as_bytes();
            if bytes.len() == 1 {
                out.push(self.byte[bytes[0] as usize]);
                return;
            }
            let slot = recent.as_mut().map(|table| {
                let index = self.vocab.hasher().hash_one(bytes) as usize % table.len();
                &mut table[index]
            });
            if let Some(Some((previous, range))) = slot.as_deref()
                && *previous == part
            {
                out.extend_from_within(range.clone());
                return;
            }
            let start = out.len();
            if !matches!(self.rules, Rules::Pairs { direct: false, .. })
                && let Some(&word) = self.vocab.get(bytes)
            {
                out.push(word);
            } else {
                work.merge(self, bytes, out);
            }
            if let Some(entry) = slot {
                *entry = Some((part, start..out.len()));
            }
        });
    }

    pub fn bytes(&self, word: Word) -> Result<&[u8], UnknownWord> {
        self.spelling
            .get(word.0 as usize)
            .map(AsRef::as_ref)
            .ok_or(UnknownWord(word))
    }

    /// A word of the model's script, such as the end of a turn.
    pub fn special(&self, word: Word) -> bool {
        self.special.get(word.0 as usize).is_some_and(|special| *special)
    }

    pub fn decode(&self, words: &[Word], skip_special: bool) -> Result<String, UnknownWord> {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &word in words {
            let piece = self.bytes(word)?;
            if !skip_special || !self.special[word.0 as usize] {
                bytes.extend_from_slice(piece);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

#[derive(Debug, Default)]
struct Node {
    word: Option<Word>,
    edges: Vec<(u8, usize)>,
}

#[derive(Debug)]
struct Added {
    /// The signs they begin with, each once.
    initial: Vec<char>,
    nodes: Vec<Node>,
}
impl Added {
    fn new() -> Self {
        Self {
            initial: vec![],
            nodes: vec![Node::default()],
        }
    }
    fn child(&self, i: usize, byte: u8) -> Option<usize> {
        self.nodes[i]
            .edges
            .iter()
            .find(|(b, _)| *b == byte)
            .map(|&(_, index)| index)
    }
    fn insert(&mut self, s: &str, word: Word) -> bool {
        let Some(sign) = s.chars().next() else { return false };
        if !self.initial.contains(&sign) {
            self.initial.push(sign);
        }
        let mut i = 0;
        for b in s.bytes() {
            i = if let Some(j) = self.child(i, b) {
                j
            } else {
                let j = self.nodes.len();
                self.nodes.push(Node::default());
                self.nodes[i].edges.push((b, j));
                j
            };
        }
        self.nodes[i].word.replace(word).is_none()
    }
    /// The first in a text: where it stands, how long it is, and which.
    fn first(&self, text: &str) -> Option<(usize, usize, Word)> {
        let here = |(at, _): (usize, &str)| self.longest(&text.as_bytes()[at..]).map(|(len, word)| (at, len, word));
        match self.initial[..] {
            // Nearly always `<`, and one sign is found many bytes at a time.
            [sign] => text.match_indices(sign).find_map(here),
            _ => text.match_indices(&self.initial[..]).find_map(here),
        }
    }
    fn longest(&self, s: &[u8]) -> Option<(usize, Word)> {
        let mut i = 0;
        let mut best = None;
        for (k, &b) in s.iter().enumerate() {
            let Some(j) = self.child(i, b) else { break };
            i = j;
            if let Some(word) = self.nodes[i].word {
                best = Some((k + 1, word));
            }
        }
        best
    }
}

// Indices are byte positions. A merge only changes the two pairs touching it.
// In the queue ties go to the leftmost occurrence. A removed start or changed
// span invalidates an old candidate, even on very long runs of equal bytes.
#[derive(Default)]
struct Work {
    links: Vec<Link>,
    queue: BinaryHeap<Reverse<Candidate>>,
}

#[derive(Clone, Copy)]
struct Link {
    prev: Option<usize>,
    end: usize,
    word: Word,
}

#[derive(PartialOrd, Ord, PartialEq, Eq)]
struct Candidate {
    rank: Rank,
    start: usize,
    end: usize,
    word: Word,
}

impl Work {
    fn offer(&mut self, t: &Tokenizer, s: &[u8], i: usize) {
        let a = self.links[i];
        let Some(b) = self.links.get(a.end) else {
            return;
        };
        let merge = match &t.rules {
            Rules::Pairs { pairs, .. } => pairs.get(&(a.word, b.word)).copied(),
            Rules::Ranks => t.vocab.get(&s[i..b.end]).map(|&word| Merge {
                rank: Rank(word.0),
                word,
            }),
        };
        if let Some(Merge { rank, word }) = merge {
            self.queue.push(Reverse(Candidate {
                rank,
                start: i,
                end: b.end,
                word,
            }));
        }
    }

    fn merge(&mut self, t: &Tokenizer, s: &[u8], out: &mut Vec<Word>) {
        self.links.clear();
        self.links.extend(s.iter().enumerate().map(|(i, &b)| Link {
            prev: i.checked_sub(1),
            end: i + 1,
            word: t.byte[b as usize],
        }));
        for i in 0..s.len() - 1 {
            self.offer(t, s, i);
        }
        while let Some(Reverse(Candidate {
            start, end, word, ..
        })) = self.queue.pop()
        {
            let mid = self.links[start].end;
            if mid <= start || mid >= end || self.links[mid].end != end {
                continue;
            }
            self.links[mid].end = mid;
            self.links[start].end = end;
            self.links[start].word = word;
            if end < s.len() {
                self.links[end].prev = Some(start);
            }
            if let Some(prev) = self.links[start].prev {
                self.offer(t, s, prev);
            }
            self.offer(t, s, start);
        }
        let mut i = 0;
        while i < s.len() {
            out.push(self.links[i].word);
            i = self.links[i].end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Added, Word};

    /// Against a look for every word at every place, with one first sign and with several, and signs of more than one byte.
    #[test]
    fn control_words_are_found_from_the_left_and_the_longest_first() {
        for words in [&["<a>", "<a", "<|b|>", "<"][..], &["<a>", "<a", "｜b｜", "[c]", "é", "｜", "[c"][..]] {
            let mut added = Added::new();
            for (word, k) in words.iter().zip(0..) {
                assert!(added.insert(word, Word(k)));
            }
            let pieces = ["<", "a", "a>", "<a", ">", "|b|>", "｜", "b｜", "[", "c]", "[c", "é", "x "];
            let mut texts = vec![String::new()];
            for _ in 0..4 {
                texts = texts.iter().flat_map(|text| pieces.iter().map(move |piece| format!("{text}{piece}"))).chain([String::new()]).collect();
            }
            for text in texts {
                let at = |place: usize| words.iter().zip(0..).filter(|(word, _)| text.as_bytes()[place..].starts_with(word.as_bytes())).max_by_key(|(word, _)| word.len()).map(|(word, k)| (place, word.len(), Word(k)));
                assert_eq!(added.first(&text), (0..text.len()).find_map(at), "{text:?}");
            }
        }
    }
}
