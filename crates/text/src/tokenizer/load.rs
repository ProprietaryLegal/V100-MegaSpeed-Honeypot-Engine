// SPDX-License-Identifier: Apache-2.0
//! Validate all stages before the first prompt. Only offsets (never returned) are immaterial.

use super::{Added, Merge, Rank, Rules, Split, Tokenizer, Word};
use crate::passages::Passages;
use json::{At, Value, Wrong};
use std::collections::HashMap;
use std::sync::Arc;

type Result<T> = std::result::Result<T, Wrong>;

fn keys(at: &At<'_>, allowed: &[&str]) -> Result<()> {
    for (name, _) in at.object()?.iter() {
        if !allowed.contains(&name) {
            return Err(at.wrong(format!("has an unknown field {name}")));
        }
    }
    Ok(())
}
fn require(at: &At<'_>, field: &str, expected: impl Into<Value>) -> Result<()> {
    let item = at.field(field)?;
    let want = expected.into();
    if *item.value != want {
        return Err(item.wrong(format!("is {}, expected {want}", item.value)));
    }
    Ok(())
}
fn list<'a>(at: &At<'a>) -> Result<&'a [Value]> {
    if let Value::List(items) = at.value {
        Ok(items)
    } else {
        Err(at.wrong("must be a list"))
    }
}

pub(super) fn read(root: At<'_>) -> Result<Tokenizer> {
    if root.object()?.get("config").is_some() {
        return tekken(root);
    }
    keys(
        &root,
        &[
            "version",
            "truncation",
            "padding",
            "normalizer",
            "pre_tokenizer",
            "post_processor",
            "decoder",
            "model",
            "added_tokens",
        ],
    )?;
    require(&root, "version", "1.0")?;
    for name in ["truncation", "padding"] {
        require(&root, name, Value::Null)?;
    }
    if let Some(norm) = root.may("normalizer")? {
        keys(&norm, &["type", "normalizers"])?;
        require(&norm, "type", "Sequence")?;
        require(&norm, "normalizers", Value::List(vec![]))?;
    }
    let split = pre(&root.field("pre_tokenizer")?)?;
    byte_level(&root.field("decoder")?)?;
    let bpe = root.field("model")?;
    keys(
        &bpe,
        &[
            "type",
            "dropout",
            "unk_token",
            "continuing_subword_prefix",
            "end_of_word_suffix",
            "fuse_unk",
            "byte_fallback",
            "ignore_merges",
            "vocab",
            "merges",
        ],
    )?;
    require(&bpe, "type", "BPE")?;
    for name in ["dropout", "unk_token"] {
        require(&bpe, name, Value::Null)?;
    }
    for name in ["fuse_unk", "byte_fallback"] {
        require(&bpe, name, false)?;
    }
    for name in ["continuing_subword_prefix", "end_of_word_suffix"] {
        if bpe.may(name)?.is_some() {
            require(&bpe, name, "")?;
        }
    }
    let direct = match bpe.object()?.get("ignore_merges") {
        None => false,
        Some(_) => bpe.field("ignore_merges")?.yes()?,
    };

    let vocab = bpe.field("vocab")?;
    let base = vocab.object()?.len();
    let mut names = HashMap::with_capacity(base);
    for (name, id) in vocab.object()?.iter() {
        let Value::Number(num) = id else {
            return Err(vocab.wrong(format!("bad id for {name}")));
        };
        let id = num
            .as_written()
            .parse::<u32>()
            .map_err(|_| vocab.wrong(format!("bad id for {name}")))?;
        names.insert(name, Word(id));
    }
    let added = root.field("added_tokens")?.list()?;
    let mut total = base;
    for item in &added {
        if !names.contains_key(item.field("content")?.text()?) {
            total += 1;
        }
    }
    let mut book = Book::new(total);
    for a in added {
        keys(
            &a,
            &[
                "id",
                "content",
                "special",
                "normalized",
                "single_word",
                "lstrip",
                "rstrip",
            ],
        )?;
        for flag in ["single_word", "lstrip", "rstrip"] {
            require(&a, flag, false)?;
        }
        // All accepted normalizers are the identity.
        a.field("normalized")?.yes()?;
        let w = Word(a.field("id")?.whole()?);
        let text = a.field("content")?.text()?;
        if let Some(id) = names.get(text)
            && *id != w
        {
            return Err(a.wrong("id disagrees with vocab"));
        }
        book.add(&a, text, w, a.field("special")?.yes()?)?;
    }
    let alphabet = alphabet();
    for (&name, &word) in &names {
        if word.0 as usize >= base {
            return Err(vocab.wrong(format!("{name} is out of range")));
        }
        if book.added.longest(name.as_bytes()) == Some((name.len(), word)) {
            continue;
        }
        let bytes: Option<Vec<_>> = name
            .chars()
            .map(|c| alphabet.get(c as usize).copied().flatten())
            .collect();
        book.insert(
            &vocab,
            word,
            bytes.ok_or_else(|| vocab.wrong(format!("{name} is outside the byte alphabet")))?,
        )?;
    }

    let merges = bpe.field("merges")?;
    let rows = list(&merges)?;
    let mut pairs = HashMap::with_capacity(rows.len());
    let mut joined = String::new();
    for (i, entry) in rows.iter().enumerate() {
        let bad = || merges.wrong(format!("bad pair at [{i}]"));
        let (left, right) = match entry {
            Value::Text(s) => s.split_once(' ').ok_or_else(bad)?,
            Value::List(v) => match v.as_slice() {
                [Value::Text(a), Value::Text(b)] => (a.as_str(), b.as_str()),
                _ => return Err(bad()),
            },
            _ => return Err(bad()),
        };
        joined.clear();
        joined.push_str(left);
        joined.push_str(right);
        let word = |name: &str| names.get(name).copied().ok_or_else(bad);
        let pair = (word(left)?, word(right)?);
        let merge = Merge {
            rank: Rank(u32::try_from(i).map_err(|_| bad())?),
            word: word(&joined)?,
        };
        if pairs.insert(pair, merge).is_some() {
            return Err(merges.wrong(format!("duplicate pair at [{i}]")));
        }
    }
    let bos = post(&root.field("post_processor")?, &book.added)?;
    book.finish(&vocab, split, Rules::Pairs { pairs, direct }, bos)
}

fn byte_level(at: &At<'_>) -> Result<()> {
    keys(
        at,
        &["type", "add_prefix_space", "trim_offsets", "use_regex"],
    )?;
    require(at, "type", "ByteLevel")?;
    for f in ["add_prefix_space", "trim_offsets", "use_regex"] {
        at.field(f)?.yes()?;
    }
    Ok(())
}

fn pre(at: &At<'_>) -> Result<Split> {
    keys(at, &["type", "pretokenizers"])?;
    require(at, "type", "Sequence")?;
    let stages = at.field("pretokenizers")?.list()?;
    let (last, splits) = stages
        .split_last()
        .ok_or_else(|| at.wrong("needs ByteLevel"))?;
    byte_level(last)?;
    require(last, "add_prefix_space", false)?;
    require(last, "use_regex", false)?;
    let mut patterns = vec![];
    for item in splits {
        keys(item, &["type", "pattern", "behavior", "invert"])?;
        require(item, "type", "Split")?;
        require(item, "behavior", "Isolated")?;
        require(item, "invert", false)?;
        let pattern = item.field("pattern")?;
        keys(&pattern, &["Regex"])?;
        patterns.push(pattern.field("Regex")?.text()?);
    }
    Split::recognize(&patterns)
        .ok_or_else(|| at.wrong(format!("unknown split patterns {patterns:?}")))
}

fn post(at: &At<'_>, added: &Added) -> Result<Option<Word>> {
    if at.field("type")?.text()? == "ByteLevel" {
        byte_level(at)?;
        return Ok(None);
    }
    keys(at, &["type", "single", "pair", "special_tokens"])?;
    require(at, "type", "TemplateProcessing")?;
    let specials = at.field("special_tokens")?;
    let [(name, _)] = specials.object()?.iter().collect::<Vec<_>>()[..] else {
        return Err(specials.wrong("expected a single BOS"));
    };
    let Some((len, bos)) = added.longest(name.as_bytes()) else {
        return Err(specials.wrong("BOS is not an added word"));
    };
    if len != name.len() {
        return Err(specials.wrong("unrecognized BOS"));
    }
    let spec = specials.field(name)?;
    keys(&spec, &["id", "tokens", "ids"])?;
    require(&spec, "id", name)?;
    require(&spec, "ids", vec![bos.0])?;
    require(&spec, "tokens", vec![name])?;
    for (key, size) in [("single", 2), ("pair", 4)] {
        let steps = at.field(key)?.list()?;
        if steps.len() != size {
            return Err(at.wrong(format!("unsupported {key} sequence")));
        }
        for (i, s) in steps.iter().enumerate() {
            let (kind, id) = match i {
                1 => ("Sequence", "A"),
                3 => ("Sequence", "B"),
                _ => ("SpecialToken", name),
            };
            keys(s, &[kind])?;
            let p = s.field(kind)?;
            keys(&p, &["id", "type_id"])?;
            require(&p, "id", id)?;
            require(&p, "type_id", i / 2)?;
        }
    }
    Ok(Some(bos))
}

// The ByteLevel alphabet assigns the 68 invisible bytes consecutive code points after Latin-1.
fn alphabet() -> [Option<u8>; 324] {
    let mut map = [None; 324];
    let mut extra = 256;
    for b in 0..=255u8 {
        let i = match b {
            33..=126 | 161..=172 | 174..=255 => b as usize,
            _ => {
                extra += 1;
                extra - 1
            }
        };
        map[i] = Some(b);
    }
    map
}

struct Book {
    vocab: HashMap<Arc<[u8]>, Word>,
    spelling: Vec<Arc<[u8]>>,
    special: Vec<bool>,
    added: Added,
}
impl Book {
    fn new(size: usize) -> Self {
        Self {
            vocab: HashMap::with_capacity(size),
            spelling: vec![Arc::from([]); size],
            special: vec![false; size],
            added: Added::new(),
        }
    }
    fn put(&mut self, at: &At<'_>, w: Word, b: Arc<[u8]>) -> Result<()> {
        let slot = self
            .spelling
            .get_mut(w.0 as usize)
            .ok_or_else(|| at.wrong(format!("id {} is out of range", w.0)))?;
        if !slot.is_empty() || b.is_empty() {
            return Err(at.wrong(format!("empty word or duplicate id {}", w.0)));
        }
        *slot = b;
        Ok(())
    }
    fn add(&mut self, at: &At<'_>, text: &str, w: Word, special: bool) -> Result<()> {
        if !self.added.insert(text, w) {
            return Err(at.wrong("empty or duplicate added word"));
        }
        self.put(at, w, Arc::from(text.as_bytes()))?;
        self.special[w.0 as usize] = special;
        Ok(())
    }
    fn insert(&mut self, at: &At<'_>, w: Word, bytes: Vec<u8>) -> Result<()> {
        let b: Arc<[u8]> = bytes.into();
        self.put(at, w, b.clone())?;
        if self.vocab.insert(b, w).is_some() {
            return Err(at.wrong("duplicate word bytes"));
        }
        Ok(())
    }
    fn finish(
        self,
        at: &At<'_>,
        split: Split,
        rules: Rules,
        bos: Option<Word>,
    ) -> Result<Tokenizer> {
        let mut byte = [Word(0); 256];
        for i in 0..=255u8 {
            byte[i as usize] = *self
                .vocab
                .get([i].as_slice())
                .ok_or_else(|| at.wrong(format!("missing byte {i}")))?;
        }
        if self.spelling.iter().any(|s| s.is_empty()) {
            return Err(at.wrong("a word is missing"));
        }
        Ok(Tokenizer {
            split,
            rules,
            byte,
            vocab: self.vocab,
            spelling: self.spelling,
            special: self.special,
            added: self.added,
            bos,
            passages: Passages::default(),
        })
    }
}

fn tekken(root: At<'_>) -> Result<Tokenizer> {
    // Image and model settings are metadata for the model, not stages of text encoding.
    keys(
        &root,
        &[
            "config",
            "special_tokens",
            "vocab",
            "image",
            "model_settings_builder",
        ],
    )?;
    let config = root.field("config")?;
    keys(
        &config,
        &[
            "pattern",
            "num_vocab_tokens",
            "default_vocab_size",
            "default_num_special_tokens",
            "version",
        ],
    )?;
    require(&config, "version", "v15")?;
    let pattern = config.field("pattern")?;
    if Split::recognize(&[pattern.text()?]) != Some(Split::Tekken) {
        return Err(pattern.wrong(format!("unknown Tekken pattern {}", pattern.value)));
    }
    let specials = root.field("special_tokens")?.list()?;
    let entries = root.field("vocab")?;
    let rows = list(&entries)?;
    let offset = specials.len();
    let total = offset + rows.len();
    require(&config, "default_num_special_tokens", offset)?;
    require(&config, "default_vocab_size", total)?;
    require(&config, "num_vocab_tokens", total)?;
    let mut book = Book::new(total);
    for a in specials {
        keys(&a, &["rank", "is_control", "token_str"])?;
        let w = Word(a.field("rank")?.whole()?);
        if w.0 as usize >= offset {
            return Err(a.wrong("special rank outside the reserved range"));
        }
        book.add(
            &a,
            a.field("token_str")?.text()?,
            w,
            a.field("is_control")?.yes()?,
        )?;
    }
    for (i, entry) in rows.iter().enumerate() {
        let at = entry.at(format!("vocab[{i}]"));
        keys(&at, &["rank", "token_bytes", "token_str"])?;
        let rank: usize = at.field("rank")?.whole()?;
        if rank >= rows.len() {
            return Err(at.wrong("rank outside vocabulary"));
        }
        let word = Word(u32::try_from(offset + rank).map_err(|_| at.wrong("rank too large"))?);
        let encoded = at.field("token_bytes")?;
        let bytes = base64(encoded.text()?).ok_or_else(|| encoded.wrong("invalid base64"))?;
        if let Some(text) = at.may("token_str")?
            && text.text()?.as_bytes() != bytes
        {
            return Err(text.wrong("does not agree with token_bytes"));
        }
        book.insert(&at, word, bytes)?;
    }
    book.finish(&entries, Split::Tekken, Rules::Ranks, None)
}

fn base64(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let mut bits = 0;
    let mut carry = 0u16;
    let data = s.trim_end_matches('=');
    for b in data.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        carry = (carry << 6) | u16::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((carry >> bits) as u8);
            carry &= (1 << bits) - 1;
        }
    }
    (carry == 0 && bits < 6 && bits == 2 * (s.len() - data.len())).then_some(out)
}
