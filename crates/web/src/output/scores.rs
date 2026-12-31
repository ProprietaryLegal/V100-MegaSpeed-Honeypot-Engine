// SPDX-License-Identifier: Apache-2.0
//! Match visible reader output against the original token bytes. A stop can
//! hide words, a header consumes words, and one character may need several.
//! A plain completion names every word, also one without text, as vLLM does.
use super::{Format, Piece, fault};
use crate::input::Names;
use json::{Object, Value, object};
use std::{collections::VecDeque, io, sync::Arc};
use talk::{Log, Logs};
use text::Form;

pub(super) struct Scores {
    form: Arc<dyn Form>,
    names: Names,
    /// Words without text are named too.
    every: bool,
    pending: VecDeque<(Vec<u8>, Option<Logs>)>,
    /// With the signs each word adds to the text.
    ready: Vec<(Logs, usize)>,
    offset: usize,
}

impl Scores {
    pub fn new((form, names): (Arc<dyn Form>, Names), format: Format) -> Self {
        Self { form, names, every: format == Format::Plain, pending: VecDeque::new(), ready: vec![], offset: 0 }
    }

    /// The words read so far whose text is still held back.
    pub fn held(&self) -> usize {
        self.pending.iter().filter(|(_, log)| log.is_some()).count()
    }

    /// `read`: the reader gets this word. It gets none that is only a sign of the model's script.
    pub fn push(&mut self, item: Logs, read: bool) -> io::Result<()> {
        let word = item.drawn.word;
        if read && !self.form.ends().contains(&word) {
            let bytes = self.form.spelling(word).ok_or_else(|| fault("unknown scored word"))?;
            self.pending.push_back((bytes, Some(item)));
        } else if self.every {
            self.pending.push_back((vec![], Some(item)));
            self.pass();
        }
        Ok(())
    }

    /// Words without text go out behind the word before them.
    fn pass(&mut self) {
        while let Some((_, item)) = self.pending.pop_front_if(|(bytes, _)| bytes.is_empty()) {
            self.ready.extend(item.map(|log| (log, 0)));
        }
    }

    /// No text comes of these words any more: a header, a call, or what a stop hides.
    pub fn consumed(&mut self) {
        if self.every {
            self.ready.extend(self.pending.drain(..).filter_map(|(_, item)| item.map(|log| (log, 0))));
        } else {
            self.pending.clear();
        }
    }

    pub fn emit(&mut self, piece: &Piece) -> io::Result<()> {
        let Piece::Text(text) = piece else {
            self.consumed();
            return Ok(());
        };
        if text.is_empty() { return Ok(()) }
        let bytes: Vec<_> = self.pending.iter().flat_map(|(b, _)| b.iter().copied()).collect();
        // Text may begin just after a Muse header and finish just before
        // a withheld stop prefix. Use the original bytes even for split UTF-8.
        // Use the first pending occurrence. With stop "llx", both l's in
        // "Hello" become visible together and must keep their separate logs.
        let (start, end) = if !text.contains(char::REPLACEMENT_CHARACTER)
            && let Some(start) = bytes.windows(text.len()).position(|w| w == text.as_bytes())
        {
            (start, start + text.len())
        } else if let Some(span) = locate_lossy(&bytes, text) {
            span
        } else {
            return Err(fault("visible text missing from scored words"));
        };
        let mut at = 0;
        while at < end {
            let (mut bytes, mut item) = self.pending.pop_front().ok_or_else(|| fault("missing word"))?;
            at += bytes.len();
            if at > start && let Some(log) = item.take() {
                self.ready.push((log, bytes.iter().filter(|b| **b & 0xc0 != 0x80).count()));
            }
            // A possible stop or envelope marker can split a single word.
            if at > end {
                bytes.drain(..bytes.len() - (at - end));
                self.pending.push_front((bytes, item));
            }
        }
        self.pass();
        Ok(())
    }

    pub fn take(&mut self, format: Format, stream: bool) -> Option<Value> {
        if stream && self.ready.is_empty() { return None }
        let ready = std::mem::take(&mut self.ready);
        let token = |log: Log| {
            let bytes = self.form.spelling(log.word);
            let spelled = bytes.as_deref().filter(|_| self.names == Names::Text);
            let name = spelled.map_or_else(|| format!("token_id:{}", log.word.0), |b| String::from_utf8_lossy(b).into_owned());
            (name, bytes)
        };
        if format == Format::Plain {
            let mut offsets = vec![];
            let mut names = vec![];
            let mut probs = vec![];
            let mut alternatives = vec![];
            for (item, signs) in ready {
                offsets.push(self.offset);
                self.offset += signs;
                names.push(token(item.drawn).0);
                probs.push(f64::from(item.drawn.value()));
                let mut map = Object::default();
                for log in item.top.into_iter().chain([item.drawn]) {
                    map.set(token(log).0, f64::from(log.value()));
                }
                alternatives.push(map);
            }
            return Some(object! { "tokens" => names, "text_offset" => offsets, "token_logprobs" => probs, "top_logprobs" => alternatives });
        }
        let one = |log: Log| {
            let (name, bytes) = token(log);
            object! { "token" => name, "bytes" => bytes.map_or(Value::Null, Value::from), "logprob" => f64::from(log.value()) }
        };
        let content = ready.into_iter().map(|(item, _)| {
            let Value::Object(mut value) = one(item.drawn) else { unreachable!() };
            value.set("top_logprobs", item.top.into_iter().map(one).collect::<Vec<_>>());
            value
        }).collect::<Vec<_>>();
        Some(object! { "content" => content, "refusal" => Value::Null })
    }
}

/// Decode `bytes` with the same UTF-8 error boundaries as `Answer::decode` and `from_utf8_lossy`,
/// mapping the first match of `text` back to its exact byte span in `bytes`.
fn locate_lossy(bytes: &[u8], text: &str) -> Option<(usize, usize)> {
    let mut decoded = String::with_capacity(bytes.len());
    let mut boundaries = Vec::with_capacity(bytes.len() + 1);
    let mut pos = 0;
    while pos < bytes.len() {
        match std::str::from_utf8(&bytes[pos..]) {
            Ok(valid) => {
                for (offset, ch) in valid.char_indices() {
                    boundaries.push((decoded.len(), pos + offset));
                    decoded.push(ch);
                }
                pos = bytes.len();
            }
            Err(err) => {
                let valid = std::str::from_utf8(&bytes[pos..pos + err.valid_up_to()]).unwrap();
                for (offset, ch) in valid.char_indices() {
                    boundaries.push((decoded.len(), pos + offset));
                    decoded.push(ch);
                }
                pos += err.valid_up_to();
                boundaries.push((decoded.len(), pos));
                decoded.push(char::REPLACEMENT_CHARACTER);
                pos += err.error_len().unwrap_or(bytes.len() - pos);
            }
        }
    }
    boundaries.push((decoded.len(), pos));
    let at = decoded.find(text)?;
    let start = boundaries.binary_search_by_key(&at, |&(d, _)| d).ok()?;
    let end = boundaries.binary_search_by_key(&(at + text.len()), |&(d, _)| d).ok()?;
    Some((boundaries[start].1, boundaries[end].1))
}
