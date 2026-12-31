// SPDX-License-Identifier: Apache-2.0
//! One answer owns its byte tail, potential stop prefix and envelope parser.
//! Processing one word at a time makes batching unobservable to the web door.

mod atem;
mod envelope;
mod deepseek;
mod invoke;

use crate::{
    Conversation, Heard, Piece, Reader, Tokenizer, Tool,
    forms::{self, Dialect},
};
use envelope::Envelope;
use std::sync::Arc;
use units::Word;

pub(crate) fn open(
    tok: Arc<Tokenizer>,
    chat: Option<(Dialect, &Conversation)>,
    stops: &[String],
    ends: &[Word],
) -> Box<dyn Reader> {
    let parser = chat.map(|(dialect, conversation)| {
        let tools =
            forms::schemas(conversation).expect("reader needs a conversation accepted by prompt");
        let used = conversation
            .messages
            .iter()
            .flat_map(forms::calls)
            .map(|c| c.id.clone())
            .collect();
        Envelope::new(
            dialect,
            dialect == Dialect::DeepSeek && forms::deepseek::budget(conversation).expect("validated effort").is_some(),
            Calls {
                tools,
                used,
                next: 1,
            },
        )
    });
    Box::new(Answer {
        tok,
        parser,
        ends: ends.to_vec(),
        bytes: Vec::new(),
        stops: stops.to_vec(),
        pending: String::new(),
        done: false,
    })
}

struct Answer {
    tok: Arc<Tokenizer>,
    parser: Option<Envelope>,
    ends: Vec<Word>,
    bytes: Vec<u8>,
    stops: Vec<String>,
    pending: String,
    done: bool,
}

impl Answer {
    // A truncated code point is held, including at a length limit. A complete
    // replacement character or an actually invalid byte is not a truncation.
    fn decode(&mut self, word: Word) {
        self.bytes
            .extend_from_slice(self.tok.bytes(word).expect("model emitted an unknown word"));
        let mut pos = 0;
        while pos < self.bytes.len() {
            match std::str::from_utf8(&self.bytes[pos..]) {
                Ok(s) => {
                    self.pending.push_str(s);
                    pos = self.bytes.len();
                }
                Err(err) => {
                    let end = pos + err.valid_up_to();
                    self.pending
                        .push_str(std::str::from_utf8(&self.bytes[pos..end]).unwrap());
                    pos = end;
                    let Some(len) = err.error_len() else {
                        break;
                    };
                    self.pending.push(char::REPLACEMENT_CHARACTER);
                    pos += len;
                }
            }
        }
        self.bytes.drain(..pos);
    }

    fn emit(&mut self, n: usize, out: &mut Vec<Piece>) {
        if n == 0 {
            return;
        }
        let text = &self.pending[..n];
        match &mut self.parser {
            Some(parser) => parser.feed(text, out),
            None => out.push(Piece::Text(text.into())),
        }
        self.pending.drain(..n);
    }
    fn finish(&mut self, out: &mut Vec<Piece>, eos: bool) {
        self.emit(self.pending.len(), out);
        if let Some(parser) = &mut self.parser {
            parser.end(out, eos);
        }
        self.done = true;
    }
}

impl Reader for Answer {
    fn holds_text(&self) -> bool {
        !self.bytes.is_empty() || !self.pending.is_empty() || self.parser.as_ref().is_some_and(Envelope::holds_text)
    }
    fn constrained(&mut self) {
        if let Some(parser) = &mut self.parser {
            parser.constrained = true;
        }
    }
    fn read(&mut self, words: &[Word]) -> Heard {
        let mut pieces = vec![];
        let mut stopped = None;
        for &word in words {
            if self.done {
                break;
            }
            let end = self.ends.contains(&word).then_some(self.pending.len());
            if end.is_some() {
                // The end marker can complete a caller's stop, but is never emitted.
                let mark = self.tok.bytes(word).expect("validated end word");
                self.pending
                    .push_str(std::str::from_utf8(mark).expect("end marker is text"));
            } else {
                self.decode(word);
            }
            if let Some((i, stop)) = self
                .stops
                .iter()
                .filter_map(|s| self.pending.find(s).map(|i| (i, s)))
                .filter(|(i, _)| end.is_none_or(|pos| *i <= pos))
                .min_by_key(|p| p.0)
            {
                stopped = Some(stop.clone());
                self.pending.truncate(i);
                self.finish(&mut pieces, false);
                break;
            }
            if let Some(pos) = end {
                self.pending.truncate(pos);
                self.finish(&mut pieces, true);
                break;
            }
            let keep = overlap(&self.pending, self.stops.iter().map(String::as_str));
            self.emit(self.pending.len() - keep, &mut pieces);
        }
        Heard { pieces, stopped }
    }

    fn end(&mut self) -> Vec<Piece> {
        let mut pieces = vec![];
        if !self.done {
            self.finish(&mut pieces, false);
        }
        pieces
    }
}

fn overlap<'a>(s: &str, marks: impl Iterator<Item = &'a str>) -> usize {
    marks
        .map(|mark| {
            let n = mark.len().saturating_sub(1).min(s.len());
            (1..=n)
                .rev()
                .find(|&k| s.as_bytes().ends_with(&mark.as_bytes()[..k]))
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

struct Calls {
    tools: Vec<Tool>,
    used: Vec<String>,
    next: usize,
}
impl Calls {
    fn begin(&mut self, name: &str, out: &mut Vec<Piece>) -> String {
        // Some Muse replies qualify a bare function. An exact qualified offer always wins.
        let mut name = name;
        if !self.tools.iter().any(|t| t.name == name)
            && let Some((_, short)) = name.rsplit_once('.')
            && self.tools.iter().any(|t| t.name == short)
        {
            name = short;
        }
        self.begin_exact(name, out)
    }

    fn begin_exact(&mut self, name: &str, out: &mut Vec<Piece>) -> String {
        let id = loop {
            let candidate = format!("call_{}", self.next);
            self.next += 1;
            if !self.used.contains(&candidate) {
                break candidate;
            }
        };
        out.push(Piece::Call {
            id,
            name: name.into(),
        });
        name.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Choice, Thinking};

    #[test]
    fn deepseek_does_not_emit_undeclared_or_forbidden_calls_inside_dsml_block() {
        let tok = Arc::new(Tokenizer::from_bytes(include_bytes!("../tests/data/muse.json")).unwrap());
        let dsml = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ghost\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let words = tok.encode_ordinary(dsml);

        // Case 1: no tools offered at all — DSML prose must stay text, never Piece::Call.
        let no_tools = Conversation {
            messages: vec![],
            tools: vec![],
            choice: Choice::Free,
            thinking: Thinking::Off,
            own: Default::default(),
        };
        let mut reader = open(tok.clone(), Some((Dialect::DeepSeek, &no_tools)), &[], &[]);
        let mut pieces = reader.read(&words).pieces;
        pieces.extend(reader.end());
        assert!(
            pieces.iter().all(|p| !matches!(p, Piece::Call { .. })),
            "emitted undeclared tool call with empty tools: {pieces:?}"
        );

        // Case 2: tool declared, but tool_choice is none — must never emit Piece::Call (which triggers HTTP 500 in web).
        let forbidden = Conversation {
            messages: vec![],
            tools: vec![Tool { name: "ghost".into(), description: None, parameters: Default::default() }],
            choice: Choice::Never,
            thinking: Thinking::Off,
            own: Default::default(),
        };
        let mut reader = open(tok.clone(), Some((Dialect::DeepSeek, &forbidden)), &[], &[]);
        let mut pieces = reader.read(&words).pieces;
        pieces.extend(reader.end());
        assert!(
            pieces.iter().all(|p| !matches!(p, Piece::Call { .. })),
            "emitted forbidden tool call under Choice::Never: {pieces:?}"
        );

        // Case 3: another tool is selected via tool_choice — ghost must stay text.
        let named = Conversation {
            messages: vec![],
            tools: vec![
                Tool { name: "ghost".into(), description: None, parameters: Default::default() },
                Tool { name: "other".into(), description: None, parameters: Default::default() },
            ],
            choice: Choice::This("other".into()),
            thinking: Thinking::Off,
            own: Default::default(),
        };
        let mut reader = open(tok, Some((Dialect::DeepSeek, &named)), &[], &[]);
        let mut pieces = reader.read(&words).pieces;
        pieces.extend(reader.end());
        assert!(
            pieces.iter().all(|p| !matches!(p, Piece::Call { .. })),
            "emitted unselected tool call under Choice::This: {pieces:?}"
        );
    }

    #[test]
    fn nano_does_not_open_call_until_arguments_are_complete() {
        let tok = Arc::new(Tokenizer::from_bytes(include_bytes!("../tests/data/muse.json")).unwrap());
        let eos = tok.added_word("<|eot|>").unwrap();
        let chat = Conversation {
            messages: vec![],
            tools: vec![Tool { name: "count".into(), description: None, parameters: Default::default() }],
            choice: Choice::Free,
            thinking: Thinking::Off,
            own: Default::default(),
        };
        for (raw, expected) in [
            ("[TOOL_CALLS]count[ARGS]{bad}<|eot|>", "[TOOL_CALLS]count[ARGS]{bad}"),
            ("[TOOL_CALLS]count[ARGS]{\"n\":4<|eot|>", "[TOOL_CALLS]count[ARGS]{\"n\":4"),
            ("[TOOL_CALLS]count<|eot|>", "[TOOL_CALLS]count"),
        ] {
            let mut reader = open(tok.clone(), Some((Dialect::Nano, &chat)), &[], &[eos]);
            let mut pieces = reader.read(&tok.encode(raw)).pieces;
            pieces.extend(reader.end());
            assert!(pieces.iter().all(|p| !matches!(p, Piece::Call { .. })), "nano opened broken call for {raw}: {pieces:?}");
            let text: String = pieces.iter().map(|p| if let Piece::Text(s) = p { s.as_str() } else { panic!("{p:?}") }).collect();
            assert_eq!(text, expected, "nano dropped held text for {raw}: {pieces:?}");
        }
        let mut reader = open(tok.clone(), Some((Dialect::Nano, &chat)), &[], &[eos]);
        let mut pieces = reader.read(&tok.encode("[TOOL_CALLS]count[ARGS]{\"n\":4}<|eot|>")).pieces;
        pieces.extend(reader.end());
        assert_eq!(
            pieces,
            vec![
                Piece::Call { id: "call_1".into(), name: "count".into() },
                Piece::Arguments("{\"n\":4}".into()),
                Piece::CallEnds,
            ]
        );
        // A file full of braces, read word by word. Looked through from its beginning at each of them it would take minutes.
        let code = "fn f() { if a { \\\"}\\\" } else { b } }\\n".repeat(2000);
        let arguments = format!("{{\"q\":\"{code}\"}}");
        let mut reader = open(tok.clone(), Some((Dialect::Nano, &chat)), &[], &[eos]);
        let mut pieces = vec![];
        for word in tok.encode(&format!("[TOOL_CALLS]count[ARGS]{arguments} and then<|eot|>")) {
            pieces.extend(reader.read(&[word]).pieces);
        }
        assert!(matches!(&pieces[..3], [Piece::Call { .. }, Piece::Arguments(s), Piece::CallEnds] if *s == arguments), "{:?}", &pieces[..1]);
        let text: String = pieces[3..].iter().map(|p| if let Piece::Text(s) = p { s.as_str() } else { panic!("{p:?}") }).collect();
        assert_eq!(text, " and then");
    }
}
