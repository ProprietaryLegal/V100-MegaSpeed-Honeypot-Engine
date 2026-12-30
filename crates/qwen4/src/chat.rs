// SPDX-License-Identifier: Apache-2.0
//! Qwen4's chat form. Files follow the same order as the rendered messages.
use crate::tools;
use std::sync::Arc;
use text::Tool;
use text::{Choice, Conversation, Effort, Form, Heard, Message, Part, Piece, Reader, Thinking, Tokenizer, Unreadable};
use units::Word;

pub struct Chat(Arc<Tokenizer>);

impl Chat {
    pub fn new(tokenizer: Tokenizer) -> Result<Self, String> {
        if tokenizer.vocab_size() != crate::WORDS as usize {
            return Err(format!("unexpected Qwen4 vocabulary {}", tokenizer.vocab_size()));
        }
        for (mark, id) in [
            ("<|endoftext|>", 248044),
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<|vision_start|>", 248053),
            ("<|image_pad|>", pack::qwen4_eyes::IMAGE),
            ("<|vision_end|>", 248054),
            ("<think>", 248068),
            ("</think>", 248069),
            ("<tool_call>", 248058),
            ("</tool_call>", 248059),
        ] {
            if tokenizer.added_word(mark) != Some(Word(id)) {
                return Err(format!("expected Qwen4 token {id} for {mark}"));
            }
        }
        Ok(Self(Arc::new(tokenizer)))
    }

    fn answer(&self, stops: &[String], thinking: bool, tools: &[Tool]) -> Box<dyn Reader> {
        Box::new(Answer {
            tokenizer: self.0.clone(),
            stops: stops.to_vec(),
            thinking,
            pending: vec![],
            tools: tools.to_vec(),
            call: None,
            calls: 0,
        })
    }
}

struct Settings {
    effort: &'static str,
    preserve: bool,
}

fn settings(chat: &Conversation) -> Result<Settings, Unreadable> {
    let mut level = match chat.thinking {
        Thinking::AsUsual => None,
        Thinking::Off => Some("off"),
        Thinking::On(Effort::Low) => Some("low"),
        Thinking::On(Effort::Medium) => {
            return Err(Unreadable { way: "reasoning_effort".into(), what: "Qwen4 supports low, high, xhigh or off".into() });
        }
        Thinking::On(_) => Some("high"),
    };
    let mut enabled = None;
    let mut preserve = true;
    for (key, value) in chat.own.iter() {
        let bad =
            || Unreadable { way: format!("chat_template_kwargs.{key}"), what: "unsupported or conflicting Qwen4 template setting".into() };
        match (key, value) {
            ("enable_thinking" | "reasoning_effort" | "preserve_thinking", json::Value::Null) => {}
            ("enable_thinking", json::Value::Bool(b)) => enabled = Some(*b),
            ("preserve_thinking", json::Value::Bool(b)) => preserve = *b,
            ("reasoning_effort", json::Value::Text(s)) => {
                let named = ["off", "low", "high", "xhigh"].into_iter().find(|v| *v == s).ok_or_else(bad)?;
                if level.is_some_and(|e| e != named) {
                    return Err(bad());
                }
                level = Some(named);
            }
            _ => return Err(bad()),
        }
    }
    let effort = level.unwrap_or(if enabled == Some(false) { "off" } else { "high" });
    if enabled == Some(effort == "off") {
        return Err(Unreadable { way: "chat_template_kwargs.enable_thinking".into(), what: "conflicts with reasoning effort".into() });
    }
    Ok(Settings { effort, preserve })
}

impl Form for Chat {
    fn picture(&self) -> Option<Word> {
        Some(Word(pack::qwen4_eyes::IMAGE))
    }
    fn files<'a>(&self, chat: &'a Conversation) -> Vec<&'a Arc<[u8]>> {
        tools::ordered(&chat.messages).into_iter().flat_map(Message::files).collect()
    }
    fn tokenizer(&self) -> Option<&Tokenizer> {
        Some(&self.0)
    }
    fn script(&self, chat: &Conversation) -> text::Script {
        text::Script::Qwen {
            after: settings(chat).ok().filter(|s| s.effort != "off").map(|_| Word(248069)),
            open: Word(248058),
            close: Word(248059),
        }
    }
    fn prompt(&self, chat: &Conversation) -> Result<Vec<Word>, Unreadable> {
        let bad = |way: &str| Unreadable { way: way.into(), what: "expected a Qwen4 chat with high, low or no thinking".into() };
        if match &chat.choice {
            Choice::Some => chat.tools.is_empty(),
            Choice::This(name) => !chat.tools.iter().any(|tool| tool.name == *name),
            _ => false,
        } {
            return Err(bad("tools"));
        }
        let Settings { effort, preserve } = settings(chat)?;
        let last_user = chat.messages.iter().rposition(|m| matches!(m, Message::User { .. })).unwrap_or(0);
        let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
        let mut words = Vec::new();
        if chat.choice != Choice::Never {
            tools::offer(&mut out, &chat.tools);
        }
        out.push_str("<|im_end|>\n");
        for (i, message) in tools::ordered(&chat.messages).into_iter().enumerate() {
            let unsupported = || bad(&format!("messages[{i}]"));
            out.push_str("<|im_start|>");
            match message {
                Message::System { text } => {
                    out.push_str("system\n");
                    out.push_str(text);
                }
                Message::User { parts }
                | Message::Tool { parts, .. }
                | Message::NamedTool { parts, .. }
                | Message::Instruction { parts, .. } => {
                    let role = match message {
                        Message::User { .. } => "user\n",
                        Message::Instruction { .. } => "system\n",
                        _ => "tool\n",
                    };
                    out.push_str(role);
                    for part in parts {
                        match part {
                            Part::Text(text) => out.push_str(text),
                            Part::Picture(_) => {
                                words.extend(self.0.encode(&out));
                                out.clear();
                                words.extend([Word(248053), Word(pack::qwen4_eyes::IMAGE), Word(248054)]);
                            }
                            Part::Video(_) => return Err(unsupported()),
                        }
                    }
                    if role == "tool\n" {
                        out.push('\n');
                    }
                }
                Message::Assistant { thinking, text, calls } => {
                    out.push_str("assistant\n<think>");
                    if (preserve || i >= last_user)
                        && let Some(s) = thinking
                    {
                        out.push_str(s.trim());
                    }
                    out.push_str("</think>");
                    out.push_str(text.trim());
                    tools::history(&mut out, calls);
                }
                _ => return Err(unsupported()),
            }
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
        if words.is_empty() {
            return Ok(self.0.encode(&out));
        }
        words.extend(self.0.encode(&out));
        Ok(words)
    }

    fn plain(&self, text: &str) -> Vec<Word> {
        self.0.encode(text)
    }
    fn ends(&self) -> &[Word] {
        &[Word(248044), Word(248046)]
    }
    fn reader(&self, chat: &Conversation, stops: &[String]) -> Box<dyn Reader> {
        self.answer(
            stops,
            settings(chat).expect("validated Qwen4 prompt").effort != "off",
            if chat.choice == Choice::Never { &[] } else { &chat.tools },
        )
    }
    fn plain_reader(&self, stops: &[String]) -> Box<dyn Reader> {
        self.answer(stops, false, &[])
    }
}

struct Answer {
    tokenizer: Arc<Tokenizer>,
    stops: Vec<String>,
    thinking: bool,
    pending: Vec<u8>,
    tools: Vec<Tool>,
    call: Option<Vec<u8>>,
    calls: usize,
}

impl Answer {
    fn flush(&mut self, n: usize, pieces: &mut Vec<Piece>) {
        if n > 0 {
            let s = String::from_utf8_lossy(&self.pending[..n]).into_owned();
            pieces.push(if self.thinking { Piece::Thinking(s) } else { Piece::Text(s) });
            self.pending.drain(..n);
        }
    }
}

impl Reader for Answer {
    fn holds_text(&self) -> bool {
        !self.pending.is_empty() || self.call.is_some()
    }

    fn read(&mut self, words: &[Word]) -> Heard {
        let mut pieces = vec![];
        for &word in words {
            if matches!(word.0, 248044 | 248046) {
                continue;
            }
            if !self.thinking && !self.tools.is_empty() && word == Word(248058) && self.call.is_none() {
                self.flush(self.pending.len(), &mut pieces);
                self.call = Some(Vec::new());
            }
            if let Some(call) = &mut self.call {
                call.extend_from_slice(self.tokenizer.bytes(word).expect("Qwen4 tool token"));
                if word == Word(248059) {
                    let bytes = self.call.take().unwrap();
                    if let Some(call) = tools::parse(&bytes, &self.tools, self.calls) {
                        pieces.extend(call);
                        self.calls += 1;
                    } else {
                        pieces.push(Piece::Text(String::from_utf8_lossy(&bytes).into_owned()));
                    }
                }
                continue;
            }
            if self.thinking && word == Word(248069) {
                self.flush(self.pending.len(), &mut pieces);
                self.thinking = false;
                continue;
            }
            self.pending.extend_from_slice(self.tokenizer.bytes(word).expect("word outside Qwen4 vocabulary"));
            let mut keep = self.pending.len();
            for i in 0..self.pending.len() {
                let rest = &self.pending[i..];
                if let Some(stop) = self.stops.iter().find(|s| rest.starts_with(s.as_bytes())).cloned() {
                    self.flush(i, &mut pieces);
                    self.pending.clear();
                    return Heard { pieces, stopped: Some(stop) };
                }
                if self.stops.iter().any(|s| s.as_bytes().starts_with(rest)) {
                    keep = keep.min(i);
                }
            }
            if let Err(e) = std::str::from_utf8(&self.pending[..keep])
                && e.error_len().is_none()
            {
                keep = e.valid_up_to();
            }
            self.flush(keep, &mut pieces);
        }
        Heard { pieces, stopped: None }
    }

    fn end(&mut self) -> Vec<Piece> {
        let mut pieces = vec![];
        if let Some(call) = self.call.take() {
            self.pending.extend(call);
        }
        self.flush(self.pending.len(), &mut pieces);
        pieces
    }
}
