// SPDX-License-Identifier: Apache-2.0
use super::{Block, Destination, Finish, Format, Head, Reply, Usage, Wire};
use json::{Perhaps, Value, object};
use std::io;

fn reason(end: &Finish) -> &'static str {
    match end {
        Finish::Natural | Finish::Matched(_) => "stop",
        Finish::Tools => "tool_calls",
        Finish::Length => "length",
    }
}

impl Reply {
    pub(super) fn delta(&mut self, wire: &mut Wire, delta: Value) -> io::Result<()> {
        let usage = if let Destination::OpenAi { usage } = self.dest { usage } else { Usage::Nowhere };
        self.head.chunk(wire, delta, Value::Null, usage)
    }

    /// Whoever asks for the numbers of the words has them when their round is over, those too that make no text yet: half a character, a mark that is hidden, the beginning of
    /// a stop. Such a piece is empty but for the numbers, as vLLM's.
    pub(super) fn numbers(&mut self, wire: &mut Wire) -> io::Result<()> {
        let held = self.head.scores.as_ref().map_or(0, |scores| scores.held());
        let ready = self.head.ids.as_ref().is_some_and(|ids| ids.pending.len() > held);
        if ready && matches!(self.dest, Destination::OpenAi { .. }) { self.delta(wire, self.head.nothing()) } else { Ok(()) }
    }
}

impl Head {
    fn usage(&self) -> Value {
        object! {
            "prompt_tokens" => self.prompt, "completion_tokens" => self.written,
            "total_tokens" => u64::from(self.prompt) + u64::from(self.written),
            "prompt_tokens_details" => object! { "cached_tokens" => self.cached }
        }
    }

    fn envelope(&mut self, mut choices: Vec<Value>, stream: bool, last: bool, usage: Option<Value>) -> Value {
        let mut prompt = None;
        // The numbers and the scores of a word go out together. A stop at the end can hide a word's text and its scores, never its number.
        let held = self.scores.as_ref().filter(|_| !last).map_or(0, |scores| scores.held());
        if let (Some(ids), [Value::Object(choice)]) = (&mut self.ids, choices.as_mut_slice()) {
            let later = ids.pending.split_off(ids.pending.len() - held);
            choice.set("token_ids", std::mem::replace(&mut ids.pending, later));
            if let Some(words) = ids.prompt.take() {
                let numbers = words.iter().map(|w| w.0).collect::<Vec<_>>();
                if self.format == Format::Plain {
                    choice.set("prompt_token_ids", numbers);
                } else {
                    prompt = Some(numbers);
                }
            }
        }
        if let (Some(scores), [Value::Object(choice)]) = (&mut self.scores, choices.as_mut_slice())
            && let Some(logs) = scores.take(self.format, stream)
        {
            choice.set("logprobs", logs);
        }
        let kind = match (self.format, stream) {
            (Format::Plain, _) => "text_completion",
            (_, true) => "chat.completion.chunk",
            _ => "chat.completion",
        };
        object! {
            "id" => self.id.as_str(), "object" => kind, "created" => self.created,
            "model" => self.model.as_str(), "choices" => choices, "usage" => Perhaps(usage),
            "prompt_token_ids" => Perhaps(prompt)
        }
    }

    fn nothing(&self) -> Value {
        if self.format == Format::Plain { Value::from("") } else { object! {} }
    }

    fn chunk(&mut self, wire: &mut Wire, delta: Value, finish: Value, usage: Usage) -> io::Result<()> {
        let key = if self.format == Format::Plain { "text" } else { "delta" };
        let last = finish != Value::Null;
        let choice = object! { "index" => 0, key => delta, "logprobs" => Value::Null, "finish_reason" => finish };
        let usage = match usage {
            Usage::Nowhere => None,
            Usage::AtTheEnd => Some(Value::Null),
            Usage::Everywhere => Some(self.usage()),
        };
        wire.event(None, self.envelope(vec![choice], true, last, usage))
    }

    pub(super) fn completion_end(&mut self, wire: &mut Wire, end: &Finish, usage: Usage) -> io::Result<()> {
        self.chunk(wire, self.nothing(), reason(end).into(), usage)?;
        if usage != Usage::Nowhere {
            wire.event(None, self.envelope(vec![], true, true, Some(self.usage())))?;
        }
        wire.last(None, "[DONE]")
    }

    pub(super) fn completion(&mut self, blocks: Vec<Block>, end: &Finish) -> Value {
        let mut text = String::new();
        let mut thoughts = String::new();
        let mut calls = vec![];
        for block in blocks {
            match block {
                Block::Thinking(s) => thoughts.push_str(&s),
                Block::Text(s) => text.push_str(&s),
                Block::Tool { id, name, arguments, .. } => calls.push(object! {
                    "id" => id, "type" => "function", "function" => object! { "name" => name, "arguments" => arguments }
                }),
            }
        }
        let (key, answer) = if self.format == Format::Plain {
            ("text", Value::from(text))
        } else {
            let content = if text.is_empty() && !calls.is_empty() { Value::Null } else { text.into() };
            let message = object! {
                "role" => "assistant", "content" => content,
                "reasoning_content" => Perhaps((!thoughts.is_empty()).then_some(thoughts.as_str())),
                "reasoning" => Perhaps((!thoughts.is_empty()).then_some(thoughts.as_str())),
                "tool_calls" => Perhaps((!calls.is_empty()).then_some(calls))
            };
            ("message", message)
        };
        let choice = object! { "index" => 0, key => answer, "logprobs" => Value::Null, "finish_reason" => reason(end) };
        self.envelope(vec![choice], false, true, Some(self.usage()))
    }

    pub(super) fn response(&self, blocks: Vec<Block>, end: &Finish) -> Value {
        let mut text = String::new();
        for block in blocks {
            if let Block::Text(s) = block {
                text.push_str(&s);
            }
        }
        let (status, details) =
            if matches!(end, Finish::Length) { ("incomplete", object! { "reason" => "max_output_tokens" }) } else { ("completed", Value::Null) };
        let part = object! { "type" => "output_text", "text" => text, "annotations" => Vec::<Value>::new() };
        let msg = object! { "type" => "message", "role" => "assistant", "id" => format!("msg_{}", self.id), "status" => status, "content" => vec![part] };
        object! {
            "id" => self.id.as_str(), "object" => "response", "created_at" => self.created, "model" => self.model.as_str(),
            "status" => status, "error" => Value::Null, "incomplete_details" => details, "output" => vec![msg],
            "usage" => object! {
                "input_tokens" => self.prompt, "output_tokens" => self.written, "total_tokens" => u64::from(self.prompt) + u64::from(self.written),
                "input_tokens_details" => object! { "cached_tokens" => self.cached }
            }
        }
    }
}
