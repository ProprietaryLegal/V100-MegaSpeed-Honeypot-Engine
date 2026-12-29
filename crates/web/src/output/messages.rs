// SPDX-License-Identifier: Apache-2.0
use super::{Block, Finish, Head, Wire};
use json::{Value, object};
use std::io;

fn stop_fields(end: Option<&Finish>) -> (Value, Value) {
    match end {
        None => (Value::Null, Value::Null),
        Some(Finish::Natural) => ("end_turn".into(), Value::Null),
        Some(Finish::Matched(s)) => ("stop_sequence".into(), s.clone().into()),
        Some(Finish::Tools) => ("tool_use".into(), Value::Null),
        Some(Finish::Length) => ("max_tokens".into(), Value::Null),
    }
}

fn event(wire: &mut Wire, kind: &str, body: Value) -> io::Result<()> {
    wire.event(Some(kind), typed(kind, body)?)
}

fn typed(kind: &str, mut body: Value) -> io::Result<Value> {
    let Value::Object(fields) = &mut body else { return Err(super::fault("invalid event")) };
    fields.set("type", kind);
    Ok(body)
}

pub(super) fn start(wire: &mut Wire, index: usize, block: Value) -> io::Result<()> {
    event(wire, "content_block_start", object! { "index" => index, "content_block" => block })
}

pub(super) fn delta(wire: &mut Wire, index: usize, delta: Value) -> io::Result<()> {
    event(wire, "content_block_delta", object! { "index" => index, "delta" => delta })
}

pub(super) fn stop(wire: &mut Wire, index: usize) -> io::Result<()> {
    event(wire, "content_block_stop", object! { "index" => index })
}

impl Head {
    // Local clients round-trip an opaque identifier. It carries no provider attestation.
    pub(super) fn signature(&self, index: usize) -> String {
        format!("local-{}-{index}", self.id)
    }

    pub(super) fn message(&self, blocks: Vec<Block>, end: Option<&Finish>) -> Value {
        let (reason, sequence) = stop_fields(end);
        let content = blocks
            .into_iter()
            .enumerate()
            .map(|(i, block)| match block {
                Block::Thinking(text) => object! { "type" => "thinking", "thinking" => text, "signature" => self.signature(i) },
                Block::Text(text) => object! { "type" => "text", "text" => text },
                Block::Tool { id, name, input, .. } => object! { "type" => "tool_use", "id" => id, "name" => name, "input" => input },
            })
            .collect::<Vec<_>>();
        object! {
            "type" => "message", "id" => self.id.as_str(), "role" => "assistant", "model" => self.model.as_str(), "content" => content,
            "stop_reason" => reason, "stop_sequence" => sequence,
            "usage" => object! {
                "input_tokens" => self.prompt - self.cached, "cache_creation_input_tokens" => 0,
                "cache_read_input_tokens" => self.cached, "output_tokens" => self.written
            }
        }
    }

    pub(super) fn message_start(&self, wire: &mut Wire) -> io::Result<()> {
        event(wire, "message_start", object! { "message" => self.message(vec![], None) })
    }

    pub(super) fn message_end(&self, wire: &mut Wire, end: &Finish) -> io::Result<()> {
        let (reason, sequence) = stop_fields(Some(end));
        event(
            wire,
            "message_delta",
            object! {
                "delta" => object! { "stop_reason" => reason, "stop_sequence" => sequence },
                "usage" => object! { "output_tokens" => self.written }
            },
        )?;
        wire.last(Some("message_stop"), object! { "type" => "message_stop" })
    }
}
