// SPDX-License-Identifier: Apache-2.0
//! News must start with Read and finish with End unless our own stop condition cancels the answer.
//! A lost sender gets an error event rather than a success marker.
mod messages;
mod openai;
mod scores;
use scores::Scores;

use crate::Metrics;
use crate::http::Wire;
use crate::input::{Delivery, Format, Turn, Usage};
use crate::lines::Line;
use json::{Value, object};
use std::io;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;
use talk::{End, Engine, Health, News, Word};
use text::{Choice, Piece};

fn fault(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(super) fn left() -> io::Error {
    io::Error::new(io::ErrorKind::ConnectionAborted, "client left")
}

struct Peer<'a> {
    engine: &'a dyn Engine,
    news: Receiver<News>,
    line: Line,
}

impl Peer<'_> {
    /// In silence it looks so often whether the program is to stop. A client that hangs up and an engine that fails end the news at once.
    const INTERVAL: Duration = Duration::from_millis(100);

    fn next(&self, wire: &mut Wire) -> io::Result<News> {
        loop {
            if crate::shutdown::ending() { return Err(fault("server stopping")) }
            // What the last news brought.
            wire.flush()?;
            let ended = match self.news.recv_timeout(Self::INTERVAL) {
                Ok(news) => return Ok(news),
                Err(RecvTimeoutError::Timeout) => false,
                Err(RecvTimeoutError::Disconnected) => true,
            };
            if self.line.is_gone() { return Err(left()) }
            if let Health::Fault(why) = self.engine.health() { return Err(io::Error::other(why)) }
            if ended { return Err(fault("engine disconnected before End")) }
        }
    }
}

struct Head {
    id: String,
    model: String,
    created: u64,
    format: Format,
    prompt: u32,
    cached: u32,
    written: u32,
    ids: Option<Ids>,
    scores: Option<Scores>,
}

// A choice consumes the pending words. A reader can retain several words
// before emitting text, or emit several pieces for a single word.
struct Ids {
    prompt: Option<Arc<[Word]>>,
    pending: Vec<u32>,
}

enum Finish {
    Natural,
    Matched(String),
    Tools,
    Length,
}

enum Destination {
    Whole(Vec<Block>),
    OpenAi { usage: Usage },
    Messages,
}

enum Block {
    Thinking(String),
    Text(String),
    Tool { id: String, name: String, arguments: String, input: json::Object },
}

// A stream keeps only the current tool's arguments for validation. Text is sent immediately.
enum Active {
    Idle,
    Thinking,
    Text,
    Tool { id: String, name: String, arguments: String },
}

enum Calls {
    Parallel,
    StopAfterFirst,
    KeepFirst,
}

struct Reply {
    head: Head,
    dest: Destination,
    active: Active,
    index: usize,
    calls: usize,
    choice: Choice,
    policy: Calls,
}

impl Reply {
    fn start(&mut self, wire: &mut Wire) -> io::Result<()> {
        if matches!(self.dest, Destination::Whole(_)) {
            return Ok(());
        }
        match self.dest {
            Destination::Messages => self.head.message_start(wire),
            Destination::OpenAi { .. } if self.head.format == Format::Chat => self.delta(wire, object! { "role" => "assistant", "content" => "" }),
            _ => Ok(()),
        }
    }

    fn close(&mut self, wire: &mut Wire) -> io::Result<()> {
        match std::mem::replace(&mut self.active, Active::Idle) {
            Active::Idle => return Ok(()),
            Active::Thinking if matches!(self.dest, Destination::Messages) => {
                messages::delta(wire, self.index, object! { "type" => "signature_delta", "signature" => self.head.signature(self.index) })?;
            }
            Active::Tool { id, name, arguments } => {
                let Ok(Value::Object(input)) = json::parse(arguments.as_bytes()) else {
                    return Err(fault("a tool call did not contain a JSON object"));
                };
                if let Destination::Whole(blocks) = &mut self.dest {
                    blocks.push(Block::Tool { id, name, arguments, input });
                }
                self.calls += 1;
            }
            _ => {}
        }
        if matches!(self.dest, Destination::Messages) {
            messages::stop(wire, self.index)?;
        }
        self.index += 1;
        Ok(())
    }

    fn piece(&mut self, wire: &mut Wire, piece: Piece) -> io::Result<bool> {
        // With ignore_eos, keep reading for text, stops and IDs, but never
        // instruct the caller to execute a second action it did not authorize.
        if matches!(self.policy, Calls::KeepFirst)
            && self.calls > 0
            && matches!(piece, Piece::Call { .. } | Piece::Arguments(_) | Piece::CallEnds | Piece::CallBreaks(_))
        {
            return Ok(false);
        }
        if matches!(self.active, Active::Tool { .. }) && !matches!(piece, Piece::Arguments(_) | Piece::CallEnds | Piece::CallBreaks(_)) {
            return Err(fault("tool call was not closed"));
        }
        if let Some(scores) = &mut self.head.scores {
            scores.emit(&piece)?;
        }
        match piece {
            Piece::Thinking(s) => self.text(wire, s, true)?,
            Piece::Text(s) => self.text(wire, s, false)?,
            Piece::Call { id, name } => {
                if matches!(self.choice, Choice::Never) || matches!(&self.choice, Choice::This(wanted) if *wanted != name) {
                    return Err(fault("reader produced a call forbidden by tool_choice"));
                }
                self.close(wire)?;
                match self.dest {
                    Destination::OpenAi { .. } => {
                        let call = object! { "index" => self.calls, "type" => "function", "id" => id.as_str(),
                        "function" => object! { "name" => name.as_str(), "arguments" => "" } };
                        self.delta(wire, object! { "tool_calls" => vec![call] })?;
                    }
                    Destination::Messages => messages::start(
                        wire,
                        self.index,
                        object! {
                            "type" => "tool_use", "id" => id.as_str(), "name" => name.as_str(), "input" => object! {}
                        },
                    )?,
                    Destination::Whole(_) => {}
                }
                self.active = Active::Tool { id, name, arguments: String::new() };
            }
            Piece::Arguments(s) => {
                let Active::Tool { arguments, .. } = &mut self.active else { return Err(fault("arguments outside a tool call")) };
                arguments.push_str(&s);
                match self.dest {
                    Destination::OpenAi { .. } => {
                        let call = object! { "index" => self.calls, "function" => object! { "arguments" => s } };
                        self.delta(wire, object! { "tool_calls" => vec![call] })?;
                    }
                    Destination::Messages => messages::delta(wire, self.index, object! { "type" => "input_json_delta", "partial_json" => s })?,
                    Destination::Whole(_) => {}
                }
            }
            Piece::CallEnds => {
                if !matches!(self.active, Active::Tool { .. }) {
                    return Err(fault("unexpected end of tool call"));
                }
                self.close(wire)?;
                return Ok(matches!(self.policy, Calls::StopAfterFirst));
            }
            Piece::CallBreaks(raw) => {
                let Active::Tool { name, .. } = std::mem::replace(&mut self.active, Active::Idle) else {
                    return Err(fault("unexpected broken tool call"));
                };
                match &mut self.dest {
                    Destination::Whole(blocks) => {
                        if !raw.is_empty() {
                            if let Some(Block::Text(text)) = blocks.last_mut() {
                                text.push_str(&raw);
                                self.active = Active::Text;
                            } else {
                                self.text(wire, raw, false)?;
                            }
                        }
                    }
                    Destination::OpenAi { .. } | Destination::Messages => {
                        let message = format!("the model broke off its call to {name}; nothing of it may be run");
                        wire.abort(&message)?;
                        return Err(fault(&message));
                    }
                }
            }
        }
        Ok(false)
    }

    fn text(&mut self, wire: &mut Wire, s: String, thinking: bool) -> io::Result<()> {
        if s.is_empty() {
            return Ok(());
        }
        if thinking && self.head.format == Format::Plain {
            return Err(fault("unexpected thinking from a text-only reader"));
        }
        let opening = !matches!((&self.active, thinking), (Active::Thinking, true) | (Active::Text, false));
        if opening {
            self.close(wire)?;
            self.active = if thinking { Active::Thinking } else { Active::Text };
        }
        match &mut self.dest {
            Destination::Whole(blocks) => {
                if opening {
                    blocks.push(if thinking { Block::Thinking(s) } else { Block::Text(s) });
                } else if let Some(Block::Thinking(text) | Block::Text(text)) = blocks.last_mut() {
                    text.push_str(&s);
                }
            }
            Destination::Messages => {
                if opening {
                    let block = if thinking {
                        object! { "type" => "thinking", "thinking" => "", "signature" => "" }
                    } else {
                        object! { "type" => "text", "text" => "" }
                    };
                    messages::start(wire, self.index, block)?;
                }
                let delta = if thinking {
                    object! { "type" => "thinking_delta", "thinking" => s }
                } else {
                    object! { "type" => "text_delta", "text" => s }
                };
                messages::delta(wire, self.index, delta)?;
            }
            Destination::OpenAi { .. } => {
                let delta = if self.head.format == Format::Plain {
                    Value::from(s)
                } else if thinking {
                    object! { "reasoning_content" => s.as_str(), "reasoning" => s.as_str() }
                } else {
                    object! { "content" => s }
                };
                self.delta(wire, delta)?;
            }
        }
        Ok(())
    }

    fn finish(mut self, wire: &mut Wire, mut reason: Finish) -> io::Result<()> {
        // A length limit can leave the last character incomplete.
        if let Some(scores) = &mut self.head.scores {
            scores.consumed();
        }
        if matches!(self.active, Active::Tool { .. }) {
            if matches!(reason, Finish::Natural) {
                return Err(fault("reader ended inside a tool call"));
            }
            // A limit or stop can cut an argument short. Never promote that
            // fragment to a completed tool. Close the block already on the wire.
            self.active = Active::Idle;
            if matches!(self.dest, Destination::Messages) {
                messages::stop(wire, self.index)?;
            }
        }
        self.close(wire)?;
        if matches!(reason, Finish::Natural) {
            if self.calls > 0 {
                reason = Finish::Tools;
            } else if matches!(self.choice, Choice::Some | Choice::This(_)) {
                return Err(fault("reader ended without the required tool call"));
            }
        }
        match self.dest {
            Destination::Whole(blocks) => {
                let body = match self.head.format {
                    Format::Messages => self.head.message(blocks, Some(&reason)),
                    Format::Response => self.head.response(blocks, &reason),
                    _ => self.head.completion(blocks, &reason),
                };
                wire.json(200, body)
            }
            Destination::Messages => self.head.message_end(wire, &reason),
            Destination::OpenAi { usage } => self.head.completion_end(wire, &reason, usage),
        }
    }
}

pub(super) fn send(wire: &mut Wire, turn: Turn, answer: talk::Answer, metrics: &Metrics) -> io::Result<()> {
    let Turn { engine, mut reader, id, model, created, format, delivery, prompt, prompt_ids, ignored_ends, plain_text, most, choice, parallel, scores } = turn;
    let talk::Answer { news, listening } = answer;
    let peer = Peer { engine: engine.as_ref(), news, line: Line::new(wire.socket(), listening)? };
    // Admission succeeded. The engine may read for minutes before it can report cache usage.
    if matches!(delivery, Delivery::Events { .. }) {
        wire.stream()?;
    }
    let News::Read { known } = peer.next(wire)? else { return Err(fault("first news was not Read")) };
    if known.0 > prompt {
        return Err(fault("engine reported more cached tokens than input tokens"));
    }
    metrics.input.fetch_add(u64::from(prompt), Relaxed);
    metrics.cached.fetch_add(u64::from(known.0), Relaxed);
    let dest = match delivery {
        Delivery::Whole => Destination::Whole(vec![]),
        Delivery::Events { .. } if format == Format::Messages => Destination::Messages,
        Delivery::Events { usage } => Destination::OpenAi { usage },
    };
    let ids = prompt_ids.map(|prompt| Ids { prompt: Some(prompt), pending: Vec::new() });
    let head = Head { id, model, created, format, prompt, cached: known.0, written: 0, ids, scores: scores.map(|s| Scores::new(s, format)) };
    let policy = match (parallel, ignored_ends.is_some()) {
        (true, _) => Calls::Parallel,
        (false, false) => Calls::StopAfterFirst,
        (false, true) => Calls::KeepFirst,
    };
    let mut reply = Reply { head, dest, active: Active::Idle, index: 0, calls: 0, choice, policy };
    reply.start(wire)?;
    let reason = 'news: loop {
        match peer.next(wire)? {
            News::Read { .. } => return Err(fault("duplicate Read")),
            item @ (News::Words(_) | News::Scored(_)) => {
                let (words, mut logs) = match (item, reply.head.scores.is_some()) {
                    (News::Words(words), false) => (words, None),
                    (News::Scored(items), true) => (items.iter().map(|l| l.drawn.word).collect(), Some(items.into_iter())),
                    _ => return Err(fault("wrong kind of score reply")),
                };
                if words.is_empty() {
                    return Err(fault("empty batch of words"));
                }
                // A stop may occur inside a batch. Do not charge for later words.
                for word in words {
                    if reply.head.written == most.0 {
                        return Err(fault("engine exceeded the answer limit"));
                    }
                    reply.head.written += 1;
                    metrics.output.fetch_add(1, Relaxed);
                    if let Some(ids) = &mut reply.head.ids {
                        ids.pending.push(word.0);
                    }
                    let log = logs.as_mut().map(|items| items.next().unwrap());
                    // The model reader seals itself on an end marker even if the desk keeps going.
                    let unread = ignored_ends.as_ref().is_some_and(|ends| ends.contains(&word)) || plain_text.as_ref().is_some_and(|form| form.special(word));
                    if let Some((scores, item)) = reply.head.scores.as_mut().zip(log) {
                        scores.push(item, !unread)?;
                    }
                    if unread {
                        continue;
                    }
                    let heard = reader.read(&[word]);
                    for piece in heard.pieces {
                        if reply.piece(wire, piece)? {
                            break 'news Finish::Tools;
                        }
                    }
                    if let Some(scores) = &mut reply.head.scores && !reader.holds_text() {
                        // Hidden headers and calls cannot supply text in later deltas.
                        scores.consumed();
                    }
                    if let Some(stop) = heard.stopped {
                        break 'news Finish::Matched(stop);
                    }
                }
                reply.numbers(wire)?;
            }
            News::End(end) => {
                for piece in reader.end() {
                    if reply.piece(wire, piece)? {
                        break 'news Finish::Tools;
                    }
                }
                break match end {
                    End::Length => Finish::Length,
                    End::Word(_) => Finish::Natural,
                };
            }
        }
    };
    drop(peer);
    reply.finish(wire, reason)
}
