// SPDX-License-Identifier: Apache-2.0
//! Shared form entry points. Each dialect owns its rendering and control vocabulary.

mod date;
pub(crate) mod deepseek;
mod inkling;
mod nano;
mod muse;
mod tools;
pub(crate) use tools::offers;
pub(crate) use tools::schemas;

use crate::{Address, Call, Conversation, Form, Message, Part, Reader, Tokenizer, Unreadable};
use json::Value;
use std::fmt::Write;
use std::sync::Arc;
use units::Word;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dialect {
    Muse,
    Inkling,
    Nano,
    DeepSeek,
}

type Factory = fn(Tokenizer) -> Result<ChatForm, Unreadable>;

/// Pack family names, including the short name of the first family.
pub static FORMS: &[(&str, Factory)] = &[
    ("deepseek_v41", deepseek::open),
    ("muse", muse::open),
    ("muse_glimmer", muse::open),
    ("inkling2", inkling::open),
    ("mistral5", nano::open),
];

pub fn form(family: &str, tokenizer: Tokenizer) -> Result<ChatForm, Unreadable> {
    let make = FORMS
        .iter()
        .find(|(name, _)| *name == family)
        .ok_or_else(|| bad("family", format!("no form for {family}")))?
        .1;
    make(tokenizer)
}

pub struct ChatForm {
    dialect: Dialect,
    tokenizer: Arc<Tokenizer>,
    ends: Vec<Word>,
    history: deepseek::History,
}

fn bad(way: impl Into<String>, what: impl Into<String>) -> Unreadable {
    Unreadable {
        way: way.into(),
        what: what.into(),
    }
}
impl From<json::Wrong> for Unreadable {
    fn from(err: json::Wrong) -> Self {
        bad(err.way, err.what)
    }
}

impl ChatForm {
    fn new(
        tokenizer: Tokenizer,
        dialect: Dialect,
        ends: &[&str],
        required: &[&str],
    ) -> Result<Self, Unreadable> {
        let word = |s: &&str| {
            tokenizer
                .added_word(s)
                .ok_or_else(|| bad("tokenizer", format!("missing {s} for {dialect:?}")))
        };
        for mark in required {
            word(mark)?;
        }
        let ends = ends.iter().map(word).collect::<Result<_, _>>()?;
        Ok(Self {
            dialect,
            tokenizer: Arc::new(tokenizer),
            ends,
            history: deepseek::History::default(),
        })
    }

    /// The exact text sent to the tokenizer, including the start of the assistant reply.
    pub fn render(&self, chat: &Conversation) -> Result<String, Unreadable> {
        match self.dialect {
            Dialect::DeepSeek => Ok(deepseek::render(chat)?.text),
            Dialect::Muse => muse::render(chat),
            Dialect::Inkling => inkling::render(chat),
            Dialect::Nano => Ok(nano::render(&self.tokenizer, chat)?.text),
        }
    }
}

impl Form for ChatForm {
    fn tokenizer(&self) -> Option<&Tokenizer> { Some(&self.tokenizer) }
    fn muse(&self) -> bool { self.dialect == Dialect::Muse }
    fn picture(&self) -> Option<Word> {
        let mark = match self.dialect {
            Dialect::Muse => muse::PICTURE,
            Dialect::DeepSeek => deepseek::PICTURE,
            Dialect::Inkling | Dialect::Nano => return None,
        };
        self.tokenizer.added_word(mark)
    }
    fn files<'a>(&self, chat: &'a Conversation) -> Vec<&'a Arc<[u8]>> {
        if self.dialect == Dialect::DeepSeek { return deepseek::files(chat); }
        chat.messages.iter().flat_map(Message::files).collect()
    }
    fn prompt(&self, chat: &Conversation) -> Result<Vec<Word>, Unreadable> {
        if self.dialect == Dialect::DeepSeek { return self.history.encode(chat, &self.tokenizer); }
        if self.dialect == Dialect::Nano { return Ok(nano::render(&self.tokenizer, chat)?.words); }
        Ok(self.tokenizer.encode(&self.render(chat)?))
    }
    fn plain(&self, text: &str) -> Vec<Word> {
        self.tokenizer.encode(text)
    }
    fn ends(&self) -> &[Word] {
        &self.ends
    }
    fn phrases(&self) -> Vec<Vec<Word>> {
        if self.dialect == Dialect::Muse { muse::PHRASES.iter().map(|text| self.tokenizer.encode(text)).collect() } else { vec![] }
    }
    fn reader(&self, chat: &Conversation, stops: &[String]) -> Box<dyn Reader> {
        crate::reader::open(
            self.tokenizer.clone(),
            Some((self.dialect, chat)),
            stops,
            &self.ends,
        )
    }
    fn plain_reader(&self, stops: &[String]) -> Box<dyn Reader> {
        crate::reader::open(self.tokenizer.clone(), None, stops, &self.ends)
    }
}

pub(crate) fn calls(message: &Message) -> &[Call] {
    match message {
        Message::Assistant { calls, .. } | Message::Addressed { calls, .. } => calls,
        _ => &[],
    }
}

enum Body<'a> {
    Text(&'a str),
    Parts(&'a [Part]),
}

struct Reply<'a> {
    address: &'a Address,
    thinking: Option<&'a str>,
    body: Body<'a>,
    calls: &'a [Call],
}

fn reply(m: &Message) -> Option<Reply<'_>> {
    let (address, thinking, body, calls) = match m {
        Message::Assistant {
            thinking,
            text,
            calls,
        } => (&Address::Default, thinking, Body::Text(text), calls),
        Message::Addressed {
            address,
            thinking,
            content,
            calls,
        } => {
            let body = match content {
                crate::Content::Text(s) => Body::Text(s),
                crate::Content::Parts(parts) => Body::Parts(parts),
            };
            (address, thinking, body, calls)
        }
        _ => return None,
    };
    Some(Reply {
        address,
        thinking: thinking.as_deref().filter(|s| !s.is_empty()),
        body,
        calls,
    })
}

fn settings(chat: &Conversation, known: &[&str]) -> Result<bool, Unreadable> {
    let mut enabled = chat.thinking != crate::Thinking::Off;
    for (key, v) in chat.own.iter() {
        match key {
            "enable_thinking" => enabled = v.at("enable_thinking").yes()?,
            "reasoning_effort" => (),
            _ if known.contains(&key) => (),
            _ => {
                return Err(bad(
                    format!("chat_template_kwargs.{key}"),
                    "unknown setting",
                ));
            }
        }
    }
    Ok(enabled)
}

// Transformers uses json.dumps without HTML escapes. Muse preserves object order and
// spaces. Inkling sorts declarations recursively, but only the first level of call keys.
#[derive(Clone, Copy)]
enum Layout {
    Spaced,
    Compact,
    Sorted,
}
fn quote(s: &str) -> String {
    let mut out = String::new();
    json::write_text(&mut out, s).unwrap();
    out
}
fn number(n: &json::Number) -> String {
    if n.is_whole() {
        return if n.as_written() == "-0" {
            "0".into()
        } else {
            n.as_written().into()
        };
    }
    let s = format!("{:?}", n.real());
    if let Some((v, p)) = s.split_once('e') {
        format!("{v}e{:+03}", p.parse::<i32>().unwrap())
    } else {
        s
    }
}
fn dump(value: &Value, layout: Layout) -> String {
    let (comma, colon) = match layout {
        Layout::Spaced => (", ", ": "),
        _ => (",", ":"),
    };
    match value {
        Value::Object(obj) => {
            let mut entries: Vec<_> = obj.iter().collect();
            if matches!(layout, Layout::Sorted) {
                entries.sort_unstable_by_key(|i| i.0);
            }
            let mut s = String::from("{");
            for (i, (key, val)) in entries.into_iter().enumerate() {
                if i > 0 {
                    s.push_str(comma);
                }
                write!(s, "{}{colon}{}", quote(key), dump(val, layout)).unwrap();
            }
            s.push('}');
            s
        }
        Value::List(items) => format!(
            "[{}]",
            items
                .iter()
                .map(|v| dump(v, layout))
                .collect::<Vec<_>>()
                .join(comma)
        ),
        Value::Number(n) => number(n),
        _ => value.to_string(),
    }
}
