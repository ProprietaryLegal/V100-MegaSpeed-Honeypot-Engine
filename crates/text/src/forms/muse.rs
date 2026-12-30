// SPDX-License-Identifier: Apache-2.0
//! Muse's recipient headers and ATEM history. All user-controlled values are
//! escaped before inserting delimiters, including nested JSON and tool names.

mod definitions;
mod words;

use super::{
    Address, Body, ChatForm, Conversation, Dialect, Layout, Message, Part, Tokenizer, Unreadable,
    bad, calls, date, dump, offers, reply, settings,
};
use crate::{Call, Effort, Instruction, Thinking};
use json::Value;
use std::borrow::Cow;
use std::fmt::Write;

const TURN: &str = "<|eot|>";
const MORE: &str = "<|eom|>";
pub(super) const PICTURE: &str = "<|patch|>";

/// How the thoughts begin, how what the user is to read begins, and how one follows the other. The first two words of an answer's first part are the last ones of the prompt.
pub(super) const PHRASES: [&str; 3] =
    ["<|start|>assistant to=self<|message|>", "<|start|>assistant to=user<|message|>", "<|eom|><|start|>assistant to=user<|message|>"];

pub(super) fn open(tok: Tokenizer) -> Result<ChatForm, Unreadable> {
    ChatForm::new(
        tok,
        Dialect::Muse,
        &["<|end_of_text|>", TURN],
        &[
            "<|begin_of_text|>",
            "<|start|>",
            "<|message|>",
            MORE,
            PICTURE,
            "<|video|>",
        ],
    )
}

/// What would be a word of the model's script gets a space behind its first sign.
fn esc(s: &str) -> Cow<'_, str> {
    let (mut out, mut done) = (String::new(), 0);
    for (at, _) in s.match_indices('<') {
        let rest = &s[at + 1..];
        if ["|", "image>", "video>"].iter().any(|word| rest.starts_with(word)) {
            out.push_str(&s[done..=at]);
            out.push(' ');
            done = at + 1;
        }
    }
    if done == 0 {
        return Cow::Borrowed(s); // nearly always
    }
    out.push_str(&s[done..]);
    Cow::Owned(out)
}
fn header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}
fn attr(s: &str) -> String {
    header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
fn content(body: Body<'_>) -> String {
    match body {
        Body::Text(s) => esc(s).into_owned(),
        Body::Parts(parts) => {
            let mut s = String::new();
            for part in parts {
                match part {
                    Part::Text(t) => s.push_str(&esc(t)),
                    Part::Picture(_) => s.push_str(PICTURE),
                    Part::Video(_) => s.push_str("<|video|>"),
                }
            }
            s
        }
    }
}
fn instruction(m: &Message) -> Option<(&'static str, String)> {
    match m {
        Message::System { text } => Some(("system", esc(text).into_owned())),
        Message::Instruction { role, parts } => Some((
            match role {
                Instruction::System => "system",
                Instruction::Developer => "developer",
            },
            content(Body::Parts(parts)),
        )),
        _ => None,
    }
}

fn strength(chat: &Conversation, enabled: bool) -> Result<u16, Unreadable> {
    let effort = match chat.own.get("reasoning_effort") {
        Some(Value::Null) => "xhigh",
        Some(v) => v.at("reasoning_effort").text()?,
        None => match chat.thinking {
            Thinking::On(Effort::Low) => "low",
            Thinking::On(Effort::Medium) => "medium",
            Thinking::On(Effort::High) => "high",
            _ => "xhigh",
        },
    };
    let value = match effort {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        "xhigh" | "" => 512,
        _ => {
            return Err(bad(
                "reasoning_effort",
                "expected low, medium, high or xhigh",
            ));
        }
    };
    Ok(if enabled { value } else { 8 })
}

fn schema(value: &Value) -> Option<&Value> {
    let Value::Object(fmt) = value else {
        return None;
    };
    if !matches!(fmt.get("type"),Some(Value::Text(t)) if t=="json_schema") {
        return None;
    }
    let Value::Object(def) = fmt.get("json_schema")? else {
        return None;
    };
    def.get("schema").filter(|v| matches!(v, Value::Object(_)))
}

pub(super) fn render(chat: &Conversation) -> Result<String, Unreadable> {
    let enabled = settings(
        chat,
        &[
            "tools",
            "cutoff_date",
            "current_date",
            "response_format",
            "deferred_render_mode",
            "add_generation_prompt",
        ],
    )?;
    let effort = strength(chat, enabled)?;
    let generation = match chat.own.get("add_generation_prompt") {
        Some(v) => v.at("add_generation_prompt").yes()?,
        None => true,
    };
    let cutoff = match chat.own.get("cutoff_date") {
        None => "2026-02-28",
        Some(Value::Null) => "None",
        Some(v) => v.at("cutoff_date").text()?,
    };
    let today;
    let current = match chat.own.get("current_date") {
        None => {
            today = date::today()?;
            today.as_str()
        }
        Some(Value::Null) => "",
        Some(v) => v.at("current_date").text()?,
    };
    let names_only = match chat.own.get("deferred_render_mode") {
        None => false,
        Some(v) => match v.at("deferred_render_mode").text()? {
            "tool_name_only" => true,
            "tool_name_and_description" => false,
            _ => return Err(bad("deferred_render_mode", "unknown mode")),
        },
    };

    let mut s = format!(
        "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: {cutoff}."
    );
    if !current.is_empty() {
        write!(s, "\n\nCurrent date: {current}.").unwrap();
    }
    let first = chat.messages.first().and_then(instruction);
    let start = usize::from(first.is_some());
    let mut explicit = false;
    if let Some((_, text)) = first
        && !text.is_empty()
    {
        let text = text
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
        explicit = text.to_lowercase().contains("reasoning strength:");
        write!(s, "\n\n{text}").unwrap();
    }
    let tools = offers(chat)?;
    let routes = definitions::render(&mut s, &tools, names_only);
    if let Some(target) = chat.own.get("response_format").and_then(schema) {
        write!(s,"\n\nIn your final response to the user's latest message the output must adhere to the following json schema: {}",esc(&dump(target,Layout::Spaced))).unwrap();
    }
    if !explicit {
        write!(s, "\n\nReasoning strength: {effort}.").unwrap();
    }
    write!(s, "\n\n{routes}{TURN}").unwrap();

    for (i, m) in chat.messages.iter().enumerate().skip(start) {
        if let Some((role, body)) = instruction(m) {
            write!(s, "<|start|>{role}<|message|>{body}{TURN}").unwrap();
        } else if let Some(a) = reply(m) {
            let more = chat.messages.get(i + 1).and_then(reply).is_some();
            assistant(&mut s, a, more).map_err(|e| bad(format!("messages[{i}]"), e))?;
        } else {
            match m {
                Message::User { parts } | Message::TimedUser { parts, .. } => {
                    s.push_str("<|start|>user<|message|>");
                    if let Message::TimedUser { timestamp, .. } = m
                        && !timestamp.is_empty()
                    {
                        write!(s, "[{}] ", header(timestamp)).unwrap();
                    }
                    s.push_str(&content(Body::Parts(parts)));
                    s.push_str(TURN);
                }
                Message::Tool { parts, .. } | Message::NamedTool { parts, .. } => {
                    let name = match m {
                        Message::NamedTool { name, .. } => name,
                        Message::Tool { call, .. } => chat
                            .messages
                            .iter()
                            .flat_map(calls)
                            .rfind(|c| c.id == *call)
                            .map_or(call, |c| &c.name),
                        _ => unreachable!(),
                    };
                    if name.is_empty() {
                        return Err(bad(
                            format!("messages[{i}]"),
                            "tool message has no name or call id",
                        ));
                    }
                    write!(s,"<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output>{TURN}",header(name),attr(name),content(Body::Parts(parts))).unwrap();
                }
                _ => unreachable!(),
            }
        }
    }
    if generation {
        s.push_str("<|start|>assistant");
    }
    Ok(s)
}

fn assistant(s: &mut String, a: super::Reply<'_>, more: bool) -> Result<(), &'static str> {
    if let Some(t) = a.thinking {
        write!(s, "<|start|>assistant to=self<|message|>{}{MORE}", esc(t)).unwrap();
    }
    let body = content(a.body);
    if !a.calls.is_empty() {
        if !body.is_empty() {
            write!(s, "<|start|>assistant to=commentary<|message|>{body}{MORE}").unwrap();
        }
        for (i, call) in a.calls.iter().enumerate() {
            write!(s, "<|start|>assistant to={}<|message|>", header(&call.name)).unwrap();
            atem(s, call);
            s.push_str(if more || i + 1 < a.calls.len() {
                MORE
            } else {
                TURN
            });
        }
    } else if !body.is_empty() || a.thinking.is_none() {
        let (recipient, end) = match a.address {
            Address::Default => ("user", true),
            Address::To {
                recipient,
                end_turn,
            } => match recipient.as_str() {
                "" | "user" => ("user", true),
                "self" | "commentary" => (recipient.as_str(), false),
                _ => (recipient.as_str(), *end_turn),
            },
            Address::From(_) => return Err("Muse expects a recipient"),
        };
        write!(
            s,
            "<|start|>assistant to={}<|message|>{body}{}",
            header(recipient),
            if end { TURN } else { MORE }
        )
        .unwrap();
    }
    Ok(())
}
fn atem(s: &mut String, call: &Call) {
    writeln!(
        s,
        "<atem:function_calls>\n<atem:invoke name=\"{}\">",
        attr(&call.name)
    )
    .unwrap();
    for (key, v) in call.arguments.iter() {
        let val = match v {
            Value::Text(t) => esc(t).into_owned(),
            _ => esc(&dump(v, Layout::Spaced)).into_owned(),
        };
        writeln!(
            s,
            "<atem:parameter name=\"{}\">{val}</atem:parameter>",
            attr(key)
        )
        .unwrap();
    }
    s.push_str("</atem:invoke>\n</atem:function_calls>");
}

#[cfg(test)]
mod tests {
    use super::esc;

    #[test]
    fn a_text_cannot_say_a_word_of_the_script() {
        // As the published template has it: three replacements, one after the other.
        let template = |s: &str| s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>");
        let pieces = ["<", "|", "image>", "video>", "image", ">", "é", " ", "<|", "<image>", "<video>"];
        let mut texts = vec![String::new()];
        for _ in 0..4 {
            texts = texts.iter().flat_map(|text| pieces.iter().map(move |piece| format!("{text}{piece}"))).chain([String::new()]).collect();
        }
        assert!(texts.len() > 11 * 11 * 11 * 11);
        for text in texts {
            assert_eq!(esc(&text), template(&text));
        }
    }
}
