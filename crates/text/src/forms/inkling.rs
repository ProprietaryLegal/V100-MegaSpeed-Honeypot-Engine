// SPDX-License-Identifier: Apache-2.0
//! Inkling sends one message per content part, followed by a separate sampling boundary.

use super::{
    Address, Body, ChatForm, Conversation, Dialect, Layout, Message, Part, Tokenizer, Unreadable,
    bad, calls, dump, number, quote, reply, settings,
};
use crate::{Effort, Instruction, Thinking};
use json::Value;
use std::fmt::Write;

const MODEL: &str = "<|message_model|>";
const END: &str = "<|end_message|>";
const STOP: &str = "<|content_model_end_sampling|>";

pub(super) fn open(tok: Tokenizer) -> Result<ChatForm, Unreadable> {
    ChatForm::new(
        tok,
        Dialect::Inkling,
        &[STOP],
        &[
            MODEL,
            END,
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_invoke_tool_json|>",
            "<|unused_200054|>",
        ],
    )
}

fn effort(chat: &Conversation) -> Result<String, Unreadable> {
    let enabled = settings(chat, &[])?;
    let value = match chat.own.get("reasoning_effort") {
        None => match chat.thinking {
            Thinking::On(Effort::Low) => "0.2",
            Thinking::On(Effort::Medium) => "0.7",
            _ => "0.9",
        },
        Some(Value::Null) => "0.9",
        Some(Value::Number(n)) if (0.0..=0.99).contains(&n.real()) => {
            return Ok(if !enabled || n.real() == 0.0 {
                "0".into()
            } else {
                number(n)
            });
        }
        Some(Value::Text(key)) => match key.trim() {
            "none" => "0",
            "minimal" => "0.1",
            "low" => "0.2",
            "medium" => "0.7",
            "high" => "0.9",
            "xhigh" | "max" => "0.99",
            _ => return Err(bad("reasoning_effort", "unknown Inkling effort")),
        },
        _ => {
            return Err(bad(
                "reasoning_effort",
                "expected a level or a number in [0, 0.99]",
            ));
        }
    };
    Ok(if enabled { value } else { "0" }.into())
}

fn emit(
    s: &mut String,
    header: &str,
    body: Body<'_>,
    skip_empty: bool,
    allow_image: bool,
) -> Result<(), &'static str> {
    match body {
        Body::Text(t) => {
            if !skip_empty || !t.is_empty() {
                write!(s, "{header}<|content_text|>{t}{END}").unwrap();
            }
        }
        Body::Parts(parts) => {
            for p in parts {
                match p {
                    Part::Text(t) => write!(s, "{header}<|content_text|>{t}{END}").unwrap(),
                    Part::Picture(_) if allow_image => {
                        write!(s, "{header}<|content_image|><|unused_200054|>{END}").unwrap()
                    }
                    _ => return Err("Inkling accepts only pictures from a user or tool"),
                }
            }
        }
    }
    Ok(())
}

fn message(s: &mut String, chat: &Conversation, m: &Message) -> Result<(), &'static str> {
    if let Some(a) = reply(m) {
        let name = match a.address {
            Address::Default => "",
            Address::From(name) => name.as_str(),
            Address::To { .. } => return Err("Inkling expects a speaker name"),
        };
        let header = format!("{MODEL}{name}");
        if let Some(t) = a.thinking {
            write!(s, "{header}<|content_thinking|>{t}{END}").unwrap();
        }
        emit(
            s,
            &header,
            a.body,
            a.thinking.is_some() || !a.calls.is_empty(),
            false,
        )?;
        for call in a.calls {
            if !name.is_empty() && name != call.name {
                return Err("speaker and tool name differ");
            }
            write!(
                s,
                "{MODEL}{}<|content_invoke_tool_json|>{{\"name\":{},\"args\":{{",
                call.name,
                quote(&call.name)
            )
            .unwrap();
            let mut pairs: Vec<_> = call.arguments.iter().collect();
            pairs.sort_unstable_by_key(|item| item.0);
            for (i, (key, v)) in pairs.into_iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                write!(s, "{}:{}", quote(key), dump(v, Layout::Compact)).unwrap();
            }
            write!(s, "}}}}{END}").unwrap();
        }
        s.push_str(STOP);
        return Ok(());
    }
    match m {
        Message::System { text } => emit(s, "<|message_system|>", Body::Text(text), false, false),
        Message::Instruction {
            role: Instruction::System,
            parts,
        } => emit(s, "<|message_system|>", Body::Parts(parts), false, false),
        Message::User { parts } => emit(s, "<|message_user|>", Body::Parts(parts), false, true),
        Message::Tool { call, parts } => {
            let mut header = String::from("<|message_tool|>");
            if !call.is_empty() {
                for c in chat
                    .messages
                    .iter()
                    .flat_map(calls)
                    .filter(|c| c.id == *call)
                {
                    header.push_str(&c.name);
                }
            }
            emit(s, &header, Body::Parts(parts), false, true)
        }
        Message::NamedTool { name, parts } => emit(
            s,
            &format!("<|message_tool|>{name}"),
            Body::Parts(parts),
            false,
            true,
        ),
        _ => Err("unsupported Inkling message"),
    }
}

pub(super) fn render(chat: &Conversation) -> Result<String, Unreadable> {
    let level = effort(chat)?;
    let mut s = String::new();
    let tools = super::offers(chat)?;
    if !tools.is_empty() {
        let mut specs = vec![];
        for entry in tools {
            let super::tools::Offer::Loose(f) = entry else {
                return Err(bad("tools", "Inkling expects functions"));
            };
            specs.push(json::object!{
                "name"=>f.tool.name, "type"=>"function",
                "description"=>f.tool.description.unwrap_or_default(),"parameters"=>f.tool.parameters,
            });
        }
        write!(
            s,
            "<|message_system|>tool_declare<|content_xml|>{}{END}",
            dump(&Value::List(specs), Layout::Sorted)
        )
        .unwrap();
    }
    let before = chat
        .messages
        .iter()
        .take_while(|m| {
            matches!(
                m,
                Message::System { .. }
                    | Message::Instruction {
                        role: Instruction::System,
                        ..
                    }
            )
        })
        .count();
    for i in 0..=chat.messages.len() {
        if i == before {
            write!(
                s,
                "<|message_system|><|content_text|>Thinking effort level: {level}{END}"
            )
            .unwrap();
        }
        if let Some(m) = chat.messages.get(i) {
            message(&mut s, chat, m).map_err(|e| bad(format!("messages[{i}]"), e))?;
        }
    }
    Ok(s)
}
