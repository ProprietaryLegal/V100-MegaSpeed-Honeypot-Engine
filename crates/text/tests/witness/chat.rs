// SPDX-License-Identifier: Apache-2.0
//! Convert the same Jinja inputs to the web door's conversation, independently of the renderer.
use json::{At, Value};
use std::io::BufRead;
use text::{
    Address, Call, Choice, Conversation, Form, Instruction, Message, Part, Thinking, Tokenizer,
    Tool, form,
};
use units::Word;

fn field<'a>(v: &At<'a>, key: &str) -> Option<&'a str> {
    v.may(key).unwrap().map(|s| s.text().unwrap())
}

fn message(m: At<'_>) -> Message {
    let content = m.field("content").unwrap();
    let parts = match content.value {
        Value::Text(s) => vec![Part::Text(s.clone())],
        Value::Null => vec![],
        _ => content
            .list()
            .unwrap()
            .into_iter()
            .map(|v| match field(&v, "type").unwrap() {
                "input_text" | "text" => Part::Text(field(&v, "text").unwrap().into()),
                "image_url" => Part::Picture([].into()),
                "video" => Part::Video([].into()),
                other => panic!("{other}"),
            })
            .collect(),
    };
    match field(&m, "role").unwrap() {
        "system" => {
            if let Value::Text(s) = content.value {
                Message::System { text: s.clone() }
            } else {
                Message::Instruction {
                    role: Instruction::System,
                    parts,
                }
            }
        }
        "developer" => Message::Instruction {
            role: Instruction::Developer,
            parts,
        },
        "user" => match field(&m, "timestamp") {
            Some(ts) => Message::TimedUser {
                timestamp: ts.into(),
                parts,
            },
            None => Message::User { parts },
        },
        "assistant" => {
            let calls = m
                .may("tool_calls")
                .unwrap()
                .into_iter()
                .flat_map(|a| a.list().unwrap())
                .map(|v| {
                    let f = v.field("function").unwrap();
                    Call {
                        id: field(&v, "id").unwrap().into(),
                        name: field(&f, "name").unwrap().into(),
                        arguments: f.field("arguments").unwrap().object().unwrap().clone(),
                    }
                })
                .collect();
            let thinking = field(&m, "reasoning_content")
                .or_else(|| field(&m, "reasoning"))
                .map(String::from);
            let address = if let Some(name) = field(&m, "name") {
                Address::From(name.into())
            } else if let Some(to) = field(&m, "recipient") {
                Address::To {
                    recipient: to.into(),
                    end_turn: m.field("end_turn").unwrap().yes().unwrap(),
                }
            } else if let Value::Text(text) = content.value {
                return Message::Assistant {
                    thinking,
                    text: text.clone(),
                    calls,
                };
            } else {
                Address::Default
            };
            Message::Addressed {
                address,
                content: match content.value {
                    Value::Text(t) => text::Content::Text(t.clone()),
                    _ => text::Content::Parts(parts),
                },
                thinking,
                calls,
            }
        }
        "tool" => match field(&m, "name") {
            Some(name) => Message::NamedTool {
                name: name.into(),
                parts,
            },
            None => Message::Tool {
                call: field(&m, "tool_call_id").unwrap().into(),
                parts,
            },
        },
        other => panic!("{other}"),
    }
}

pub fn chats(tok: Tokenizer, family: &str, rows: impl BufRead) -> usize {
    let form = form(family, tok).unwrap();
    let mut count = 0;
    for row in rows.lines() {
        let data = json::parse(row.unwrap().as_bytes()).unwrap();
        let v = data.at("cases").list().unwrap();
        let messages = v[0].list().unwrap().into_iter().map(message).collect();
        let mut own = v[2].object().unwrap().clone();
        let defs = v[1].list().unwrap();
        let tools = if defs.iter().any(|d| field(d, "type") == Some("namespace")) {
            own.set("tools", v[1].value.clone());
            vec![]
        } else {
            defs.iter()
                .map(|d| {
                    let f = d.field("function").unwrap();
                    Tool {
                        name: field(&f, "name").unwrap().into(),
                        description: field(&f, "description").map(String::from),
                        parameters: f.field("parameters").unwrap().object().unwrap().clone(),
                    }
                })
                .collect()
        };
        let chat = Conversation {
            messages,
            tools,
            own,
            thinking: Thinking::AsUsual,
            choice: Choice::Free,
        };
        let expected = v[3].text().unwrap();
        let ids: Vec<Word> = v[4]
            .list()
            .unwrap()
            .iter()
            .map(|id| Word(id.whole().unwrap()))
            .collect();
        count += 1;
        assert_eq!(
            form.render(&chat).unwrap(),
            expected,
            "{family} row {count}"
        );
        assert_eq!(form.prompt(&chat).unwrap(), ids, "{family} row {count}");
    }
    count
}
