// SPDX-License-Identifier: Apache-2.0
//! Qwen4's tool tags and the pack template's tojson spacing.
use json::{Value, object};
use std::fmt::Write;
use text::{Call, Message, Piece, Tool};

fn spaced(v: &Value) -> String {
    match v {
        Value::List(items) => format!("[{}]", items.iter().map(spaced).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => {
            let pairs = o.iter().map(|(k, v)| format!("{}: {}", Value::from(k), spaced(v))).collect::<Vec<_>>();
            format!("{{{}}}", pairs.join(", "))
        }
        _ => v.to_string(),
    }
}

pub fn offer(out: &mut String, tools: &[Tool], mut mark: impl FnMut(&mut String, u32)) {
    if tools.is_empty() {
        return;
    }
    out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for tool in tools {
        let f = object! {"name"=>tool.name.as_str(), "description"=>json::Perhaps(tool.description.as_deref()), "parameters"=>tool.parameters.clone()};
        writeln!(out, "{}", spaced(&object! {"type"=>"function","function"=>f})).unwrap();
    }
    out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    mark(out, 248058);
    out.push_str("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    mark(out, 248059);
}

pub fn history(out: &mut String, calls: &[Call], mut mark: impl FnMut(&mut String, u32)) {
    for call in calls {
        mark(out, 248058);
        writeln!(out, "\n<function={}>", call.name).unwrap();
        for (key, v) in call.arguments.iter() {
            let value = match v {
                Value::Text(s) => s.clone(),
                _ => spaced(v),
            };
            writeln!(out, "<parameter={key}>\n{value}\n</parameter>").unwrap();
        }
        out.push_str("</function>\n");
        mark(out, 248059);
    }
}

/// Reorder a run only if every tool result has a matching explicit ID.
pub fn ordered(messages: &[Message]) -> Vec<&Message> {
    let mut result: Vec<_> = messages.iter().collect();
    let mut calls: &[Call] = &[];
    let mut i = 0;
    while i < result.len() {
        match result[i] {
            Message::Assistant { calls: c, .. } => calls = c,
            Message::Tool { .. } => {
                let start = i;
                while i < result.len() && matches!(result[i], Message::Tool { .. }) {
                    i += 1;
                }
                let position = |m: &&Message| match m {
                    Message::Tool { call, .. } if !call.is_empty() => calls.iter().position(|c| c.id == *call),
                    _ => None,
                };
                let run = &mut result[start..i];
                if run.iter().all(|m| position(m).is_some()) {
                    run.sort_by_key(position);
                }
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    result
}

/// An incomplete or malformed call must never ask a client to execute anything.
pub fn parse(bytes: &[u8], tools: &[Tool], next_id: impl FnOnce() -> String) -> Option<[Piece; 3]> {
    let data = std::str::from_utf8(bytes).ok()?.replace("\r\n", "\n");
    let body = data.strip_prefix("<tool_call>\n<function=")?.strip_suffix("</function>\n</tool_call>")?;
    let (name, mut rest) = body.split_once(">\n")?;
    let tool = tools.iter().find(|t| t.name == name)?;
    let mut args = json::Object::default();
    while !rest.is_empty() {
        let (key, body) = rest.strip_prefix("<parameter=")?.split_once(">\n")?;
        if key.is_empty() || key.contains(['<', '>', '\n']) || args.get(key).is_some() {
            return None;
        }
        let (value, tail) = body.split_once("\n</parameter>\n")?;
        let kind = tool
            .parameters
            .get("properties")
            .and_then(|v| v.at("").field(key).ok())
            .and_then(|p| p.field("type").ok())
            .and_then(|t| t.text().ok());
        let arg = match kind {
            Some("integer" | "number" | "boolean" | "array" | "object" | "null") => json::parse(value.as_bytes()).ok()?,
            _ => Value::from(value),
        };
        args.set(key, arg);
        rest = tail;
    }
    Some([Piece::Call { id: next_id(), name: name.into() }, Piece::Arguments(Value::from(args).to_string()), Piece::CallEnds])
}
