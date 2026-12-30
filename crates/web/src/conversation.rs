// SPDX-License-Identifier: Apache-2.0
//! Keep field paths until each part of a request has been checked.
use json::{At, Value, Wrong};
use text::{Call, Choice, Conversation, Effort, Message, Part, Thinking, Tool};

type Read<T> = Result<T, Wrong>;

#[test]
#[ignore = "needs deepseek.py wire rows and the publisher tokenizer"]
fn deepseek_requests() {
    use text::{Form, Tokenizer};
    let tok = Tokenizer::load(std::env::var("VOCAB").unwrap()).unwrap();
    let form = text::form("deepseek_v41", tok).unwrap();
    let input = std::fs::read_to_string(std::env::var("WIRE").unwrap()).unwrap();
    assert_eq!(input.lines().count(), 8);
    for line in input.lines() {
        let v = json::parse(line.as_bytes()).unwrap();
        let row = v.at("row").list().unwrap();
        let ids: Vec<u32> = row[2].list().unwrap().iter().map(|v| v.whole().unwrap()).collect();
        for (api, anthropic) in [(0, false), (1, true)] {
            let (chat, _) = conversation(&row[api], anthropic, true).unwrap();
            let words = form.prompt(&chat).unwrap();
            let first = words.iter().map(|w| w.0).zip(&ids).position(|(x,y)| x != *y);
            assert_eq!(first, None, "messages={anthropic}");
            assert_eq!(words.len(), ids.len());
        }
    }
}

pub(crate) fn only(at: &At<'_>, names: &[&str]) -> Read<()> {
    only_with_nulls(at, names, &[])
}

// Both SDKs serialize absent optional fields as null when replaying an assistant turn.
fn only_with_nulls(at: &At<'_>, names: &[&str], empty: &[&str]) -> Read<()> {
    for (name, value) in at.object()?.iter() {
        if !names.contains(&name) && !(value == &Value::Null && empty.contains(&name)) {
            return Err(at.field(name)?.wrong("is not supported here"));
        }
    }
    Ok(())
}

pub(crate) fn optional_text<'a>(at: &At<'a>, name: &str) -> Read<Option<&'a str>> {
    at.may(name)?.map(|a| a.text()).transpose()
}

pub(crate) fn flag(at: &At<'_>, name: &str, default: bool) -> Read<bool> {
    at.may(name)?.map(|a| a.yes()).transpose().map(|x| x.unwrap_or(default))
}

fn name(at: &At<'_>, key: &str) -> Read<String> {
    let field = at.field(key)?;
    let text = field.text()?;
    if text.is_empty() {
        return Err(field.wrong("must not be empty"));
    }
    Ok(text.into())
}

fn expect_type(at: &At<'_>, expected: &str) -> Read<()> {
    let t = at.field("type")?;
    if t.text()? != expected {
        return Err(t.wrong(format!("must be {expected:?}")));
    }
    Ok(())
}

fn effort(value: &At<'_>, deepseek: bool, own: &mut json::Object) -> Read<Thinking> {
    if deepseek {
        if let Some(set) = own.get("reasoning_effort") && set != value.value {
            return Err(value.wrong("conflicts with chat_template_kwargs.reasoning_effort"));
        }
        if matches!(value.text()?, "max" | "xhigh") {
            own.set("reasoning_effort", value.text()?);
            return Ok(Thinking::On(Effort::High));
        }
    }
    match value.text()? {
        "none" => Ok(Thinking::Off),
        "low" => Ok(Thinking::On(Effort::Low)),
        "medium" => Ok(Thinking::On(Effort::Medium)),
        "high" => Ok(Thinking::On(Effort::High)),
        _ => Err(value.wrong("must be none, low, medium or high")),
    }
}

fn thinking(root: &At<'_>, anthropic: bool, deepseek: bool, own: &mut json::Object) -> Read<Thinking> {
    if !anthropic {
        return root.may("reasoning_effort")?.map(|v| effort(&v, deepseek, own)).transpose().map(|t| t.unwrap_or(Thinking::AsUsual));
    }
    let mut mode = Thinking::AsUsual;
    if let Some(thought) = root.may("thinking")? {
        // The server has one output limit. A budget hint still means thinking on.
        let kind = thought.field("type")?;
        mode = match kind.text()? {
            "disabled" => Thinking::Off,
            "enabled" | "adaptive" => Thinking::On(Effort::AsUsual),
            _ => return Err(kind.wrong("must be enabled, adaptive or disabled")),
        };
    }
    if let Some(config) = root.may("output_config")? && let Some(e) = config.may("effort")? {
        let level = match e.text()? {
            "xhigh" | "max" if !deepseek => Thinking::On(Effort::High),
            "low" | "medium" | "high" | "xhigh" | "max" => effort(&e, deepseek, own)?,
            _ => return Err(e.wrong("must be low, medium, high, xhigh or max")),
        };
        if mode != Thinking::Off { mode = level; }
    }
    Ok(mode)
}

fn tool(item: &At<'_>, anthropic: bool) -> Read<(Tool, Option<bool>)> {
    let (function, parameters) = if anthropic {
        let mut schema = item.field("input_schema")?.object()?.clone();
        if schema.get("type").is_none() { schema.set("type", "object"); }
        (item.clone(), schema)
    } else {
        only(item, &["type", "function", "defer_loading"])?;
        expect_type(item, "function")?;
        let f = item.field("function")?;
        only(&f, &["name", "description", "parameters", "strict", "defer_loading"])?;
        let schema = f.may("parameters")?.map(|p| p.object().cloned()).transpose()?.unwrap_or_default();
        flag(&f, "strict", false)?;
        (f, schema)
    };
    let deferred = function.may("defer_loading")?.or(item.may("defer_loading")?).map(|v| v.yes()).transpose()?;
    Ok((Tool { name: name(&function, "name")?, description: optional_text(&function, "description")?.map(str::to_owned), parameters }, deferred))
}

fn choice(root: &At<'_>, anthropic: bool, tools: &[Tool]) -> Read<(Choice, bool)> {
    let mut parallel = anthropic || flag(root, "parallel_tool_calls", true)?;
    let Some(field) = root.may("tool_choice")? else { return Ok((Choice::Free, parallel)) };
    let choice = if anthropic {
        let kind = field.field("type")?;
        parallel = !flag(&field, "disable_parallel_tool_use", false)?;
        if kind.text()? == "tool" {
            Choice::This(name(&field, "name")?)
        } else {
            match kind.text()? {
                "auto" => Choice::Free,
                "none" => Choice::Never,
                "any" => Choice::Some,
                _ => return Err(kind.wrong("must be auto, none, any or tool")),
            }
        }
    } else if let Value::Text(text) = field.value {
        match text.as_str() {
            "auto" => Choice::Free,
            "none" => Choice::Never,
            "required" => Choice::Some,
            _ => return Err(field.wrong("must be auto, none, required or a named function")),
        }
    } else {
        only(&field, &["type", "function"])?;
        expect_type(&field, "function")?;
        let f = field.field("function")?;
        only(&f, &["name"])?;
        Choice::This(name(&f, "name")?)
    };
    match &choice {
        Choice::Some if tools.is_empty() => Err(field.wrong("requires tools")),
        Choice::This(name) if !tools.iter().any(|t| &t.name == name) => Err(field.wrong(format!("names an undeclared tool {name:?}"))),
        _ => Ok((choice, parallel)),
    }
}

pub(crate) fn conversation(root: &At<'_>, anthropic: bool, deepseek: bool) -> Read<(Conversation, bool)> {
    let mut messages = Vec::new();
    if let Some(system) = root.may("system")? {
        put_system(&system, &mut messages)?;
    }
    let field = root.field("messages")?;
    let items = field.list()?;
    if items.is_empty() && (!deepseek || messages.is_empty()) {
        return Err(field.wrong("must not be empty"));
    }
    for item in items {
        if anthropic {
            message(&item, &mut messages, deepseek)?;
        } else {
            messages.push(chat(&item, deepseek)?);
        }
    }
    // The HTTP converter collapses text blocks before the publisher sees them.
    // Distinct turns are still separated by the form itself, and so are the
    // blocks beside a picture, as the publisher has them.
    if deepseek {
        for m in &mut messages {
            if let Message::User { parts } | Message::Tool { parts, .. } = m
                && parts.len() > 1 {
                let texts = parts.iter().map(|part| if let Part::Text(s) = part { Some(s.as_str()) } else { None });
                if let Some(lines) = texts.collect::<Option<Vec<_>>>() {
                    *parts = vec![Part::Text(lines.join("\n"))];
                }
            }
        }
    }
    let mut tools = Vec::<Tool>::new();
    let mut loading = Vec::new();
    if let Some(list) = root.may("tools")? {
        for item in list.list()? {
            let (next, deferred) = tool(&item, anthropic)?;
            loading.push(deferred);
            if tools.iter().any(|t| t.name == next.name) {
                return Err(item.wrong(format!("duplicates tool {:?}", next.name)));
            }
            tools.push(next);
        }
    }
    let (choice, parallel) = choice(root, anthropic, &tools)?;
    let mut own = root.may("chat_template_kwargs")?.map(|v| v.object().cloned()).transpose()?.unwrap_or_default();
    // Many programs send this one beside the messages. A form that does not know it refuses it by the longer name.
    if !anthropic && let Some(think) = root.may("enable_thinking")? {
        let think = (think.yes()?, think);
        if own.get("enable_thinking").is_some_and(|set| *set != think.0.into()) {
            return Err(think.1.wrong("conflicts with chat_template_kwargs.enable_thinking"));
        }
        own.set("enable_thinking", think.0);
    }
    if deepseek && loading.iter().any(Option::is_some) {
        // The shared Tool has no loading flag. The form also takes full definitions.
        if own.get("tools").is_some() { return Err(root.wrong("supply a single list of tools")); }
        let definitions = tools.drain(..).zip(loading).map(|(t, flag)| json::object! {
            "name" => t.name, "description" => json::Perhaps(t.description),
            "parameters" => t.parameters, "defer_loading" => json::Perhaps(flag)
        }).collect::<Vec<_>>();
        own.set("tools", definitions);
    }
    Ok((Conversation { messages, tools, choice, thinking: thinking(root, anthropic, deepseek, &mut own)?, own }, parallel))
}

/// Claude Code sends a line about itself in front of its system text, with a number that is another one in every request.
/// Behind it nothing could be used again of what was read for the request before.
const LINE_OF_THE_CLIENT: &str = "x-anthropic-billing-header";

/// The system text of a Messages request. What comes before the first turn is one text; what comes later keeps its place among the turns.
fn put_system(content: &At<'_>, out: &mut Vec<Message>) -> Read<()> {
    let text = match content.value {
        Value::Text(text) => text.clone(),
        _ => {
            let blocks = content.list()?.iter().map(text_block).collect::<Read<Vec<_>>>()?;
            blocks.into_iter().filter(|block| !block.starts_with(LINE_OF_THE_CLIENT)).collect()
        }
    };
    if text.is_empty() {
        return Ok(());
    }
    if let [Message::System { text: front }] = out.as_mut_slice() {
        front.push_str(&text);
    } else {
        out.push(Message::System { text });
    }
    Ok(())
}

fn text_block(block: &At<'_>) -> Read<String> {
    expect_type(block, "text")?;
    Ok(block.field("text")?.text()?.into())
}

fn chat_text_block(block: &At<'_>) -> Read<String> {
    only_with_nulls(block, &["type", "text", "cache_control"], &["citations"])?;
    text_block(block)
}

fn text_blocks(content: &At<'_>, deepseek: bool) -> Read<String> {
    if let Value::Text(text) = content.value {
        return Ok(text.clone());
    }
    let blocks = content.list()?.iter().map(chat_text_block).collect::<Read<Vec<_>>>()?;
    Ok(blocks.join(if deepseek { "\n" } else { "" }))
}

fn chat(item: &At<'_>, deepseek: bool) -> Read<Message> {
    let role = item.field("role")?;
    match role.text()? {
        "system" | "developer" => {
            only(item, &["role", "content"])?;
            Ok(Message::System { text: text_blocks(&item.field("content")?, deepseek)? })
        }
        "user" => {
            only(item, &["role", "content"])?;
            Ok(Message::User { parts: parts(&item.field("content")?, false)? })
        }
        "tool" => {
            only(item, &["role", "tool_call_id", "content"])?;
            Ok(Message::Tool { call: name(item, "tool_call_id")?, parts: parts(&item.field("content")?, false)? })
        }
        "assistant" => {
            only_with_nulls(item, &["role", "content", "tool_calls", "reasoning_content", "reasoning"], &["refusal", "annotations", "audio", "function_call"])?;
            let mut calls = vec![];
            if let Some(list) = item.may("tool_calls")? {
                for call in list.list()? {
                    only(&call, &["id", "type", "function"])?;
                    expect_type(&call, "function")?;
                    let f = call.field("function")?;
                    only(&f, &["name", "arguments"])?;
                    let args = f.field("arguments")?;
                    let doc = json::parse(args.text()?.as_bytes()).map_err(|why| args.wrong(why.to_string()))?;
                    let Value::Object(arguments) = doc else { return Err(args.wrong("must encode an object")) };
                    calls.push(Call { id: name(&call, "id")?, name: name(&f, "name")?, arguments });
                }
            }
            let content = optional_text(item, "reasoning_content")?;
            let reasoning = optional_text(item, "reasoning")?;
            if matches!((content, reasoning), (Some(a), Some(b)) if a != b) {
                return Err(item.field("reasoning")?.wrong("conflicts with reasoning_content"));
            }
            let thinking = content.or(reasoning).map(str::to_owned);
            let text = match item.may("content")? {
                Some(c) => text_blocks(&c, deepseek)?,
                None if !calls.is_empty() || thinking.is_some() => String::new(),
                None => return Err(item.wrong("requires content or tool_calls")),
            };
            Ok(Message::Assistant { thinking, text, calls })
        }
        _ => Err(role.wrong("must be system, developer, user, assistant or tool")),
    }
}

fn message(item: &At<'_>, out: &mut Vec<Message>, deepseek: bool) -> Read<()> {
    let role = item.field("role")?;
    let content = item.field("content")?;
    match role.text()? {
        "user" => {
            if let Value::Text(text) = content.value {
                out.push(Message::User { parts: vec![Part::Text(text.clone())] });
                return Ok(());
            }
            let blocks = content.list()?;
            if blocks.is_empty() {
                return Err(content.wrong("must not be empty"));
            }
            let mut pending = Vec::new();
            for block in blocks {
                if block.field("type")?.text()? == "tool_result" {
                    if !deepseek && !pending.is_empty() {
                        out.push(Message::User { parts: std::mem::take(&mut pending) });
                    }
                    let mut result = block.may("content")?.map(|v| parts(&v, true)).transpose()?.unwrap_or_default();
                    if flag(&block, "is_error", false)? && !deepseek {
                        result.insert(0, Part::Text("Tool error: ".into()));
                    }
                    out.push(Message::Tool { call: name(&block, "tool_use_id")?, parts: result });
                } else {
                    pending.push(part(&block, true)?);
                }
            }
            if !pending.is_empty() {
                out.push(Message::User { parts: pending });
            }
        }
        "assistant" => {
            let mut calls = vec![];
            let mut text = String::new();
            let mut thinking = None;
            if let Value::Text(s) = content.value {
                text.push_str(s);
            } else {
                for block in content.list()? {
                    let t = block.field("type")?;
                    match t.text()? {
                        "text" => {
                            if deepseek && !text.is_empty() { text.push('\n'); }
                            text.push_str(&text_block(&block)?);
                        }
                        "thinking" => {
                            thinking.get_or_insert_with(String::new).push_str(block.field("thinking")?.text()?);
                        }
                        "tool_use" => {
                            calls.push(Call { id: name(&block, "id")?, name: name(&block, "name")?, arguments: block.field("input")?.object()?.clone() });
                        }
                        "redacted_thinking" | "tool_reference" => (),
                        _ => return Err(t.wrong("must be text, thinking or tool_use")),
                    }
                }
            }
            out.push(Message::Assistant { thinking, text, calls });
        }
        "system" => put_system(&content, out)?,
        _ => return Err(role.wrong("must be user, assistant or system")),
    }
    Ok(())
}

fn parts(content: &At<'_>, anthropic: bool) -> Read<Vec<Part>> {
    if let Value::Text(text) = content.value {
        return Ok(vec![Part::Text(text.clone())]);
    }
    content.list()?.iter().map(|v| part(v, anthropic)).collect()
}

fn part(block: &At<'_>, anthropic: bool) -> Read<Part> {
    let t = block.field("type")?;
    match t.text()? {
        "text" if anthropic => Ok(Part::Text(text_block(block)?)),
        "text" => Ok(Part::Text(chat_text_block(block)?)),
        "image_url" if !anthropic => {
            only(block, &["type", "image_url"])?;
            let image = block.field("image_url")?;
            only(&image, &["url", "detail"])?;
            if let Some(detail) = image.may("detail")?
                && detail.text()? != "auto"
            {
                return Err(detail.wrong("only supports auto"));
            }
            let address = image.field("url")?;
            let (mime, data) = address
                .text()?
                .strip_prefix("data:")
                .and_then(|s| s.split_once(";base64,"))
                .ok_or_else(|| address.wrong("requires a data:image/...;base64 address. The engine does not fetch web addresses."))?;
            picture(&address, mime, data)
        }
        "image" if anthropic => {
            let source = block.field("source")?;
            if source.field("type")?.text()? == "url" {
                return Err(source.wrong("must contain base64. The engine does not fetch web addresses."));
            }
            expect_type(&source, "base64")?;
            let data = source.field("data")?;
            picture(&data, source.field("media_type")?.text()?, data.text()?)
        }
        _ => Err(t.wrong(format!("has an unsupported content type {:?}", t.text()?))),
    }
}

fn picture(at: &At<'_>, mime: &str, data: &str) -> Read<Part> {
    if !matches!(mime, "image/png" | "image/jpeg" | "image/gif" | "image/webp") {
        return Err(at.wrong("requires a PNG, JPEG, GIF or WebP image"));
    }
    // RFC 4648 sections 3 and 4. Pad bits must be zero.
    let bad = || at.wrong("contains invalid base64");
    if data.is_empty() || !data.len().is_multiple_of(4) {
        return Err(bad());
    }
    let mut bytes = Vec::with_capacity(data.len() / 4 * 3);
    let mut bits = 0_u16;
    let mut width = 0;
    let raw = data.trim_end_matches('=');
    if data.len() - raw.len() > 2 {
        return Err(bad());
    }
    for b in raw.bytes() {
        let digit = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(bad()),
        };
        bits = (bits << 6) | u16::from(digit);
        width += 6;
        if width >= 8 {
            width -= 8;
            bytes.push((bits >> width) as u8);
            bits &= (1 << width) - 1;
        }
    }
    if bits != 0 {
        return Err(bad());
    }
    Ok(Part::Picture(bytes.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turns(body: &str) -> Vec<Message> {
        let body = json::parse(body.as_bytes()).unwrap();
        conversation(&body.at("body"), true, false).unwrap().0.messages
    }

    /// The block as Claude Code 2.1 sends it. Two requests of one session differ in `cch`.
    #[test]
    fn the_changing_line_of_the_client_is_no_part_of_the_prompt() {
        let request = |cch: &str| {
            turns(&format!(
                r#"{{"system":[{{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.76.4f1; cc_entrypoint=cli; cch={cch};"}},{{"type":"text","text":"You are Claude Code."}},{{"type":"text","text":" Be brief.","cache_control":{{"type":"ephemeral"}}}}],"messages":[{{"role":"user","content":"Hello"}}]}}"#
            ))
        };
        let first = request("0a1b2");
        assert_eq!(first, request("f9e8d"));
        assert_eq!(first[0], Message::System { text: "You are Claude Code. Be brief.".into() });
        assert_eq!(first.len(), 2);
    }

    #[test]
    fn a_system_message_among_the_turns_keeps_its_place() {
        let all = turns(
            r#"{"system":"One. ","messages":[{"role":"system","content":"Two."},{"role":"user","content":"Hello"},{"role":"system","content":[{"type":"text","text":"Now three."}]},{"role":"assistant","content":"Yes"},{"role":"user","content":"Go on"}]}"#,
        );
        assert_eq!(all[0], Message::System { text: "One. Two.".into() });
        assert_eq!(all[2], Message::System { text: "Now three.".into() });
        assert_eq!(all.len(), 5);
        assert_eq!(turns(r#"{"system":"","messages":[{"role":"user","content":"Hello"}]}"#).len(), 1);
    }
}
