// SPDX-License-Identifier: Apache-2.0
//! Mistral 5, Tekken v15. Only the template may emit control IDs.
use super::{
    Body, ChatForm, Conversation, Dialect, Layout, Message, Part, Tokenizer, Unreadable, bad, dump, reply, schemas, settings,
};
use crate::{Effort, Thinking};
use json::Value;
use units::Word;

pub(super) fn open(tok: Tokenizer) -> Result<ChatForm, Unreadable> {
    if tok.vocab_size() != 262144 {
        return Err(bad("tokenizer", "expected the 262144-word Nano vocabulary"));
    }
    let marks = [
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[ARGS]",
        "[THINK]",
        "[/THINK]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
    ];
    for (s, i) in marks.iter().zip([1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 32, 34, 35, 36, 37]) {
        if tok.added_word(s) != Some(Word(i)) {
            return Err(bad("tokenizer", format!("expected Nano token {i} for {s}")));
        }
    }
    ChatForm::new(tok, Dialect::Nano, &["</s>"], &marks)
}

pub(super) struct Template {
    pub text: String,
    pub words: Vec<Word>,
}
impl Template {
    fn mark(&mut self, t: &Tokenizer, s: &str) {
        self.text.push_str(s);
        self.words.push(t.added_word(s).expect("checked Nano delimiter"));
    }
    fn literal(&mut self, t: &Tokenizer, s: &str) {
        self.text.push_str(s);
        self.words.extend(t.encode_ordinary(s));
    }
    fn wrap(&mut self, t: &Tokenizer, left: &str, body: &str, right: &str) {
        self.mark(t, left);
        self.literal(t, body);
        self.mark(t, right);
    }
}

fn parts(items: &[Part]) -> Result<String, Unreadable> {
    items
        .iter()
        .map(|item| match item {
            Part::Text(s) => Ok(s.as_str()),
            _ => Err(bad("messages", "Nano text packs cannot read images or video")),
        })
        .collect()
}

pub(super) fn render(t: &Tokenizer, c: &Conversation) -> Result<Template, Unreadable> {
    let mut out = Template {
        text: String::new(),
        words: vec![],
    };
    out.mark(t, "<s>");
    let mut turns = c.messages.iter().peekable();
    while let Some(m) = turns.peek() {
        let text = match m {
            Message::System { text } => text.clone(),
            Message::Instruction { parts: v, .. } => parts(v)?,
            _ => break,
        };
        out.wrap(t, "[SYSTEM_PROMPT]", &text, "[/SYSTEM_PROMPT]");
        turns.next();
    }
    let tools = schemas(c)?;
    if !tools.is_empty() {
        let offered=tools.into_iter().map(|tool|json::object!{
            "type"=>"function","function"=>json::object!{"name"=>tool.name,"description"=>tool.description.unwrap_or_default(),"parameters"=>Value::Object(tool.parameters)}
        }).collect();
        out.wrap(
            t,
            "[AVAILABLE_TOOLS]",
            &dump(&Value::List(offered), Layout::Spaced),
            "[/AVAILABLE_TOOLS]",
        );
    }
    if settings(c, &[])? {
        let level = match c.own.get("reasoning_effort") {
            Some(Value::Null) => None,
            Some(Value::Text(s)) => match s.as_str() {
                "off" | "none" => None,
                "low" | "minimal" => Some("low"),
                "high" | "medium" => Some("high"),
                "max" | "xhigh" => Some("max"),
                _ => return Err(bad("reasoning_effort", "expected low, high, max or none")),
            },
            Some(_) => return Err(bad("reasoning_effort", "expected a string or null")),
            None => Some(if c.thinking == Thinking::On(Effort::Low) {
                "low"
            } else {
                "high"
            }),
        };
        if let Some(effort) = level {
            out.wrap(
                t,
                "[MODEL_SETTINGS]",
                &dump(&json::object! {"reasoning_effort"=>effort}, Layout::Spaced),
                "[/MODEL_SETTINGS]",
            );
        }
    }
    let mut pending = Vec::new();
    let flush = |out: &mut Template, v: &mut Vec<String>| {
        if !v.is_empty() {
            out.wrap(t, "[INST]", &v.join("\n\n"), "[/INST]");
            v.clear()
        }
    };
    for m in turns {
        match m {
            Message::User { parts: v } => pending.push(parts(v)?),
            Message::Instruction { parts: v, .. } => {
                pending.push(format!("<system-reminder>\n{}\n</system-reminder>", parts(v)?))
            }
            Message::System { text } => pending.push(format!("<system-reminder>\n{text}\n</system-reminder>")),
            Message::TimedUser { .. } => return Err(bad("messages", "Nano has no timed turns")),
            Message::NamedTool { parts: v, .. } | Message::Tool { parts: v, .. } => {
                flush(&mut out, &mut pending);
                out.wrap(t, "[TOOL_RESULTS]", &parts(v)?, "[/TOOL_RESULTS]");
            }
            Message::Assistant { .. } | Message::Addressed { .. } => {
                flush(&mut out, &mut pending);
                let a = reply(m).unwrap();
                if let Some(reason) = a.thinking {
                    out.wrap(t, "[THINK]", reason, "[/THINK]")
                }
                match a.body {
                    Body::Text(s) => out.literal(t, s),
                    Body::Parts(v) => out.literal(t, &parts(v)?),
                }
                for call in a.calls {
                    out.mark(t, "[TOOL_CALLS]");
                    out.literal(t, &call.name);
                    out.mark(t, "[ARGS]");
                    out.literal(t, &dump(&Value::Object(call.arguments.clone()), Layout::Spaced));
                }
                out.mark(t, "</s>");
            }
        }
    }
    flush(&mut out, &mut pending);
    Ok(out)
}
