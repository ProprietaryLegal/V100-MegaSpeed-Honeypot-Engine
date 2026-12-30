// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// The 1214 templates and history rules from DeepSeek, encoding_1214.py
// in vLLM 4784adc3. Adapted to typed turns and byte spans in Rust.
// Copyright DeepSeek, MIT License: its text stands in NOTICE.
use super::{
    Body, ChatForm, Conversation, Dialect, Layout, Message, Part, Tokenizer, Unreadable, bad, dump,
    offers, reply,
};
use super::tools::{Function, Offer};
use crate::{Effort, Thinking};
use json::Value;
use std::fmt::Write;
use units::Word;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const SYSTEM: &str = "<｜System｜>";
const USER: &str = "<｜User｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const START: &str = "<think>";
const END: &str = "</think>";
const DSML: &str = "｜DSML｜";
pub(super) const PICTURE: &str = "<｜deepseek_image｜>";
const GROUND: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];
const TOOLS: &str = r#"## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"#;

pub(super) fn open(tok: Tokenizer) -> Result<ChatForm, Unreadable> {
    for (s, n) in [
        (BOS, 0),
        (EOS, 1),
        (SYSTEM, 128799),
        (USER, 128803),
        (ASSISTANT, 128804),
        (START, 128821),
        (END, 128822),
        (DSML, 128825),
        (PICTURE, 129264),
    ] {
        if tok.added_word(s) != Some(Word(n)) {
            return Err(bad(
                "tokenizer",
                format!("expected DeepSeek 1214 word {n} for {s}"),
            ));
        }
    }
    ChatForm::new(tok, Dialect::DeepSeek, &[EOS], &GROUND)
}

pub(crate) fn budget(c: &Conversation) -> Result<Option<u8>, Unreadable> {
    let mut thinking = c.thinking != Thinking::Off;
    let mut enable = matches!(
        c.thinking,
        Thinking::On(Effort::Low | Effort::Medium | Effort::High)
    );
    let mut effort = if c.thinking == Thinking::On(Effort::Low) {
        50
    } else {
        75
    };
    for (key, v) in c.own.iter() {
        let at = v.at(format!("chat_template_kwargs.{key}"));
        match key {
            "thinking" => thinking = at.yes()?,
            "enable_thinking" => enable = at.yes()?,
            "drop_thinking" | "add_generation_prompt" => {
                at.yes()?;
            }
            "tools" => {} // Validated by offers before rendering.
            "response_format" => {
                at.object()?;
            }
            "reasoning_effort" => {
                effort = match v {
                    Value::Null => 75,
                    Value::Number(_) if (1..=100).contains(&at.whole::<u8>()?) => at.whole()?,
                    Value::Text(s) if s == "none" => 0,
                    Value::Text(s) if s == "low" => 50,
                    Value::Text(s) if matches!(s.as_str(), "medium" | "high") => 75,
                    Value::Text(s) if matches!(s.as_str(), "xhigh" | "max") => 100,
                    _ => {
                        return Err(bad(
                            at.way,
                            "expected none, low, medium, high, xhigh, max or 1 through 100",
                        ));
                    }
                }
            }
            _ => return Err(bad(at.way, "unknown DeepSeek setting")),
        }
    }
    Ok(((thinking || enable) && effort != 0 && c.thinking != Thinking::Off).then_some(effort))
}

#[derive(Default)]
pub(super) struct Prompt {
    pub text: String,
    marks: Vec<(usize, &'static str)>,
}
impl Prompt {
    fn mark(&mut self, s: &'static str) {
        self.marks.push((self.text.len(), s));
        self.text.push_str(s);
    }
    // Keep adjacent literal fragments together. A BPE pair may cross a fragment boundary.
    pub fn encode(&self, t: &Tokenizer) -> Vec<Word> {
        let mut words = Vec::new();
        let mut pos = 0;
        for &(at, s) in &self.marks {
            if pos < at {
                words.extend(t.encode_ordinary(&self.text[pos..at]));
            }
            words.push(t.added_word(s).expect("validated 1214 marker"));
            pos = at + s.len();
        }
        if pos < self.text.len() {
            words.extend(t.encode_ordinary(&self.text[pos..]));
        }
        words
    }
    fn marked(&mut self, s: &str, marks: &[&'static str]) {
        let base = self.text.len();
        self.text.push_str(s);
        if marks.is_empty() {
            return;
        }
        for (at, _) in s.match_indices(['<', '｜']) {
            if let Some(&mark) = marks.iter().find(|m| s[at..].starts_with(**m)) {
                self.marks.push((base + at, mark));
            }
        }
    }
    /// The blocks of a turn or of a tool's result, a line apart. Only a picture's block becomes the word for pictures: whoever types its text gets ordinary words.
    fn blocks(&mut self, parts: &[Part], marks: &[&'static str]) -> Result<(), Unreadable> {
        for (i, part) in parts.iter().enumerate() {
            if i > 0 {
                self.text.push_str("\n\n");
            }
            match part {
                Part::Text(s) => self.marked(s, marks),
                Part::Picture(_) => self.mark(PICTURE),
                Part::Video(_) => return Err(bad("messages", "DeepSeek takes text and pictures")),
            }
        }
        Ok(())
    }
    fn format(&mut self, v: &Value) {
        write!(self.text,"\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",dump(v,Layout::Spaced)).unwrap();
    }
    fn tools(&mut self, tools: &[Function]) {
        let (lead, tail) = TOOLS.split_once("{}").unwrap();
        self.text.push_str("\n\n");
        self.marked(lead, &[DSML, START, END]);
        for (i, Function { tool: t, defer }) in tools.iter().enumerate() {
            if i > 0 {
                self.text.push('\n')
            }
            let schema = json::object! {
                "name" => t.name.as_str(), "description" => json::Perhaps(t.description.as_deref()),
                "parameters" => t.parameters.clone(), "defer_loading" => json::Perhaps(*defer)
            };
            self.text.push_str(&dump(&schema, Layout::Spaced));
        }
        self.text.push_str(tail);
    }
    fn calls(&mut self, calls: &[crate::Call]) {
        if calls.is_empty() {
            return;
        }
        self.text.push_str("\n\n<");
        self.mark(DSML);
        self.text.push_str(" calls>");
        for call in calls {
            self.text.push_str("\n<");
            self.mark(DSML);
            writeln!(self.text, " invoke name=\"{}\">", call.name).unwrap();
            for (i, (key, v)) in call.arguments.iter().enumerate() {
                if i > 0 {
                    self.text.push('\n')
                }
                self.text.push('<');
                self.mark(DSML);
                self.text.push_str(" parameter name=\"");
                self.marked(key, &GROUND);
                write!(self.text, "\" string=\"{}\">", matches!(v, Value::Text(_))).unwrap();
                match v {
                    Value::Text(s) => self.marked(s, &GROUND),
                    _ => self.marked(&dump(v, Layout::Spaced), &GROUND),
                }
                self.text.push_str("</");
                self.mark(DSML);
                self.text.push_str(" parameter>");
            }
            self.text.push_str("\n</");
            self.mark(DSML);
            self.text.push_str(" invoke>");
        }
        self.text.push_str("\n</");
        self.mark(DSML);
        self.text.push_str(" calls>");
    }
}

fn user(m: &Message) -> bool {
    matches!(
        m,
        Message::User { .. } | Message::Tool { .. } | Message::NamedTool { .. }
    )
}
fn system(m: &Message) -> bool {
    matches!(m, Message::System { .. } | Message::Instruction { .. })
}

/// The turns between two answers. Results of tools come in the sequence of their calls, and what the user says stays in its place.
fn sorted<'a>(group: &'a [Message], calls: &[crate::Call]) -> impl Iterator<Item = &'a Message> {
    let said = |m: &Message| matches!(m, Message::User { .. });
    let mut tools: Vec<_> = group.iter().filter(|m| !said(m)).collect();
    tools.sort_by_key(|m| {
        let id = if let Message::Tool { call, .. } = m { call } else { "" };
        calls.iter().position(|c| c.id == id).unwrap_or(0)
    });
    let mut tools = tools.into_iter();
    group.iter().map(move |m| if said(m) { m } else { tools.next().expect("one for each") })
}

/// The files of the pictures, one after the other as their words stand in the prompt.
pub(super) fn files(c: &Conversation) -> Vec<&Arc<[u8]>> {
    let (mut files, mut calls) = (vec![], [].as_slice());
    for group in c.messages.chunk_by(|a, b| user(a) && user(b)) {
        files.extend(sorted(group, calls).flat_map(Message::files));
        let own = super::calls(&group[0]);
        if !own.is_empty() {
            calls = own;
        }
    }
    files
}

fn results(out: &mut Prompt, group: &[Message], order: &[crate::Call]) -> Result<(), Unreadable> {
    let mut first = true;
    let mut separate = |s: &mut String| {
        if !first {
            s.push_str("\n\n")
        }
        first = false;
    };
    for m in sorted(group, order) {
        if let Message::User { parts } = m {
            if !parts.is_empty() {
                separate(&mut out.text);
                out.blocks(parts, &[])?;
            }
        } else {
            separate(&mut out.text);
            out.text.push_str("<tool_result>");
            out.blocks(m.parts(), &[])?;
            out.text.push_str("</tool_result>");
        }
    }
    Ok(())
}

use std::sync::{Arc, Mutex};

#[test]
#[ignore = "needs pg2600.long and the publisher tokenizer"]
fn concurrent_histories() {
    use crate::{Choice, Form};
    let form = open(Tokenizer::load(std::env::var("VOCAB").unwrap()).unwrap()).unwrap();
    let data =
        std::fs::read_to_string(format!("{}/pg2600.long", std::env::var("ROWS").unwrap())).unwrap();
    let v = json::parse(data.lines().next().unwrap().as_bytes()).unwrap();
    let row = v.at("row").list().unwrap();
    let book = row[0].list().unwrap()[0]
        .field("content")
        .unwrap()
        .text()
        .unwrap();
    for (i, chunk) in book
        .chars()
        .collect::<Vec<_>>()
        .chunks(16384)
        .take(17)
        .enumerate()
    {
        let c = Conversation {
            messages: vec![Message::User {
                parts: vec![Part::Text(chunk.iter().collect())],
            }],
            tools: vec![],
            choice: Choice::Free,
            thinking: Thinking::Off,
            own: Default::default(),
        };
        form.prompt(&c).unwrap();
        form.prompt(&c).unwrap();
        assert_eq!(form.history.0.lock().unwrap().len(), (i + 1).min(16));
    }
}

#[test]
#[ignore = "needs VOCAB, the publisher's tokenizer.json"]
fn a_saved_chat_goes_on_with_its_pictures_and_without_their_files() {
    use crate::{Choice, Form};
    let form = open(Tokenizer::load(std::env::var("VOCAB").unwrap()).unwrap()).unwrap();
    let file: Arc<[u8]> = Arc::from([7; 100]);
    let said = |text: &str| Message::User { parts: vec![Part::Text(text.into()), Part::Picture(file.clone())] };
    let mut chat = Conversation {
        messages: vec![said(&"Antarctica. ".repeat(800))],
        tools: vec![],
        choice: Choice::Free,
        thinking: Thinking::Off,
        own: Default::default(),
    };
    for turn in 1..4 {
        let words = form.prompt(&chat).unwrap();
        assert_eq!(words, render(&chat).unwrap().encode(&form.tokenizer), "turn {turn}");
        assert_eq!(words.iter().filter(|w| **w == Word(129264)).count(), turn);
        assert_eq!(form.history.0.lock().unwrap().len(), 1);
        chat.messages.push(Message::Assistant { thinking: None, text: "Yes.".into(), calls: vec![] });
        chat.messages.push(said("And here?"));
    }
    drop(chat);
    assert_eq!(Arc::strong_count(&file), 1);
}

/// Keep up to sixteen chats or 64 MiB of prompt text. Compare the original
/// turns so literal delimiters cannot be confused with control words.
#[derive(Default)]
pub(super) struct History(Mutex<std::collections::VecDeque<Arc<Saved>>>);

struct Saved {
    bytes: usize,
    chat: Conversation,
    groups: Vec<Group>,
    words: Vec<Word>,
}
struct Group {
    bytes: usize,
    end: usize,
    keep: bool,
    until: usize,
}
#[derive(Default)]
struct Pass {
    groups: Vec<Group>,
    words: Vec<Word>,
}
/// No word of a prompt depends on what its pictures show, and a saved chat would hold their files. None: it has none.
fn without_files(c: &Conversation) -> Option<Conversation> {
    let picture = |p: &Part| matches!(p, Part::Picture(_));
    if !c.messages.iter().any(|m| m.parts().iter().any(picture)) {
        return None;
    }
    let mut c = c.clone();
    for m in &mut c.messages {
        if let Message::User { parts } | Message::Tool { parts, .. } | Message::NamedTool { parts, .. } | Message::Instruction { parts, .. } = m {
            parts.iter_mut().filter(|p| picture(p)).for_each(|p| *p = Part::Picture(Arc::default()));
        }
    }
    Some(c)
}
impl History {
    pub(super) fn encode(&self, c: &Conversation, t: &Tokenizer) -> Result<Vec<Word>, Unreadable> {
        let bare = without_files(c);
        let c = bare.as_ref().unwrap_or(c);
        let old = self
            .0
            .lock()
            .unwrap()
            .iter()
            .filter(|s| {
                let x = &s.chat;
                x.own == c.own
                    && x.tools == c.tools
                    && x.thinking == c.thinking
                    && x.choice == c.choice
            })
            .map(|s| {
                let n = s
                    .chat
                    .messages
                    .iter()
                    .zip(&c.messages)
                    .take_while(|(a, b)| a == b)
                    .count();
                (n, s.clone())
            })
            .max_by_key(|(n, _)| *n);
        if let Some((n, s)) = &old
            && *n == c.messages.len()
            && *n == s.chat.messages.len()
        {
            return Ok(s.words.clone());
        }
        let mut pass = Pass::default();
        let tail = build(
            c,
            Some((t, &mut pass)),
            old.as_ref().map(|(n, s)| (*n, s.as_ref())),
        )?;
        pass.words.extend(tail.encode(t));
        const LIMIT: usize = 64 << 20;
        let bytes = tail.text.len() + pass.groups.last().map_or(0, |g| g.bytes);
        if pass.words.len() >= 1024 && bytes <= LIMIT {
            let saved = Arc::new(Saved {
                bytes,
                chat: c.clone(),
                groups: pass.groups,
                words: pass.words.clone(),
            });
            let mut history = self.0.lock().unwrap();
            if let Some((n, earlier)) = old
                && n == earlier.chat.messages.len()
            {
                history.retain(|s| !Arc::ptr_eq(s, &earlier));
            }
            history.push_back(saved);
            let mut size: usize = history.iter().map(|s| s.bytes).sum();
            while history.len() > 16 || size > LIMIT {
                size -= history.pop_front().unwrap().bytes;
            }
        }
        Ok(pass.words)
    }
}
pub(super) fn render(c: &Conversation) -> Result<Prompt, Unreadable> {
    build(c, None, None)
}

fn build(
    c: &Conversation,
    mut pass: Option<(&Tokenizer, &mut Pass)>,
    mut old: Option<(usize, &Saved)>,
) -> Result<Prompt, Unreadable> {
    let budget = budget(c)?;
    let tools = offers(c)?.into_iter().map(|item| match item {
        Offer::Loose(function) => Ok(function),
        Offer::Namespace { .. } => Err(bad("tools", "DeepSeek takes individual functions")),
    }).collect::<Result<Vec<_>, _>>()?;
    let drop = tools.is_empty() && c.own.get("drop_thinking") != Some(&Value::Bool(false));
    let msgs = &c.messages;
    let last = msgs
        .iter()
        .enumerate()
        .rposition(|(i, m)| matches!(m, Message::User { .. }) || (i > 0 && system(m)));
    let format = c.own.get("response_format");
    let extra = format.is_some() && !msgs.first().is_some_and(system);
    let mut out = Prompt::default();
    if old.is_some_and(|(n, _)| n == 0) {
        old = None;
    }
    let mut reused = 0;
    if let Some((same, s)) = old
        && let Some((_, p)) = &mut pass
    {
        for g in &s.groups {
            if g.end > same || (user(&msgs[g.end - 1]) && msgs.get(g.end).is_some_and(user)) {
                break;
            }
            let keep = budget.is_some() && (!drop || last.is_none_or(|n| g.end > n));
            // Changing the last real user changes the opening header before
            // its assistant. The body of that user is still shared.
            if g.keep != keep && !user(&msgs[g.end - 1]) && !system(&msgs[g.end - 1]) {
                break;
            }
            reused = g.end;
            p.groups.push(Group {
                bytes: g.bytes,
                end: g.end,
                keep,
                until: g.until,
            });
            if g.keep != keep {
                break;
            }
        }
        if let Some(g) = p.groups.last() {
            p.words.extend_from_slice(&s.words[..g.until]);
        }
    }
    if reused == 0 {
        out.mark(BOS);
        if budget.is_some() || !tools.is_empty() || extra || msgs.first().is_some_and(system) {
            out.mark(SYSTEM);
        }
        if let Some(n) = budget {
            write!(out.text,"Reasoning Effort: {n} (range 1-100, the higher the value, the more thorough the reasoning)\n\n").unwrap();
        }
        if !tools.is_empty() {
            out.tools(&tools);
        }
        if let Some(v) = format.filter(|_| extra) {
            if !tools.is_empty() {
                out.mark(SYSTEM);
            }
            out.format(v);
        }
        if (extra || !tools.is_empty()) && msgs.first().is_none_or(|m| reply(m).is_some()) {
            out.mark(ASSISTANT);
            out.mark(if budget.is_some() && (!drop || last.is_none()) {
                START
            } else {
                END
            });
        }
    }
    let mut order = msgs[..reused]
        .iter()
        .rev()
        .map(super::calls)
        .find(|v| !v.is_empty())
        .unwrap_or_default();
    let mut i = reused;
    if i > 0 && reply(&msgs[i - 1]).is_none() {
        header(
            &mut out,
            c,
            i,
            !tools.is_empty(),
            budget.is_some() && (!drop || last.is_none_or(|n| i > n)),
        );
    }
    while i < msgs.len() {
        let mut needs_header = true;
        let m = &msgs[i];
        if system(m) {
            if i != 0 || !tools.is_empty() {
                out.mark(SYSTEM);
            }
            match m {
                Message::System { text } => out.text.push_str(text),
                Message::Instruction { parts, .. } => out.blocks(parts, &[])?,
                _ => unreachable!(),
            }
            if i == 0
                && let Some(v) = format
            {
                out.format(v);
            }
        } else if user(m) {
            out.mark(USER);
            let start = i;
            while msgs.get(i + 1).is_some_and(user) {
                i += 1;
            }
            results(&mut out, &msgs[start..=i], order)?;
        } else if let Some(a) = reply(m) {
            needs_header = false;
            if budget.is_some() && (!drop || last.is_none_or(|n| i > n)) {
                out.marked(a.thinking.unwrap_or_default(), &GROUND);
                out.mark(END);
            }
            match a.body {
                Body::Text(s) => out.marked(s, &GROUND),
                Body::Parts(v) => out.blocks(v, &GROUND)?,
            }
            out.calls(a.calls);
            if !a.calls.is_empty() {
                order = a.calls
            }
            out.mark(EOS);
        } else {
            return Err(bad("messages", "DeepSeek does not take timed turns"));
        }
        i += 1;
        let keep = budget.is_some() && (!drop || last.is_none_or(|n| i > n));
        // Every group starts with a marker or follows one. Only the
        // transition into the next group depends on the next message.
        if let Some((t, p)) = &mut pass {
            p.words.extend(out.encode(t));
            p.groups.push(Group {
                bytes: out.text.len() + p.groups.last().map_or(0, |g| g.bytes),
                end: i,
                keep,
                until: p.words.len(),
            });
            out = Prompt::default();
        }
        if needs_header {
            header(&mut out, c, i, !tools.is_empty(), keep);
        }
    }
    Ok(out)
}
fn header(out: &mut Prompt, c: &Conversation, i: usize, tools: bool, keep: bool) {
    let msgs = &c.messages;
    if msgs.get(i).is_none_or(|m| reply(m).is_some())
        && !(i == 1
            && msgs.len() == 1
            && system(&msgs[i - 1])
            && !tools
            && c.own.get("add_generation_prompt") == Some(&Value::Bool(false)))
    {
        out.mark(ASSISTANT);
        out.mark(if keep { START } else { END });
    }
}
