// SPDX-License-Identifier: Apache-2.0
//! Compile the requested languages before admitting a chat.
use crate::Model;
use crate::conversation::{flag, only, optional_text};
use crate::input::Format;
use crate::problem::Result;
use grammar::Grammar;
use json::{At, Value, Wrong};
use std::sync::Arc;
use talk::{Form, More, Word};
use text::{Choice, Conversation};

fn schema(at: &At<'_>) -> Result<Grammar> {
    at.object()?;
    Grammar::json_schema(at.value).map_err(|why| at.wrong(why.to_string()).into())
}

fn language(root: &At<'_>) -> Result<Option<(String, Grammar)>> {
    let mut form = None;
    let mut set = |at: &At<'_>, g| -> Result<()> {
        if form.is_some() {
            return Err(at.wrong("conflicts with another answer format").into());
        }
        form = Some((at.way.clone(), g));
        Ok(())
    };
    if let Some(f) = root.may("response_format")? {
        let t = f.field("type")?;
        match t.text()? {
            "text" => only(&f, &["type"])?,
            "json_object" => {
                only(&f, &["type"])?;
                set(&f, Grammar::json_object())?;
            }
            "json_schema" => {
                only(&f, &["type", "json_schema"])?;
                let spec = f.field("json_schema")?;
                only(&spec, &["name", "description", "strict", "schema"])?;
                let name = spec.field("name")?;
                let s = name.text()?;
                if !(1..=64).contains(&s.len()) || !s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b)) {
                    return Err(name.wrong("requires 1 to 64 letters, digits, underscores or hyphens").into());
                }
                optional_text(&spec, "description")?;
                flag(&spec, "strict", false)?;
                set(&f, schema(&spec.field("schema")?)?)?;
            }
            _ => return Err(t.wrong("expected text, json_object or json_schema").into()),
        }
    }
    if let Some(c) = root.may("output_config")? && let Some(f) = c.may("format")? {
        if optional_text(&f, "type")?.is_some_and(|kind| kind != "json_schema") {
            return Err(f.wrong("expected json_schema").into());
        }
        if let Some(spec) = f.may("schema")? {
            set(&f, schema(&spec)?)?;
        }
    }
    if let Some(f) = root.may("guided_json")? {
        let g = if let Value::Text(s) = f.value {
            schema(&json::parse(s.as_bytes()).map_err(|e| f.wrong(e.to_string()))?.at(&f.way))?
        } else {
            schema(&f)?
        };
        set(&f, g)?;
    }
    if let Some(f) = root.may("guided_regex")? {
        set(&f, Grammar::regex(f.text()?).map_err(|e| f.wrong(e.to_string()))?)?;
    }
    if let Some(f) = root.may("guided_choice")? {
        let choices = f.list()?.iter().map(At::text).collect::<std::result::Result<Vec<_>, _>>()?;
        set(&f, Grammar::one_of(&choices).map_err(|e| f.wrong(e.to_string()))?)?;
    }
    Ok(form)
}

fn form(model: &Model, root: &At<'_>, format: Format, chat: Option<&Conversation>) -> Result<Option<Form>> {
    let language = language(root)?;
    let mut field = language.as_ref().map(|(way, _)| way.clone());
    let required = chat.is_some_and(|c| matches!(c.choice, Choice::Some | Choice::This(_)));
    let mut strict = vec![];
    if format == Format::Messages {
        // AnthropicTool forwards the schema, but has no strict field.
        if let Some(c) = chat { strict.resize(c.tools.len(), false); }
    } else if let Some(tools) = root.may("tools")? {
        for item in tools.list()? {
            let f = item.field("function")?;
            let yes = flag(&f, "strict", false)?;
            if yes {
                field.get_or_insert(f.field("strict")?.way);
            }
            strict.push(yes);
        }
    }
    if field.is_none() && (!required || model.form.native_tool_choice()) {
        return Ok(None);
    }
    let field = field.unwrap_or_else(|| "tool_choice".into());
    let unsupported = |why: &str| Wrong { way: field.clone(), what: why.into() };
    let tok = model.form.tokenizer().ok_or_else(|| unsupported("this model has no vocabulary for forms"))?;
    if tok.vocab_size() != model.engine.facts().words as usize {
        return Err(unsupported("the tokenizer and model vocabulary differ").into());
    }
    let script = chat.map(|c| model.form.script(c));
    let plain = model.plain_forms && language.is_some() && chat.is_some_and(|c| c.tools.is_empty());
    if matches!(script, Some(text::Script::Unsupported)) && !plain {
        return Err(unsupported("this chat form has no constrained language").into());
    }
    let qwen = matches!(script, Some(text::Script::Qwen { .. }));
    let automatic = !required && language.is_none();
    if automatic && chat.is_some_and(|c| c.choice == Choice::Never) { return Ok(None) }
    let mut forms = vec![];
    if !required && !(qwen && automatic) {
        let final_answer = match language {
            Some((_, g)) if model.plain_forms => g.compact_json()?,
            Some((_, g)) => g,
            None => Grammar::regex(r"(.|\n|\r)*")?,
        };
        forms.push(if matches!(script, Some(text::Script::Muse)) { final_answer.muse_final()? } else { final_answer });
    } else if language.is_some() {
        return Err(unsupported("conflicts with a required tool_choice").into());
    }
    let count = forms.len();
    if let Some(c) = chat && c.choice != Choice::Never {
        for (i, tool) in c.tools.iter().enumerate() {
            if matches!(&c.choice, Choice::This(name) if name != &tool.name) { continue }
            let mut tool = tool.clone();
            if !strict[i] {
                // ATEM has a fixed set of parameter names even for a loose tool.
                if tool.parameters.get("type").is_none() { tool.parameters.set("type", "object") }
                if tool.parameters.get("additionalProperties").is_none() { tool.parameters.set("additionalProperties", false) }
            }
            let grammar = if qwen {
                Grammar::qwen_tool(&tool)
            } else if required && !matches!(c.thinking, text::Thinking::On(_)) {
                Grammar::muse_call(&tool)
            } else { Grammar::muse_tool(&tool) };
            forms.push(grammar.map_err(|e| Wrong { way: format!("tools[{i}]"), what: e.to_string() })?);
        }
    }
    let words = model.words.get_or_init(|| grammar::Words::new(tok));
    if forms.is_empty() { return Err(unsupported("no matching tool").into()) }
    if let Some(text::Script::Qwen { after, open, close }) = script {
        let (answers, calls) = forms.split_at(count);
        return Ok(Some(Form::qwen(words, answers, calls, after, open, close, automatic)));
    }
    let form = Form::start(words, &forms);
    Ok(Some(if automatic { form.automatic() } else { form }))
}

pub(crate) fn read(model: &Model, root: &At<'_>, format: Format, chat: Option<&Conversation>) -> Result<Option<Arc<More>>> {
    let number = |name, default| -> Result<f64> {
        let Some(f) = root.may(name)? else { return Ok(default) };
        Ok(f.real()?)
    };
    let penalties = [number("presence_penalty", 0.)?, number("frequency_penalty", 0.)?, number("repetition_penalty", 1.)?];
    let mut bias = vec![];
    if let Some(f) = root.may("logit_bias")? {
        for (name, _) in f.object()?.iter() {
            let at = f.field(name)?;
            let id = name.parse::<u32>().map_err(|_| at.wrong("expected a decimal token ID"))?;
            if id.to_string() != name {
                return Err(at.wrong("expected a canonical decimal token ID").into());
            }
            bias.push((Word(id), at.real()?));
        }
    }
    let top = if format == Format::Plain {
        if let Some(f) = root.may("logprobs")? {
            let n = f.whole::<u8>()?;
            if n > 5 { return Err(f.wrong("must be between 0 and 5").into()) }
            Some(n)
        } else { None }
    } else {
        let logs = flag(root, "logprobs", false)?;
        if let Some(top) = root.may("top_logprobs")? {
            if !logs { return Err(top.wrong("requires logprobs=true").into()) }
            Some(top.whole::<u8>()?)
        } else { logs.then_some(0) }
    };
    let form = form(model, root, format, chat)?;
    More::new(penalties, bias, model.engine.facts().words, form, top)
        .map_err(|e| Wrong { way: e.name.into(), what: format!("must be {}", e.range) }.into())
}
