// SPDX-License-Identifier: Apache-2.0
//! One prompt builder for counting and generation.
use crate::Model;
use crate::conversation::{conversation, flag, only, optional_text};
use crate::problem::{Problem, Result};
use json::{At, Object, Value, object};
use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use talk::{Draw, Pos, Question, Rows, Word};
use text::{Choice, Conversation, Message, Part, Piece, Reader, Thinking};

pub(crate) enum Work {
    Json(Value),
    /// The words of a text, and what their list is called.
    Words(&'static str, Vec<Word>, Pos),
    Metrics,
    WrongMethod(&'static str),
    Answer(Box<Turn>, Question),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Format {
    Chat,
    Plain,
    Messages,
    Response,
}

pub(crate) enum Delivery {
    Whole,
    Events { usage: Usage },
}

/// Where a stream says how many words were read and written.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Usage {
    Nowhere,
    /// In a last chunk of its own.
    AtTheEnd,
    /// There, and in every chunk the count so far.
    Everywhere,
}

pub(crate) struct Turn {
    pub id: String,
    pub created: u64,
    pub model: String,
    pub format: Format,
    pub delivery: Delivery,
    pub prompt: u32,
    pub prompt_ids: Option<Arc<[Word]>>,
    pub ignored_ends: Option<Arc<[Word]>>,
    /// Words of the model's script are left out of a plain answer's text, as in vLLM, unless `skip_special_tokens` is false.
    pub plain_text: Option<Arc<dyn text::Form>>,
    pub most: Rows,
    pub choice: Choice,
    pub parallel: bool,
    pub reader: Box<dyn Reader>,
    pub engine: Arc<dyn talk::Engine>,
    pub scores: Option<(Arc<dyn text::Form>, Names)>,
}

/// How an answer names the words whose probabilities it tells.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Names {
    Text,
    /// `token_id:123`, for a client that compares words of the model.
    Numbers,
}

const LABELS: &[&str] = &["model", "user", "metadata", "store", "safety_identifier", "service_tier"];
const DECODE: &[&str] = &["stream", "temperature", "top_p", "top_k", "min_p", "seed"];
const OPENAI: &[&str] = &[
    "max_tokens",
    "max_completion_tokens",
    "n",
    "stop",
    "stream_options",
    "logit_bias", "guided_json", "guided_regex", "guided_choice", "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "logprobs",
    "ignore_eos",
    "return_token_ids",
    "return_tokens_as_token_ids",
];
const CHAT: &[&str] = &["messages", "tools", "tool_choice", "parallel_tool_calls", "reasoning_effort", "chat_template_kwargs", "enable_thinking"];

// The Messages converter passes only these settings on to generation. Unknown
// beta fields must neither reject the request nor turn on OpenAI extensions.
fn message_settings(root: &At<'_>) -> Result<Value> {
    if let Some(meta) = root.may("metadata")? { meta.object()?; }
    for key in ["vllm_xargs", "cache_salt", "kv_transfer_params"] {
        if let Some(field) = root.may(key)? {
            return Err(field.wrong("is not supported on /v1/messages").into());
        }
    }
    if flag(root, "think_twice", false)? {
        return Err(Problem::bad("think_twice is not supported on /v1/messages"));
    }
    let mut settings = Object::default();
    for name in ["max_tokens", "stream", "stop_sequences", "temperature", "top_k", "top_p", "output_config"] {
        if let Some(field) = root.may(name)? {
            settings.set(name, field.value.clone());
        }
    }
    Ok(Value::Object(settings))
}

fn fields(root: &At<'_>, groups: &[&[&str]]) -> Result<()> {
    if let Some(store) = root.may("store")? && store.yes()? {
        return Err(store.wrong("cannot store responses here").into());
    }
    if let Some(tier) = root.may("service_tier")? && tier.text()? != "auto" {
        return Err(tier.wrong("only auto is available here").into());
    }
    for (name, _) in root.object()?.iter() {
        if !LABELS.contains(&name) && !groups.iter().any(|g| g.contains(&name)) {
            return Err(root.field(name)?.wrong("is not supported here").into());
        }
    }
    Ok(())
}

fn words(model: &Model, input: &At<'_>) -> Result<Vec<Word>> {
    let Value::List(values) = input.value else { return Err(input.wrong("requires an array of token IDs").into()) };
    let total = model.engine.facts().words;
    let mut words = Vec::with_capacity(values.len());
    for (i, n) in values.iter().enumerate() {
        // A million valid IDs need no diagnostic strings.
        let path = || format!("{}[{i}]", input.way);
        let id = n.at("").whole().map_err(|why| json::Wrong { way: path(), ..why })?;
        if id >= total {
            return Err(n.at(path()).wrong(format!("must be less than {total}")).into());
        }
        words.push(Word(id));
    }
    Ok(words)
}

fn tokens(model: &Model, root: &At<'_>) -> Result<Work> {
    let prompt = if let Some(prompt) = root.may("prompt")? {
        fields(root, &[&["prompt", "add_special_tokens"]])?;
        // The words of the text as it stands: whoever asks for that by name gets it, whoever wants a word before them has to write it.
        if flag(root, "add_special_tokens", false)? {
            return Err(root.field("add_special_tokens")?.wrong("must be false: a prompt is taken as it stands").into());
        }
        model.form.plain(prompt.text()?)
    } else {
        fields(root, &[CHAT])?;
        crate::pictures::prompt(model, &conversation(root, false, model.deepseek)?.0, false)?.0
    };
    Ok(Work::Words("tokens", prompt, model.engine.facts().longest))
}

/// `{"count":2,"max_model_len":4096,"tokens":[5,6]}`
pub(crate) fn listed(name: &str, words: &[Word], longest: Pos) -> String {
    let mut out = format!(r#"{{"count":{},"max_model_len":{},"{name}":"#, words.len(), longest.0);
    json::write_list(&mut out, words.iter().map(|word| word.0));
    out.push('}');
    out
}

fn detokenize(model: &Model, root: &At<'_>) -> Result<Work> {
    fields(root, &[&["tokens"]])?;
    let ids = words(model, &root.field("tokens")?)?;
    let mut reader = model.form.plain_reader(&[]);
    let mut prompt = String::new();
    let heard = reader.read(&ids);
    if heard.stopped.is_some() {
        return Err(Problem::new(500, "plain reader stopped without a stop string"));
    }
    for p in heard.pieces.into_iter().chain(reader.end()) {
        let Piece::Text(text) = p else { return Err(Problem::new(500, "plain reader emitted a non-text piece")) };
        prompt.push_str(&text);
    }
    Ok(Work::Json(object! { "prompt" => prompt }))
}

fn delivery(root: &At<'_>) -> Result<Delivery> {
    let stream = flag(root, "stream", false)?;
    let mut usage = Usage::Nowhere;
    if let Some(opts) = root.may("stream_options")? {
        if !stream {
            return Err(opts.wrong("requires stream=true").into());
        }
        only(&opts, &["include_usage", "continuous_usage_stats"])?;
        // Without the first one the second one does nothing, as in vLLM.
        usage = match (flag(&opts, "include_usage", false)?, flag(&opts, "continuous_usage_stats", false)?) {
            (false, _) => Usage::Nowhere,
            (true, false) => Usage::AtTheEnd,
            (true, true) => Usage::Everywhere,
        };
    }
    Ok(if stream { Delivery::Events { usage } } else { Delivery::Whole })
}

fn stops(root: &At<'_>, format: Format) -> Result<Vec<String>> {
    let messages = format == Format::Messages;
    let Some(stop) = root.may(if messages { "stop_sequences" } else { "stop" })? else { return Ok(vec![]) };
    let items = if !messages && matches!(stop.value, Value::Text(_)) { vec![stop] } else { stop.list()? };
    if !messages && items.len() > 4 {
        return Err(Problem::bad("stop allows at most four strings"));
    }
    items
        .into_iter()
        .map(|v| {
            let text = v.text()?;
            if text.is_empty() {
                return Err(v.wrong("must not be empty").into());
            }
            Ok(text.to_owned())
        })
        .collect()
}

fn draw(root: &At<'_>, format: Format, greedy_only: bool) -> Result<Draw> {
    let number = |key, default| -> Result<f64> {
        let Some(at) = root.may(key)? else { return Ok(default) };
        let value = at.real()?;
        if value != 0.0 && value as f32 == 0.0 {
            return Err(at.wrong("is too small for the sampler").into());
        }
        Ok(value)
    };
    let temp = number("temperature", if greedy_only { 0.0 } else { 1.0 })?;
    if format == Format::Messages && temp > 1.0 {
        return Err(Problem::bad("temperature must be from 0 to 1 for messages"));
    }
    let k = match root.may("top_k")?.map(|x| x.whole::<i64>()).transpose()? {
        None | Some(-1) => 0,
        Some(k) => u32::try_from(k).map_err(|_| Problem::bad("top_k must be -1 or a nonnegative 32-bit integer"))?,
    };
    let seed = match root.may("seed")? {
        None => RandomState::new().hash_one("draw"),
        Some(at) => match at.value {
            Value::Number(n) if n.is_whole() && !n.as_written().starts_with('-') => n.as_written().parse().map_err(|_| at.wrong("does not fit 64 bits"))?,
            _ => at.whole::<i64>()? as u64,
        },
    };
    Draw::new(temp, number("top_p", 1.0)?, k, number("min_p", 0.0)?, seed).map_err(|e| Problem::bad(e.to_string()))
}

#[test]
fn served_1214_defaults() {
    // What DeepSeek 1214 draws with when a client says nothing, as vLLM's chat_completion/protocol.py and entrypoints/utils.py set it.
    let doc = json::parse(br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Hi"}]}"#).unwrap();
    let root = doc.at("");
    for format in [Format::Chat, Format::Messages] {
        let Ok(Draw::Sampled(d)) = draw(&root, format, false) else { panic!("expected sampling") };
        assert_eq!((d.temperature(), d.top_p(), d.top_k(), d.min_p()), (1.0, 1.0, 0, 0.0));
    }
    assert!(most(&root, Format::Messages, 524288, 5).is_err());
    assert_eq!(most(&root, Format::Chat, 524288, 5).ok(), Some(Rows(524283)));
    assert!(most(&root, Format::Chat, 5, 5).is_err());
}

fn most(root: &At<'_>, format: Format, longest: u32, prompt: u32) -> Result<Rows> {
    let limit = match format {
        Format::Messages => Some(root.field("max_tokens")?),
        Format::Response => root.may("max_output_tokens")?,
        _ => match (root.may("max_tokens")?, root.may("max_completion_tokens")?) {
            (Some(_), Some(_)) => return Err(Problem::bad("provide only one of max_tokens and max_completion_tokens")),
            (a, b) => a.or(b),
        },
    };
    let Some(n) = limit else {
        return Ok(Rows(match format {
            Format::Plain => 16,
            Format::Chat => longest.checked_sub(prompt).filter(|&n| n > 0)
                .ok_or_else(|| Problem::bad("the prompt leaves no room for an answer"))?,
            _ => longest,
        }));
    };
    let value = n.whole()?;
    if value == 0 {
        return Err(n.wrong("must be positive").into());
    }
    Ok(Rows(value))
}

fn compatibility(root: &At<'_>, format: Format) -> Result<()> {
    if let Some(n) = root.may("n")?
        && n.whole::<u32>()? != 1
    {
        return Err(n.wrong("must be 1").into());
    }
    if format == Format::Plain && flag(root, "echo", false)? {
        return Err(Problem::bad("echo=true is not supported here"));
    }
    if format == Format::Response && flag(root, "stream", false)? {
        return Err(Problem::bad("stream=true is not supported on /v1/responses"));
    }
    Ok(())
}

// Stateless text input is the part of Responses that maps directly onto a chat.
fn response(root: &At<'_>) -> Result<Conversation> {
    let mut messages = vec![];
    if let Some(instructions) = optional_text(root, "instructions")? {
        messages.push(Message::System { text: instructions.into() });
    }
    let input = root.field("input")?;
    messages.push(Message::User { parts: vec![Part::Text(input.text()?.into())] });
    Ok(Conversation { messages, tools: vec![], choice: Choice::Never, thinking: Thinking::Off, own: Object::default() })
}

pub(crate) fn prepare(path: &str, model: &Model, root: At<'_>, serial: u64) -> Result<Work> {
    let (format, prefix) = match path {
        "/tokenize" => return tokens(model, &root),
        "/detokenize" => return detokenize(model, &root),
        "/v1/messages/count_tokens" | "/v1/messages/tokenize" => {
            let ids = path == "/v1/messages/tokenize";
            let longest = model.engine.facts().longest;
            if ids {
                // The pin client supplies a generation body, including its output limit.
                let settings = message_settings(&root)?;
                let at = settings.at("");
                most(&at, Format::Messages, longest.0, 0)?;
                flag(&at, "stream", false)?;
                stops(&at, Format::Messages)?;
                draw(&at, Format::Messages, model.greedy_only)?;
            }
            let prompt = crate::pictures::prompt(model, &conversation(&root, true, model.deepseek)?.0, false)?.0;
            return Ok(if ids {
                Work::Words("ids", prompt, longest)
            } else {
                Work::Json(object! { "input_tokens" => prompt.len() })
            });
        }
        "/v1/chat/completions" => {
            fields(&root, &[DECODE, OPENAI, CHAT, &["response_format", "top_logprobs"]])?;
            (Format::Chat, "chatcmpl-")
        }
        "/v1/completions" => {
            if let Some(args) = root.may("vllm_xargs")? && let Some(pin) = args.may("v41_store_pin")? {
                return Err(pin.wrong("is unavailable. This server cannot pin a prefix").into());
            }
            fields(&root, &[DECODE, OPENAI, &["prompt", "echo", "skip_special_tokens"]])?;
            (Format::Plain, "cmpl-")
        }
        "/v1/messages" => {
            (Format::Messages, "msg_")
        }
        "/v1/responses" => {
            fields(&root, &[DECODE, &["input", "instructions", "max_output_tokens"]])?;
            (Format::Response, "resp_")
        }
        _ => return Err(Problem::new(404, "unknown path")),
    };
    let request = root;
    let settings;
    let root = if format == Format::Messages {
        settings = message_settings(&request)?;
        settings.at("")
    } else {
        request.clone()
    };
    compatibility(&root, format)?;
    let ignore_eos = flag(&root, "ignore_eos", false)?;
    let return_ids = flag(&root, "return_token_ids", false)?;
    let delivery = delivery(&root)?;
    let stops = stops(&root, format)?;
    let draw = draw(&root, format, model.greedy_only)?;
    if model.greedy_only && draw != Draw::Greedy {
        return Err(Problem::bad("this pack takes only temperature 0"));
    }
    model.ready()?;
    let (prompt, mut reader, choice, parallel, more) = if format == Format::Plain {
        let input = root.field("prompt")?;
        let prompt = match input.value {
            Value::Text(s) => model.form.plain(s),
            Value::List(_) => words(model, &input)?,
            _ => return Err(input.wrong("must be text or one array of token IDs").into()),
        };
        (prompt, model.form.plain_reader(&stops), Choice::Never, false, crate::more::read(model, &root, format, None)?)
    } else {
        let (chat, parallel) = match format {
            Format::Response => (response(&root)?, false),
            _ => conversation(&request, format == Format::Messages, model.deepseek)?,
        };
        let more = crate::more::read(model, &root, format, Some(&chat))?;
        let (words, pictures) = crate::pictures::prompt(model, &chat, true)?;
        let more = talk::More::with_pictures(more, pictures);
        (words, model.form.reader(&chat, &stops), chat.choice, parallel, more)
    };
    let length = prompt.len().try_into().map_err(|_| Problem::bad("prompt is too long"))?;
    let most = most(&root, format, model.engine.facts().longest.0, length)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| Problem::new(500, e.to_string()))?;
    let mut ends: Arc<[Word]> = model.form.ends().into();
    let ignored_ends = ignore_eos.then(|| std::mem::take(&mut ends));
    if more.as_ref().is_some_and(|m| m.form().is_some()) {
        reader.constrained();
        if ignore_eos { return Err(root.field("ignore_eos")?.wrong("conflicts with a constrained answer").into()) }
        if !stops.is_empty() { return Err(Problem::bad("stop or stop_sequences could cut a constrained answer short")) }
    }
    let plain_text = (format == Format::Plain && flag(&root, "skip_special_tokens", true)?).then(|| model.form.clone());
    let names = if flag(&root, "return_tokens_as_token_ids", false)? { Names::Numbers } else { Names::Text };
    let scores = more.as_ref().and_then(|m| m.top()).map(|_| (model.form.clone(), names));
    if names == Names::Numbers && scores.is_none() {
        return Err(root.field("return_tokens_as_token_ids")?.wrong("requires logprobs").into());
    }
    if model.greedy_only && more.is_some() {
        return Err(Problem::bad("this pack has no score edits, grammar or log probabilities"));
    }
    let question = Question { prompt: prompt.into(), most, ends, draw, more };
    if let Some(check) = model.check {
        check(&question).map_err(Problem::bad)?;
    }
    let prompt_ids = return_ids.then(|| question.prompt.iter().copied().map(crate::pictures::told(model)).collect());
    Ok(Work::Answer(Box::new(Turn {
        id: format!("{prefix}{:x}-{serial:x}", stamp.as_nanos()),
        created: stamp.as_secs(),
        model: model.name().into(),
        format,
        delivery,
        prompt: length,
        prompt_ids,
        ignored_ends,
        plain_text,
        most,
        choice,
        parallel,
        reader,
        engine: model.engine.clone(),
        scores,
    }), question))
}
