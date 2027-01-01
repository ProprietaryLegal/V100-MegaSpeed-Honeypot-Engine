// SPDX-License-Identifier: Apache-2.0
//! Bind a TcpListener, pair each Engine with its Form in a Model, and call Door::new(models)?.serve(listener).
//! One thread owns a connection until it closes. Nothing is queued on behalf of another connection.
mod conversation;
mod http;
mod input;
mod key;
pub use key::ApiKey;
mod lines;
mod more;
mod output;
mod pictures;
mod problem;
pub mod shutdown;

use http::{Request, Wire};
use input::Work;
use json::{Value, object};
use problem::{Problem, Result};
use std::io;
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;
use talk::{Engine, Health};
use text::Form;

type Check = fn(&talk::Question) -> std::result::Result<(), String>;

/// Pre-built vocabulary tries for structured output (`grammar::Words`), built during startup
/// so the first constrained request does not pay the build cost.
pub struct Words(grammar::Words);

impl Words {
    pub fn build(form: &dyn Form) -> Option<Self> {
        form.tokenizer().map(|tok| Self(grammar::Words::new(tok)))
    }
}

pub struct Model {
    check: Option<Check>,
    deepseek: bool,
    engine: Arc<dyn Engine>,
    form: Arc<dyn Form>,
    pictures: Option<pictures::Support>,
    greedy_only: bool,
    plain_forms: bool,
    words: std::sync::OnceLock<grammar::Words>,
}

impl Model {
    pub fn new(engine: Arc<dyn Engine>, form: Arc<dyn Form>) -> Self {
        Self { engine, form, check: None, deepseek: false, words: Default::default(), pictures: None, greedy_only: false, plain_forms: false }
    }

    /// Check pack restrictions on the complete question before it reaches the desk.
    pub fn with_check(mut self, check: Check) -> Self {
        self.check = Some(check);
        self
    }

    /// Use the 1214 server's text-block and tool-result ordering.
    pub fn with_deepseek_messages(mut self) -> Self {
        self.deepseek = true;
        self
    }

    pub fn greedy_only(mut self) -> Self {
        self.greedy_only = true;
        self
    }

    /// This chat template accepts a constrained answer without a tool script.
    pub fn with_plain_forms(mut self) -> Self {
        self.plain_forms = true;
        self
    }

    pub fn with_pictures(mut self, hash: fn(&[u8]) -> [u8; 32], generate: bool) -> Self {
        self.pictures = Some(pictures::Support::new(hash, generate));
        self
    }

    /// Attach vocabulary tries pre-built during startup.
    pub fn with_words(self, words: Words) -> Self {
        let _ = self.words.set(words.0);
        self
    }

    fn name(&self) -> &str {
        &self.engine.facts().name
    }

    fn ready(&self) -> Result<()> {
        match self.engine.health() {
            Health::Well => Ok(()),
            Health::Starting => Err(Problem::new(503, format!("model {:?} is starting", self.name()))),
            Health::Fault(why) => Err(Problem::new(503, format!("model {:?} failed: {why}", self.name()))),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub head_bytes: usize,
    pub body_bytes: usize,
    /// One deadline for the entire request, including any chunks and trailers.
    pub request_time: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self { head_bytes: 64 * 1024, body_bytes: 32 * 1024 * 1024, request_time: Duration::from_secs(60) }
    }
}

#[derive(Default)]
struct Metrics {
    requests: AtomicU64,
    errors: AtomicU64,
    active: AtomicU64,
    completed: AtomicU64,
    input: AtomicU64,
    cached: AtomicU64,
    output: AtomicU64,
}

impl Metrics {
    fn render(&self) -> String {
        let mut body = String::new();
        for (name, kind, n) in [
            ("requests_total", "counter", &self.requests),
            ("errors_total", "counter", &self.errors),
            ("active_answers", "gauge", &self.active),
            ("completed_answers_total", "counter", &self.completed),
            ("prompt_tokens_total", "counter", &self.input),
            ("cached_tokens_total", "counter", &self.cached),
            ("generated_tokens_total", "counter", &self.output),
        ] {
            body.push_str(&format!("# TYPE honeypot_{name} {kind}\nhoneypot_{name} {}\n", n.load(Relaxed)));
        }
        body
    }
}

#[derive(Clone, Debug, Default)]
pub struct ServingTag(Arc<str>);

impl ServingTag {
    pub fn new(value: &str) -> std::result::Result<Self, String> {
        if value.is_empty() || !value.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("--serving-tag requires one visible ASCII token without spaces".into());
        }
        Ok(Self(format!("x-ds-kit: {value}\r\n").into()))
    }
}

pub struct Door {
    tag: ServingTag,
    models: Vec<Model>,
    limits: Limits,
    connections: std::num::NonZeroUsize,
    metrics: Metrics,
    key: Option<ApiKey>,
}

impl Door {
    pub fn new(models: Vec<Model>) -> io::Result<Self> {
        Self::with_limits(models, Limits::default())
    }

    pub fn with_limits(models: Vec<Model>, limits: Limits) -> io::Result<Self> {
        if models.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "at least one model is required"));
        }
        for (i, model) in models.iter().enumerate() {
            if model.name().trim().is_empty() || models[..i].iter().any(|other| other.name() == model.name()) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("missing or duplicate model name {:?}", model.name())));
            }
        }
        if limits.head_bytes == 0
            || limits.body_bytes == 0
            || limits.request_time.is_zero()
            || std::time::Instant::now().checked_add(limits.request_time).is_none()
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "HTTP limits must be positive and fit the clock"));
        }
        Ok(Self { tag: ServingTag::default(), models, limits, connections: 256.try_into().unwrap(), metrics: Metrics::default(), key: None })
    }

    /// Includes idle keep-alive connections and requests still arriving.
    pub fn with_connection_limit(mut self, connections: std::num::NonZeroUsize) -> Self {
        self.connections = connections;
        self
    }

    pub fn with_serving_tag(mut self, tag: Option<ServingTag>) -> Self {
        self.tag = tag.unwrap_or_default();
        self
    }

    pub fn with_key(mut self, key: Option<ApiKey>) -> Self {
        self.key = key;
        self
    }

    pub fn serve(self, listener: TcpListener) -> io::Result<()> {
        let door = Arc::new(self);
        for incoming in listener.incoming() {
            let socket = match incoming {
                Err(e) if e.kind() == io::ErrorKind::ConnectionAborted => continue,
                other => other?,
            };
            // Only this listener can add an owner. Each worker holds one until close.
            let mut pending = http::Pending(Some(socket), door.tag.clone());
            if Arc::strong_count(&door) > door.connections.get() {
                door.metrics.errors.fetch_add(1, Relaxed);
                continue;
            }
            let worker = Arc::clone(&door);
            let started = std::thread::Builder::new().name("web".into()).spawn(move || {
                if let Err(why) = worker.serve_connection(pending.0.take().unwrap()) {
                    eprintln!("web: connection ended: {why}");
                }
            });
            if let Err(why) = started {
                door.metrics.errors.fetch_add(1, Relaxed);
                eprintln!("web: cannot start connection: {why}");
            }
        }
        Ok(())
    }

    pub fn serve_connection(&self, socket: TcpStream) -> io::Result<()> {
        let mut wire = Wire::new(socket, self.limits, self.tag.clone())?;
        while !wire.close {
            let request = match wire.request(self.key.as_ref()) {
                Ok(Some(request)) => request,
                Ok(None) => break,
                Err(problem) => {
                    self.metrics.errors.fetch_add(1, Relaxed);
                    wire.close = true;
                    return wire.error(problem);
                }
            };
            let serial = self.metrics.requests.fetch_add(1, Relaxed);
            match self.route(request, serial) {
                Ok(Work::Json(body)) => wire.json(200, body)?,
                Ok(Work::Words(name, words, longest)) => wire.send(200, "application/json", &input::listed(name, &words, longest))?,
                Ok(Work::WrongMethod(method)) => {
                    self.metrics.errors.fetch_add(1, Relaxed);
                    wire.wrong_method(method)?;
                }
                Ok(Work::Metrics) => wire.send(200, "text/plain; version=0.0.4; charset=utf-8", &self.metrics.render())?,
                Ok(Work::Answer(turn, question)) => {
                    // The caller may have gone during tokenization or grammar compilation.
                    if lines::hung_up(wire.socket())? {
                        return Err(output::left());
                    }
                    let answer = match turn.engine.ask(question) {
                        Ok(answer) => answer,
                        Err(why) => {
                            self.metrics.errors.fetch_add(1, Relaxed);
                            wire.error(Problem::refusal(why, wire.messages))?;
                            continue;
                        }
                    };
                    self.metrics.active.fetch_add(1, Relaxed);
                    let _stream = matches!(turn.delivery, input::Delivery::Events { .. }).then(shutdown::Stream::open);
                    let (asked, most) = (turn.prompt, turn.most.0);
                    let result = output::send(&mut wire, *turn, answer, &self.metrics);
                    self.metrics.active.fetch_sub(1, Relaxed);
                    if let Err(error) = result {
                        self.metrics.errors.fetch_add(1, Relaxed);
                        let why = wire.interrupted(error);
                        return Err(io::Error::new(why.kind(), format!("{why} (a question of {asked} words, at most {most} back)")));
                    }
                    self.metrics.completed.fetch_add(1, Relaxed);
                }
                Err(problem) => {
                    self.metrics.errors.fetch_add(1, Relaxed);
                    wire.error(problem)?;
                }
            }
        }
        Ok(())
    }

    fn route(&self, request: Request, serial: u64) -> Result<Work> {
        if shutdown::ending() { return Err(Problem::new(503, "the server is stopping")) }
        let path = request.path.as_str();
        let method = match path {
            "/health" | "/metrics" | "/v1/models" => "GET",
            "/v1/chat/completions" | "/v1/completions" | "/v1/responses" | "/v1/messages" | "/v1/messages/count_tokens"
            | "/v1/messages/tokenize" | "/tokenize" | "/detokenize" => "POST",
            _ => return Err(Problem::new(404, format!("unknown path {path}"))),
        };
        if request.method != method {
            return Ok(Work::WrongMethod(method));
        }
        match path {
            "/metrics" => Ok(Work::Metrics),
            "/health" => {
                for m in &self.models {
                    m.ready()?;
                }
                Ok(Work::Json(object! { "status" => "ok" }))
            }
            "/v1/models" => {
                let list = self
                    .models
                    .iter()
                    .map(|m| {
                        object! {
                            "object" => "model", "id" => m.name(), "owned_by" => "PLI Labs", "created" => 0,
                            "max_model_len" => m.engine.facts().longest.0
                        }
                    })
                    .collect::<Vec<Value>>();
                Ok(Work::Json(object! { "object" => "list", "data" => list }))
            }
            _ => {
                let doc = json::parse(&request.body).map_err(|why| Problem::bad(why.to_string()))?;
                drop(request.body);
                let root = doc.at("");
                let model = match root.may("model")? {
                    Some(name) => {
                        let name = name.text()?;
                        self.models.iter().find(|m| m.name() == name).ok_or_else(|| Problem::model(name))?
                    }
                    None if self.models.len() == 1 => &self.models[0],
                    None => return Err(Problem::bad("model is required when several models are served")),
                };
                input::prepare(path, model, root, serial)
            }
        }
    }
}
