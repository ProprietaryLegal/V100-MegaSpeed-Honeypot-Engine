// SPDX-License-Identifier: Apache-2.0
//! Token masks for structured answers. End words are handled by the caller
//! according to State::can_end, outside the byte language.
mod decode;
mod format;
mod machine;
mod number;
mod pattern;
mod schema;
mod words;
use json::{Value, Wrong};
use machine::{Language, Muse, Paths, Program, Task, literal};
use schema::{Kind, Schema};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};
use units::Word;
pub use words::Words;

pub struct Grammar(Arc<Program>);
impl std::fmt::Debug for Grammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grammar").finish_non_exhaustive()
    }
}
fn wrong(way: &str, what: &str) -> Wrong {
    Wrong {
        way: way.into(),
        what: what.into(),
    }
}
impl Grammar {
    pub fn json_schema(v: &Value) -> Result<Self, Wrong> {
        Ok(Self(Arc::new(Program {
            schema: Schema::new(v)?,
            lang: Language::Json,
            muse: None,
        })))
    }
    /// Keep spaces inside strings. Exclude optional JSON padding for models
    /// that can spend the entire answer on structural whitespace.
    pub fn compact_json(mut self) -> Result<Self, Wrong> {
        if matches!(self.0.lang, Language::Json) {
            let program = Arc::get_mut(&mut self.0).ok_or_else(|| wrong("json", "grammar already in use"))?;
            program.lang = Language::CompactJson;
        }
        Ok(self)
    }
    pub fn json_object() -> Self {
        Self::json_schema(&json::object! {"type"=>"object"}).unwrap()
    }
    pub fn regex(s: &str) -> Result<Self, Wrong> {
        let p = pattern::Pattern::new(s, false).map_err(|e| wrong("regex", e))?;
        Ok(Self(Arc::new(Program {
            schema: Schema::new(&Value::Bool(true))?,
            lang: Language::Regex(p),
            muse: None,
        })))
    }
    pub fn one_of(choices: &[&str]) -> Result<Self, Wrong> {
        if choices.is_empty() {
            return Err(wrong("choices", "needs at least one choice"));
        }
        let paths = choices
            .iter()
            .map(|s| {
                if s.is_empty() {
                    vec![]
                } else {
                    vec![literal(s)]
                }
            })
            .collect();
        Ok(Self(Arc::new(Program {
            schema: Schema::new(&Value::Bool(true))?,
            lang: Language::Choice(paths),
            muse: None,
        })))
    }
    /// Start just after the prompt's assistant marker.
    pub fn muse_final(mut self) -> Result<Self, Wrong> {
        if self.0.muse.is_some() {
            return Err(wrong("recipient", "already constrained"));
        }
        Arc::get_mut(&mut self.0).unwrap().muse = Some(Muse::Final);
        Ok(self)
    }
    pub fn muse_tool(tool: &text::Tool) -> Result<Self, Wrong> {
        Self::tool(tool, false, false)
    }

    /// The caller explicitly selected a tool. Go directly to its invocation.
    pub fn muse_call(tool: &text::Tool) -> Result<Self, Wrong> {
        Self::tool(tool, true, false)
    }

    /// XML body between the two atomic Qwen tool tokens.
    pub fn qwen_tool(tool: &text::Tool) -> Result<Self, Wrong> {
        Self::tool(tool, true, true)
    }

    fn tool(tool: &text::Tool, direct: bool, xml: bool) -> Result<Self, Wrong> {
        let name = &tool.name;
        if name.is_empty()
            || !xml && matches!(name.as_str(), "self" | "user" | "commentary")
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
        {
            return Err(wrong("tool.name", "unsupported tool name"));
        }
        let params = Value::Object(tool.parameters.clone());
        let mut g = Self::json_schema(&params)?;
        let schema = &g.0.schema;
        let [Kind::Obj(o)] = schema.kinds(schema.root) else {
            return Err(wrong("parameters", "expected one object"));
        };
        if schema.live(o.extra) {
            return Err(wrong(
                "parameters.additionalProperties",
                "a constrained call needs a closed object",
            ));
        }
        let mut tags = vec![];
        for (key, id) in &o.names {
            let way = format!("parameters.properties.{key}");
            if key.is_empty() || key.contains(['\r', '\n']) || xml && key.contains(['<', '>']) {
                return Err(wrong(&way, "unsupported parameter name"));
            }
            let kinds = schema.kinds(*id);
            if kinds.is_empty() {
                continue;
            }
            let direct = tool
                .parameters
                .get("properties")
                .and_then(|p| p.at("").object().ok())
                .and_then(|o| o.get(key))
                .and_then(|v| v.at("").object().ok());
            let raw=direct.is_some_and(|o|matches!(o.get("type"),Some(Value::Text(t)) if t=="string")||
                    matches!(o.get("type"),Some(Value::List(ts)) if ts.iter().any(|t|matches!(t,Value::Text(x) if x=="string")))||
                    matches!(o.get("enum"),Some(Value::List(v)) if v.iter().all(|x|matches!(x,Value::Text(_)))));
            if kinds.iter().any(|k| matches!(k, Kind::Str(_)) != raw) {
                return Err(wrong(&way, "ambiguous string parameter"));
            }
            if xml {
                tags.push((key.clone(), format!("<parameter={key}>\n")));
                continue;
            }
            let escaped = key
                .replace('&', "&amp;")
                .replace('"', "&quot;")
                .replace('\'', "&#39;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            tags.push((key.clone(), format!("<atem:parameter name=\"{escaped}\">")))
        }
        let open =
            format!("to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">");
        let open = if xml { format!("\n<function={name}>\n") } else { open };
        Arc::get_mut(&mut g.0).unwrap().muse = Some(Muse::Tool { open, params: tags, direct, xml });
        Ok(g)
    }
    pub fn start(&self, words: &Words) -> State {
        let ctx = Arc::new(Context {
            program: self.0.clone(),
            words: words.clone(),
            cache: Mutex::default(),
        });
        State::new(ctx, self.0.start())
    }
}
struct Context {
    program: Arc<Program>,
    words: Words,
    cache: Mutex<HashMap<Arc<Paths>, Arc<[u64]>>>,
}
#[derive(Clone)]
pub struct State {
    ctx: Arc<Context>,
    paths: Arc<Paths>,
    forced: Arc<OnceLock<Vec<u8>>>,
}
impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State").field("paths", &self.paths).finish()
    }
}
impl PartialEq for State {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ctx, &other.ctx) && self.paths == other.paths
    }
}
impl Eq for State {}
impl State {
    fn new(ctx: Arc<Context>, paths: Paths) -> Self {
        Self {
            ctx,
            paths: Arc::new(paths),
            forced: Arc::default(),
        }
    }
    /// A tool's recipient is distinct from self, commentary and user.
    pub fn calling(&self) -> bool {
        matches!(self.ctx.program.muse, Some(Muse::Tool { .. }))
            && self.paths.iter().all(|s| matches!(s.first(), Some(Task::Guard(_))))
    }

    pub fn can_end(&self) -> bool {
        self.paths.iter().any(|s| self.ctx.program.end(s))
    }
    pub fn take(&self, word: Word) -> Option<Self> {
        let spelling = self.ctx.words.bytes(word)?;
        // A common ATEM tag can leave dozens of candidate parameter names.
        // Advance the whole token at once while it stays inside the tag.
        if matches!(self.ctx.program.muse, Some(Muse::Tool { .. })) && self.paths.iter().all(|s| {
            matches!(s.first(), Some(Task::Guard(false))) &&
                matches!(s.last(), Some(Task::Lit(tag, i)) if tag.len() - i >= spelling.len())
        }) {
            let paths: Paths = self.paths.iter().filter_map(|s| {
                let Task::Lit(tag, i) = s.last()? else { unreachable!() };
                if !tag[*i..].starts_with(spelling) { return None }
                let mut next = s.clone();
                let pos = *i + spelling.len();
                if pos == tag.len() { next.pop(); }
                else { *next.last_mut().unwrap() = Task::Lit(tag.clone(), pos); }
                Some(next)
            }).collect();
            return (!paths.is_empty()).then(|| Self::new(self.ctx.clone(), paths));
        }
        let mut bytes = spelling.iter();
        let mut paths = self.ctx.program.advance(&self.paths, *bytes.next()?);
        for &b in bytes {
            if paths.is_empty() {
                return None;
            }
            paths = self.ctx.program.advance(&paths, b)
        }
        (!paths.is_empty()).then(|| Self::new(self.ctx.clone(), paths))
    }
    pub fn may(&self, mask: &mut [u64]) {
        assert_eq!(mask.len(), self.ctx.words.mask_len(), "wrong mask length");
        if let Some(hit) = self.ctx.cache.lock().unwrap().get(&self.paths) {
            mask.copy_from_slice(hit);
            return;
        }
        self.ctx.words.fill(&self.ctx.program, &self.paths, mask);
        self.ctx
            .cache
            .lock()
            .unwrap()
            .insert(self.paths.clone(), Arc::from(&*mask));
    }
    pub fn forced(&self) -> &[u8] {
        self.forced.get_or_init(|| {
            if !self
                .paths
                .iter()
                .all(|s| matches!(s.last(), Some(Task::Lit(..))))
                || matches!(self.ctx.program.muse, Some(Muse::Final))
            {
                let mut forced = vec![];
                let mut paths = (*self.paths).clone();
                let p = &self.ctx.program;
                while !paths.iter().any(|s| p.end(s)) {
                    let mut edges = (0..=255).filter_map(|b| {
                        let next = p.advance(&paths, b);
                        (!next.is_empty()).then_some((b, next))
                    });
                    let Some((b, next)) = edges.next() else { break };
                    if edges.next().is_some() {
                        break;
                    }
                    forced.push(b);
                    paths = next
                }
                return forced;
            }
            let mut prefix: Option<&[u8]> = None;
            for s in &*self.paths {
                let Some(Task::Lit(bytes, i)) = s.last() else {
                    return vec![];
                };
                let tail = &bytes[*i..];
                prefix = Some(match prefix {
                    None => tail,
                    Some(old) => &old[..old.iter().zip(tail).take_while(|(a, b)| a == b).count()],
                });
            }
            prefix.unwrap_or_default().to_vec()
        })
    }
}
