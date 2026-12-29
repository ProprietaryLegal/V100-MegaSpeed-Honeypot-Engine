// SPDX-License-Identifier: Apache-2.0
//! Ordinary words are Unicode scalars. The six extra words are stage directions.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;
use talk::{Answer, End, Engine, Facts, Health, Listening, News, Pos, Question, Refusal, Rows, Word};
use text::{Choice, Conversation, Form, Heard, Message, Part, Piece, Reader, Thinking, Unreadable};

const END: Word = Word(0x110000);
const THOUGHT: Word = Word(0x110001);
const CALL: Word = Word(0x110002);
const CLOSE: Word = Word(0x110003);
const SPEAK: Word = Word(0x110004);
const TOOLS: Word = Word(0x110005);

struct Script(Facts, Arc<AtomicBool>);

pub fn script(name: &str) -> web::Model {
    let script = Arc::new(Script(Facts { name: name.into(), longest: Pos(1_100_000), words: TOOLS.0 + 1 }, Arc::default()));
    web::Model::new(script.clone(), script)
}

fn letters(text: &str) -> Vec<Word> {
    text.chars().map(|c| Word(c as u32)).collect()
}

impl Form for Script {
    fn native_tool_choice(&self) -> bool { true }
    fn spelling(&self, word: Word) -> Option<Vec<u8>> {
        Some(char::from_u32(word.0)?.to_string().into_bytes())
    }
    fn prompt(&self, c: &Conversation) -> Result<Vec<Word>, Unreadable> {
        for (field, value) in c.own.iter() {
            if field != "enable_thinking" || !matches!(value, json::Value::Bool(_)) {
                return Err(Unreadable { way: format!("chat_template_kwargs.{field}"), what: "unsupported by scripted form".into() });
            }
        }
        if matches!(&c.choice, Choice::This(n) if n != "weather")
            || (c.choice == Choice::Some && !c.tools.iter().any(|t| t.name == "weather"))
        {
            return Err(Unreadable { way: "tool_choice".into(), what: "only weather is scripted".into() });
        }
        let mut words = Vec::new();
        if matches!(c.thinking, Thinking::On(_)) || c.own.get("enable_thinking") == Some(&true.into()) {
            words.push(THOUGHT);
        }
        if c.choice != Choice::Never && c.tools.iter().any(|t| t.name == "weather") {
            words.push(TOOLS);
        }
        for m in &c.messages {
            let unsupported = || Unreadable { way: "messages".into(), what: "unsupported scripted message".into() };
            if let Message::System { text } = m {
                words.extend(letters(text));
            } else if let Message::Assistant { text, thinking, calls } = m {
                if let Some(text) = thinking {
                    words.extend(letters(text));
                }
                words.extend(letters(text));
                for call in calls {
                    words.extend(letters(&call.name));
                    words.extend(letters(&json::Value::from(call.arguments.clone()).to_string()));
                }
            } else if let Message::User { parts } | Message::Tool { parts, .. } = m {
                for p in parts {
                    if let Part::Text(s) = p {
                        words.extend(letters(s));
                    } else if let Part::Picture(bytes) = p {
                        words.push(Word(bytes.len().try_into().unwrap()));
                    } else {
                        return Err(unsupported());
                    }
                }
            } else {
                return Err(unsupported());
            }
        }
        Ok(words)
    }

    fn plain(&self, text: &str) -> Vec<Word> {
        letters(text)
    }

    fn ends(&self) -> &[Word] {
        &[END]
    }

    fn reader(&self, _: &Conversation, stops: &[String]) -> Box<dyn Reader> {
        self.plain_reader(stops)
    }

    fn plain_reader(&self, stops: &[String]) -> Box<dyn Reader> {
        Box::new(Read { stops: stops.to_vec(), held: String::new(), mode: Mode::Text, calls: 0 })
    }
}

enum Mode {
    Text,
    Thinking,
    Arguments,
}

struct Read {
    stops: Vec<String>,
    held: String,
    mode: Mode,
    calls: usize,
}

impl Reader for Read {
    fn holds_text(&self) -> bool { !self.held.is_empty() }
    fn read(&mut self, words: &[Word]) -> Heard {
        let mut pieces = vec![];
        for &word in words {
            match word {
                END => {}
                THOUGHT => self.mode = Mode::Thinking,
                SPEAK => self.mode = Mode::Text,
                CALL => {
                    self.mode = Mode::Arguments;
                    self.calls += 1;
                    pieces.push(Piece::Call { id: format!("call_{}", self.calls), name: "weather".into() });
                }
                CLOSE => {
                    pieces.push(Piece::CallEnds);
                    self.mode = Mode::Text;
                }
                Word(v) => {
                    let ch = char::from_u32(v).unwrap_or(char::REPLACEMENT_CHARACTER);
                    match self.mode {
                        Mode::Thinking => pieces.push(Piece::Thinking(ch.into())),
                        Mode::Arguments => pieces.push(Piece::Arguments(ch.into())),
                        Mode::Text => {
                            self.held.push(ch);
                            while !self.held.is_empty() && !self.stops.iter().any(|s| s.starts_with(&self.held)) {
                                pieces.push(Piece::Text(self.held.remove(0).into()));
                            }
                            if self.stops.contains(&self.held) {
                                return Heard { pieces, stopped: Some(std::mem::take(&mut self.held)) };
                            }
                        }
                    }
                }
            }
        }
        Heard { pieces, stopped: None }
    }

    fn end(&mut self) -> Vec<Piece> {
        if self.held.is_empty() { vec![] } else { vec![Piece::Text(std::mem::take(&mut self.held))] }
    }
}

fn script_words(question: &Question, second: bool) -> Vec<Word> {
    let mut words = Vec::new();
    if question.prompt.starts_with(&[THOUGHT]) {
        words.push(THOUGHT);
        words.extend(letters("Plan"));
        words.push(SPEAK);
    }
    if question.prompt.starts_with(&[TOOLS]) || question.prompt.starts_with(&[THOUGHT, TOOLS]) {
        words.extend(letters("Checking."));
        for city in ["Paris", "Tokyo"] {
            words.push(CALL);
            words.extend(letters(&format!(r#"{{"city":"{city}"}}"#)));
            words.push(CLOSE);
        }
    } else if question.prompt == letters("settings").into() {
        let limit = question.most.0;
        let report = match question.draw {
            talk::Draw::Greedy => format!(r#"[{limit},"greedy"]"#),
            talk::Draw::Sampled(dice) => format!("[{limit},{},{},{},{},{}]", dice.temperature(), dice.top_p(), dice.top_k(), dice.min_p(), dice.seed()),
        };
        words.extend(letters(&report));
    } else if question.prompt.ends_with(&letters("flood")) {
        words.extend(std::iter::repeat_n(Word(120), 800));
    } else {
        words.extend(letters(if second { "Second" } else { "Hello 🌍!" }));
    }
    words.push(END);
    words
}

impl Engine for Script {
    fn facts(&self) -> &Facts {
        &self.0
    }
    fn health(&self) -> Health {
        if self.1.load(Ordering::Relaxed) {
            return Health::Fault("fault during prefill".into());
        }
        match self.0.name.as_str() {
            "starting" => Health::Starting,
            "faulted" => Health::Fault("scripted fault".into()),
            _ => Health::Well,
        }
    }

    fn ask(&self, question: Question) -> Result<Answer, Refusal> {
        if question.prompt.is_empty() {
            return Err(Refusal::NoPrompt);
        }
        if question.prompt.len() >= self.0.longest.0 as usize {
            return Err(Refusal::TooLong { asked: Pos::of(question.prompt.len()), longest: self.0.longest });
        }
        let command = |s| question.prompt == letters(s).into();
        if command("busy") {
            return Err(Refusal::Full { waiting: 1 });
        }
        let silent = command("quiet");
        let prefill = command("prefill");
        let fault = command("fault");
        let slow_read = command("slow-read");
        let slow_write = command("slow-write");
        let watch_fault = command("watch-fault");
        let failed = self.1.clone();
        let delay = if command("flood") { 5 } else { 1 };
        let script = script_words(&question, self.0.name == "second");
        let known = Rows(question.prompt.len().min(2) as u32);
        let (send, news) = mpsc::sync_channel(1);
        let writer = thread::spawn(move || {
            if watch_fault {
                thread::sleep(Duration::from_millis(150));
                failed.store(true, Ordering::Relaxed);
                thread::park();
                return;
            }
            if slow_read {
                thread::park_timeout(Duration::from_secs(21));
            }
            if !prefill && send.send(News::Read { known }).is_err() {
                return;
            }
            if slow_write {
                thread::park_timeout(Duration::from_secs(11));
            }
            if silent || prefill {
                println!("waiting");
                thread::park_timeout(Duration::from_secs(10));
                return;
            }
            for word in script.into_iter().cycle().take(question.most.0 as usize) {
                thread::sleep(Duration::from_millis(delay));
                let news = match question.more.as_ref().and_then(|m| m.top()) {
                    None => News::Words(vec![word]),
                    Some(n) => {
                        let drawn = talk::Log::new(word, -0.5).unwrap();
                        let top = (0..n).map(|i| if i == 0 { drawn } else {
                            talk::Log::new(Word(32 + u32::from(i)), -2. - f32::from(i)).unwrap()
                        }).collect();
                        News::Scored(vec![talk::Logs { drawn, top }])
                    }
                };
                if send.send(news).is_err() || fault {
                    return;
                }
                if question.ends.contains(&word) {
                    let _ = send.send(News::End(End::Word(END)));
                    return;
                }
            }
            let _ = send.send(News::End(End::Length));
        });
        let listening = Listening::new(move || {
            writer.thread().unpark();
            if silent || prefill {
                println!("dropped");
            }
        });
        Ok(Answer { news, listening })
    }
}
