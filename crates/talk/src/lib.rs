// SPDX-License-Identifier: Apache-2.0
//! What the web door and the engine say to each other. The door knows text, tools and the two APIs; the engine knows words and cards; both know this.
//!
//! ```text
//! door --Question--> Engine::ask --> Answer --News::Read, News::Words ..., News::End--> door
//! ```
//! An [`Answer`] that is dropped tells the engine that nobody listens any more. If the news stop without `News::End`, the engine has met a fault and the
//! program is about to end: the door breaks the connection off, it never closes it as if the answer were whole.

mod more;
pub mod pictures;
pub use more::{Form, Log, Logs, More};
use std::fmt;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
pub use units::{Pos, Rows, Word};

/// What somebody asks, in words of the model.
#[derive(Clone, Debug, PartialEq)]
pub struct Question {
    pub prompt: Arc<[Word]>,
    /// The most words of the answer.
    pub most: Rows,
    /// Each of these words ends the answer; it is still told.
    pub ends: Arc<[Word]>,
    pub draw: Draw,
    pub more: Option<Arc<More>>,
}

/// How the words are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Draw {
    /// Always the likeliest word; of two that are equal the one with the lower number.
    Greedy,
    Sampled(Dice),
}

/// Only [`Draw::new`] makes one, so its numbers are in range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dice {
    temperature: Real,
    top_p: Real,
    top_k: u32,
    min_p: Real,
    seed: u64,
}

/// A number in range, by its bits: two that are equal are the same, so that what holds one can be compared and looked up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Real(u32);

impl Real {
    fn new(real: f64) -> Self {
        Real((real as f32 + 0.0).to_bits()) // -0 becomes 0
    }
    fn get(self) -> f32 {
        f32::from_bits(self.0)
    }
}

/// A setting that is out of range, by the name the APIs give it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutOfRange {
    pub name: &'static str,
    pub range: &'static str,
}

impl fmt::Display for OutOfRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} must be {}", self.name, self.range)
    }
}

impl Draw {
    /// As the APIs mean it: a temperature of 0 is greedy. `top_k` 0 is "no limit".
    pub fn new(temperature: f64, top_p: f64, top_k: u32, min_p: f64, seed: u64) -> Result<Draw, OutOfRange> {
        let check = |good: bool, name, range| if good { Ok(()) } else { Err(OutOfRange { name, range }) };
        check((0.0..=2.0).contains(&temperature), "temperature", "from 0 to 2")?;
        check(top_p > 0.0 && top_p <= 1.0, "top_p", "above 0 and at most 1")?;
        check((0.0..=1.0).contains(&min_p), "min_p", "from 0 to 1")?;
        // a card counts in half as many bits: what is nothing there is nothing
        if temperature as f32 == 0.0 || top_p as f32 == 0.0 || top_k == 1 {
            return Ok(Draw::Greedy);
        }
        Ok(Draw::Sampled(Dice { temperature: Real::new(temperature), top_p: Real::new(top_p), top_k, min_p: Real::new(min_p), seed }))
    }
}

impl Dice {
    pub fn temperature(&self) -> f32 {
        self.temperature.get()
    }
    pub fn top_p(&self) -> f32 {
        self.top_p.get()
    }
    /// 0: no limit.
    pub fn top_k(&self) -> u32 {
        self.top_k
    }
    pub fn min_p(&self) -> f32 {
        self.min_p.get()
    }
    pub fn seed(&self) -> u64 {
        self.seed
    }
}

/// What the door hears of an answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum News {
    /// The prompt is read. So many of its words were known from an earlier chat.
    Read { known: Rows },
    /// The next words, at least one.
    Words(Vec<Word>),
    /// Each entry contains the next word and its alternatives.
    Scored(Vec<Logs>),
    /// Nothing comes after this.
    End(End),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// One of the question's `ends`.
    Word(Word),
    /// As many words as were asked for, or as many as a chat can have.
    Length,
}

/// Why a question is not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NoPrompt,
    NoAnswerWanted,
    /// Prompt and first word do not fit.
    TooLong { asked: Pos, longest: Pos },
    /// So many wait already.
    Full { waiting: usize },
    /// The engine has met a fault; the program is about to end.
    Ending,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::NoPrompt => f.write_str("the prompt is empty"),
            Refusal::NoAnswerWanted => f.write_str("an answer of no words is asked for"),
            Refusal::TooLong { asked, longest } => write!(f, "the prompt has {} tokens, a chat here has at most {}", asked.0, longest.0),
            Refusal::Full { waiting } => write!(f, "{waiting} questions wait already"),
            Refusal::Ending => f.write_str("the engine has met a fault and is about to end"),
        }
    }
}

/// An answer on its way.
pub struct Answer {
    pub news: Receiver<News>,
    /// Dropped with the answer: then the engine stops writing it.
    pub listening: Listening,
}

/// As long as this lives somebody listens.
pub struct Listening(Option<Box<dyn FnOnce() + Send>>);

impl Listening {
    /// `gone` runs once, when nobody listens any more. It must not wait for anything.
    pub fn new(gone: impl FnOnce() + Send + 'static) -> Self {
        Listening(Some(Box::new(gone)))
    }
}
impl Drop for Listening {
    fn drop(&mut self) {
        if let Some(gone) = self.0.take() {
            gone();
        }
    }
}

/// What stands on the model's card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Facts {
    /// The name it is served under.
    pub name: String,
    /// The most words of a chat, prompt and answer.
    pub longest: Pos,
    /// How many different words there are.
    pub words: u32,
}

/// How the engine is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Health {
    /// The cards have done a piece of work since the last question came, or nobody asks.
    Well,
    /// Weights are loaded, rounds are recorded: it will answer, not yet.
    Starting,
    /// It will not answer again. The program is about to end.
    Fault(String),
}

/// The engine as the door sees it.
pub trait Engine: Send + Sync {
    fn facts(&self) -> &Facts;
    fn health(&self) -> Health;
    fn ask(&self, question: Question) -> Result<Answer, Refusal>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_as_the_apis_mean_them() {
        let dice = |t, p, k, m| Draw::new(t, p, k, m, 7);
        assert_eq!(dice(0.0, 0.9, 5, 0.0), Ok(Draw::Greedy));
        assert_eq!(dice(1.5, 0.9, 1, 0.0), Ok(Draw::Greedy));
        let Ok(Draw::Sampled(one)) = dice(0.7, 0.95, 64, 0.05) else { panic!("not sampled") };
        assert_eq!((one.temperature(), one.top_p(), one.top_k(), one.min_p(), one.seed()), (0.7, 0.95, 64, 0.05, 7));
        assert_eq!(dice(0.7, 1.0, 0, -0.0), dice(0.7, 1.0, 0, 0.0));
        for (name, bad) in [("temperature", dice(2.1, 1.0, 0, 0.0)), ("temperature", dice(f64::NAN, 1.0, 0, 0.0)), ("top_p", dice(1.0, 0.0, 0, 0.0)), ("min_p", dice(1.0, 1.0, 0, 1.5))] {
            assert_eq!(bad.map_err(|out| out.name), Err(name));
        }
    }
}
