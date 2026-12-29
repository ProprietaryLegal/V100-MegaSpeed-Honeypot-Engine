// SPDX-License-Identifier: Apache-2.0
//! Questions and answers in words of the model, without the web door: for tests that want to see exactly what the cards say.
//!
//! In:  `{"name": "x", "prompt": [1, 2, 3], "most": 16, "ends": [2], "draw": {"temperature": 1, "top_p": 0.95, "top_k": 64, "min_p": 0, "seed": 7}}`;
//!      without `draw` the best word is taken
//! Out: `{"name": "x", "known": 0, "words": [...], "end": "length", "first_us": 1234, "all_us": 5678}`

use json::{At, Value, Wrong, object};
use std::io::{BufRead, Write};
use std::time::Instant;
use talk::{Answer, Draw, End, Engine, News, Question};
use units::{Rows, Word};

/// `together`: all questions are asked before the first answer is heard. The times then count the waiting, too. `fits`: does the model take this question?
pub fn run(engine: &dyn Engine, together: bool, fits: impl Fn(&Question) -> Result<(), String>) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    let questions = std::io::stdin().lock().lines().enumerate().map(|(number, line)| {
        let wrong = |why: String| format!("question {}: {why}", number + 1);
        let line = line.map_err(|why| wrong(why.to_string()))?;
        let value = json::parse(line.as_bytes()).map_err(|why| wrong(why.to_string()))?;
        read(&value.at("")).map_err(|why| wrong(why.to_string()))
    });
    let ask = |asked: Result<(String, Question), String>| {
        let (name, question) = asked?;
        fits(&question).map_err(|why| format!("{name}: {why}"))?;
        if question.prompt.iter().any(|w| talk::pictures::is_cell(*w)) {
            return Err(format!("{name}: picture words require an image in a chat request"));
        }
        let began = Instant::now();
        let answer = engine.ask(question).map_err(|why| format!("{name}: {why}"))?;
        Ok((name, answer, began))
    };
    let mut tell = |asked: Result<(String, Answer, Instant), String>| {
        let (name, answer, began) = asked?;
        let answer = hear(&name, &answer, began).ok_or_else(|| format!("{name}: the engine met a fault"))?;
        writeln!(out, "{answer}").and_then(|()| out.flush()).map_err(|why| why.to_string())
    };
    if together {
        questions.map(ask).collect::<Vec<_>>().into_iter().try_for_each(tell)
    } else {
        questions.map(ask).try_for_each(&mut tell)
    }
}

fn read(at: &At) -> Result<(String, Question), Wrong> {
    let words = |at: At| at.list()?.iter().map(|word| word.whole().map(Word)).collect::<Result<_, _>>();
    let ends = at.may("ends")?.map(words).transpose()?.unwrap_or_else(|| [].into());
    let draw = at.may("draw")?.map(|draw| {
        let real = |name, else_: f64| Ok::<_, Wrong>(draw.may(name)?.map(|at| at.real()).transpose()?.unwrap_or(else_));
        let whole = |name| Ok::<_, Wrong>(draw.may(name)?.map(|at| at.whole::<u64>()).transpose()?.unwrap_or(0));
        let top_k = u32::try_from(whole("top_k")?).map_err(|_| draw.wrong("top_k is too large"))?;
        Draw::new(real("temperature", 1.0)?, real("top_p", 1.0)?, top_k, real("min_p", 0.0)?, whole("seed")?).map_err(|why| draw.wrong(why.to_string()))
    });
    let draw = draw.transpose()?.unwrap_or(Draw::Greedy);
    let question = Question { more: None, prompt: words(at.field("prompt")?)?, most: Rows(at.field("most")?.whole()?), ends, draw };
    Ok((at.field("name")?.text()?.into(), question))
}

/// None: the news stopped before the end.
fn hear(name: &str, answer: &Answer, began: Instant) -> Option<Value> {
    let (mut words, mut known, mut first) = (vec![], 0, 0);
    let now = || began.elapsed().as_micros() as u64;
    for news in &answer.news {
        match news {
            News::Read { known: rows } => (known, first) = (rows.0, now()),
            News::Words(new) => words.extend(new.iter().map(|word| word.0)),
            News::Scored(_) => unreachable!("no scores requested"),
            News::End(end) => {
                let end = if let End::Word(_) = end { "word" } else { "length" };
                return Some(object! { "name" => name, "known" => known, "words" => words, "end" => end, "first_us" => first, "all_us" => now() });
            }
        }
    }
    None
}
