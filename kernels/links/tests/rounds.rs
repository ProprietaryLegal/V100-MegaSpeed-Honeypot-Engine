// SPDX-License-Identifier: Apache-2.0
//! Build in the test snapshot as a honeypot example. Same question format as
//! honeypot words, one chat at a time, counting the batches that actually arrive.
#[path = "../src/options.rs"]
mod options;
#[path = "../src/start.rs"]
mod start;
#[path = "../src/store.rs"]
mod store;

use json::{At, Value, Wrong, object};
use model::Family;
use options::{Command, Options};
use pack::Pack;
use std::io::BufRead;
use std::time::Instant;
use talk::{Answer, Draw, End, Engine, News, Question};
use units::{Rows, Word};

fn main() -> Result<(), String> {
    let options = Options::read(std::env::args().skip(1)).map_err(|why| format!("{why}\n{}", options::HELP))?;
    if options.command != Command::Words || options.together || options.on_paper() || options.cards.is_empty() {
        return Err("use rounds words PACK --card BUS ... without --together".into());
    }
    card::prepare(card::Layout::Usual).map_err(|fault| fault.to_string())?;
    let packs = (0..options.cards.len()).map(|i| Pack::open(options.pack.join(format!("rank{i}.hpk"))))
        .collect::<std::io::Result<Vec<_>>>().map_err(|e| e.to_string())?;
    let family = muse::Muse::read(&packs.iter().map(Pack::head).collect::<Vec<_>>())?;
    let fit = family.fit(options.without_a_card(), &options.wishes)?;
    eprintln!("{} ranks, up to {} words per chat", fit.parts.len(), fit.settings.longest.0);
    drop(fit);
    let started = start::start(family, packs, &options)?;
    let result = ask(&*started.engine);
    started.end();
    result
}

fn ask(engine: &dyn Engine) -> Result<(), String> {
    for line in std::io::stdin().lock().lines() {
        let value = json::parse(line.map_err(|e| e.to_string())?.as_bytes()).map_err(|e| e.to_string())?;
        let (name, question) = read(&value.at("")).map_err(|e| e.to_string())?;
        // With no stop words to hold back, the initial pass gives one
        // word and each subsequent write order yields exactly one batch.
        if !question.ends.is_empty() || question.most.0 < 2 {
            return Err("round counting needs at least two words and no stop IDs".into());
        }
        let began = Instant::now();
        let answer = engine.ask(question).map_err(|e| e.to_string())?;
        println!("{}", hear(&name, &answer, began).ok_or_else(|| format!("{name}: no complete answer"))?);
    }
    Ok(())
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
    let mut batches = 0u32;
    let now = || began.elapsed().as_micros() as u64;
    for news in &answer.news {
        match news {
            News::Read { known: rows } => (known, first) = (rows.0, now()),
            News::Words(new) => {
                assert!(!new.is_empty() && (batches > 0 || new.len() == 1));
                batches += 1;
                words.extend(new.iter().map(|word| word.0));
            }
            News::Scored(_) => unreachable!("no scores requested"),
            News::End(end) => {
                let end = if let End::Word(_) = end { "word" } else { "length" };
                return Some(object! { "name" => name, "known" => known, "words" => words, "end" => end, "first_us" => first, "all_us" => now(), "rounds" => batches.checked_sub(1)? });
            }
        }
    }
    None
}
