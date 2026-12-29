// SPDX-License-Identifier: Apache-2.0
//! Real HTTP, Muse tokenizer, engine, desk and drafts. The card reads a script.
//! Every scripted word must be allowed, including its end. Send one forbidden
//! draft before each legal continuation to exercise removal and reparenting.
use desk::{Batching, CardNo, Chunk, Drafts, Log, Logs, Order, Pass, Pos, Rows, Said, Scores, Settings, Time, Window, Word};
use runner::Errand;
use std::{collections::HashMap, net::TcpListener, sync::{Arc, mpsc::channel}, thread};
use talk::Facts;
use text::{Form, Tokenizer};
use watch::Watch;

fn allowed(row: &Scores, word: Word) -> bool {
    row.allowed.as_ref().is_none_or(|bits| bits[word.0 as usize / 64] >> (word.0 % 64) & 1 != 0)
}

fn say(script: &mut Vec<Word>, rows: &[Scores], inputs: &[Word], end: Word) -> Said {
    let mut words = vec![];
    let mut logs = rows.first().and_then(|s| s.top).map(|_| vec![]);
    for (i, row) in rows.iter().enumerate() {
        if i > 0 && inputs[i] != words[i - 1] { break }
        let word = script.pop().unwrap();
        if word == Word(65811) && script.len() > 5 {
            assert!(row.allowed.is_some(), "tool arguments must be masked");
        }
        assert!(allowed(row, word), "forbidden scripted word {word:?}");
        if let Some(items) = &mut logs {
            items.push(Logs { drawn: Log::new(word, 0.).unwrap(), top: vec![] });
        }
        words.push(word);
    }
    if rows.is_empty() { words.push(script.pop().unwrap()) }
    let mut drafts = Drafts::default();
    if let Some(&first) = script.last() && !rows.is_empty() && first != end {
        if script.contains(&Word(35)) {
            // Give the desk no draft at all. A choice of "7" forces one.
            return Said { words, logs, drafts };
        }
        drafts.words = vec![end, first];
        drafts.parents = vec![0, 0];
        if script.len() > 2 {
            drafts.words.push(script[script.len() - 2]);
            drafts.parents.push(2);
        }
    }
    Said { words, logs, drafts }
}

fn script(tok: &Tokenizer, prompt: &[Word], end: Word) -> Vec<Word> {
    let question = tok.decode(prompt, false).unwrap();
    let answer = if question.contains("CALL WEATHER") {
        " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    } else if question.contains("SPACE") {
        " to=user<|message|> "
    } else if question.contains("DIGIT") {
        " to=user<|message|>7"
    } else if question.contains("CHOOSE") {
        " to=user<|message|>Paris"
    } else if question.contains("UNCONSTRAINED") {
        " to=user<|message|>Hello"
    } else {
        " to=commentary<|message|>Checking.<|eom|><|start|>assistant to=user<|message|>{\"city\":\"Paris\"}"
    };
    let mut words = tok.encode(answer);
    words.push(end);
    words.reverse();
    words
}

fn main() {
    let tok = Tokenizer::load(std::env::args_os().nth(1).expect("Muse tokenizer")).unwrap();
    let facts = Facts { name: "muse".into(), longest: Pos(8192), words: tok.vocab_size() as u32 };
    let form = Arc::new(text::form("muse", tok).unwrap());
    let limit = match std::env::args().nth(2).as_deref() {
        None => Rows(3),
        Some("--without-drafter") => Rows(0),
        Some(other) => panic!("unknown argument {other}"),
    };
    let model = Batching {
        company: vec![],
        common: 4096, window: Window::None, drafts: vec![limit; 4],
        read: vec![Pass::new(2048, 100)], write: vec![Pass::new(16, 10)],
        mixed: false, max_wait: Time(100_000),
    };
    let (orders, card) = channel();
    let watch = Watch::without_end(1.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap());
    let settings = Settings { slots: 4, longest: facts.longest, company_us: 0 };
    let (running, teller, work) = engine::open(facts, model, settings, vec![orders], watch);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let door = web::Door::new(vec![web::Model::new(Arc::new(running), form.clone())]).unwrap();
    thread::spawn(move || work.run());
    thread::spawn(move || {
        let mut scripts = HashMap::new();
        let end = form.ends()[0];
        for errand in card {
            let (order, round) = match errand {
                Errand::Probe(r) => { r.done(CardNo(0), r.number()).unwrap(); continue }
                Errand::Order(o, r) => (o, r),
            };
            let answers = match &*order {
                Order::Read { chunks, .. } => chunks.iter().filter_map(|c| {
                    let Chunk::Read(p) = c else { panic!("unexpected writer") };
                    p.last?;
                    let tok = form.tokenizer().unwrap();
                    if tok.decode(&p.words, false).unwrap().contains("AUTO FREE") {
                        assert!(p.scores.as_ref().is_none_or(|s| s.allowed.is_none()), "auto masked the first token");
                    }
                    let mut words = script(tok, &p.words, end);
                    let said = say(&mut words, p.scores.as_slice(), &[], end);
                    scripts.insert(p.slot, words);
                    Some(said)
                }).collect(),
                Order::Write { rounds, .. } => rounds.iter().map(|r| {
                    assert!(!r.words[1..].contains(&end));
                    assert!(r.parents.is_empty(), "only the legal chain may survive");
                    let script = scripts.get_mut(&r.slot).unwrap();
                    if script.last() == Some(&Word(35)) {
                        assert_eq!(r.words.get(1), Some(&Word(35)), "missing forced draft");
                    }
                    say(script, &r.scores, &r.words, end)
                }).collect(),
                _ => panic!("unexpected stage"),
            };
            round.done(CardNo(0), round.number()).unwrap();
            teller.done(order.piece(), answers);
        }
    });
    println!("http://{}", listener.local_addr().unwrap());
    door.serve(listener).unwrap()
}
