// SPDX-License-Identifier: Apache-2.0
//! What a long talk costs before its next turn is on the cards: `next-turn FAMILY TOKENIZER.json TEXT WORDS...`. The real door, form and desk over a real connection, and in place
//! of the cards a thread that answers every order with one word. A client sends a talk of about so many words, then eleven times the same with one turn more. Printed: the middle
//! of the eleven, from the client's last byte on.
use desk::{Batching, CardNo, Drafts, Order, Pass, Pos, Rows, Said, Settings, Time, Window, Word};
use json::{Value, object};
use runner::Errand;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{Sender, channel};
use std::sync::Arc;
use std::time::{Duration, Instant};
use talk::{Answer, Engine, Facts, Health, Question, Refusal};

/// Tells when a question reaches the desk, and how long it is.
struct Timed(engine::Running, Sender<(Instant, usize)>);

impl Engine for Timed {
    fn facts(&self) -> &Facts {
        self.0.facts()
    }
    fn health(&self) -> Health {
        self.0.health()
    }
    fn ask(&self, question: Question) -> Result<Answer, Refusal> {
        self.1.send((Instant::now(), question.prompt.len())).expect("somebody counts");
        self.0.ask(question)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [family, tokenizer, text, lengths @ ..] = &args[..] else { panic!("next-turn FAMILY TOKENIZER.json TEXT WORDS...") };
    let text = std::fs::read_to_string(text).expect("the text");
    let tokenizer = text::Tokenizer::load(tokenizer).expect("a tokenizer");
    let facts = Facts { name: family.clone(), longest: Pos(300_000), words: tokenizer.vocab_size() as u32 };
    let form = text::form(family, tokenizer).expect("a form");
    let plan = Batching {
        company: vec![],
        common: 40_000,
        window: Window::Paged { pages: 4096, rows: Rows(2048) },
        drafts: vec![Rows(0)],
        read: vec![Pass::new(4096, 100)],
        write: vec![Pass::new(1, 10)],
        mixed: false,
        max_wait: Time(100_000),
    };
    let settings = Settings { slots: 1, longest: facts.longest, company_us: 0 };
    let watch = watch::Watch::without_end(1.try_into().expect("one card"), engine::UNDER_WAY.try_into().expect("orders under way"));
    let (orders, card) = channel();
    let (running, teller, work) = engine::open(facts, plan, settings, vec![orders], watch);
    let (asked, questions) = channel();
    let (began, first_orders) = channel();
    std::thread::spawn(move || work.run());
    std::thread::spawn(move || {
        let mut fresh = true;
        for errand in card {
            let (order, round) = match errand {
                Errand::Probe(round) => {
                    round.done(CardNo(0), round.number()).expect("in time");
                    continue;
                }
                Errand::Order(order, round) => (order, round),
            };
            if fresh {
                began.send(Instant::now()).expect("somebody counts");
            }
            fresh = !order.answers().is_empty();
            assert!(matches!(&*order, Order::Read { .. }), "one word was asked for");
            round.done(CardNo(0), round.number()).expect("in time");
            teller.done(order.piece(), order.answers().iter().map(|_| Said { words: vec![Word(35)], logs: None, drafts: Drafts::default() }).collect());
        }
    });
    let door = web::Door::new(vec![web::Model::new(Arc::new(Timed(running, asked)), Arc::new(form))]).expect("a door");
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port");
    let mut socket = TcpStream::connect(listener.local_addr().expect("an address")).expect("a connection");
    socket.set_nodelay(true).expect("a socket");
    let (server, _) = listener.accept().expect("a connection");
    std::thread::spawn(move || door.serve_connection(server));
    let mut input = BufReader::new(socket.try_clone().expect("a socket"));
    let turn = |role: &str, text: &str| object! { "role" => role, "content" => text };
    println!("{family}: words of the talk, its bytes; us: JSON alone, client's last byte to the desk, desk to the first order, first byte to the first order");
    for length in lengths {
        let length: usize = length.parse().expect("a number of words");
        // Six bytes a word is about what English and code have.
        let mut turns = vec![];
        let mut rest = text.get(..length * 9 / 2).unwrap_or(&text);
        while !rest.is_empty() {
            let cut = (1500..=rest.len()).find(|&k| rest.is_char_boundary(k)).unwrap_or(rest.len());
            turns.push(turn(if turns.len() % 2 == 0 { "user" } else { "assistant" }, &rest[..cut]));
            rest = &rest[cut..];
        }
        if turns.len() % 2 == 0 {
            turns.push(turn("user", "Go on."));
        }
        let mut laps: Vec<[Duration; 4]> = vec![];
        let (mut words, mut bytes) = (0, 0);
        for lap in 0..12 {
            let body = object! { "model" => family.as_str(), "max_tokens" => 1, "messages" => turns.clone() }.to_string();
            let began = Instant::now();
            std::hint::black_box(json::parse(body.as_bytes()).expect("JSON"));
            let parsed = began.elapsed();
            let request = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{body}", body.len());
            let start = Instant::now();
            socket.write_all(request.as_bytes()).expect("the door listens");
            let sent = Instant::now();
            let (asked, n) = questions.recv().expect("a question");
            let ordered = first_orders.recv().expect("an order");
            if lap > 0 {
                laps.push([parsed, asked.saturating_duration_since(sent), ordered - asked, ordered - start]);
            }
            (words, bytes) = (n, body.len());
            let (mut line, mut left) = (String::new(), 0);
            loop {
                line.clear();
                input.read_line(&mut line).expect("an answer");
                if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                    left = n.trim().parse().expect("a length");
                }
                if line == "\r\n" { break }
            }
            let mut answer = vec![0; left];
            input.read_exact(&mut answer).expect("the whole answer");
            assert!(matches!(json::parse(&answer), Ok(Value::Object(_))));
            turns.extend([turn("assistant", "Yes."), turn("user", "Go on.")]);
        }
        let middle = |k: usize| {
            let mut all: Vec<_> = laps.iter().map(|lap| lap[k]).collect();
            all.sort();
            all[all.len() / 2].as_micros()
        };
        println!("{words:7} {bytes:8}   {:6} {:6} {:6} {:6}", middle(0), middle(1), middle(2), middle(3));
    }
}
