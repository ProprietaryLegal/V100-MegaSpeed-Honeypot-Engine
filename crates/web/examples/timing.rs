// SPDX-License-Identifier: Apache-2.0
//! Paired loopback times. The real desk receives each question and the
//! test card returns Muse word 35. Run through tests/timing.py.
use desk::{Batching, CardNo, Chunk, Drafts, Order, Pass, Pos, Rows, Said, Settings, Time, Window, Word};
use runner::Errand;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, mpsc::{Sender, channel}};
use std::time::{Duration, Instant};
use talk::{Answer, Engine, Facts, Health, Question, Refusal};
use text::{Form, Tokenizer};

struct Timed(engine::Running, Sender<(Instant, usize)>);

impl Engine for Timed {
    fn facts(&self) -> &Facts { self.0.facts() }
    fn health(&self) -> Health { self.0.health() }
    fn ask(&self, q: Question) -> Result<Answer, Refusal> {
        self.1.send((Instant::now(), q.prompt.len())).unwrap();
        self.0.ask(q)
    }
}

fn main() {
    let tok = Tokenizer::load(std::env::args_os().nth(1).expect("Muse tokenizer")).unwrap();
    let facts = Facts { name: "muse".into(), longest: Pos(210_000), words: tok.vocab_size() as u32 };
    let form = Arc::new(text::form("muse", tok).unwrap());
    let plan = Batching {
        company: vec![],
        common: 14000, window: Window::None, drafts: vec![Rows(0)],
        read: vec![Pass::new(4096, 100)], write: vec![Pass::new(1, 10)],
        mixed: false, max_wait: Time(100_000),
    };
    let settings = Settings { slots: 1, longest: facts.longest, company_us: 0 };
    let watch = watch::Watch::without_end(1.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap());
    let (orders, card) = channel();
    let (running, teller, work) = engine::open(facts, plan, settings, vec![orders], watch);
    let (entered, questions) = channel();
    let (done, words) = channel();
    let (ready, probe) = channel();
    let door = web::Door::new(vec![web::Model::new(Arc::new(Timed(running, entered)), form.clone())]).unwrap();
    let desk = std::thread::spawn(move || work.run());
    let counter = std::thread::spawn(move || {
        for errand in card {
            let (order, round) = match errand {
                Errand::Probe(r) => {
                    r.done(CardNo(0), r.number()).unwrap();
                    ready.send(()).unwrap();
                    continue;
                }
                Errand::Order(order, round) => (order, round),
            };
            let Order::Read { chunks, .. } = &*order else { panic!("one token was requested") };
            let answers: Vec<_> = chunks.iter().filter_map(|c| {
                let Chunk::Read(p) = c else { panic!("unexpected writer") };
                p.last.map(|_| Said { words: vec![Word(35)], logs: None, drafts: Drafts::default() })
            }).collect();
            round.done(CardNo(0), round.number()).unwrap();
            let last = !answers.is_empty();
            let stamp = Instant::now();
            teller.done(order.piece(), answers);
            if last { done.send(stamp).unwrap() }
        }
    });
    let wait = Duration::from_secs(3);
    probe.recv_timeout(wait).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    socket.set_read_timeout(Some(wait)).unwrap();
    socket.set_nodelay(true).unwrap();
    let (server, _) = listener.accept().unwrap();
    let worker = std::thread::spawn(move || door.serve_connection(server).unwrap());
    let mut input = BufReader::new(socket.try_clone().unwrap());
    println!("Median microseconds, 11 runs after one warmup. Last byte to ask, teller to data, parse alone, encode alone.");
    for (line, n) in std::io::stdin().lines().zip([100,100,10000,10000,200000,200000]) {
        let body = line.unwrap();
        let mut times = [vec![], vec![], vec![], vec![]];
        let mut kind = "ids";
        for run in 0..12 {
            let start = Instant::now();
            let doc = json::parse(body.as_bytes()).unwrap();
            let parsed = start.elapsed();
            let prompt = doc.at("").field("prompt").unwrap();
            let encoded = if let json::Value::Text(s) = prompt.value {
                kind = "text";
                let start = Instant::now();
                let ids = form.plain(s);
                assert_eq!(ids.len(), n);
                start.elapsed()
            } else { Duration::ZERO };
            drop(doc);
            write!(socket, "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
            let (prefix, last) = body.as_bytes().split_at(body.len() - 1);
            socket.write_all(prefix).unwrap();
            let sent = Instant::now();
            socket.write_all(last).unwrap();
            let mut line = String::new();
            let mut data = None;
            loop {
                line.clear();
                assert!(input.read_line(&mut line).unwrap() > 0);
                if line.starts_with("HTTP/") { assert!(line.starts_with("HTTP/1.1 200 "), "{line}") }
                if line.starts_with("data: ") && data.is_none() {
                    data = Some(Instant::now());
                    assert!(line.contains(r#""text":"7""#), "{line}");
                }
                if line == "0\r\n" { break }
            }
            let mut crlf = [0; 2];
            input.read_exact(&mut crlf).unwrap();
            assert_eq!(&crlf, b"\r\n");
            let (asked, count) = questions.recv_timeout(wait).unwrap();
            assert_eq!(count, n);
            let returned = words.recv_timeout(wait).unwrap();
            if run > 0 {
                for (values, value) in times.iter_mut().zip([asked - sent, data.unwrap() - returned, parsed, encoded]) {
                    values.push(value.as_nanos() as u64);
                }
            }
        }
        println!("{n} {kind} {:?}", times.map(|mut v| { v.sort_unstable(); v[5] as f64 / 1000.0 }));
    }
    drop(input);
    drop(socket);
    worker.join().unwrap();
    desk.join().unwrap();
    counter.join().unwrap();
}
