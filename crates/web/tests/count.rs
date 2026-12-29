// SPDX-License-Identifier: Apache-2.0
// The counting card uses the units re-exported by desk.
extern crate desk as units;
#[path = "../../engine/tests/counting/mod.rs"]
mod counting;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;
use talk::Engine;

#[test]
fn count_through_the_web_door() {
    let (running, threads) = counting::begin(1000, 1);
    let answer = running.ask(counting::question(40, 3, 2, 99)).unwrap();
    assert_eq!(counting::hear(&answer.news).1, [43, 44]);
    drop(answer);
    let tok = text::Tokenizer::from_bytes(include_bytes!("../../text/tests/data/muse.json")).unwrap();
    let model = web::Model::new(Arc::new(running), Arc::new(text::form("muse", tok).unwrap()));
    let door = web::Door::new(vec![model]).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let (server, _) = listener.accept().unwrap();
    let worker = std::thread::spawn(move || door.serve_connection(server));
    // In the fixture vocabulary A..E are 45..49, and 140..143 are the bytes C3 to C6: each begins a character that the next one does not go on with.
    for (first, stream, connection) in [(45, false, "keep-alive"), (139, true, "keep-alive"), (45, true, "close")] {
        let body = format!(r#"{{"prompt":[{first}],"stream":{stream},"max_tokens":4,"return_token_ids":true}}"#);
        write!(client, "POST /v1/completions HTTP/1.1\r\nHost: local\r\nConnection: {connection}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    }
    let mut reply = String::new();
    client.read_to_string(&mut reply).unwrap();
    worker.join().unwrap().unwrap();
    for handle in threads { handle.join().unwrap() }
    assert_eq!(reply.matches("HTTP/1.1 200").count(), 3, "{reply}");
    assert!(reply.contains(r#""text":"BCDE""#) && reply.contains(r#""token_ids":[46,47,48,49]"#), "{reply}");
    for id in (46..=49).chain(140..=143) {
        assert_eq!(reply.matches(&format!(r#""token_ids":[{id}]"#)).count(), 1, "{id}: {reply}");
    }
    assert!(reply.ends_with("data: [DONE]\n\n\r\n0\r\n\r\n"));
}

#[derive(Clone, Copy)]
enum Departure { Before, Reading, Writing }

// Hold a real order open while the caller leaves. Only that order may
// finish. When the last Door is dropped the desk drains any remaining work.
fn depart(when: Departure) {
    use desk::{Batching, CardNo, Drafts, Order, Pass, Pos, Rows, Said, Settings, Time, Window, Word};
    use runner::Errand;
    use std::sync::mpsc::{RecvTimeoutError, channel};
    let wait = Duration::from_secs(2);
    let plan = Batching {
        company: vec![],
        common: 4, window: Window::None, drafts: vec![Rows(0)],
        read: vec![Pass::new(8, 1)], write: vec![Pass::new(1, 1)],
        mixed: false, max_wait: Time(100),
    };
    let tok = text::Tokenizer::from_bytes(include_bytes!("../../text/tests/data/muse.json")).unwrap();
    let facts = talk::Facts { name: "muse".into(), longest: Pos(64), words: tok.vocab_size() as u32 };
    let settings = Settings { slots: 1, longest: facts.longest, company_us: 0 };
    let watch = watch::Watch::without_end(1.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap());
    let (send, card) = channel();
    let (running, teller, work) = engine::open(facts, plan, settings, vec![send], watch);
    let desk = std::thread::spawn(move || work.run());
    let Errand::Probe(probe) = card.recv_timeout(wait).unwrap() else { panic!("no probe") };
    probe.done(CardNo(0), probe.number()).unwrap();
    let model = web::Model::new(Arc::new(running), Arc::new(text::form("muse", tok).unwrap()));
    let door = web::Door::new(vec![model]).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (server, _) = listener.accept().unwrap();
    let body = r#"{"prompt":[45],"max_tokens":8}"#;
    write!(client, "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    if matches!(when, Departure::Before) {
        client.shutdown(std::net::Shutdown::Write).unwrap();
    }
    let worker = std::thread::spawn(move || door.serve_connection(server));
    let finish = |order: &Order, round: watch::Round, word| {
        round.done(CardNo(0), round.number()).unwrap();
        teller.done(order.piece(), vec![Said { words: vec![Word(word)], logs: None, drafts: Drafts::default() }]);
    };
    if !matches!(when, Departure::Before) {
        let Errand::Order(read, round) = card.recv_timeout(wait).unwrap() else { panic!("missing read") };
        assert!(matches!(&*read, Order::Read { .. }));
        let (pending, round, word) = if matches!(when, Departure::Writing) {
            finish(&read, round, 46);
            let Errand::Order(write, round) = card.recv_timeout(wait).unwrap() else { panic!("missing write") };
            assert!(matches!(&*write, Order::Write { .. }));
            (write, round, 47)
        } else {
            (read, round, 46)
        };
        drop(client);
        std::thread::sleep(Duration::from_millis(20));
        finish(&pending, round, word);
    }
    assert!(matches!(card.recv_timeout(wait), Err(RecvTimeoutError::Disconnected)), "another round or desk failed to drain");
    let result = worker.join().unwrap();
    if matches!(when, Departure::Before) {
        assert_eq!(result.unwrap_err().kind(), std::io::ErrorKind::ConnectionAborted);
    }
    desk.join().unwrap();
}

#[test]
fn no_next_order_after_disconnect() {
    for when in [Departure::Before, Departure::Reading, Departure::Writing] {
        depart(when);
    }
}
