// SPDX-License-Identifier: Apache-2.0
//! Measure first-request constrained latency (JSON schema and strict tools) on a 129,280-token
//! Muse tokenizer, before and after pre-building `grammar::Words` in the shadow of weight loading.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};
use talk::{Answer, End, Engine, Facts, Health, Listening, News, Pos, Question, Refusal, Rows, Word};
use text::{Form, Tokenizer};
use web::Door;

struct Stub {
    facts: Facts,
    reply: Vec<Word>,
}

impl Engine for Stub {
    fn facts(&self) -> &Facts {
        &self.facts
    }
    fn health(&self) -> Health {
        Health::Well
    }
    fn ask(&self, _q: Question) -> Result<Answer, Refusal> {
        let (tx, news) = mpsc::channel();
        let _ = tx.send(News::Read { known: Rows(0) });
        let _ = tx.send(News::Words(self.reply.clone()));
        let _ = tx.send(News::End(End::Word(Word(129_268))));
        Ok(Answer { news, listening: Listening::new(|| {}) })
    }
}

/// Expand the test Muse tokenizer to 129,280 tokens so `grammar::Words::new` matches real vocab cost.
fn large_muse_form() -> Arc<dyn Form> {
    let mut base = include_str!("../../text/tests/data/muse.json").to_owned();
    // Shift the 15 added_tokens from 512..527 to 129_265..129_280 so vocab holds contiguous 0..129_265.
    for (old, new) in (512u32..527).rev().zip((129_265u32..129_280).rev()) {
        base = base.replace(&format!("\"id\":{old}"), &format!("\"id\":{new}"));
        base = base.replace(&format!("\"ids\":[{old}]"), &format!("\"ids\":[{new}]"));
    }
    let needle = r#","Ġthat":511},"merges""#;
    let at = base.find(needle).expect("expected muse.json vocab tail");
    let mut extra = String::with_capacity(128_753 * 18);
    extra.push_str(r#","Ġthat":511"#);
    for id in 512u32..129_265 {
        use std::fmt::Write as _;
        let _ = write!(extra, r#","w{id:06}":{id}"#);
    }
    extra.push_str(r#"},"merges""#);
    let mut full = String::with_capacity(base.len() + extra.len());
    full.push_str(&base[..at]);
    full.push_str(&extra);
    full.push_str(&base[at + needle.len()..]);
    let tok = Tokenizer::from_bytes(full.as_bytes()).expect("valid 129,280-token tokenizer");
    assert_eq!(tok.vocab_size(), 129_280);
    Arc::new(text::form("muse", tok).expect("muse form"))
}

fn post_chat(door: Door, body: &str) -> (Duration, String) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let (server, _) = listener.accept().unwrap();
    let conn = thread::spawn(move || door.serve_connection(server));
    let t0 = Instant::now();
    write!(
        client,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut reply = String::new();
    client.read_to_string(&mut reply).unwrap();
    let elapsed = t0.elapsed();
    conn.join().unwrap().unwrap();
    (elapsed, reply)
}

#[test]
fn first_constrained_request_does_not_pay_words_build() {
    let form = large_muse_form();
    let reply_words = form.plain(r#" to=user<|message|>{"ok":true}"#);
    let engine = Arc::new(Stub {
        facts: Facts { name: "muse".into(), longest: Pos(4096), words: 129_280 },
        reply: reply_words,
    });
    let schema_body = r#"{"model":"muse","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"response_format":{"type":"json_schema","json_schema":{"name":"ping","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}}}"#;
    let tool_body = r#"{"model":"muse","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"tools":[{"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"],"additionalProperties":false}}}]}"#;

    // 1) Measure lazy (un-preheated) first request for reference.
    let lazy_model = web::Model::new(engine.clone(), form.clone());
    let (lazy_elapsed, lazy_reply) = post_chat(Door::new(vec![lazy_model]).unwrap(), schema_body);
    assert!(lazy_reply.starts_with("HTTP/1.1 200 OK"), "{lazy_reply}");

    // 2) Build `web::Words` in the shadow of a simulated 200 ms weight load: startup gets no longer.
    let load_ms = Duration::from_millis(200);
    let t_start = Instant::now();
    let words = thread::scope(|scope| {
        let build = scope.spawn(|| web::Words::build(&*form));
        thread::sleep(load_ms);
        build.join().unwrap().expect("muse form has tokenizer")
    });
    let startup_elapsed = t_start.elapsed();
    assert!(
        startup_elapsed < load_ms + Duration::from_millis(30),
        "shadow build lengthened startup: {:.2} ms vs {:.2} ms load",
        startup_elapsed.as_secs_f64() * 1e3,
        load_ms.as_secs_f64() * 1e3,
    );

    // 3) Both JSON-schema and strict-tool first requests now pay < 10 ms (no Words::new build).
    let prebuilt_schema = web::Model::new(engine.clone(), form.clone()).with_words(words);
    let (schema_elapsed, schema_reply) = post_chat(Door::new(vec![prebuilt_schema]).unwrap(), schema_body);
    assert!(schema_reply.starts_with("HTTP/1.1 200 OK"), "{schema_reply}");

    let prebuilt_tool = web::Model::new(engine, form.clone())
        .with_words(web::Words::build(&*form).expect("muse form has tokenizer"));
    let (tool_elapsed, tool_reply) = post_chat(Door::new(vec![prebuilt_tool]).unwrap(), tool_body);
    assert!(tool_reply.starts_with("HTTP/1.1 200 OK"), "{tool_reply}");

    eprintln!(
        "MEASURED 129,280-vocab first request: lazy={:.2} ms, shadow_startup={:.2} ms (load 200 ms), prebuilt_schema={:.2} ms, prebuilt_tool={:.2} ms",
        lazy_elapsed.as_secs_f64() * 1e3,
        startup_elapsed.as_secs_f64() * 1e3,
        schema_elapsed.as_secs_f64() * 1e3,
        tool_elapsed.as_secs_f64() * 1e3,
    );
    assert!(
        schema_elapsed < Duration::from_millis(10) && schema_elapsed * 4 < lazy_elapsed,
        "prebuilt schema request too slow: {:.2} ms (lazy {:.2} ms)",
        schema_elapsed.as_secs_f64() * 1e3,
        lazy_elapsed.as_secs_f64() * 1e3,
    );
    assert!(
        tool_elapsed < Duration::from_millis(10) && tool_elapsed * 4 < lazy_elapsed,
        "prebuilt strict-tool request too slow: {:.2} ms (lazy {:.2} ms)",
        tool_elapsed.as_secs_f64() * 1e3,
        lazy_elapsed.as_secs_f64() * 1e3,
    );
}
