// SPDX-License-Identifier: Apache-2.0
// https://www.rfc-editor.org/rfc/rfc9112 sections 3, 6, 7 and 9.
#[path = "../examples/scripted/model.rs"]
mod model;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};
use web::{Door, Limits};

fn connect() -> TcpStream {
    connect_model("first")
}

fn connect_model(name: &str) -> TcpStream {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let (server, _) = listener.accept().unwrap();
    let limits = Limits { head_bytes: 512, body_bytes: 256, request_time: Duration::from_millis(250) };
    let door = Door::with_limits(vec![model::script(name)], limits).unwrap();
    thread::spawn(move || door.serve_connection(server));
    client
}

fn exchange(request: &str) -> String {
    let mut socket = connect();
    socket.write_all(request.as_bytes()).unwrap();
    let mut reply = String::new();
    socket.read_to_string(&mut reply).unwrap();
    reply
}

#[test]
fn chunks_continue_trailers_and_next_request() {
    let mut socket = connect();
    socket.write_all(b"POST /tokenize HTTP/1.1\r\nHost: local\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n").unwrap();
    let mut response = [0; 25];
    socket.read_exact(&mut response).unwrap();
    assert_eq!(&response, b"HTTP/1.1 100 Continue\r\n\r\n");
    socket
        .write_all(b"5;x=y\r\n{\"pro\r\n9\r\nmpt\":\"A\"}\r\n0\r\nX-Note: end\r\n\r\nGET /health HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut text = String::new();
    socket.read_to_string(&mut text).unwrap();
    assert_eq!(text.matches("HTTP/1.1 200 OK").count(), 2, "{text}");
    assert!(text.contains(r#""tokens":[65]"#));
    assert!(text.contains(r#""status":"ok""#));
}

#[test]
fn pipelining_while_an_answer_is_being_written() {
    let mut client = BufReader::new(connect());
    let body = r#"{"prompt":"flood","max_tokens":40,"stream":true}"#;
    write!(client.get_mut(), "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut status = String::new();
    client.read_line(&mut status).unwrap();
    assert_eq!(status, "HTTP/1.1 200 OK\r\n");
    client.get_mut().write_all(b"GET /health HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n").unwrap();
    let mut rest = String::new();
    client.read_to_string(&mut rest).unwrap();
    assert!(rest.contains("data: [DONE]\n\n\r\n0\r\n\r\nHTTP/1.1 200 OK"));
    assert!(rest.ends_with(r#"{"status":"ok"}"#));
}

#[test]
fn limits_and_framing() {
    for (header, status) in [
        ("Transfer-Encoding: chunked\r\nContent-Length: 9", 400),
        ("Transfer-Encoding: gzip, chunked", 501),
        ("Host: again", 400),
        ("Content-Length: +1", 400),
        ("Content-Length: 2\r\nContent-Length: 3", 400),
        ("Content-Length : 2", 400),
        ("Expect: other", 417),
        ("Content-Length: 257\r\nExpect: 100-continue", 413),
        ("Transfer-Encoding: chunked\r\n\r\n101", 413),
        ("Transfer-Encoding: chunked\r\n\r\n-1", 400),
        ("Transfer-Encoding: chunked\r\n\r\n1\r\naXX", 400),
        ("Transfer-Encoding: chunked\r\n\r\n0\r\nContent-Length: 5", 400),
        (&format!("X: {}", "x".repeat(501)), 431),
    ] {
        let result = exchange(&format!("POST /v1/messages HTTP/1.1\r\nHost: local\r\n{header}\r\n\r\n"));
        assert!(result.starts_with(&format!("HTTP/1.1 {status} ")), "{header}: {result}");
        assert!(result.contains(r#""type":"error""#), "{result}");
    }
    let result = exchange("POST /v1/messages HTTP/1.1\r\nHost: local\r\nContent-Length: 5\r\n\r\n{}");
    assert!(result.starts_with("HTTP/1.1 408 "));
}

#[test]
fn slow_trickle_does_not_renew_deadline() {
    let mut socket = connect();
    socket.write_all(b"POST /tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n\r\n").unwrap();
    let start = Instant::now();
    thread::sleep(Duration::from_millis(175));
    socket.write_all(b"1").unwrap();
    let mut status = String::new();
    BufReader::new(socket).read_line(&mut status).unwrap();
    assert!(status.starts_with("HTTP/1.1 408 "));
    assert!(start.elapsed() < Duration::from_millis(380));
}

#[test]
fn end_requires_engine_end() {
    for prompt in ["hello", "fault"] {
        let body = format!(r#"{{"model":"first","prompt":"{prompt}","stream":true}}"#);
        let text = exchange(&format!("POST /v1/completions HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
        assert!(text.starts_with("HTTP/1.1 200 OK"), "{text}");
        assert!(text.contains("Transfer-Encoding: chunked"));
        assert_eq!(text.contains("[DONE]"), prompt == "hello");
        assert!(text.ends_with("0\r\n\r\n"));
        assert_eq!(text.contains(r#""type":"server_error""#), prompt == "fault");
    }
}

fn post(path: &str, body: &str) -> String {
    exchange(&format!("POST {path} HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()))
}

/// Beside the messages or among the form's own settings: the same prompt and the same answer.
#[test]
fn thinking_is_switched_in_either_place() {
    let ask = |more: &str| {
        let answer = post("/v1/chat/completions", &format!(r#"{{"messages":[{{"role":"user","content":"hello"}}],"return_token_ids":true{more}}}"#));
        let body = answer.split_once("\r\n\r\n").unwrap().1.to_owned();
        (answer.starts_with("HTTP/1.1 200 "), body)
    };
    let prompt = |more: &str| {
        let (good, body) = ask(more);
        assert!(good, "{more}: {body}");
        body.split_once(r#""prompt_token_ids":["#).unwrap().1.split_once(']').unwrap().0.to_owned()
    };
    let (plain, thinks) = (prompt(""), prompt(r#","chat_template_kwargs":{"enable_thinking":true}"#));
    assert_ne!(plain, thinks);
    assert_eq!(prompt(r#","enable_thinking":true"#), thinks);
    assert_eq!(prompt(r#","enable_thinking":true,"chat_template_kwargs":{"enable_thinking":true}"#), thinks);
    assert_eq!(prompt(r#","enable_thinking":false"#), plain);
    for wrong in [r#","enable_thinking":true,"chat_template_kwargs":{"enable_thinking":false}"#, r#","enable_thinking":"yes""#] {
        let (good, body) = ask(wrong);
        assert!(!good && body.contains(r#""param":"enable_thinking""#), "{wrong}: {body}");
    }
}

// https://platform.claude.com/docs/en/api/errors
#[test]
fn the_witness_asks_in_words_of_the_model() {
    let path = "/v1/completions";
    let good = post(path, r#"{"prompt":[66,0,65],"max_tokens":10,"ignore_eos":true,"return_token_ids":true}"#);
    assert!(good.starts_with("HTTP/1.1 200 "));
    assert!(good.contains(r#""prompt_token_ids":[66,0,65]"#));
    assert!(good.contains(r#""token_ids":[72,101,108,108,111,32,127757,33,1114112,72]"#));
    assert!(good.contains(r#""finish_reason":"length""#));
    let bad = post(path, r#"{"prompt":[66,1114118,65]}"#);
    assert!(bad.starts_with("HTTP/1.1 400 ") && bad.contains(r#""param":"prompt[1]""#));
    let scores = post(path, r#"{"prompt":[66],"return_tokens_as_token_ids":true,"logprobs":5}"#);
    assert!(scores.starts_with("HTTP/1.1 200 ") && scores.contains(r#""tokens":["token_id:72","token_id:101""#), "{scores}");
}

#[test]
fn overload_is_distinct_from_validation() {
    let reply = post("/v1/messages", r#"{"messages":[{"role":"user","content":"busy"}],"max_tokens":3}"#);
    assert!(reply.starts_with("HTTP/1.1 529 ") && reply.contains("overloaded_error"), "{reply}");
    let reply = post("/v1/completions", r#"{"prompt":"busy"}"#);
    assert!(reply.starts_with("HTTP/1.1 429 ") && reply.contains("rate_limit_error"));
}

#[test]
fn method_errors_name_the_allowed_method() {
    let reply = exchange("GET /v1/chat/completions HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n");
    assert!(reply.starts_with("HTTP/1.1 405 ") && reply.contains("\r\nAllow: POST\r\n"));
}

/// As in vLLM.
#[test]
fn every_chunk_can_say_how_many_words_there_are() {
    let ask = |options: &str| -> Vec<String> {
        let text = post("/v1/completions", &format!(r#"{{"prompt":"hello","stream":true,"stream_options":{options}}}"#));
        text.split("data: ").skip(1).map(str::to_owned).collect()
    };
    // A letter is a word of this model, so the prompt has five.
    let usage = |written: usize| format!(r#""usage":{{"prompt_tokens":5,"completion_tokens":{written},"total_tokens":{}"#, 5 + written);
    let each = ask(r#"{"include_usage":true,"continuous_usage_stats":true}"#);
    for (k, letter) in "Hello 🌍!".chars().enumerate() {
        assert!(each[k].contains(&format!(r#""text":"{letter}""#)) && each[k].contains(&usage(k + 1)), "{}", each[k]);
    }
    let once = ask(r#"{"include_usage":true}"#);
    for events in [&each, &once] {
        let [.., last, done] = events.as_slice() else { panic!("{events:?}") };
        assert!(last.contains(r#""choices":[]"#) && last.contains(r#""usage":{"prompt_tokens":5"#) && done.starts_with("[DONE]"), "{events:?}");
    }
    assert!(once[..once.len() - 2].iter().all(|event| event.contains(r#""usage":null"#)), "{once:?}");
    for without in [r#"{"continuous_usage_stats":true}"#, "{}"] {
        assert!(ask(without).iter().all(|event| !event.contains("usage")), "{without}");
    }
}

#[test]
fn legacy_completion_default_length() {
    let reply = post("/v1/completions", r#"{"prompt":"flood"}"#);
    assert!(reply.contains(r#""text":"xxxxxxxxxxxxxxxx""#));
    assert!(reply.contains(r#""finish_reason":"length""#));
}

#[test]
fn legitimate_token_limit_in_tool_arguments() {
    let reply = post(
        "/v1/messages",
        r#"{"messages":[{"role":"user","content":"lookup"}],"max_tokens":14,"tools":[{"name":"weather","input_schema":{"type":"object"}}]}"#,
    );
    assert!(reply.starts_with("HTTP/1.1 200 ") && reply.contains(r#""stop_reason":"max_tokens""#), "{reply}");
    assert!(!reply.contains("tool_use"));
}

#[test]
fn engine_health_controls_admission_and_health() {
    assert!(Door::new(vec![]).is_err());
    assert!(Door::new(vec![model::script("first"), model::script("first")]).is_err());
    for name in ["starting", "faulted"] {
        for request in [
            "GET /health HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n",
            "POST /v1/completions HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: 14\r\n\r\n{\"prompt\":\"A\"}",
        ] {
            let mut socket = connect_model(name);
            socket.write_all(request.as_bytes()).unwrap();
            let mut reply = String::new();
            socket.read_to_string(&mut reply).unwrap();
            assert!(reply.starts_with("HTTP/1.1 503 ") && reply.contains(name), "{reply}");
        }
    }
}

#[test]
fn sampling_cannot_underflow_to_zero() {
    for field in ["temperature", "top_p", "min_p"] {
        for value in ["1e-999", "1e-50"] {
            let body = format!(r#"{{"prompt":"a","{field}":{value}}}"#);
            let reply = post("/v1/completions", &body);
            assert!(reply.starts_with("HTTP/1.1 400 ") && reply.contains(field), "{body} {reply}");
        }
    }
}

#[test]
fn messages_fault_gets_one_error_and_no_stop() {
    let reply = post("/v1/messages", r#"{"model":"first","messages":[{"role":"user","content":"fault"}],"stream":true,"max_tokens":16}"#);
    assert_eq!(reply.matches("event: error\n").count(), 1, "{reply}");
    assert!(reply.contains(r#""type":"api_error""#));
    assert!(!reply.contains("event: message_stop"));
    assert!(reply.ends_with("0\r\n\r\n"));
}

#[test]
fn lost_news_before_a_whole_answer_is_a_single_error() {
    for (path, body, kind) in [
        ("/v1/completions", r#"{"prompt":"fault"}"#, "server_error"),
        ("/v1/messages", r#"{"messages":[{"role":"user","content":"fault"}],"max_tokens":16}"#, "api_error"),
    ] {
        let reply = post(path, body);
        assert!(reply.starts_with("HTTP/1.1 500 ") && reply.contains(kind), "{reply:?}");
        assert!(!reply.contains("finish_reason") && !reply.contains("stop_reason"));
    }
}

/// The client is told that it was interrupted. Why, the log of the server has to say: without it a fault that comes once a night is never found.
#[test]
fn the_reason_of_a_cut_answer_reaches_the_log() {
    for stream in [true, false] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let (server, _) = listener.accept().unwrap();
        let door = Door::new(vec![model::script("first")]).unwrap();
        let connection = thread::spawn(move || door.serve_connection(server));
        let body = format!(r#"{{"prompt":"fault","max_tokens":40,"stream":{stream}}}"#);
        write!(client, "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut told = String::new();
        client.read_to_string(&mut told).unwrap();
        assert!(told.contains("generation interrupted") && !told.contains("disconnected"), "{told}");
        // "fault" is five words for this model, one for each letter
        let logged = connection.join().unwrap().unwrap_err().to_string();
        assert_eq!(logged, "engine disconnected before End (a question of 5 words, at most 40 back)");
    }
}

/// Python's http.client and many others hang up when they have read the last event. A log full of broken pipes hides the one that is a fault.
#[test]
fn a_client_that_hangs_up_behind_the_last_event_is_no_fault() {
    for (path, body, last) in [
        ("/v1/completions", r#"{"prompt":"hello","max_tokens":40,"stream":true}"#, "data: [DONE]\n"),
        ("/v1/messages", r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":40,"stream":true}"#, "event: message_stop\n"),
    ] {
        for _ in 0..100 {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = BufReader::with_capacity(1, TcpStream::connect(listener.local_addr().unwrap()).unwrap());
            client.get_mut().set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let (server, _) = listener.accept().unwrap();
            let door = Door::new(vec![model::script("first")]).unwrap();
            let connection = thread::spawn(move || door.serve_connection(server));
            write!(client.get_mut(), "POST {path} HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut line = String::new();
            while line != last {
                line.clear();
                assert_ne!(client.read_line(&mut line).unwrap(), 0, "no {last}");
            }
            drop(client);
            connection.join().unwrap().unwrap();
        }
    }
}

#[test]
fn retry_hint_for_a_model_still_starting() {
    let mut socket = connect_model("starting");
    socket.write_all(b"GET /health HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n").unwrap();
    let mut reply = String::new();
    socket.read_to_string(&mut reply).unwrap();
    assert!(reply.starts_with("HTTP/1.1 503 ") && reply.contains("\r\nRetry-After: 1\r\n"));
}

#[test]
fn logprobs_handles_invalid_utf8_lead_followed_by_held_byte() {
    use std::sync::{Arc, mpsc};
    use talk::{Answer, End, Engine, Facts, Health, Listening, Log, Logs, News, Pos, Question, Refusal, Rows, Word};
    use text::{Form, Tokenizer};

    struct Fixed {
        facts: Facts,
        words: Vec<Word>,
    }
    impl Engine for Fixed {
        fn facts(&self) -> &Facts { &self.facts }
        fn health(&self) -> Health { Health::Well }
        fn ask(&self, _q: Question) -> Result<Answer, Refusal> {
            let (tx, news) = mpsc::channel();
            let _ = tx.send(News::Read { known: Rows(0) });
            for &word in &self.words {
                let _ = tx.send(News::Scored(vec![Logs { drawn: Log::new(word, -0.5).unwrap(), top: vec![] }]));
            }
            let _ = tx.send(News::End(End::Length));
            Ok(Answer { news, listening: Listening::new(|| {}) })
        }
    }

    let tok = Tokenizer::from_bytes(include_bytes!("../../text/tests/data/muse.json")).unwrap();
    let byte = |b: u8| {
        (0..tok.vocab_size()).map(|i| Word(i as u32)).find(|&w| tok.bytes(w).unwrap() == [b]).unwrap()
    };
    let words = [0xc3, 0xe2, 0x82, 0xac].into_iter().map(byte).collect();
    let form = Arc::new(text::form("muse", tok).unwrap());
    let engine = Arc::new(Fixed {
        facts: Facts { name: "muse".into(), longest: Pos(1024), words: form.tokenizer().unwrap().vocab_size() as u32 },
        words,
    });
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let (server, _) = listener.accept().unwrap();
    let door = Door::new(vec![web::Model::new(engine, form)]).unwrap();
    let connection = thread::spawn(move || door.serve_connection(server));
    let body = r#"{"prompt":"hi","max_tokens":4,"logprobs":0}"#;
    write!(client, "POST /v1/completions HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut reply = String::new();
    client.read_to_string(&mut reply).unwrap();
    let logged = connection.join().unwrap();
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "reply={reply}\nlogged={logged:?}");
    assert!(reply.contains("\u{FFFD}€"), "{reply}");
}

#[test]
fn responses_endpoint_ignores_thinking_blocks() {
    use std::sync::{Arc, mpsc};
    use talk::{Answer, End, Engine, Facts, Health, Listening, News, Pos, Question, Refusal, Rows, Word};
    use text::{Form, Tokenizer};

    struct Fixed {
        facts: Facts,
        words: Vec<Word>,
    }
    impl Engine for Fixed {
        fn facts(&self) -> &Facts { &self.facts }
        fn health(&self) -> Health { Health::Well }
        fn ask(&self, _q: Question) -> Result<Answer, Refusal> {
            let (tx, news) = mpsc::channel();
            let _ = tx.send(News::Read { known: Rows(0) });
            let _ = tx.send(News::Words(self.words.clone()));
            let _ = tx.send(News::End(End::Word(Word(515))));
            Ok(Answer { news, listening: Listening::new(|| {}) })
        }
    }

    let tok = Tokenizer::from_bytes(include_bytes!("../../text/tests/data/muse.json")).unwrap();
    let form = Arc::new(text::form("muse", tok).unwrap());
    let words = form.plain(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi");
    let engine = Arc::new(Fixed {
        facts: Facts { name: "muse".into(), longest: Pos(1024), words: form.tokenizer().unwrap().vocab_size() as u32 },
        words,
    });
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let (server, _) = listener.accept().unwrap();
    let door = Door::new(vec![web::Model::new(engine, form)]).unwrap();
    let connection = thread::spawn(move || door.serve_connection(server));
    let body = r#"{"input":"hello","max_output_tokens":64}"#;
    write!(client, "POST /v1/responses HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut reply = String::new();
    client.read_to_string(&mut reply).unwrap();
    let logged = connection.join().unwrap();
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "reply={reply}\nlogged={logged:?}");
    assert!(reply.contains(r#""text":"hi""#), "{reply}");
}

#[test]
fn keepalive_idle_wait_does_not_eat_next_request_deadline() {
    let mut socket = connect();
    socket.write_all(b"GET /health HTTP/1.1\r\nHost: local\r\n\r\n").unwrap();
    let mut reader = BufReader::new(socket);
    let mut line = String::new();
    let mut len = 0usize;
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        if let Some(v) = line.strip_prefix("Content-Length: ") {
            len = v.trim().parse().unwrap();
        }
        if line == "\r\n" {
            break;
        }
    }
    let mut first = vec![0; len];
    reader.read_exact(&mut first).unwrap();
    // Stay idle for 180 ms (< 250 ms keep-alive limit), then upload a request in 100 ms (< 250 ms request limit).
    thread::sleep(Duration::from_millis(180));
    let body = r#"{"prompt":"A"}"#;
    write!(
        reader.get_mut(),
        "POST /tokenize HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )
    .unwrap();
    thread::sleep(Duration::from_millis(100));
    let _ = reader.get_mut().write_all(body.as_bytes());
    let mut reply = String::new();
    reader.read_to_string(&mut reply).unwrap();
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "idle keep-alive time triggered 408: {reply}");
}

#[test]
fn broken_tool_call_in_whole_and_stream_answers() {
    use std::sync::{Arc, mpsc};
    use talk::{Answer, End, Engine, Facts, Health, Listening, News, Pos, Question, Refusal, Rows, Word};
    use text::{Form, Tokenizer};

    struct Fixed {
        facts: Facts,
        words: Vec<Word>,
        eos: Word,
    }
    impl Engine for Fixed {
        fn facts(&self) -> &Facts { &self.facts }
        fn health(&self) -> Health { Health::Well }
        fn ask(&self, _q: Question) -> Result<Answer, Refusal> {
            let (tx, news) = mpsc::channel();
            let _ = tx.send(News::Read { known: Rows(0) });
            let _ = tx.send(News::Words(self.words.clone()));
            let _ = tx.send(News::End(End::Word(self.eos)));
            Ok(Answer { news, listening: Listening::new(|| {}) })
        }
    }

    let ask_muse = |raw: &str, path: &str, body: &str| -> String {
        let tok = Tokenizer::from_bytes(include_bytes!("../../text/tests/data/muse.json")).unwrap();
        let eos = tok.added_word("<|eot|>").unwrap();
        let form = Arc::new(text::form("muse", tok).unwrap());
        let words = form.plain(raw);
        let engine = Arc::new(Fixed {
            facts: Facts { name: "muse".into(), longest: Pos(8192), words: form.tokenizer().unwrap().vocab_size() as u32 },
            words,
            eos,
        });
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let (server, _) = listener.accept().unwrap();
        let door = Door::new(vec![web::Model::new(engine, form)]).unwrap();
        let connection = thread::spawn(move || door.serve_connection(server));
        write!(client, "POST {path} HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        // The log says what happened once, and not that the client could not be told.
        if let Err(why) = connection.join().unwrap() {
            assert!(!why.to_string().contains("could not be told"), "{why}");
        }
        reply
    };

    let broken = r#" to=count<|message|><atem:function_calls><atem:invoke name="count"><atem:parameter name="q">open<|eot|>"#;
    let raw_call = r#"<atem:invoke name="count"><atem:parameter name="q">open"#;
    let openai_tools = r#""tools":[{"type":"function","function":{"name":"count","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]"#;
    let msg_tools = r#""tools":[{"name":"count","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}]"#;

    // Whole answer (OpenAI): 200 without that call, raw text in its place, finish_reason "stop".
    let reply = ask_muse(
        broken,
        "/v1/chat/completions",
        &format!(r#"{{"messages":[{{"role":"user","content":"go"}}],{openai_tools}}}"#),
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    let body = json::parse(reply.split_once("\r\n\r\n").unwrap().1.as_bytes()).unwrap();
    let choice = body.at("").field("choices").unwrap().list().unwrap()[0].clone();
    assert_eq!(choice.field("finish_reason").unwrap().text().unwrap(), "stop", "{reply}");
    let msg = choice.field("message").unwrap();
    assert!(msg.may("tool_calls").unwrap().is_none(), "{reply}");
    assert_eq!(msg.field("content").unwrap().text().unwrap(), raw_call, "{reply}");

    // Whole answer (Anthropic Messages): 200 without that call, raw text in its place, stop_reason "end_turn".
    let reply = ask_muse(
        broken,
        "/v1/messages",
        &format!(r#"{{"messages":[{{"role":"user","content":"go"}}],"max_tokens":64,{msg_tools}}}"#),
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    let body = json::parse(reply.split_once("\r\n\r\n").unwrap().1.as_bytes()).unwrap();
    assert_eq!(body.at("").field("stop_reason").unwrap().text().unwrap(), "end_turn", "{reply}");
    let content = body.at("").field("content").unwrap().list().unwrap();
    assert_eq!(content.len(), 1, "{reply}");
    assert_eq!(content[0].field("type").unwrap().text().unwrap(), "text", "{reply}");
    assert_eq!(content[0].field("text").unwrap().text().unwrap(), raw_call, "{reply}");

    // Whole answer with required tool_choice and no whole call: fails as today without a call.
    let reply = ask_muse(
        broken,
        "/v1/chat/completions",
        &format!(r#"{{"messages":[{{"role":"user","content":"go"}}],"tool_choice":"required",{openai_tools}}}"#),
    );
    assert!(reply.starts_with("HTTP/1.1 500 "), "{reply}");

    // Whole answer with one whole call followed by a broken call: keeps the whole call and raw text, finish_reason "tool_calls".
    let mixed = r#" to=count<|message|><atem:function_calls><atem:invoke name="count"><atem:parameter name="q">ok</atem:parameter></atem:invoke><atem:invoke name="count"><atem:parameter name="q">cut<|eot|>"#;
    let reply = ask_muse(
        mixed,
        "/v1/chat/completions",
        &format!(r#"{{"messages":[{{"role":"user","content":"go"}}],{openai_tools}}}"#),
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    let body = json::parse(reply.split_once("\r\n\r\n").unwrap().1.as_bytes()).unwrap();
    let choice = body.at("").field("choices").unwrap().list().unwrap()[0].clone();
    assert_eq!(choice.field("finish_reason").unwrap().text().unwrap(), "tool_calls", "{reply}");
    let msg = choice.field("message").unwrap();
    assert_eq!(msg.field("tool_calls").unwrap().list().unwrap().len(), 1, "{reply}");
    assert_eq!(msg.field("content").unwrap().text().unwrap(), r#"<atem:invoke name="count"><atem:parameter name="q">cut"#, "{reply}");

    // Stream (OpenAI): ends with error carrying the exact message, no finish_reason, no [DONE].
    let expected_err = "the model broke off its call to count; nothing of it may be run";
    let reply = ask_muse(
        broken,
        "/v1/chat/completions",
        &format!(r#"{{"messages":[{{"role":"user","content":"go"}}],"stream":true,{openai_tools}}}"#),
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    assert!(reply.contains(expected_err), "{reply}");
    assert!(reply.contains(r#""type":"server_error""#), "{reply}");
    assert!(!reply.contains("[DONE]"), "{reply}");
    assert!(!reply.contains(r#""finish_reason":"stop""#) && !reply.contains(r#""finish_reason":"tool_calls""#), "{reply}");
    assert!(reply.ends_with("0\r\n\r\n"), "{reply}");

    // Stream (Anthropic Messages): ends with error carrying the exact message, no content_block_stop for that call, no stop_reason, no message_stop.
    let reply = ask_muse(
        broken,
        "/v1/messages",
        &format!(r#"{{"messages":[{{"role":"user","content":"go"}}],"max_tokens":64,"stream":true,{msg_tools}}}"#),
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    assert!(reply.contains("event: error\n"), "{reply}");
    assert!(reply.contains(expected_err), "{reply}");
    assert!(reply.contains(r#""type":"api_error""#), "{reply}");
    assert!(!reply.contains("event: content_block_stop"), "{reply}");
    assert!(!reply.contains("event: message_delta"), "{reply}");
    assert!(!reply.contains("event: message_stop"), "{reply}");
    assert!(reply.ends_with("0\r\n\r\n"), "{reply}");
}
