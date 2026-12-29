// SPDX-License-Identifier: Apache-2.0
//! Fixed HTTP/1.1 and JSON conformance cases over a private loopback connection.
#[path = "../examples/scripted/model.rs"]
mod model;

use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::time::Duration;

fn request(data: &[u8]) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let (server, _) = listener.accept().unwrap();
    let door = web::Door::new(vec![model::script("first")]).unwrap();
    let worker = std::thread::spawn(move || door.serve_connection(server));
    client.write_all(data).unwrap();
    client.shutdown(Shutdown::Write).unwrap();
    let mut reply = String::new();
    client.read_to_string(&mut reply).unwrap();
    worker.join().unwrap().unwrap();
    reply
}

#[test]
fn complete_invalid_documents_preserve_the_following_request() {
    let nested = format!("{}0{}", "[".repeat(100_000), "]".repeat(100_000));
    for body in [
        nested.as_bytes(), b"{\"prompt\":\"\xff\"}", b"{\"prompt\":\"\0\"}",
        br#"{"prompt":"\uD800"}"#, br#"{"prompt":"x","temperature":1e999}"#,
        br#"{"prompt":"x","n":2}"#,
    ] {
        let mut data = format!("POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
        data.extend_from_slice(body);
        data.extend_from_slice(b"GET /health HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n");
        let reply = request(&data);
        assert!(reply.starts_with("HTTP/1.1 400 ") && reply.contains("HTTP/1.1 200 OK") && reply.ends_with(r#"{"status":"ok"}"#), "{reply}");
    }
}

#[test]
fn framing_errors_close() {
    for (head, code) in [
        ("GET /health HTTP/1.0\r\n\r\n", 505),
        ("OTHER /health HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\r\n", 405),
        ("POST /tokenize HTTP/1.1\r\nHost: local\r\nContent-Length: 100000000\r\nExpect: 100-continue\r\n\r\n", 413),
        ("POST /tokenize HTTP/1.1\r\nHost: local\r\nContent-Length: 5\r\n\r\n{}", 400),
        ("POST /tokenize HTTP/1.1\r\nHost: local\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{}", 400),
        ("POST /tokenize HTTP/1.1\r\nHost: local\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n", 400),
        (&format!("GET /health HTTP/1.1\r\nHost: local\r\nX: {}", "a".repeat(65536)), 431),
    ] {
        let reply = request(head.as_bytes());
        assert!(reply.starts_with(&format!("HTTP/1.1 {code} ")) && reply.contains("Connection: close"), "{reply}");
    }
}
