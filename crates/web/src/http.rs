// SPDX-License-Identifier: Apache-2.0
//! One buffered reader owns the connection, including bytes of the next request.
use crate::Limits;
use crate::problem::{Problem, Result};
use json::Value;
use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

// Until a worker takes the socket the listener owes it a refusal, including
// when the OS cannot create a thread. Never wait here for a request or a reader.
pub(super) struct Pending(pub Option<TcpStream>, pub super::ServingTag);

impl Drop for Pending {
    fn drop(&mut self) {
        let Some(socket) = self.0.take() else { return };
        let refuse = || -> io::Result<()> {
            socket.set_nonblocking(true)?;
            let body = r#"{"type":"error","error":{"type":"overloaded_error","message":"no HTTP connection available"}}"#;
            let reply = format!("HTTP/1.1 503 Service Unavailable\r\n{}Retry-After: 1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", self.1.0, body.len());
            (&socket).write_all(reply.as_bytes())?;
            socket.shutdown(std::net::Shutdown::Write)
        };
        if let Err(why) = refuse() {
            eprintln!("web: cannot send busy reply: {why}");
        }
    }
}

pub(crate) struct Request {
    pub path: String,
    pub method: String,
    pub body: Vec<u8>,
}

pub(crate) struct Wire {
    tag: super::ServingTag,
    input: BufReader<Input>,
    limits: Limits,
    pub messages: bool,
    pub close: bool,
    reply: Reply,
}

enum Reply {
    Waiting,
    Events { next_ping: Instant },
    // A partial write can end anywhere, even inside a chunk length.
    Writing,
}

struct Input {
    socket: TcpStream,
    ahead: VecDeque<u8>,
}

impl Read for Input {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.ahead.is_empty() { self.socket.read(dst) } else { self.ahead.read(dst) }
    }
}

impl Input {
    // FIN can be hidden behind a pipelined request. Save those bytes in order
    // behind the bytes already in BufReader, up to one request's byte budget.
    fn read_ahead(&mut self, budget: usize) -> io::Result<()> {
        let mut block = [0; 8192];
        loop {
            match self.socket.read(&mut block) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "client left")),
                Ok(n) => {
                    if n > budget.saturating_sub(self.ahead.len()) {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "HTTP pipeline exceeds the request byte limit"));
                    }
                    self.ahead.extend(&block[..n]);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(()),
                Err(e) => return Err(e),
            }
        }
    }
}

enum Body {
    Unspecified,
    Bytes(usize),
    Chunks,
}

fn token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_\x60|~".contains(&b))
}

fn field(line: &str) -> Result<(&str, &str)> {
    let (key, value) = line.split_once(':').ok_or_else(|| Problem::bad("missing ':' in HTTP header"))?;
    if !token(key) || value.bytes().any(|b| b.is_ascii_control() && b != b'\t') {
        return Err(Problem::bad("invalid header name or value"));
    }
    Ok((key, value.trim_matches([' ', '\t'])))
}

fn too_big() -> Problem {
    Problem::new(413, "the request body exceeds the byte limit")
}

fn chunk_length(line: &str) -> Result<usize> {
    let length = line.split_once(';').map_or(line, |(size, _)| size.trim_end_matches([' ', '\t']));
    if length.is_empty() || !length.bytes().all(|b| b.is_ascii_hexdigit()) || line.bytes().any(|b| b.is_ascii_control() && b != b'\t') {
        return Err(Problem::bad("invalid HTTP chunk size"));
    }
    usize::from_str_radix(length, 16).map_err(|_| too_big())
}

impl Wire {
    pub fn new(socket: TcpStream, limits: Limits, tag: super::ServingTag) -> io::Result<Self> {
        socket.set_nodelay(true)?;
        socket.set_write_timeout(Some(Duration::from_millis(750)))?;
        let input = BufReader::new(Input { socket, ahead: VecDeque::new() });
        Ok(Self { input, tag, limits, messages: false, close: false, reply: Reply::Waiting })
    }

    fn available(&mut self, deadline: Instant) -> Result<&[u8]> {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(Problem::new(408, "the request took too long to arrive"));
        }
        if self.input.buffer().is_empty() {
            self.input.get_ref().socket.set_read_timeout(Some(left))?;
        }
        Ok(self.input.fill_buf()?)
    }

    /// Between two requests a client may go in whatever way it likes, and one that is silent for the time of a request is taken to have gone.
    fn asks_again(&mut self) -> Result<bool> {
        self.input.get_ref().socket.set_read_timeout(Some(self.limits.request_time))?;
        match self.input.fill_buf() {
            Ok(bytes) => Ok(!bytes.is_empty()),
            Err(why) if matches!(why.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock | io::ErrorKind::ConnectionReset) => Ok(false),
            Err(why) => Err(why.into()),
        }
    }

    fn line(&mut self, deadline: Instant, remaining: &mut usize) -> Result<String> {
        let mut data = Vec::new();
        loop {
            let bytes = self.available(deadline)?;
            if bytes.is_empty() {
                return Err(Problem::bad("HTTP line ended early"));
            }
            let end = bytes.iter().position(|&b| b == b'\n');
            let n = end.map_or(bytes.len(), |k| k + 1);
            *remaining = remaining.checked_sub(n).ok_or_else(|| Problem::new(431, "HTTP header exceeds the byte limit"))?;
            data.extend_from_slice(&bytes[..n]);
            self.input.consume(n);
            if end.is_some() {
                if !data.ends_with(b"\r\n") {
                    return Err(Problem::bad("HTTP lines must end with CRLF"));
                }
                data.truncate(data.len() - 2);
                return String::from_utf8(data).map_err(|_| Problem::bad("invalid text in HTTP header"));
            }
        }
    }

    fn bytes(&mut self, deadline: Instant, into: &mut Vec<u8>, mut count: usize) -> Result<()> {
        if count > self.limits.body_bytes - into.len() {
            return Err(too_big());
        }
        while count > 0 {
            let bytes = self.available(deadline)?;
            if bytes.is_empty() {
                return Err(Problem::bad("the request body ended early"));
            }
            let n = count.min(bytes.len());
            into.extend_from_slice(&bytes[..n]);
            self.input.consume(n);
            count -= n;
        }
        Ok(())
    }

    fn chunks(&mut self, deadline: Instant, into: &mut Vec<u8>, mut trailers: usize) -> Result<()> {
        loop {
            let mut left = self.limits.head_bytes;
            let n = chunk_length(&self.line(deadline, &mut left)?)?;
            if n == 0 {
                break;
            }
            self.bytes(deadline, into, n)?;
            if !self.line(deadline, &mut left)?.is_empty() {
                return Err(Problem::bad("expected CRLF after HTTP chunk"));
            }
        }
        loop {
            let line = self.line(deadline, &mut trailers)?;
            if line.is_empty() {
                return Ok(());
            }
            let (name, _) = field(&line)?;
            if matches!(name.to_ascii_lowercase().as_str(), "content-length" | "transfer-encoding" | "host" | "connection" | "expect") {
                return Err(Problem::bad(format!("{name} cannot appear in a trailer")));
            }
        }
    }

    pub fn request(&mut self, key: Option<&crate::ApiKey>) -> Result<Option<Request>> {
        self.reply = Reply::Waiting;
        self.messages = false;
        let deadline = Instant::now() + self.limits.request_time;
        if !self.asks_again()? {
            return Ok(None);
        }
        let mut left = self.limits.head_bytes;
        let line = self.line(deadline, &mut left)?;
        let mut parts = line.split(' ');
        let [Some(method), Some(target), Some(version), None] = [parts.next(), parts.next(), parts.next(), parts.next()] else {
            return Err(Problem::bad("expected METHOD /path HTTP/1.1"));
        };
        if !token(method) || !target.starts_with('/') || !target.bytes().all(|b| b.is_ascii_graphic() && b != b'#') {
            return Err(Problem::bad("invalid method or request target"));
        }
        let path = target.split('?').next().unwrap();
        self.messages = path == "/v1/messages" || path.starts_with("/v1/messages/");
        if version != "HTTP/1.1" {
            return Err(Problem::new(505, "this server speaks HTTP/1.1"));
        }

        let mut body = Body::Unspecified;
        let mut host = false;
        let mut expect = false;
        let mut authorized = None;
        loop {
            let line = self.line(deadline, &mut left)?;
            if line.is_empty() {
                break;
            }
            let (name, value) = field(&line)?;
            match name.to_ascii_lowercase().as_str() {
                "authorization" | "x-api-key" if key.is_some() => {
                    let value = if name.eq_ignore_ascii_case("authorization") {
                        value.split_once(' ').filter(|(scheme, _)| scheme.eq_ignore_ascii_case("Bearer"))
                            .map_or("", |(_, token)| token.trim_start_matches(' '))
                    } else { value };
                    let valid = key.is_some_and(|k| k.matches(value));
                    authorized = Some(authorized.is_none() && valid);
                }
                "host" => {
                    if host || value.is_empty() || value.contains([',', ' ', '\t']) {
                        return Err(Problem::bad("expected one Host header"));
                    }
                    host = true;
                }
                "connection" => self.close |= value.split(',').any(|v| v.trim().eq_ignore_ascii_case("close")),
                "expect" if value.eq_ignore_ascii_case("100-continue") => expect = true,
                "expect" => return Err(Problem::new(417, "only Expect: 100-continue is supported")),
                "content-length" | "transfer-encoding" if !matches!(body, Body::Unspecified) => {
                    return Err(Problem::bad("ambiguous Content-Length or Transfer-Encoding"));
                }
                "content-length" => {
                    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(Problem::bad("invalid Content-Length"));
                    }
                    let n = value.parse().map_err(|_| too_big())?;
                    if n > self.limits.body_bytes {
                        return Err(too_big());
                    }
                    body = Body::Bytes(n);
                }
                "transfer-encoding" if value.eq_ignore_ascii_case("chunked") => body = Body::Chunks,
                "transfer-encoding" => return Err(Problem::new(501, "only chunked Transfer-Encoding is supported")),
                "content-encoding" if !value.eq_ignore_ascii_case("identity") => return Err(Problem::new(415, "unsupported Content-Encoding")),
                _ => {}
            }
        }
        if !host {
            return Err(Problem::bad("Host header is missing"));
        }
        if path != "/health" && key.is_some() && authorized != Some(true) {
            return Err(Problem::new(401, "a valid API key is required"));
        }
        if expect && !matches!(body, Body::Unspecified | Body::Bytes(0)) {
            self.input.get_mut().socket.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        let mut request = Request { method: method.into(), path: path.into(), body: Vec::new() };
        match body {
            Body::Unspecified => {}
            Body::Bytes(n) => self.bytes(deadline, &mut request.body, n)?,
            Body::Chunks => self.chunks(deadline, &mut request.body, left)?,
        }
        Ok(Some(request))
    }
}

// Whole answers and silent prefills must also detect a departing client.
impl Wire {
    pub fn check_peer(&mut self) -> io::Result<()> {
        let input = self.input.get_mut();
        input.socket.set_nonblocking(true)?;
        let result = input.read_ahead(self.limits.head_bytes.saturating_add(self.limits.body_bytes));
        input.socket.set_nonblocking(false)?;
        result
    }

    fn connection(&self) -> &'static str {
        if self.close { "close" } else { "keep-alive" }
    }

    pub fn error(&mut self, problem: Problem) -> io::Result<()> {
        let extra = match problem.status {
            401 => "WWW-Authenticate: Bearer\r\n",
            429 | 503 | 529 => "Retry-After: 1\r\n",
            _ => "",
        };
        self.response(problem.status, "application/json", extra, &problem.body(self.messages).to_string())
    }

    pub fn json(&mut self, status: u16, value: Value) -> io::Result<()> {
        self.send(status, "application/json", &value.to_string())
    }

    pub fn send(&mut self, status: u16, mime: &str, body: &str) -> io::Result<()> {
        self.response(status, mime, "", body)
    }

    pub fn wrong_method(&mut self, method: &str) -> io::Result<()> {
        let body = Problem::new(405, format!("use {method} for this path")).body(self.messages);
        self.response(405, "application/json", &format!("Allow: {method}\r\n"), &body.to_string())
    }

    fn response(&mut self, status: u16, mime: &str, extra: &str, body: &str) -> io::Result<()> {
        let reason = match status {
            200 => "OK",
            400 => "Bad Request",
            401 => "Unauthorized",
            404 => "Not Found",
            405 => "Method Not Allowed",
            408 => "Request Timeout",
            413 => "Content Too Large",
            415 => "Unsupported Media Type",
            417 => "Expectation Failed",
            429 => "Too Many Requests",
            431 => "Request Header Fields Too Large",
            501 => "Not Implemented",
            503 => "Service Unavailable",
            505 => "HTTP Version Not Supported",
            529 => "Overloaded",
            _ => "Internal Server Error",
        };
        let head =
            format!("HTTP/1.1 {status} {reason}\r\n{}{extra}Content-Type: {mime}\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n", self.tag.0, body.len(), self.connection());
        self.reply = Reply::Writing;
        let out = &mut self.input.get_mut().socket;
        out.write_all(head.as_bytes())?;
        out.write_all(body.as_bytes())
    }

    const PING: Duration = Duration::from_secs(10);

    pub fn stream(&mut self) -> io::Result<()> {
        let head = format!(
            "HTTP/1.1 200 OK\r\n{}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: {}\r\n\r\n",
            self.tag.0, self.connection()
        );
        self.reply = Reply::Writing;
        self.input.get_mut().socket.write_all(head.as_bytes())?;
        self.reply = Reply::Events { next_ping: Instant::now() + Self::PING };
        Ok(())
    }

    // Silence on the wire matters even when the reader is receiving words.
    pub fn keep_alive(&mut self) -> io::Result<()> {
        if matches!(self.reply, Reply::Events { next_ping } if Instant::now() >= next_ping) {
            if self.messages {
                self.event(Some("ping"), r#"{"type":"ping"}"#)?;
            } else {
                self.chunk(": ping\n\n")?;
            }
        }
        Ok(())
    }

    pub fn event(&mut self, name: Option<&str>, data: impl std::fmt::Display) -> io::Result<()> {
        self.chunk(&event(name, data))
    }

    /// The last event of an answer and the end of its stream go out in one piece. Many clients hang up as soon as they have read that event, and then there is nothing left
    /// to be written to them.
    pub fn last(&mut self, name: Option<&str>, data: impl std::fmt::Display) -> io::Result<()> {
        let end = chunk(&event(name, data)) + "0\r\n\r\n";
        self.reply = Reply::Writing;
        self.input.get_mut().socket.write_all(end.as_bytes())
    }

    fn chunk(&mut self, payload: &str) -> io::Result<()> {
        self.reply = Reply::Writing;
        self.input.get_mut().socket.write_all(chunk(payload).as_bytes())?;
        self.reply = Reply::Events { next_ping: Instant::now() + Self::PING };
        Ok(())
    }

    /// Tells the client that nothing more comes, as far as it can still be told. The reason goes back, for the log: the client is told no more than that it was interrupted.
    pub fn interrupted(&mut self, why: io::Error) -> io::Error {
        self.close = true;
        let message = if crate::shutdown::ending() { "server stopping" } else { "generation interrupted" };
        let problem = Problem::new(500, message);
        let told = match self.reply {
            Reply::Writing => return why,
            Reply::Waiting => self.error(problem),
            Reply::Events { .. } => self.last_event(problem),
        };
        match told {
            Ok(()) => why,
            Err(untold) => io::Error::new(why.kind(), format!("{why}, and the client could not be told: {untold}")),
        }
    }

    fn last_event(&mut self, problem: Problem) -> io::Result<()> {
        self.last(self.messages.then_some("error"), problem.body(self.messages))?;
        self.input.get_mut().socket.shutdown(std::net::Shutdown::Write)
    }
}

fn event(name: Option<&str>, data: impl std::fmt::Display) -> String {
    let name = name.map_or_else(String::new, |name| format!("event: {name}\n"));
    format!("{name}data: {data}\n\n")
}

fn chunk(payload: &str) -> String {
    format!("{:x}\r\n{payload}\r\n", payload.len())
}
