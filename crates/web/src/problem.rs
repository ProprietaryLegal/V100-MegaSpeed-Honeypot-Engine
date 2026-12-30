// SPDX-License-Identifier: Apache-2.0
use json::{Value, Wrong, object};
use std::io;
use talk::Refusal;

pub(crate) type Result<T> = std::result::Result<T, Problem>;

#[derive(Debug)]
pub(crate) struct Problem {
    pub status: u16,
    message: String,
    param: Option<String>,
    code: Option<&'static str>,
}

impl Problem {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        Self { status, message: message.into(), param: None, code: None }
    }

    pub fn bad(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }

    pub fn model(name: &str) -> Self {
        Self { status: 404, message: format!("model {name:?} is not served here"), param: Some("model".into()), code: Some("model_not_found") }
    }

    pub fn body(self, messages: bool) -> Value {
        if messages {
            let kind = match self.status {
                401 => "authentication_error",
                404 => "not_found_error",
                413 => "request_too_large",
                429 => "rate_limit_error",
                529 => "overloaded_error",
                500.. => "api_error",
                _ => "invalid_request_error",
            };
            object! { "type" => "error", "error" => object! { "type" => kind, "message" => self.message } }
        } else {
            let kind = match self.status {
                401 => "authentication_error",
                429 => "rate_limit_error",
                500.. => "server_error",
                _ => "invalid_request_error",
            };
            object! { "error" => object! {
                "type" => kind, "message" => self.message,
                "param" => self.param.map_or(Value::Null, Value::from), "code" => self.code.map_or(Value::Null, Value::from)
            }}
        }
    }
}

impl From<Wrong> for Problem {
    fn from(wrong: Wrong) -> Self {
        Self { status: 400, message: wrong.to_string(), param: Some(wrong.way), code: None }
    }
}

impl From<text::Unreadable> for Problem {
    fn from(why: text::Unreadable) -> Self {
        Self::from(Wrong { way: why.way, what: why.what })
    }
}

impl Problem {
    pub fn refusal(why: Refusal, messages: bool) -> Self {
        match why {
            Refusal::Full { .. } if messages => Self::new(529, why.to_string()),
            Refusal::Full { .. } => Self::new(429, why.to_string()),
            Refusal::Ending => Self::new(503, why.to_string()),
            Refusal::TooLong { .. } => Self { code: Some("context_length_exceeded"), ..Self::bad(why.to_string()) },
            _ => Self::bad(why.to_string()),
        }
    }
}

impl From<io::Error> for Problem {
    fn from(why: io::Error) -> Self {
        match why.kind() {
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => Self::new(408, "the request took too long to arrive"),
            _ => Self::bad(format!("cannot read the request: {why}")),
        }
    }
}
