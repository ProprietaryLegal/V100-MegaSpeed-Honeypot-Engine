// SPDX-License-Identifier: Apache-2.0
//! JSON as RFC 8259 has it: strict, the order of an object kept, numbers kept as they were written.
//!
//! What comes from outside is read once, at the edge, through [`At`]: it knows the way to every value, so that a refusal can say
//! `messages[2].content: text is wanted, not a number`.
//!
//! ```
//! let value = json::parse(br#"{"model": "muse", "messages": [{"role": "user"}], "top_p": 0.95}"#).unwrap();
//! let request = value.at("");
//! assert_eq!(request.field("model").unwrap().text().unwrap(), "muse");
//! assert_eq!(request.may("top_p").unwrap().unwrap().real().unwrap(), 0.95);
//! assert!(request.may("stream").unwrap().is_none());
//! let wrong = request.field("messages").unwrap().list().unwrap()[0].field("content").unwrap_err();
//! assert_eq!(wrong.to_string(), "messages[0].content is missing");
//! assert_eq!(value.to_string(), r#"{"model":"muse","messages":[{"role":"user"}],"top_p":0.95}"#);
//! ```

mod read;
mod write;

pub use read::{Broken, parse};
pub use write::{write_list, write_text};

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(Number),
    Text(String),
    List(Vec<Value>),
    Object(Object),
}

/// A number, as it was written. A short one lies in the value itself: the words of a long conversation are a quarter of a million numbers, and to look for a place in memory for
/// each of them took four times as long as to write them all down.
#[derive(Clone)]
pub struct Number(Digits);

#[derive(Clone)]
enum Digits {
    Short { length: u8, text: [u8; Number::SHORT] },
    Long(Box<str>),
}

/// Names and values in the order they came. No name twice.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Object(pub(crate) Vec<(String, Value)>);

impl fmt::Debug for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Number({})", self.as_written())
    }
}

impl PartialEq for Number {
    fn eq(&self, other: &Self) -> bool {
        self.as_written() == other.as_written()
    }
}

impl Eq for Number {}

impl Number {
    /// Any whole number of 64 bits is this short, and most others are.
    const SHORT: usize = 22;

    pub(crate) fn new(text: &str) -> Self {
        let mut short = [0; Self::SHORT];
        let Some(room) = short.get_mut(..text.len()) else { return Self(Digits::Long(text.into())) };
        room.copy_from_slice(text.as_bytes());
        Self(Digits::Short { length: text.len() as u8, text: short })
    }
    fn whole(below_zero: bool, size: u64) -> Self {
        let mut room = [0; 20];
        let digits = write::digits(size, &mut room);
        let first = usize::from(below_zero);
        let mut text = [0; Self::SHORT];
        text[0] = b'-';
        text[first..first + digits.len()].copy_from_slice(digits);
        Self(Digits::Short { length: (first + digits.len()) as u8, text })
    }
    pub fn as_written(&self) -> &str {
        match &self.0 {
            Digits::Short { length, text } => std::str::from_utf8(&text[..usize::from(*length)]).expect("digits and signs"),
            Digits::Long(text) => text,
        }
    }
    /// Written without a point and without an exponent.
    pub fn is_whole(&self) -> bool {
        !self.as_written().contains(['.', 'e', 'E'])
    }
    pub fn real(&self) -> f64 {
        self.as_written().parse().expect("the reader lets only numbers through")
    }

    // Moving the decimal point must not round a fraction into a valid token number.
    fn integer(&self) -> Option<i64> {
        let text = self.as_written();
        if self.is_whole() {
            return text.parse().ok();
        }
        let (base, exp) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
        let places = base.split_once('.').map_or(0, |(_, tail)| tail.len());
        let digits = base.trim_start_matches('-').replace('.', "");
        let trimmed = digits.trim_end_matches('0');
        if trimmed.is_empty() {
            return Some(0);
        }
        let zeros = i64::try_from(digits.len() - trimmed.len()).ok()?;
        let scale = exp.parse::<i64>().ok()?.checked_add(zeros)?.checked_sub(i64::try_from(places).ok()?)?;
        let sign: i64 = if base.starts_with('-') { -1 } else { 1 };
        let value = trimmed.bytes().try_fold(0_i64, |n, digit| n.checked_mul(10)?.checked_add(sign * i64::from(digit - b'0')))?;
        value.checked_mul(10_i64.checked_pow(scale.try_into().ok()?)?)
    }
}

impl Object {
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.0.iter().find(|(n, _)| n == name).map(|(_, value)| value)
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &Value)> {
        self.0.iter().map(|(name, value)| (name.as_str(), value))
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Adds a name at the end, or gives a name that is there another value.
    pub fn set(&mut self, name: impl Into<String>, value: impl Into<Value>) {
        let (name, value) = (name.into(), value.into());
        match self.0.iter_mut().find(|(n, _)| *n == name) {
            Some((_, old)) => *old = value,
            None => self.0.push((name, value)),
        }
    }
}

/// `object! { "id" => id, "choices" => vec![...] }`; a value that is `None` leaves its name out.
#[macro_export]
macro_rules! object {
    ($($name:expr => $value:expr),* $(,)?) => {{
        #[allow(unused_mut)]
        let mut object = $crate::Object::default();
        $(if let Some(value) = $crate::Maybe::maybe($value) { object.set($name, value); })*
        $crate::Value::Object(object)
    }};
}

/// What `object!` takes: a value, or perhaps none.
pub trait Maybe {
    fn maybe(self) -> Option<Value>;
}
impl<T: Into<Value>> Maybe for T {
    fn maybe(self) -> Option<Value> {
        Some(self.into())
    }
}
/// For `object!`: the name stands only if there is a value.
pub struct Perhaps<T>(pub Option<T>);
impl<T: Into<Value>> Maybe for Perhaps<T> {
    fn maybe(self) -> Option<Value> {
        self.0.map(Into::into)
    }
}

impl From<bool> for Value {
    fn from(value: bool) -> Self {
        Value::Bool(value)
    }
}
impl From<&str> for Value {
    fn from(value: &str) -> Self {
        Value::Text(value.into())
    }
}
impl From<String> for Value {
    fn from(value: String) -> Self {
        Value::Text(value)
    }
}
impl From<Object> for Value {
    fn from(value: Object) -> Self {
        Value::Object(value)
    }
}
impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(value: Vec<T>) -> Self {
        Value::List(value.into_iter().map(Into::into).collect())
    }
}
impl From<u64> for Value {
    fn from(value: u64) -> Self {
        Value::Number(Number::whole(false, value))
    }
}
impl From<i64> for Value {
    fn from(value: i64) -> Self {
        Value::Number(Number::whole(value < 0, value.unsigned_abs()))
    }
}
macro_rules! whole {
    ($($kind:ty => $wide:ty),*) => {$(impl From<$kind> for Value {
        fn from(value: $kind) -> Self {
            Value::from(value as $wide)
        }
    })*};
}
whole!(u8 => u64, u16 => u64, u32 => u64, usize => u64, i32 => i64);
impl From<f64> for Value {
    /// JSON has no word for what is not a number, nor for the endless.
    fn from(value: f64) -> Self {
        assert!(value.is_finite(), "{value} cannot be written as JSON");
        Value::Number(Number::new(&format!("{value:?}")))
    }
}

impl Value {
    /// This value with a name for the way to it: `""` for the whole of a request.
    pub fn at(&self, way: impl Into<String>) -> At<'_> {
        At { value: self, way: way.into() }
    }
    fn kind(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::Bool(_) => "true or false",
            Value::Number(_) => "a number",
            Value::Text(_) => "text",
            Value::List(_) => "a list",
            Value::Object(_) => "an object",
        }
    }
}

/// A value and the way to it.
#[derive(Clone, Debug)]
pub struct At<'a> {
    pub value: &'a Value,
    pub way: String,
}

/// What came is not what was wanted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wrong {
    /// The way to the value: what the sender has to look at.
    pub way: String,
    pub what: String,
}

impl fmt::Display for Wrong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let way = if self.way.is_empty() { "the whole" } else { &self.way };
        write!(f, "{way} {}", self.what)
    }
}
impl std::error::Error for Wrong {}

impl<'a> At<'a> {
    pub fn wrong(&self, what: impl Into<String>) -> Wrong {
        Wrong { way: self.way.clone(), what: what.into() }
    }
    fn not(&self, wanted: &str) -> Wrong {
        self.wrong(format!("is {}, {wanted} is wanted", self.value.kind()))
    }
    fn way_to(&self, name: &str) -> String {
        if self.way.is_empty() { name.into() } else { format!("{}.{name}", self.way) }
    }

    pub fn object(&self) -> Result<&'a Object, Wrong> {
        if let Value::Object(object) = self.value { Ok(object) } else { Err(self.not("an object")) }
    }
    /// A field that must be there.
    pub fn field(&self, name: &str) -> Result<At<'a>, Wrong> {
        let value = self.object()?.get(name).ok_or_else(|| Wrong { way: self.way_to(name), what: "is missing".into() })?;
        Ok(At { value, way: self.way_to(name) })
    }
    /// A field that may be missing; `null` counts as missing.
    pub fn may(&self, name: &str) -> Result<Option<At<'a>>, Wrong> {
        Ok(self.object()?.get(name).filter(|value| **value != Value::Null).map(|value| At { value, way: self.way_to(name) }))
    }
    pub fn list(&self) -> Result<Vec<At<'a>>, Wrong> {
        let Value::List(list) = self.value else { return Err(self.not("a list")) };
        Ok(list.iter().enumerate().map(|(k, value)| At { value, way: format!("{}[{k}]", self.way) }).collect())
    }
    pub fn text(&self) -> Result<&'a str, Wrong> {
        if let Value::Text(text) = self.value { Ok(text) } else { Err(self.not("text")) }
    }
    pub fn yes(&self) -> Result<bool, Wrong> {
        if let Value::Bool(yes) = self.value { Ok(*yes) } else { Err(self.not("true or false")) }
    }
    pub fn real(&self) -> Result<f64, Wrong> {
        let Value::Number(number) = self.value else { return Err(self.not("a number")) };
        let value = number.real();
        if !value.is_finite() || (value == 0.0 && number.integer() != Some(0)) {
            return Err(self.wrong("is outside the representable range"));
        }
        Ok(value)
    }
    /// A whole number that fits the type it is wanted in. `8.0` counts as whole: some clients write numbers that way.
    pub fn whole<T: TryFrom<i64>>(&self) -> Result<T, Wrong> {
        let Value::Number(number) = self.value else { return Err(self.not("a whole number")) };
        number.integer().and_then(|n| T::try_from(n).ok()).ok_or_else(|| self.wrong(format!("is {}, a whole number in range is wanted", number.as_written())))
    }
}
