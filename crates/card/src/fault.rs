// SPDX-License-Identifier: Apache-2.0
//! What went wrong: on which card, where, in which call. One type for the whole engine, and nobody carries on after one.

use std::cell::Cell;
use std::fmt;
use std::time::Duration;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    /// The card whose thread met it; none before a card was opened.
    pub card: Option<u32>,
    /// What was being done, from the outside in.
    pub place: Vec<String>,
    pub what: What,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum What {
    /// The driver refused a call, or tells with this call what an earlier launch did.
    Driver { call: &'static str, code: i32, name: String },
    /// A wanted address cannot be had.
    Taken { wanted: u64, bytes: u64, by: String },
    /// Work that had to end by now has not.
    Late { after: Duration },
    /// A wait was broken off from outside (`Machine::start`): what went wrong is known there.
    Stopped,
    /// A library, or an entry of it, cannot be opened.
    Library { name: String, reason: String },
    /// Refused here, before a card was asked.
    Refused(String),
}

pub type Done<T = ()> = Result<T, Fault>;

thread_local! {
    /// The card this thread drives. A card is one thread, so a fault knows its card without being told.
    pub(crate) static HERE: Cell<Option<u32>> = const { Cell::new(None) };
}

impl Fault {
    pub fn new(what: What) -> Self {
        Self { card: HERE.get(), place: vec![], what }
    }
    pub fn refused(why: impl Into<String>) -> Self {
        Self::new(What::Refused(why.into()))
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(card) = self.card {
            write!(f, "card {card}: ")?;
        }
        for place in &self.place {
            write!(f, "{place}: ")?;
        }
        match &self.what {
            What::Driver { call, code, name } => write!(f, "{call} says {name} ({code})"),
            What::Taken { wanted, bytes, by } => write!(f, "address {wanted:#x} ({bytes} bytes) cannot be had: {by}"),
            What::Late { after } => write!(f, "not done after {after:?}"),
            What::Stopped => f.write_str("stopped from outside"),
            What::Library { name, reason } => write!(f, "{name}: {reason}"),
            What::Refused(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for Fault {}
/// To pass through what reads and writes files; `std::io::Error::downcast` gives it back.
impl From<Fault> for std::io::Error {
    fn from(fault: Fault) -> Self {
        std::io::Error::other(fault)
    }
}

/// Adds where it happened, on the way out.
pub trait At {
    fn at(self, place: impl FnOnce() -> String) -> Self;
}
impl<T> At for Done<T> {
    fn at(self, place: impl FnOnce() -> String) -> Self {
        self.map_err(|mut fault| {
            fault.place.insert(0, place());
            fault
        })
    }
}
