// SPDX-License-Identifier: Apache-2.0
//! What the made half stands on: places as plain numbers, sizes, and how a door is asked.
#![allow(dead_code)] // which of the small functions the made files use depends on the doors

pub(crate) use card::{Done, Library, Orders};
pub(crate) use std::path::Path;

use card::{Fault, Place};
use std::ffi::{CStr, c_char, c_void};

pub(crate) type Handle = *mut c_void;
pub(crate) type Why = unsafe extern "C" fn() -> *const c_char;

/// What a door does with a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    In,
    Out,
    InOut,
    /// Its content means nothing before and after.
    Work,
}

/// Whose memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum On {
    /// This card's one block.
    Here,
    /// Pinned memory of the host.
    Host,
    /// The block of another card of the same model, as this one sees it.
    Peer(u8),
}

/// Some bytes, by where they lie in their block. No address: a plan made of these is plain data and can be checked without a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Spot {
    pub on: On,
    pub at: u64,
    pub bytes: u64,
}

impl Spot {
    /// `bytes` of it, `after` bytes from its start. Outside of it is a mistake in the plan itself.
    pub fn part(self, after: u64, bytes: u64) -> Spot {
        assert!(after.checked_add(bytes).is_some_and(|end| end <= self.bytes), "{bytes} bytes after {after} do not lie in {self:?}");
        Spot { at: self.at + after, bytes, ..self }
    }
    /// From `after` on to its end.
    pub fn from(self, after: u64) -> Spot {
        self.part(after, self.bytes.checked_sub(after).expect("a place beyond the end"))
    }
    pub fn end(self) -> u64 {
        self.at + self.bytes
    }
    pub fn meets(self, other: Spot) -> bool {
        self.on == other.on && self.at < other.end() && other.at < self.end()
    }
    pub(crate) fn first(self, bytes: Option<u64>) -> Spot {
        Spot { bytes: bytes.unwrap_or(self.bytes).min(self.bytes), ..self }
    }
    pub(crate) fn takes(self, name: &str, wanted: Option<u64>, aligned: u64) -> Result<(), String> {
        let wanted = wanted.ok_or_else(|| format!("the numbers give `{name}` no size"))?;
        if self.bytes < wanted {
            return Err(format!("`{name}` has {} bytes, {wanted} are needed", self.bytes));
        }
        // blocks begin at whole pages, so what holds for the place in the block holds for the address
        if self.at.is_multiple_of(aligned) { Ok(()) } else { Err(format!("`{name}` lies at {:#x}, a multiple of {aligned} is wanted", self.at)) }
    }
}

/// The blocks behind the spots, on one card.
pub struct Ground<'id> {
    pub here: Place<'id>,
    pub host: Place<'id>,
    /// By the number of the card; this card's own entry is `here` again.
    pub peers: Vec<Place<'id>>,
}

impl<'id> Ground<'id> {
    pub fn place(&self, spot: Spot) -> Done<Place<'id>> {
        let block = match spot.on {
            On::Here => Some(self.here),
            On::Host => Some(self.host),
            On::Peer(card) => self.peers.get(card as usize).copied(),
        };
        block.and_then(|block| block.part(spot.at, spot.bytes)).ok_or_else(|| Fault::refused(format!("{spot:?} lies in no block of this card")))
    }
    pub(crate) fn address(&self, spot: Spot) -> Done<u64> {
        Ok(self.place(spot)?.address())
    }
}

/// A whole number of any of our types; one below zero makes no size.
pub(crate) fn whole(n: impl TryInto<u64>) -> Option<u64> {
    n.try_into().ok()
}
pub(crate) fn plus(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    a?.checked_add(b?)
}
pub(crate) fn less(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    a?.checked_sub(b?)
}
pub(crate) fn times(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    a?.checked_mul(b?)
}
/// Whole, without a rest: a size that does not come out even is a mistake.
pub(crate) fn over(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    let (a, b) = (a?, b?);
    (b > 0 && a % b == 0).then(|| a / b)
}
pub(crate) fn up(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    a?.checked_next_multiple_of(b?)
}
pub(crate) fn max(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    Some(a?.max(b?))
}
pub(crate) fn min(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    Some(a?.min(b?))
}
pub(crate) fn bytes(bits: u64, size: &[Option<u64>]) -> Option<u64> {
    let elements = size.iter().try_fold(1u64, |all, n| all.checked_mul((*n)?))?;
    elements.checked_mul(bits)?.checked_next_multiple_of(8).map(|bits| bits / 8)
}

pub(crate) fn range<T: PartialOrd + std::fmt::Debug>(name: &str, values: &[T], wanted: std::ops::RangeInclusive<T>) -> Result<(), String> {
    values.iter().try_for_each(|value| if wanted.contains(value) { Ok(()) } else { Err(format!("`{name}` is {value:?}, {wanted:?} is wanted")) })
}

pub(crate) fn refused(door: &str, what: String) -> Fault {
    Fault::refused(format!("{door}: {what}"))
}

pub(crate) fn file(folder: &Path, kind: &str) -> Done<String> {
    let path = folder.join(format!("libhoneypot_{kind}.so"));
    path.to_str().map(Into::into).ok_or_else(|| Fault::refused(format!("{}: not a name in UTF-8", path.display())))
}

pub(crate) fn fits(kind: &str, has: u64, wanted: u64) -> Done {
    if has == wanted { Ok(()) } else { Err(Fault::refused(format!("the library of the kind {kind} was built for other doors ({has:#018x}, this engine has {wanted:#018x})"))) }
}

pub(crate) fn answer(door: &str, code: i32, why: Why) -> Done {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: null, or a text that lives until this thread's next call into the library.
    let text = unsafe {
        let text = why();
        if text.is_null() { "no reason given".into() } else { CStr::from_ptr(text).to_string_lossy().into_owned() }
    };
    Err(Fault::refused(format!("{door} says {code}: {text}")))
}
