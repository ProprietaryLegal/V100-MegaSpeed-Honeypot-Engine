// SPDX-License-Identifier: Apache-2.0
//! The words of long passages, kept from one question to the next. A client sends its whole conversation with every turn; what lies between two control words has the
//! same words each time, so only what is new is split. A passage is found by its bytes, all of them compared, and never by its number alone.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};
use units::Word;

/// A shorter passage is split sooner than it is found.
const SHORT: usize = 64;
/// So many bytes all passages and their words may take. A conversation of 128,000 words has about one million.
const ROOM: usize = 64 << 20;
/// What the lists take for each passage beside its text and words, about.
const EACH: usize = 160;

struct Passage {
    text: Box<str>,
    words: Box<[Word]>,
}

impl Passage {
    fn bytes(&self) -> usize {
        self.text.len() + size_of_val(&*self.words) + EACH
    }
}

struct Shelf {
    /// By the number of its text, and when it was last asked for.
    known: HashMap<u64, (Arc<Passage>, u64)>,
    /// The same the other way round: who has rested longest comes first.
    order: BTreeMap<u64, u64>,
    turn: u64,
    bytes: usize,
    room: usize,
}

impl Shelf {
    fn find(&mut self, number: u64) -> Option<Arc<Passage>> {
        let (passage, used) = self.known.get_mut(&number)?;
        self.turn += 1;
        self.order.remove(used);
        self.order.insert(self.turn, number);
        *used = self.turn;
        Some(passage.clone())
    }

    fn keep(&mut self, number: u64, passage: Arc<Passage>) {
        self.turn += 1;
        self.bytes += passage.bytes();
        self.order.insert(self.turn, number);
        if let Some((old, used)) = self.known.insert(number, (passage, self.turn)) {
            self.bytes -= old.bytes();
            self.order.remove(&used);
        }
        while self.bytes > self.room {
            let (_, number) = self.order.pop_first().expect("what takes room is in the list");
            self.bytes -= self.known.remove(&number).expect("both lists hold the same").0.bytes();
        }
    }
}

pub struct Passages(Mutex<Shelf>);

impl Default for Passages {
    fn default() -> Self {
        Self::of(ROOM)
    }
}

impl fmt::Debug for Passages {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shelf = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        write!(f, "{} passages in {} bytes", shelf.known.len(), shelf.bytes)
    }
}

impl Passages {
    fn of(room: usize) -> Self {
        Self(Mutex::new(Shelf { known: HashMap::new(), order: BTreeMap::new(), turn: 0, bytes: 0, room }))
    }

    /// Puts the passage's words behind `out`: those it had before, or what `split` puts there.
    pub fn words(&self, text: &str, out: &mut Vec<Word>, split: impl FnOnce(&mut Vec<Word>)) {
        if text.len() < SHORT {
            return split(out);
        }
        let number = number(text.as_bytes());
        // Neither reading nor splitting holds up the other callers.
        let found = self.0.lock().expect("no list is left half changed").find(number);
        if let Some(passage) = found.filter(|passage| *passage.text == *text) {
            return out.extend_from_slice(&passage.words);
        }
        let from = out.len();
        split(out);
        let passage = Passage { text: text.into(), words: out[from..].into() };
        if passage.bytes() <= ROOM / 4 {
            self.0.lock().expect("no list is left half changed").keep(number, Arc::new(passage));
        }
    }
}

/// A number for the bytes, sixteen at a time. Two texts may have the same one; then the later takes the place of the earlier.
fn number(bytes: &[u8]) -> u64 {
    const SALT: [u64; 2] = [0x6a09_e667_f3bc_c908, 0xbb67_ae85_84ca_a73b]; // the fractions of the square roots of 2 and 3
    let fold = |a: u64, b: u64| {
        let wide = u128::from(a) * u128::from(b);
        wide as u64 ^ (wide >> 64) as u64
    };
    let long = |eight: &[u8]| u64::from_le_bytes(eight.try_into().expect("eight bytes"));
    let mut number = bytes.len() as u64;
    let mut pairs = bytes.chunks_exact(16);
    for pair in &mut pairs {
        number = fold(long(&pair[..8]) ^ SALT[0] ^ number, long(&pair[8..]) ^ SALT[1]);
    }
    let mut last = [0; 16];
    let rest = pairs.remainder();
    last[..rest.len()].copy_from_slice(rest);
    fold(long(&last[..8]) ^ SALT[0] ^ number, long(&last[8..]) ^ SALT[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn ask(passages: &Passages, text: &str, splits: &Cell<u32>) -> Vec<Word> {
        let mut out = vec![Word(7)];
        passages.words(text, &mut out, |out| {
            splits.set(splits.get() + 1);
            out.extend(text.bytes().map(|b| Word(b.into())));
        });
        out
    }

    #[test]
    fn a_long_passage_is_split_once_and_a_short_one_each_time() {
        let (passages, splits) = (Passages::default(), Cell::new(0));
        let long = "The quick brown fox jumps over the lazy dog. ".repeat(4);
        let words: Vec<_> = [7].into_iter().chain(long.bytes().map(u32::from)).map(Word).collect();
        assert_eq!([(); 3].map(|()| ask(&passages, &long, &splits)), [words.clone(), words.clone(), words]);
        assert_eq!(splits.get(), 1);
        for _ in 0..3 {
            ask(&passages, "Go on.", &splits);
        }
        assert_eq!(splits.get(), 4);
    }

    #[test]
    fn one_byte_makes_another_passage() {
        let (passages, splits) = (Passages::default(), Cell::new(0));
        let text = "x".repeat(100);
        for at in 0..100 {
            let other = format!("{}y{}", &text[..at], &text[at + 1..]);
            assert_eq!(ask(&passages, &other, &splits)[1 + at], Word(b'y'.into()));
        }
        assert_eq!(splits.get(), 100);
        assert_eq!((0..100).map(|n| number(&text.as_bytes()[..n])).collect::<std::collections::HashSet<_>>().len(), 100, "a longer one is another");
    }

    #[test]
    fn two_texts_of_one_number_are_told_apart() {
        let passages = Passages::default();
        let (one, other) = ("a".repeat(80), "b".repeat(80));
        let passage = |text: &str| Arc::new(Passage { text: text.into(), words: [Word(1)].into() });
        passages.0.lock().unwrap().keep(number(other.as_bytes()), passage(&one));
        let splits = Cell::new(0);
        assert_eq!(ask(&passages, &other, &splits)[1..], [Word(b'b'.into()); 80]);
        assert_eq!(ask(&passages, &other, &splits)[1..], [Word(b'b'.into()); 80]);
        assert_eq!(splits.get(), 1, "the later has taken the place of the earlier");
    }

    #[test]
    fn who_rests_longest_goes_first() {
        // three passages of 100 bytes with 100 words each fit
        let (passages, splits) = (Passages::of(3 * (100 + 400 + EACH)), Cell::new(0));
        let text = |k: u8| char::from(b'a' + k).to_string().repeat(100);
        for k in [0, 1, 2, 0, 3] {
            ask(&passages, &text(k), &splits);
        }
        assert_eq!(splits.get(), 4);
        ask(&passages, &text(0), &splits);
        ask(&passages, &text(2), &splits);
        ask(&passages, &text(3), &splits);
        assert_eq!(splits.get(), 4, "the second had rested longest");
        ask(&passages, &text(1), &splits);
        assert_eq!(splits.get(), 5);
        let shelf = passages.0.lock().unwrap();
        assert_eq!((shelf.known.len(), shelf.order.len(), shelf.bytes), (3, 3, 3 * (100 + 400 + EACH)));
    }
}
