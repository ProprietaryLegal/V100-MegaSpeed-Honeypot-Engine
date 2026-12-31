// SPDX-License-Identifier: Apache-2.0
//! Picture numbers live only while a handle holds them. Orders own the pixels.
use crate::Word;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

pub const CELLS: usize = 4096;
/// Larger runs get their own tower turns between rounds of writers.
pub const STAGED: usize = 256;
pub const PATCH: Word = Word(200092);
const FLAG: u32 = 1 << 31;
const LIMIT: usize = 1 << 19;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(pub [u8; 32]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub height: usize,
    pub width: usize,
}

#[derive(Clone, PartialEq, Eq)]
pub struct Picture {
    id: Id,
    /// As its model counts: Muse in cells of four patches, DeepSeek in patches.
    grid: Grid,
    rows: usize,
    patches: Arc<[u8]>,
}

impl Picture {
    /// Accept images::muse::Input's rows, columns and patch pairs. Validate
    /// once at admission. Keep only the exact RGB8 samples for later passes.
    pub fn new(id: Id, height: usize, width: usize, patches: &[[f32; 1176]]) -> Result<Self, String> {
        let cells = height
            .checked_mul(width)
            .filter(|n| (1..=CELLS).contains(n))
            .ok_or_else(|| format!("a {height} by {width} grid must hold 1 to {CELLS} cells"))?;
        if patches.len() != cells * 4 {
            return Err(format!("{} patches for {cells} cells, expected {}", patches.len(), cells * 4));
        }
        let mut samples = Vec::with_capacity(patches.len() * 588);
        for pair in patches {
            if pair[..588] != pair[588..] {
                return Err("the two frames of a still patch must agree".into());
            }
            for &x in &pair[..588] {
                let byte = (127.5 * x + 127.5).round() as u8;
                if x != (f32::from(byte) - 127.5) / 127.5 {
                    return Err("expected a normalized RGB8 sample".into());
                }
                samples.push(byte);
            }
        }
        Ok(Self { id, grid: Grid { height, width }, rows: cells, patches: samples.into() })
    }

    /// One whose rows are not its cells: DeepSeek's have marks between the lines of cells. `patches`: as `images::deepseek::prepare` cuts it, `height` lines of `width`.
    pub fn with_rows(id: Id, height: usize, width: usize, rows: usize, patches: &[[u8; 588]]) -> Result<Self, String> {
        if !(1..=CELLS).contains(&rows) || height.checked_mul(width) != Some(patches.len()) {
            return Err(format!("{} patches in {height} lines of {width} for {rows} rows", patches.len()));
        }
        Ok(Self { id, grid: Grid { height, width }, rows, patches: patches.as_flattened().into() })
    }

    pub fn grid(&self) -> Grid {
        self.grid
    }
    pub fn samples(&self) -> &[u8] {
        &self.patches
    }
    pub fn id(&self) -> Id {
        self.id
    }

    /// So many rows of a prompt are its.
    pub fn cells(&self) -> usize {
        self.rows
    }
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Picture").field("id", &self.id).field("grid", &self.grid).finish()
    }
}

struct Inner {
    id: Id,
    number: u32,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let mut names = NAMES.lock().expect("picture names");
        // Another thread may already have given this id a new number before we got the lock.
        if names.numbers.get(&self.id).is_some_and(|w| std::ptr::eq(w.as_ptr(), self)) {
            names.numbers.remove(&self.id);
        }
        names.free.push(self.number);
    }
}

#[derive(Default)]
struct Names {
    next: u32,
    free: Vec<u32>,
    numbers: BTreeMap<Id, Weak<Inner>>,
}
static NAMES: LazyLock<Mutex<Names>> = LazyLock::new(Default::default);

/// Shared handle to a picture's 19-bit process number. Dropping the last handle returns it.
#[must_use]
#[derive(Clone)]
pub struct Number(Arc<Inner>);

impl Number {
    pub fn of(id: Id) -> Result<Self, &'static str> {
        let mut names = NAMES.lock().expect("picture names");
        if let Some(inner) = names.numbers.get(&id).and_then(Weak::upgrade) {
            return Ok(Self(inner));
        }
        let n = if let Some(n) = names.free.pop() {
            n
        } else if (names.next as usize) < LIMIT {
            let n = names.next;
            names.next += 1;
            n
        } else {
            return Err("the process has no picture numbers left");
        };
        let inner = Arc::new(Inner { id, number: n });
        names.numbers.insert(id, Arc::downgrade(&inner));
        Ok(Self(inner))
    }

    pub fn id(&self) -> Id {
        self.0.id
    }

    pub fn word(&self, cell: u16) -> Result<Word, &'static str> {
        if cell >= 4096 {
            return Err("invalid saved picture word");
        }
        Ok(Word(FLAG | self.0.number << 12 | u32::from(cell)))
    }

    fn owns(&self, word: Word) -> bool {
        word.0 >> 12 == ((FLAG >> 12) | self.0.number)
    }

    fn cell(&self, word: Word) -> Option<usize> {
        self.owns(word).then_some((word.0 & 4095) as usize)
    }
}

impl AsRef<Number> for Number {
    fn as_ref(&self) -> &Number {
        self
    }
}

impl PartialEq for Number {
    fn eq(&self, other: &Self) -> bool {
        self.0.number == other.0.number
    }
}
impl Eq for Number {}
impl PartialOrd for Number {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Number {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.number.cmp(&other.0.number)
    }
}
impl std::hash::Hash for Number {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.number.hash(state);
    }
}
impl std::fmt::Debug for Number {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Number").field(&self.0.number).finish()
    }
}

/// Process numbers held for the picture cells in a sequence of words.
/// Allocates nothing for zero or one distinct picture.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Held(HeldInner);

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
enum HeldInner {
    #[default]
    None,
    One(Number),
    Many(Vec<Number>),
}

impl Held {
    pub fn is_empty(&self) -> bool {
        matches!(self.0, HeldInner::None)
    }

    pub fn as_slice(&self) -> &[Number] {
        match &self.0 {
            HeldInner::None => &[],
            HeldInner::One(one) => std::slice::from_ref(one),
            HeldInner::Many(many) => many,
        }
    }

    pub fn insert(&mut self, number: Number) {
        match &mut self.0 {
            HeldInner::None => self.0 = HeldInner::One(number),
            HeldInner::One(one) => {
                if *one == number {
                    return;
                }
                let HeldInner::One(old) = std::mem::take(&mut self.0) else { unreachable!() };
                let all = if old < number { vec![old, number] } else { vec![number, old] };
                self.0 = HeldInner::Many(all);
            }
            HeldInner::Many(many) => {
                if let Err(at) = many.binary_search(&number) {
                    many.insert(at, number);
                }
            }
        }
    }

    pub fn extend_from(&mut self, other: &Self) {
        for number in other.as_slice() {
            self.insert(number.clone());
        }
    }

    pub fn for_words<T: AsRef<Number>>(words: &[Word], from: &[T]) -> Result<Self, &'static str> {
        let mut held = Self::default();
        let mut last: Option<&Number> = None;
        for &w in words {
            if !is_cell(w) {
                continue;
            }
            if last.is_some_and(|n| n.owns(w)) {
                continue;
            }
            let found = from.iter().map(AsRef::as_ref).find(|n| n.owns(w)).ok_or("unbound picture word")?;
            held.insert(found.clone());
            last = Some(found);
        }
        Ok(held)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Named {
    number: Number,
    pub picture: Picture,
}

impl AsRef<Number> for Named {
    fn as_ref(&self) -> &Number {
        &self.number
    }
}

impl Named {
    pub fn new(picture: Picture) -> Result<Self, &'static str> {
        Ok(Self { number: Number::of(picture.id)?, picture })
    }

    pub fn words(&self) -> impl Iterator<Item = Word> + '_ {
        let base = FLAG | self.number.0.number << 12;
        (0..self.picture.cells()).map(move |i| Word(base | i as u32))
    }

    pub fn cell(&self, word: Word) -> Option<usize> {
        self.number.cell(word).filter(|&i| i < self.picture.cells())
    }
}

pub fn is_cell(word: Word) -> bool {
    word.0 & FLAG != 0
}
pub fn vocabulary(word: Word) -> Word {
    if is_cell(word) { PATCH } else { word }
}

/// Portable spelling for a saved prefix. Never serialize the process number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Saved {
    Token(Word),
    Cell(Id, u16),
}

impl Saved {
    /// A vocabulary word keeps its four bytes. Bit 31 marks a cell, followed
    /// by the eight little-endian words of its digest. No process number.
    pub fn append(self, bytes: &mut Vec<u8>) {
        match self {
            Self::Token(w) => bytes.extend(w.0.to_le_bytes()),
            Self::Cell(id, i) => {
                bytes.extend((FLAG | u32::from(i)).to_le_bytes());
                bytes.extend(id.0);
            }
        }
    }

    pub fn read(words: &mut impl Iterator<Item = u32>) -> Result<Self, &'static str> {
        let w = Word(words.next().ok_or("missing saved word")?);
        if !is_cell(w) {
            return Ok(Self::Token(w));
        }
        if w.0 & !(FLAG | 4095) != 0 {
            return Err("invalid saved cell");
        }
        let mut id = Id([0; 32]);
        for dst in id.0.chunks_exact_mut(4) {
            dst.copy_from_slice(&words.next().ok_or("short picture digest")?.to_le_bytes());
        }
        Ok(Self::Cell(id, w.0 as u16))
    }

    pub fn from_word(word: Word, held: &[Number]) -> Result<Self, &'static str> {
        if !is_cell(word) {
            return Ok(Self::Token(word));
        }
        let n = held.iter().find(|n| n.owns(word)).ok_or("unknown picture number")?;
        Ok(Self::Cell(n.id(), (word.0 & 4095) as u16))
    }

    /// Kept for callers that only test cell markers; drops the handle on return.
    pub fn word(self) -> Result<Word, &'static str> {
        match self {
            Self::Token(w) if !is_cell(w) => Ok(w),
            Self::Cell(id, i) if i < 4096 => Number::of(id)?.word(i),
            _ => Err("invalid saved picture word"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TABLE: Mutex<()> = Mutex::new(());

    fn id_of(n: u64) -> Id {
        let mut bytes = [0u8; 32];
        bytes[..8].copy_from_slice(&n.to_le_bytes());
        Id(bytes)
    }

    fn named(n: u64) -> Named {
        Named::new(Picture::with_rows(id_of(n), 1, 1, 1, &[[0; 588]]).unwrap()).unwrap()
    }

    fn num(p: &Named) -> u32 {
        (p.words().next().unwrap().0 & !FLAG) >> 12
    }

    /// Refuses only when 524,288 distinct pictures are live at the same time; freeing one makes room.
    #[test]
    fn refuses_only_when_524288_are_live_at_once() {
        let _guard = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        let mut live: Vec<Number> = (0..LIMIT as u64).map(|n| Number::of(id_of(10_000_000 + n)).unwrap()).collect();
        assert!(Number::of(id_of(99_000_000)).is_err());
        let freed = live.pop().unwrap().0.number;
        let next = Number::of(id_of(99_000_000)).unwrap();
        assert_eq!(next.0.number, freed);
        assert!(Number::of(id_of(99_000_001)).is_err());
    }

    /// Test 4: Eight threads asking for, holding and dropping the same few pictures:
    /// never two numbers for one living picture, never one number for two, and numbers return.
    #[test]
    fn eight_threads_share_and_reuse_picture_numbers() {
        let _guard = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        const THREADS: usize = 8;
        const HELD: usize = 4;
        let live: Mutex<Vec<Option<(Id, u32)>>> = Mutex::new(vec![None; THREADS * HELD]);

        let check_and_set = |slot: usize, entry: Option<(Id, u32)>| {
            let mut table = live.lock().unwrap();
            if let Some((id, n)) = entry {
                for (i, other) in table.iter().enumerate() {
                    if i == slot { continue; }
                    if let Some(&(oid, on)) = other.as_ref() {
                        assert!(oid != id || on == n, "two numbers ({on} and {n}) for one living picture");
                        assert!(on != n || oid == id, "one number ({n}) for two living pictures");
                    }
                }
            }
            table[slot] = entry;
        };

        // Phase A: heavy contention on six pictures across eight threads.
        std::thread::scope(|scope| {
            for t in 0..THREADS {
                let check = &check_and_set;
                scope.spawn(move || {
                    let mut state = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(t as u64 + 1) | 1;
                    let mut held: [Option<Named>; HELD] = [const { None }; HELD];
                    for _ in 0..30_000 {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let s = (state as usize) % HELD;
                        let slot = t * HELD + s;
                        if held[s].is_some() {
                            check(slot, None);
                            held[s] = None;
                        } else {
                            let id_n = (state >> 16) % 6;
                            let p = named(id_n);
                            check(slot, Some((p.picture.id(), num(&p))));
                            held[s] = Some(p);
                        }
                    }
                    for (s, h) in held.iter_mut().enumerate() {
                        check(t * HELD + s, None);
                        *h = None;
                    }
                });
            }
        });

        // Phase B: eight threads go through > 524,288 distinct pictures concurrently.
        let per_thread = (1u64 << 19) / THREADS as u64 + 2000;
        std::thread::scope(|scope| {
            for t in 0..THREADS {
                let check = &check_and_set;
                scope.spawn(move || {
                    let base = 100_000 + (t as u64) * per_thread;
                    let mut held: [Option<Named>; HELD] = [const { None }; HELD];
                    for k in 0..per_thread {
                        let s = (k as usize) % HELD;
                        let slot = t * HELD + s;
                        if held[s].is_some() {
                            check(slot, None);
                            held[s] = None;
                        }
                        let p = named(base + k);
                        check(slot, Some((p.picture.id(), num(&p))));
                        held[s] = Some(p);
                    }
                    for (s, h) in held.iter_mut().enumerate() {
                        check(t * HELD + s, None);
                        *h = None;
                    }
                });
            }
        });
    }
}
