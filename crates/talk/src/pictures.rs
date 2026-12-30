// SPDX-License-Identifier: Apache-2.0
//! Only the names stay for the process lifetime. Orders own the pixels.
use crate::Word;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex};

pub const CELLS: usize = 4096;
/// Larger runs get their own tower turns between rounds of writers.
pub const STAGED: usize = 256;
pub const PATCH: Word = Word(200092);
const FLAG: u32 = 1 << 31;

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

#[derive(Default)]
struct Names {
    ids: Vec<Id>,
    numbers: BTreeMap<Id, u32>,
}
static NAMES: LazyLock<Mutex<Names>> = LazyLock::new(Default::default);

fn number(id: Id) -> Result<u32, &'static str> {
    let mut names = NAMES.lock().expect("picture names");
    if let Some(&n) = names.numbers.get(&id) {
        return Ok(n);
    }
    let n = names.ids.len() as u32;
    if n >= 1 << 19 {
        return Err("the process has no picture numbers left");
    }
    names.ids.push(id);
    names.numbers.insert(id, n);
    Ok(n)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Named {
    number: u32,
    pub picture: Picture,
}

impl Named {
    pub fn new(picture: Picture) -> Result<Self, &'static str> {
        Ok(Self { number: number(picture.id)?, picture })
    }

    pub fn words(&self) -> impl Iterator<Item = Word> + '_ {
        (0..self.picture.cells()).map(|i| Word(FLAG | self.number << 12 | i as u32))
    }

    pub fn cell(&self, word: Word) -> Option<usize> {
        let i = (word.0 & 4095) as usize;
        (word.0 >> 12 == ((FLAG >> 12) | self.number) && i < self.picture.cells()).then_some(i)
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

    pub fn read(words: &mut impl Iterator<Item = u32>) -> Result<Word, &'static str> {
        let w = Word(words.next().ok_or("missing saved word")?);
        if !is_cell(w) {
            return Ok(w);
        }
        if w.0 & !(FLAG | 4095) != 0 {
            return Err("invalid saved cell");
        }
        let mut id = Id([0; 32]);
        for dst in id.0.chunks_exact_mut(4) {
            dst.copy_from_slice(&words.next().ok_or("short picture digest")?.to_le_bytes());
        }
        Self::Cell(id, w.0 as u16).word()
    }

    pub fn from_word(word: Word) -> Result<Self, &'static str> {
        if !is_cell(word) {
            return Ok(Self::Token(word));
        }
        let n = ((word.0 & !FLAG) >> 12) as usize;
        let id = *NAMES.lock().expect("picture names").ids.get(n).ok_or("unknown picture number")?;
        Ok(Self::Cell(id, (word.0 & 4095) as u16))
    }

    pub fn word(self) -> Result<Word, &'static str> {
        match self {
            Self::Token(w) if !is_cell(w) => Ok(w),
            Self::Cell(id, i) if i < 4096 => Ok(Word(FLAG | number(id)? << 12 | u32::from(i))),
            _ => Err("invalid saved picture word"),
        }
    }
}
