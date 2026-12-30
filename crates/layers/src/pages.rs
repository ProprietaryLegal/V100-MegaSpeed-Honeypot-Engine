// SPDX-License-Identifier: Apache-2.0
//! Keys and values of all chats lie in pages of 16 rows. A pool is the memory of the layers that hold the same rows of a chat; which page holds which rows is the
//! desk's to say. Here it becomes places for the kernels.

use desk::Pages;
use doors::Spot;
use model::{Lay, Letter};
use units::{PAGE, Pos};

const HEAD: u32 = 128;

/// Keys and values of some layers, in half precision or Ink's 8-place slabs.
#[derive(Clone, Debug)]
pub struct Pool {
    pub keys: Vec<Spot>,
    pub values: Vec<Spot>,
    pub pages: u32,
    pub unit: model::PageUnit,
    /// Bytes of one row in one layer, of the keys as of the values.
    row: u64,
}

impl Pool {
    pub fn page_bytes(layers: usize, heads: i32) -> u64 {
        Self::page_bytes_with(layers, heads, HEAD)
    }

    pub fn page_bytes_with(layers: usize, heads: i32, head_width: u32) -> u64 {
        2 * layers as u64 * u64::from(PAGE) * heads as u64 * u64::from(head_width) * 2
    }

    pub fn new(lay: &mut Lay, layers: usize, heads: i32, pages: u32) -> Self {
        Self::with_head_width(lay, layers, heads, pages, HEAD)
    }

    pub fn with_head_width(lay: &mut Lay, layers: usize, heads: i32, pages: u32, head_width: u32) -> Self {
        let row = heads as u64 * u64::from(head_width) * 2;
        Self::allocate(lay, layers, pages, row, model::PageUnit::Row)
    }

    pub fn ink(lay: &mut Lay, layers: usize, heads: i32, pages: u32) -> Self {
        let unit = match heads {
            1 => model::PageUnit::Eight,
            2 => model::PageUnit::Four,
            _ => unreachable!("one or two local Muse KV heads"),
        };
        Self::allocate(lay, layers, pages, heads as u64 * 144, unit)
    }

    fn allocate(lay: &mut Lay, layers: usize, pages: u32, row: u64, unit: model::PageUnit) -> Self {
        let mut each = || (0..layers).map(|_| lay.take(u64::from(pages * PAGE) * row)).collect();
        Pool { keys: each(), values: each(), pages, row, unit }
    }

    /// Rows that there is room for, as the doors take it.
    pub fn slots(&self) -> i32 {
        i32::try_from(self.pages * PAGE).expect("a pool of more than two billion rows")
    }

    /// The first `rows` rows of one page into another page.
    fn fork(&self, letter: &mut Letter, from: u32, to: u32, rows: u32) {
        let (page, bytes) = (u64::from(PAGE) * self.row, self.unit.covering(rows as usize) as u64 * self.row);
        for all in self.keys.iter().chain(&self.values) {
            letter.copy(all.part(u64::from(to) * page, bytes), all.part(u64::from(from) * page, bytes));
        }
    }
}

/// The pages that one chat holds in one pool: by number of the page in the chat, its page in the pool.
#[derive(Clone, Debug, Default)]
pub struct Held(Vec<i32>);

/// For the pages of a chat that lie before its window: nobody reads them.
const NONE: i32 = -1;

impl Held {
    /// Takes in the pages an order names.
    pub fn join(&mut self, new: &Pages, pool: &Pool, letter: &mut Letter) {
        self.join_with(new, pool, letter, |_, _, _, _| {});
    }

    /// Copy any companions of a partial page, e.g. the index of its complete groups.
    pub fn join_with(&mut self, new: &Pages, pool: &Pool, letter: &mut Letter, extra: impl FnOnce(&mut Letter, u32, u32, u32)) {
        if !new.add.is_empty() {
            assert!(new.first.0.is_multiple_of(PAGE), "pages from row {} on", new.first.0);
            let first = (new.first.0 / PAGE) as usize;
            assert!(first >= self.0.len(), "pages for rows that have a page already: {new:?}");
            self.0.resize(first, NONE);
            self.0.extend(new.add.iter().map(|page| {
                assert!(page.0 < pool.pages, "{page:?} of {}", pool.pages);
                page.0 as i32
            }));
        }
        if let Some((from, rows)) = new.fork {
            let to = self.page(new.read_only).unwrap_or_else(|| panic!("no page to copy into: {new:?}"));
            pool.fork(letter, from.0, to, rows.0);
            extra(letter, from.0, to, rows.0);
        }
    }

    fn page(&self, row: Pos) -> Option<u32> {
        self.0.get((row.0 / PAGE) as usize).and_then(|page| u32::try_from(*page).ok())
    }

    /// Where keys and values of this row lie, counted in rows of the pool.
    pub fn place(&self, row: Pos) -> i32 {
        let page = self.page(row).unwrap_or_else(|| panic!("{row:?} has no page"));
        (page * PAGE + row.0 % PAGE) as i32
    }
}

/// A page table on the card, and whose it is now.
#[derive(Clone, Debug)]
pub struct Table {
    pub spot: Spot,
    of: Option<u64>,
    filled: usize,
}

/// Page tables for several chats, each a line of one block.
#[derive(Clone, Debug)]
pub struct Tables {
    pub all: Spot,
    pub lines: Vec<Table>,
}

impl Tables {
    pub fn new(lay: &mut Lay, longest: Pos, lines: usize) -> Self {
        let line = (u64::from(longest.0.div_ceil(PAGE)) * 4).next_multiple_of(model::ALIGNED);
        let all = lay.take(line * lines as u64);
        Tables { all, lines: (0..lines as u64).map(|k| Table { spot: all.part(k * line, line), of: None, filled: 0 }).collect() }
    }
    /// Pages that each line has room for.
    pub fn entries(&self) -> i32 {
        (self.all.bytes / 4) as i32 / self.lines.len() as i32
    }
}

impl Table {
    /// Lets the table say where this chat's pages are. A chat's table only grows, so of one that is there already only the new end is sent.
    pub fn show(&mut self, chat: u64, held: &Held, letter: &mut Letter) {
        let there = if self.of == Some(chat) { self.filled } else { 0 };
        if there < held.0.len() {
            let new = &held.0[there..];
            letter.numbers(self.spot.part(there as u64 * 4, new.len() as u64 * 4), new.iter().copied());
        }
        (self.of, self.filled) = (Some(chat), held.0.len());
    }
}
