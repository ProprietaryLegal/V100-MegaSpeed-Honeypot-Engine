// SPDX-License-Identifier: Apache-2.0
//! One path per exact word prefix. A node can lose either physical page
//! independently. Only a successful completion publishes rows on that path.
use std::collections::{BTreeMap, VecDeque};

use crate::batching::Turns;
use crate::chat::Running;
use crate::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pool {
    Common,
    Window,
}

const COMMON: usize = 0;
const WINDOW: usize = 1;

#[cfg(test)]
#[path = "page_walk.rs"]
mod page_walk;

#[path = "idle.rs"]
mod idle;
#[path = "store.rs"]
mod store;
#[path = "tree.rs"]
mod tree;
#[path = "windows.rs"]
mod windows;
use idle::Idle;
use tree::{Node, ROOT, Tree};

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
struct Cell {
    users: usize,
    node: Option<usize>,
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
struct Shelf {
    cells: Vec<Cell>,
    free: Vec<PageNo>,
    idle: Idle,
    clock: u64,
}

impl Shelf {
    fn new(n: u32) -> Self {
        let blank = Cell { users: 0, node: None };
        Self { cells: vec![blank; n as usize], free: (0..n).rev().map(PageNo).collect(), idle: Idle::new(n), clock: 0 }
    }

    fn cell(&self, no: PageNo) -> &Cell {
        &self.cells[no.0 as usize]
    }

    fn pin(&mut self, no: PageNo) {
        let c = &mut self.cells[no.0 as usize];
        if c.users == 0 {
            assert!(self.idle.remove(no), "pin of unused page");
        }
        c.users += 1;
    }

    fn release(&mut self, no: PageNo) {
        let cell = &mut self.cells[no.0 as usize];
        cell.users = cell.users.checked_sub(1).expect("page released twice");
        if cell.users == 0 {
            if let Some(node) = cell.node {
                self.idle.insert(self.clock, node, no);
            } else {
                self.free.push(no);
            }
        }
    }

    fn take(&mut self) -> (PageNo, Option<usize>) {
        let no = self.free.pop().unwrap_or_else(|| self.idle.pop_first().expect("page reservation broken"));
        let cell = &mut self.cells[no.0 as usize];
        assert_eq!(cell.users, 0);
        cell.users = 1;
        (no, cell.node.take())
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
struct Line {
    /// The held part of this chat's page table, in absolute page numbers.
    first: usize,
    pages: VecDeque<PageNo>,
    sent: usize,
    read_only: Pos,
    fork: Option<PageNo>,
    /// A replay can start inside the first page. Its missing rows must never be offered.
    valid_from: Pos,
}

impl Default for Line {
    fn default() -> Self {
        Self { first: 0, pages: VecDeque::new(), sent: 0, read_only: Pos::ZERO, fork: None, valid_from: Pos::ZERO }
    }
}

impl Line {
    fn end(&self) -> usize {
        self.first + self.pages.len()
    }

    fn at(&self, page: usize) -> Option<PageNo> {
        self.pages.get(page.checked_sub(self.first)?).copied()
    }

    fn issue(&mut self) -> Pages {
        let first = self.sent;
        self.sent = self.end();
        Pages {
            first: Pos(first as u32 * PAGE),
            add: self.pages.iter().skip(first - self.first).copied().collect(),
            read_only: self.read_only,
            fork: self.fork.map(|no| (no, Rows(self.read_only.0 % PAGE))),
        }
    }
}

/// The most pages needed at any one time, including the rows of an unverified pass.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(Hash))]
pub(crate) struct Need {
    pub(crate) total: [usize; 2],
    /// Long prompts, including those extended by a partial answer,
    /// may need to be read in smaller passes.
    pass: Rows,
    /// A writer's high-water mark, or a reader's prior rows and both edges.
    base: usize,
    pub(crate) end: Pos,
}

fn count(n: u32) -> usize {
    n.div_ceil(PAGE) as usize
}

impl Need {
    /// Fit alone is checked against the full length. Only hold this much
    /// common space when joining other chats.
    pub(crate) fn initial(mut self, prompt: Pos, ahead: Rows) -> Self {
        self.total[COMMON] = self.total[COMMON].min(count(prompt.0.saturating_add(ahead.0)));
        self
    }

    pub(crate) fn of(ask: &Ask, desk: &Desk<impl Model>) -> Result<Self, Refusal> {
        let plan = desk.model.batching().unwrap();
        let prompt = Pos::of(ask.question.prompt.len()).0;
        // The final sampled word is returned to the client, never fed back.
        let end = prompt.saturating_add(ask.question.most.0).min(desk.settings.longest.0) - 1;
        let (pages, back) = plan.window.size();
        let capacity = pages.saturating_mul(PAGE);
        // When the whole chat cannot fit, even a one-row step needs W
        // preceding rows and up to 15 rows of left-edge alignment.
        let pass = if pages == 0 || end <= capacity {
            u32::MAX
        } else {
            capacity.saturating_sub(back).saturating_sub(PAGE - 1).max(1)
        };
        // A 64-row pass can still write just one row per chat. Reserve
        // for the widest possible round of this chat, including drafts.
        let forced = if ask.question.more.as_ref().is_some_and(|m| m.form().is_some()) { desk.forced_width(1) } else { 0 };
        let write = (1..=desk.settings.slots)
            .take(plan.max_write().0 as usize)
            .map(|n| desk.writer_width(n).0)
            .max().unwrap().max(forced).min(end - prompt);
        let span = plan.max_read().0.min(prompt).max(write).min(pass);
        // A range can begin up to PAGE-1 rows inside its first page.
        let peak = back.saturating_add(span).saturating_add(PAGE - 1).min(end);
        let mut total = [0; 2];
        for (k, pool, available, rows) in [(COMMON, Pool::Common, plan.common, end), (WINDOW, Pool::Window, pages, peak)] {
            if available > 0 {
                let needed = rows.div_ceil(PAGE);
                if needed > available {
                    return Err(Refusal::Pages { pool, needed, available });
                }
                total[k] = needed as usize;
            }
        }
        let steady = write.max(PAGE - 1);
        let base = count(back.saturating_add(PAGE - 1).saturating_add(steady)).min(total[WINDOW]);
        Ok(Self { total, base, end: Pos(end), pass: Rows(pass) })
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
struct Book {
    need: Need,
    lines: [Line; 2],
    /// The last page of this chat that stands in the tree, and how many there are up to it.
    tip: usize,
    pages: u32,
    through: Pos,
}

#[derive(Clone, Debug)]
pub(crate) struct Hit {
    /// Path through both levels, requested only when planning a load.
    sources: Vec<[usize; 2]>,
    /// Complete pages and, possibly, the page containing a changed suffix.
    path: Vec<[Option<PageNo>; 2]>,
    pub(crate) common: Pos,
    pub(crate) at: Pos,
    /// The last whole page in front of `at`.
    tip: usize,
    /// The window can end much earlier than the matching common path.
    window_end: Pos,
}

impl Default for Hit {
    fn default() -> Self {
        Self { sources: vec![], path: vec![], common: Pos::ZERO, at: Pos::ZERO, tip: ROOT, window_end: Pos::ZERO }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
pub(crate) struct Books {
    store: Option<Box<store::Store>>,
    pub(crate) copies: BTreeMap<ChatNo, crate::copies::Copies>,
    pub(crate) ahead: Rows,
    tree: Tree,
    shelves: [Shelf; 2],
    back: u32,
    pass_pages: usize,
    pub(crate) turns: Turns,
    active: BTreeMap<ChatNo, Book>,
    /// Pages on the cards and nowhere else from which the text that found no room for its fetch would go on. None once one of them is given away: then it would go on from
    /// less, and less may fit.
    leans_on: Option<Vec<(usize, PageNo)>>,
}

impl Books {
    pub(crate) fn new(plan: &Batching, ahead: Rows) -> Self {
        let (pages, back) = plan.window.size();
        Self {
            store: None,
            copies: BTreeMap::new(),
            ahead,
            tree: Tree::new(),
            shelves: [Shelf::new(plan.common), Shelf::new(pages)],
            back,
            pass_pages: (plan.max_read().0 / PAGE) as usize,
            turns: Turns::FIRST,
            active: BTreeMap::new(),
            leans_on: None,
        }
    }

    fn prune(&mut self, mut id: usize) {
        while id != ROOT {
            let node = &self.tree[&id];
            if node.tips != 0 || !node.is_leaf() || node.pages != [None, None] || self.saved(COMMON, id) || self.saved(WINDOW, id) {
                break;
            }
            id = self.tree.cut(id);
        }
    }

    fn take(&mut self, k: usize) -> PageNo {
        if k == WINDOW && self.shelves[k].free.is_empty() && self.shelves[k].idle.len() > 1 {
            self.reclaim_windows();
        }
        let (no, old) = self.shelves[k].take();
        if let Some(id) = old {
            self.given_away(k, no);
            assert_eq!(self.tree.get_mut(&id).unwrap().pages[k].take(), Some(no));
            self.prune(id);
        }
        no
    }

    /// A sibling may still have the matching leading rows when the exact
    /// child's page is gone. Only a full block can continue down the tree.
    fn matching(&self, parent: usize, words: &[Word], pool: usize, host: bool) -> (usize, u32) {
        self.tree.nearest(parent, words, |id, node| self.usable(id, node, pool, host))
    }

    fn usable(&self, id: usize, node: &Node, pool: usize, host: bool) -> bool {
        self.shelves[pool].cells.is_empty() || node.pages[pool].is_some() || host && self.saved(pool, id)
    }

    /// Only the last row of a contiguous run can improve on the current
    /// match. A run after a hole must span the entire window first.
    pub(crate) fn find(&self, words: &[Word], need: Need) -> Hit {
        self.lookup(words, need, false)
    }

    /// A live writer has not published its partial page to the tree yet.
    /// The caller has matched the prompt. Only committed answer rows qualify.
    pub(crate) fn writer_hit(&self, writer: &Running, words: &[Word]) -> Hit {
        let book = &self.active[&writer.chat.no];
        let crate::chat::Doing::Writing { answer, .. } = &writer.doing else { unreachable!() };
        let prompt = writer.chat.ask.question.prompt.len();
        let matched = Pos::of(prompt + shared(answer, &words[prompt..])).min(book.through);
        let at = matched.min(Pos::of(words.len() - 1));
        let path = (0..count(matched.0)).map(|i| [book.lines[COMMON].at(i), None]).collect();
        Hit { at, common: matched, path, ..Hit::default() }
    }

    /// `host`: also what lies in the computer's memory.
    pub(crate) fn lookup(&self, words: &[Word], need: Need, host: bool) -> Hit {
        let pages = words.len().div_ceil(PAGE as usize);
        let (mut path, mut sources) = (Vec::with_capacity(pages), Vec::with_capacity(if host { pages } else { 0 }));
        let hit = self.follow(words, need, host, |pages, nodes| {
            path.push(pages);
            if host {
                sources.push(nodes);
            }
        });
        Hit { path, sources, ..hit }
    }

    /// Where a text could go on, without the way there.
    pub(crate) fn reach(&self, words: &[Word], need: Need) -> Pos {
        self.follow(words, need, true, |_, _| ()).at
    }

    /// `step` hears of each page on the way, in both pools: the card's page, and its node.
    fn follow(&self, words: &[Word], need: Need, host: bool, mut step: impl FnMut([Option<PageNo>; 2], [usize; 2])) -> Hit {
        let mut hit = Hit::default();
        let last = Pos::of(words.len() - 1).0;
        let mut contiguous = 0;
        let mut shared = 0;
        let mut id = ROOT;
        for block in words.chunks(PAGE as usize) {
            let (next, same) = self.matching(id, block, COMMON, host);
            if same == 0 {
                break;
            }
            let base = hit.common.0;
            let common = self.tree[&next].pages[COMMON];
            let busy = common.is_some_and(|p| self.shelves[COMMON].cell(p).users > 0);
            if same < PAGE && base + same < need.end.0 && !busy && need.total[COMMON] > 0 && need.total[COMMON] >= self.spare(COMMON) + shared {
                break;
            }
            shared += usize::from(busy);
            hit.common = Pos(base + same);
            let mut pages = [common, None];
            let mut nodes = [next, ROOT];
            let whole = |at: u32| if at == base + PAGE { next } else { id };
            if self.back == 0 {
                hit.at = Pos(hit.common.0.min(last));
                hit.tip = whole(hit.at.0);
            } else {
                // Mostly the same page has both.
                let (source, available) = if self.usable(next, &self.tree[&next], WINDOW, host) { (next, same) } else { self.matching(id, &block[..same as usize], WINDOW, host) };
                let n = (base + available).min(last);
                let room = available == PAGE || base + available == need.end.0 || self.charge(WINDOW, need) < self.spare(WINDOW);
                if available != 0 && room {
                    nodes[WINDOW] = source;
                    pages[WINDOW] = self.tree[&source].pages[WINDOW];
                    if n > base && contiguous <= n.saturating_sub(self.back) {
                        hit.at = Pos(n);
                        hit.tip = whole(n);
                        hit.window_end = Pos(base + available);
                    }
                }
                if available < PAGE {
                    contiguous = base.saturating_add(PAGE);
                }
            }
            step(pages, nodes);
            if same < PAGE {
                break;
            }
            id = next;
        }
        hit
    }

    /// The middle of a long pass is paid for once across all readers. If n
    /// rows go to a reader, its base covers both edges and n % PAGE rows.
    fn extra(&self) -> usize {
        self.active.values().map(|b| b.need.total[WINDOW] - b.need.base).sum::<usize>().min(self.pass_pages)
    }

    fn charge(&self, k: usize, need: Need) -> usize {
        if k == COMMON { need.total[k] } else { need.base + (need.total[k] - need.base).min(self.pass_pages - self.extra()) }
    }

    /// A window can diverge completely even if it starts shared.
    fn spare(&self, k: usize) -> usize {
        let shelf = &self.shelves[k];
        if k == COMMON {
            let promised: usize = self.active.values().map(|b| b.need.total[k] - b.lines[k].pages.len()).sum();
            shelf.free.len() + shelf.idle.len() - promised
        } else {
            let promised: usize = self.active.values().map(|b| b.need.base + usize::from(b.lines[k].fork.is_some())).sum();
            shelf.cells.len() - promised - self.extra() - self.saving_windows()
        }
    }

    /// So many pages more it may need while something is copied. Not more than 128 rows: the longest text takes half a second (ESTIMATE: 250,000 words on one card, 13 KB each, at the
    /// 6.6 GB a second of docs/v100/pcie-pex.md), and a chat that writes alone there writes 80 words in that.
    fn growth(&self, need: Need) -> usize {
        (count(need.end.0) - need.total[COMMON]).min(count(self.ahead.0)).min(count(128))
    }

    pub(crate) fn admit(&mut self, chat: ChatNo, need: Need, hit: &Hit, start: Start) -> bool {
        let mut lines = [Line::default(), Line::default()];
        let at = start.at();
        let restore = matches!(start, Start::Store { .. });
        for (k, line) in lines.iter_mut().enumerate() {
            if need.total[k] == 0 {
                continue;
            }
            let (from, keep) = if k == COMMON {
                (Pos::ZERO, hit.common)
            } else if !restore && at == hit.at {
                (Pos(at.0.saturating_sub(self.back)), hit.window_end)
            } else {
                let first = if restore { Pos(at.0.saturating_sub(self.back)) } else { at };
                (first, Pos::ZERO)
            };
            line.first = (from.0 / PAGE) as usize;
            line.sent = line.first;
            line.valid_from = if keep == Pos::ZERO { from } else { Pos::ZERO };
            line.read_only = keep;
            let whole = (keep.0 / PAGE) as usize;
            if keep != Pos::ZERO {
                for page in &hit.path[line.first..whole] {
                    line.pages.push_back(page[k].expect("hole in a prefix"));
                }
                if !keep.0.is_multiple_of(PAGE) {
                    let source = hit.path[whole][k].expect("missing fork source");
                    if keep == need.end {
                        // With no further input possible this partial page is immutable.
                        line.pages.push_back(source);
                    } else {
                        line.fork = Some(source);
                    }
                }
            }
            let busy = |no: &PageNo| self.shelves[k].cell(*no).users > 0;
            let shared = if k == COMMON { line.pages.iter().filter(|p| busy(p)).count() } else { 0 };
            let extra = usize::from(line.fork.is_some_and(|p| k == WINDOW || !busy(&p)));
            // The pages that are being saved are missing for a moment. Those who are here must be able to write on, and so must who comes in.
            let growth = if k == COMMON && self.saving() { self.growth(need) + self.active.values().map(|b| self.growth(b.need)).sum::<usize>() } else { 0 };
            if self.charge(k, need) + extra - shared + growth > self.spare(k) {
                return false;
            }
        }
        // Pin both sources before the first allocation can evict anything.
        for (k, line) in lines.iter().enumerate() {
            for no in line.pages.iter().copied().chain(line.fork) {
                self.shelves[k].pin(no);
            }
        }
        // Up to where it starts its pages stand in the tree already.
        let (tip, pages) = if !restore && at == hit.at { (hit.tip, at.0 / PAGE) } else { (ROOT, 0) };
        if tip != ROOT {
            self.tree.asked_through(tip);
            self.tree.get_mut(&tip).expect("a page that was just found").tips += 1;
        }
        let book = Book { need, lines, tip, pages: if tip == ROOT { 0 } else { pages }, through: Pos::ZERO };
        assert!(self.active.insert(chat, book).is_none());
        true
    }

    pub(crate) fn end(&self, chat: ChatNo) -> Pos {
        self.active[&chat].need.end
    }

    pub(crate) fn pass(&self, chat: ChatNo) -> Rows {
        self.active[&chat].need.pass
    }

    /// Check the whole group against the unpromised balance before
    /// assigning a single page. A refused draft reuses its own rows.
    pub(crate) fn grow(&mut self, writers: &[(ChatNo, Rows)]) -> bool {
        if self.shelves[COMMON].cells.is_empty() {
            return true;
        }
        let through = |b: &Book, rows: Rows| count(b.through.plus(rows).0);
        let extra: usize = writers.iter().map(|&(chat, rows)| {
            let b = &self.active[&chat];
            through(b, rows).saturating_sub(b.need.total[COMMON])
        }).sum();
        if extra > self.spare(COMMON) {
            return false;
        }
        for &(chat, rows) in writers {
            let b = self.active.get_mut(&chat).unwrap();
            b.need.total[COMMON] = b.need.total[COMMON].max(through(b, rows));
        }
        true
    }

    pub(crate) fn issue(&mut self, chat: ChatNo, to: Pos) -> Tables {
        let mut book = self.active.remove(&chat).unwrap();
        let mut out = Tables::default();
        for (k, target) in [&mut out.common, &mut out.window].into_iter().enumerate() {
            if book.need.total[k] == 0 {
                continue;
            }
            let line = &mut book.lines[k];
            let bound = to.max(line.read_only);
            let held = line.pages.len();
            while line.end() < count(bound.0) {
                line.pages.push_back(self.take(k));
            }
            // Reclaimed pages can come off the stack backwards. Put only fresh
            // pages in address order so the store can copy a run in one go.
            if self.store.is_some() && line.pages.len() > held + 1 {
                line.pages.make_contiguous()[held..].sort_unstable_by_key(|no| no.0);
            }
            assert!(line.pages.len() <= book.need.total[k], "pass exceeds its page reservation");
            *target = line.issue();
        }
        self.active.insert(chat, book);
        out
    }

    /// The cards have compacted the accepted path. Never publish rejected
    /// rows, or the final sampled word (it is the input to the next round).
    pub(crate) fn accept(&mut self, r: &Running, ending: bool) {
        let mut book = self.active.remove(&r.chat.no).unwrap();
        let prompt = &r.chat.ask.question.prompt;
        if !ending && let Some(index) = self.copies.get_mut(&r.chat.no) {
            let answer = match &r.doing {
                crate::chat::Doing::Writing { answer, .. } => &answer[..],
                crate::chat::Doing::Reading => &[],
                _ => unreachable!("missing first word"),
            };
            index.learn(crate::copies::Text(&prompt[..prompt.len().min(r.done.0 as usize)], answer));
        }
        let word = |i: usize| {
            if i < prompt.len() {
                prompt[i]
            } else {
                let crate::chat::Doing::Writing { answer, .. } = &r.doing else { panic!("row past prompt") };
                answer[i - prompt.len()]
            }
        };
        let last = if ending { r.done.0.div_ceil(PAGE) } else { r.done.0 / PAGE };
        for page in book.pages..last {
            let begin = page * PAGE;
            let end = begin.saturating_add(PAGE).min(r.done.0);
            let mut words = [Word(0); PAGE as usize];
            let count = (end - begin) as usize;
            words.iter_mut().zip(begin as usize..end as usize).for_each(|(to, i)| *to = word(i));
            let asked = prompt.len().saturating_sub(begin as usize).min(count);
            let pictures = r.chat.ask.question.more.as_ref().map_or(&[][..], |m| &m.pictures);
            let id = self.tree.grow(book.tip, &words[..count], asked, pictures).expect("unbound picture word");
            if book.tip != ROOT {
                self.tree.get_mut(&book.tip).unwrap().tips -= 1;
            }
            let node = self.tree.get_mut(&id).unwrap();
            node.tips += 1;
            book.tip = id;
            for (k, line) in book.lines.iter().enumerate() {
                let Some(no) = line.at(page as usize) else { continue };
                if line.valid_from.0 > begin || node.pages[k].is_some() {
                    continue;
                }
                let cell = &mut self.shelves[k].cells[no.0 as usize];
                // A reader can pass through the middle of a shared, full page.
                if cell.node.is_none() {
                    node.pages[k] = Some(no);
                    cell.node = Some(id);
                }
            }
        }
        book.pages = last.max(book.pages);
        book.through = r.done;
        if !r.reads() {
            book.need.total[WINDOW] = book.need.base;
        }
        for (k, line) in book.lines.iter_mut().enumerate() {
            // The producer's completed prefix is just as immutable as a
            // follower's. Rejected drafts alone may be overwritten.
            line.read_only = line.read_only.max(r.done);
            let shelf = &mut self.shelves[k];
            shelf.clock += 1;
            if let Some(no) = line.fork.take() {
                shelf.release(no);
            }
            if k == WINDOW && self.back != 0 {
                let low = (r.done.0.saturating_sub(self.back) / PAGE) as usize;
                while line.first < low {
                    shelf.release(line.pages.pop_front().expect("missing window page"));
                    line.first += 1;
                }
            }
        }
        // The next turn of this chat mostly leaves out what the answer thought first, and then it shares the question and not a word more. A window saved at the end of the
        // answer does not reach back so far.
        if !ending && self.back != 0 && r.done == Pos::of(prompt.len()) && book.tip != ROOT {
            self.queue_save(book.tip);
        }
        self.active.insert(r.chat.no, book);
    }

    /// An in-flight cancellation keeps only the rows of earlier completions.
    pub(crate) fn release(&mut self, chat: ChatNo) -> Pos {
        let book = self.active.remove(&chat).unwrap();
        for (k, line) in book.lines.into_iter().enumerate() {
            let shelf = &mut self.shelves[k];
            shelf.clock += 1;
            for no in line.pages.into_iter().chain(line.fork) {
                shelf.release(no);
            }
        }
        if book.tip != ROOT {
            if book.through > Pos::ZERO {
                self.queue_save(book.tip);
            }
            self.tree.get_mut(&book.tip).unwrap().tips -= 1;
            self.prune(book.tip);
        }
        book.through
    }
}
