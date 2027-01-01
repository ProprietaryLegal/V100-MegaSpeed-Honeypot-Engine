// SPDX-License-Identifier: Apache-2.0
//! The words of every page somebody may go on from, each page below the one before it in its text. A node has a higher number than its parent, and no number comes twice.
//! Numbers that follow each other lie side by side in memory, so whoever walks down a long text goes from neighbour to neighbour: 8,000 pages of a conversation of 128,000
//! words in a tenth of a millisecond.
use crate::{PAGE, PageNo, Word, pictures, shared};
use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::{Bound, Deref, Index};

pub(super) const ROOT: usize = 0;

/// The words of a page, or of the last part of one.
#[derive(Clone, Copy)]
pub(super) struct Block {
    words: [Word; PAGE as usize],
    count: u8,
}

impl Block {
    fn of(words: &[Word]) -> Self {
        let mut all = [Word(0); PAGE as usize];
        all[..words.len()].copy_from_slice(words);
        Self { words: all, count: words.len() as u8 }
    }
}

impl Deref for Block {
    type Target = [Word];
    fn deref(&self) -> &[Word] {
        &self.words[..usize::from(self.count)]
    }
}

impl Borrow<[Word]> for Block {
    fn borrow(&self) -> &[Word] {
        self
    }
}

impl PartialEq for Block {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl Eq for Block {}
impl PartialOrd for Block {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Block {
    fn cmp(&self, other: &Self) -> Ordering {
        (**self).cmp(&**other)
    }
}
impl fmt::Debug for Block {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
pub(super) struct Node {
    pub(super) words: Block,
    pub(super) parent: usize,
    children: Children,
    pub(super) pages: [Option<PageNo>; 2],
    /// Picture numbers referenced by `words`. None for text-only pages.
    pictures: Option<Box<pictures::Held>>,
    /// Running chats extending this path, including paths with no common pool.
    pub(super) tips: u16,
    /// So many of the words, from the first on, stood in a question. Those behind them are an answer.
    pub(super) asked: u8,
}

const _: () = assert!(std::mem::size_of::<Option<Node>>() <= 136);

/// Most pages of a text have one page behind them.
#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
enum Children {
    None,
    One(usize),
    Many(BTreeMap<Block, usize>),
}

impl Node {
    pub(super) fn is_leaf(&self) -> bool {
        matches!(self.children, Children::None)
    }

    pub(super) fn pictures(&self) -> Option<&pictures::Held> {
        self.pictures.as_deref()
    }

    fn question(&self) -> &[Word] {
        &self.words[..usize::from(self.asked)]
    }
}

/// So many nodes lie side by side.
const ROW: usize = 64;

#[derive(Clone)]
struct Row {
    nodes: [Option<Node>; ROW],
    live: usize,
}

#[derive(Default)]
struct RowHash(u64);

impl Hasher for RowHash {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.0 = (v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type Rows = HashMap<usize, Box<Row>, BuildHasherDefault<RowHash>>;

#[derive(Clone)]
pub(super) struct Tree {
    root: Node,
    rows: Rows,
    spare: Option<Box<Row>>,
    last: usize,
}

impl Tree {
    pub(super) fn new() -> Self {
        Self {
            root: Node { words: Block::of(&[]), parent: ROOT, children: Children::None, pages: [None; 2], pictures: None, tips: 0, asked: 0 },
            rows: Rows::default(),
            spare: None,
            last: ROOT,
        }
    }

    pub(super) fn get(&self, id: &usize) -> Option<&Node> {
        if *id == ROOT {
            return Some(&self.root);
        }
        self.rows.get(&(id / ROW))?.nodes[id % ROW].as_ref()
    }

    pub(super) fn get_mut(&mut self, id: &usize) -> Option<&mut Node> {
        if *id == ROOT {
            return Some(&mut self.root);
        }
        self.rows.get_mut(&(id / ROW))?.nodes[id % ROW].as_mut()
    }

    pub(super) fn contains_key(&self, id: &usize) -> bool {
        self.get(id).is_some()
    }

    /// The page with exactly these words behind `parent`.
    pub(super) fn child(&self, parent: usize, words: &[Word]) -> Option<usize> {
        match &self[&parent].children {
            Children::None => None,
            Children::One(id) => (*self[id].words == *words).then_some(*id),
            Children::Many(all) => all.get(words).copied(),
        }
    }

    /// Of the pages behind `parent` that are `usable` one that has the most of these words, from the first on, and how many.
    pub(super) fn nearest(&self, parent: usize, words: &[Word], usable: impl Fn(usize, &Node) -> bool) -> (usize, u32) {
        let fit = |id: usize| {
            let node = &self[&id];
            usable(id, node).then(|| (id, shared(&node.words, words) as u32))
        };
        let best = match &self[&parent].children {
            Children::None => None,
            Children::One(id) => fit(*id),
            // In their order those that share more words with these stand closer to them.
            Children::Many(all) => {
                let below = all.range::<[Word], _>((Bound::Unbounded, Bound::Excluded(words))).rev().find_map(|(_, id)| fit(*id));
                let above = all.range::<[Word], _>((Bound::Included(words), Bound::Unbounded)).find_map(|(_, id)| fit(*id));
                below.into_iter().chain(above).max_by_key(|&(_, same)| same)
            }
        };
        best.unwrap_or((ROOT, 0))
    }

    /// The page with these words behind `parent`: the one that is there, or a new one. `asked`: so many of them stand in a question.
    pub(super) fn grow<T: AsRef<pictures::Number>>(&mut self, parent: usize, words: &[Word], asked: usize, pictures: &[T]) -> Result<usize, &'static str> {
        let asked = asked as u8;
        if let Some(id) = self.child(parent, words) {
            let node = self.get_mut(&id).expect("found just now");
            node.asked = node.asked.max(asked);
            return Ok(id);
        }
        let held = pictures::Held::for_words(words, pictures)?;
        let pictures = (!held.is_empty()).then(|| Box::new(held));
        self.last += 1;
        let (id, words) = (self.last, Block::of(words));
        let first = if let Children::One(other) = self[&parent].children { Some((self[&other].words, other)) } else { None };
        let siblings = &mut self.get_mut(&parent).expect("looked at just now").children;
        match siblings {
            Children::None => *siblings = Children::One(id),
            Children::One(_) => *siblings = Children::Many(first.into_iter().chain([(words, id)]).collect()),
            Children::Many(all) => assert!(all.insert(words, id).is_none()),
        }
        let spare = &mut self.spare;
        let row = self.rows.entry(id / ROW).or_insert_with(|| {
            spare.take().unwrap_or_else(|| Box::new(Row { nodes: [const { None }; ROW], live: 0 }))
        });
        row.nodes[id % ROW] = Some(Node { words, parent, children: Children::None, pages: [None; 2], pictures, tips: 0, asked });
        row.live += 1;
        Ok(id)
    }

    /// A question goes on behind this page, so all words up to here stand in it.
    pub(super) fn asked_through(&mut self, mut id: usize) {
        while id != ROOT {
            let node = self.get_mut(&id).expect("a parent outlives its children");
            if node.asked == node.words.count {
                break; // and so are all in front of it
            }
            node.asked = node.words.count;
            id = node.parent;
        }
    }

    fn behind(&self, parent: usize) -> impl Iterator<Item = &Node> {
        let (one, many) = match &self[&parent].children {
            Children::None => (None, None),
            Children::One(id) => (Some(id), None),
            Children::Many(all) => (None, Some(all.values())),
        };
        one.into_iter().chain(many.into_iter().flatten()).map(|id| &self[id])
    }

    /// Whether a question goes on behind the words that this page has of one, be it behind this page or in another that begins like it.
    pub(super) fn asked_on(&self, id: usize) -> bool {
        let page = &self[&id];
        let part = page.question();
        part.len() == PAGE as usize && self.behind(id).any(|next| next.asked > 0)
            || self.behind(page.parent).any(|other| other.asked > page.asked && other.words.starts_with(part))
    }

    /// Whether two questions are the same up to the end of this page and not behind it.
    pub(super) fn questions_part(&self, id: usize) -> bool {
        let Children::Many(_) = self[&id].children else { return false };
        let longest = self.behind(id).map(Node::question).max_by_key(|part| part.len()).expect("many");
        self.behind(id).any(|next| !longest.starts_with(next.question()))
    }

    /// Takes away a page that has none behind it. The one before it.
    pub(super) fn cut(&mut self, id: usize) -> usize {
        assert_ne!(id, ROOT);
        let row_no = id / ROW;
        let slot = self.rows.get_mut(&row_no).expect("a node's row");
        let old = slot.nodes[id % ROW].take().expect("a node that is there");
        slot.live -= 1;
        assert!(old.is_leaf(), "a page with others behind it is cut");
        if slot.live == 0 {
            let empty = self.rows.remove(&row_no).expect("just found");
            if self.spare.is_none() {
                self.spare = Some(empty);
            }
            if self.rows.capacity() > 32 && self.rows.len() * 8 < self.rows.capacity() {
                self.rows.shrink_to(self.rows.len() * 2);
            }
        }
        let siblings = &mut self.get_mut(&old.parent).expect("a parent outlives its children").children;
        let found = match siblings {
            Children::None => None,
            Children::One(one) => Some(*one),
            Children::Many(all) => all.remove(&*old.words),
        };
        assert_eq!(found, Some(id), "a page that is not behind its parent");
        let left = if let Children::Many(all) = siblings { all.first_key_value().filter(|_| all.len() == 1).map(|(_, id)| *id) } else { None };
        match (&*siblings, left) {
            (Children::Many(_), None) => (),
            (_, None) => *siblings = Children::None,
            (_, Some(one)) => *siblings = Children::One(one),
        }
        old.parent
    }
}

impl Index<&usize> for Tree {
    type Output = Node;
    fn index(&self, id: &usize) -> &Node {
        self.get(id).unwrap_or_else(|| panic!("no node {id}"))
    }
}

impl Tree {
    /// All nodes and their numbers, the lowest first.
    fn iter(&self) -> impl Iterator<Item = (usize, &Node)> {
        let mut rows: Vec<(usize, &Row)> = self.rows.iter().map(|(&k, r)| (k, &**r)).collect();
        rows.sort_unstable_by_key(|&(k, _)| k);
        let nodes = rows.into_iter().flat_map(|(k, row)| {
            row.nodes.iter().enumerate().filter_map(move |(i, node)| Some((k * ROW + i, node.as_ref()?)))
        });
        std::iter::once((ROOT, &self.root)).chain(nodes)
    }
}

impl fmt::Debug for Tree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::Hash;

    impl Hash for Block {
        fn hash<H: Hasher>(&self, state: &mut H) {
            (**self).hash(state);
        }
    }
    impl Hash for Tree {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.last.hash(state);
            self.iter().for_each(|one| one.hash(state));
        }
    }
    impl Tree {
        pub(in crate::pages) fn all(&self) -> impl Iterator<Item = (usize, &Node)> {
            self.iter()
        }
        pub(in crate::pages) fn all_mut(&mut self) -> impl Iterator<Item = &mut Node> {
            std::iter::once(&mut self.root).chain(self.rows.values_mut().flat_map(|row| row.nodes.iter_mut().flatten()))
        }
    }

    /// Pages in the plainest form there is: a list of (number, parent, words), looked through from end to end.
    #[derive(Default)]
    struct Plain(Vec<(usize, usize, Vec<Word>)>);

    /// MINSTD, so that every run is the same.
    fn dice(seed: &mut u64) -> u64 {
        *seed = *seed * 48_271 % 0x7fff_ffff;
        *seed
    }

    #[test]
    fn a_tree_does_what_a_plain_list_does() {
        let (mut seed, mut tree, mut plain, mut last) = (1, Tree::new(), Plain::default(), 0);
        let mut most = 0;
        for step in 0..40_000 {
            let roll = |seed: &mut u64, n: usize| dice(seed) as usize % n;
            // Few words and short pages, so that many share a beginning; now and then a full page.
            let length = if roll(&mut seed, 4) == 0 { 16 } else { 1 + roll(&mut seed, 3) };
            let words: Vec<_> = (0..length).map(|_| Word(roll(&mut seed, 3) as u32)).collect();
            let parent = if plain.0.is_empty() || roll(&mut seed, 3) == 0 { ROOT } else { plain.0[roll(&mut seed, plain.0.len())].0 };
            let behind = |parent: usize| plain.0.iter().filter(move |one| one.1 == parent);
            let exact = behind(parent).find(|one| one.2 == words).map(|one| one.0);
            assert_eq!(tree.child(parent, &words), exact, "step {step}");
            // every third page cannot be used
            let usable = |id: usize| id % 3 != 0;
            let same = |one: &Vec<Word>| one.iter().zip(&words).take_while(|(a, b)| a == b).count();
            let best = behind(parent).filter(|one| usable(one.0)).map(|one| same(&one.2)).max();
            let (id, found) = tree.nearest(parent, &words, |id, node| {
                assert_eq!(node.parent, parent);
                usable(id)
            });
            assert_eq!(found as usize, best.unwrap_or(0), "step {step}");
            if best.is_some() {
                let one = plain.0.iter().find(|one| one.0 == id).expect("a page that is there");
                assert!(usable(id) && one.1 == parent && same(&one.2) == found as usize);
            }
            let leaf = plain.0.iter().map(|one| one.0).filter(|id| behind(*id).next().is_none()).nth(roll(&mut seed, 5));
            // more is cut than grows in every other stretch, down to nothing
            if step / 500 % 2 == 1 && let Some(leaf) = leaf {
                assert!(tree[&leaf].is_leaf());
                let at = plain.0.iter().position(|one| one.0 == leaf).unwrap();
                assert_eq!(tree.cut(leaf), plain.0.remove(at).1);
                assert!(!tree.contains_key(&leaf));
            } else {
                let grown = tree.grow(parent, &words, 0, &[] as &[pictures::Number]).unwrap();
                if exact.is_none() {
                    last += 1;
                    plain.0.push((last, parent, words));
                }
                assert_eq!(grown, exact.unwrap_or(last), "a number is given once");
            }
            most = most.max(plain.0.len());
            if step % 100 == 0 {
                assert!(tree.iter().skip(1).map(|(id, node)| (id, node.parent, node.words.to_vec())).eq(plain.0.iter().cloned()));
                for (id, node) in tree.iter() {
                    let mut behind: Vec<_> = plain.0.iter().filter(|one| one.1 == id).map(|one| &one.2[..]).collect();
                    behind.sort();
                    assert_eq!(node.is_leaf(), behind.is_empty());
                    assert!(tree.behind(id).map(|node| &*node.words).eq(behind));
                }
            }
        }
        assert!(most > 3 * ROW, "at most {most} pages at a time");
        assert!(tree.rows.len() < 40 && tree.rows.capacity() <= 128 && tree.last / ROW > 100, "rows whose pages are gone are given back: {} live, {} capacity, last row {}", tree.rows.len(), tree.rows.capacity(), tree.last / ROW);
    }
    /// Every page of a few hundred texts, asked what the texts themselves say.
    #[test]
    fn a_tree_knows_where_questions_end_and_part() {
        let mut seed = 1;
        let mut roll = move |n: usize| dice(&mut seed) as usize % n;
        let (mut on, mut parted) = ([0; 2], [0; 2]);
        for _ in 0..200 {
            // Each text begins like one before it: a next turn, an edit, another question on the same document. So many of its words are the question.
            let (mut tree, mut texts): (_, Vec<(Vec<Word>, usize)>) = (Tree::new(), vec![]);
            for _ in 0..1 + roll(7) {
                let mut words = if texts.is_empty() { vec![] } else { texts[roll(texts.len())].0.clone() };
                words.truncate(roll(words.len() + 1));
                words.extend((0..1 + roll(40)).map(|_| Word(roll(2) as u32)));
                let question = 1 + roll(words.len());
                texts.push((words, question));
            }
            for (words, question) in &texts {
                words.chunks(PAGE as usize).enumerate().fold(ROOT, |parent, (k, page)| {
                    tree.grow(parent, page, question.saturating_sub(k * PAGE as usize).min(page.len()), &[] as &[pictures::Number]).unwrap()
                });
            }
            let questions: Vec<&[Word]> = texts.iter().map(|(words, question)| &words[..*question]).collect();
            for (words, _) in &texts {
                let mut id = ROOT;
                for (k, page) in words.chunks(PAGE as usize).enumerate() {
                    let (begin, end) = (k * PAGE as usize, k * PAGE as usize + page.len());
                    id = tree.child(id, page).expect("a page of a text");
                    // So far the questions go in those texts that have this very page.
                    let same = texts.iter().filter(|(text, _)| text.starts_with(&words[..begin]) && text[begin..].chunks(PAGE as usize).next() == Some(page));
                    let asked = same.map(|(_, question)| (*question).clamp(begin, end)).max().expect("this one");
                    assert_eq!(begin + usize::from(tree[&id].asked), asked);
                    let goes_on = questions.iter().any(|q| q.len() > asked && q.starts_with(&words[..asked]));
                    assert_eq!(tree.asked_on(id), goes_on, "page {k} of {words:?}: {questions:?}");
                    let rests: Vec<_> = questions.iter().filter(|q| page.len() == PAGE as usize && q.starts_with(&words[..end])).map(|q| &q[end..q.len().min(end + PAGE as usize)]).collect();
                    let part = rests.iter().any(|a| rests.iter().any(|b| !a.starts_with(b) && !b.starts_with(a)));
                    assert_eq!(tree.questions_part(id), part, "page {k} of {words:?}: {questions:?}");
                    on[usize::from(goes_on)] += 1;
                    parted[usize::from(part)] += 1;
                }
            }
        }
        assert!(on.into_iter().chain(parted).all(|n| n > 100), "{on:?}, {parted:?}");
    }

    /// A shared system-prompt page in row 0 stays live for the lifetime of a server.
    /// Five million transient pages behind it must keep row storage O(live) and complete well under 10 seconds.
    #[test]
    fn finding_5_tree_rows_grow_forever_behind_shared_prefix() {
        use std::time::Instant;
        let start = Instant::now();
        let mut tree = Tree::new();
        let system_prompt = [Word(42); PAGE as usize];
        let shared_root = tree.grow(ROOT, &system_prompt, PAGE as usize, &[] as &[pictures::Number]).unwrap();
        for chat in 0..5_000_000u32 {
            let mut page = [Word(0); PAGE as usize];
            page[0] = Word(1000 + chat);
            let leaf = tree.grow(shared_root, &page, PAGE as usize, &[] as &[pictures::Number]).unwrap();
            tree.cut(leaf);
        }
        let elapsed = start.elapsed();
        let live_nodes = tree.iter().count() - 1;
        assert_eq!(live_nodes, 1, "only the shared system-prompt page remains live");
        assert_eq!(tree.rows.len(), 1, "only row 0 should remain live");
        assert!(
            tree.rows.capacity() <= 32,
            "tree.rows capacity grew to {} with only {live_nodes} live page behind a shared system prompt",
            tree.rows.capacity(),
        );
        assert!(elapsed.as_secs_f64() < 10.0, "5,000,000 pages behind a shared prefix took {elapsed:?} (limit 10 s)");
        // A transient burst of 500 concurrent rows must also shrink back once cut.
        let mut burst = Vec::with_capacity(500 * ROW);
        let mut cur = shared_root;
        for i in 0..(500 * ROW) as u32 {
            let mut page = [Word(0); PAGE as usize];
            page[0] = Word(10_000_000 + i);
            cur = tree.grow(cur, &page, PAGE as usize, &[] as &[pictures::Number]).unwrap();
            burst.push(cur);
        }
        assert!(tree.rows.len() >= 500);
        for leaf in burst.into_iter().rev() {
            tree.cut(leaf);
        }
        assert_eq!(tree.rows.len(), 1);
        assert!(tree.rows.capacity() <= 32, "capacity did not shrink after burst: {}", tree.rows.capacity());
    }
}
