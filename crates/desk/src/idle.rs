// SPDX-License-Identifier: Apache-2.0
//! The pages nobody uses, in the order in which they are given up: who has rested longest goes first, and of those that came to rest together the last of its text. A chat
//! takes thousands of them back at once and gives them up again, so each knows its neighbours, and nothing is searched.
use crate::PageNo;
use std::cmp::Reverse;
use std::fmt;

#[derive(Clone, Copy)]
struct Link {
    age: u64,
    node: usize,
    before: Option<PageNo>,
    behind: Option<PageNo>,
}

#[derive(Clone)]
pub(super) struct Idle {
    /// By page; none while somebody uses it, or while nothing stands on it.
    links: Vec<Option<Link>>,
    first: Option<PageNo>,
    last: Option<PageNo>,
    /// The one that came last, or its neighbour if it is gone. The next one's place is mostly beside it.
    near: Option<PageNo>,
    count: usize,
}

impl Idle {
    pub(super) fn new(pages: u32) -> Self {
        Self { links: vec![None; pages as usize], first: None, last: None, near: None, count: 0 }
    }

    pub(super) fn len(&self) -> usize {
        self.count
    }

    fn link(&self, no: PageNo) -> &Link {
        self.links[no.0 as usize].as_ref().expect("a page that rests")
    }

    fn link_mut(&mut self, no: PageNo) -> &mut Link {
        self.links[no.0 as usize].as_mut().expect("a page that rests")
    }

    /// When it came to rest; none while somebody uses it.
    pub(super) fn since(&self, no: PageNo) -> Option<u64> {
        self.links[no.0 as usize].as_ref().map(|link| link.age)
    }

    fn key(&self, no: PageNo) -> (u64, Reverse<usize>) {
        let link = self.link(no);
        (link.age, Reverse(link.node))
    }

    /// The one after `before`; the first of all after nobody.
    fn after(&self, before: Option<PageNo>) -> Option<PageNo> {
        before.map_or(self.first, |no| self.link(no).behind)
    }

    /// `age`: when it came to rest. `node`: its place in the tree, higher for what stands further down in a text.
    pub(super) fn insert(&mut self, age: u64, node: usize, no: PageNo) {
        assert!(self.links[no.0 as usize].is_none(), "{no:?} rests already");
        let key = (age, Reverse(node));
        let mut before = self.last;
        if before.is_some_and(|last| self.key(last) > key) {
            before = self.near;
            while let Some(one) = before.filter(|one| self.key(*one) > key) {
                before = self.link(one).before;
            }
            while let Some(one) = self.after(before).filter(|one| self.key(*one) < key) {
                before = Some(one);
            }
        }
        let behind = self.after(before);
        self.near = Some(no);
        self.links[no.0 as usize] = Some(Link { age, node, before, behind });
        match before {
            Some(before) => self.link_mut(before).behind = Some(no),
            None => self.first = Some(no),
        }
        match behind {
            Some(behind) => self.link_mut(behind).before = Some(no),
            None => self.last = Some(no),
        }
        self.count += 1;
    }

    /// False if it did not rest.
    pub(super) fn remove(&mut self, no: PageNo) -> bool {
        let Some(Link { before, behind, .. }) = self.links[no.0 as usize].take() else { return false };
        match before {
            Some(before) => self.link_mut(before).behind = behind,
            None => self.first = behind,
        }
        match behind {
            Some(behind) => self.link_mut(behind).before = before,
            None => self.last = before,
        }
        if self.near == Some(no) {
            self.near = before.or(behind);
        }
        self.count -= 1;
        true
    }

    pub(super) fn pop_first(&mut self) -> Option<PageNo> {
        let first = self.first?;
        self.remove(first);
        Some(first)
    }

    /// In their order: when each came to rest, its place in the tree, the page.
    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, Reverse<usize>, PageNo)> {
        std::iter::successors(self.first, |no| self.link(*no).behind).map(|no| {
            let link = self.link(no);
            (link.age, Reverse(link.node), no)
        })
    }
}

impl fmt::Debug for Idle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::hash::{Hash, Hasher};

    impl Hash for Idle {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.iter().for_each(|one| one.hash(state));
        }
    }

    /// Against a set that sorts by the same three numbers.
    #[test]
    fn the_order_is_that_of_a_sorted_set() {
        const PAGES: usize = 50;
        let (mut idle, mut sorted) = (Idle::new(PAGES as u32), BTreeSet::new());
        // MINSTD, so that every run is the same
        let mut seed = 1u64;
        let mut roll = |n: usize| {
            seed = seed * 48_271 % 0x7fff_ffff;
            seed as usize % n
        };
        let (mut age, mut most, mut empty) = (3, 0, 0);
        for step in 0..100_000 {
            let no = PageNo(roll(PAGES) as u32);
            let there = sorted.iter().find(|(_, _, page)| *page == no).copied();
            match roll(8) {
                0 => age += 1,
                1 => assert_eq!(idle.pop_first(), sorted.pop_first().map(|(_, _, page)| page), "step {step}"),
                // in stretches: mostly in, mostly out
                k if (k < 6) == (step / 200 % 2 == 0) => {
                    if there.is_none() {
                        let node = roll(1000) * PAGES + no.0 as usize; // no two pages stand on one node
                        let age = age - roll(2) as u64 * roll(3) as u64; // mostly the latest, but the order does not hang on that
                        idle.insert(age, node, no);
                        sorted.insert((age, Reverse(node), no));
                    }
                }
                _ => {
                    assert_eq!(idle.remove(no), there.is_some(), "step {step}");
                    there.map(|one| sorted.remove(&one));
                }
            }
            most = most.max(idle.len());
            empty += u32::from(idle.len() == 0);
            assert_eq!(idle.len(), sorted.len());
            assert!(idle.iter().eq(sorted.iter().copied()), "step {step}: {idle:?}, {sorted:?}");
        }
        assert!(most > PAGES / 2 && empty > 10, "at most {most} pages rested, none {empty} times");
    }

    /// A long text gives its pages up from the front to the end, and the store brings some of another back while they rest. No page looks for its place among all.
    #[test]
    fn a_text_finds_its_place_without_a_search() {
        const LONG: u32 = 200_000;
        let mut idle = Idle::new(2 * LONG);
        let began = std::time::Instant::now();
        (0..LONG).for_each(|i| idle.insert(1, (LONG + i) as usize, PageNo(i)));
        (0..LONG).for_each(|i| idle.insert(1, i as usize, PageNo(LONG + i)));
        // a step of the way to each place costs a nanosecond at the very least: 20 seconds if each went past the first text
        assert!(began.elapsed().as_secs() < 5, "{:?}", began.elapsed());
        assert!(idle.iter().map(|(_, Reverse(node), _)| node).eq((0..2 * LONG as usize).rev()));
    }
}
