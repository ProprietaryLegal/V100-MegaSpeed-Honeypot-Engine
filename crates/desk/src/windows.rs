// SPDX-License-Identifier: Apache-2.0
//! Which windows are given up when the next pass needs their pages. A start needs every window row in front of it, so what counts is where somebody will go on: at the end
//! of a text or of its last question, and where two questions part. RULES.md, "What goes first".
use super::*;

/// What a window page is good for, the least first. The number says since when it, or the place behind it, rests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Rank {
    /// No start needs it.
    Useless,
    /// A start inside a text needs it, as after an edit.
    Middle(u64),
    /// A place where somebody will go on needs it.
    Place(u64),
}

/// A window page of the tree, as the way down to it says.
struct Seen {
    /// The one before it, if a start can need both.
    above: Option<usize>,
    rows: u32,
    /// So many rows end here without a gap, no more than a start needs.
    run: u32,
    left: bool,
    place: bool,
}

impl Books {
    /// Whether nobody comes back to the answer that this page belongs to, since the question in front of it was asked on elsewhere. `known`: what was found out already.
    fn left(&self, mut id: usize, known: impl Fn(usize) -> Option<bool>) -> bool {
        loop {
            let node = &self.tree[&id];
            if self.tree.asked_on(id) {
                return true;
            }
            // Behind a gap the way up goes on without windows.
            match known(node.parent) {
                _ if node.asked > 0 || node.parent == ROOT => return false,
                Some(left) => return left,
                None => id = node.parent,
            }
        }
    }

    /// Every window page at rest and what it is good for. Children have higher numbers than their parents: one way through all sees each page behind those above it.
    fn ranks(&self) -> Vec<(Rank, usize, PageNo)> {
        let shelf = &self.shelves[WINDOW];
        let mut there: Vec<_> = shelf.cells.iter().zip(0..).filter_map(|(cell, no)| Some((cell.node?, PageNo(no)))).collect();
        there.sort_unstable();
        let commons = !self.shelves[COMMON].cells.is_empty();
        let mut seen: Vec<Seen> = Vec::with_capacity(there.len());
        for (i, &(id, _)) in there.iter().enumerate() {
            let node = &self.tree[&id];
            // Mostly the page before it.
            let find = |id: usize| i.checked_sub(1).filter(|&k| there[k].0 == id).or_else(|| there[..i].binary_search_by_key(&id, |one| one.0).ok());
            let parent = find(node.parent);
            let left = self.left(id, |id| Some(seen[find(id)?].left));
            let place = !left && (node.asked > 0 || node.is_leaf()) || self.tree.questions_part(id);
            let whole = !commons || node.pages[COMMON].is_some();
            let above = parent.filter(|&k| whole && seen[k].run > 0);
            let rows = node.words.len() as u32;
            let run = match above {
                _ if !whole => 0,
                _ if node.parent == ROOT => self.back,
                above => self.back.min(rows + above.map_or(0, |k| seen[k].run)),
            };
            seen.push(Seen { above, rows, run, left, place });
        }
        let since = |i: usize| shelf.idle.since(there[i].1);
        let mut ranks = vec![Rank::Useless; there.len()];
        for (i, page) in seen.iter().enumerate().rev() {
            let starts = page.run == self.back;
            if starts || ranks[i] > Rank::Useless {
                ranks[i] = ranks[i].max(Rank::Middle(since(i).unwrap_or(u64::MAX)));
                if let Some(k) = page.above {
                    ranks[k] = ranks[k].max(Rank::Middle(0));
                }
            }
            if starts && page.place {
                let place = Rank::Place(since(i).unwrap_or(u64::MAX));
                ranks[i] = ranks[i].max(place);
                // A start behind the first row of this page needs a window less that row in front of the page.
                let (mut above, mut rows) = (page.above, self.back - 1);
                while let Some(k) = above.filter(|_| rows > 0) {
                    ranks[k] = ranks[k].max(place);
                    rows = rows.saturating_sub(seen[k].rows);
                    above = seen[k].above;
                }
            }
        }
        (0..there.len()).filter(|&i| since(i).is_some()).map(|i| (ranks[i], there[i].0, there[i].1)).collect()
    }

    /// So many pages are to be free before a pass begins: what the largest takes, and some rounds of the writers.
    fn wanted(&self) -> usize {
        const ROUNDS: usize = 64;
        (self.pass_pages + ROUNDS).min(self.shelves[WINDOW].cells.len() / 8).max(1)
    }

    /// Gives up windows ahead of time, so that the next pass finds its pages free. For while the cards work: to look through a large pool takes the host a good part of a
    /// millisecond, and the cards would wait for that.
    pub(crate) fn tidy(&mut self) -> bool {
        if self.shelves[WINDOW].free.len() < self.wanted() && self.shelves[WINDOW].idle.len() > 1 {
            self.reclaim_windows();
            return true;
        }
        false
    }

    /// Whatever has the same rank goes together: with one page of its window a place has lost all.
    pub(super) fn reclaim_windows(&mut self) {
        let mut resting = self.ranks();
        let missing = self.wanted().saturating_sub(self.shelves[WINDOW].free.len()).clamp(1, resting.len());
        let last = resting.select_nth_unstable(missing - 1).1.0;
        for (_, id, no) in resting.into_iter().filter(|(rank, ..)| *rank <= last) {
            let shelf = &mut self.shelves[WINDOW];
            assert!(shelf.idle.remove(no), "a page in use is given up");
            assert_eq!(shelf.cells[no.0 as usize].node.take(), Some(id));
            shelf.free.push(no);
            self.given_away(WINDOW, no);
            assert_eq!(self.tree.get_mut(&id).unwrap().pages[WINDOW].take(), Some(no));
            self.prune(id);
        }
    }
}
