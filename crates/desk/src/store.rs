// SPDX-License-Identifier: Apache-2.0
//! A saved set is a complete start. Its common prefix and overlapping
//! windows share host blocks. The word tree stays with Books. A chat has two
//! if its model has windows: where its question ended and where its answer did.
use super::*;

#[cfg(test)]
#[path = "store_walk.rs"]
mod store_walk;

#[path = "checkpoint.rs"]
mod checkpoint;

type Key = (usize, usize); // pool and node in the exact word tree

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
struct Block {
    host: HostPage,
    generation: PieceNo,
    users: usize,
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
struct Saved {
    tip: usize,
    keys: Vec<Key>,
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
struct Moving {
    order: Transfer,
    nodes: Vec<usize>,
    heard: Vec<bool>,
}

impl Moving {
    fn new(piece: PieceNo, cards: u8) -> Self {
        Self { order: Transfer { piece, pages: vec![] }, nodes: vec![], heard: vec![false; cards as usize] }
    }

    fn add(&mut self, (k, id): Key, block: &Block, card: PageNo, rows: usize) {
        let pool = [Pool::Common, Pool::Window][k];
        self.nodes.push(id);
        self.order.pages.push(PageCopy { pool, card, rows: Rows(rows as u32), host: block.host, generation: block.generation });
    }
}

/// What has to come from the host for a text to go on further down than the cards have it.
pub(crate) struct Fetch {
    /// These pages of its path are on the cards.
    keep: Vec<(usize, PageNo)>,
    missing: Vec<Key>,
    /// So many of each pool that rest now would be held.
    pages: [usize; 2],
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(Hash))]
pub(super) struct Store {
    plan: StorePlan,
    free: [Vec<HostPage>; 2],
    blocks: BTreeMap<Key, Block>,
    sets: VecDeque<Saved>,
    candidates: VecDeque<usize>,
    saving: Option<Moving>,
    loading: Option<Moving>,
}

impl Store {
    fn touch(&mut self, i: usize) {
        let saved = self.sets.remove(i).unwrap();
        self.sets.push_back(saved);
    }

    /// Hold the shared blocks first, then reclaim whole old sets. No
    /// block reserved for this save can be consumed by a second save.
    fn make_room(&mut self, keys: &[Key]) -> Vec<usize> {
        let mut want = [0; 2];
        for &key in keys {
            match self.blocks.get_mut(&key) {
                Some(b) => b.users += 1,
                None => want[key.0] += 1,
            }
        }
        let mut dead = vec![];
        while (0..2).any(|k| want[k] > self.free[k].len()) {
            for key in self.sets.pop_front().expect("set larger than host pool").keys {
                let b = self.blocks.get_mut(&key).unwrap();
                b.users -= 1;
                if b.users == 0 {
                    self.free[key.0].push(self.blocks.remove(&key).unwrap().host);
                    dead.push(key.1);
                }
            }
        }
        // The next ones in address order: pages that are neighbours on both sides are one copy.
        for (free, want) in self.free.iter_mut().zip(want) {
            let rest = free.len() - want;
            free[rest..].sort_unstable_by_key(|page| std::cmp::Reverse(page.0));
        }
        dead
    }
}

impl Books {
    pub(super) fn saved(&self, pool: usize, id: usize) -> bool {
        self.store.as_ref().is_some_and(|s| {
            s.blocks.get(&(pool, id)).is_some_and(|b| s.saving.as_ref().is_none_or(|m| m.order.piece != b.generation))
        })
    }

    pub(super) fn saving_windows(&self) -> usize {
        self.store.as_ref().map_or(0, |s| s.saving.iter().chain(&s.loading)
            .flat_map(|m| &m.order.pages).filter(|p| p.pool == Pool::Window).count())
    }

    fn nothing_on_host(&self) -> bool {
        self.store.as_ref().is_none_or(|s| s.blocks.is_empty())
    }

    pub(crate) fn loading(&self) -> bool {
        self.store.as_ref().is_some_and(|s| s.loading.is_some())
    }

    /// Pages lie still while they are copied.
    pub(crate) fn copying(&self) -> bool {
        self.loading() || self.saving()
    }

    /// A copy takes room only for a moment. Whoever is here must be able to write on meanwhile.
    fn transfer_fits(&self, pages: [usize; 2]) -> bool {
        let growth = if self.shelves[COMMON].cells.is_empty() { 0 } else { self.active.values().map(|b| self.growth(b.need)).sum() };
        pages[COMMON] + growth <= self.spare(COMMON) && pages[WINDOW] <= self.spare(WINDOW)
    }

    /// No future page can be on this path once the common prefix is all in the tree.
    fn apart(r: &Running, words: &[Word], pages: u32) -> bool {
        let prompt = &r.chat.ask.question.prompt;
        let common = shared(prompt, words);
        common < prompt.len() && common <= pages as usize * PAGE as usize
    }

    /// Readers get their next pass. With only writers, wait for a cheaper
    /// fetch if they can all clear the path before their last round.
    pub(crate) fn can_fetch_beside(&self, running: &[Running], words: &[Word]) -> bool {
        if running.is_empty() || self.nothing_on_host() { return false; }
        running.iter().any(|r| !r.writes()) || running.iter().all(|r| {
            let last = self.active[&r.chat.no].need.end.0;
            Self::apart(r, words, (last - 1) / PAGE)
        })
    }

    pub(super) fn queue_save(&mut self, tip: usize) {
        if let Some(store) = &mut self.store {
            if store.candidates.back() == Some(&tip) {
                return;
            }
            // A continuous stream of writers may leave no time for saves.
            // Keep at most one candidate per available host set.
            let limit = store.plan.common.pages.max(store.plan.window.pages) as usize;
            if store.candidates.len() == limit {
                store.candidates.pop_front();
            }
            store.candidates.push_back(tip);
        }
    }

    pub(crate) fn saving(&self) -> bool {
        self.store.as_ref().is_some_and(|s| s.saving.is_some())
    }

    /// The complete common path and just the final window. Keep the
    /// preceding page too if leaving one row to draw crosses a boundary.
    fn snapshot(&self, tip: usize) -> Option<Vec<Key>> {
        let mut id = tip;
        let mut back = self.back;
        let mut keys = vec![];
        while id != ROOT {
            let node = self.tree.get(&id)?;
            let available = |k: usize| node.pages[k].is_some() || self.saved(k, id);
            if !self.shelves[COMMON].cells.is_empty() {
                if !available(COMMON) {
                    return None;
                }
                keys.push((COMMON, id));
            }
            if back != 0 {
                if !available(WINDOW) {
                    return None;
                }
                keys.push((WINDOW, id));
                let count = node.words.len() as u32;
                if back == count
                    && node.parent != ROOT
                    && keys.iter().filter(|key| key.0 == WINDOW).count() < self.store.as_ref().unwrap().plan.window.pages as usize
                    && (self.tree[&node.parent].pages[WINDOW].is_some() || self.saved(WINDOW, node.parent))
                {
                    keys.push((WINDOW, node.parent));
                }
                back = back.saturating_sub(count);
            }
            id = node.parent;
        }
        keys.reverse();
        Some(keys)
    }

    fn save(&mut self, piece: PieceNo) -> Option<Command> {
        while let Some(tip) = self.store.as_mut()?.candidates.pop_front() {
            let Some(keys) = self.snapshot(tip) else { continue };
            let mut pins = [0; 2];
            for &(k, id) in &keys {
                if self.saved(k, id) { continue; }
                // A resident already pays for a shared common page. Windows
                // may diverge, so their copy still needs a separate reservation.
                if k == WINDOW || self.shelves[k].cell(self.tree[&id].pages[k].unwrap()).users == 0 {
                    pins[k] += 1;
                }
            }
            if !self.transfer_fits(pins) {
                self.store.as_mut().unwrap().candidates.push_front(tip);
                return None;
            }
            let s = self.store.as_mut().unwrap();
            if let Some(i) = s.sets.iter().position(|set| set.tip == tip) {
                s.touch(i);
                continue;
            }
            let sizes = [s.plan.common.pages, s.plan.window.pages];
            if (0..2).any(|k| keys.iter().filter(|key| key.0 == k).count() > sizes[k] as usize) {
                continue;
            }
            let dead = s.make_room(&keys);
            let mut movement = Moving::new(piece, s.plan.cards);
            for &key @ (k, id) in &keys {
                if s.blocks.contains_key(&key) {
                    continue;
                }
                let no = self.tree[&id].pages[k].unwrap();
                self.shelves[k].pin(no);
                let block = Block { host: s.free[k].pop().unwrap(), generation: piece, users: 1 };
                movement.add(key, &block, no, self.tree[&id].words.len());
                s.blocks.insert(key, block);
            }
            s.sets.push_back(Saved { tip, keys });
            for id in dead {
                if self.tree.contains_key(&id) {
                    self.prune(id);
                }
            }
            if !movement.nodes.is_empty() {
                let order = movement.order.clone();
                self.store.as_mut().unwrap().saving = Some(movement);
                return Some(Command::SavePages(order));
            }
        }
        None
    }

    /// What of a text comes sooner from the host than the cards would read it. None if nothing does. `at`: so far it could go on without the host.
    pub(crate) fn fetch(&self, words: &[Word], need: Need, plan: &Batching, at: Pos) -> Option<Fetch> {
        let s = self.store.as_ref().filter(|s| !s.blocks.is_empty())?;
        if self.reach(words, need) <= at {
            return None;
        }
        let hit = self.lookup(words, need, true);
        let mut cost = s.plan.setup.0;
        let mut fetch = Fetch { keep: vec![], missing: vec![], pages: [0; 2] };
        for (k, first) in [(COMMON, 0), (WINDOW, hit.at.0.saturating_sub(self.back) / PAGE)] {
            if need.total[k] == 0 {
                continue;
            }
            for row in &hit.sources[first as usize..count(hit.at.0)] {
                let id = row[k];
                assert_ne!(id, ROOT);
                if let Some(no) = self.tree[&id].pages[k] {
                    if self.shelves[k].cell(no).users == 0 {
                        fetch.pages[k] += 1;
                    }
                    fetch.keep.push((k, no));
                } else {
                    fetch.missing.push((k, id));
                    fetch.pages[k] += 1;
                    cost += [s.plan.common.copy, s.plan.window.copy][k].0;
                }
            }
        }
        let read = |from: Pos| {
            let rows = words.len() as u32 - from.0;
            let pass = plan.max_read().min(need.pass).0;
            let charge = |n| plan.read.iter().find(|p| p.rows.0 >= n).unwrap().cost.0;
            let last = (rows - 1) % pass + 1;
            u64::from((rows - last) / pass) * charge(pass) + charge(last)
        };
        (!fetch.missing.is_empty() && cost < read(at) - read(hit.at)).then_some(fetch)
    }

    /// This fetch found no room. What it would keep and the host does not have must not go unnoticed.
    fn waits_for_room(&mut self, fetch: &Fetch) {
        let only_here = |&(k, no): &(usize, PageNo)| self.shelves[k].cell(no).node.is_some_and(|id| !self.saved(k, id));
        let mut pages: Vec<_> = fetch.keep.iter().copied().filter(only_here).collect();
        pages.sort_unstable();
        self.leans_on = Some(pages);
    }

    pub(super) fn given_away(&mut self, k: usize, no: PageNo) {
        self.leans_on.take_if(|pages| pages.binary_search(&(k, no)).is_ok());
    }

    fn load(&mut self, piece: PieceNo, Fetch { keep, missing, .. }: Fetch) -> Command {
        // Reserve and protect both pools before a single allocation can
        // evict a surviving member. No pass can use incomplete destinations.
        let mut movement = Moving::new(piece, self.store.as_ref().unwrap().plan.cards);
        for &(k, no) in &keep {
            self.shelves[k].pin(no);
        }
        // In address order, as their sources on the host lie.
        let mut places = [COMMON, WINDOW].map(|k| (0..missing.iter().filter(|key| key.0 == k).count()).map(|_| self.take(k)).collect::<Vec<_>>());
        places.iter_mut().for_each(|places| places.sort_unstable_by_key(|no| std::cmp::Reverse(no.0)));
        for key @ (k, id) in missing {
            let s = self.store.as_ref().unwrap();
            movement.add(key, &s.blocks[&key], places[k].pop().expect("a page for each"), self.tree[&id].words.len());
        }
        for (k, no) in keep {
            self.shelves[k].release(no);
        }
        let s = self.store.as_mut().unwrap();
        let last = *movement.nodes.last().unwrap();
        let i = s.sets.iter().rposition(|set| set.keys.iter().any(|key| key.1 == last)).unwrap();
        s.touch(i);
        let order = movement.order.clone();
        s.loading = Some(movement);
        Command::LoadPages(order)
    }

    /// Only the last rank publishes pages and releases the transfer's reservations.
    fn receipt(&mut self, piece: PieceNo, card: CardNo) -> bool {
        let s = self.store.as_mut().expect("no host pool");
        let load = s.loading.as_ref().is_some_and(|m| m.order.piece == piece);
        let pending = if load { &mut s.loading } else { &mut s.saving };
        let m = pending.as_mut().filter(|m| m.order.piece == piece).expect("unknown transfer receipt");
        let heard = m.heard.get_mut(usize::from(card.0)).expect("receipt from unknown card");
        assert!(!*heard, "duplicate transfer receipt");
        *heard = true;
        if !m.heard.iter().all(|b| *b) {
            return false;
        }
        let m = pending.take().unwrap();
        for (p, id) in m.order.pages.into_iter().zip(m.nodes) {
            let k = usize::from(p.pool == Pool::Window);
            assert_eq!(s.blocks[&(k, id)].generation, p.generation);
            let shelf = &mut self.shelves[k];
            if load {
                assert!(self.tree.get_mut(&id).unwrap().pages[k].replace(p.card).is_none());
                let cell = &mut shelf.cells[p.card.0 as usize];
                assert!(cell.node.replace(id).is_none());
            }
            shelf.release(p.card);
        }
        true
    }
}

impl<M: Model> Desk<M> {
    /// Configure at startup. Cards own the corresponding fixed pinned slabs.
    pub fn with_store(mut self, plan: StorePlan) -> Self {
        assert!(self.is_idle() && !self.model.needs_slot(), "host pages require an empty page-only desk");
        assert!(plan.cards > 0 && (plan.common.pages > 0 || plan.window.pages > 0), "empty host plan");
        let b = self.books.as_mut().expect("host pages require single-stage batching");
        assert!(b.store.is_none());
        for (k, pool) in [plan.common, plan.window].iter().enumerate() {
            assert_eq!(pool.pages == 0, b.shelves[k].cells.is_empty(), "host and card pools disagree");
            assert!(pool.pages == 0 || pool.copy.0 > 0, "unpriced copy");
        }
        b.store = Some(Box::new(Store {
            plan,
            free: [plan.common, plan.window].map(|p| (0..p.pages).rev().map(HostPage).collect()),
            blocks: BTreeMap::new(),
            sets: VecDeque::new(),
            candidates: VecDeque::new(),
            saving: None,
            loading: None,
        }));
        self
    }

    pub(crate) fn stores_pages(&self) -> bool {
        self.books.as_ref().is_some_and(|b| b.store.is_some())
    }

    pub(crate) fn store_busy(&self) -> bool {
        self.books
            .as_ref()
            .and_then(|b| b.store.as_ref())
            .is_some_and(|s| s.saving.is_some() || s.loading.is_some() || !s.candidates.is_empty())
    }

    /// One event from each rank, after its stream passes the transfer.
    /// On any fault consume the desk with fault() instead.
    pub fn copied(&mut self, piece: PieceNo, card: CardNo) {
        if self.books.as_mut().expect("no page tables").receipt(piece, card) {
            self.vain = Default::default();
            self.copied_beside = (0, None);
        }
    }

    /// Call until None, then supply the next event. The cards copy beside their passes, whatever these do: what the head of the line needs from the host is fetched as soon as
    /// it is the head, also in the middle of a pass, and what a chat leaves is saved behind the order of the next pass, not before it.
    pub fn next_command(&mut self, now: Time) -> Option<Command> {
        if !self.stores_pages() {
            return self.next(now).map(Command::Pass);
        }
        if !self.flight.is_empty() {
            // The next head of the line or a completed transfer can make another copy possible.
            let beside = (self.given.pieces, self.waiting.first().map(|w| w.chat.no));
            if std::mem::replace(&mut self.copied_beside, beside) == beside {
                return None;
            }
        }
        if let Some(command) = self.next_fetch() {
            return Some(command);
        }
        if self.flight.is_empty() && let Some(order) = self.next_batch() {
            return Some(Command::Pass(order));
        }
        self.next_save()
    }

    fn next_fetch(&mut self) -> Option<Command> {
        let w = self.waiting.first().filter(|w| !w.chat.ask.every_row)?;
        let (chat, words) = (w.chat.no, &w.chat.ask.question.prompt);
        let b = self.books.as_ref().unwrap();
        let same = |(first, no_room)| first == chat && !(no_room && b.leans_on.is_none());
        if self.vain.fetch.is_some_and(same) || b.nothing_on_host() {
            return None;
        }
        if b.loading() || self.flight.iter().any(|f| f.deserted) {
            return None; // it could bring them to where that pass still writes
        }
        // Nobody may put a page of this path into the tree while it is on its way. Where the text of a running chat goes another way its pages do so, too.
        let apart = self.running.iter().all(|r| Books::apart(r, words, b.active[&r.chat.no].pages));
        if !apart {
            return None;
        }
        let need = Need::of(&w.chat.ask, self).unwrap().initial(Pos::of(words.len()), b.ahead);
        let offered = w.offer.as_ref().map_or(Pos::ZERO, |o| o.at);
        match b.fetch(words, need, self.model.batching().unwrap(), b.find(words, need).at.max(offered)) {
            Some(fetch) if b.transfer_fits(fetch.pages) => {
                self.given.pieces += 1;
                self.fetched = Some(chat);
                Some(self.books.as_mut().unwrap().load(PieceNo(self.given.pieces), fetch))
            }
            fetch => {
                self.vain.fetch = Some((chat, fetch.is_some()));
                if let Some(fetch) = fetch {
                    self.books.as_mut().unwrap().waits_for_room(&fetch);
                }
                None
            }
        }
    }

    fn next_save(&mut self) -> Option<Command> {
        let b = self.books.as_mut().unwrap();
        if b.copying() {
            return None;
        }
        let command = b.save(PieceNo(self.given.pieces + 1))?;
        self.given.pieces += 1;
        Some(command)
    }
}
