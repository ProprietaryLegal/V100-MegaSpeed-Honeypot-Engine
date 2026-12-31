// SPDX-License-Identifier: Apache-2.0
//! Export only whole sets. Restore into an empty desk, never splice
//! untrusted partial state into a serving tree.
use super::*;
use std::collections::BTreeSet;

#[test]
fn picture_digest_counts_towards_the_index_limit() {
    let plan = Batching {
        company: vec![],
        common: 2, window: Window::None, drafts: vec![Rows(0)],
        read: vec![Pass::new(16, 1000)], write: vec![Pass::new(1, 50)], max_wait: Time(1100), mixed: false,
    };
    let desk = Desk::new(plan, Settings { slots: 1, longest: Pos(32), company_us: 0 }).with_store(StorePlan {
        cards: 1, common: HostPool { pages: 2, copy: Time(10) }, window: HostPool { pages: 0, copy: Time(0) }, setup: Time(5),
    });
    // The 4 by 6 reference photograph, including its two script markers.
    let photo = pictures::Id([
        0xc8, 0x0c, 0x32, 0x93, 0xb0, 0x63, 0x14, 0xae, 0x2d, 0x57, 0x62, 0xa7, 0xb3, 0xcd, 0xa7, 0x70,
        0x80, 0x7d, 0x0f, 0x71, 0xa1, 0x25, 0x55, 0x01, 0x1e, 0x35, 0x64, 0xae, 0x62, 0xc6, 0x17, 0x9a,
    ]);
    let hold = pictures::Number::of(photo).unwrap();
    let mut words = vec![Word(200080)];
    words.extend((0..24).map(|i| hold.word(i).unwrap()));
    words.push(Word(200081));
    let mut pictures = pictures::Held::default();
    pictures.insert(hold);
    let image = [SavedStart { words, pictures, common: vec![HostPage(0), HostPage(1)], window: vec![] }];
    let restored = desk.restore(&image).unwrap();
    let bytes = 4 * (3 + 26 + 2) + 32 * 24;
    assert_eq!(restored.checkpoint_up_to(bytes).unwrap(), image);
    assert!(restored.checkpoint_up_to(bytes - 1).unwrap().is_empty());
}

impl<M: Model> Desk<M> {
    pub fn checkpoint(&self) -> Result<Vec<SavedStart>, &'static str> {
        self.checkpoint_up_to(usize::MAX)
    }

    /// Three counts, one u32 per word and page, and a digest per picture cell.
    /// Stop at a whole start before expanding every shared prefix.
    pub fn checkpoint_up_to(&self, bytes: usize) -> Result<Vec<SavedStart>, &'static str> {
        if !self.is_idle() {
            return Err("page transfers or questions still outstanding");
        }
        let b = self.books.as_ref().ok_or("no page tables")?;
        let store = b.store.as_ref().ok_or("no host store")?;
        let mut left = bytes / 4;
        let mut out = vec![];
        for set in store.sets.iter().rev() {
            let Some(room) = left.checked_sub(3 + set.keys.len()) else { break };
            left = room;
            let mut words = Vec::new();
            let mut pictures = pictures::Held::default();
            let mut id = set.tip;
            while id != ROOT {
                let node = &b.tree[&id];
                let size = node.words.len() + 8 * node.words.iter().filter(|w| pictures::is_cell(**w)).count();
                if size > left {
                    break;
                }
                left -= size;
                words.extend(node.words.iter().rev().copied());
                if let Some(held) = node.pictures() {
                    pictures.extend_from(held);
                }
                id = node.parent;
            }
            if id != ROOT {
                break;
            }
            words.reverse();
            let pages = |k| set.keys.iter().filter(|key| key.0 == k).map(|key| store.blocks[key].host).collect();
            out.push(SavedStart { words, pictures, common: pages(COMMON), window: pages(WINDOW) });
        }
        out.reverse();
        Ok(out)
    }

    pub fn restore(mut self, image: &[SavedStart]) -> Result<Self, &'static str> {
        if self.given.chats != 0 {
            return Err("restore after startup");
        }
        let b = self.books.as_mut().ok_or("no page tables")?;
        let mut s = b.store.take().ok_or("no host store")?;
        if !s.blocks.is_empty() {
            return Err("restore into nonempty host store");
        }
        let mut taken = [BTreeSet::new(), BTreeSet::new()];
        let mut tips = BTreeSet::new();
        for set in image {
            let len = u32::try_from(set.words.len()).map_err(|_| "start too long")?;
            if len == 0 || len >= self.settings.longest.0 {
                return Err("invalid cached length");
            }
            let n = count(len);
            let common = if s.plan.common.pages == 0 { 0 } else { n };
            let windows = n - (len.saturating_sub(b.back) / PAGE) as usize;
            let min = if b.back == 0 { 0 } else { windows };
            let extra = usize::from(b.back > 0 && len > b.back && (len - b.back).is_multiple_of(PAGE));
            if set.common.len() != common || !(min..=min + extra).contains(&set.window.len()) {
                return Err("incomplete saved set");
            }
            let mut keys = vec![];
            let mut id = ROOT;
            for (i, words) in set.words.chunks(PAGE as usize).enumerate() {
                id = b.tree.grow(id, words, words.len(), set.pictures.as_slice())?; // where its last question ended is not known
                for (k, list) in [&set.common, &set.window].into_iter().enumerate() {
                    let Some(at) = i.checked_sub(n - list.len()) else { continue };
                    let host = list[at];
                    let key = (k, id);
                    if host.0 >= [s.plan.common, s.plan.window][k].pages {
                        return Err("host page outside its pool");
                    }
                    if let Some(block) = s.blocks.get_mut(&key) {
                        if host != block.host {
                            return Err("two blocks for one path");
                        }
                        block.users += 1;
                    } else {
                        if !taken[k].insert(host) {
                            return Err("one block for two paths");
                        }
                        s.blocks.insert(key, Block { host, generation: PieceNo(0), users: 1 });
                    }
                    keys.push(key);
                }
            }
            if !tips.insert(id) {
                return Err("duplicate saved start");
            }
            s.sets.push_back(Saved { tip: id, keys });
        }
        for (free, used) in s.free.iter_mut().zip(taken) {
            free.retain(|p| !used.contains(p));
        }
        b.store = Some(s);
        Ok(self)
    }
}
