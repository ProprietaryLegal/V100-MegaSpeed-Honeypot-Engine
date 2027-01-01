// SPDX-License-Identifier: Apache-2.0
//! Running block sums of prompt and slot words, and off-thread slot verification.
//! A sum may only exclude a slot; equal words alone confirm a match.

use std::cell::OnceCell;
use std::sync::Arc;

use crate::chat::{Record, Slot};
use crate::model::Model;
use crate::order::Start;
use ::units::*;

/// Words per running-sum block.
pub const BLOCK: usize = 256;

const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const K0: u64 = 0xa076_1d64_78bd_642f;
const K1: u64 = 0xe703_7ed1_a0b4_28db;
const K2: u64 = 0x8ebc_6af0_9c88_c6e3;
const K3: u64 = 0x5899_65cc_7537_4cc3;

#[inline]
fn mix_block(prev: u64, block: &[Word; BLOCK]) -> u64 {
    let mut a = prev ^ K0;
    let mut b = prev.rotate_left(17) ^ K1;
    let mut c = prev.rotate_left(33) ^ K2;
    let mut d = prev.rotate_left(49) ^ K3;
    for g in block.as_chunks::<8>().0 {
        let p0 = (u64::from(g[0].0) << 32) | u64::from(g[1].0);
        let p1 = (u64::from(g[2].0) << 32) | u64::from(g[3].0);
        let p2 = (u64::from(g[4].0) << 32) | u64::from(g[5].0);
        let p3 = (u64::from(g[6].0) << 32) | u64::from(g[7].0);
        a = (a ^ p0).wrapping_mul(K0);
        b = (b ^ p1).wrapping_mul(K1);
        c = (c ^ p2).wrapping_mul(K2);
        d = (d ^ p3).wrapping_mul(K3);
    }
    let h = a ^ b.rotate_left(13) ^ c.rotate_left(29) ^ d.rotate_left(47);
    h ^ (h >> 33)
}

/// Cumulative 64-bit sums at every `BLOCK`-word boundary of a text.
/// Derived cache: does not affect logical desk state.
#[derive(Clone, Debug, Default)]
pub struct Prefix {
    sums: Arc<[u64]>,
}

impl PartialEq for Prefix {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for Prefix {}

impl std::hash::Hash for Prefix {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}

impl Prefix {
    pub fn of(words: &[Word]) -> Self {
        let (chunks, _) = words.as_chunks::<BLOCK>();
        if chunks.is_empty() {
            return Self::default();
        }
        let mut sums = Vec::with_capacity(chunks.len());
        let mut h = SEED;
        for block in chunks {
            h = mix_block(h, block);
            sums.push(h);
        }
        Self { sums: sums.into() }
    }

    /// Extend the sum of `base` with `more`. Produces the same sums as `Prefix::of(base ++ more)`.
    pub fn extend(&self, base: &[Word], more: &[Word]) -> Self {
        let total = base.len() + more.len();
        let blocks = total / BLOCK;
        if blocks == 0 {
            return Self::default();
        }
        let base_blocks = base.len() / BLOCK;
        if more.is_empty() && self.sums.len() == base_blocks {
            return self.clone();
        }
        let mut sums = Vec::with_capacity(blocks);
        let mut h;
        let tail_start;
        if self.sums.len() == base_blocks {
            sums.extend_from_slice(&self.sums);
            h = sums.last().copied().unwrap_or(SEED);
            tail_start = base_blocks * BLOCK;
        } else {
            let (chunks, _) = base.as_chunks::<BLOCK>();
            h = SEED;
            for block in chunks {
                h = mix_block(h, block);
                sums.push(h);
            }
            tail_start = chunks.len() * BLOCK;
        }
        let base_tail = &base[tail_start..];
        let mut pos = 0;
        if !base_tail.is_empty() && base_tail.len() + more.len() >= BLOCK {
            let need = BLOCK - base_tail.len();
            let mut buf = [Word(0); BLOCK];
            buf[..base_tail.len()].copy_from_slice(base_tail);
            buf[base_tail.len()..].copy_from_slice(&more[..need]);
            h = mix_block(h, &buf);
            sums.push(h);
            pos = need;
        }
        let (chunks, _) = more[pos..].as_chunks::<BLOCK>();
        for block in chunks {
            h = mix_block(h, block);
            sums.push(h);
        }
        Self { sums: sums.into() }
    }

    pub fn is_empty(&self) -> bool {
        self.sums.is_empty()
    }

    /// False proves `self` and `other` differ somewhere in `0..len`.
    /// True never confirms equality: callers must still compare words.
    pub fn may_match(&self, other: &Prefix, len: usize) -> bool {
        let blocks = len / BLOCK;
        if blocks == 0 {
            return true;
        }
        match (self.sums.get(blocks - 1), other.sums.get(blocks - 1)) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_sums(sums: Vec<u64>) -> Self {
        Self { sums: sums.into() }
    }
}

/// Derived lookup metadata on a slot; invisible to logical state comparisons.
#[derive(Clone, Debug, Default)]
pub(crate) struct SlotCache {
    pub(crate) version: u64,
    pub(crate) record: Prefix,
    pub(crate) copy: Prefix,
}

impl PartialEq for SlotCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for SlotCache {}

impl std::hash::Hash for SlotCache {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}

/// Counter for slot cache versions; invisible to logical state comparisons.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CacheClock(pub(crate) u64);

impl PartialEq for CacheClock {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for CacheClock {}

impl std::hash::Hash for CacheClock {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}

impl CacheClock {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 += 1;
        self.0
    }
}

/// Exact slot lookup results verified before a question reached the desk's thread.
#[derive(Clone, Debug, Default)]
pub struct Verified {
    pub(crate) prefix: Prefix,
    /// Per-slot `(version, result)` indexed by `SlotNo`.
    pub(crate) hits: Vec<(u64, Option<Start>)>,
}

impl PartialEq for Verified {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for Verified {}

impl std::hash::Hash for Verified {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}

impl Verified {
    pub(crate) fn hit(&self, slot: SlotNo, version: u64) -> Option<Option<Start>> {
        let &(v, start) = self.hits.get(slot.0 as usize)?;
        (v == version).then_some(start)
    }

    pub(crate) fn prefix(&self) -> Option<&Prefix> {
        (!self.prefix.is_empty()).then_some(&self.prefix)
    }
}

/// Lazy query prefix held alongside `Verified` on a waiting chat.
#[derive(Clone, Debug, Default)]
pub(crate) struct LazyPrefix(pub(crate) OnceCell<Prefix>);

impl PartialEq for LazyPrefix {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl Eq for LazyPrefix {}

impl std::hash::Hash for LazyPrefix {
    fn hash<H: std::hash::Hasher>(&self, _: &mut H) {}
}

struct SlotSnap<Memory> {
    version: u64,
    memory: Memory,
    record: Option<Record>,
    record_prefix: Prefix,
    copy_prefix: Prefix,
}

/// Read-only view of the desk's slots for exact off-thread prefix lookup.
pub struct Snapshot<M: Model> {
    model: M,
    version: u64,
    slots: Vec<Arc<SlotSnap<M::Memory>>>,
}

impl<M: Model + Clone> Snapshot<M> {
    pub(crate) fn capture(model: M, version: u64, slots: &[Slot<M::Memory>], prev: Option<&Self>) -> Self {
        let snaps = slots
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                if let Some(old) = prev.and_then(|p| p.slots.get(i))
                    && old.version == slot.cache.version
                {
                    return old.clone();
                }
                Arc::new(SlotSnap {
                    version: slot.cache.version,
                    memory: slot.memory.clone(),
                    record: slot.record().cloned(),
                    record_prefix: slot.cache.record.clone(),
                    copy_prefix: slot.cache.copy.clone(),
                })
            })
            .collect();
        Self { model, version, slots: snaps }
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    /// Run the exact `pick_up` check against every slot in this snapshot, off the desk's thread.
    pub fn verify(&self, words: &[Word]) -> Verified {
        let prefix = Prefix::of(words);
        let hits = self
            .slots
            .iter()
            .map(|slot| {
                let start = self.model.pick_up_with_prefix(
                    &slot.memory,
                    slot.record.as_ref(),
                    words,
                    Some(&slot.record_prefix),
                    Some(&slot.copy_prefix),
                    &|| Some(&prefix),
                );
                (slot.version, start)
            })
            .collect();
        Verified { prefix, hits }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extend_matches_whole_prefix() {
        let all: Vec<Word> = (0..1200).map(|i| Word(i * 37 + 11)).collect();
        let whole = Prefix::of(&all);
        for split in [0, 1, 17, 255, 256, 257, 511, 512, 700, 1199, 1200] {
            let base = Prefix::of(&all[..split]);
            let ext = base.extend(&all[..split], &all[split..]);
            assert_eq!(ext.sums, whole.sums, "split={split}");
            // Extending from an unpopulated prefix must also match.
            let fresh = Prefix::default().extend(&all[..split], &all[split..]);
            assert_eq!(fresh.sums, whole.sums, "fresh split={split}");
        }
    }

    #[test]
    fn single_word_flip_changes_sum() {
        let base: Vec<Word> = (0..1024).map(|i| Word(100 + i)).collect();
        let p0 = Prefix::of(&base);
        for pos in [0, 1, 7, 8, 127, 255, 256, 511, 512, 767, 1023] {
            let mut other = base.clone();
            other[pos] = Word(other[pos].0 ^ 1);
            let p1 = Prefix::of(&other);
            let block_end = (pos / BLOCK + 1) * BLOCK;
            assert!(!p0.may_match(&p1, block_end), "pos={pos}");
            assert!(!p0.may_match(&p1, 1024), "pos={pos}");
            if pos >= BLOCK {
                assert!(p0.may_match(&p1, pos / BLOCK * BLOCK), "before pos={pos}");
            }
        }
    }
}
