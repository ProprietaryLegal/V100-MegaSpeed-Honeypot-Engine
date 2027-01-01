// SPDX-License-Identifier: Apache-2.0
//! On-card waypoint banks shared across slots, and the cost model for cutting a prompt where waiting chats part.

use crate::batching::Batching;
use crate::chat::{Running, Waiting, shared};
use crate::order::pictures;
use ::units::*;
use std::sync::Arc;

/// One committed or in-flight waypoint held on the cards.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Waypoint {
    pub(crate) prompt: Arc<[Word]>,
    pub(crate) pictures: pictures::Held,
    /// Saved boundary, strictly inside `prompt` and a multiple of `PAGE`.
    pub(crate) at: Pos,
    /// Slot that wrote this waypoint (spared when choosing a free slot for a copier if another free slot exists).
    pub(crate) owner: SlotNo,
    pub(crate) chat: ChatNo,
    pub(crate) piece: PieceNo,
    pub(crate) stamp: u64,
    pub(crate) committed: bool,
}

/// Fixed-size LRU pool of on-card waypoint banks owned by the desk.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Waypoints {
    banks: Vec<Option<Waypoint>>,
    clock: u64,
}

/// Drafter sliding window length: a waypoint's drafter ring is complete at `at` only when
/// `[at.saturating_sub(DRAFTER_WINDOW) .. at)` was written contiguously into the slot's ring.
pub(crate) const DRAFTER_WINDOW: u32 = 2048;

/// Estimated on-card HBM copy cost for one waypoint (~72 MiB at ~868 GB/s ~ 85 us, rounded to 100 us).
const COPY_OVERHEAD_US: u64 = 100;

impl Waypoints {
    pub(crate) fn new(count: u8) -> Self {
        Self { banks: vec![None; usize::from(count)], clock: 0 }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        !self.banks.is_empty()
    }

    pub(crate) fn owner(&self, bank: u8) -> Option<SlotNo> {
        self.banks.get(usize::from(bank))?.as_ref().map(|w| w.owner)
    }

    /// Pick a bank for `chat`'s next waypoint, skipping any bank that is pinned by a pending
    /// `Start::Waypoint` read (e.g. across `Order::See` or in the same `Order::Read`) or has an
    /// uncommitted save in flight: reuse `chat`'s own bank first, then any empty bank, otherwise
    /// the least recently used free bank.
    pub(crate) fn pick_bank(&self, chat: ChatNo, pinned: impl Fn(u8) -> bool) -> Option<u8> {
        let busy = |i: usize, b: &Option<Waypoint>| pinned(i as u8) || b.as_ref().is_some_and(|w| !w.committed);
        if let Some(i) = self
            .banks
            .iter()
            .enumerate()
            .position(|(i, b)| !busy(i, b) && b.as_ref().is_some_and(|w| w.chat == chat))
        {
            return Some(i as u8);
        }
        if let Some(i) = self.banks.iter().enumerate().position(|(i, b)| !busy(i, b) && b.is_none()) {
            return Some(i as u8);
        }
        self.banks
            .iter()
            .enumerate()
            .filter(|&(i, b)| !busy(i, b))
            .min_by_key(|(_, b)| b.as_ref().map_or(0, |w| w.stamp))
            .map(|(i, _)| i as u8)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        bank: u8,
        prompt: Arc<[Word]>,
        pictures: pictures::Held,
        at: Pos,
        owner: SlotNo,
        chat: ChatNo,
        piece: PieceNo,
    ) {
        assert!(at > Pos::ZERO && at.0.is_multiple_of(PAGE) && (at.0 as usize) < prompt.len(), "bad waypoint {at:?}");
        self.clock += 1;
        self.banks[usize::from(bank)] = Some(Waypoint {
            prompt,
            pictures,
            at,
            owner,
            chat,
            piece,
            stamp: self.clock,
            committed: false,
        });
    }

    /// Mark waypoints written by `piece` committed if their chat stayed alive through `piece`,
    /// otherwise release the bank since the deserted pass's pages were not published.
    pub(crate) fn commit(&mut self, piece: PieceNo, alive: impl Fn(ChatNo) -> bool) {
        for slot in &mut self.banks {
            if let Some(w) = slot
                && w.piece == piece
            {
                if alive(w.chat) {
                    w.committed = true;
                } else {
                    *slot = None;
                }
            }
        }
    }

    /// Deepest committed waypoint that is a strict prefix of `words` and lies within `max_at`.
    pub(crate) fn best(&self, words: &[Word], max_at: Pos) -> Option<(u8, Pos, SlotNo)> {
        self.banks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let w = b.as_ref()?;
                let n = w.at.0 as usize;
                (w.committed && w.at <= max_at && n < words.len() && words[..n] == w.prompt[..n])
                    .then_some((i as u8, w.at, w.owner, w.stamp))
            })
            .max_by_key(|&(_, at, _, stamp)| (at, stamp))
            .map(|(bank, at, owner, _)| (bank, at, owner))
    }

    pub(crate) fn touch(&mut self, bank: u8) {
        if let Some(w) = &mut self.banks[usize::from(bank)] {
            self.clock += 1;
            w.stamp = self.clock;
        }
    }

    /// Deepest committed waypoint matching `prompt` up to `limit`, optionally excluding `exclude_chat`'s bank.
    pub(crate) fn deepest_on(&self, prompt: &[Word], limit: Pos, exclude_chat: Option<ChatNo>) -> Pos {
        self.banks
            .iter()
            .filter_map(|b| {
                let w = b.as_ref()?;
                if !w.committed || exclude_chat == Some(w.chat) || w.at > limit {
                    return None;
                }
                let n = w.at.0 as usize;
                (n <= prompt.len() && prompt[..n] == w.prompt[..n]).then_some(w.at)
            })
            .max()
            .unwrap_or(Pos::ZERO)
    }

    /// Choose a page-aligned divergence cut strictly inside `(from .. to)` when waiting chats
    /// share a longer prefix with `r` and cutting saves more read time than the extra pass costs.
    /// Also reports whether an upcoming divergence cut lies within `DRAFTER_WINDOW` rows behind `to`
    /// so the drafter ring is populated ahead of it.
    pub(crate) fn plan_cut<M>(
        &self,
        plan: &Batching,
        slots: u8,
        cur_cap: u32,
        waiting: &[Waiting<M>],
        r: &Running,
        rows: Rows,
    ) -> CutChoice {
        let p_r = &r.chat.ask.question.prompt;
        let from = r.done;
        let end = Pos::of(p_r.len());
        let to = from.plus(rows);
        if waiting.is_empty() || r.chat.ask.every_row {
            return CutChoice::None;
        }
        let has_pictures = |more: &Option<Arc<talk::More>>| more.as_ref().is_some_and(|m| !m.pictures.is_empty());
        let r_has_pic = has_pictures(&r.chat.ask.question.more);

        // Compute shared page-aligned divergence points for waiting chats that diverge before `end`.
        let mut divs = Vec::new();
        let mut upcoming = false;
        let mut shared_waits: Vec<(u32, u32, bool)> = Vec::new();
        for w in waiting {
            if w.chat.ask.every_row {
                continue;
            }
            let p_w = &w.chat.ask.question.prompt;
            let s = shared(p_r, p_w);
            if s < p_r.len() && p_w.len() > 1 {
                let div = (s.min(p_w.len() - 1) as u32) / PAGE * PAGE;
                if div > from.0 {
                    let w_pic = has_pictures(&w.chat.ask.question.more);
                    shared_waits.push((div, p_w.len() as u32, w_pic));
                    if div < to.0 {
                        if !divs.contains(&div) {
                            divs.push(div);
                        }
                    } else if div < to.0.saturating_add(DRAFTER_WINDOW) {
                        upcoming = true;
                    }
                }
            }
        }
        if divs.is_empty() {
            return if upcoming { CutChoice::Prepare } else { CutChoice::None };
        }

        let is_final = to == end;
        let mut best: Option<(u32, u64)> = None;

        for div in divs {
            let mut wo_lengths = Vec::new();
            let mut wi_lengths = Vec::new();
            let mut any_pic = r_has_pic;
            let base_wp = if is_final {
                self.deepest_on(p_r, from, None).0
            } else {
                self.deepest_on(p_r, Pos(div), Some(r.chat.no)).0
            };
            if is_final {
                wi_lengths.push(end.0 - div);
            }
            for &(w_div, w_len, w_pic) in &shared_waits {
                if w_div >= div {
                    any_pic |= w_pic;
                    wo_lengths.push(w_len - base_wp);
                    wi_lengths.push(w_len - div);
                }
            }
            let k = wo_lengths.len();
            if k == 0 {
                continue;
            }
            let after_cap = plan.beside_writer(slots, k).0.max(1);
            let dup = div - from.0;
            let t_without = plan.read_time(rows).0 + pack_read_time(plan, &wo_lengths, after_cap, !any_pic);
            let t_with = if is_final {
                plan.read_time(Rows(dup)).0 + pack_read_time(plan, &wi_lengths, cur_cap, !any_pic)
            } else {
                plan.read_time(Rows(dup)).0
                    + plan.read_time(Rows(rows.0 - dup)).0
                    + pack_read_time(plan, &wi_lengths, cur_cap, !any_pic)
            };
            let cost_with = t_with.saturating_add(COPY_OVERHEAD_US);
            if cost_with < t_without {
                let save = t_without - cost_with;
                if best.is_none_or(|(_, prev)| save > prev) {
                    best = Some((div, save));
                }
            }
        }

        match best {
            Some((div, _)) => CutChoice::Cut(Pos(div)),
            None if upcoming => CutChoice::Prepare,
            None => CutChoice::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CutChoice {
    None,
    /// Save a waypoint at the normal pass end because a divergence cut lies within `DRAFTER_WINDOW`.
    Prepare,
    /// Cut this pass at `Pos` and save a waypoint there.
    Cut(Pos),
}

/// Estimated total read time (us) to read `lengths` packed into passes of at most `cap` rows.
/// When `pack` is false (picture prompts), each prompt runs in passes of its own.
pub(crate) fn pack_read_time(plan: &Batching, lengths: &[u32], cap: u32, pack: bool) -> u64 {
    let cap = cap.max(1);
    let mut total = 0u64;
    let mut cur = 0u32;
    for &len in lengths {
        let mut rem = len;
        while rem > 0 {
            let take = rem.min(cap);
            if !pack {
                total += plan.read_time(Rows(take)).0;
                rem -= take;
                continue;
            }
            if cur > 0 && cur + take > cap {
                total += plan.read_time(Rows(cur)).0;
                cur = 0;
            }
            cur += take;
            rem -= take;
            if cur == cap {
                total += plan.read_time(Rows(cur)).0;
                cur = 0;
            }
        }
    }
    if cur > 0 {
        total += plan.read_time(Rows(cur)).0;
    }
    total
}
