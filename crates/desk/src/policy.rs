// SPDX-License-Identifier: Apache-2.0
//! The one decision: what goes next. A function of the desk as it stands and the time; it changes nothing. RULES.md, sections 2 to 7.

use std::cmp::Reverse;

use crate::chat::*;
use crate::desk::{Desk, Kind};
use crate::lanes::Parts;
use crate::lineup::Lineup;
use crate::model::{Model, WriteTimes};
use crate::order::{Chance, Proposed, Start};
use ::units::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinePlan {
    /// Run single-chat recorded rounds (`in_line <= b`, zero multi-chat overhead).
    Solo,
    /// Pack writers across `rounds_in_line` (`b` or `b + 1`) balanced rounds, each taking at most `max_group` chats.
    Packed { rounds_in_line: usize, max_group: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Turn {
    /// Nothing can go before something that is under way is done, or nobody is here.
    Wait,
    Round(ChatNo),
    /// Two to four writers packed into one round, each with its row cap.
    Rounds(Vec<(ChatNo, Rows)>),
    /// A chunk goes through all stages at once.
    Whole(Reader),
    Part { enter: Enter, parts: Parts },
}

/// Whose chunk it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reader {
    Here(ChatNo),
    New(Entry),
}

/// A chat comes in: into which slot, and where it goes on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub chat: ChatNo,
    pub slot: SlotNo,
    pub start: Start,
}

/// Which chunk enters the lanes with a part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Enter {
    One(Reader),
    Nobody,
    /// It was the turn of those who wait, and none of them can come in now.
    NoneCould,
}

/// Whose turn it is to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Due {
    Here(ChatNo),
    Waiting,
}

/// How far a reader is. The end of a prompt is read before anything else, and one that has begun before one that has not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stretch {
    Head,
    Tail,
    TailBegun,
}

/// How chunks go now.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Chunks {
    Whole,
    InParts,
}

impl<M: Model> Desk<M> {
    /// So many orders does the first stage have before it, or has had. A guess is nothing to it.
    pub(crate) fn in_line(&self) -> usize {
        self.flight.iter().filter(|f| f.kind != Kind::Guess).count()
    }

    /// What goes next.
    pub(crate) fn choose(&self, now: Time) -> Turn {
        if self.cutting(now) {
            return self.beside_parts(now);
        }
        if let Some(due) = self.who_reads(Chunks::Whole) {
            if self.in_line() >= self.stages() {
                return Turn::Wait;
            }
            return match due {
                Due::Here(chat) => Turn::Whole(Reader::Here(chat)),
                Due::Waiting => self.who_comes_in().map_or(Turn::Wait, |entry| Turn::Whole(Reader::New(entry))),
            };
        }
        self.pick_rounds()
    }

    /// Pack 1..=4 ready writers up to `multi_write_rows` so no board stands still and total line
    /// throughput (words of all rounds in line divided by `max(sum_beat, max_way)`) is maximized.
    /// When the model supplies a `WriteTimes` table, compares all-solo (`k = 1`, `in_line <= B`)
    /// against balanced packed lines (`M = B` and `M = B + 1`) purely from the table, then picks
    /// the chat subset and row split maximizing expected words per time while guaranteeing fairness
    /// and starvation bounds.
    fn pick_rounds(&self) -> Turn {
        let b = self.stages();
        let max_rows = self.model.multi_write_rows().min(8);
        let writers = self.running.iter().filter(|r| r.writes()).count();
        let u = self.in_line();
        if max_rows <= 1 || writers <= b {
            if u >= b {
                return Turn::Wait;
            }
            let mut ready: Vec<&Running> = self.running.iter().filter(|r| r.can_write()).collect();
            if ready.is_empty() {
                return Turn::Wait;
            }
            ready.sort_by_key(|r| (Reverse(r.waited_rounds), r.last));
            return self.solo_turn(ready[0], writers >= b);
        }

        let (limit, plan_max_group) = if let Some(times) = self.model.write_times() {
            match self.choose_line_plan(b, max_rows, times) {
                LinePlan::Solo => {
                    if u >= b {
                        return Turn::Wait;
                    }
                    let mut ready: Vec<&Running> = self.running.iter().filter(|r| r.can_write()).collect();
                    if ready.is_empty() {
                        return Turn::Wait;
                    }
                    ready.sort_by_key(|r| (Reverse(r.waited_rounds), r.last));
                    return self.solo_turn(ready[0], true);
                }
                LinePlan::Packed { rounds_in_line, max_group } => (rounds_in_line, Some(max_group)),
            }
        } else {
            let lim = if b > 1 && writers > 2 * b { b + 1 } else { b };
            (lim, None)
        };

        if u >= limit {
            return Turn::Wait;
        }
        let mut ready: Vec<&Running> = self.running.iter().filter(|r| r.can_write()).collect();
        if ready.is_empty() {
            return Turn::Wait;
        }
        ready.sort_by_key(|r| (Reverse(r.waited_rounds), r.last));
        // A single writer deliberately rotated out of a returning group waits one beat on the extra
        // pipeline slot (`u == b`) so it merges into the next returning group instead of running solo.
        if u >= b && ready.len() == 1 && ready[0].waited_rounds == 1 {
            return Turn::Wait;
        }
        if ready.len() < 2 {
            return self.solo_turn(ready[0], true);
        }
        let slots = limit - u;
        let mut min_k = ready.len().div_ceil(slots).min(4).min(ready.len()).min(max_rows);
        let rem_slots = slots - 1;
        let rem_boards = b.saturating_sub(1 + u);
        let reserve = if plan_max_group.is_some() {
            (ready.len() - min_k).min(rem_slots)
        } else {
            (ready.len() - min_k).min(2 * rem_boards)
        };
        let group_cap = plan_max_group.unwrap_or(4);
        let mut max_k = (ready.len() - reserve).min(group_cap).min(4).min(max_rows).max(min_k);

        // Break locked asymmetric shapes (e.g. (2,1,1), (2,2,1), (2,2,2,1), (3,3,2)): when a returning
        // multi-chat group has received >5% fewer rows per round on average than another active writer,
        // release one chat into the next returning group so equal chats stay well within 15% over 200 rounds.
        // Equal shapes like (2,2,2) and (2,2,2,2) have identical rows/round and never rotate unnecessarily.
        let avg_cmp = |a: &Running, b: &Running| -> std::cmp::Ordering {
            (u64::from(a.rows_given) * u64::from(b.rounds_given.max(1)))
                .cmp(&(u64::from(b.rows_given) * u64::from(a.rounds_given.max(1))))
        };
        let ahead = self
            .running
            .iter()
            .filter(|r| r.writes() && r.rounds_given > 0)
            .max_by(|a, b| avg_cmp(a, b));
        let lags = |r: &Running| {
            ahead.is_some_and(|hi| {
                r.rounds_given >= 4
                    && 100 * u64::from(r.rows_given) * u64::from(hi.rounds_given)
                        < 92 * u64::from(hi.rows_given) * u64::from(r.rounds_given)
            })
        };
        if u >= b.saturating_sub(1)
            && ready.iter().all(|r| r.waited_rounds == 0)
            && ready[0].rounds_given.is_multiple_of(4)
            && ready.iter().any(|r| lags(r))
        {
            ready.sort_by(|a, b| avg_cmp(a, b).then_with(|| a.last.cmp(&b.last)));
            let cap = ready.len() - 1;
            min_k = min_k.min(cap);
            max_k = max_k.min(cap);
        } else if u >= b.saturating_sub(1)
            && ready.iter().any(|r| r.waited_rounds == 1)
            && ready.iter().all(|r| r.waited_rounds < 2)
        {
            ready.sort_by(|a, b| {
                b.waited_rounds
                    .cmp(&a.waited_rounds)
                    .then_with(|| avg_cmp(a, b))
                    .then_with(|| a.last.cmp(&b.last))
            });
            let balanced = writers.div_ceil(limit).min(4).min(ready.len());
            if ready.len() > balanced {
                min_k = balanced;
                if writers <= 2 * b || self.model.write_times().is_none() {
                    max_k = balanced;
                }
            }
        } else {
            ready.sort_by(|a, b| {
                b.waited_rounds
                    .cmp(&a.waited_rounds)
                    .then_with(|| avg_cmp(a, b))
                    .then_with(|| a.last.cmp(&b.last))
            });
        }

        if let Some(times) = self.model.write_times() {
            return self.pick_rounds_timed(&ready, min_k, max_k, max_rows, times, true);
        }

        let mut k = min_k;
        if k <= 1 {
            return Turn::Round(ready[0].chat.no);
        }
        let end = self.settings.longest.0 - 1;
        let want = |r: &Running| Desk::<M>::round_rows(r, end, Rows(u32::MAX)).0 as usize;
        let mut wants: Vec<usize> = ready.iter().take(k).map(|r| want(r)).collect();
        let mut total: usize = wants.iter().sum();
        // Pack further ready writers only when their full wanted rows still fit and remaining boards keep work.
        while k < max_k && k < ready.len() {
            let w = want(ready[k]);
            if total + w <= max_rows {
                wants.push(w);
                total += w;
                k += 1;
            } else {
                break;
            }
        }
        let mut rows = vec![1usize; k];
        let mut left = max_rows - k;
        while left > 0 {
            let mut gave = false;
            for i in 0..k {
                if left == 0 {
                    break;
                }
                if rows[i] < wants[i] {
                    rows[i] += 1;
                    left -= 1;
                    gave = true;
                }
            }
            if !gave {
                break;
            }
        }
        let chosen = (0..k).map(|i| (ready[i].chat.no, Rows(rows[i] as u32))).collect();
        Turn::Rounds(chosen)
    }

    /// Price a single-chat round on a full line (`writers >= b`) using the 12-bit draft chances and
    /// `WriteTimes::beat(1, rows)`: each extra row must bring more expected words than its marginal
    /// busiest-board time is worth at the round's rate (~0.35 words for a 5th/6th row on twelve cards).
    /// When `writers < b` (including one chat alone) or without chances/table, keeps the card's `worth` count.
    fn solo_turn(&self, r: &Running, full_line: bool) -> Turn {
        if !full_line {
            return Turn::Round(r.chat.no);
        }
        let Some(times) = self.model.write_times() else {
            return Turn::Round(r.chat.no);
        };
        let Doing::Writing { next: Next::Ready { drafts: Proposed::Here(d) }, .. } = &r.doing else {
            return Turn::Round(r.chat.no);
        };
        if d.chances.is_empty() {
            return Turn::Round(r.chat.no);
        }
        let end = self.settings.longest.0 - 1;
        let max_r = Desk::<M>::all_round_rows(r, end, Rows(6)).0 as usize;
        let sure = Chance::SURE.parts();
        let mut best_r = 1usize;
        let mut best_w = sure;
        let mut best_t = u64::from(times.us(1, 1)).max(1);
        let mut words = sure;
        for rows in 2..=max_r {
            words += d.chances[rows - 2].parts();
            let t = u64::from(times.us(1, rows));
            if t > 0 && u128::from(words) * u128::from(best_t) > u128::from(best_w) * u128::from(t) {
                best_r = rows;
                best_w = words;
                best_t = t;
            }
        }
        Turn::Rounds(vec![(r.chat.no, Rows(best_r as u32))])
    }

    /// Evaluate the whole pipeline's rate `sum_words / max(sum_beat, max_way)` across all active
    /// writers for: (1) all-solo (`in_line <= b`), (2) balanced packed lines of `b` rounds, and
    /// (3) balanced packed lines of `b + 1` rounds when `writers > 2 * b`. Driven strictly by `times`.
    fn choose_line_plan(&self, b: usize, max_rows: usize, times: &WriteTimes) -> LinePlan {
        let end = self.settings.longest.0 - 1;
        let sure = Chance::SURE.parts();

        #[derive(Clone, Copy)]
        struct Profile {
            solo_w: u64,
            solo_r: usize,
            max_r: usize,
            marg: [u64; 5],
        }
        let mut profiles: Vec<Profile> = Vec::with_capacity(16);
        for r in self.running.iter().filter(|r| r.writes()) {
            let mut marg = [0u64; 5];
            let (solo_r, max_r) = if r.last_solo > 0 {
                let max_r = usize::from(r.last_max).clamp(1, 6);
                let solo_r = (usize::from(r.last_solo) + 8) / 16;
                let solo_r = solo_r.clamp(1, max_r);
                for i in 0..max_r - 1 {
                    marg[i] = u64::from(r.last_marg[i]);
                }
                (solo_r, max_r)
            } else if let Doing::Writing { next: Next::Ready { drafts }, .. } = &r.doing {
                let max_r = Desk::<M>::all_round_rows(r, end, Rows(6)).0 as usize;
                let solo_r = Desk::<M>::round_rows(r, end, Rows(6)).0 as usize;
                let avail = max_r - 1;
                match drafts {
                    Proposed::Here(d) if !d.chances.is_empty() => {
                        for (dst, ch) in marg.iter_mut().zip(d.chances.iter()).take(avail) {
                            *dst = ch.parts();
                        }
                    }
                    _ => marg[..avail].fill(sure),
                }
                (solo_r, max_r)
            } else {
                (1, 1)
            };
            let (mut solo_r, mut solo_w) = (solo_r, sure + marg[..solo_r - 1].iter().sum::<u64>());
            // On a full line (`writers >= b`), solo rounds price rows against `beat(1, r)` (Point 6).
            let mut best_r = 1usize;
            let mut best_w = sure;
            let mut best_t = u64::from(times.us(1, 1)).max(1);
            let mut w = sure;
            for rows in 2..=max_r {
                w += marg[rows - 2];
                let t = u64::from(times.us(1, rows));
                if t > 0 && u128::from(w) * u128::from(best_t) > u128::from(best_w) * u128::from(t) {
                    best_r = rows;
                    best_w = w;
                    best_t = t;
                }
            }
            if best_t > 0 {
                solo_r = best_r;
                solo_w = best_w;
            }
            profiles.push(Profile { solo_w, solo_r, max_r, marg });
        }
        let n = profiles.len();
        if n <= b {
            return LinePlan::Solo;
        }
        // Weakest/prose writers first so asymmetric plans like (2,1,1) price pairing prose while keeping code solo.
        profiles.sort_by_key(|p| p.solo_w);

        // 1. All-solo plan: `n` solo rounds cycling through `b` pipeline slots (`n > b` => spare writer at X).
        let mut solo_sum_w = 0u64;
        let mut solo_sum_beat = 0u64;
        let mut solo_max_way = 0u64;
        for p in &profiles {
            solo_sum_w += p.solo_w;
            solo_sum_beat += u64::from(times.us(1, p.solo_r));
            solo_max_way = solo_max_way.max(u64::from(times.way_us(1, p.solo_r)));
        }
        let solo_cycle = solo_sum_beat.max((solo_max_way * n as u64).div_ceil(b.max(1) as u64));
        let mut best_plan = LinePlan::Solo;
        let mut best_w = solo_sum_w;
        let mut best_cycle = solo_cycle.max(1);

        // 2. Balanced packed lines of `m = b` rounds and (when `n > b + 1`, e.g. 5 chats as 2+1+1+1
        //    or 8 chats as 2+2+2+2) `m = b + 1` rounds.
        let mut candidates = [0usize; 2];
        let mut cand_len = 0usize;
        candidates[cand_len] = b;
        cand_len += 1;
        if b > 1 && n > b + 1 {
            candidates[cand_len] = b + 1;
            cand_len += 1;
        }
        for &m in &candidates[..cand_len] {
            let max_group = n.div_ceil(m);
            if max_group <= 1 || max_group > 4 || max_group > max_rows {
                continue;
            }
            let mut sum_w = 0u64;
            let mut sum_beat = 0u64;
            let mut max_way = 0u64;
            let mut offset = 0usize;
            let mut valid = true;
            for j in 0..m {
                let rem = n - offset;
                let k = rem.div_ceil(m - j);
                let group = &profiles[offset..offset + k];
                offset += k;
                if k == 1 {
                    let p = group[0];
                    sum_w += p.solo_w;
                    sum_beat += u64::from(times.us(1, p.solo_r));
                    max_way = max_way.max(u64::from(times.way_us(1, p.solo_r)));
                } else {
                    // Concave greedy row allocation up to `max_rows` maximizing expected words per beat.
                    let mut rows = [1usize; 4];
                    let mut total_r = k;
                    let mut words = (k as u64) * sure;
                    let mut rw = 0u64;
                    let mut rbeat = u64::MAX;
                    let mut rway = 0u64;
                    let b0 = u64::from(times.us(k, total_r));
                    if b0 > 0 {
                        rw = words;
                        rbeat = b0;
                        rway = u64::from(times.way_us(k, total_r));
                    }
                    while total_r < max_rows {
                        let mut pick = None;
                        let mut pick_gain = 0u64;
                        for g in 0..k {
                            if rows[g] < group[g].max_r {
                                let gain = group[g].marg[rows[g] - 1];
                                if pick.is_none() || gain > pick_gain {
                                    pick = Some(g);
                                    pick_gain = gain;
                                }
                            }
                        }
                        let Some(g) = pick else { break };
                        rows[g] += 1;
                        total_r += 1;
                        words += pick_gain;
                        let bt = u64::from(times.us(k, total_r));
                        if bt > 0 && (rbeat == u64::MAX || u128::from(words) * u128::from(rbeat) > u128::from(rw) * u128::from(bt)) {
                            rw = words;
                            rbeat = bt;
                            rway = u64::from(times.way_us(k, total_r));
                        }
                    }
                    if rbeat == u64::MAX {
                        valid = false;
                        break;
                    }
                    sum_w += rw;
                    sum_beat += rbeat;
                    max_way = max_way.max(rway);
                }
            }
            if !valid {
                continue;
            }
            let cycle = sum_beat.max(max_way).max(1);
            if u128::from(sum_w) * u128::from(best_cycle) > u128::from(best_w) * u128::from(cycle) {
                best_plan = LinePlan::Packed { rounds_in_line: m, max_group };
                best_w = sum_w;
                best_cycle = cycle;
            }
        }
        best_plan
    }

    /// Choose the subset of `min_k..=max_k` chats (always including `ready[0]` and any writer that
    /// has already waited two rounds) and row counts summing to `<= max_rows` maximizing expected
    /// words per slowest-board microsecond. Concavity of cumulative draft chances makes greedy
    /// marginal row allocation globally optimal for each subset; <= 64 subsets run in < 2 us.
    fn pick_rounds_timed(
        &self,
        ready: &[&Running],
        min_k: usize,
        max_k: usize,
        max_rows: usize,
        times: &WriteTimes,
        full_line: bool,
    ) -> Turn {
        if max_k <= 1 {
            return self.solo_turn(ready[0], full_line);
        }
        let pool_len = ready.len().min(8);
        let pool = &ready[..pool_len];
        let end = self.settings.longest.0 - 1;
        let sure = Chance::SURE.parts();

        let mut max_r = [1usize; 8];
        let mut solo_r = [1usize; 8];
        let mut marg = [[0u64; 5]; 8];
        for (i, r) in pool.iter().enumerate() {
            max_r[i] = Desk::<M>::all_round_rows(r, end, Rows(6)).0 as usize;
            solo_r[i] = Desk::<M>::round_rows(r, end, Rows(6)).0 as usize;
            let Doing::Writing { next: Next::Ready { drafts }, .. } = &r.doing else { unreachable!() };
            let drafts_avail = max_r[i] - 1;
            match drafts {
                Proposed::Here(d) if !d.chances.is_empty() => {
                    for j in 0..drafts_avail {
                        marg[i][j] = d.chances[j].parts();
                    }
                }
                _ => {
                    marg[i][..drafts_avail].fill(sure);
                }
            }
        }

        // Mandatory indices: longest-waiting chat (0) plus any ready writer with `waited_rounds >= 2`.
        let mut mand = [0usize; 4];
        let mut mand_len = 1usize;
        let mut opt = [0usize; 8];
        let mut opt_len = 0usize;
        for (i, r) in pool.iter().enumerate().skip(1) {
            if r.waited_rounds >= 2 && mand_len < max_k {
                mand[mand_len] = i;
                mand_len += 1;
            } else {
                opt[opt_len] = i;
                opt_len += 1;
            }
        }

        let eval = |chosen: &[usize]| -> Option<(u64, u32, [usize; 4])> {
            let k = chosen.len();
            if k == 1 {
                let r = solo_r[chosen[0]];
                let us = times.us(1, r);
                if us == 0 {
                    return None;
                }
                let words = sure + marg[chosen[0]][..r - 1].iter().sum::<u64>();
                return Some((words, us, [r, 0, 0, 0]));
            }
            let mut rows = [1usize; 4];
            let mut total_r = k;
            let mut words = (k as u64) * sure;
            let mut best_words = 0u64;
            let mut best_us = 1u32;
            let mut best_rows = rows;
            let us0 = times.us(k, total_r);
            if us0 > 0 {
                best_words = words;
                best_us = us0;
            }
            while total_r < max_rows {
                let mut pick = None;
                let mut pick_gain = 0u64;
                for j in 0..k {
                    let ci = chosen[j];
                    if rows[j] < max_r[ci] {
                        let g = marg[ci][rows[j] - 1];
                        if pick.is_none() || g > pick_gain {
                            pick = Some(j);
                            pick_gain = g;
                        }
                    }
                }
                let Some(j) = pick else { break };
                rows[j] += 1;
                total_r += 1;
                words += pick_gain;
                let us = times.us(k, total_r);
                if us > 0 && (words as u128) * (best_us as u128) > (best_words as u128) * (us as u128) {
                    best_words = words;
                    best_us = us;
                    best_rows = rows;
                }
            }
            (best_words > 0).then_some((best_words, best_us, best_rows))
        };

        let mut best_words = 0u64;
        let mut best_us = 1u32;
        let mut best_k = 0usize;
        let mut best_idx = [0usize; 4];
        let mut best_rows = [0usize; 4];

        let mut consider = |chosen: &[usize]| {
            if let Some((w, us, rows)) = eval(chosen)
                && (best_k == 0 || (w as u128) * (best_us as u128) > (best_words as u128) * (us as u128))
            {
                best_words = w;
                best_us = us;
                best_k = chosen.len();
                best_idx[..best_k].copy_from_slice(chosen);
                best_rows = rows;
            }
        };

        let lo_k = min_k.max(mand_len);
        for k in lo_k..=max_k {
            let need = k - mand_len;
            if need > opt_len {
                continue;
            }
            let mut chosen = [0usize; 4];
            chosen[..mand_len].copy_from_slice(&mand[..mand_len]);
            let opts = &opt[..opt_len];
            match need {
                0 => consider(&chosen[..k]),
                1 => {
                    for &oa in opts {
                        chosen[mand_len] = oa;
                        consider(&chosen[..k]);
                    }
                }
                2 => {
                    for (a, &oa) in opts.iter().enumerate() {
                        chosen[mand_len] = oa;
                        for &ob in &opts[a + 1..] {
                            chosen[mand_len + 1] = ob;
                            consider(&chosen[..k]);
                        }
                    }
                }
                3 => {
                    for (a, &oa) in opts.iter().enumerate() {
                        chosen[mand_len] = oa;
                        for (b, &ob) in opts[a + 1..].iter().enumerate() {
                            chosen[mand_len + 1] = ob;
                            for &oc in &opts[a + b + 2..] {
                                chosen[mand_len + 2] = oc;
                                consider(&chosen[..k]);
                            }
                        }
                    }
                }
                _ => unreachable!("k <= 4 and mand_len >= 1 so need <= 3"),
            }
        }

        if best_k <= 1 {
            self.solo_turn(pool[best_idx[0]], full_line)
        } else {
            let chosen = (0..best_k).map(|j| (pool[best_idx[j]].chat.no, Rows(best_rows[j] as u32))).collect();
            Turn::Rounds(chosen)
        }
    }

    /// Chunks are cut into parts while one is in the lanes, when somebody reads beside one who writes,
    /// and for a chat that is alone but was not a minute ago: the next one may come at any moment.
    pub(crate) fn cutting(&self, now: Time) -> bool {
        let alone = self.open() == 1 && self.had_company(now);
        !self.lanes.is_empty() || (self.running.iter().any(Running::writes) || alone) && self.who_reads(Chunks::InParts).is_some()
    }

    fn had_company(&self, now: Time) -> bool {
        self.company.is_some_and(|at| now.0 - at.0 <= self.settings.company_us)
    }

    /// After every part each writer is owed one round. Put the ready writer with the fewest rows
    /// first so Board X's line frees up as early as possible for the next part.
    fn beside_parts(&self, now: Time) -> Turn {
        let writers = self.running.iter().filter(|r| r.writes()).count();
        if writers == 0 {
            let parts = if self.had_company(now) { Parts::One } else { Parts::All };
            return if self.in_line() >= self.stages() { Turn::Wait } else { self.next_part(parts) };
        }
        if self.in_line() >= writers + 2 {
            return Turn::Wait;
        }
        let parts = self.flight.iter().filter(|f| f.is_part()).count();
        let writer = |chat: ChatNo| self.running.iter().find(|r| r.chat.no == chat);
        // While a part is in flight and none of this cycle's owed writers have gone out yet,
        // wait for the previous cycle's writers (already ahead of the part) to report their
        // next widths so a wide writer does not lock itself into slot A ahead of shorter ones.
        let all_ready = self.owed.iter().all(|&c| writer(c).is_some_and(Running::can_write));
        if self.had.is_empty() && parts > 0 && self.lanes.first_busy() && self.owed.len() > 1 && !all_ready {
            return Turn::Wait;
        }
        let end = self.settings.longest.0 - 1;
        let mut ready_owed: Vec<(Rows, usize, &Running)> = self
            .owed
            .iter()
            .enumerate()
            .filter_map(|(pos, &chat)| {
                let r = writer(chat).filter(|r| r.can_write())?;
                Some((Self::round_rows(r, end, Rows(u32::MAX)), pos, r))
            })
            .collect();
        ready_owed.sort_by_key(|&(rows, pos, _)| (rows, pos));
        if ready_owed.is_empty() {
            return if self.owed.is_empty() && parts < 2 { self.next_part(Parts::One) } else { Turn::Wait };
        }
        let max_rows = self.model.multi_write_rows().min(8);
        if max_rows > 1
            && ready_owed.len() >= 2
            && let Some(times) = self.model.write_times()
        {
            return self.pack_beside_parts(&ready_owed, max_rows, times);
        }
        Turn::Round(ready_owed[0].2.chat.no)
    }

    /// Pack owed writers beside a long prompt only where BOTH the reader gains (shorter total write
    /// time between parts) and the writers gain (higher expected words per part-plus-write cycle).
    fn pack_beside_parts(&self, ready_owed: &[(Rows, usize, &Running)], max_rows: usize, times: &WriteTimes) -> Turn {
        let part_us = u64::from(times.part_us());
        let end = self.settings.longest.0 - 1;
        let sure = Chance::SURE.parts();
        let pool_len = ready_owed.len().min(8);

        let mut max_r = [1usize; 8];
        let mut solo_r = [1usize; 8];
        let mut solo_w = [0u64; 8];
        let mut solo_us = [0u64; 8];
        let mut marg = [[0u64; 5]; 8];
        for (i, &(srows, _, r)) in ready_owed[..pool_len].iter().enumerate() {
            max_r[i] = Desk::<M>::all_round_rows(r, end, Rows(6)).0 as usize;
            solo_r[i] = (srows.0 as usize).min(6);
            solo_us[i] = u64::from(times.us(1, solo_r[i]));
            let Doing::Writing { next: Next::Ready { drafts }, .. } = &r.doing else { unreachable!() };
            let drafts_avail = max_r[i] - 1;
            match drafts {
                Proposed::Here(d) if !d.chances.is_empty() => {
                    for j in 0..drafts_avail {
                        marg[i][j] = d.chances[j].parts();
                    }
                }
                _ => {
                    marg[i][..drafts_avail].fill(sure);
                }
            }
            solo_w[i] = sure + marg[i][..solo_r[i] - 1].iter().sum::<u64>();
        }

        // Start with the shortest-width owed writer (index 0) and greedily add up to 3 partners
        // whenever adding the partner strictly reduces total write time AND improves writers' rate.
        let mut group = [0usize; 4];
        let mut group_len = 1usize;
        let mut group_rows = [solo_r[0], 0, 0, 0];
        let mut used = [false; 8];
        used[0] = true;

        while group_len < 4 {
            let sep_w_cur: u64 = group[..group_len].iter().map(|&i| solo_w[i]).sum();
            let sep_us_cur: u64 = group[..group_len].iter().map(|&i| solo_us[i]).sum();
            let mut best_cand: Option<(usize, [usize; 4], u64, u64)> = None;

            for cand in 1..pool_len {
                if used[cand] {
                    continue;
                }
                let k = group_len + 1;
                let mut trial = group;
                trial[group_len] = cand;
                let sep_w = sep_w_cur + solo_w[cand];
                let sep_us = sep_us_cur + solo_us[cand];

                // Optimal concave row allocation for `trial[..k]` up to `max_rows`.
                let mut rows = [1usize; 4];
                let mut total_r = k;
                let mut words = (k as u64) * sure;
                let mut best_w = 0u64;
                let mut best_t = u64::MAX;
                let mut best_rows = rows;
                let us0 = u64::from(times.us(k, total_r));
                if us0 > 0 && us0 < sep_us {
                    best_w = words;
                    best_t = us0;
                }
                while total_r < max_rows {
                    let mut pick = None;
                    let mut pick_gain = 0u64;
                    for j in 0..k {
                        let ci = trial[j];
                        if rows[j] < max_r[ci] {
                            let g = marg[ci][rows[j] - 1];
                            if pick.is_none() || g > pick_gain {
                                pick = Some(j);
                                pick_gain = g;
                            }
                        }
                    }
                    let Some(j) = pick else { break };
                    rows[j] += 1;
                    total_r += 1;
                    words += pick_gain;
                    let us = u64::from(times.us(k, total_r));
                    if us > 0
                        && us < sep_us
                        && (best_w == 0
                            || u128::from(words) * u128::from(part_us + best_t)
                                > u128::from(best_w) * u128::from(part_us + us))
                    {
                        best_w = words;
                        best_t = us;
                        best_rows = rows;
                    }
                }
                if best_w == 0 {
                    continue;
                }
                // Require BOTH reader gain (`best_t < sep_us`, checked above) AND writer gain.
                if u128::from(best_w) * u128::from(part_us + sep_us)
                    > u128::from(sep_w) * u128::from(part_us + best_t)
                    && best_cand.is_none_or(|(_, _, bw, bt)| {
                        u128::from(best_w) * u128::from(part_us + bt)
                            > u128::from(bw) * u128::from(part_us + best_t)
                    })
                {
                    best_cand = Some((cand, best_rows, best_w, best_t));
                }
            }
            let Some((cand, rows, _, _)) = best_cand else { break };
            used[cand] = true;
            group[group_len] = cand;
            group_len += 1;
            group_rows = rows;
        }

        if group_len == 1 {
            Turn::Round(ready_owed[group[0]].2.chat.no)
        } else {
            let chosen = (0..group_len)
                .map(|j| (ready_owed[group[j]].2.chat.no, Rows(group_rows[j] as u32)))
                .collect();
            Turn::Rounds(chosen)
        }
    }

    fn next_part(&self, parts: Parts) -> Turn {
        let due = if !self.lanes.has_room() {
            None
        } else if let Some(chat) = self.lanes.reserved(&self.model) {
            (self.lanes.reserved_ready(&self.model)
                && self.running.iter().any(|r| r.chat.no == chat && r.reads()))
                .then_some(Due::Here(chat))
        } else {
            self.who_reads(Chunks::InParts)
        };
        let enter = match due {
            None => Enter::Nobody,
            Some(Due::Here(chat)) => Enter::One(Reader::Here(chat)),
            Some(Due::Waiting) => self.who_comes_in().map_or(Enter::NoneCould, |entry| Enter::One(Reader::New(entry))),
        };
        Turn::Part { enter, parts }
    }

    /// Ends of prompts first. Otherwise those who wait and those who read take turns, and among the readers the one whose last chunk is oldest.
    fn who_reads(&self, chunks: Chunks) -> Option<Due> {
        let mut readers: Vec<&Running> = self.running.iter().filter(|r| r.reads()).collect();
        let lineup = if chunks == Chunks::Whole { self.lineup() } else { Lineup::None };
        if lineup == Lineup::LongestFirst {
            let longest = readers.iter().map(|r| r.left()).max();
            readers.retain(|r| Some(r.left()) == longest);
        }
        let furthest = readers.iter().map(|r| self.stretch(r)).max().unwrap_or(Stretch::Head);
        readers.retain(|r| self.stretch(r) == furthest);

        let second = chunks == Chunks::Whole && self.chunks_in_a_row == 1;
        let their_turn = match lineup {
            Lineup::None => furthest == Stretch::Head && (readers.is_empty() || self.reader_was_last && !second),
            Lineup::LetIn => true,
            Lineup::LongestFirst => false,
        };
        if their_turn && self.door_is_open() { Some(Due::Waiting) } else { oldest(readers.into_iter()).map(Due::Here) }
    }

    pub(crate) fn stretch(&self, reader: &Running) -> Stretch {
        let tail = self.model.sizes().tail.min(reader.whole());
        match reader.left().cmp(&tail) {
            std::cmp::Ordering::Greater => Stretch::Head,
            std::cmp::Ordering::Equal => Stretch::Tail,
            std::cmp::Ordering::Less => Stretch::TailBegun,
        }
    }

    /// Somebody waits, there is a slot, and who wants to be alone stays alone: nobody joins it, and it joins nobody.
    pub(crate) fn door_is_open(&self) -> bool {
        let empty = self.running.is_empty() && self.lanes.is_empty();
        let alone_is_next = self.next_in_line().is_some_and(|w| w.chat.ask.alone);
        let alone_runs = self.running.iter().any(|r| r.chat.ask.alone);
        !self.waiting.is_empty() && self.slots.iter().any(Slot::is_free) && !alone_runs && (empty || !alone_is_next)
    }

    /// First come, first served, when it is the turn of those who wait. One that awaits a slot is passed over; one that wants to be alone is not, or it might wait for good.
    fn next_in_line(&self) -> Option<&Waiting<M::Memory>> {
        self.waiting.iter().find(|w| w.chat.ask.alone || !self.awaits_a_slot(&w.chat))
    }

    /// It goes on where a chat has just ended whose last chunk is not through: it waits for that slot.
    fn awaits_a_slot(&self, chat: &Chat) -> bool {
        self.leaving.iter().any(|gone| {
            let enough = gone.record.done.0.saturating_sub(self.model.reach().0).max(1);
            gone.record.shared(&chat.ask.question.prompt).0 >= enough
        })
    }

    /// Who comes in, and where it goes on: where its own rows reach furthest. Those in the store must be brought, that pays from a chunk more on.
    pub(crate) fn who_comes_in(&self) -> Option<Entry> {
        let waiting = self.next_in_line()?;
        let Waiting { chat, offer, .. } = waiting;
        let free = || (0..).map(SlotNo).zip(&self.slots).filter(|(_, slot)| slot.is_free());
        let here = self.earlier_rows(&chat.ask, Some((&waiting.verified, &waiting.lazy_prefix)), free());
        let pays_from = here.map_or(Pos::ZERO, |(_, start)| start.at().plus(self.model.sizes().chunk));
        let saved = offer.as_ref().filter(|offer| offer.at >= pays_from && !chat.ask.every_row);
        let (slot, start) = here.filter(|_| saved.is_none()).or_else(|| {
            // It takes a slot that keeps nothing, else the one given back longest ago.
            let given_back = |slot: &Slot<_>| if let Holds::Kept { since, .. } = slot.holds { since } else { 0 };
            let (slot, _) = free().min_by_key(|(_, slot)| given_back(slot))?;
            Some((slot, saved.map_or(Start::Empty, |offer| Start::Store { at: offer.at, entry: offer.entry, of: offer.of })))
        })?;
        Some(Entry { chat: chat.no, slot, start })
    }

    /// The slot in which the chat's own rows reach furthest.
    pub(crate) fn earlier_rows<'a>(
        &'a self,
        ask: &Ask,
        cached: Option<(&'a crate::prefix::Verified, &'a crate::prefix::LazyPrefix)>,
        slots: impl Iterator<Item = (SlotNo, &'a Slot<M::Memory>)>,
    ) -> Option<(SlotNo, Start)> {
        if ask.every_row {
            return None;
        }
        let words = &ask.question.prompt;
        let query_prefix = || {
            let (verified, lazy) = cached?;
            Some(verified.prefix().unwrap_or_else(|| lazy.0.get_or_init(|| crate::prefix::Prefix::of(words))))
        };
        let found = slots.filter_map(|(no, slot)| {
            if let Some((verified, _)) = cached
                && let Some(start) = verified.hit(no, slot.cache.version)
            {
                return Some((no, start?));
            }
            Some((
                no,
                self.model.pick_up_with_prefix(
                    &slot.memory,
                    slot.record(),
                    words,
                    Some(&slot.cache.record),
                    Some(&slot.cache.copy),
                    &query_prefix,
                )?,
            ))
        });
        let copied = |start: &Start| matches!(start, Start::Slot { from_copy: true, .. });
        found.min_by_key(|(_, start)| (Reverse(start.at()), copied(start)))
    }
}

/// The one whose last order is oldest.
pub(crate) fn oldest<'a>(chats: impl Iterator<Item = &'a Running>) -> Option<ChatNo> {
    chats.min_by_key(|r| r.last).map(|r| r.chat.no)
}
