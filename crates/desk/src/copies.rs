// SPDX-License-Identifier: Apache-2.0
//! Verified continuations from this chat. Positions are exclusive ends.
//! The index borrows the chat's text on every call. No words are duplicated.
use crate::{Chance, Drafts, Rows, Word};

#[cfg(test)]
#[path = "copy_tests.rs"]
mod tests;

const KEY: usize = 6;
const LONGEST: usize = 70;
const ORDINARY: usize = 7;
const WIDE: usize = 15;
const RECENT: usize = 8;

#[derive(Clone, Copy)]
pub(crate) struct Text<'a>(pub &'a [Word], pub &'a [Word]);

impl Text<'_> {
    pub(crate) fn len(self) -> usize {
        self.0.len() + self.1.len()
    }

    pub(crate) fn word(self, i: usize) -> Word {
        if i < self.0.len() { self.0[i] } else { self.1[i - self.0.len()] }
    }

    // Mixing only selects a chain. Every hit is checked word by word.
    fn bucket(self, end: usize, count: usize) -> usize {
        let mut h = 0u32;
        for i in end - KEY..end {
            h = h.rotate_left(5).wrapping_add(self.word(i).0).wrapping_mul(0x9e37_79b1);
        }
        h as usize % count
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(test, derive(Hash))]
struct Sample {
    offered: u8,
    right: u8,
}

#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(test, derive(Hash))]
struct Scores {
    recent: [Sample; RECENT],
    next: usize,
}

impl Scores {
    fn record(&mut self, offered: usize, right: usize) {
        assert!(right <= offered);
        if offered > 0 {
            self.recent[self.next] = Sample { offered: offered as u8, right: right as u8 };
            self.next = (self.next + 1) % RECENT;
        }
    }

    fn totals(&self) -> (usize, usize) {
        self.recent.iter().fold((0, 0), |(n, k), r| (n + usize::from(r.offered), k + usize::from(r.right)))
    }

    fn wide(&self) -> bool {
        let (_, right) = self.totals();
        if right < ORDINARY {
            return false;
        }
        let misses = self.recent.iter().filter(|r| r.right < r.offered).count();
        // The second group pays for itself when the chance of reaching
        // it is above one half. Half a success and a failure share a prior.
        let survival = (right as f64 + 0.5) / ((right + misses) as f64 + 1.0);
        survival.powi(8) > 0.5
    }
}

/// How the card's guesses fared in a chat's last rounds, for a family that does not say how sure a guess is. A round weighs a sixteenth less than the one after it,
/// so a chat that goes from prose to code is known for it after a dozen rounds. One right guess and one wrong one stand before the first round, and a chat whose
/// guesses are not checked drifts back to them: then it is worth a try again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Luck {
    right: u32,
    broken: u32,
    /// What the next round checks is none of the card's guesses.
    aside: bool,
}

impl Luck {
    const ONE: u32 = 1 << 10;

    /// The next round checks words that do not come from the card. It says nothing of how the card's guesses fare.
    pub(crate) fn set_aside(&mut self) {
        self.aside = true;
    }

    /// So many guesses were checked in this round, and so many were right before the first wrong one.
    pub(crate) fn round(&mut self, checked: usize, right: usize) {
        assert!(right <= checked);
        if std::mem::take(&mut self.aside) {
            return;
        }
        self.right = self.right - self.right / 16 + right as u32 * Self::ONE;
        self.broken = self.broken - self.broken / 16 + u32::from(right < checked) * Self::ONE;
    }

    /// Of each of the next guesses the chance that it is right with all before it.
    pub(crate) fn chances(self, count: usize) -> Vec<Chance> {
        let each = (self.right + Self::ONE) as f32 / (self.right + self.broken + 2 * Self::ONE) as f32;
        (1..=count as i32).map(|i| Chance::of(each.powi(i)).expect("a part of one")).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(test, derive(Hash))]
pub(crate) struct Pick {
    from: usize,
    at: usize,
    width: usize,
    leading: bool,
    matched: usize,
}

impl Pick {
    pub(crate) fn rows(self) -> Rows {
        Rows(1 + self.width as u32)
    }

    /// Its first words only. None: not one of them.
    pub(crate) fn cut(self, words: u32) -> Option<Self> {
        let width = self.width.min(words as usize);
        (width > 0).then_some(Self { width, ..self })
    }

    pub(crate) fn drafts(self, text: Text<'_>) -> Drafts {
        assert_eq!(text.len(), self.at);
        Drafts { chances: vec![], words: (self.from..self.from + self.width).map(|i| text.word(i)).collect(), parents: vec![] }
    }
}

/// A periodic continuation. Even when the distance is less than six,
/// every word can be taken from the confirmed prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Repeat(std::num::NonZeroUsize);

impl Repeat {
    pub(crate) fn word(self, text: Text<'_>, offset: usize) -> Word {
        let distance = self.0.get();
        text.word(text.len() - distance + offset % distance)
    }

    pub(crate) fn take(self, text: Text<'_>, skip: usize, rows: usize) -> Vec<Word> {
        (0..rows).map(|i| self.word(text, skip + i)).collect()
    }

    #[cfg(test)]
    pub(crate) fn six(self, text: Text<'_>, skip: usize) -> [Word; 6] {
        std::array::from_fn(|i| self.word(text, skip + i))
    }

    pub(crate) fn pick_wide(self, text: Text<'_>, width: Rows) -> Pick {
        let at = text.len();
        Pick { at, from: at - self.0.get(), width: width.0 as usize - 1, leading: true, matched: 8 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(test, derive(Hash))]
enum Checking {
    Copied(Pick),
    Card(usize),
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(test, derive(Hash))]
pub(crate) struct Copies {
    prompt: usize,
    window: usize,
    // Each six-word ending has one link to an older ending. Two cursors
    // per bucket let us jump across arbitrarily many nearby repetitions.
    heads: Vec<[u32; 2]>,
    older: Vec<u32>,
    copied: Scores,
    card: Scores,
    cautious: usize,
    resume: Option<(usize, usize)>,
    declined: Option<Pick>,
    checking: Option<Checking>,
}

impl Copies {
    /// Follow the most recent exact match of eight confirmed words
    /// and the actual five proposals, including a short repetition.
    /// Bounded in steps alone so false `KEY`-word matches in code or tables do not hide
    /// an earlier source while repetitive prompts stay bounded per round.
    pub(crate) fn repeat(&self, text: Text<'_>, guesses: &[Word]) -> Option<Repeat> {
        const MATCH: usize = 8;
        const STEPS: usize = 4096;
        let at = text.len();
        let g = guesses.len();
        if !(5..=7).contains(&g) || at <= MATCH {
            return None;
        }
        let tail: [Word; MATCH] = std::array::from_fn(|i| text.word(at - MATCH + i));
        let mut from = self.older[at - KEY] as usize;
        let mut steps = 0;
        while from >= MATCH && steps < STEPS {
            steps += 1;
            let distance = std::num::NonZeroUsize::new(at - from).expect("earlier ending");
            let source = Repeat(distance);
            let matched = if from + g <= text.0.len() {
                text.0[from..from + g] == *guesses && text.0[from - MATCH..from] == tail
            } else {
                (0..MATCH).all(|i| text.word(from - MATCH + i) == tail[i])
                    && (0..g).all(|i| source.word(text, i) == guesses[i])
            };
            if matched {
                return Some(source);
            }
            from = self.older[from - KEY] as usize;
        }
        None
    }

    pub(crate) fn new(prompt: usize, limit: usize, window: usize) -> Self {
        let buckets = limit.div_ceil(8).clamp(1, 32768);
        Self {
            prompt,
            window,
            heads: vec![[0; 2]; buckets],
            older: Vec::with_capacity(limit.min(262144)),
            copied: Scores::default(),
            card: Scores::default(),
            cautious: 0,
            resume: None,
            declined: None,
            checking: None,
        }
    }

    /// Reset per-run scoring and in-flight proposal state after an interruption
    /// while keeping the learned word index (`heads`, `older`).
    pub(crate) fn reset_run(&mut self) {
        self.copied = Scores::default();
        self.card = Scores::default();
        self.cautious = 0;
        self.resume = None;
        self.declined = None;
        self.checking = None;
    }

    /// Called only on committed text, never on a proposed suffix.
    pub(crate) fn learn(&mut self, text: Text<'_>) {
        for end in self.older.len() + KEY..=text.len() {
            let slot = text.bucket(end, self.heads.len());
            self.older.push(self.heads[slot][0]);
            self.heads[slot][0] = end as u32;
            if end > self.window + KEY {
                let old = end - self.window - 1;
                let at = text.bucket(old, self.heads.len());
                self.heads[at][1] = old as u32;
            }
        }
        if let Some(p) = self.declined
            && text.len() >= p.at + p.width
        {
            let right = (0..p.width).take_while(|&i| text.word(p.from + i) == text.word(p.at + i)).count();
            self.copied.record(p.width, right);
            self.declined = None;
        }
    }

    fn find(&self, text: Text<'_>, width: usize) -> Option<Pick> {
        let at = text.len();
        if at < KEY + width {
            return None;
        }
        let mut best = 0;
        let mut pick = None;
        let heads = self.heads[text.bucket(at, self.heads.len())];
        for (zone, head) in heads.into_iter().enumerate() {
            let mut next = head as usize;
            let mut matches = 0;
            while next > 0 && matches < 8 {
                let from = next;
                if zone == 0 && at - from > self.window {
                    break;
                }
                next = self.older[from - KEY] as usize;
                if from + width > at || (from..from + width).any(|i| talk::pictures::is_cell(text.word(i))) {
                    continue;
                }
                let mut same = 0;
                while same < LONGEST.min(from) && text.word(from - 1 - same) == text.word(at - 1 - same) {
                    same += 1;
                }
                if same < KEY {
                    continue;
                }
                matches += 1;
                if same <= best || (same < 12 && (at < self.cautious || from + width > self.prompt)) {
                    continue;
                }
                let leading = at - same <= self.prompt
                    || self.resume.is_some_and(|(a, b)| (a..=a + 64).contains(&at) && (b..=b + 64).contains(&from));
                let need = if leading {
                    KEY
                } else if zone == 1 {
                    8
                } else {
                    LONGEST
                };
                if same >= need {
                    best = same;
                    pick = Some(Pick { from, at, width, leading, matched: same });
                    if same == LONGEST {
                        break;
                    }
                }
            }
            if best == LONGEST {
                break;
            }
        }
        if let Some(p) = &mut pick {
            let cap = p.from.min(1024);
            while p.matched < cap && text.word(p.from - 1 - p.matched) == text.word(p.at - 1 - p.matched) {
                p.matched += 1;
            }
        }
        pick
    }

    pub(crate) fn propose(&self, text: Text<'_>, allowed: Rows, solo: bool) -> Option<Pick> {
        let room = allowed.0 as usize - 1;
        if room == 0 {
            return None;
        }
        if solo
            && room >= WIDE
            && self.copied.wide()
            && let Some(pick) = self.find(text, WIDE)
        {
            return Some(pick);
        }
        let mut pick = self.find(text, room.min(ORDINARY))?;
        let misses = self.copied.recent.iter().filter(|r| r.right < r.offered).count();
        // Without prior misses, a long unbroken match (>= 30 words) widens immediately.
        // Once misses have occurred, only proven copy history (`copied.wide()`) widens to 16 rows.
        if solo
            && room >= WIDE
            && misses == 0
            && pick.matched >= 2 * WIDE
            && pick.at >= self.cautious
            && pick.from + WIDE <= pick.at
            && !(pick.from + pick.width..pick.from + WIDE).any(|i| talk::pictures::is_cell(text.word(i)))
        {
            pick.width = WIDE;
        }
        Some(pick)
    }

    /// Per-word survival probability combining the last eight copies with the consecutive match
    /// length `n` (`1 - 1.2 / n`, UPSTREAM TensorFold #151) as one Beta posterior: history contributes
    /// `(right + ORDINARY, misses + 0.5)` and match length contributes `0.25 * (n - 1.2, 1.2)`.
    /// Both signals always have a say: a 20-word shared prefix cannot erase repeated misses,
    /// while a genuinely long verbatim passage smoothly raises confidence.
    fn each_chance(&self, p: Pick) -> f32 {
        let (_, right) = self.copied.totals();
        let misses = self.copied.recent.iter().filter(|r| r.right < r.offered).count();
        let n = p.matched as f32;
        let len_good = (n - 1.2).max(0.0);
        let len_bad = n - len_good;
        let w = if p.at >= self.cautious { 0.25 } else { 0.0 };
        let good = (right + ORDINARY) as f32 + w * len_good;
        let bad = misses as f32 + 0.5 + w * len_bad;
        (good / (good + bad)).clamp(0.0, 1.0)
    }

    /// How likely each word of a copy is taken, combining history and consecutive match length.
    pub(crate) fn chances(&self, p: Pick) -> Vec<Chance> {
        let each = self.each_chance(p);
        (1..=p.width as i32).map(|i| Chance::of(each.powi(i)).expect("a part of one")).collect()
    }

    /// Whether the chat most likely goes on with its copy behind these words, so that nobody needs other guesses for its next round. A round without them is shorter by the
    /// guesser's time. Where the copy breaks off after all, the next round has one word to check and brings one, where the guesses would have brought one or two more. With a
    /// guesser that takes a fifth of the round (MEASURED 2026-12-30, Qwen4 on four V100s: .95 of 5.1 ms, 2.7 words a round in code) it pays from three in four on.
    pub(crate) fn goes_on(&self, p: Pick) -> bool {
        self.chances(p).last().is_some_and(|all| 5 * all.parts() >= 4 * Chance::SURE.parts())
    }

    pub(crate) fn pays(&self, p: Pick, neural: usize, all_copy: bool) -> bool {
        if neural == 0 {
            return true;
        }
        let (n, hits) = self.card.totals();
        let (c, kept) = self.copied.totals();
        // Start with one successful copy and half of a card proposal.
        // Compare predicted output per round at the ordinary width, combining history and match length.
        let k = p.width.min(ORDINARY) as f64;
        let hist_copy = 1.0 + k * (kept as f64 + k) / (c as f64 + k);
        let each = self.each_chance(p) as f64;
        let by_posterior = 1.0 + (1..=p.width.min(ORDINARY) as i32).map(|i| each.powi(i)).sum::<f64>();
        let copy = 0.5 * (hist_copy + by_posterior);
        let rate = if n == 0 { 0.5 } else { hits as f64 / n as f64 };
        let card = 1.0 + rate * neural as f64;
        copy >= card * if all_copy { 0.9 } else { 1.0 }
    }

    pub(crate) fn issue(&mut self, chosen: Option<Pick>, declined: Option<Pick>, rows: Rows) {
        assert!(self.checking.is_none());
        if self.declined.is_none() {
            self.declined = declined;
        }
        self.checking = Some(match chosen {
            Some(p) => Checking::Copied(p),
            None => Checking::Card(rows.0 as usize - 1),
        });
    }

    /// Whether what this round checked was a copy, and no guess of the card's.
    pub(crate) fn observe(&mut self, accepted: usize) -> bool {
        match self.checking.take() {
            None => false,
            Some(Checking::Card(n)) => {
                self.card.record(n, accepted);
                false
            }
            Some(Checking::Copied(p)) => {
                self.copied.record(p.width.min(ORDINARY), accepted.min(ORDINARY));
                if p.width > ORDINARY && accepted >= ORDINARY {
                    self.copied.record(p.width - ORDINARY, accepted - ORDINARY);
                }
                if accepted * 2 < p.width.min(ORDINARY) {
                    self.cautious = p.at + accepted + 1 + 16;
                } else if p.leading {
                    self.resume = Some((p.at + accepted, p.from + accepted));
                }
                true
            }
        }
    }
}
