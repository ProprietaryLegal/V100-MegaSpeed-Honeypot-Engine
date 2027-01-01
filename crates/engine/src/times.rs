// SPDX-License-Identifier: Apache-2.0
//! Timing a team at startup. The list is fixed before any rank runs. A clock can stop the start,
//! never change which round comes next on one of the cards.
use desk::Drafter;
use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Instant;
use units::{Rows, Time};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub chats: u8,
    pub width: Rows,
    pub guesses: Rows,
}

impl Shape {
    fn rows(self) -> Rows {
        Rows(u32::from(self.chats) * self.width.0)
    }

    fn blocks(self) -> Rows {
        Rows(u32::from(self.chats) * (1 + self.guesses.0))
    }
}

pub struct Trials {
    pub shapes: Vec<Shape>,
    widest: Rows,
    limits: Vec<Rows>,
    /// None: the rounds make always the same guesses, or none.
    drafter: Option<Drafter>,
}

pub struct Prices {
    pub times: Vec<Vec<Time>>,
    pub guesses: Vec<Rows>,
}

/// Chats, words of each in a round without guesses, guesses of each behind one word.
type Rounds = [(u8, &'static [u32], &'static [u32]); 7];

const FULL: Rounds = [
    (2, &[4, 5, 6, 8], &[1, 3, 4, 7]), (3, &[3, 6, 8], &[5, 7]), (4, &[2, 4, 8], &[7]), (6, &[2, 6], &[5, 6]),
    (8, &[2, 3, 4, 5, 6, 7, 8], &[1, 2, 3, 5, 6, 7]), (12, &[2], &[]), (16, &[2], &[]),
];
/// Enough for eight chats and more with a drafter whose guesses are one block. With the tables below, which were measured by hand on one, two and four cards, it chooses
/// as well as the full list, also when every lap is off by one in a hundred: 0.3 per cent fewer words a second than with a perfect table. It takes a third less time.
const BLOCK: Rounds = [
    (2, &[4], &[3]), (3, &[3, 6], &[]), (4, &[], &[]), (6, &[6], &[5, 6]), (8, &[2, 3, 4, 5, 6, 7, 8], &[1, 2, 3, 5, 6, 7]), (12, &[], &[]), (16, &[], &[]),
];

/// How many launches of at most `chunk` rows a drafter needs for `chats` writers of `1 + guesses` rows each (never splitting a chat).
fn chunk_launches(chats: u32, guesses: u32, chunk: u32) -> u32 {
    if guesses == 0 { 0 } else { chats.div_ceil((chunk / (1 + guesses)).max(1)) }
}

/// The largest guess count in `1..=most` that takes each achievable launch count for `chats` writers.
fn chunk_probes(chats: u32, most: u32, chunk: u32) -> Vec<u32> {
    let mut best = BTreeMap::new();
    for g in 1..=most {
        best.insert(chunk_launches(chats, g, chunk), g);
    }
    best.into_values().collect()
}

/// Target widths timed for a chunked drafter (hitting 8, 16, 24, 32, 48, 64 rows across chat counts).
const CHUNKED_WIDTHS: [(u8, &[u32]); 5] = [
    (2, &[4, 8]), (3, &[3, 5, 6, 8]), (4, &[2, 4, 8]), (6, &[2, 4, 6]), (8, &[2, 3, 4, 6, 8]),
];

impl Trials {
    pub fn new(widest: Rows, limits: &[Rows], drafter: Option<Drafter>) -> Self {
        let slots = limits.len() as u8;
        let drafting = drafter.is_some();
        // No round has more rows of a chat: its word and as many guesses as it may get, or a whole chain of eight that a form can prove where one chat gets no guesses.
        let longest = if limits[0].0 == 0 { 8 } else { 1 + limits.iter().map(|n| n.0).max().expect("a team has a chat") };
        let limits = if drafting { limits.to_vec() } else { vec![Rows(0); limits.len()] };
        let mut shapes = Vec::new();
        let mut add = |chats: u8, width: u32, guesses: Rows| {
            let shape = Shape { chats, width: Rows(width), guesses };
            if chats <= slots && width <= longest && shape.rows() <= widest && !shapes.contains(&shape) {
                shapes.push(shape);
            }
        };
        if let Some(Drafter::Chunked { chunk, most: cap, .. }) = drafter {
            for width in 1..=8 {
                add(1, width, limits[0].min(Rows(cap)));
            }
            add(1, 1, Rows(0));
            for (chats, widths) in CHUNKED_WIDTHS {
                if chats > slots { break }
                let most = limits[usize::from(chats) - 1].0.min(cap);
                add(chats, 1, Rows(0));
                for g in chunk_probes(u32::from(chats), most, chunk) {
                    add(chats, 1, Rows(g));
                }
                for &width in widths {
                    add(chats, width, Rows(0));
                }
            }
            if slots > 1 {
                let most = limits[usize::from(slots) - 1].0.min(cap);
                add(slots, 1, Rows(0));
                for g in chunk_probes(u32::from(slots), most, chunk) {
                    add(slots, 1, Rows(g));
                }
            }
            return Self { shapes, widest, limits, drafter };
        }
        // A drafter that runs once more for each guess: all its guesses against none say what a run costs, for every number of chats.
        let levels = matches!(drafter, Some(Drafter::Levels(_)));
        // Solo bodies are already recorded with their full proposals. Price their block
        // from the paired trials below. When there is only one slot, measure it directly.
        let block = slots >= 8 && matches!(drafter, Some(Drafter::Block));
        for &width in if block { &[1, 8][..] } else { &[1, 2, 3, 4, 5, 6, 7, 8] } {
            add(1, width, limits[0]);
        }
        if drafting && (slots == 1 || levels) {
            add(1, 1, Rows(0));
        }
        // Run each pair together so cooling or heating between groups cannot mask the
        // drafter's cost. At eight chats measure both sides of the 16, 24 and 32 row choices.
        let eight = !levels && slots >= 8 && limits[7] >= Rows(3);
        for (chats, widths, guesses) in if block { BLOCK } else { FULL } {
            if chats > slots { break }
            let most = limits[usize::from(chats) - 1];
            let all = [most.0];
            add(chats, 1, Rows(0));
            for &g in if levels { &all[..] } else { guesses } {
                if eight && chats <= 4 && g == 7 { continue }
                add(chats, 1, most.min(Rows(g)));
            }
            for &width in widths {
                add(chats, width, Rows(0));
            }
        }
        if slots > 1 {
            add(slots, 1, Rows(0));
            if levels { add(slots, 1, limits[usize::from(slots) - 1]) }
        }
        Self { shapes, widest, limits, drafter }
    }

    pub fn prices(&self, times: &[Time]) -> Result<Prices, String> {
        if times.len() != self.shapes.len() || times.contains(&Time(0)) {
            return Err("missing or zero time in the list of rounds".into());
        }
        let observed = || self.shapes.iter().copied().zip(times.iter().copied());
        // What the guesses cost: a block of so many words and guesses, chunked launches by (launches, chats), or one level more for so many chats.
        let levels = matches!(self.drafter, Some(Drafter::Levels(_)));
        let chunked = match self.drafter {
            Some(Drafter::Chunked { chunk, .. }) => Some(chunk),
            _ => None,
        };
        let mut parts = BTreeMap::new();
        let mut by_launch: BTreeMap<u32, BTreeMap<u32, Time>> = BTreeMap::new();
        if let Some(chunk) = chunked {
            for (trial, time) in observed().filter(|(s, _)| s.width == Rows(1) && s.guesses.0 > 0) {
                let (_, base) = observed().find(|(s, _)| *s == Shape { guesses: Rows(0), ..trial }).expect("paired trial");
                let cost = Time(time.0.saturating_sub(base.0));
                let launches = chunk_launches(u32::from(trial.chats), trial.guesses.0, chunk);
                let entry = by_launch.entry(launches).or_default().entry(u32::from(trial.chats)).or_insert(Time(0));
                *entry = (*entry).max(cost);
            }
            for column in by_launch.values_mut() {
                level(column.values_mut());
            }
        } else {
            for (trial, time) in observed().filter(|(s, _)| s.width == Rows(1) && s.guesses.0 > 0) {
                if trial.chats == 1 && self.limits.len() > 1 && !levels { continue }
                let (_, base) = observed().find(|(s, _)| *s == Shape { guesses: Rows(0), ..trial }).expect("paired trial");
                let (at, runs) = if levels { (u32::from(trial.chats), u64::from(trial.guesses.0)) } else { (trial.blocks().0, 1) };
                parts.insert(at, Time(time.0.saturating_sub(base.0) / runs));
            }
            level(parts.values_mut());
        }
        let draft = |chats: usize, guesses: Rows| match guesses.0 {
            0 => Time(0),
            n if chunked.is_some() => {
                let chunk = chunked.unwrap();
                let need = chunk_launches(chats as u32, n, chunk);
                let mut curve: BTreeMap<u32, Time> = by_launch.iter().map(|(&l, col)| (l, between(col, chats as u32, false))).collect();
                level(curve.values_mut());
                between(&curve, need, false)
            }
            n if levels => Time(u64::from(n) * between(&parts, chats as u32, false).0),
            n => between(&parts, (1 + n) * chats as u32, true),
        };
        let target = observed().filter(|(s, _)| s.chats == 1 || s.guesses.0 == 0).map(|(s, time)| {
            let cost = time.0.saturating_sub(draft(s.chats.into(), s.guesses).0);
            (s.chats, s.rows(), Time(cost))
        });
        let mut times = surface(self.limits.len() as u8, self.widest, target);
        if times[0][0].0 == 0 {
            return Err("the drafter alone took the whole round".into());
        }
        let mut guesses = Vec::new();
        for (index, (&most, line)) in self.limits.iter().zip(&mut times).enumerate() {
            let chats = index + 1;
            let g = match self.drafter {
                Some(drafter) if most.0 > 0 => {
                    let room = Rows(self.widest.0 - chats as u32);
                    drafter.best_guesses(chats, most, room, |rows, g| Time(line[rows.0 as usize - 1].0 + draft(chats, g).0))
                }
                _ => Rows(0),
            };
            guesses.push(g);
            let extra = draft(chats, g);
            for price in line {
                price.0 += extra.0;
            }
        }
        level_chats(&mut times);
        Ok(Prices { times, guesses })
    }
}

/// Interpolate among chats and inside each group of eight rows. A new group costs
/// at least its first observation, even if the previous one was much cheaper.
fn between(line: &BTreeMap<u32, Time>, at: u32, steps: bool) -> Time {
    let left = line.range(..=at).next_back();
    let right = line.range(at..).next();
    match (left, right) {
        (Some((&a, &x)), Some((&b, &y))) if a != b => {
            if steps && a.div_ceil(8) != at.div_ceil(8) { return y }
            if steps && b.div_ceil(8) != at.div_ceil(8) { return x }
            Time((x.0 * u64::from(b - at) + y.0 * u64::from(at - a)) / u64::from(b - a))
        }
        (Some((_, &x)), _) | (_, Some((_, &x))) => x,
        _ => unreachable!("every curve has a measurement"),
    }
}

fn surface(slots: u8, widest: Rows, samples: impl IntoIterator<Item = (u8, Rows, Time)>) -> Vec<Vec<Time>> {
    let mut columns = BTreeMap::<u32, BTreeMap<u32, Time>>::new();
    for (chats, rows, time) in samples {
        columns.entry(rows.0).or_default().insert(chats.into(), time);
    }
    for column in columns.values_mut() {
        level(column.values_mut());
    }
    // At a row count measured with only one group size, carry across the cost of additional
    // chats from rows where both sizes were timed. A busy group must not raise the solo price.
    let mut extra = vec![0u64; usize::from(slots)];
    for n in 1..u32::from(slots) {
        let mut changes: Vec<_> = columns.values().filter(|c| {
            *c.first_key_value().unwrap().0 <= n && *c.last_key_value().unwrap().0 > n
        }).map(|c| between(c, n + 1, false).0 - between(c, n, false).0).collect();
        changes.sort_unstable();
        extra[n as usize] = extra[n as usize - 1] + if changes.is_empty() { 0 } else { changes[changes.len() / 2] };
    }
    (1..=slots).map(|chats| {
        let mut line: BTreeMap<_, _> = columns.iter().map(|(&r, c)| {
            let at = u32::from(chats).clamp(*c.first_key_value().unwrap().0, *c.last_key_value().unwrap().0);
            let price = between(c, at, false).0 + extra[usize::from(chats) - 1];
            (r, Time(price.saturating_sub(extra[at as usize - 1])))
        }).collect();
        level(line.values_mut());
        (1..=widest.0).map(|r| between(&line, r, true)).collect()
    }).collect()
}

fn level<'a>(line: impl Iterator<Item = &'a mut Time>) {
    let mut high = Time(0);
    for time in line {
        high = high.max(*time);
        *time = high;
    }
}

fn level_chats(times: &mut [Vec<Time>]) {
    for c in 1..times.len() {
        let (before, rest) = times.split_at_mut(c);
        for (t, &lower) in rest[0].iter_mut().zip(&before[c - 1]) {
            *t = lower.max(*t);
        }
    }
}

/// So often the whole list is gone through. Cards that are slow for a moment then spoil one lap of a few rounds and not all laps of one, and a slow moment only makes
/// longer: the shorter lap counts. The drafter's price is a small difference of two times: one bad figure there makes it dear for good.
pub const TURNS: usize = 2;

/// The shorter lap of each round, from all turns through the list one after the other.
pub fn shorter(laps: &[Time]) -> Vec<Time> {
    let (first, again) = laps.split_at(laps.len() / TURNS);
    assert_eq!(first.len(), again.len(), "every turn goes through the whole list");
    first.iter().zip(again).map(|(a, b)| *a.min(b)).collect()
}

/// A missing rank is fatal even when the first card has sent its figures.
pub fn collect(reports: &Receiver<(usize, Vec<Time>)>, names: &[String], end: Instant) -> Result<Vec<Time>, String> {
    let mut waiting: BTreeMap<_, _> = names.iter().enumerate().collect();
    let mut first = Vec::new();
    let mut count = None;
    while !waiting.is_empty() {
        let (rank, times) = reports.recv_timeout(end.saturating_duration_since(Instant::now())).map_err(|why| {
            let cards = waiting.values().map(|name| name.as_str()).collect::<Vec<_>>().join(", ");
            match why {
                RecvTimeoutError::Timeout => format!("late timing rounds on card {cards}"),
                RecvTimeoutError::Disconnected => format!("lost card {cards} while timing rounds"),
            }
        })?;
        if waiting.remove(&rank).is_none() {
            return Err(format!("unexpected timing report from rank {rank}"));
        }
        if times.is_empty() || count.replace(times.len()).is_some_and(|n| n != times.len()) {
            return Err(format!("incomplete timing report from card {}", names[rank]));
        }
        if rank == 0 {
            first = times;
        }
    }
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Drafter::Block;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    // Measured by hand on V100s at 185 W, 28 December 2026.
    // Target including context and overhead, extra time per group, and the drafter's blocks, in microseconds.
    #[test]
    fn replay_the_hand_measurements() {
        fn check(cards: u32, old: [u32; 16], target: [u64; 64], extra: [u64; 16], blocks: [u64; 64]) {
            let limits: Vec<_> = (1..=16).map(|c| Rows((64 / c - 1).min(7))).collect();
            let trials = Trials::new(Rows(64), &limits, Some(Block));
            let measured: Vec<_> = trials.shapes.iter().map(|s| {
                let block = if s.guesses.0 == 0 { 0 } else { blocks[s.blocks().0 as usize - 1] };
                Time(target[s.rows().0 as usize - 1] + extra[usize::from(s.chats) - 1] + block)
            }).collect();
            let prices = trials.prices(&measured).unwrap();
            let mut misses = Vec::new();
            for (index, want) in old.into_iter().enumerate() {
                let chats = index + 1;
                let got = Block.best_guesses(chats, Rows((64 / chats as u32 - 1).min(7)), Rows(64 - chats as u32), |rows, guesses| {
                    let block = if guesses.0 == 0 { 0 } else { blocks[chats * (1 + guesses.0 as usize) - 1] };
                    Time(target[rows.0 as usize - 1] + extra[index] + block)
                });
                assert!(got.0.abs_diff(want) <= 1, "{cards} cards, {chats} chats: {} instead of {want}", got.0);
                let from_sample = prices.guesses[index].0;
                if from_sample.abs_diff(want) > 1 { misses.push((chats, from_sample, want)); }
            }
            assert!(misses.is_empty(), "{cards} cards, (chats, selected, expected) {misses:?}");
        }
        check(1, [7, 6, 7, 7, 5, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 2],
            [
                22540, 22930, 23265, 23600, 23787, 23975, 24162, 24350, 27923, 28149, 28374, 28600, 28750, 28900, 29050, 29200,
                34436, 34574, 34712, 34849, 34987, 35125, 35262, 35400, 36075, 36750, 37425, 38100, 38775, 39450, 40125, 40800,
                48698, 48998, 49299, 49600, 50267, 50933, 51600, 52267, 52933, 53600, 54267, 54933, 55600, 56267, 56933, 57600,
                58206, 58812, 59419, 60025, 60631, 61238, 61844, 62450, 63056, 63662, 64269, 64875, 65481, 66088, 66694, 67300,
            ],
            [0, 1700, 2100, 2260, 2500, 3000, 3050, 3100, 3300, 3500, 3650, 3800, 4050, 4300, 4350, 4400],
            [
                2600, 2600, 2615, 2630, 2645, 2660, 2675, 2690, 3260, 3270, 3280, 3290, 3300, 3310, 3320, 3330,
                4012, 4025, 4037, 4050, 4062, 4075, 4087, 4100, 4672, 4695, 4717, 4740, 4762, 4785, 4807, 4830,
                5450, 5500, 5550, 5600, 5650, 5700, 5750, 5800, 5850, 5900, 5950, 6000, 6050, 6100, 6150, 6200,
                6288, 6375, 6462, 6550, 6638, 6725, 6812, 6900, 6988, 7075, 7162, 7250, 7337, 7425, 7512, 7600,
            ]);
        check(2, [7, 6, 4, 3, 5, 4, 3, 3, 3, 4, 4, 3, 3, 3, 2, 0],
            [
                12990, 13180, 13400, 13640, 13802, 13965, 14128, 14290, 17451, 17652, 17904, 18155, 18306, 18457, 18609, 18760,
                25504, 25610, 25915, 26220, 26300, 26380, 26460, 26540, 26907, 27275, 27642, 28010, 28377, 28745, 29112, 29480,
                34598, 34819, 35039, 35260, 35713, 36167, 36620, 37073, 37527, 37980, 38433, 38887, 39340, 39793, 40247, 40700,
                41331, 41962, 42594, 43225, 43856, 44488, 45119, 45750, 46381, 47012, 47644, 48275, 48906, 49537, 50169, 50800,
            ],
            [0, 150, 300, 450, 588, 725, 862, 1000, 1100, 1200, 1300, 1400, 1525, 1650, 1775, 1900],
            [
                2150, 2150, 2185, 2220, 2248, 2275, 2302, 2330, 2787, 2825, 2862, 2900, 2930, 2960, 2990, 3020,
                4325, 4350, 4375, 4400, 4425, 4450, 4475, 4500, 4562, 4625, 4688, 4750, 4812, 4875, 4938, 5000,
                5637, 5675, 5712, 5750, 5821, 5892, 5962, 6033, 6104, 6175, 6246, 6317, 6387, 6458, 6529, 6600,
                6688, 6775, 6862, 6950, 7038, 7125, 7212, 7300, 7388, 7475, 7562, 7650, 7738, 7825, 7912, 8000,
            ]);
        check(4, [7, 7, 4, 3, 4, 3, 3, 3, 2, 2, 2, 2, 2, 0, 0, 0],
            [
                7470, 7700, 7800, 7900, 8025, 8150, 8275, 8400, 10200, 10467, 10733, 11000, 11120, 11240, 11360, 11480,
                15012, 15124, 15237, 15349, 15462, 15575, 15687, 15800, 16075, 16350, 16625, 16900, 17175, 17450, 17725, 18000,
                18394, 18788, 19181, 19575, 19969, 20362, 20756, 21150, 21544, 21938, 22331, 22725, 23119, 23512, 23906, 24300,
                24656, 25012, 25369, 25725, 26081, 26438, 26794, 27150, 27506, 27862, 28219, 28575, 28931, 29288, 29644, 30000,
            ],
            [0, 150, 225, 300, 400, 500, 600, 700, 731, 762, 794, 825, 856, 888, 919, 950],
            [
                1250, 1250, 1275, 1300, 1330, 1360, 1380, 1400, 1600, 1650, 1700, 1750, 1775, 1800, 1825, 1850,
                2800, 2829, 2857, 2886, 2914, 2943, 2971, 3000, 3050, 3100, 3150, 3200, 3250, 3300, 3350, 3400,
                3481, 3562, 3644, 3725, 3806, 3888, 3969, 4050, 4131, 4212, 4294, 4375, 4456, 4538, 4619, 4700,
                4769, 4838, 4906, 4975, 5044, 5112, 5181, 5250, 5319, 5388, 5456, 5525, 5594, 5662, 5731, 5800,
            ]);
    }

    #[test]
    fn preserve_the_step_and_level_dips_in_both_directions() {
        // Two chats and four chats, at 4, 8 and 12 rows. At six rows and three chats,
        // half way between 12 and 16 is 14. Nine rows already cost the next block.
        let observations = [(2, 4, 10), (4, 4, 14), (2, 8, 14), (4, 8, 18), (2, 12, 25), (4, 12, 31),
            (2, 16, 24), (4, 16, 23)];
        let times = surface(4, Rows(16), observations.map(|(c, r, t)| (c, Rows(r), Time(t))));
        assert_eq!(times[2][5], Time(14));
        assert_eq!(times[2][7], Time(16));
        assert_eq!(times[2][8], Time(28));
        assert_eq!(times[1][15], Time(25));
        assert_eq!(times[3][15], Time(31));

        // At eight rows every additional chat costs two. Carry this difference to sixteen
        // rows, measured only with four chats. Two fewer chats save four.
        let observations = [(1, 8, 10), (2, 8, 12), (4, 8, 16), (4, 16, 27)];
        let times = surface(4, Rows(16), observations.map(|(c, r, t)| (c, Rows(r), Time(t))));
        assert_eq!(times[1][15], Time(23));
        assert_eq!(times[0][8], Time(21));
    }

    #[test]
    fn time_the_end_of_each_tile_and_both_sides_of_the_expensive_jumps() {
        let limits: Vec<_> = (1..=16).map(|n| Rows((64 / n - 1).min(7))).collect();
        let trials = Trials::new(Rows(64), &limits, Some(Block));
        for c in [1, 2, 3, 4, 6, 8, 12, 16] {
            assert!(trials.shapes.iter().any(|p| p.chats == c));
        }
        for row in [1, 8, 9, 16, 18, 24, 32, 36, 40, 48, 56, 64] {
            assert!(trials.shapes.iter().any(|p| p.rows() == Rows(row)));
        }
        assert!(trials.shapes.iter().all(|p| p.rows().0 <= 64 && p.width.0 <= 8 && p.blocks().0 <= 64));
        for n in 0..=3 {
            assert!(trials.shapes.contains(&Shape { chats: 8, width: Rows(1), guesses: Rows(n) }));
            assert!(trials.shapes.contains(&Shape { chats: 8, width: Rows(1 + n), guesses: Rows(0) }));
        }
        let short = Trials::new(Rows(64), &[Rows(2), Rows(2)], Some(Block));
        assert!(short.shapes.iter().all(|p| p.chats <= 2 && p.guesses.0 <= 2));
    }

    /// Nano on four cards: at most three guesses a chat, and no round of more than 32 rows, with which its one launch ends.
    #[test]
    fn no_chat_has_more_rows_than_it_may_get_guesses_and_no_round_more_than_the_pass() {
        let limits: Vec<_> = [3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1].map(Rows).to_vec();
        let trials = Trials::new(Rows(32), &limits, None);
        assert!(trials.shapes.iter().all(|s| s.width <= Rows(4) && s.rows() <= Rows(32) && s.guesses == Rows(0)), "{:?}", trials.shapes);
        for (chats, width) in [(1, 1), (1, 4), (2, 4), (4, 4), (8, 4), (16, 1), (16, 2)] {
            assert!(trials.shapes.contains(&Shape { chats, width: Rows(width), guesses: Rows(0) }), "{chats} chats of {width} rows");
        }
        // Without guesses a form can still prove a chain of eight words for a chat.
        assert!(Trials::new(Rows(32), &[Rows(0); 16], None).shapes.contains(&Shape { chats: 1, width: Rows(8), guesses: Rows(0) }));
    }

    /// A drafter that runs once more for each guess, and a pass of 32 rows. Every row costs 0.4 ms and every chat 0.05, a run of the drafter 1 ms and 0.05 a chat; nobody
    /// says how sure a guess is, and every text has half its first guesses right, a quarter two and an eighth three. Which number of guesses pays is worked out by hand.
    #[test]
    fn a_run_for_every_guess_is_priced_by_the_chats_and_not_by_the_guesses() {
        static HALF: [[u8; 3]; 1] = [[50, 25, 12]];
        let time = |rows: u64, chats: u64, runs: u64| 5000 + 400 * rows + 50 * chats + runs * (1000 + 50 * chats);
        let trials = Trials::new(Rows(32), &[Rows(3); 16], Some(Drafter::Levels(&HALF)));
        assert!(trials.shapes.iter().all(|s| s.width <= Rows(4) && (s.guesses == Rows(0) || s.guesses == Rows(3))), "{:?}", trials.shapes);
        let laps: Vec<_> = trials.shapes.iter().map(|s| Time(time(s.rows().0.into(), s.chats.into(), s.guesses.0.into()))).collect();
        let prices = trials.prices(&laps).unwrap();
        // One chat: 1 word in 5.45 ms, 0.183 a millisecond. One guess: 1.5 in 6.9, 0.217. Two: 1.75 in 8.35, 0.210. Three: 1.87 in 9.8, 0.191.
        assert_eq!(prices.guesses[0], Rows(1));
        // Six chats: 6 in 7.7, 0.779. One guess each: 9 in 11.4, 0.789. Seven: 7 in 8.15, 0.859, against 10.5 in 12.3, 0.854.
        assert_eq!(prices.guesses[5..7], [1, 0].map(Rows));
        // Sixteen chats: 16 words in 12.2 ms, 1.31. One guess each, 32 rows: 24 in 20.4, 1.18. (Eight of them: 20 in 17.2, 1.16.)
        assert_eq!(prices.guesses[15], Rows(0));
        // The price of a round holds the runs that the drafter makes in it.
        assert_eq!(prices.times[0][0], Time(time(1, 1, 1)));
        // More chats never have the lower price: that of six with a guess each stands for sixteen without.
        assert_eq!(prices.times[15][31], Time(time(32, 6, 1)));
    }

    #[test]
    fn a_drafter_slower_than_all_eight_words_stays_idle() {
        for slots in [1, 2, 4, 16] {
            let limits: Vec<_> = (1..=slots).map(|c| Rows((64 / c - 1).min(7))).collect();
            let trials = Trials::new(Rows(64), &limits, Some(Block));
            for (extra, expected) in [(0, limits.clone()), (801, vec![Rows(0); slots as usize])] {
                let laps: Vec<_> = trials.shapes.iter().map(|s| Time(100 + if s.guesses.0 == 0 { 0 } else { extra })).collect();
                let prices = trials.prices(&laps).unwrap();
                assert_eq!(prices.guesses, expected);
                assert_eq!(prices.times, vec![vec![Time(100); 64]; slots as usize]);
            }
        }
    }

    /// For 60 ms, at any moment of the timing, everything takes twice as long. Four cards, about as they are.
    #[test]
    fn a_slow_moment_changes_no_price() {
        let limits: Vec<_> = (1..=16).map(|c| Rows((64 / c - 1).min(7))).collect();
        let trials = Trials::new(Rows(64), &limits, Some(Block));
        let calm = |s: Shape| {
            let drafter = if s.guesses.0 == 0 { 0 } else { 1200 + 70 * u64::from(s.blocks().0) };
            7400 + 240 * u64::from(s.rows().0) + 60 * u64::from(s.chats) + drafter
        };
        let start = |slow: std::ops::Range<u64>| {
            let mut clock = 0;
            let laps: Vec<_> = (0..TURNS).flat_map(|_| &trials.shapes).map(|shape| {
                let time = calm(*shape) * if slow.contains(&clock) { 2 } else { 1 };
                clock += time;
                Time(time)
            }).collect();
            (trials.prices(&shorter(&laps)).unwrap(), clock)
        };
        let (want, whole) = start(0..0);
        for begin in (0..whole).step_by(5000) {
            let (got, _) = start(begin..begin + 60_000);
            assert_eq!(got.guesses, want.guesses, "slow from {begin} us");
            assert_eq!(got.times, want.times, "slow from {begin} us");
        }
    }

    #[test]
    fn the_shorter_lap_of_each_round_counts() {
        assert_eq!(shorter(&[11, 12, 9, 167].map(Time)), [9, 12].map(Time));
    }

    #[test]
    fn take_the_times_of_rank_zero_but_wait_for_every_card() {
        let (sender, reports) = channel();
        sender.send((1, vec![Time(92)])).unwrap();
        sender.send((0, vec![Time(11)])).unwrap();
        let names = ["first".to_owned(), "second".to_owned()];
        let end = Instant::now() + Duration::from_secs(1);
        assert_eq!(collect(&reports, &names, end).unwrap(), [Time(11)]);
        sender.send((0, vec![Time(10)])).unwrap();
        let why = collect(&reports, &names, Instant::now() + Duration::from_millis(5)).unwrap_err();
        assert!(why.contains("second") && why.contains("late"), "{why}");
        sender.send((0, vec![Time(10); 2])).unwrap();
        sender.send((1, vec![Time(10)])).unwrap();
        let why = collect(&reports, &names, Instant::now() + Duration::from_secs(1)).unwrap_err();
        assert!(why.contains("incomplete") && why.contains("second"), "{why}");
    }

    /// Chunked 16-row drafter (Qwen4 IncoAI DFlash-2): probes each launch-count boundary per chat count
    /// and keys drafter cost by `(launches, chats)` so `8c x 2r` never overwrites `2c x 8r`.
    #[test]
    fn chunked_drafter_probes_launch_boundaries_and_avoids_block_collisions() {
        // Representative calibrated offers matching the four text kinds in documents/plans/qwen-caps.md.
        static MIXED: [([u8; 7], [u8; 7]); 8] = [
            ([58, 34, 20, 11, 7, 4, 2], [58, 34, 20, 11, 7, 4, 2]),
            ([55, 30, 17, 9, 5, 3, 2], [55, 30, 17, 9, 5, 3, 2]),
            ([61, 37, 23, 14, 8, 5, 3], [61, 37, 23, 14, 8, 5, 3]),
            ([59, 35, 21, 12, 7, 4, 2], [59, 35, 21, 12, 7, 4, 2]),
            ([64, 41, 26, 17, 11, 7, 4], [64, 41, 26, 17, 11, 7, 4]),
            ([60, 36, 22, 13, 8, 5, 3], [60, 36, 22, 13, 8, 5, 3]),
            ([87, 76, 66, 57, 50, 43, 37], [87, 76, 66, 57, 50, 43, 37]),
            ([82, 67, 55, 45, 37, 30, 25], [82, 67, 55, 45, 37, 30, 25]),
        ];
        // Four-card and one-card V100 cost models from documents/plans/qwen-caps.md (us),
        // calibrated to the 7 MEASURED 4-card anchors and MEASURED qwen-one parts on 1 card.
        let target_4c = |chats: u32, rows: u32| -> u64 {
            let one = |r: u32| if r <= 8 { 2_120 + 160 * u64::from(r) } else { 3_120 + 130 * u64::from(r) };
            let comp = |r: u32| if r <= 16 { one(r) } else { (one(r / 2) + one(r - r / 2)) * 83 / 100 };
            let body = if rows <= 32 { comp(rows) } else { comp(rows / 2) + comp(rows - rows / 2) };
            body + 100 * u64::from(chats - 1)
        };
        let draft_4c = |chats: u32, g: u32| -> u64 {
            if g == 0 {
                return 0;
            }
            let b_launches = chats.div_ceil((16 / (1 + g)).max(1));
            let p_launches = chats.div_ceil((16 / g).max(1));
            u64::from(b_launches) * 760 + u64::from(p_launches) * 320 + 10 * u64::from(chats * g)
        };
        let target_1c = |chats: u32, rows: u32| -> u64 {
            let one = |r: u32| if r <= 8 { 7_800 + 450 * u64::from(r) } else { 10_200 + 500 * u64::from(r) };
            let comp = |r: u32| if r <= 16 { one(r) } else { (one(r / 2) + one(r - r / 2)) * 92 / 100 };
            let body = if rows <= 32 { comp(rows) } else { comp(rows / 2) + comp(rows - rows / 2) };
            body + 420 * u64::from(chats - 1)
        };
        let draft_1c = |chats: u32, g: u32| -> u64 {
            if g == 0 {
                return 0;
            }
            let b_launches = chats.div_ceil((16 / (1 + g)).max(1));
            let p_launches = chats.div_ceil((16 / g).max(1));
            u64::from(b_launches) * 920 + u64::from(p_launches) * 360 + 10 * u64::from(chats * g)
        };
        let drafter = Drafter::Chunked { chunk: 16, most: 7, offers: &MIXED };
        // Verify launch-boundary probes for 8 slots.
        let limits = vec![Rows(7); 8];
        let trials = Trials::new(Rows(64), &limits, Some(drafter));
        for (chats, g) in [(2, 7), (3, 4), (3, 7), (4, 3), (4, 7), (6, 1), (6, 4), (6, 7), (8, 1), (8, 3), (8, 4), (8, 7)] {
            assert!(trials.shapes.contains(&Shape { chats, width: Rows(1), guesses: Rows(g) }), "missing {chats}c g={g}");
        }
        // Four cards, 8 slots: solo keeps all 7, C=3 picks 4 (1 launch, not 2), C=4 picks 3, C>=6 shuts drafter off.
        let laps_4c: Vec<_> = trials.shapes.iter().map(|s| Time(target_4c(s.chats.into(), s.rows().0) + draft_4c(s.chats.into(), s.guesses.0))).collect();
        let prices_4c = trials.prices(&laps_4c).unwrap();
        assert_eq!(prices_4c.guesses[0], Rows(7), "solo chat must keep all 7 guesses on 4c");
        assert!(prices_4c.guesses[2] <= Rows(4) && prices_4c.guesses[2] >= Rows(3), "4c C=3 should stay in 1 launch, got {:?}", prices_4c.guesses);
        assert!(prices_4c.guesses[3] <= Rows(3) && prices_4c.guesses[3] >= Rows(2), "4c C=4 should stay in 1 launch, got {:?}", prices_4c.guesses);
        assert_eq!(prices_4c.guesses[7], Rows(0), "4c C=8 should skip neural drafter, got {:?}", prices_4c.guesses);
        // One card, 8 slots: solo keeps all 7, C=5..8 shrink from 7 to fit fewer launches.
        let laps_1c: Vec<_> = trials.shapes.iter().map(|s| Time(target_1c(s.chats.into(), s.rows().0) + draft_1c(s.chats.into(), s.guesses.0))).collect();
        let prices_1c = trials.prices(&laps_1c).unwrap();
        assert_eq!(prices_1c.guesses[0], Rows(7), "solo chat must keep all 7 guesses on 1c");
        assert!(prices_1c.guesses[7] >= Rows(1) && prices_1c.guesses[7] <= Rows(4), "1c C=8 should shrink guesses, got {:?}", prices_1c.guesses);
        // Monotonicity required by Batching::with_times.
        for prices in [&prices_4c, &prices_1c] {
            assert!(prices.times.iter().all(|line| line.len() == 64 && line.is_sorted()));
            assert!(prices.times.windows(2).all(|pair| pair[0].iter().zip(&pair[1]).all(|(a, b)| a <= b)));
        }
        // Five-row drafter (Prexon: most = 4 guesses, block = 5 rows; chunk 16 holds 3 chats of 5 rows).
        let prexon = Drafter::Chunked { chunk: 16, most: 4, offers: &MIXED };
        let p_trials = Trials::new(Rows(64), &limits, Some(prexon));
        assert!(p_trials.shapes.iter().all(|s| s.guesses.0 <= 4), "Prexon probes must not exceed 4 guesses: {:?}", p_trials.shapes);
        // C=3 fits 3x5=15 rows in 1 launch (so only g=4 is probed, not g=7); C=4 splits at g=3 (1 launch) vs g=4 (2 launches).
        for (chats, g) in [(1, 4), (2, 4), (3, 4), (4, 3), (4, 4), (6, 1), (6, 4), (8, 1), (8, 3), (8, 4)] {
            assert!(p_trials.shapes.contains(&Shape { chats, width: Rows(1), guesses: Rows(g) }), "Prexon missing {chats}c g={g}");
        }
        let p_laps_4c: Vec<_> = p_trials.shapes.iter().map(|s| Time(target_4c(s.chats.into(), s.rows().0) + draft_4c(s.chats.into(), s.guesses.0))).collect();
        let p_prices_4c = p_trials.prices(&p_laps_4c).unwrap();
        assert!(p_prices_4c.guesses.iter().all(|g| g.0 <= 4), "Prexon guesses must be <= 4: {:?}", p_prices_4c.guesses);
        assert_eq!(p_prices_4c.guesses[0], Rows(4), "Prexon solo must keep all 4 guesses");
        assert_eq!(p_prices_4c.guesses[2], Rows(4), "Prexon C=3 fits 3x5=15 in 1 launch, got {:?}", p_prices_4c.guesses);
        assert!(p_prices_4c.guesses[3] <= Rows(3), "Prexon C=4 should shrink to 1 launch (<=3), got {:?}", p_prices_4c.guesses);
        assert_eq!(p_prices_4c.guesses[7], Rows(0), "Prexon C=8 on 4c should skip drafter, got {:?}", p_prices_4c.guesses);
        let p_laps_1c: Vec<_> = p_trials.shapes.iter().map(|s| Time(target_1c(s.chats.into(), s.rows().0) + draft_1c(s.chats.into(), s.guesses.0))).collect();
        let p_prices_1c = p_trials.prices(&p_laps_1c).unwrap();
        assert!(p_prices_1c.guesses.iter().all(|g| g.0 <= 4), "Prexon 1c guesses must be <= 4: {:?}", p_prices_1c.guesses);
        assert_eq!(p_prices_1c.guesses[0], Rows(4), "Prexon 1c solo must keep all 4 guesses");
        assert_eq!(p_prices_1c.guesses[2], Rows(4), "Prexon 1c C=3 fits 1 launch");
        // Solo-only and 4-slot deployments also work cleanly.
        for slots in [1u8, 4u8] {
            let lim = vec![Rows(7); usize::from(slots)];
            let t = Trials::new(Rows(8 * u32::from(slots)), &lim, Some(drafter));
            let laps: Vec<_> = t.shapes.iter().map(|s| Time(target_4c(s.chats.into(), s.rows().0) + draft_4c(s.chats.into(), s.guesses.0))).collect();
            let p = t.prices(&laps).unwrap();
            assert_eq!(p.guesses[0], Rows(7));
            if slots == 4 {
                assert!(p.guesses[3] <= Rows(3));
            }
        }
    }
}
