// SPDX-License-Identifier: Apache-2.0
//! Timing a team at startup. The list is fixed before any rank runs. A clock can stop the start,
//! never change which round comes next on one of the cards.
use desk::Batching;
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
}

pub struct Prices {
    pub times: Vec<Vec<Time>>,
    pub guesses: Vec<Rows>,
}

impl Trials {
    pub fn new(widest: Rows, limits: &[Rows], drafting: bool) -> Self {
        let slots = limits.len() as u8;
        let limits = if drafting { limits.to_vec() } else { vec![Rows(0); limits.len()] };
        let mut shapes = Vec::new();
        let mut add = |chats: u8, width: u32, guesses: Rows| {
            let shape = Shape { chats, width: Rows(width), guesses };
            if chats <= slots && shape.rows() <= widest && !shapes.contains(&shape) {
                shapes.push(shape);
            }
        };
        // Solo bodies are already recorded with their full proposals. Price their block
        // from the paired trials below. When there is only one slot, measure it directly.
        for width in 1..=8 {
            add(1, width, limits[0]);
        }
        if slots == 1 && drafting {
            add(1, 1, Rows(0));
        }
        // Run each pair together so cooling or heating between groups cannot mask the
        // drafter's cost. At eight chats measure both sides of the 16, 24 and 32 row choices.
        let eight = slots >= 8 && limits[7] >= Rows(3);
        for (chats, widths, guesses) in [
            (2, &[4, 5, 6, 8][..], &[1, 3, 4, 7][..]), (3, &[3, 6, 8], &[5, 7]),
            (4, &[2, 4, 8], &[7]), (6, &[2, 6], &[5, 6]),
            (8, &[2, 3, 4, 5, 6, 7, 8], &[1, 2, 3, 5, 6, 7]), (12, &[2], &[]), (16, &[2], &[]),
        ] {
            if chats > slots { break }
            add(chats, 1, Rows(0));
            for &g in guesses {
                if eight && chats <= 4 && g == 7 { continue }
                add(chats, 1, limits[usize::from(chats) - 1].min(Rows(g)));
            }
            for &width in widths {
                add(chats, width, Rows(0));
            }
        }
        if slots > 1 {
            add(slots, 1, Rows(0));
        }
        Self { shapes, widest, limits }
    }

    pub fn prices(&self, times: &[Time]) -> Result<Prices, String> {
        if times.len() != self.shapes.len() || times.contains(&Time(0)) {
            return Err("missing or zero time in the list of rounds".into());
        }
        let observed = || self.shapes.iter().copied().zip(times.iter().copied());
        let mut blocks = BTreeMap::new();
        for (trial, time) in observed().filter(|(s, _)| s.width == Rows(1) && s.guesses.0 > 0) {
            if trial.chats == 1 && self.limits.len() > 1 { continue }
            let (_, base) = observed().find(|(s, _)| *s == Shape { guesses: Rows(0), ..trial }).expect("paired trial");
            blocks.insert(trial.blocks().0, Time(time.0.saturating_sub(base.0)));
        }
        level(blocks.values_mut());
        let draft = |chats: usize, guesses: Rows| {
            if guesses.0 == 0 { Time(0) } else { between(&blocks, (1 + guesses.0) * chats as u32, true) }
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
            let g = if most.0 == 0 { Rows(0) } else {
                Batching::best_guesses(chats, most, |rows, g| Time(line[rows.0 as usize - 1].0 + draft(chats, g).0))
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

pub type Laps = [Time; 3];

/// Every round once, then the whole list again, and once more. Cards that are slow for a moment then spoil one lap of a few rounds, which the middle of three
/// leaves out, and not all three laps of one round. The drafter's price is a small difference of two times: one bad figure there makes it dear for good.
pub fn three_laps<E>(rounds: usize, mut time: impl FnMut(usize) -> Result<Time, E>) -> Result<Vec<Laps>, E> {
    let mut laps = vec![[Time(0); 3]; rounds];
    for lap in 0..3 {
        for (round, laps) in laps.iter_mut().enumerate() {
            laps[lap] = time(round)?;
        }
    }
    Ok(laps)
}

fn middle(mut laps: Laps) -> Time {
    laps.sort_unstable();
    laps[1]
}

/// A missing rank is fatal even when the first card has sent its figures.
pub fn collect(reports: &Receiver<(usize, Vec<Laps>)>, names: &[String], end: Instant) -> Result<Vec<Time>, String> {
    let mut waiting: BTreeMap<_, _> = names.iter().enumerate().collect();
    let mut first = Vec::new();
    let mut count = None;
    while !waiting.is_empty() {
        let (rank, laps) = reports.recv_timeout(end.saturating_duration_since(Instant::now())).map_err(|why| {
            let cards = waiting.values().map(|name| name.as_str()).collect::<Vec<_>>().join(", ");
            match why {
                RecvTimeoutError::Timeout => format!("late timing rounds on card {cards}"),
                RecvTimeoutError::Disconnected => format!("lost card {cards} while timing rounds"),
            }
        })?;
        if waiting.remove(&rank).is_none() {
            return Err(format!("unexpected timing report from rank {rank}"));
        }
        if laps.is_empty() || count.replace(laps.len()).is_some_and(|n| n != laps.len()) {
            return Err(format!("incomplete timing report from card {}", names[rank]));
        }
        if rank == 0 {
            first = laps.into_iter().map(middle).collect();
        }
    }
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    // Measured by hand on V100s at 185 W, 28 December 2026.
    // Target including context and overhead, extra time per group, and the drafter's blocks, in microseconds.
    #[test]
    fn replay_the_hand_measurements() {
        fn check(cards: u32, old: [u32; 16], target: [u64; 64], extra: [u64; 16], blocks: [u64; 64]) {
            let limits: Vec<_> = (1..=16).map(|c| Rows((64 / c - 1).min(7))).collect();
            let trials = Trials::new(Rows(64), &limits, true);
            let measured: Vec<_> = trials.shapes.iter().map(|s| {
                let block = if s.guesses.0 == 0 { 0 } else { blocks[s.blocks().0 as usize - 1] };
                Time(target[s.rows().0 as usize - 1] + extra[usize::from(s.chats) - 1] + block)
            }).collect();
            let prices = trials.prices(&measured).unwrap();
            let mut misses = Vec::new();
            for (index, want) in old.into_iter().enumerate() {
                let chats = index + 1;
                let got = Batching::best_guesses(chats, Rows((64 / chats as u32 - 1).min(7)), |rows, guesses| {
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
        let trials = Trials::new(Rows(64), &limits, true);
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
        let short = Trials::new(Rows(64), &[Rows(2), Rows(2)], true);
        assert!(short.shapes.iter().all(|p| p.chats <= 2 && p.guesses.0 <= 2));
    }

    #[test]
    fn a_drafter_slower_than_all_eight_words_stays_idle() {
        for slots in [1, 2, 4, 16] {
            let limits: Vec<_> = (1..=slots).map(|c| Rows((64 / c - 1).min(7))).collect();
            let trials = Trials::new(Rows(64), &limits, true);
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
        let trials = Trials::new(Rows(64), &limits, true);
        let calm = |s: Shape| {
            let drafter = if s.guesses.0 == 0 { 0 } else { 1200 + 70 * u64::from(s.blocks().0) };
            7400 + 240 * u64::from(s.rows().0) + 60 * u64::from(s.chats) + drafter
        };
        let start = |slow: std::ops::Range<u64>| {
            let mut clock = 0;
            let laps = three_laps(trials.shapes.len(), |round| {
                let time = calm(trials.shapes[round]) * if slow.contains(&clock) { 2 } else { 1 };
                clock += time;
                Ok::<_, String>(Time(time))
            }).unwrap();
            let middles: Vec<_> = laps.into_iter().map(middle).collect();
            (trials.prices(&middles).unwrap(), clock)
        };
        let (want, whole) = start(0..0);
        for begin in (0..whole).step_by(5000) {
            let (got, _) = start(begin..begin + 60_000);
            assert_eq!(got.guesses, want.guesses, "slow from {begin} us");
            assert_eq!(got.times, want.times, "slow from {begin} us");
        }
    }

    #[test]
    fn take_the_middle_lap_on_rank_zero_but_wait_for_every_card() {
        let (sender, reports) = channel();
        sender.send((1, vec![[Time(91), Time(92), Time(93)]])).unwrap();
        sender.send((0, vec![[Time(11), Time(167), Time(9)]])).unwrap();
        let names = ["first".to_owned(), "second".to_owned()];
        let end = Instant::now() + Duration::from_secs(1);
        assert_eq!(collect(&reports, &names, end).unwrap(), [Time(11)]);
        sender.send((0, vec![[Time(10); 3]])).unwrap();
        let why = collect(&reports, &names, Instant::now() + Duration::from_millis(5)).unwrap_err();
        assert!(why.contains("second") && why.contains("late"), "{why}");
    }
}
