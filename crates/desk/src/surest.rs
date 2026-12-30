// SPDX-License-Identifier: Apache-2.0
//! Which drafts a round checks: the surest of all its chats, as many as bring the most words for the round's time.
use crate::{Chance, Rows, Time};
use std::cmp::Reverse;

/// `offers`: the drafts of each chat, the surest first and none before its parent. `time`: what a round with so many rows takes. Returns how many each chat keeps,
/// from the front. A round brings one word a chat and every draft that is taken, so its words are the chats and the sum of the chances. `room`: so many drafts
/// at most, all chats together.
pub(crate) fn choose(offers: &[Vec<Chance>], room: usize, time: impl Fn(Rows) -> Time) -> Vec<u32> {
    let mut all: Vec<(Chance, usize)> = offers.iter().enumerate().flat_map(|(chat, chances)| chances.iter().map(move |&chance| (chance, chat))).collect();
    // The sort is stable: where two chances are the same, a chat's own drafts stay in their order.
    all.sort_by_key(|&(chance, _)| Reverse(chance));
    all.truncate(room);
    let time = |drafts: usize| time(Rows((offers.len() + drafts) as u32)).0;
    let mut words = offers.len() as u64 * Chance::SURE.parts();
    let mut best = (0, words, time(0));
    for (i, (chance, _)) in all.iter().enumerate() {
        words += chance.parts();
        let time = time(i + 1);
        if words * best.2 > best.1 * time {
            best = (i + 1, words, time);
        }
    }
    let mut kept = vec![0; offers.len()];
    for &(_, chat) in &all[..best.0] {
        kept[chat] += 1;
    }
    kept
}

/// So many of each chat's drafts are certain, as far as there is room. Where prompts are read between the rounds these are checked whatever their rows cost: each saves its chat a
/// round and the pass before it, and that pass is no part of a round's time.
pub(crate) fn certain(offers: &[Vec<Chance>], mut room: usize) -> Vec<u32> {
    offers.iter().map(|chances| {
        let count = chances.iter().take_while(|chance| **chance == Chance::SURE).count().min(room);
        room -= count;
        count as u32
    }).collect()
}

/// A greedy tree changes the order of attention sums. Give each prefix a fixed score so that
/// a fluctuation of the clock cannot move its siblings. The first two have full weight.
pub(crate) fn greedy(offers: &[Chance], weights: &[u32; 5]) -> u32 {
    let mut words = Chance::SURE.parts();
    let mut best = (0, words * 10_000_000);
    for (i, chance) in offers.iter().enumerate() {
        words += chance.parts();
        let weight = if i < 2 { 10_000_000 } else { weights[i - 2] };
        let score = words * u64::from(weight);
        if score > best.1 { best = (i as u32 + 1, score) }
    }
    best.0
}

/// Compare total words divided by total time. The desk sees the predictions. Score what it keeps
/// with the observed chances, so a drafter that tends to overstate its later guesses gets no credit for it.
/// `streams`: what each chat's offers are like. One more chat than there are begins again with the first.
pub(crate) fn guesses(streams: &[Vec<Chances>], chats: usize, most: Rows, room: Rows, time: impl Fn(Rows, Rows) -> Time) -> Rows {
    assert!(chats > 0 && most.0 <= 7);
    let mut best = (Rows(0), 0u128, 1u128);
    for g in (0..=most.0).map(Rows) {
        let (mut words, mut elapsed) = (0u128, 0u128);
        // Replay the very same groups for each candidate width, regardless of the order in which teams start.
        let mut seed = 5u32;
        for _ in 0..128 {
            let group: Vec<_> = (0..chats.next_multiple_of(streams.len())).map(|chat| {
                let stream = &streams[chat % streams.len()];
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                stream[(seed >> 16) as usize % stream.len()]
            }).collect();
            let offers: Vec<_> = group[..chats].iter().map(|(predicted, _)| {
                predicted[..g.0 as usize].iter().map(|&p| Chance::of(f32::from(p) / 100.).unwrap()).collect()
            }).collect();
            let kept = choose(&offers, room.0 as usize, |rows| time(rows, g));
            let rows = Rows(chats as u32 + kept.iter().sum::<u32>());
            elapsed += u128::from(time(rows, g).0);
            for (n, (_, taken)) in kept.into_iter().zip(&group) {
                words += 100 + taken[..n as usize].iter().map(|&p| u128::from(p)).sum::<u128>();
            }
        }
        if words * best.2 > elapsed * best.1 {
            best = (g, words, elapsed);
        }
    }
    best.0
}

/// The offers of Muse's drafter.
pub(crate) fn muse() -> [Vec<Chances>; 16] {
    STREAMS.map(|stream| SAMPLE[stream].to_vec())
}

/// The offers of a drafter that does not say how sure it is, for a text of whose rounds so many in a hundred had the first guess right, the first two and the first
/// three. The desk goes by the chat's record then: every right guess for it, every round that broke off against it.
pub(crate) fn known(fared: [u8; 3]) -> Chances {
    let right: f32 = fared.iter().map(|&n| f32::from(n)).sum();
    let each = right / (right + 100. - f32::from(fared[2]));
    let of = |values: [f32; 3]| std::array::from_fn(|i| values.get(i).map_or(0, |v| v.round() as u8));
    (of([1, 2, 3].map(|i| 100. * each.powi(i))), of(fared.map(f32::from)))
}

// MEASURED with Muse Glimmer on V100s, 2026-12-28: the drafter's offers for 7,708 words in 48 chats, written alone and four at once at temperature 1.
// Sixteen streams drawn by chance, including repeated draws of the same chat.
const STREAMS: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 4, 7, 8, 9, 10, 11, 5, 12, 0];
// Within each stream sort by sum of chances and split into nine equal parts. For each guess,
// mean predicted chance and observed chance of being taken, both in percent.
pub(crate) type Chances = ([u8; 7], [u8; 7]);
const SAMPLE: [[Chances; 9]; 13] = [
    [
        ([24, 12, 9, 7, 6, 5, 4], [27, 0, 0, 0, 0, 0, 0]),
        ([42, 20, 13, 10, 8, 7, 6], [50, 0, 8, 0, 0, 0, 0]),
        ([61, 27, 21, 17, 13, 11, 10], [58, 8, 8, 0, 8, 0, 0]),
        ([75, 44, 29, 25, 18, 14, 12], [82, 64, 27, 36, 9, 0, 0]),
        ([86, 68, 42, 26, 18, 15, 11], [83, 83, 42, 25, 8, 17, 8]),
        ([80, 72, 56, 44, 28, 22, 15], [83, 75, 67, 58, 33, 25, 8]),
        ([91, 78, 73, 52, 43, 25, 19], [82, 64, 64, 64, 46, 55, 18]),
        ([98, 94, 85, 73, 49, 28, 16], [100, 100, 100, 92, 67, 42, 0]),
        ([98, 94, 90, 81, 71, 57, 32], [100, 100, 100, 92, 92, 92, 33]),
    ],
    [
        ([21, 11, 9, 7, 6, 5, 5], [11, 5, 0, 0, 0, 0, 0]),
        ([33, 16, 12, 9, 6, 6, 5], [37, 11, 0, 0, 0, 0, 0]),
        ([40, 19, 14, 11, 8, 7, 6], [47, 11, 0, 0, 0, 0, 0]),
        ([49, 22, 15, 12, 9, 7, 7], [47, 21, 11, 5, 0, 0, 0]),
        ([56, 29, 19, 12, 10, 8, 6], [47, 32, 5, 0, 0, 0, 0]),
        ([68, 36, 20, 14, 10, 8, 7], [74, 42, 16, 0, 0, 0, 0]),
        ([72, 43, 27, 18, 14, 11, 9], [63, 47, 32, 11, 0, 5, 0]),
        ([75, 57, 36, 25, 15, 11, 9], [95, 74, 47, 32, 11, 5, 5]),
        ([92, 80, 59, 41, 30, 18, 14], [95, 84, 63, 63, 21, 11, 16]),
    ],
    [
        ([20, 11, 8, 7, 6, 5, 4], [9, 5, 0, 5, 0, 0, 0]),
        ([30, 16, 9, 7, 5, 5, 4], [50, 0, 0, 0, 0, 5, 0]),
        ([42, 14, 11, 8, 6, 5, 4], [41, 9, 5, 0, 5, 0, 0]),
        ([41, 20, 12, 9, 7, 6, 5], [36, 9, 5, 0, 0, 0, 0]),
        ([64, 21, 10, 7, 6, 5, 4], [70, 30, 9, 0, 0, 0, 0]),
        ([62, 23, 15, 11, 8, 6, 5], [55, 27, 5, 9, 0, 0, 5]),
        ([72, 33, 18, 10, 7, 6, 4], [73, 23, 5, 5, 5, 0, 0]),
        ([76, 43, 19, 13, 10, 8, 6], [82, 55, 0, 5, 5, 0, 0]),
        ([84, 71, 41, 27, 20, 17, 12], [78, 70, 44, 17, 22, 9, 4]),
    ],
    [
        ([21, 13, 9, 8, 7, 6, 5], [10, 5, 0, 0, 0, 0, 0]),
        ([30, 18, 12, 9, 7, 6, 5], [19, 10, 0, 0, 0, 0, 0]),
        ([51, 21, 12, 8, 7, 6, 5], [40, 10, 5, 0, 0, 0, 0]),
        ([53, 25, 14, 11, 8, 6, 5], [57, 5, 10, 10, 0, 0, 0]),
        ([60, 29, 17, 11, 8, 7, 6], [65, 20, 5, 5, 0, 0, 0]),
        ([67, 33, 18, 12, 9, 8, 7], [76, 24, 10, 5, 0, 5, 0]),
        ([82, 48, 20, 12, 8, 6, 5], [80, 50, 15, 0, 0, 0, 0]),
        ([80, 64, 32, 17, 11, 8, 6], [81, 76, 33, 19, 0, 0, 0]),
        ([86, 68, 48, 30, 20, 15, 10], [95, 76, 57, 33, 19, 5, 0]),
    ],
    [
        ([33, 12, 9, 6, 5, 4, 4], [67, 0, 0, 0, 0, 0, 0]),
        ([37, 21, 14, 11, 10, 8, 7], [25, 8, 0, 0, 0, 0, 0]),
        ([57, 29, 20, 15, 11, 9, 8], [69, 15, 23, 8, 0, 0, 0]),
        ([71, 38, 23, 18, 15, 13, 11], [83, 58, 17, 8, 0, 0, 0]),
        ([79, 49, 37, 27, 22, 13, 10], [67, 50, 42, 25, 17, 0, 0]),
        ([89, 77, 55, 27, 13, 9, 8], [100, 92, 85, 23, 8, 0, 0]),
        ([84, 76, 69, 40, 24, 16, 13], [92, 92, 92, 58, 25, 8, 8]),
        ([94, 87, 77, 61, 30, 21, 15], [92, 92, 83, 75, 42, 25, 8]),
        ([95, 90, 85, 77, 71, 47, 32], [100, 100, 100, 100, 100, 77, 54]),
    ],
    [
        ([19, 12, 9, 7, 5, 5, 4], [9, 9, 0, 0, 0, 0, 0]),
        ([28, 16, 10, 8, 6, 5, 4], [36, 5, 0, 0, 0, 0, 0]),
        ([38, 18, 11, 9, 7, 6, 5], [18, 14, 0, 0, 0, 0, 0]),
        ([43, 23, 15, 10, 8, 7, 6], [46, 14, 14, 5, 0, 0, 0]),
        ([61, 24, 15, 10, 7, 6, 5], [64, 9, 9, 5, 0, 0, 0]),
        ([64, 33, 17, 12, 9, 7, 6], [59, 18, 14, 5, 0, 0, 0]),
        ([74, 37, 19, 13, 10, 8, 6], [77, 41, 5, 5, 5, 0, 0]),
        ([78, 50, 24, 16, 11, 9, 7], [77, 50, 18, 14, 0, 0, 0]),
        ([87, 70, 49, 31, 20, 14, 8], [91, 68, 59, 36, 14, 5, 0]),
    ],
    [
        ([20, 12, 9, 7, 6, 5, 5], [6, 6, 0, 0, 0, 0, 0]),
        ([32, 18, 12, 9, 7, 6, 5], [28, 6, 6, 0, 0, 0, 0]),
        ([42, 22, 14, 10, 8, 6, 6], [47, 16, 0, 0, 0, 0, 0]),
        ([53, 25, 17, 11, 9, 7, 6], [83, 33, 0, 0, 0, 0, 0]),
        ([72, 30, 16, 11, 8, 7, 6], [83, 39, 6, 0, 0, 0, 0]),
        ([69, 43, 22, 13, 10, 8, 7], [74, 37, 21, 5, 0, 0, 0]),
        ([78, 48, 26, 16, 10, 8, 6], [94, 44, 11, 11, 0, 0, 0]),
        ([85, 71, 34, 19, 12, 10, 8], [94, 72, 44, 17, 11, 6, 0]),
        ([93, 84, 63, 47, 32, 22, 15], [100, 90, 79, 53, 26, 16, 5]),
    ],
    [
        ([25, 12, 9, 7, 6, 5, 4], [11, 5, 0, 0, 0, 0, 0]),
        ([34, 17, 11, 9, 7, 6, 5], [21, 5, 5, 0, 0, 0, 0]),
        ([48, 20, 12, 10, 7, 7, 5], [42, 5, 11, 0, 0, 0, 0]),
        ([53, 26, 17, 12, 8, 6, 5], [63, 37, 16, 11, 0, 0, 0]),
        ([62, 29, 19, 13, 10, 8, 7], [55, 15, 10, 15, 0, 0, 0]),
        ([76, 46, 20, 12, 9, 7, 5], [79, 32, 0, 0, 0, 0, 0]),
        ([76, 48, 27, 17, 13, 10, 8], [90, 42, 32, 16, 0, 0, 0]),
        ([86, 61, 35, 20, 14, 12, 8], [84, 74, 37, 11, 16, 5, 0]),
        ([92, 83, 61, 41, 28, 17, 12], [85, 75, 70, 45, 20, 20, 10]),
    ],
    [
        ([21, 14, 11, 9, 7, 6, 5], [12, 0, 0, 0, 0, 0, 0]),
        ([39, 20, 13, 9, 8, 6, 5], [50, 6, 0, 0, 0, 0, 0]),
        ([48, 23, 15, 11, 9, 7, 6], [39, 22, 11, 0, 0, 0, 0]),
        ([54, 27, 17, 12, 10, 8, 7], [71, 29, 12, 6, 0, 0, 0]),
        ([63, 30, 20, 13, 11, 8, 7], [67, 22, 6, 0, 0, 0, 0]),
        ([75, 39, 22, 12, 8, 7, 5], [83, 39, 17, 6, 0, 0, 0]),
        ([77, 48, 25, 16, 11, 8, 6], [100, 41, 24, 12, 6, 0, 0]),
        ([87, 65, 42, 18, 11, 8, 6], [100, 83, 50, 11, 11, 0, 0]),
        ([90, 83, 68, 51, 37, 26, 18], [89, 89, 83, 56, 50, 28, 22]),
    ],
    [
        ([17, 10, 8, 6, 5, 5, 4], [5, 5, 0, 0, 0, 0, 0]),
        ([29, 11, 9, 7, 6, 5, 4], [14, 5, 0, 0, 5, 0, 0]),
        ([38, 17, 10, 7, 6, 5, 4], [38, 14, 5, 0, 0, 0, 0]),
        ([43, 19, 11, 9, 7, 6, 5], [67, 14, 5, 0, 0, 0, 0]),
        ([56, 22, 11, 8, 6, 5, 4], [82, 23, 0, 0, 0, 0, 0]),
        ([59, 28, 13, 11, 8, 6, 5], [67, 19, 5, 0, 0, 0, 0]),
        ([70, 42, 16, 11, 6, 5, 4], [81, 52, 10, 5, 0, 5, 0]),
        ([71, 47, 22, 15, 11, 9, 7], [71, 62, 19, 14, 10, 0, 0]),
        ([85, 68, 43, 31, 26, 17, 13], [91, 73, 50, 27, 18, 9, 5]),
    ],
    [
        ([21, 15, 10, 8, 6, 5, 4], [8, 8, 0, 0, 0, 0, 0]),
        ([32, 16, 13, 10, 9, 7, 7], [25, 8, 0, 0, 0, 0, 0]),
        ([53, 27, 18, 14, 12, 11, 10], [69, 31, 15, 8, 0, 0, 0]),
        ([56, 42, 30, 21, 16, 14, 11], [33, 42, 25, 25, 17, 0, 0]),
        ([83, 62, 36, 19, 14, 11, 9], [85, 62, 31, 8, 0, 8, 0]),
        ([78, 68, 46, 30, 24, 21, 17], [92, 92, 83, 33, 33, 33, 8]),
        ([80, 77, 62, 42, 30, 22, 16], [100, 100, 92, 46, 46, 8, 0]),
        ([97, 90, 80, 65, 42, 21, 12], [100, 92, 83, 67, 42, 25, 8]),
        ([97, 90, 82, 77, 71, 55, 29], [100, 100, 92, 92, 85, 85, 39]),
    ],
    [
        ([17, 10, 7, 6, 5, 5, 4], [5, 0, 0, 0, 0, 0, 0]),
        ([27, 16, 10, 8, 6, 5, 5], [23, 0, 5, 0, 0, 0, 0]),
        ([38, 18, 11, 8, 7, 6, 5], [41, 14, 0, 0, 0, 0, 0]),
        ([48, 18, 12, 9, 6, 6, 5], [62, 10, 14, 0, 0, 0, 0]),
        ([58, 26, 10, 8, 6, 5, 4], [68, 27, 9, 0, 0, 0, 0]),
        ([64, 25, 14, 10, 8, 7, 6], [68, 23, 0, 0, 5, 0, 0]),
        ([73, 36, 16, 10, 7, 5, 5], [81, 33, 19, 5, 0, 0, 0]),
        ([68, 41, 24, 13, 11, 9, 8], [68, 46, 23, 5, 5, 0, 0]),
        ([86, 70, 41, 27, 20, 17, 15], [96, 86, 50, 23, 18, 5, 5]),
    ],
    [
        ([39, 20, 15, 12, 10, 9, 8], [46, 9, 0, 0, 0, 0, 0]),
        ([54, 31, 20, 16, 13, 10, 9], [75, 42, 25, 17, 8, 0, 0]),
        ([62, 44, 25, 18, 15, 11, 10], [82, 55, 18, 18, 9, 0, 0]),
        ([69, 49, 38, 22, 20, 14, 11], [75, 58, 33, 0, 8, 8, 8]),
        ([72, 57, 38, 30, 23, 19, 16], [82, 55, 27, 18, 27, 9, 18]),
        ([87, 75, 49, 30, 22, 17, 12], [75, 67, 50, 50, 42, 25, 8]),
        ([90, 76, 69, 53, 33, 15, 11], [100, 91, 91, 73, 46, 9, 0]),
        ([96, 91, 78, 63, 37, 28, 20], [100, 100, 92, 75, 33, 33, 0]),
        ([97, 95, 87, 81, 64, 50, 29], [92, 92, 92, 83, 75, 67, 42]),
    ],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_guess_count_including_zero_can_win() {
        // At the same cheap price every extra good guess helps. The first expensive one costs more than all eight words together.
        for want in 0..=7 {
            let got = guesses(&muse(), 2, Rows(7), Rows(14), |_, g| Time(if g.0 <= want { 100 } else { 801 }));
            assert_eq!(got, Rows(want));
        }
    }

    fn chances(parts: &[f32]) -> Vec<Chance> {
        parts.iter().map(|&p| Chance::of(p).unwrap()).collect()
    }

    /// Two groups of eight rows: 10 and 14 ms.
    fn steps(rows: Rows) -> Time {
        Time(if rows.0 <= 8 { 10_000 } else { 14_000 })
    }

    #[test]
    fn the_surest_of_all_chats_fill_the_cheap_round() {
        // Six drafts beside two chats cost nothing more. All sixteen rows: 2 + 5.95 = 7.95 words in 14 ms, 0.568 a millisecond;
        // eight rows with .9 .8 .7 .6 .6 .5: 6.1 words in 10 ms, 0.61.
        let sure = chances(&[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]);
        let unsure = chances(&[0.6, 0.3, 0.3, 0.2, 0.15, 0.1, 0.1]);
        assert_eq!(choose(&[sure.clone(), unsure.clone()], 64, steps), [5, 1]);
        assert_eq!(choose(&[unsure, sure], 64, steps), [1, 5]);
    }

    #[test]
    fn a_longer_round_must_bring_more_words_than_it_costs() {
        // Eight rows: 2 + 6 × .95 = 7.7 words in 10 ms. Sixteen: 2 + 14 × .95 = 15.3 in 14 ms.
        assert_eq!(choose(&[chances(&[0.95; 7]), chances(&[0.95; 7])], 64, steps), [7, 7]);
        // Eight chats: 8 words in 10 ms, or 8 + 8 × .39 = 11.12 in 14 ms, 0.794 against 0.8. At .41 it is 0.806.
        assert_eq!(choose(&vec![chances(&[0.39]); 8], 64, steps), [0; 8]);
        assert_eq!(choose(&vec![chances(&[0.41]); 8], 64, steps), [1; 8]);
    }

    #[test]
    fn no_more_drafts_than_the_pass_has_rows_for() {
        // The surest three of all: .9, .8 and .7 of the first chat; with room for five also its .6 and the other's.
        let (sure, unsure) = (chances(&[0.9, 0.8, 0.7, 0.6]), chances(&[0.6, 0.3]));
        assert_eq!(choose(&[sure.clone(), unsure.clone()], 3, steps), [3, 0]);
        assert_eq!(choose(&[sure.clone(), unsure.clone()], 5, steps), [4, 1]);
        assert_eq!(choose(&[sure, unsure], 0, steps), [0, 0]);
    }

    #[test]
    fn certain_words_fill_the_room_in_the_order_of_the_chats() {
        let offers = [chances(&[1.0, 1.0, 0.9]), vec![], chances(&[0.99]), chances(&[1.0, 1.0, 1.0])];
        assert_eq!(certain(&offers, 60), [2, 0, 0, 3]);
        assert_eq!(certain(&offers, 4), [2, 0, 0, 2]);
        assert_eq!(certain(&offers, 1), [1, 0, 0, 0]);
    }

    #[test]
    fn no_draft_without_a_chance_and_none_before_its_parent() {
        assert_eq!(choose(&[chances(&[0.0, 0.0]), chances(&[1.0, 0.0])], 64, steps), [0, 1]);
        assert_eq!(choose(&[vec![], chances(&[0.5, 0.5, 0.5])], 64, steps), [0, 3]);
        assert_eq!((Chance::of(1.5), Chance::of(f32::NAN), Chance::of(-0.1)), (None, None, None));
    }
}
