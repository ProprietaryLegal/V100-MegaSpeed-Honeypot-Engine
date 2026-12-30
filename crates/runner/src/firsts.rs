// SPDX-License-Identifier: Apache-2.0
//! What a card runs once at the start: every kernel has then worked on this card before somebody waits for an answer, and what the driver does at a first launch is done.
//! It does that for a kernel, not for a shape of round and not for a number of rows. MEASURED on a V100, 2026-12-29: of Muse's 44 rounds the first run of one took 12 ms
//! longer than its second, of the others none more than 0.2 ms; all of them together took 3.8 s, a pass of 4,096 rows 2.6 of it.
use std::collections::BTreeSet;

/// Of these rounds, in this sequence, the ones with a kernel that none before them had. In place of a pass the same with as few rows as have all its kernels.
pub fn firsts<S>(rounds: impl IntoIterator<Item = S>, kernels: impl Fn(&S) -> BTreeSet<&'static str>, shorter: impl Fn(&S, u32) -> Option<S>) -> Vec<S> {
    let mut known = BTreeSet::new();
    let mut firsts = vec![];
    for round in rounds {
        let its = kernels(&round);
        if its.is_subset(&known) {
            continue;
        }
        let short = (4..16).find_map(|k| shorter(&round, 1 << k).filter(|short| kernels(short).is_superset(&its)));
        known.extend(its);
        firsts.push(short.unwrap_or(round));
    }
    firsts
}

/// For a card that waits for no other: of each round only the steps whose kernel none before them had. What the steps between them would have written is not there, but at the start
/// nothing is. The kernels of a pass of 4,096 rows are through in a tenth of a second then, and the whole pass takes a V100 more than one.
pub fn steps<S, T>(rounds: impl IntoIterator<Item = S>, steps: impl Fn(&S) -> Vec<T>, kernel: impl Fn(&T) -> &'static str) -> Vec<(S, Vec<T>)> {
    let mut known = BTreeSet::new();
    let new = rounds.into_iter().map(|round| {
        let new = steps(&round).into_iter().filter(|step| known.insert(kernel(step))).collect::<Vec<_>>();
        (round, new)
    });
    new.filter(|(_, new)| !new.is_empty()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers of three kernels and an end, and a long round that multiplies in another way.
    #[test]
    fn a_card_alone_runs_each_kernel_once_and_nothing_twice() {
        let of = |rows: &u32| {
            let product = if *rows > 64 { ("many", *rows) } else { ("few", *rows) };
            [("attention", *rows), product, ("norm", *rows), ("attention", *rows), product, ("norm", *rows), ("head", 1)].to_vec()
        };
        assert_eq!(steps([1, 8, 4096, 2048], of, |step| step.0), [(1, vec![("attention", 1), ("few", 1), ("norm", 1), ("head", 1)]), (4096, vec![("many", 4096)])]);
    }

    /// A round here is its rows; more than 64 are a pass, and more than 256 are multiplied by another kernel.
    fn kernels(rows: &u32) -> BTreeSet<&'static str> {
        let (attention, product) = match rows {
            0..=8 => ("alone", "few"),
            9..=64 => ("groups", "few"),
            65..=256 => ("prompt", "few"),
            _ => ("prompt", "many"),
        };
        [attention, product, "norm"].into()
    }

    #[test]
    fn every_kernel_runs_once_and_no_round_that_brings_none() {
        let shorter = |of: &u32, rows| (*of > 64 && (65..*of).contains(&rows)).then_some(rows);
        assert_eq!(firsts([1, 2, 3, 8, 16, 64, 4096], kernels, shorter), [1, 16, 512]);
        assert_eq!(firsts([1, 200], kernels, shorter), [1, 128]);
        assert_eq!(firsts([4096, 1, 64, 2048], kernels, |_, _| None), [4096, 1, 64]);
    }
}
