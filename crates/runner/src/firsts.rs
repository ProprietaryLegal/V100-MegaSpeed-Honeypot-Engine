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

#[cfg(test)]
mod tests {
    use super::*;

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
