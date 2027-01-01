// SPDX-License-Identifier: Apache-2.0
//! What a place on the cards is worth to an expert: how often its chat has used it, forgotten row by row, and a little of how often texts in general do.
//!
//! The rule is that of PLI Labs' four-card build (v41ram/rule.h). MEASURED there on public texts (518,284 rows): what a chat used stays of use for some hundred rows,
//! and two speeds of forgetting together gain nothing.
use super::{EXPERTS, PICKS};
use std::ops::Range;

/// From tests/routing_prior.py: how often a row of public text uses an expert of a layer, in parts of 65,535.
const USES: &[u8; 40 * EXPERTS * 2] = include_bytes!("uses.bin");
/// A row more, also one whose guess proves wrong, and so much is left of what was used before it.
const FORGET: f32 = 0.9985;
/// The general use weighs as much as so many rows of the chat.
const GENERAL: f32 = 10.;
/// What all chats use is the general use after a while, and that fades so slowly: some 100,000 rows count.
const SLOWLY: f32 = 0.99999;
/// The public texts count as so many rows of it.
const KNOWN: f32 = 20_000.;
/// The cards count in whole numbers: a use is so much (kernels/experts/keep.cu).
const USE: f32 = 65536.;

pub(super) struct Rule {
    /// How often the public texts and all chats have used each expert, and in how many rows.
    known: Vec<f32>,
    over: f32,
    /// Of two that are used alike the first one comes first.
    early: Vec<f32>,
    /// Of each slot's chat.
    uses: Vec<Vec<f32>>,
    /// All of it together, by layer and expert.
    worth: Vec<f32>,
    /// So many rows this rests on: a row is likely to use an expert `worth / rows` times.
    rows: f32,
}

/// How often a row of public text uses these layers' experts.
fn public(layers: Range<usize>) -> impl Iterator<Item = f32> {
    USES.as_chunks::<2>().0[layers.start * EXPERTS..layers.end * EXPERTS].iter().map(|part| f32::from(u16::from_le_bytes(*part)) / 65535.)
}

/// So much more is an expert worth than the next one of its layer. All of a layer together is less than one part of 65,535.
fn early(id: usize) -> f32 {
    1e-7 * (EXPERTS - id % EXPERTS) as f32
}

/// Who has a place before anything was read: in each layer the most used, `least` of them at least, and for the rest the most used of all layers.
/// None if there are not so many places.
pub(crate) fn first(layers: Range<usize>, least: &[u16], places: u64) -> Option<Vec<Vec<u16>>> {
    let general: Vec<f32> = public(layers).enumerate().map(|(id, a_row)| GENERAL * a_row + early(id)).collect();
    let mut order: Vec<usize> = (0..general.len()).collect();
    order.sort_by(|&a, &b| general[b].total_cmp(&general[a]).then(a.cmp(&b)));
    let mut here = vec![vec![]; least.len()];
    let mut left = usize::try_from(places).ok()?.checked_sub(least.iter().map(|&n| usize::from(n)).sum())?;
    order.retain(|id| {
        let (layer, expert) = (id / EXPERTS, (id % EXPERTS) as u16);
        let own = here[layer].len() < usize::from(least[layer]);
        if own {
            here[layer].push(expert);
        }
        !own
    });
    left = left.min(order.len());
    for id in &order[..left] {
        here[id / EXPERTS].push((id % EXPERTS) as u16);
    }
    here.iter_mut().for_each(|layer| layer.sort_unstable());
    Some(here)
}

impl Rule {
    pub(super) fn new(layers: Range<usize>, slots: usize) -> Self {
        let known: Vec<f32> = public(layers).map(|a_row| a_row * KNOWN).collect();
        let nothing = vec![0.; known.len()];
        let mut this = Self { over: KNOWN, early: (0..known.len()).map(early).collect(), worth: nothing.clone(), uses: vec![nothing; slots], known, rows: GENERAL };
        this.fades(1., 1.);
        this
    }

    pub(super) fn rows(&self) -> f32 {
        self.rows
    }

    pub(super) fn worth(&self) -> &[f32] {
        &self.worth
    }

    /// A chat's prompt begins in this slot. `new`: nothing of the chat was there before.
    pub(super) fn begins(&mut self, slot: usize, new: bool) {
        if new {
            self.uses[slot].fill(0.);
            self.fades(1., 1.);
        }
    }

    /// The worth of each expert as the cards count it. From there they go on with the prompt's rows.
    pub(super) fn told(&self) -> Vec<u32> {
        self.worth.iter().map(|worth| (worth * USE) as u32).collect()
    }

    /// What a prompt has made of `told`. Only what the chat adds to the general use and to the other chats is its own.
    pub(super) fn counted(&mut self, slot: usize, history: impl Iterator<Item = u32>) {
        for ((own, worth), now) in self.uses[slot].iter_mut().zip(&mut self.worth).zip(history) {
            let others = *worth - *own;
            *own = (now as f32 / USE - others).max(0.);
            *worth = others + *own;
        }
        self.count();
    }

    /// Every row uses as many experts of a layer.
    fn count(&mut self) {
        self.rows = self.worth[..EXPERTS].iter().sum::<f32>() / PICKS as f32;
    }

    /// `chosen`: so many rows of the first layer, then those of the next one.
    pub(super) fn seen(&mut self, slot: usize, chosen: &[[u16; PICKS]], rows: usize) {
        let [left, slowly] = [FORGET, SLOWLY].map(|a_row| a_row.powi(rows as i32));
        self.over = self.over * slowly + rows as f32;
        self.fades(left, slowly);
        let known = GENERAL / self.over;
        for (layer, rows) in chosen.chunks(rows).enumerate() {
            for id in rows.iter().flatten().map(|&expert| layer * EXPERTS + usize::from(expert)) {
                self.uses[slot][id] += 1.;
                self.known[id] += 1.;
                self.worth[id] += 1. + known;
            }
        }
        self.count();
    }

    /// So much is left of what each chat has used and of what all have, and what each expert is worth with that. Four cards wait for this between two rounds: a layer
    /// after the other, so that nothing comes from the processor's slower memories twice.
    fn fades(&mut self, left: f32, slowly: f32) {
        let a_row = GENERAL / self.over;
        for (layer, worth) in self.worth.as_chunks_mut::<EXPERTS>().0.iter_mut().enumerate() {
            let (known, early) = (&mut self.known.as_chunks_mut::<EXPERTS>().0[layer], &self.early.as_chunks::<EXPERTS>().0[layer]);
            for ((worth, known), early) in worth.iter_mut().zip(known).zip(early) {
                *known *= slowly;
                *worth = *known * a_row + early;
            }
            for uses in &mut self.uses {
                for (worth, uses) in worth.iter_mut().zip(&mut uses.as_chunks_mut::<EXPERTS>().0[layer]) {
                    *uses *= left;
                    *worth += *uses;
                }
            }
        }
        self.count();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_places_go_to_the_most_used_and_no_layer_has_less_than_its_least() {
        // By numpy from the fit half of the public routes: the 4,797 largest of all layers, and of two alike the one with the lower number.
        let global = first(0..40, &[0; 40], 4797).unwrap();
        let found: Vec<_> = global.iter().map(Vec::len).collect();
        assert_eq!(found[..8], [122, 143, 119, 117, 132, 127, 116, 115]);
        assert_eq!(found.iter().sum::<usize>(), 4797);
        let least: Vec<u16> = (0..40).map(|layer| if layer < 20 { 121 } else { 0 }).collect();
        let grouped = first(0..40, &least, 4797).unwrap();
        assert!(grouped[..20].iter().all(|layer| layer.len() >= 121));
        assert_eq!(grouped.iter().map(Vec::len).sum::<usize>(), 4797);
        assert!(grouped.iter().all(|layer| layer.is_sorted_by(|a, b| a < b)));
        assert!(first(0..40, &least, 2419).is_none(), "twenty layers with 121 each need 2,420");
    }

    #[test]
    fn a_chat_adds_to_the_general_use_and_forgets_with_every_row() {
        let mut rule = Rule::new(3..4, 2);
        let general = rule.worth().to_vec();
        rule.seen(0, &[[5, 6, 7, 8, 9, 10], [5, 11, 12, 13, 14, 15]], 2);
        // The general use has learned from it, too: less than two rows in 20,000, times ten.
        let more = |rule: &Rule, expert: usize| rule.worth()[expert] - general[expert];
        assert!((more(&rule, 5) - 2.).abs() < 1e-3 && (more(&rule, 6) - 1.).abs() < 1e-3 && more(&rule, 16).abs() < 1e-3);
        assert!((rule.rows() - 12.).abs() < 0.01, "two rows and the general use, which is worth ten: {}", rule.rows());
        // The other chat's row lets this one's fade, too.
        rule.seen(1, &[[5, 6, 100, 101, 102, 103]], 1);
        assert!((more(&rule, 5) - (2. * 0.9985 + 1.)).abs() < 2e-3);
        // Nothing read, nothing changed; and what the cards add is this chat's.
        let before = rule.worth().to_vec();
        let mut history = rule.told();
        rule.counted(0, history.clone().into_iter());
        assert!(rule.worth().iter().zip(&before).all(|(now, before)| (now - before).abs() < 1e-3));
        history[200] += 3 * 65536;
        rule.counted(0, history.into_iter());
        assert!((rule.worth()[200] - before[200] - 3.).abs() < 1e-3);
        // A new chat in the first slot: of the old one nothing is left.
        rule.begins(0, true);
        assert!(more(&rule, 200).abs() < 2e-3 && (more(&rule, 5) - 1.).abs() < 2e-3);
    }

    #[test]
    fn what_all_chats_use_becomes_the_general_use() {
        let mut rule = Rule::new(3..4, 2);
        let public = rule.worth().to_vec();
        // As many rows as the public texts count for. Of both e^-0.2 of the first ones is left, and of all these rows (1 - e^-0.2) times 100,000.
        for _ in 0..2_000 {
            rule.seen(1, &[[5, 6, 7, 8, 9, 10]; 10], 10);
        }
        rule.begins(1, true);
        let left = (-0.2f32).exp();
        let (texts, rows) = (20_000. * left, 100_000. * (1. - left));
        for (expert, uses) in [(5, 1.), (200, 0.)] {
            let expected = (public[expert] * texts + 10. * uses * rows) / (texts + rows);
            assert!((rule.worth()[expert] - expected).abs() < 0.01, "expert {expert}: {} and not {expected}", rule.worth()[expert]);
        }
    }
}
