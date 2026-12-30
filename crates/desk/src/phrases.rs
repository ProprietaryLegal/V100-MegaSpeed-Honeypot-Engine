// SPDX-License-Identifier: Apache-2.0
//! What a model writes word for word where one part of its answer ends and the next begins. Nobody sees these words, but each of them would take a round, and beside a prompt that is
//! read each round waits for a pass.
use crate::copies::Text;
use crate::{Chance, Drafts, Word};
use std::cmp::Reverse;
use std::sync::Arc;

/// Passages of this kind, each from its first word on. As soon as the beginning of one stands at the end of a chat's text the next round checks all the rest of it. So the first word
/// has to be one that stands nowhere else. A passage that goes on differently costs a few rows of one round, and the text is the model's own in any case.
#[derive(Clone, Debug, Default)]
pub struct Phrases(Arc<[Box<[Word]>]>);

impl Phrases {
    pub fn new(passages: impl IntoIterator<Item = Vec<Word>>) -> Self {
        let all: Arc<[Box<[Word]>]> = passages.into_iter().map(Vec::into_boxed_slice).collect();
        assert!(all.iter().all(|p| p.len() > 1), "a passage of one word has no rest");
        Self(all)
    }

    /// What is still to come of the passage in which the text ends. Where two agree so far it is the one that has begun earlier, and of two alike the first.
    pub(crate) fn rest(&self, text: Text<'_>) -> &[Word] {
        let begun = |passage: &[Word]| (1..passage.len().min(text.len() + 1)).rev().find(|&n| (0..n).all(|i| text.word(text.len() - n + i) == passage[i]));
        self.0.iter().filter_map(|passage| Some((begun(passage)?, passage))).min_by_key(|(n, _)| Reverse(*n)).map_or(&[], |(n, passage)| &passage[n..])
    }
}

impl Drafts {
    /// A chain of words that are as good as known.
    pub(crate) fn known(words: &[Word]) -> Self {
        Self { words: words.to_vec(), parents: vec![], chances: vec![Chance::SURE; words.len()] }
    }

    /// So many words does it promise, in parts of a sure one. Who does not say how sure a guess is promises each.
    pub(crate) fn promises(&self) -> u64 {
        if self.chances.is_empty() { self.words.len() as u64 * Chance::SURE.parts() } else { self.chances.iter().map(|c| c.parts()).sum() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(numbers: &[u32]) -> Vec<Word> {
        numbers.iter().copied().map(Word).collect()
    }

    #[test]
    fn the_rest_of_the_passage_that_began_first() {
        let phrases = Phrases::new([words(&[20, 21, 22, 30, 23]), words(&[10, 20, 21, 22, 31, 23]), words(&[20, 21, 22, 31, 23])]);
        let rest = |prompt: &[u32], answer: &[u32]| phrases.rest(Text(&words(prompt), &words(answer))).iter().map(|w| w.0).collect::<Vec<_>>();
        assert_eq!(rest(&[1, 2], &[3]), []);
        assert_eq!(rest(&[1, 20, 21], &[22]), [30, 23]); // it began in the prompt
        assert_eq!(rest(&[20, 21], &[22, 30, 23, 5, 10]), [20, 21, 22, 31, 23]);
        assert_eq!(rest(&[20, 21], &[22, 30, 23, 5, 10, 20, 21]), [22, 31, 23]); // and not the first one, of which only two words stand here
        assert_eq!(rest(&[1, 20, 21], &[22, 31]), [23]); // it went on differently
        assert_eq!(rest(&[1, 20, 21], &[22, 30, 23]), []); // it is whole
        assert_eq!(rest(&[21], &[22]), []); // its first word is missing
        assert_eq!(rest(&[], &[20]), [21, 22, 30, 23]);
    }

    #[test]
    #[should_panic(expected = "no rest")]
    fn one_word_is_no_passage() {
        Phrases::new([words(&[1])]);
    }
}
