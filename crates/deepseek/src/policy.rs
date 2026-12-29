// SPDX-License-Identifier: Apache-2.0
use desk::{Cut, DeepSeekV41, Drafts, Layers, Memory, Model, Reading, Record, Sizes, Start};
use std::sync::Arc;
use units::{Pos, Rows, Word};

/// Use the actual staged desk. The host carries five ids instead of a count.
/// That also lets X look up Engram for proposals while preparing a letter.
#[derive(Clone, Debug)]
pub struct Policy {
    desk: DeepSeekV41,
    /// Board P has the drafter in one launch a step, which can guess on behind guesses.
    onward: bool,
}

impl Policy {
    pub fn new(cards: usize) -> Result<Self, String> {
        match cards {
            12 => Ok(Self { desk: DeepSeekV41::three_stages(), onward: true }),
            // Estimate from the same desk at 30 and 34 ms/layer.
            8 => Ok(Self {
                desk: DeepSeekV41 { stages: vec![Layers { count: 20, full_ms: 30. }, Layers { count: 20, full_ms: 34. }], lag: vec![2], lends: false },
                onward: false,
            }),
            _ => Err("expected two or three four-card boards".into()),
        }
    }

    /// Whether board P can answer for X, and guess on behind guesses, hangs on the pack: it needs the planes of those layers and of the drafter.
    pub(crate) fn lending(mut self, planes: bool) -> Self {
        self.desk.lends &= planes;
        self.onward &= planes;
        self
    }
}

impl Model for Policy {
    type Memory = Memory;
    type Proposal = Drafts;
    fn sizes(&self) -> Sizes {
        self.desk.sizes()
    }
    fn lag(&self) -> &[u8] {
        self.desk.lag()
    }
    fn lends(&self) -> bool {
        self.desk.lends()
    }
    fn guesses_on(&self) -> bool {
        self.onward
    }
    fn next_chunk(&self, r: &Reading) -> Cut {
        let mut cut = self.desk.next_chunk(r);
        // A separate store is not bound. Do not advertise interior saves.
        if cut.save == Some(desk::Save::Place) {
            cut.save = None;
        }
        cut
    }
    fn unused(&self) -> Memory {
        self.desk.unused()
    }
    fn reach(&self) -> Rows {
        self.desk.reach()
    }
    fn begin(&self, m: &mut Memory, start: Start, saved: Option<Memory>) {
        assert!(
            matches!(start, Start::Empty | Start::Slot { .. }) && saved.is_none(),
            "no external store"
        );
        self.desk.begin(m, start, None);
    }
    fn ordered(&self, m: &mut Memory, to: Pos, prompt: &Arc<[Word]>) {
        self.desk.ordered(m, to, prompt);
    }
    fn pick_up(&self, m: &Memory, r: Option<&Record>, words: &[Word]) -> Option<Start> {
        self.desk.pick_up(m, r, words)
    }
}

/// Number of target inputs to keep. Row zero consumes the anchor even
/// when the first proposal loses. The final output is the next anchor.
pub fn verify(inputs: &[Word], target: &[Word]) -> Result<Rows, String> {
    if !(1..=6).contains(&inputs.len())
        || target.len() != inputs.len()
        || inputs.iter().chain(target).any(|w| w.0 >= 129280 || w.0 == 129264)
    {
        return Err("expected one to six text inputs with matching target rows".into());
    }
    Ok(Rows(1 + inputs[1..].iter().zip(target).take_while(|(a, b)| a == b).count() as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_disagreement_is_the_next_anchor() {
        // Two public prompts with a common beginning, then the next real word.
        let [we, the, people, end] = [Word(2581), Word(270), Word(9637), Word(1)];
        assert_eq!(verify(&[we, the, people], &[the, people, end]), Ok(Rows(3)));
        assert_eq!(verify(&[we, the, people], &[the, end, people]), Ok(Rows(2)));
        assert_eq!(verify(&[we, the, people], &[people, the, end]), Ok(Rows(1)));
        assert!(verify(&[we, the], &[the]).is_err());
    }
}
