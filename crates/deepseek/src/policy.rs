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
    /// Where the pack has its pictures.
    tower: Option<desk::Tower>,
}

impl Policy {
    pub fn new(cards: usize) -> Result<Self, String> {
        match cards {
            4 => Ok(Self {
                desk: DeepSeekV41 { stages: vec![Layers { count: 40, full_ms: 34. }], lag: vec![], lends: false },
                onward: false,
                tower: None,
            }),
            12 => Ok(Self { desk: DeepSeekV41::three_stages(), onward: true, tower: None }),
            // Estimate from the same desk at 30 and 34 ms/layer.
            8 => Ok(Self {
                desk: DeepSeekV41 { stages: vec![Layers { count: 20, full_ms: 30. }, Layers { count: 20, full_ms: 34. }], lag: vec![2], lends: false },
                onward: false,
                tower: None,
            }),
            _ => Err("expected one, two or three four-card boards".into()),
        }
    }

    /// Whether board P can answer for X, and guess on behind guesses, hangs on the pack: it needs the planes of those layers and of the drafter.
    pub(crate) fn lending(mut self, planes: bool) -> Self {
        self.desk.lends &= planes;
        self.onward &= planes;
        self
    }

    /// The first board looks at pictures.
    pub fn seeing(self, pictures: bool) -> Self {
        Self { tower: pictures.then_some(crate::tower::TURNS), ..self }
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
    fn tower(&self) -> Option<desk::Tower> {
        self.tower
    }
    fn next_chunk(&self, r: &Reading) -> Cut {
        let mut cut = self.desk.next_chunk_with_staged_rows(r);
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
        || !inputs.iter().chain(target).copied().all(crate::text)
    {
        return Err("expected one to six text inputs with matching target rows".into());
    }
    Ok(Rows(1 + inputs[1..].iter().zip(target).take_while(|(a, b)| a == b).count() as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use desk::Depth;

    // The legal and law1 prompts from served.jsonl first diverged at
    // tokens 31 and 32 when read with the old equal-thirds ending.
    #[test]
    fn legal_and_law1_follow_the_twelve_card_cuts() {
        let mut law1 = vec![4092; 12];
        law1.extend([2747, 1216, 896, 448]);
        for (len, cuts) in [(6695, vec![3879, 1408, 960, 448]), (54411, law1)] {
            for cards in [12, 8, 4] {
                let policy = Policy::new(cards).unwrap();
                let mut read = Reading {
                    began: Pos(0),
                    at: Pos(0),
                    end: Pos(len),
                    every_row: false,
                    from_edge: true,
                };
                for &rows in &cuts {
                    let cut = policy.next_chunk(&read);
                    let end = read.at.0 + rows;
                    let depth = if len - end >= 2560 { Depth::First { layers: 21 } } else { Depth::All };
                    assert_eq!((cut.rows, cut.depth), (Rows(rows), depth), "{cards} cards, {len} rows at {}", read.at.0);
                    assert_eq!(cut.parts.len(), cards / 4);
                    assert!(cut.parts.iter().all(|n| *n > 0));
                    if cards == 8 && depth != Depth::All {
                        assert_eq!(cut.parts[1], 1, "only layer 20 remains on board P");
                    }
                    assert_eq!(cut.save, (end == len).then_some(desk::Save::Prompt));
                    read.at = Pos(end);
                }
                assert_eq!(read.at, read.end);
            }
        }
    }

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
