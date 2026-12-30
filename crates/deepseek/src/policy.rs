// SPDX-License-Identifier: Apache-2.0
use desk::{Cut, DeepSeekV41, Depth, Drafts, Ending, Layers, Memory, Model, Prompt, Reading, Record, Save, Sizes, Start};
use std::sync::Arc;
use units::{Pos, Rows, Word};
use crate::{family::PASS, read::sweep::{Cuts, Group}};

/// Use the actual staged desk. The host carries five ids instead of a count.
/// That also lets X look up Engram for proposals while preparing a letter.
#[derive(Clone, Debug)]
pub struct Policy {
    desk: DeepSeekV41,
    /// Board P has the drafter in one launch a step, which can guess on behind guesses.
    onward: bool,
    pieces: u32,
    /// Where the pack has its pictures.
    tower: Option<desk::Tower>,
}

impl Policy {
    pub fn new(cards: usize) -> Result<Self, String> {
        Self::with_pass(cards, Rows(PASS as u32))
    }

    pub(crate) fn with_pass(cards: usize, pass: Rows) -> Result<Self, String> {
        let pieces = pass.0 / PASS as u32;
        if !pass.0.is_multiple_of(PASS as u32) || !(1..=8).contains(&pieces) || cards == 12 && pieces != 1 {
            return Err("1214 expects a pass of 4092 rows, or two to eight such pieces on one or two boards".into());
        }
        // The experts of a pack for four or eight cards lie in the host's memory.
        let ending = if cards == 12 { Ending::Exact } else { Ending::Alone };
        match cards {
            4 => Ok(Self {
                desk: DeepSeekV41 { stages: vec![Layers { count: 40, full_ms: 34. }], lag: vec![], ending, lends: false },
                onward: false,
                pieces,
                tower: None,
            }),
            12 => Ok(Self { desk: DeepSeekV41::three_stages(), onward: true, pieces, tower: None }),
            // Estimate from the same desk at 30 and 34 ms/layer.
            8 => Ok(Self {
                desk: DeepSeekV41 { stages: vec![Layers { count: 20, full_ms: 30. }, Layers { count: 20, full_ms: 34. }], lag: vec![if pieces > 1 { 1 } else { 2 }], ending, lends: false },
                onward: false,
                pieces,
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

    /// What is left of a prompt as one group, however wide. None where the cards read chunk by chunk, or all in one.
    fn rest(&self, r: &Reading) -> Option<Cuts> {
        let alone = self.pieces > 1 && !r.every_row && self.next_chunk(r).depth != Depth::All;
        alone.then(|| Cuts::new(r.end.since(r.at).0 as usize, true))
    }

    /// So many full pieces the widest group has.
    pub(crate) fn capacity(&self, longest: Pos) -> u64 {
        // The desk must leave room for at least one answer.
        let all = Reading { began: Pos::ZERO, at: Pos::ZERO, end: Pos(longest.0 - 1), every_row: false, from_edge: true };
        self.rest(&all).map_or(0, |cuts| cuts.keys().min(self.pieces as usize) as u64)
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
    /// As many pieces as one, so that an expert missing in a layer is fetched once for all of them. The last group takes the prompt's end along.
    fn group(&self, r: &Reading) -> Option<Cut> {
        let rest = self.rest(r)?;
        // Spread the cost of a fetch evenly: nine full pieces go as five and four.
        let left = rest.keys();
        let count = left.div_ceil(left.div_ceil(self.pieces as usize));
        let ends = count == left;
        let cuts = if ends { rest } else { Cuts::new(count * PASS as usize, false) };
        Some(Cut {
            rows: Rows(cuts.rows() as u32),
            depth: if ends { Depth::Alone { from: 20 } } else { Depth::First { layers: 21 } },
            // Through layer 19 every piece's attention and then all their experts, a layer at a time. What is behind them lies on the second
            // board or on the same one: one part for the keys of layer 20 and, on the same board, the end's place, and then the end's layers.
            parts: {
                let (sweeps, last) = (20 * (cuts.count() + 1), if ends { 20 } else { 0 });
                if self.lag().is_empty() { vec![(sweeps + 1 + last) as u8] } else { vec![sweeps as u8, last.max(1) as u8] }
            },
            save: ends.then_some(Save::Prompt),
        })
    }
    fn is_group(&self, chunk: &Prompt) -> bool {
        self.pieces > 1 && Group::is(chunk)
    }
    fn tower(&self) -> Option<desk::Tower> {
        self.tower
    }
    fn next_chunk(&self, r: &Reading) -> Cut {
        let mut cut = self.desk.next_chunk_with_staged_rows(r);
        // A separate store is not bound. Do not advertise interior saves.
        if cut.save == Some(Save::Place) {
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

    // The legal and law1 prompts from served.jsonl first diverged at
    // tokens 31 and 32 when read with the old equal-thirds ending.
    #[test]
    fn legal_and_law1_follow_the_twelve_card_cuts() {
        let mut law1 = vec![4092; 12];
        law1.extend([2747, 1216, 896, 448]);
        for (len, cuts) in [(6695, vec![3879, 1408, 960, 448]), (54411, law1)] {
            let skips = |end| if len - end >= 2560 { Depth::First { layers: 21 } } else { Depth::All };
            follow(12, 0, len, &cuts, skips);
        }
    }

    fn follow(cards: usize, began: u32, end: u32, cuts: &[u32], depth: impl Fn(u32) -> Depth) {
        let policy = Policy::new(cards).unwrap();
        let mut read = Reading { began: Pos(began), at: Pos(began), end: Pos(end), every_row: false, from_edge: began == 0 };
        for &rows in cuts {
            let cut = policy.next_chunk(&read);
            let to = read.at.0 + rows;
            assert_eq!((cut.rows, cut.depth), (Rows(rows), depth(to)), "{cards} cards, {began}..{end} at {}", read.at.0);
            assert_eq!(cut.parts.len(), cards / 4);
            assert!(cut.parts.iter().all(|n| *n > 0));
            if cards == 8 && matches!(cut.depth, Depth::First { .. }) {
                assert_eq!(cut.parts[1], 1, "only layer 20 remains on board P");
            }
            assert_eq!(cut.save, (to == end).then_some(desk::Save::Prompt));
            read.at = Pos(to);
        }
        assert_eq!(read.at, read.end);
    }

    /// By hand: 512 rows and the rest of a division by four end a read, full chunks lie before them, and a rest below 64 takes 64
    /// from the chunk before it. A read counts from where the chat goes on.
    #[test]
    fn with_experts_in_the_hosts_memory_a_prompt_ends_by_itself() {
        let mut law1 = vec![4092; 13];
        law1.extend([700, 515]);
        for (began, len, cuts) in [
            (0, 768, vec![256, 512]),
            (0, 984, vec![472, 512]),
            (0, 4604, vec![4092, 512]),
            (0, 4608, vec![4032, 64, 512]),
            (0, 4667, vec![4088, 64, 515]),
            (0, 4668, vec![4092, 64, 512]),
            (0, 6695, vec![4092, 2088, 515]),
            (0, 54411, law1),
            (128_000, 1001, vec![488, 513]),
        ] {
            let end = began + len;
            for cards in [8, 4] {
                follow(cards, began, end, &cuts, |to| if to == end { Depth::Alone { from: 20 } } else { Depth::First { layers: 21 } });
                follow(cards, began, began + 767, &[767], |_| Depth::All);
                follow(cards, began, began + 5, &[5], |_| Depth::All);
            }
        }
        // Scores for every row need all of them.
        let mut read = Reading { began: Pos(0), at: Pos(0), end: Pos(6695), every_row: true, from_edge: true };
        while read.at < read.end {
            let cut = Policy::new(4).unwrap().next_chunk(&read);
            assert_eq!(cut.depth, Depth::All);
            read.at = read.at.plus(cut.rows);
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
