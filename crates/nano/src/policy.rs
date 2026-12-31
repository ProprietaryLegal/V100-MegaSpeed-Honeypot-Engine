// SPDX-License-Identifier: Apache-2.0
//! A page hit can only be used together with the recurrent state at that position.
use desk::{Batching, Cut, Drafts, Model, Reading, Record, Save, Sizes, Start};
use std::sync::Arc;
use units::{PAGE, Pos, Rows, Word};

#[derive(Clone)]
pub struct Policy(pub Batching);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Memory {
    at: Pos,
    saved: Option<Pos>,
}

// A repeated question needs at least one input row to draw again. Keep a
// complete page boundary so that even a hit ending at the previous page
// can restore the state. A single-page question can still seed a later turn.
pub(crate) fn checkpoint(end: Pos) -> Pos {
    if end.0 <= PAGE {
        end
    } else {
        Pos((end.0 - 1) / PAGE * PAGE)
    }
}

// A full WY prefix needs more than 64 rows. Keep at least five complete
// pages before the last one. Only an isolated prompt can use both spans.
pub(crate) fn together(from: Pos, end: Pos) -> bool {
    from.0.is_multiple_of(PAGE) && end.0 > from.0 + 5 * PAGE
}

impl Model for Policy {
    type Memory = Memory;
    type Proposal = Drafts;

    fn batching(&self) -> Option<&Batching> {
        Some(&self.0)
    }

    fn needs_slot(&self) -> bool {
        true
    }

    // The drafter owns private KV in the slot. Never advertise a cross-slot
    // fork unless the reader also gets that history.
    fn sizes(&self) -> Sizes {
        self.0.sizes()
    }

    fn lag(&self) -> &[u8] {
        &[]
    }

    fn next_chunk(&self, reading: &Reading) -> Cut {
        let mut cut = self.0.next_chunk(reading);
        let mark = checkpoint(reading.end);
        // MEASURED on four V100s, 2026-12-30. Both laps improved through
        // 15,040 new rows. Longer reads saw no clear gain and rounding
        // changed draft acceptance. A short follow-up also benefits
        // from one pass. Its final page rounds differently.
        const SHORT: Rows = Rows(16_384);
        if self.0.drafts.len() == 1
            && reading.end.since(reading.began) <= SHORT
            && reading.at.plus(cut.rows) == reading.end
            && together(reading.at, reading.end)
        {
            return cut;
        }
        cut.save = None;
        if reading.at < mark {
            cut.rows = cut.rows.min(mark.since(reading.at));
            if reading.at.plus(cut.rows) == mark {
                cut.save = Some(Save::Prompt);
            }
        }
        cut
    }

    fn unused(&self) -> Self::Memory {
        Memory { at: Pos::ZERO, saved: None }
    }

    fn begin(&self, memory: &mut Self::Memory, start: Start, saved: Option<Self::Memory>) {
        assert!(saved.is_none(), "Nano has no host snapshot");
        memory.at = start.at();
        memory.saved = match start {
            Start::Empty => None,
            Start::Slot { at, from_copy: true } => {
                assert_eq!(memory.saved, Some(at), "missing Nano checkpoint");
                Some(at)
            }
            Start::Slot { at, from_copy: false } => memory.saved.filter(|&old| old <= at),
            _ => panic!("Nano needs a matching recurrent slot"),
        };
    }

    fn ordered(&self, memory: &mut Self::Memory, to: Pos, prompt: &Arc<[Word]>) {
        let end = Pos::of(prompt.len());
        let mark = checkpoint(end);
        // A split read stops at the mark. Only a joined cut can reach
        // the end with more than a single page still to process.
        if to == mark || (self.0.drafts.len() == 1 && to == end && together(memory.at, end)) {
            memory.saved = Some(mark);
        }
        memory.at = to;
    }

    fn pick_up(&self, memory: &Self::Memory, record: Option<&Record>, words: &[Word]) -> Option<Start> {
        let record = record?;
        let n = record.done.0 as usize;
        if n > record.prompt.len() && n < words.len()
            && record.prompt.iter().chain(&record.answer).take(n).eq(&words[..n])
        {
            return Some(Start::Slot { at: record.done, from_copy: false });
        }
        let at = memory.saved?;
        let prefix = record.prompt.get(..at.0 as usize)?;
        (at <= record.done && prefix.len() < words.len() && words.starts_with(prefix))
            .then_some(Start::Slot { at, from_copy: true })
    }

    fn reach(&self) -> Rows {
        Rows(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use desk::{Pass, Window};
    use units::Time;

    #[test]
    fn one_pass_keeps_the_last_complete_page_for_a_repeat() {
        let mut policy = Policy(Batching {
            common: 256,
            window: Window::None,
            drafts: vec![Rows(3)],
            read: vec![Pass::new(4096, 30_000)],
            write: vec![Pass::new(4, 5_000)],
            mixed: false,
            max_wait: Time(200_000),
            company: vec![],
        });
        let mut r = Reading { began: Pos::ZERO, at: Pos::ZERO, end: Pos(984), every_row: false, from_edge: true };
        // The last eight rows of a repeat need their own head. A hit is
        // valid only if every word up through row 976 is unchanged.
        let prompt: Arc<[Word]> = [2599, 9056, 1398, 10188, 1460].map(Word).into_iter().cycle().take(984).collect();
        let record = Record { prompt: prompt.clone(), pictures: Default::default(), answer: vec![], done: r.end };
        let mut memory = policy.unused();
        policy.begin(&mut memory, Start::Empty, None);
        let cut = policy.next_chunk(&r);
        assert_eq!((cut.rows, cut.save), (Rows(984), Some(Save::Prompt)));
        policy.ordered(&mut memory, r.end, &prompt);
        let pick = |words: &[Word]| policy.pick_up(&memory, Some(&record), words);
        let mut changed = prompt.to_vec();
        changed.swap(976, 977);
        assert_eq!(pick(&changed), Some(Start::Slot { at: Pos(976), from_copy: true }));
        changed.swap(974, 975);
        assert_eq!(pick(&changed), None);
        r.end = Pos(992);
        assert_eq!(policy.next_chunk(&r).rows, Rows(992));
        r.at = Pos(1);
        assert_eq!(policy.next_chunk(&r).rows, Rows(975));
        // The same suffix can finish a long read or a short follow-up.
        // Keep two cuts only for the long read, even at the same offset.
        r.at = Pos(16_384);
        r.end = Pos(17_368);
        assert_eq!(policy.next_chunk(&r).rows, Rows(976));
        r.began = r.at;
        assert_eq!(policy.next_chunk(&r).rows, Rows(984));
        r.began = Pos(12_288);
        assert_eq!(policy.next_chunk(&r).rows, Rows(984));
        r.began = Pos::ZERO;
        r.end = Pos(992);
        r.at = Pos::ZERO;
        policy.0.drafts.push(Rows(3));
        assert_eq!(policy.next_chunk(&r).rows, Rows(976));
    }
}
