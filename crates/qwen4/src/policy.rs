// SPDX-License-Identifier: Apache-2.0
//! A page hit without the corresponding state is only useful during replay.
use desk::{Batching, Cut, Drafts, Model, Reading, Record, Sizes, Start};
use std::sync::Arc;
use units::{Pos, Rows, Word};

#[derive(Clone)]
pub struct Policy(pub Batching);

/// A slot keeps the end of the prompt and the input to the most recent
/// pass. A write replaces that input, but leaves the saved end alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Progress {
    Reading(Pos),
    Read { from: Pos, end: Pos },
    Writing { end: Pos },
}

impl Progress {
    fn saved(self) -> Option<Pos> {
        match self {
            Self::Reading(_) => None,
            Self::Read { end, .. } | Self::Writing { end } => Some(end),
        }
    }
}

impl Model for Policy {
    type Memory = Progress;
    type Proposal = Drafts;

    fn batching(&self) -> Option<&Batching> {
        Some(&self.0)
    }
    fn needs_slot(&self) -> bool {
        true
    }
    fn tower(&self) -> Option<desk::Tower> {
        // At most a full pass, the two pictures cut by its ends, and the gap
        // where one picture did not fit at the end of the ring.
        Some(crate::tower::TURNS)
    }
    fn sizes(&self) -> Sizes {
        self.0.sizes()
    }
    fn lag(&self) -> &[u8] {
        &[]
    }
    fn next_chunk(&self, reading: &Reading) -> Cut {
        self.0.next_chunk(reading)
    }
    fn unused(&self) -> Self::Memory {
        Progress::Reading(Pos::ZERO)
    }
    fn reach(&self) -> Rows {
        Rows(0)
    }

    fn begin(&self, memory: &mut Self::Memory, start: Start, saved: Option<Self::Memory>) {
        assert!(
            saved.is_none() && matches!(start, Start::Empty | Start::Slot { .. } | Start::Fork { .. }),
            "Qwen4 requires a live or copied slot, got {start:?}"
        );
        *memory = Progress::Reading(start.at());
    }

    fn ordered(&self, memory: &mut Self::Memory, to: Pos, prompt: &Arc<[Word]>) {
        let end = Pos::of(prompt.len());
        *memory = match *memory {
            Progress::Reading(from) if to == end => Progress::Read { from, end },
            Progress::Reading(_) => Progress::Reading(to),
            Progress::Read { .. } | Progress::Writing { .. } => Progress::Writing { end },
        };
    }

    fn fork(&self, memory: &Self::Memory, prompt: &[Word], words: &[Word]) -> Option<Pos> {
        let at = memory.saved()?;
        (at == Pos::of(prompt.len()) && words.len() > prompt.len() && words.starts_with(prompt)).then_some(at)
    }

    fn pick_up(&self, memory: &Self::Memory, record: Option<&Record>, words: &[Word]) -> Option<Start> {
        let record = record?;
        let n = record.done.0 as usize;
        let old = record.prompt.iter().chain(&record.answer);
        if n > record.prompt.len() && n < words.len() && old.take(n).eq(&words[..n]) {
            return Some(Start::Slot { at: record.done, from_copy: false });
        }
        // Identical prompts still need the final row for scores. Replay
        // the same suffix so the drafter sees its whole window again.
        if let Progress::Read { from, end } = *memory
            && from > Pos::ZERO && record.done == end && words == record.prompt.as_ref()
        {
            return Some(Start::Slot { at: from, from_copy: false });
        }
        let at = memory.saved()?;
        (at == Pos::of(record.prompt.len()) && record.done >= at && words.len() > record.prompt.len() && words.starts_with(&record.prompt))
            .then_some(Start::Slot { at, from_copy: true })
    }
}
