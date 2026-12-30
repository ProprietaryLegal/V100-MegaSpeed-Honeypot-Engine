// SPDX-License-Identifier: Apache-2.0
//! A page hit without the corresponding state is only useful during replay.
use desk::{Batching, Cut, Drafts, Model, Reading, Record, Sizes, Start};
use std::sync::Arc;
use units::{Pos, Rows, Word};

#[derive(Clone)]
pub struct Policy(pub Batching);

impl Model for Policy {
    type Memory = Option<Pos>;
    type Proposal = Drafts;

    fn batching(&self) -> Option<&Batching> {
        Some(&self.0)
    }
    fn needs_slot(&self) -> bool {
        true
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
        None
    }
    fn reach(&self) -> Rows {
        Rows(0)
    }

    fn begin(&self, memory: &mut Self::Memory, start: Start, saved: Option<Self::Memory>) {
        assert!(
            saved.is_none() && matches!(start, Start::Empty | Start::Slot { .. } | Start::Fork { .. }),
            "Qwen4 requires a live or copied slot, got {start:?}"
        );
        *memory = None;
    }

    fn ordered(&self, memory: &mut Self::Memory, to: Pos, prompt: &Arc<[Word]>) {
        if to == Pos::of(prompt.len()) {
            *memory = Some(to);
        }
    }

    fn fork(&self, memory: &Self::Memory, prompt: &[Word], words: &[Word]) -> Option<Pos> {
        let at = (*memory)?;
        (at == Pos::of(prompt.len()) && words.len() > prompt.len() && words.starts_with(prompt)).then_some(at)
    }

    fn pick_up(&self, memory: &Self::Memory, record: Option<&Record>, words: &[Word]) -> Option<Start> {
        let record = record?;
        let n = record.done.0 as usize;
        let old = record.prompt.iter().chain(&record.answer);
        if n > record.prompt.len() && n < words.len() && old.take(n).eq(&words[..n]) {
            return Some(Start::Slot { at: record.done, from_copy: false });
        }
        let at = (*memory)?;
        (at == Pos::of(record.prompt.len()) && record.done >= at && words.len() > record.prompt.len() && words.starts_with(&record.prompt))
            .then_some(Start::Slot { at, from_copy: true })
    }
}
