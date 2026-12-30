// SPDX-License-Identifier: Apache-2.0
//! A page hit can only be used together with the recurrent state at that position.
use desk::{Batching, Cut, Drafts, Model, Reading, Record, Save, Sizes, Start};
use std::sync::Arc;
use units::{PAGE, Pos, Rows, Word};

#[derive(Clone)]
pub struct Policy(pub Batching);

// A repeated question needs at least one input row to draw again. Keep a
// complete page boundary so that even a hit ending at the previous page
// can restore the state. A single-page question can still seed a later turn.
fn checkpoint(end: Pos) -> Pos {
    if end.0 <= PAGE {
        end
    } else {
        Pos((end.0 - 1) / PAGE * PAGE)
    }
}

impl Model for Policy {
    type Memory = Option<Pos>;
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
        None
    }

    fn begin(&self, memory: &mut Self::Memory, start: Start, saved: Option<Self::Memory>) {
        assert!(saved.is_none(), "Nano has no host snapshot");
        *memory = match start {
            Start::Empty => None,
            Start::Slot { at, from_copy: true } => {
                assert_eq!(*memory, Some(at), "missing Nano checkpoint");
                Some(at)
            }
            Start::Slot { at, from_copy: false } => memory.filter(|&old| old <= at),
            _ => panic!("Nano needs a matching recurrent slot"),
        };
    }

    fn ordered(&self, memory: &mut Self::Memory, to: Pos, prompt: &Arc<[Word]>) {
        if to == checkpoint(Pos::of(prompt.len())) {
            *memory = Some(to);
        }
    }

    fn pick_up(&self, memory: &Self::Memory, record: Option<&Record>, words: &[Word]) -> Option<Start> {
        let record = record?;
        let n = record.done.0 as usize;
        if n > record.prompt.len() && n < words.len()
            && record.prompt.iter().chain(&record.answer).take(n).eq(&words[..n])
        {
            return Some(Start::Slot { at: record.done, from_copy: false });
        }
        let at = (*memory)?;
        let prefix = record.prompt.get(..at.0 as usize)?;
        (at <= record.done && prefix.len() < words.len() && words.starts_with(prefix))
            .then_some(Start::Slot { at, from_copy: true })
    }

    fn reach(&self) -> Rows {
        Rows(0)
    }
}
