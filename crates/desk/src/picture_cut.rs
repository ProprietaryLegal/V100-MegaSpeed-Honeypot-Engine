// SPDX-License-Identifier: Apache-2.0
use crate::{Pos, Question, Rows, pictures};

#[cfg(test)]
#[path = "picture_tests.rs"]
mod tests;

/// Each distinct picture costs all its cells, even for a suffix restored
/// from a page. Prefer a cut before the picture to encoding it twice.
pub(crate) fn limit(q: &Question, at: Pos, rows: Rows) -> Rows {
    let Some(more) = q.more.as_ref().filter(|m| !m.pictures.is_empty()) else {
        return rows;
    };
    let mut seen = std::collections::BTreeSet::new();
    let mut cost = 0;
    let mut i = 0;
    let mut rows = rows;
    while i < rows.0 as usize {
        let w = q.prompt[at.0 as usize + i];
        if !pictures::is_cell(w) {
            i += 1;
            continue;
        }
        // Muse has one source index per prompt row in a picture pass.
        // A text-only prefix may still use the entire read budget.
        if i >= pictures::CELLS {
            return Rows(i as u32);
        }
        rows = rows.min(Rows(pictures::CELLS as u32));
        let (p, cell) = more.pictures.iter().find_map(|p| p.cell(w).map(|cell| (&p.picture, cell))).expect("unbound picture word");
        if seen.insert(p.id()) {
            cost += p.cells();
        }
        let end = i + p.cells() - cell;
        if i > 0 && (end > rows.0 as usize || cost >= pictures::STAGED) {
            return Rows(i as u32);
        }
        if p.cells() >= pictures::STAGED {
            return rows.min(Rows(end as u32));
        }
        i = end;
    }
    rows
}

use crate::policy::Reader;
use crate::{ChatNo, ChunkNo, Depth, Desk, Model, Order, PieceNo, Prompt, StageNo, Work};

/// One tower uses the prompt scratch. Until its last cell has gone through
/// text, writers can run beside it but another prompt cannot.
#[derive(Clone, Debug)]
pub(crate) struct Tower {
    pub chat: ChatNo,
    pub through: Pos,
    picture: pictures::Named,
    layer: u8,
}

impl<M: Model> Desk<M> {
    pub(crate) fn tower_turn(&mut self, reader: &Reader, piece: PieceNo) -> Option<Order> {
        if self.tower.is_none() {
            let (chat, at, q) = match reader {
                Reader::New(entry) => (entry.chat, entry.start.at(), &self.waiting.first()?.chat.ask.question),
                Reader::Here(chat) => {
                    let r = self.running.iter().find(|r| r.chat.no == *chat)?;
                    (*chat, r.done, &r.chat.ask.question)
                }
            };
            let w = q.prompt[at.0 as usize];
            let (picture, i) = q.more.as_ref()?.pictures.iter().find_map(|p| p.cell(w).map(|i| (p.clone(), i)))?;
            let cells = picture.picture.cells();
            if cells < pictures::STAGED {
                return None;
            }
            if let Reader::New(entry) = reader {
                self.let_in(entry.clone());
            }
            self.tower = Some(Tower { chat, through: at.plus(Rows((cells - i) as u32)), picture, layer: 0 });
        }
        let t = self.tower.as_mut().unwrap();
        if t.layer == 50 {
            return None;
        }
        let first = t.layer;
        // ESTIMATE from 5.8 s for the 50 blocks of 4096 cells on the 3090.
        // Two large blocks or a proportionately larger group of small ones.
        let cells = t.picture.picture.cells();
        let count = (8192 / cells).min(50) as u8;
        t.layer = (first + count).min(50);
        let r = self.running.iter().find(|r| r.chat.no == t.chat).unwrap();
        self.given.chunks += 1;
        let chunk = Prompt {
            no: ChunkNo(self.given.chunks),
            chat: t.chat,
            slot: r.slot,
            pictures: vec![t.picture.clone()].into(),
            shown: vec![],
            words: r.chat.ask.question.prompt.clone(),
            from: r.done,
            rows: t.through.since(r.done),
            depth: Depth::All,
            start: None,
            last: None,
            scores: None,
            save: None,
            pages: Default::default(),
        };
        let work = Work { chunk, first, end: t.layer, of: 50, assisted: false };
        Some(Order::Part { piece, work: vec![Some(work)], out: None, told_by: StageNo(0) })
    }
}
