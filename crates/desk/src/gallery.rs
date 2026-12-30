// SPDX-License-Identifier: Apache-2.0
//! Pictures before a tower with orders of its own (`Model::tower`). The other way, a tower that shares the room of a prompt's pass, is `picture_cut.rs`.
//!
//! The tower looks at a picture right before the first chunk with rows of it, in parts of about 30 ms like those of a chunk: whoever writes meanwhile has a round behind each. What it has seen
//! stays in the gallery, a ring of rows. So a picture that lies over the edge of two chunks is looked at once, a chunk may end anywhere in one, and a question that comes again to a picture
//! finds it there, whoever brought it. A picture that has made room for others is looked at again. No chunk is ever under way whose rows a later picture could take: an order for the tower
//! goes out only where a chunk could begin, and by then the first layer has read the rows of every chunk before it.
use crate::desk::Desk;
use crate::model::{Model, Reading, Tower};
use crate::order::{Order, Question, Shown, pictures};
use crate::policy::Reader;
use ::units::*;
use std::collections::VecDeque;

#[derive(Clone, Debug, Default)]
pub(crate) struct Gallery {
    /// So many rows were given away since the start, those too that stay free where a picture does not fit in front of the ring's end.
    given: u64,
    /// What lies there, the oldest first: which picture, and behind how many rows given away.
    there: VecDeque<(pictures::Id, u64)>,
    /// What the tower is at.
    open: Option<Open>,
}

#[derive(Clone, Debug)]
struct Open {
    chat: ChatNo,
    picture: pictures::Named,
    from: u64,
    part: u8,
    of: u8,
}

/// The pictures that some of these rows belong to, and where in the prompt each begins.
fn among(q: &Question, from: Pos, rows: Rows) -> impl Iterator<Item = (Pos, &pictures::Named)> {
    let named = q.more.as_ref().map_or(&[][..], |more| &more.pictures);
    // Without any the words need not be looked at.
    let (mut at, end) = (from.0 as usize, if named.is_empty() { 0 } else { from.plus(rows).0 as usize });
    std::iter::from_fn(move || {
        at += q.prompt.get(at..end)?.iter().position(|word| pictures::is_cell(*word))?;
        let find = |picture: &'_ &pictures::Named| picture.cell(q.prompt[at]).is_some();
        let picture = named.iter().find(find).expect("a row of a picture that nobody brought");
        let first = at - picture.cell(q.prompt[at]).unwrap();
        at = first + picture.picture.cells();
        Some((Pos::of(first), picture))
    })
}

impl Gallery {
    fn find(&self, picture: &pictures::Named) -> Option<u64> {
        self.there.iter().find(|(id, _)| *id == picture.picture.id()).map(|(_, from)| *from)
    }

    /// Room for a picture that is not there. The oldest go, as many as it needs.
    fn hang(&mut self, tower: Tower, chat: ChatNo, picture: pictures::Named) -> Open {
        let (rows, ring) = (picture.picture.cells() as u64, u64::from(tower.gallery.0));
        assert!(rows <= ring, "a picture of {rows} rows for a gallery of {ring}");
        let left = ring - self.given % ring;
        let from = self.given + if rows > left { left } else { 0 };
        self.given = from + rows;
        self.there.retain(|(_, old)| self.given <= old + ring);
        let part = u64::from(tower.part.0);
        Open { chat, picture, from, part: 0, of: ((rows + part / 2) / part).clamp(1, 32) as u8 }
    }

    /// The chat has gone. What the tower has begun for it alone is not ended.
    pub fn leave(&mut self, chat: ChatNo) {
        self.open.take_if(|open| open.chat == chat);
    }

    /// Where the pictures lie that these rows belong to.
    pub fn shown(&self, tower: Tower, q: &Question, from: Pos, rows: Rows) -> Vec<Shown> {
        let place = |picture| self.find(picture).expect("a chunk with rows of a picture that the tower has not seen") % u64::from(tower.gallery.0);
        among(q, from, rows).map(|(at, picture)| Shown { at, rows: Rows(picture.picture.cells() as u32), place: place(picture) as u32 }).collect()
    }
}

impl<M: Model> Desk<M> {
    /// The first picture that this reader's next chunk has rows of and that is not in the gallery.
    pub(crate) fn unseen(&self, reader: &Reader) -> Option<&pictures::Named> {
        self.model.tower()?;
        let (ask, start, at) = match reader {
            Reader::Here(chat) => {
                let r = self.running.iter().find(|r| r.chat.no == *chat).expect("a turn for a chat that is not here");
                (&r.chat.ask, r.start, r.done)
            }
            Reader::New(entry) => {
                let w = self.waiting.iter().find(|w| w.chat.no == entry.chat).expect("a chat comes in that does not wait");
                (&w.chat.ask, entry.start, entry.start.at())
            }
        };
        ask.question.more.as_ref().filter(|more| !more.pictures.is_empty())?;
        let rows = self.model.next_chunk(&Reading::new(ask, start, at)).rows;
        among(&ask.question, at, rows).map(|(_, picture)| picture).find(|picture| self.gallery.find(picture).is_none())
    }

    /// What goes out in place of this reader's next chunk while it lacks a picture: the tower's next part. A picture that was begun for another chat is finished first, for the tower has room
    /// for one.
    pub(crate) fn see_first(&mut self, reader: &Reader) -> Option<Order> {
        let missing = self.unseen(reader)?.clone();
        let tower = self.model.tower().expect("only a tower has something to look at");
        let chat = match reader { Reader::Here(chat) => *chat, Reader::New(entry) => entry.chat };
        let mut open = self.gallery.open.take().unwrap_or_else(|| self.gallery.hang(tower, chat, missing));
        let order = Order::See {
            piece: PieceNo(self.given.pieces + 1), picture: open.picture.clone(), place: (open.from % u64::from(tower.gallery.0)) as u32, part: open.part, of: open.of,
        };
        open.part += 1;
        if open.part < open.of {
            self.gallery.open = Some(open);
        } else {
            self.gallery.there.push_back((open.picture.picture.id(), open.from));
        }
        self.rounds_are_owed();
        Some(order)
    }
}
