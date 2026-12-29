// SPDX-License-Identifier: Apache-2.0
//! The one decision: what goes next. A function of the desk as it stands and the time; it changes nothing. RULES.md, sections 2 to 7.

use std::cmp::Reverse;

use crate::chat::*;
use crate::desk::{Desk, Kind};
use crate::lanes::Parts;
use crate::lineup::Lineup;
use crate::model::Model;
use crate::order::Start;
use ::units::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Turn {
    /// Nothing can go before something that is under way is done, or nobody is here.
    Wait,
    Round(ChatNo),
    /// A chunk goes through all stages at once.
    Whole(Reader),
    Part { enter: Enter, parts: Parts },
}

/// Whose chunk it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reader {
    Here(ChatNo),
    New(Entry),
}

/// A chat comes in: into which slot, and where it goes on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub chat: ChatNo,
    pub slot: SlotNo,
    pub start: Start,
}

/// Which chunk enters the lanes with a part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Enter {
    One(Reader),
    Nobody,
    /// It was the turn of those who wait, and none of them can come in now.
    NoneCould,
}

/// Whose turn it is to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Due {
    Here(ChatNo),
    Waiting,
}

/// How far a reader is. The end of a prompt is read before anything else, and one that has begun before one that has not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stretch {
    Head,
    Tail,
    TailBegun,
}

/// How chunks go now.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Chunks {
    Whole,
    InParts,
}

impl<M: Model> Desk<M> {
    /// So many orders does the first stage have before it, or has had. A guess is nothing to it.
    pub(crate) fn in_line(&self) -> usize {
        self.flight.iter().filter(|f| f.kind != Kind::Guess).count()
    }

    /// What goes next.
    pub(crate) fn choose(&self, now: Time) -> Turn {
        if self.cutting(now) {
            return self.beside_parts(now);
        }
        if self.in_line() >= self.stages() {
            return Turn::Wait;
        }
        match self.who_reads(Chunks::Whole) {
            Some(Due::Here(chat)) => Turn::Whole(Reader::Here(chat)),
            Some(Due::Waiting) => self.who_comes_in().map_or(Turn::Wait, |entry| Turn::Whole(Reader::New(entry))),
            None => oldest(self.running.iter().filter(|r| r.can_write())).map_or(Turn::Wait, Turn::Round),
        }
    }

    /// Chunks are cut into parts while one is in the lanes, when somebody reads beside one who writes,
    /// and for a chat that is alone but was not a minute ago: the next one may come at any moment.
    pub(crate) fn cutting(&self, now: Time) -> bool {
        let alone = self.open() == 1 && self.had_company(now);
        !self.lanes.is_empty() || (self.running.iter().any(Running::writes) || alone) && self.who_reads(Chunks::InParts).is_some()
    }

    fn had_company(&self, now: Time) -> bool {
        self.company.is_some_and(|at| now.0 - at.0 <= self.settings.company_us)
    }

    /// After every part each writer is owed one round.
    fn beside_parts(&self, now: Time) -> Turn {
        let writers = self.running.iter().filter(|r| r.writes()).count();
        if writers == 0 {
            let parts = if self.had_company(now) { Parts::One } else { Parts::All };
            return if self.in_line() >= self.stages() { Turn::Wait } else { self.next_part(parts) };
        }
        if self.in_line() >= writers + 2 {
            return Turn::Wait;
        }
        let ready = |chat: &&ChatNo| self.running.iter().any(|r| r.chat.no == **chat && r.can_write());
        if let Some(chat) = self.owed.iter().find(ready) {
            return Turn::Round(*chat);
        }
        let parts = self.flight.iter().filter(|f| f.is_part()).count();
        if self.owed.is_empty() && parts < 2 { self.next_part(Parts::One) } else { Turn::Wait }
    }

    fn next_part(&self, parts: Parts) -> Turn {
        let due = if self.lanes.has_room() { self.who_reads(Chunks::InParts) } else { None };
        let enter = match due {
            None => Enter::Nobody,
            Some(Due::Here(chat)) => Enter::One(Reader::Here(chat)),
            Some(Due::Waiting) => self.who_comes_in().map_or(Enter::NoneCould, |entry| Enter::One(Reader::New(entry))),
        };
        Turn::Part { enter, parts }
    }

    /// Ends of prompts first. Otherwise those who wait and those who read take turns, and among the readers the one whose last chunk is oldest.
    fn who_reads(&self, chunks: Chunks) -> Option<Due> {
        let mut readers: Vec<&Running> = self.running.iter().filter(|r| r.reads()).collect();
        let lineup = if chunks == Chunks::Whole { self.lineup() } else { Lineup::None };
        if lineup == Lineup::LongestFirst {
            let longest = readers.iter().map(|r| r.left()).max();
            readers.retain(|r| Some(r.left()) == longest);
        }
        let furthest = readers.iter().map(|r| self.stretch(r)).max().unwrap_or(Stretch::Head);
        readers.retain(|r| self.stretch(r) == furthest);

        let second = chunks == Chunks::Whole && self.chunks_in_a_row == 1;
        let their_turn = match lineup {
            Lineup::None => furthest == Stretch::Head && (readers.is_empty() || self.reader_was_last && !second),
            Lineup::LetIn => true,
            Lineup::LongestFirst => false,
        };
        if their_turn && self.door_is_open() { Some(Due::Waiting) } else { oldest(readers.into_iter()).map(Due::Here) }
    }

    pub(crate) fn stretch(&self, reader: &Running) -> Stretch {
        let tail = self.model.sizes().tail.min(reader.whole());
        match reader.left().cmp(&tail) {
            std::cmp::Ordering::Greater => Stretch::Head,
            std::cmp::Ordering::Equal => Stretch::Tail,
            std::cmp::Ordering::Less => Stretch::TailBegun,
        }
    }

    /// Somebody waits, there is a slot, and who wants to be alone stays alone: nobody joins it, and it joins nobody.
    pub(crate) fn door_is_open(&self) -> bool {
        let empty = self.running.is_empty() && self.lanes.is_empty();
        let alone_is_next = self.next_in_line().is_some_and(|w| w.chat.ask.alone);
        let alone_runs = self.running.iter().any(|r| r.chat.ask.alone);
        !self.waiting.is_empty() && self.slots.iter().any(Slot::is_free) && !alone_runs && (empty || !alone_is_next)
    }

    /// First come, first served, when it is the turn of those who wait. One that awaits a slot is passed over; one that wants to be alone is not, or it might wait for good.
    fn next_in_line(&self) -> Option<&Waiting<M::Memory>> {
        self.waiting.iter().find(|w| w.chat.ask.alone || !self.awaits_a_slot(&w.chat))
    }

    /// It goes on where a chat has just ended whose last chunk is not through: it waits for that slot.
    fn awaits_a_slot(&self, chat: &Chat) -> bool {
        self.leaving.iter().any(|gone| {
            let enough = gone.record.done.0.saturating_sub(self.model.reach().0).max(1);
            gone.record.shared(&chat.ask.question.prompt).0 >= enough
        })
    }

    /// Who comes in, and where it goes on: where its own rows reach furthest. Those in the store must be brought, that pays from a chunk more on.
    fn who_comes_in(&self) -> Option<Entry> {
        let Waiting { chat, offer, .. } = self.next_in_line()?;
        let free = || (0..).map(SlotNo).zip(&self.slots).filter(|(_, slot)| slot.is_free());
        let here = self.earlier_rows(&chat.ask, free());
        let pays_from = here.map_or(Pos::ZERO, |(_, start)| start.at().plus(self.model.sizes().chunk));
        let saved = offer.as_ref().filter(|offer| offer.at >= pays_from && !chat.ask.every_row);
        let (slot, start) = here.filter(|_| saved.is_none()).or_else(|| {
            // It takes a slot that keeps nothing, else the one given back longest ago.
            let given_back = |slot: &Slot<_>| if let Holds::Kept { since, .. } = slot.holds { since } else { 0 };
            let (slot, _) = free().min_by_key(|(_, slot)| given_back(slot))?;
            Some((slot, saved.map_or(Start::Empty, |offer| Start::Store { at: offer.at, entry: offer.entry, of: offer.of })))
        })?;
        Some(Entry { chat: chat.no, slot, start })
    }

    /// The slot in which the chat's own rows reach furthest.
    pub(crate) fn earlier_rows<'a>(&'a self, ask: &Ask, slots: impl Iterator<Item = (SlotNo, &'a Slot<M::Memory>)>) -> Option<(SlotNo, Start)> {
        if ask.every_row {
            return None;
        }
        let found = slots.filter_map(|(no, slot)| Some((no, self.model.pick_up(&slot.memory, slot.record(), &ask.question.prompt)?)));
        let copied = |start: &Start| matches!(start, Start::Slot { from_copy: true, .. });
        found.min_by_key(|(_, start)| (Reverse(start.at()), copied(start)))
    }
}

/// The one whose last order is oldest.
pub(crate) fn oldest<'a>(chats: impl Iterator<Item = &'a Running>) -> Option<ChatNo> {
    chats.min_by_key(|r| r.last).map(|r| r.chat.no)
}
