// SPDX-License-Identifier: Apache-2.0
//! Chunks on their way through the stages while they are cut into parts: one lane a stage. A part is about 30 ms of work on every stage at once.

use std::collections::BTreeMap;
use crate::chat::{Doing, Holds, Running};
use crate::copies::Copies;
use crate::order::{Chunk, Depth, Order, Overlap, Prompt, Start, Work};
use crate::{Command, Desk, Model, Reading, desk::Kind, policy::{Enter, Entry, Reader, Turn}};
use ::units::*;

mod short;
mod two_boards;
mod write;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(test, derive(Hash))]
pub(super) struct Place {
    pub(super) chunk: Prompt,
    /// How many parts it has on each stage.
    pub(super) parts: Vec<u8>,
    /// How many of them are ordered on the stage it is on.
    pub(super) done: u8,
    /// It may begin here only after so many parts more: its rows are still on their way between the boards.
    pub(super) wait: u8,
    /// True when this stage-1 handoff arrived over the two-board assist shuttle (tag 20).
    pub(super) assisted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parts {
    One,
    /// Every stage finishes the chunk it is at.
    All,
}

/// A long read with up to three chunks on the first stage, each in another third of its layers, while the last stage answers for all of them (see `Overlap`). A chunk
/// that is through there goes on in the lanes of the other stages like any other.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(test, derive(Hash))]
struct Shared {
    /// The youngest first.
    chunks: [Option<Prompt>; 3],
    /// So many places of `Overlap::TURN` are behind it.
    turn: usize,
}

impl Shared {
    fn is_empty(&self) -> bool {
        self.chunks.iter().all(Option::is_none)
    }

    /// The pieces from this place of the turn on, of the chunks that are there: place, age, piece.
    fn pieces(&self, from: usize) -> Vec<(usize, usize, u8)> {
        let all = Overlap::TURN.into_iter().enumerate().skip(from);
        all.filter(|(_, (age, _))| self.chunks[*age].is_some()).map(|(place, (age, piece))| (place, age, piece)).collect()
    }
}

/// A long reader under way (or waiting) gets a chunk once this many short questions or rows have jumped ahead of it.
const SHORT_JUMP_COUNT: u8 = 8;
const SHORT_JUMP_ROWS: u32 = 4092;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(test, derive(Hash))]
pub struct Lanes {
    stages: Vec<Vec<Place>>,
    shared: Option<Box<Shared>>,
    /// Final cuts travelling to Y and P, each in a different chat's slot.
    ending: Option<Box<[Option<Prompt>; 2]>>,
    writer: Option<Box<write::Writer>>,
    /// Per-chat word indices for staged writing; live with the chat across interruptions and are freed when it leaves.
    pub(crate) copies: BTreeMap<ChatNo, Copies>,
    /// Short questions let in ahead of a long prompt since a long prompt last got a chunk, and their rows.
    short_passed_count: u8,
    short_passed_rows: u32,
}

impl Lanes {
    pub fn new(stages: usize) -> Self {
        Lanes {
            stages: vec![vec![]; stages],
            shared: None,
            ending: None,
            writer: None,
            copies: BTreeMap::new(),
            short_passed_count: 0,
            short_passed_rows: 0,
        }
    }

    pub(crate) fn long_reader_due(&self, next_rows: Rows) -> bool {
        self.short_passed_count >= SHORT_JUMP_COUNT
            || self.short_passed_rows.saturating_add(next_rows.0) > SHORT_JUMP_ROWS
    }

    pub(crate) fn note_short_passed(&mut self, rows: Rows) {
        self.short_passed_count = self.short_passed_count.saturating_add(1);
        self.short_passed_rows = self.short_passed_rows.saturating_add(rows.0);
    }

    pub(crate) fn reset_short_passed(&mut self) {
        self.short_passed_count = 0;
        self.short_passed_rows = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.shared.is_none() && self.ending.is_none() && self.stages.iter().all(Vec::is_empty)
    }

    pub(crate) fn first_busy(&self) -> bool {
        self.shared.is_some() || !self.stages[0].is_empty()
    }

    /// A chunk may enter when the first stage has none, and there are fewer than stages.
    pub fn has_room(&self) -> bool {
        self.shared.is_none() && self.ending.is_none() && self.stages[0].is_empty() && self.stages.iter().map(Vec::len).sum::<usize>() < self.stages.len()
    }

    pub fn holds(&self, chat: ChatNo) -> bool {
        self.stages.iter().flatten().any(|place| place.chunk.chat == chat)
            || self.shared.iter().flat_map(|s| s.chunks.iter().flatten()).any(|p| p.chat == chat)
            || self.ending.iter().flat_map(|v| v.iter().flatten()).any(|p| p.chat == chat)
            || self.writer.as_ref().is_some_and(|w| w.holds(chat))
    }

    pub(crate) fn chunks(&self) -> impl Iterator<Item = &Prompt> {
        self.stages.iter().flatten().map(|place| &place.chunk)
    }

    pub(crate) fn reserved(&self, model: &impl Model) -> Option<ChatNo> {
        self.stages.iter().flatten().find(|p| model.reserves_stages(&p.parts)).map(|p| p.chunk.chat)
    }

    /// Whether every reserved chunk in the pipeline is still at `done == 0` and can accept its paired partner.
    pub(crate) fn reserved_ready(&self, model: &impl Model) -> bool {
        self.stages.iter().flatten().all(|p| !model.reserves_stages(&p.parts) || p.done == 0)
    }

    #[cfg(test)]
    pub(crate) fn chunks_mut(&mut self) -> impl Iterator<Item = &mut Prompt> {
        self.stages.iter_mut().flatten().map(|place| &mut place.chunk)
    }

    /// One part: what each stage does in it, and the chunk that leaves the last stage. `lag`: see `Model::lag`.
    pub fn advance(&mut self, enter: Option<(Prompt, Vec<u8>)>, parts: Parts, lag: &[u8]) -> (Vec<Option<Work>>, Option<Prompt>) {
        if let Some((chunk, parts)) = enter {
            assert_eq!(parts.len(), self.stages.len(), "a chunk cut for another number of stages");
            self.stages[0].push(Place { chunk, parts, done: 0, wait: 0, assisted: false });
        }
        let (work, through) = self.go_on(0, parts, false, |_| true);
        let out = self.hand_on(through, lag);
        (work, out)
    }

    /// There is one landing place between two boards: while a chunk waits there, the one behind it keeps its last part back. In a whole turn of a shared run the chunk
    /// that waits is taken in the same order (three banks of the rail take turns), unless another one is still before it.
    pub(super) fn taken(&self, next: usize, turns_over: bool) -> bool {
        self.stages.get(next).is_some_and(|lane| lane.iter().skip(usize::from(turns_over)).any(|place| place.done == 0))
    }

    /// One part of every stage from `from` on, and the chunks that are through one of them.
    pub(super) fn go_on(&mut self, from: usize, parts: Parts, turns_over: bool, is_due: impl Fn(&Place) -> bool) -> (Vec<Option<Work>>, Vec<(usize, Place)>) {
        let taken: Vec<bool> = (1..=self.stages.len()).map(|next| self.taken(next, turns_over)).collect();
        let mut through = vec![];
        let mut work = vec![];
        for (stage, lane) in self.stages.iter_mut().enumerate().skip(from) {
            work.push(lane.first_mut().and_then(|place| {
                let of = place.parts[stage];
                let may_begin = parts == Parts::All || (place.done > 0 || place.wait == 0) && is_due(place);
                let wanted = if parts == Parts::All { of } else { place.done + 1 };
                let (first, end) = (place.done, wanted.min(of - u8::from(taken[stage])));
                (may_begin && end > first).then(|| {
                    place.done = end;
                    Work { chunk: place.chunk.clone(), first, end, of, assisted: place.assisted }
                })
            }));
            lane.iter_mut().for_each(|place| place.wait = place.wait.saturating_sub(1));
            if lane.first().is_some_and(|place| place.done == place.parts[stage]) {
                through.push((stage, lane.remove(0)));
            }
        }
        (work, through)
    }

    /// The chunks that are through a stage go to the next one. Gives the one that leaves the last stage.
    pub(super) fn hand_on(&mut self, through: Vec<(usize, Place)>, lag: &[u8]) -> Option<Prompt> {
        let mut out = None;
        for (stage, place) in through {
            match self.stages.get_mut(stage + 1) {
                Some(next) => next.push(Place { done: 0, wait: lag[stage] - 1, ..place }),
                None => out = Some(place.chunk),
            }
        }
        out
    }

    /// One part of a shared run: the next piece of the first stage's turn, or all that is left of it, and what the other stages have to do beside it.
    fn share(&mut self, enter: Option<Prompt>, parts: Parts, lag: &[u8]) -> (Vec<Option<Work>>, Option<Prompt>) {
        let mut shared = self.shared.take().unwrap_or_default();
        if let Some(chunk) = enter {
            assert!(shared.turn == 0 && shared.chunks[0].is_none(), "a chunk enters in the middle of a turn");
            shared.chunks[0] = Some(chunk);
        }
        let whole = parts == Parts::All;
        let (all, left) = (shared.pieces(0).len(), shared.pieces(shared.turn));
        let mut now = if whole { left.len() } else { left.len().min(1) };
        // The last piece hands the chunk on.
        if now == left.len() && left.last().is_some_and(|&(.., piece)| piece + 1 == Overlap::PIECES) && self.taken(1, whole) {
            now -= 1;
        }
        let mut work: Vec<_> = shared.chunks.iter().zip(Overlap::PARTS).enumerate().map(|(age, (chunk, (_, last, of)))| {
            let own = |pieces: &[(usize, usize, u8)]| pieces.iter().filter(|(_, a, _)| *a == age).count() as u8;
            let (first, count) = (last - own(&left), own(&left[..now]));
            chunk.clone().map(|chunk| Work { chunk, first, end: first + count, of, assisted: false })
        }).collect();
        // The second stage has half as many layers of a shared chunk to do as the first. It takes them evenly over the turn: a round goes through all stages, and
        // waits for the slowest.
        let after = all - left.len() + now;
        let is_due = |place: &Place| now == 0 || usize::from(place.done) * all < 7 * after;
        let (others, mut through) = self.go_on(1, parts, whole, is_due);
        work.extend(others);
        shared.turn = left.get(now).map_or(0, |&(place, ..)| place);
        if now == left.len() {
            let [youngest, older, oldest] = std::mem::take(&mut shared.chunks);
            through.extend(oldest.map(|chunk| (0, Place { chunk, parts: vec![Overlap::PIECES, 7, 1], done: Overlap::PIECES, wait: 0, assisted: false })));
            shared.chunks = [None, youngest, older];
        }
        let out = self.hand_on(through, lag);
        // A run that nobody interrupts goes on until its last chunk has left the last stage: then all stages are free for the next one.
        if !shared.is_empty() || whole && !self.stages.iter().all(Vec::is_empty) {
            self.shared = Some(shared);
        }
        (work, out)
    }
}

impl<M: Model> Desk<M> {
    // A waiting short question may pass a long one, up to the fairness bound.
    // Never pass an exclusive request, a pending restore or a slot still being released.
    fn staged_entry(&self) -> Option<Entry> {
        if !self.door_is_open() || !self.leaving.is_empty() { return None; }
        let first = self.waiting.first()?;
        if first.chat.ask.alone || first.offer.is_some() {
            return None;
        }
        let width = self.model.sizes().chunk;
        let short = self.waiting.iter().take_while(|w| !w.chat.ask.alone && w.offer.is_none())
            .find(|w| self.to_read(w) < width);
        let next = match short {
            Some(w) if !self.lanes.long_reader_due(self.to_read(w)) => w,
            _ => first,
        };
        let free = || (0..).map(SlotNo).zip(&self.slots).filter(|(_, slot)| slot.is_free());
        let (slot, start) = self.earlier_rows(&next.chat.ask, Some((&next.verified, &next.lazy_prefix)), free()).or_else(|| {
            let (slot, _) = free().min_by_key(|(_, s)| match s.holds {
                Holds::Kept { since, .. } => since,
                _ => 0,
            })?;
            Some((slot, Start::Empty))
        })?;
        Some(Entry { chat: next.chat.no, slot, start })
    }

    // Only the last small cut waits for peers. Bound the group by the
    // first arrival and the first length, so new arrivals cannot extend
    // it by a second each. Short questions can interrupt a long run up to
    // the fairness bound (8 questions or 4,092 rows).
    fn next_read(&self) -> Option<Reader> {
        let width = self.model.sizes().chunk;
        let readers = || self.running.iter().filter(|r| r.reads());
        let Some(first) = readers().next() else { return self.staged_entry().map(Reader::New) };
        let here = |r: &Running| Some(Reader::Here(r.chat.no));
        if let Some(short) = readers().find(|r| r.whole() < width) {
            return here(short);
        }
        if self.lanes.long_reader_due(Rows(1)) {
            return here(first);
        }
        let may_join = self.at_ending(first) && !self.running.iter().any(Running::writes);
        // A full prefix can have many ticks. Look for a reusable slot
        // only when a waiting chat could actually enter on this tick.
        if !may_join && !self.waiting.iter().any(|w| self.to_read(w) < width) {
            return here(first);
        }
        let new = self.staged_entry();
        let waiter = new.as_ref().map(|entry| {
            let w = self.waiting.iter().find(|w| w.chat.no == entry.chat).unwrap();
            (&w.chat, Pos::of(w.chat.ask.question.prompt.len()).since(entry.start.at()))
        });
        if waiter.is_some_and(|(_, rows)| rows < width && !self.lanes.long_reader_due(rows)) {
            return new.map(Reader::New);
        }
        if !may_join { return here(first); }
        if let Some(active) = readers().find(|r| !self.at_ending(r)) {
            return here(active);
        }
        let size = first.whole().0;
        if let Some((chat, rows)) = waiter
            && chat.came.0.abs_diff(first.chat.came.0) <= 1_000_000
            // Every-row scoring uses a 1024-row final cut, too long to join.
            && !chat.ask.every_row && chat.ask.question.most.0 >= 64 && rows.0 >= 2 * width.0
            && size.abs_diff(rows.0) <= (size / 8).min(width.0)
        {
            return new.map(Reader::New);
        }
        here(first)
    }

    fn at_ending(&self, r: &Running) -> bool {
        r.reads() && r.whole().0 >= 2 * self.model.sizes().chunk.0 && r.chat.ask.question.most.0 >= 64
            && r.left().0 <= 576 && self.model.next_chunk(&r.reading()).rows == r.left()
    }

    // A final Read waits on all boards for a receipt. Instead put a
    // different final cut on each board in a Part. Adjacent chunk numbers
    // use different stage banks. Only P returns a word. A departure still
    // owns its slot until its cut has left P.
    fn end_together(&mut self, now: Time) -> Option<Command> {
        match self.choose(now) {
            Turn::Wait => return None,
            Turn::Round(_) | Turn::Rounds(_) => return self.next_command(now),
            _ => {}
        }
        // No second terminal tick ahead of a word that may start writing.
        if self.flight.iter().any(|f| f.is_part() && !f.answers.is_empty()) {
            return None;
        }
        let piece = PieceNo(self.given.pieces + 1);
        let enter = self.running.iter().find(|r| self.at_ending(r)).map(|r| Reader::Here(r.chat.no));
        if let Some(see) = enter.as_ref().and_then(|reader| self.see_first(reader)) {
            return Some(Command::Pass(self.send(see)));
        }
        let next = enter.map(|reader| self.read_rows(reader, piece, Rows(576)).0);
        let [y, p] = *self.lanes.ending.take().unwrap_or_default();
        let out = p.as_ref().map(|p| p.no);
        if next.is_some() || y.is_some() {
            self.lanes.ending = Some(Box::new([next.clone(), y.clone()]));
        }
        let work = [next, y, p].into_iter().map(|p| p.map(|chunk| Work { chunk, first: 0, end: 1, of: 1, assisted: false })).collect();
        self.pass_part(piece, work, out)
    }

    fn ordinary_part(&mut self, enter: Option<Reader>, parts: Parts) -> Option<Command> {
        if let Some(see) = enter.as_ref().and_then(|reader| self.see_first(reader)) {
            return Some(Command::Pass(self.send(see)));
        }
        let piece = PieceNo(self.given.pieces + 1);
        let next = enter.map(|reader| self.read_rows(reader, piece, self.model.sizes().chunk));
        let (work, out) = self.lanes.advance(next, parts, self.model.lag());
        self.pass_part(piece, work, out.map(|p| p.no))
    }

    fn shared_part(&mut self, enter: Option<Reader>, parts: Parts) -> Option<Command> {
        if let Some(see) = enter.as_ref().and_then(|reader| self.see_first(reader)) {
            return Some(Command::Pass(self.send(see)));
        }
        let piece = PieceNo(self.given.pieces + 1);
        let next = enter.map(|reader| self.read_rows(reader, piece, self.model.sizes().chunk).0);
        let (work, out) = self.lanes.share(next, parts, self.model.lag());
        self.pass_part(piece, work, out.map(|p| p.no))
    }

    pub(super) fn pass_part(&mut self, piece: PieceNo, work: Vec<Option<Work>>, out: Option<ChunkNo>) -> Option<Command> {
        let first = work.iter().position(|w| w.as_ref().is_some_and(|w| w.first < w.end)).filter(|_| out.is_none());
        // The first stage of a shared run has three places.
        let more = work.len() - self.stages();
        let told_by = StageNo(first.unwrap_or(work.len() - 1).saturating_sub(more) as u8);
        self.rounds_are_owed();
        Some(Command::Pass(self.send(Order::Part { piece, work, out, told_by })))
    }

    // A writer gets its ordinary round between parts. A whole shared
    // turn (284 ms on X) would keep it waiting too long: while somebody
    // writes, a shared run goes on piece by piece. When the last writer
    // leaves, finish what is in the ordinary lanes without starting another
    // chunk there. The remaining full passes can use the five ages again.
    fn interrupted(&mut self, now: Time) -> Option<Command> {
        let Turn::Part { enter, parts } = self.choose(now) else { return self.next_command(now) };
        if !self.running.iter().any(Running::writes) {
            if self.flight.iter().any(|f| !f.answers.is_empty()) { return None; }
            if !self.running.iter().any(|r| r.doing == Doing::FirstWord) {
                let width = self.model.sizes().chunk;
                let enter = self.lanes.has_room().then(|| self.next_read()).flatten()
                    .filter(|r| self.rows_of(r) < width);
                return self.ordinary_part(enter, Parts::All);
            }
        }
        let reader = self.next_read();
        let shares = reader.as_ref().is_some_and(|r| self.may_open() && self.may_share(r));
        if shares || self.lanes.shared.is_some() {
            return self.shared_part(reader.filter(|_| shares), parts);
        }
        if let Enter::One(old) = enter && let Some(reader) = reader && reader != old {
            return self.ordinary_part(Some(reader), parts);
        }
        self.next_command(now)
    }

    /// Its next chunk can enter the run that is on the boards, or begin one.
    fn may_share(&self, reader: &Reader) -> bool {
        // Do not start a multi-chunk shared run when a waiting short question could enter right
        // after this chunk: a fairness turn takes one chunk. If no slot will be free for it, or
        // an exclusive/offered waiter blocks the door, keep sharing.
        let free_after = self.slots.iter().filter(|s| s.is_free()).count()
            .saturating_sub(usize::from(matches!(reader, Reader::New(_))));
        let short_can_enter = self.door_is_open()
            && self.leaving.is_empty()
            && free_after > 0
            && self.waiting.iter().take_while(|w| !w.chat.ask.alone && w.offer.is_none())
                .any(|w| self.to_read(w) < self.model.sizes().chunk);
        if self.lanes.shared.is_none() && short_can_enter {
            return false;
        }
        match reader {
            Reader::Here(chat) => self.running.iter().find(|r| r.chat.no == *chat).is_some_and(|r| self.can_overlap(*chat, r.reading())),
            // While the last stage still has the end of another chat's prompt, the first chunk goes over the first stage without its help.
            Reader::New(entry) => {
                let free = self.lanes.shared.is_none() && self.flight.iter().all(|f| matches!(f.kind, Kind::Round | Kind::Guess) || f.is_part() && f.answers.is_empty());
                let waiting = self.waiting.iter().find(|w| w.chat.no == entry.chat).filter(|_| free);
                waiting.is_some_and(|w| self.can_overlap(entry.chat, Reading::new(&w.chat.ask, entry.start, entry.start.at())))
            }
        }
    }

    /// A run can begin beside ordinary parts once the first stage is free. The last stage must have no layers of its own to do meanwhile: what it knows of the rows
    /// that it answers for lies where those would put their streams.
    fn may_open(&self) -> bool {
        self.lanes.shared.is_some() || self.model.lends() && {
            let [first, behind @ ..] = &self.lanes.stages[..] else { unreachable!("a desk without stages") };
            first.is_empty() && behind.iter().flatten().all(|place| place.parts == [16, 7, 1])
        }
    }

    /// Short-question bypass on one or two stages (four- and eight-card DeepSeek):
    /// lets a short question (`< 4,092` rows) enter between pieces of a long read and start writing,
    /// bounded by `SHORT_JUMP_COUNT`/`SHORT_JUMP_ROWS` so no long read starves and no writer waits longer.
    fn next_short_stages(&mut self, now: Time) -> Option<Command> {
        if self.stages() == 2 && let Some(command) = self.next_two_boards(now) {
            return command;
        }
        self.settle(now);
        if self.lanes.stages.iter().all(Vec::is_empty) {
            if let Some(guess) = self.prepare_writer() {
                return Some(Command::Pass(self.send(guess)));
            }
        } else {
            self.lanes.writer = None;
        }
        let width = self.model.sizes().chunk;
        let has_short = self.running.iter().any(|r| r.reads() && r.whole() < width)
            || self.waiting.iter().any(|w| self.to_read(w) < width);
        let writes = self.running.iter().any(Running::writes);
        // When the desk is completely idle or a single chat is alone with nothing in flight,
        // defer to `next_command` so FIFO admission lets a grouped prompt start its sweep (pairing
        // a short waiter with its hand-off) and a lone chat obeys `company_us` cutting.
        if self.lanes.is_empty() && !writes && self.flight.is_empty() && (self.running.is_empty() || self.open() == 1) {
            return self.next_command(now);
        }
        if self.lanes.is_empty() {
            // Without active writers, read short questions (< 2,048 rows) directly so they do not
            // wait behind extra long chunks or long waiters. While anybody writes, keep Parts::One
            // below so active writers continue to interleave every ~30-50 ms.
            if !writes
                && has_short
                && let Some(turn) = self.read_short()
            {
                if self.stages() == 1 && self.in_line() >= self.stages() {
                    return None;
                }
                return self.carry_out(turn, now).map(Command::Pass);
            }
            if !writes && has_short {
                if self.in_line() >= self.stages() {
                    return None;
                }
                // Do not start a full long chunk behind a finishing short question before its first word.
                if self.flight.iter().any(|f| !f.answers.is_empty()) {
                    return None;
                }
                if let Some(reader) = self.next_read() {
                    if self.open() == 1 && !self.cutting(now) {
                        return self.next_command(now);
                    }
                    return self.carry_out(Turn::Whole(reader), now).map(Command::Pass);
                }
            }
            // Hold off launching a full long chunk until a finishing short question gets its first word.
            if !writes
                && self.running.iter().any(|r| r.doing == Doing::FirstWord)
                && self.flight.iter().any(|f| !f.answers.is_empty())
            {
                return None;
            }
        }
        if has_short && self.lanes.has_room() {
            let turn = self.choose(now);
            if let Turn::Part { enter, parts } = turn {
                if self.lanes.reserved(&self.model).is_some() {
                    // Drain the reserved paired group with Enter::Nobody so board P restores its loan
                    // before the short question enters, without chaining another paired group ahead of it.
                    return self.carry_out(Turn::Part { enter: Enter::Nobody, parts }, now).map(Command::Pass);
                }
                if let Some(reader) = self.next_read()
                    && !matches!(&enter, Enter::One(old) if *old == reader)
                {
                    return self.carry_out(Turn::Part { enter: Enter::One(reader), parts }, now).map(Command::Pass);
                }
                return self.carry_out(Turn::Part { enter, parts }, now).map(Command::Pass);
            }
            return self.carry_out(turn, now).map(Command::Pass);
        }
        self.next_command(now)
    }

    /// A staged reader can put three chunks on its first board. Drain
    /// all four ages on leaving or a change in the geometry.
    /// A lone writer can put a copy on each board. As in the engine,
    /// call until None after every event. Writing receipts arrive FIFO.
    pub fn next_pipeline(&mut self, now: Time) -> Option<Command> {
        if self.books.is_some() || !(1..=3).contains(&self.stages()) {
            return self.next_command(now);
        }
        match self.follow() {
            write::Action::Wait => return None,
            write::Action::Send(order) => return Some(Command::Pass(self.send(order))),
            write::Action::Ordinary => {}
        }
        if self.stages() <= 2 || self.model.sizes().chunk != Rows(4092) {
            if self.model.sizes().chunk == Rows(4092) {
                return self.next_short_stages(now);
            }
            if self.lanes.stages.iter().all(Vec::is_empty) {
                self.settle(now);
                if let Some(guess) = self.prepare_writer() {
                    return Some(Command::Pass(self.send(guess)));
                }
            } else {
                self.lanes.writer = None;
            }
            return self.next_command(now);
        }
        // A new, unrelated prompt owes no time to the previous group.
        // Preserve the grace period for an interrupted read already in parts.
        if self.running.is_empty() && self.lanes.is_empty() {
            self.company = None;
        }
        self.settle(now);
        if self.lanes.ending.is_some() {
            self.lanes.writer = None;
            return self.end_together(now);
        }
        let writes = self.running.iter().any(Running::writes);
        // A run that has left the first stage holds nobody up there.
        if self.lanes.shared.as_ref().is_some_and(|shared| shared.is_empty())
            && (writes || self.next_read().is_some_and(|r| self.rows_of(&r) < self.model.sizes().chunk))
        {
            self.lanes.shared = None;
        }
        if self.lanes.shared.is_none() && !self.lanes.stages.iter().all(Vec::is_empty) {
            self.lanes.writer = None;
            return self.interrupted(now);
        }
        if let Some(guess) = self.prepare_writer() {
            return Some(Command::Pass(self.send(guess)));
        }
        if self.lanes.shared.is_none() && let Some(turn) = self.read_short() {
            return self.carry_out(turn, now).map(Command::Pass);
        }
        if writes {
            if self.lanes.shared.is_none() && self.waiting.is_empty() && !self.running.iter().any(Running::reads) {
                return self.next_command(now);
            }
            return self.interrupted(now);
        }
        if self.in_line() >= self.stages() {
            return None;
        }
        // A following full pass could strand a new writer for hundreds
        // of milliseconds behind its first receipt.
        if self.flight.iter().any(|f| !f.answers.is_empty()) {
            return None;
        }
        let reader = self.next_read();
        let here = match &reader {
            Some(Reader::Here(chat)) => self.running.iter().find(|r| r.chat.no == *chat),
            _ => None,
        };
        let shares = reader.as_ref().is_some_and(|r| self.may_share(r));
        if !shares && self.lanes.shared.is_none() {
            if here.is_some_and(|r| self.at_ending(r)) && self.running.iter().filter(|r| self.at_ending(r)).count() > 1 {
                return self.end_together(now);
            }
            let Some(reader) = reader else { return self.next_command(now) };
            // Outside a matched group let the first question finish
            // now. Its last cut goes to Y beside the new reader on X.
            if here.is_some_and(|r| r.whole().0 >= 4092 && r.left() == self.model.next_chunk(&r.reading()).rows)
                && self.staged_entry().is_some()
            {
                return self.ordinary_part(Some(reader), Parts::All);
            }
            if self.open() == 1 && !self.cutting(now) {
                return self.next_command(now);
            }
            if let Some(see) = self.see_first(&reader) {
                return Some(Command::Pass(self.send(see)));
            }
            let piece = PieceNo(self.given.pieces + 1);
            let (chunk, _) = self.read_rows(reader, piece, Rows(4092));
            return Some(Command::Pass(self.send(Order::Read { piece, chunks: vec![Chunk::Read(chunk)] })));
        }
        self.shared_part(reader.filter(|_| shares), Parts::All)
    }

    fn can_overlap(&self, chat: ChatNo, mut r: Reading) -> bool {
        let required = if let Some(shared) = &self.lanes.shared {
            // Behind a whole turn the youngest chunk has become the middle one.
            let Some(p) = &shared.chunks[1] else { return false };
            if shared.turn != 0 || p.from.plus(p.rows) != r.at || chat != p.chat { return false; }
            1
        } else if self.open() == 1 || self.running.iter().any(Running::writes) {
            // The first and the last turn of a run have too few chunks to hide what the last stage takes for its answers: about 70 ms, and each chunk saves 80.
            2
        } else {
            // Beside other prompts also the boards behind stand idle at the end of a run.
            5
        };
        (0..required).all(|_| {
            if r.at >= r.end || !r.at.0.is_multiple_of(4) { return false; }
            let cut = self.model.next_chunk(&r);
            r.at = r.at.plus(cut.rows);
            cut.rows == Rows(4092) && cut.parts == [14, 7, 1] && matches!(cut.depth, Depth::First { layers: 21 })
                && !(r.at.0 / 2).is_power_of_two()
        })
    }
}
