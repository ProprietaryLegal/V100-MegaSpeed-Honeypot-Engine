// SPDX-License-Identifier: Apache-2.0
//! The desk: one thread owns it, tells it what happened, and asks it what goes next.

use crate::batching::Window;
use crate::chat::*;
use crate::copies::Text;
use crate::lanes::{Lanes, Parts};
use crate::model::Model;
use crate::order::*;
use crate::pages::{Books, Need};
use crate::phrases::Phrases;
use crate::policy::{Enter, Entry, Reader, Stretch, Turn};
use ::units::*;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub slots: u8,
    /// The most words of a chat, prompt and answer.
    pub longest: Pos,
    /// So long after there was another chat, one that is alone still reads in parts.
    pub company_us: u64,
}

/// Common rows held beyond a new prompt. The staged desk uses only
/// the original settings. Existing family plans use the default hold.
#[derive(Clone, Copy, Debug)]
pub struct BatchSettings {
    pub settings: Settings,
    pub ahead: Rows,
}

impl Settings {
    pub const DEFAULT_AHEAD: Rows = Rows(1024);

    pub const fn with_ahead(self, ahead: Rows) -> BatchSettings {
        BatchSettings { settings: self, ahead }
    }
}

impl From<Settings> for BatchSettings {
    fn from(settings: Settings) -> Self {
        settings.with_ahead(Settings::DEFAULT_AHEAD)
    }
}

/// An order that is not done yet.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Flight {
    pub(crate) piece: PieceNo,
    pub(crate) kind: Kind,
    pub(crate) answers: Vec<ChatNo>,
    /// One of its chats has gone. The cards still write to pages that nobody holds any more: the next pass comes behind this one, but a copy would not.
    pub(crate) deserted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Kind {
    Round,
    Guess,
    Chunk,
    Part,
    /// The last board has the order. Its rows still await a receipt.
    Landing { chat: ChatNo, rows: Rows },
}

impl Flight {
    pub(crate) fn is_part(&self) -> bool {
        matches!(self.kind, Kind::Part | Kind::Landing { .. })
    }

    /// No chat waits for what comes of it: a guess of the last stage, or a round that stood on words which came otherwise. Chat numbers start at one.
    pub(crate) fn is_void(&self) -> bool {
        self.kind == Kind::Guess || self.answers == [ChatNo(0)]
    }
}

/// The words a piece gave: the drafts that were kept and one more; and how many drafts there are for the next round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Said<D = Drafts> {
    pub words: Vec<Word>,
    pub logs: Option<Vec<Logs>>,
    pub drafts: D,
}

/// What a chat has got: the words that count, and how it ended if it did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Got {
    pub chat: ChatNo,
    pub words: Vec<Word>,
    pub logs: Option<Vec<Logs>>,
    pub finish: Option<Finish>,
}

#[derive(Clone, Debug)]
pub struct Desk<M: Model> {
    pub(crate) books: Option<Books>,
    pub(crate) model: M,
    pub(crate) settings: Settings,
    /// Both in the order they came.
    pub(crate) waiting: Vec<Waiting<M::Memory>>,
    pub(crate) running: Vec<Running>,
    pub(crate) leaving: Vec<Leaving>,
    pub(crate) slots: Vec<Slot<M::Memory>>,
    pub(crate) lanes: Lanes,
    pub(crate) flight: Vec<Flight>,
    /// While chunks are cut: the writers that are owed a round, the first one first, and those that had theirs since the last part.
    pub(crate) owed: Vec<ChatNo>,
    pub(crate) had: Vec<ChatNo>,
    /// When there was more than one chat.
    pub(crate) company: Option<Time>,
    /// Whose turn to read it was last: a chat's that was here already, or that of those who wait.
    pub(crate) reader_was_last: bool,
    /// Remaining write-time credit (us) granted to writers between passes of a long prompt.
    pub(crate) writer_credit: u64,
    pub(crate) tower: Option<crate::picture_cut::Tower>,
    pub(crate) gallery: crate::gallery::Gallery,
    pub(crate) chunks_in_a_row: u8,
    /// See `Desk::crowd`.
    pub(crate) crowd: Vec<ChatNo>,
    /// When it was last asked whether pages could be copied beside the pass under way: the last piece, and who was first in line.
    pub(crate) copied_beside: (u64, Option<ChatNo>),
    /// For whom pages were fetched from the host last.
    pub(crate) fetched: Option<ChatNo>,
    pub(crate) vain: Vain,
    pub(crate) given: Given,
    pub(crate) cache_clock: crate::prefix::CacheClock,
    pub(crate) waypoints: crate::waypoints::Waypoints,
    phrases: Phrases,
}

/// Who was first in line when nothing could be done for it. A long text can take milliseconds
/// to look up. A writer can help only by completing a page of that same text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Vain {
    /// It could not come in.
    pub(crate) enter: Option<ChatNo>,
    /// Nothing of its text comes sooner from the host (false), or that would and finds no room (true).
    pub(crate) fetch: Option<(ChatNo, bool)>,
}

/// What a question would meet at this desk. Asked before it is given to one of several.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look {
    /// So many words of the prompt are there, on the cards or in the computer's memory, or will be once the chats before it are read.
    pub known: Pos,
    /// Words of other prompts that are still to be read.
    pub to_read: u64,
    /// Chats that wait, read or write.
    pub open: usize,
}

/// The last numbers given out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Given {
    pub(crate) chats: u64,
    pub(crate) pieces: u64,
    pub(crate) chunks: u64,
    pub(crate) releases: u64,
}

impl<M: Model> Desk<M> {
    pub fn new(model: M, settings: impl Into<BatchSettings>) -> Self {
        let BatchSettings { settings, ahead } = settings.into();
        assert!(settings.slots > 0, "a desk without slots");
        let slot = Slot { memory: model.unused(), holds: Holds::Free, copied: None, cache: Default::default() };
        let books = model.batching().map(|plan| {
            assert!(model.lag().is_empty(), "batches require a single stage");
            assert!(plan.common > 0 || plan.window != Window::None || model.needs_slot(), "no pages or slot state");
            plan.validate(settings.slots);
            Books::new(plan, ahead)
        });
        let waypoints = crate::waypoints::Waypoints::new(model.waypoints());
        Desk {
            books,
            lanes: Lanes::new(model.lag().len() + 1),
            slots: vec![slot; settings.slots.into()],
            model,
            settings,
            waiting: vec![],
            running: vec![],
            leaving: vec![],
            flight: vec![],
            owed: vec![],
            had: vec![],
            company: None,
            reader_was_last: false,
            writer_credit: 0,
            tower: None,
            gallery: Default::default(),
            chunks_in_a_row: 0,
            crowd: vec![],
            copied_beside: (0, None),
            fetched: None,
            vain: Vain::default(),
            given: Given::default(),
            cache_clock: Default::default(),
            waypoints,
            phrases: Phrases::default(),
        }
    }

    pub fn with_phrases(self, phrases: Phrases) -> Self {
        Self { phrases, ..self }
    }

    // -- what happened ------------------------------------------------------------------

    pub fn arrive(&mut self, ask: Ask, now: Time) -> Result<ChatNo, Refusal> {
        self.arrive_verified(ask, now, crate::prefix::Verified::default())
    }

    pub fn arrive_verified(&mut self, ask: Ask, now: Time, verified: crate::prefix::Verified) -> Result<ChatNo, Refusal> {
        if ask.question.prompt.is_empty() {
            return Err(Refusal::NoPrompt);
        }
        if ask.question.most.0 == 0 {
            return Err(Refusal::NoAnswerWanted);
        }
        if ask.question.prompt.len() >= self.settings.longest.0 as usize {
            return Err(Refusal::TooLong { longest: self.settings.longest });
        }
        if self.books.is_some() {
            Need::of(&ask, self)?;
        }
        self.given.chats += 1;
        let no = ChatNo(self.given.chats);
        let waiting = self.waits_with(Chat { no, came: now, ask, history: None, luck: Default::default() }, verified);
        self.waiting.push(waiting);
        Ok(no)
    }

    pub fn slot_version(&self) -> u64 {
        self.cache_clock.0
    }

    pub fn has_books(&self) -> bool {
        self.books.is_some()
    }

    pub fn snapshot(&self, prev: Option<&crate::prefix::Snapshot<M>>) -> crate::prefix::Snapshot<M>
    where
        M: Clone,
    {
        crate::prefix::Snapshot::capture(self.model.clone(), self.cache_clock.0, &self.slots, prev)
    }

    fn waits(&self, chat: Chat) -> Waiting<M::Memory> {
        self.waits_with(chat, crate::prefix::Verified::default())
    }

    fn waits_with(&self, chat: Chat, verified: crate::prefix::Verified) -> Waiting<M::Memory> {
        let waiting = Waiting { chat, offer: None, to_read: ToRead::default(), verified, lazy_prefix: Default::default() };
        if self.books.is_none() {
            self.to_read(&waiting); // the lanes go by what was here at its arrival
        }
        waiting
    }

    pub(crate) fn to_read(&self, waiting: &Waiting<M::Memory>) -> Rows {
        *waiting.to_read.0.get_or_init(|| self.missing_for(&waiting.chat.ask, Some((&waiting.verified, &waiting.lazy_prefix))))
    }

    /// So much of its prompt would have to be read if it came in now.
    fn missing(&self, ask: &Ask) -> Rows {
        self.missing_for(ask, None)
    }

    fn missing_for(&self, ask: &Ask, cached: Option<(&crate::prefix::Verified, &crate::prefix::LazyPrefix)>) -> Rows {
        let prompt = &ask.question.prompt;
        let there = match &self.books {
            _ if ask.every_row => Pos::ZERO,
            Some(books) => Need::of(ask, self).map_or(Pos::ZERO, |need| books.reach(prompt, need.initial(Pos::of(prompt.len()), books.ahead))),
            None => {
                let slots = self.slots.iter().enumerate().map(|(k, slot)| (SlotNo(k as u8), slot));
                self.earlier_rows(ask, cached, slots).map_or(Pos::ZERO, |(_, start)| start.at())
            }
        };
        Pos::of(prompt.len()).since(there)
    }

    /// Changes nothing. A question that would be refused finds nothing here.
    pub fn look(&self, question: &Question) -> Look {
        let chats = || self.waiting.iter().map(|w| &w.chat).chain(self.running.iter().map(|r| &r.chat));
        let left = |r: &Running| {
            let pending = if self.stages() == 2 && self.books.is_none() {
                let here = self.lanes.chunks().filter(|p| p.chat == r.chat.no).map(|p| p.rows);
                let landing = self.flight.iter().filter_map(|f| match f.kind {
                    Kind::Landing { chat, rows } if chat == r.chat.no => Some(rows),
                    _ => None,
                });
                here.chain(landing).map(|n| u64::from(n.0)).sum::<u64>()
            } else { 0 };
            pending + if r.reads() { u64::from(r.left().0) } else { 0 }
        };
        let known = if question.prompt.is_empty() || question.prompt.len() >= self.settings.longest.0 as usize {
            Pos::ZERO
        } else {
            let all = question.prompt.len();
            let there = all - self.missing(&Ask { question: question.clone(), alone: false, every_row: false }).0 as usize;
            // what another chat reads first need not be read twice
            let coming = chats().map(|chat| shared(&chat.ask.question.prompt, &question.prompt).min(all - 1) / PAGE as usize * PAGE as usize);
            Pos::of(coming.chain([there]).max().unwrap_or(0))
        };
        Look { known, to_read: self.waiting.iter().map(|w| u64::from(self.to_read(w).0)).chain(self.running.iter().map(left)).sum(), open: chats().count() }
    }

    /// What the store can give a chat that waits. It may change as long as the chat waits.
    pub fn offer(&mut self, chat: ChatNo, offer: Option<Offer<M::Memory>>) {
        let waiting = self.waiting.iter_mut().find(|w| w.chat.no == chat).expect("an offer for a chat that does not wait");
        let end = Pos::of(waiting.chat.ask.question.prompt.len());
        assert!(offer.as_ref().is_none_or(|offer| Pos::ZERO < offer.at && offer.at < end), "{chat:?} is offered {offer:?}, and its prompt ends at {end:?}");
        waiting.offer = offer;
        self.vain = Vain::default();
        self.copied_beside = (0, None);
    }

    /// The client went. False: the chat had ended already.
    pub fn leave(&mut self, chat: ChatNo) -> bool {
        self.gallery.leave(chat);
        if let Some(at) = self.waiting.iter().position(|w| w.chat.no == chat) {
            self.waiting.remove(at);
            if let Some(books) = &mut self.books {
                books.copies.remove(&chat);
            }
            return true;
        }
        let at = self.running.iter().position(|r| r.chat.no == chat);
        at.map(|at| self.end(at)).is_some()
    }

    /// The replies still due for this piece, in row order.
    pub fn expected(&self, piece: PieceNo) -> &[ChatNo] {
        &self.flight.iter().find(|f| f.piece == piece).unwrap_or_else(|| panic!("{piece:?} is not under way")).answers
    }

    /// One result for each chat named by Order::answers, in that order.
    pub fn done(&mut self, piece: PieceNo, said: Vec<Said<M::Proposal>>) -> Vec<Got> {
        let at = self.flight.iter().position(|f| f.piece == piece).unwrap_or_else(|| panic!("{piece:?} is done and was not under way"));
        let expected = &self.flight[at].answers;
        assert_eq!(expected.len(), said.len(), "{piece:?} expected {expected:?} in order");
        let flight = self.flight.remove(at);
        if flight.kind != Kind::Round {
            self.vain = Vain::default();
        }
        if flight.kind == Kind::Guess {
            for s in said {
                assert!(s.words.is_empty(), "a guess is no word of a chat");
                self.guessed(piece, s.drafts.into());
            }
            return vec![];
        }
        let got = flight.answers.into_iter().zip(said).filter_map(|(chat, s)| self.receive(chat, s)).collect();
        if let Some(books) = &mut self.books {
            for r in self.running.iter().filter(|r| r.last == piece) {
                books.accept(r, false);
            }
            if flight.kind != Kind::Round {
                for w in &mut self.waiting {
                    w.to_read = ToRead::default();
                }
            }
        }
        if self.waypoints.is_enabled() {
            let running = &self.running;
            self.waypoints.commit(piece, |chat| running.iter().any(|r| r.chat.no == chat && r.last == piece));
        }
        got
    }

    fn receive(&mut self, chat: ChatNo, said: Said<M::Proposal>) -> Option<Got> {
        let rows = said.words.len();
        // An answer for a chat that has gone is nobody's.
        let at = self.running.iter().position(|r| r.chat.no == chat)?;
        let r = &mut self.running[at];
        let asked = match &r.doing {
            Doing::Writing { next: Next::UnderWay { rows }, .. } => rows.0,
            Doing::FirstWord => 1,
            other => panic!("{chat:?} got words while {other:?}"),
        };
        assert!((1..=asked as usize).contains(&rows), "{chat:?} got {rows} words from {asked} rows");
        r.done = Pos(r.done.0 - (asked - rows as u32));
        let (mut answer, round) = match std::mem::replace(&mut r.doing, Doing::Reading) {
            Doing::Writing { answer, round, .. } => (answer, round),
            _ => (vec![], RoundNo(0)),
        };
        let before = answer.len();
        let mut finish = None;
        for word in said.words {
            answer.push(word);
            let full = r.chat.ask.question.prompt.len() + answer.len() >= self.settings.longest.0 as usize || answer.len() >= r.chat.ask.question.most.0 as usize;
            finish = if r.chat.ask.question.ends.contains(&word) { Some(Finish::EndWord(word)) } else { full.then_some(Finish::Length) };
            if finish.is_some() {
                break;
            }
        }
        let words = answer[before..].to_vec();
        let copied = self.books.as_mut().and_then(|b| b.copies.get_mut(&chat)).is_some_and(|index| index.observe(words.len() - 1));
        if self.books.is_some() {
            let prompt = &r.chat.ask.question.prompt;
            r.done = Pos::of(prompt.len() + answer.len() - 1);
            if before > 0 && self.vain != Vain::default() && let Some(w) = self.waiting.first() {
                // The last word is still to be written. Of the pages this round completes,
                // even a partial hit must match through the first word of the first page.
                let page = PAGE as usize;
                let first = (prompt.len() + before - 1) / page * page;
                if first + page <= r.done.0 as usize && let Some(prefix) = w.chat.ask.question.prompt.get(..=first) {
                    let n = prefix.len().min(prompt.len());
                    if prefix[..n] == prompt[..n] && prefix[n..] == answer[..prefix.len() - n] {
                        self.vain = Vain::default();
                    }
                }
            }
        }
        let question = &r.chat.ask.question;
        let mut logs = said.logs;
        assert_eq!(logs.is_some(), question.more.as_ref().and_then(|m| m.top()).is_some(), "wrong log probability reply");
        if let Some(items) = &mut logs {
            assert_eq!(items.len(), rows);
            items.truncate(words.len());
            assert!(items.iter().map(|l| l.drawn.word).eq(words.iter().copied()));
        }
        let mut drafts = said.drafts.into();
        if let crate::Proposed::Here(d) = &mut drafts {
            let luck = &mut r.chat.luck;
            let by_luck = d.chances.is_empty() && self.model.batching().is_some_and(crate::Batching::knows_times);
            if by_luck {
                // The family does not say how sure its guesses are: what became of this chat's last ones tells it.
                assert!(d.parents.is_empty(), "a tree of guesses, and not how sure each is");
                if copied {
                    luck.set_aside();
                }
                luck.round(asked as usize - 1, words.len() - 1);
                d.chances = luck.chances(d.words.len());
            }
            let promised = if self.books.is_none() {
                d.solo_count() as u64 * Chance::SURE.parts()
            } else {
                d.promises()
            };
            if finish.is_none()
                && let rest @ [_, ..] = self.phrases.rest(Text(&question.prompt, &answer))
                && let known = Drafts::known(rest)
                && known.promises() >= promised
            {
                *d = known;
                if by_luck {
                    luck.set_aside();
                }
            }
        }
        if let Some(history) = &mut r.chat.history {
            history.accept(question, &words);
            if finish.is_none() {
                let limit = self.model.batching().map_or(0, |plan| {
                    let n = self.model.drafts(1).0;
                    if n == 0 { plan.max_write().0.min(8) - 1 } else { n }
                }) as usize;
                drafts = history.prune(question, drafts, limit.min(question.most.0 as usize - answer.len()));
            }
        }
        if self.model.multi_write_rows() > 1 && finish.is_none() {
            let max_r = (question.most.0 as usize - answer.len())
                .min((self.settings.longest.0 - 1 - r.end().0) as usize)
                .min(6);
            let mut marg = [0u16; 5];
            let (solo, avail) = match &drafts {
                crate::Proposed::Here(d) => {
                    let avail = (1 + d.words.len()).min(max_r);
                    let solo = (1 + d.solo_count()).min(max_r);
                    if !d.chances.is_empty() {
                        for (dst, ch) in marg.iter_mut().zip(d.chances.iter()).take(avail - 1) {
                            *dst = ch.parts() as u16;
                        }
                    } else {
                        marg[..avail - 1].fill(u16::MAX);
                    }
                    (solo, avail)
                }
                other => {
                    let avail = (1 + other.count().0 as usize).min(max_r);
                    marg[..avail - 1].fill(u16::MAX);
                    (avail, avail)
                }
            };
            if r.last_solo == 0 {
                r.last_marg = marg;
                r.last_solo = (solo as u8) * 16;
            } else {
                for i in 0..5 {
                    r.last_marg[i] = ((u32::from(r.last_marg[i]) * 7 + u32::from(marg[i]) + 4) / 8) as u16;
                }
                let target = u16::from(solo as u8) * 16;
                r.last_solo = ((u16::from(r.last_solo) * 7 + target + 4) / 8).clamp(16, 96) as u8;
            }
            r.last_max = avail as u8;
        }
        r.doing = Doing::Writing { answer, round, next: Next::Ready { drafts } };
        if finish.is_some() {
            self.end(at);
        }
        Some(Got { chat, words, logs, finish })
    }

    /// A card failed: nothing the desk knows of the slots holds any longer. Every chat that is open ends here.
    pub fn fault(self) -> Vec<ChatNo> {
        self.waiting.iter().map(|w| w.chat.no).chain(self.running.iter().map(|r| r.chat.no)).collect()
    }

    // -- what goes next -----------------------------------------------------------------

    /// The next order, or none until something else happens. The cards carry out orders in the sequence they were given.
    pub fn next(&mut self, now: Time) -> Option<Order> {
        assert!(!self.stores_pages(), "use next_command on a desk with host pages");
        if self.books.is_some() { return self.next_batch(); }
        self.settle(now);
        let turn = self.choose(now);
        self.carry_out(turn, now)
    }

    /// What need not be done before the cards can go on. Changes no answer. To be called while they work.
    pub fn tidy(&mut self) {
        let Some(books) = &mut self.books else {
            self.tidy_staged_copies();
            return;
        };
        // Fetched pages rest until their chat comes in with the next pass.
        if (self.fetched.is_none() || self.waiting.first().map(|w| w.chat.no) != self.fetched) && books.tidy() {
            // A candidate can lose its window, exposing the next save in line.
            self.copied_beside = (0, None);
            self.vain = Vain::default();
        }
        // To learn where the words of a long prompt stand takes milliseconds, and the first word of the answer would wait for it.
        for r in self.running.iter().filter(|r| r.doing == Doing::FirstWord) {
            if let Some(index) = books.copies.get_mut(&r.chat.no) {
                index.learn(Text(&r.chat.ask.question.prompt, &[]));
            }
        }
    }

    pub(crate) fn stages(&self) -> usize {
        self.model.lag().len() + 1
    }

    /// Chats that wait or run.
    pub(crate) fn open(&self) -> usize {
        self.waiting.len() + self.running.len()
    }

    /// What follows from what happened, before anything is decided. `next` begins with it.
    pub fn settle(&mut self, now: Time) {
        if self.books.is_some() { return; }
        let (through, still): (Vec<_>, Vec<_>) = std::mem::take(&mut self.leaving).into_iter().partition(|gone| !self.reading(gone.chat));
        self.leaving = still;
        through.into_iter().for_each(|gone| self.give_back(gone.slot, gone.record));
        let width = self.model.sizes().chunk;
        if !self.running.iter().any(|r| r.reads() && r.whole() >= width)
            && !self.waiting.iter().any(|w| self.to_read(w) >= width)
        {
            self.lanes.reset_short_passed();
        }
        if self.open() > 1 {
            self.company = Some(now);
        }
        if !self.cutting(now) {
            self.owed.clear();
            self.had.clear();
            return;
        }
        let running = &self.running;
        let writes = |chat: &ChatNo| running.iter().any(|r| r.chat.no == *chat && r.writes());
        self.owed.retain(writes);
        self.had.retain(writes);
        for r in running.iter().filter(|r| r.writes()) {
            if !self.owed.contains(&r.chat.no) && !self.had.contains(&r.chat.no) {
                if r.can_write() { &mut self.owed } else { &mut self.had }.push(r.chat.no);
            }
        }
    }

    pub(crate) fn carry_out(&mut self, turn: Turn, now: Time) -> Option<Order> {
        if let Turn::Whole(reader) | Turn::Part { enter: Enter::One(reader), .. } = &turn && let Some(see) = self.see_first(reader) {
            return Some(self.send(see));
        }
        let piece = PieceNo(self.given.pieces + 1);
        let cutting = self.cutting(now);
        if !cutting && turn != Turn::Wait {
            self.crowd = self.crowd();
        }
        let order = match turn {
            Turn::Wait => return None,
            Turn::Round(chat) => {
                self.chunks_in_a_row = 0;
                let r = self.round(chat, piece, Rows(u32::MAX), false);
                if cutting {
                    self.owed.retain(|c| *c != chat);
                    self.had.push(chat);
                } else {
                    self.reader_was_last = true;
                    self.note_write_round(&[(chat, r.rows.0)]);
                }
                Order::Write { piece, rounds: vec![r] }
            }
            Turn::Rounds(chats) => {
                self.chunks_in_a_row = 0;
                let rounds: Vec<Round> = chats.into_iter().map(|(chat, limit)| self.round(chat, piece, limit, false)).collect();
                if cutting {
                    for r in &rounds {
                        self.owed.retain(|c| *c != r.chat);
                        self.had.push(r.chat);
                    }
                } else {
                    self.reader_was_last = true;
                    let chosen: Vec<(ChatNo, u32)> = rounds.iter().map(|r| (r.chat, r.rows.0)).collect();
                    self.note_write_round(&chosen);
                }
                Order::Write { piece, rounds }
            }
            Turn::Whole(reader) => {
                self.chunks_in_a_row = (self.chunks_in_a_row + 1).min(2);
                self.has_its_turn(&reader);
                let (chunk, parts) = self.chunk(reader, piece);
                // Beside writers only a short question goes whole (`read_short`).
                self.rounds_are_owed();
                if self.model.is_group(&chunk) {
                    self.part(piece, Some((chunk, parts)), Parts::One)
                } else {
                    Order::Read { piece, chunks: vec![Chunk::Read(chunk)] }
                }
            }
            Turn::Part { enter, parts } => {
                self.chunks_in_a_row = u8::from(matches!(enter, Enter::One(_)));
                match &enter {
                    Enter::One(reader) => self.has_its_turn(reader),
                    Enter::NoneCould => self.reader_was_last = false,
                    Enter::Nobody => {}
                }
                let enter = if let Enter::One(reader) = enter { Some(self.chunk(reader, piece)) } else { None };
                self.rounds_are_owed();
                self.part(piece, enter, parts)
            }
        };
        Some(self.send(order))
    }

    fn part(&mut self, piece: PieceNo, enter: Option<(Prompt, Vec<u8>)>, parts: Parts) -> Order {
        let grouped = enter.iter().map(|(p, _)| p).chain(self.lanes.chunks()).any(|p| self.model.is_group(p));
        let (work, out) = self.lanes.advance(enter, if grouped { Parts::One } else { parts }, self.model.lag());
        // Without words to wait for, the first stage that works says when it is done.
        let first = work.iter().position(Option::is_some).filter(|_| out.is_none());
        let told_by = StageNo(first.unwrap_or(work.len() - 1) as u8);
        Order::Part { piece, work, out: out.map(|chunk| chunk.no), told_by }
    }

    fn reading(&self, no: ChatNo) -> bool {
        self.lanes.holds(no) || self.flight.iter().any(|f| matches!(f.kind, Kind::Landing { chat, .. } if chat == no))
    }

    /// Each writer that had its round is owed the next one, behind those that are owed one already.
    pub(crate) fn rounds_are_owed(&mut self) {
        self.owed.extend(self.running.iter().map(|r| r.chat.no).filter(|chat| self.had.contains(chat)));
        self.had.clear();
    }

    pub(crate) fn send(&mut self, order: Order) -> Order {
        let kind = match &order {
            Order::Write { .. } => Kind::Round,
            Order::Guess { .. } => Kind::Guess,
            Order::Read { .. } => Kind::Chunk,
            Order::Part { work, out: Some(no), .. } if self.books.is_none() && work.len() == 2 => {
                let p = &work[1].as_ref().expect("last board releases a prompt").chunk;
                assert_eq!(*no, p.no);
                Kind::Landing { chat: p.chat, rows: p.rows }
            }
            Order::Part { .. } | Order::See { .. } => Kind::Part,
        };
        self.given.pieces += 1;
        self.flight.push(Flight { piece: order.piece(), kind, answers: order.answers(), deserted: false });
        order
    }

    /// The chunks that end a prompt are no turn of their own. If they were, somebody new would come in behind each of them,
    /// and a long read would stand still as long as others keep coming.
    fn has_its_turn(&mut self, reader: &Reader) {
        match reader {
            Reader::New(_) => self.reader_was_last = false,
            Reader::Here(chat) => {
                let r = self.running.iter().find(|r| r.chat.no == *chat).expect("a turn for a chat that is not here");
                self.reader_was_last |= self.stretch(r) == Stretch::Head;
            }
        }
    }

    /// Update starvation counters and per-writer row/round averages for multi-chat writing rounds.
    fn note_write_round(&mut self, chosen: &[(ChatNo, u32)]) {
        if self.model.multi_write_rows() <= 1 {
            return;
        }
        for r in &mut self.running {
            if let Some(&(_, rows)) = chosen.iter().find(|&&(c, _)| c == r.chat.no) {
                r.waited_rounds = 0;
                r.rows_given = r.rows_given.saturating_add(rows);
                r.rounds_given = r.rounds_given.saturating_add(1);
            } else if r.can_write() {
                r.waited_rounds = r.waited_rounds.saturating_add(1);
            }
        }
    }

    pub(crate) fn round_rows(r: &Running, end: u32, limit: Rows) -> Rows {
        let Doing::Writing { next: Next::Ready { drafts }, .. } = &r.doing else { panic!("writer is not ready") };
        let rows = Rows((1 + drafts.solo_count().0).min(end - r.done.0)).min(limit);
        assert!(rows.0 > 0, "empty writing round");
        rows
    }

    pub(crate) fn all_round_rows(r: &Running, end: u32, limit: Rows) -> Rows {
        let Doing::Writing { next: Next::Ready { drafts }, .. } = &r.doing else { panic!("writer is not ready") };
        let rows = Rows((1 + drafts.count().0).min(end - r.done.0)).min(limit);
        assert!(rows.0 > 0, "empty writing round");
        rows
    }

    pub(crate) fn round(&mut self, chat: ChatNo, piece: PieceNo, limit: Rows, copies_on: bool) -> Round {
        let beside_prompt = !self.lanes.is_empty();
        let r = self.running.iter_mut().find(|r| r.chat.no == chat).expect("a round for a chat that is not here");
        let end = self.books.as_ref().map_or(self.settings.longest.0 - 1, |b| b.end(chat).0);
        let rows = if limit == Rows(u32::MAX) {
            Self::round_rows(r, end, limit)
        } else {
            Self::all_round_rows(r, end, limit)
        };
        let Doing::Writing { round, next, answer } = &mut r.doing else { panic!("a round for a chat that does not write") };
        let Next::Ready { drafts } = next else { panic!("a second round of a chat") };
        let (words, parents) = match drafts {
            Proposed::OnCards(_) => (vec![], vec![]),
            Proposed::Here(d) => {
                let keep = rows.0 as usize - 1;
                d.words.truncate(keep);
                d.parents.truncate(keep);
                d.words.insert(0, *answer.last().expect("no last word"));
                (std::mem::take(&mut d.words), std::mem::take(&mut d.parents))
            }
        };
        *next = Next::UnderWay { rows };
        *round = RoundNo(round.0 + 1);
        let pages = self.books.as_mut().map_or_else(Tables::default, |b| b.issue(chat, r.done.plus(rows)));
        let scores = r.chat.history.as_ref().map_or_else(Vec::new, |h| h.rows(&r.chat.ask.question, &words, &parents));
        let order = Round { scores, no: *round, chat, slot: r.slot, from: r.done, rows, draw: r.chat.ask.question.draw, pages, words, parents, beside_prompt, copies_on };
        r.done = r.done.plus(rows);
        r.last = piece;
        let slot = &mut self.slots[r.slot.0 as usize];
        self.model.ordered(&mut slot.memory, r.done, &r.chat.ask.question.prompt);
        slot.cache.version = self.cache_clock.next();
        order
    }

    /// The next chunk of this reader, and its parts.
    fn chunk(&mut self, reader: Reader, piece: PieceNo) -> (Prompt, Vec<u8>) {
        self.read_rows(reader, piece, Rows(u32::MAX))
    }

    pub(crate) fn read_rows(&mut self, reader: Reader, piece: PieceNo, limit: Rows) -> (Prompt, Vec<u8>) {
        let is_new = matches!(reader, Reader::New(_));
        let chat = match reader {
            Reader::Here(chat) => chat,
            Reader::New(entry) => self.let_in(entry),
        };
        let width = self.model.sizes().chunk;
        let whole = self.running.iter().find(|r| r.chat.no == chat).expect("a chunk for a chat that is not here").whole();
        if whole >= width {
            self.lanes.reset_short_passed();
        } else if is_new
            && (self.running.iter().any(|r| r.chat.no != chat && r.reads() && r.whole() >= width)
                || self.waiting.iter().any(|w| self.to_read(w) >= width))
        {
            self.lanes.note_short_passed(whole);
        }
        let single = self.running.len() == 1;
        let r_idx = self.running.iter().position(|r| r.chat.no == chat).expect("a chunk for a chat that is not here");
        let start = self.running[r_idx].is_new().then_some(self.running[r_idx].start);
        // The first chunk establishes the partner's starting history.
        // Later chunks may only continue that same reservation.
        let alone = single && (start.is_some() && self.lanes.is_empty() || self.lanes.reserved(&self.model) == Some(chat));
        let limit = self.books.as_ref().map_or(limit, |b| limit.min(b.pass(chat)));
        let reading = self.running[r_idx].reading();
        let grouped = if limit.0 == u32::MAX && self.running[r_idx].chat.ask.question.more.as_ref().is_none_or(|m| m.pictures.is_empty()) {
            if alone { self.model.lone_group(&reading) } else { self.model.group(&reading) }
        } else { None };
        let mut cut = match grouped {
            Some(group) => group,
            None => self.model.next_chunk(&reading),
        };
        assert!(cut.rows.0 > 0 && cut.rows <= self.running[r_idx].left(), "bad prompt cut");
        let mut limit = limit.min(cut.rows);
        // In a batched picture model the first keys can be shared by a
        // small thumbnail and a long page. Compute the common text at its
        // own width so its rounding is independent of which came first.
        if self.running[r_idx].done == Pos::ZERO && self.model.batching().is_some() && self.model.tower().is_some()
            && self.running[r_idx].chat.ask.question.more.as_ref().is_some_and(|m| !m.pictures.is_empty())
            && let Some(n @ 1..) = self.running[r_idx].chat.ask.question.prompt[..limit.0 as usize].iter().position(|&w| talk::pictures::is_cell(w))
        {
            limit = Rows(n as u32);
        }
        // A tower with a gallery has the pictures ready, wherever a chunk ends.
        let limit = if self.model.tower().is_some() { limit } else { crate::picture_cut::limit(&self.running[r_idx].chat.ask.question, self.running[r_idx].done, limit) };
        if cut.rows > limit {
            cut.rows = limit;
            cut.save = None;
        }
        let from = self.running[r_idx].done;
        let end = self.running[r_idx].end();
        if self.waypoints.is_enabled() && let Some(plan) = self.model.batching() {
            let has_drafter = plan.drafts.iter().any(|r| r.0 > 0);
            let ring_from = self.running[r_idx].ring_from;
            let ring_complete = |at: Pos| !has_drafter || ring_from.0 <= at.0.saturating_sub(crate::waypoints::DRAFTER_WINDOW);
            let cur_cap = if self.running.iter().any(Running::writes) {
                plan.beside_writer(self.settings.slots, self.prompts().max(1)).0.max(1)
            } else {
                plan.max_read().0
            };
            let choice = self.waypoints.plan_cut(plan, self.settings.slots, cur_cap, &self.waiting, &self.running[r_idx], cut.rows);
            let mut save_at = None;
            match choice {
                crate::waypoints::CutChoice::Cut(div) if ring_complete(div) => {
                    cut.rows = Rows(div.0 - from.0);
                    save_at = Some(div);
                }
                crate::waypoints::CutChoice::Prepare => {
                    let to = from.plus(cut.rows);
                    if to < end && to.0.is_multiple_of(PAGE) && ring_complete(to) {
                        save_at = Some(to);
                    }
                }
                crate::waypoints::CutChoice::Cut(_) | crate::waypoints::CutChoice::None => {
                    let to = from.plus(cut.rows);
                    let window = plan.max_read().0.max(PAGE);
                    if to < end && end.0 - to.0 <= window {
                        let aligned = to.0 / PAGE * PAGE;
                        if aligned > from.0 && end.0 - aligned <= window && ring_complete(Pos(aligned)) {
                            cut.rows = Rows(aligned - from.0);
                            save_at = Some(Pos(aligned));
                        }
                    }
                }
            }
            if let Some(at) = save_at {
                let running = &self.running;
                let bank = self.waypoints.pick_bank(chat, |b| {
                    running.iter().any(|r| {
                        (r.last == PieceNo(0) || r.last == piece)
                            && matches!(r.start, Start::Waypoint { bank, .. } if bank == b)
                    })
                });
                if let Some(bank) = bank {
                    let r = &self.running[r_idx];
                    let pictures = r.chat.ask.question.more.as_ref().map_or(&[][..], |m| &m.pictures);
                    let held = pictures::Held::for_words(&r.chat.ask.question.prompt[..at.0 as usize], pictures)
                        .expect("unbound picture word");
                    self.waypoints.record(bank, r.chat.ask.question.prompt.clone(), held, at, r.slot, chat, piece);
                    cut.save = Some(Save::Waypoint(bank));
                }
            }
            if has_drafter {
                let to = from.plus(cut.rows);
                let tail_pad = if cut.rows.0 < crate::waypoints::DRAFTER_WINDOW { cut.rows.0 } else { 0 };
                let drafter_ran = cut.save.is_some() || end.0 - to.0 < crate::waypoints::DRAFTER_WINDOW + tail_pad;
                if !drafter_ran {
                    self.running[r_idx].ring_from = to;
                }
            }
        }
        let r = &mut self.running[r_idx];
        r.done = from.plus(cut.rows);
        r.last = piece;
        let last = (r.done == r.end()).then_some(r.chat.ask.question.draw);
        if last.is_some() {
            r.doing = Doing::FirstWord;
        }
        self.model.ordered(&mut self.slots[r.slot.0 as usize].memory, r.done, &r.chat.ask.question.prompt);
        if r.done == r.end() && (self.books.is_none() || self.model.needs_slot()) {
            let mut held = pictures::Held::default();
            if let Some(more) = &r.chat.ask.question.more {
                for p in more.pictures.iter() {
                    held.insert(p.as_ref().clone());
                }
            }
            let slot = &mut self.slots[r.slot.0 as usize];
            slot.copied = (!held.is_empty()).then_some((r.done, held));
            if self.books.is_none() {
                slot.cache.copy = if !r.prefix.is_empty() {
                    r.prefix.clone()
                } else {
                    crate::prefix::Prefix::of(&r.chat.ask.question.prompt)
                };
            }
        }
        self.slots[r.slot.0 as usize].cache.version = self.cache_clock.next();
        self.given.chunks += 1;
        let pages = self.books.as_mut().map_or_else(Tables::default, |b| b.issue(chat, r.done));
        let scores = last.and_then(|_| r.chat.history.as_ref().map(|h| h.scores(&r.chat.ask.question)));
        let pictures = r.chat.ask.question.more.as_ref().map(|m| m.pictures.clone()).unwrap_or_default();
        let shown = self.model.tower().map_or_else(Vec::new, |tower| self.gallery.shown(tower, &r.chat.ask.question, from, cut.rows));
        (Prompt { pictures, shown, scores, no: ChunkNo(self.given.chunks), chat, slot: r.slot, start, from, rows: cut.rows, depth: cut.depth, last, save: cut.save, pages, words: r.chat.ask.question.prompt.clone() }, cut.parts)
    }

    pub(crate) fn let_in(&mut self, Entry { chat, slot, start }: Entry) -> ChatNo {
        let at = self.waiting.iter().position(|w| w.chat.no == chat).expect("a chat comes in that does not wait");
        let Waiting { mut chat, offer, verified, lazy_prefix, .. } = self.waiting.remove(at);
        if chat.history.is_none() {
            chat.history = History::start(&chat.ask.question);
        }
        if let Some(books) = &mut self.books
            && !chat.ask.every_row && !chat.ask.alone
            // Copy proposals arrive after pruning. Keep the form's own drafts.
            && chat.ask.question.more.as_ref().is_none_or(|m| m.form().is_none())
            && let Some(plan) = self.model.batching()
            && plan.drafts.iter().any(|r| r.0 > 0)
        {
            let limit = books.end(chat.no).0 as usize + 1;
            books.copies.entry(chat.no).or_insert_with(|| {
                crate::copies::Copies::new(chat.ask.question.prompt.len(), limit, plan.window.size().1 as usize)
            });
        }
        let place = &mut self.slots[slot.0 as usize];
        assert!(place.is_free(), "{slot:?} is taken");
        place.holds = Holds::Chat(chat.no);
        match start {
            Start::Empty | Start::Store { .. } | Start::Waypoint { .. } => place.copied = None,
            Start::Slot { at, from_copy: false } => place.copied = place.copied.take().filter(|(end, _)| at >= *end),
            Start::Slot { from_copy: true, .. } | Start::Pages { .. } | Start::Fork { .. } => {}
        }
        let prefix = if !verified.prefix.is_empty() {
            verified.prefix
        } else {
            lazy_prefix.0.into_inner().unwrap_or_default()
        };
        place.cache.record = Default::default();
        if matches!(start, Start::Empty | Start::Store { .. } | Start::Waypoint { .. }) {
            place.cache.copy = Default::default();
        }
        place.cache.version = self.cache_clock.next();
        self.model.begin(&mut place.memory, start, offer.map(|offer| offer.memory));
        let no = chat.no;
        self.running.push(Running {
            chat,
            slot,
            start,
            done: start.at(),
            last: PieceNo(0),
            doing: Doing::Reading,
            prefix,
            waited_rounds: 0,
            rows_given: 0,
            rounds_given: 0,
            last_marg: [0; 5],
            last_solo: 0,
            last_max: 0,
            ring_from: if self.waypoints.is_enabled() {
                Pos(start.at().0.saturating_sub(crate::waypoints::DRAFTER_WINDOW))
            } else {
                Pos::ZERO
            },
        });
        no
    }

    // -- the end of a chat ----------------------------------------------------------------

    /// Called only between single-stage passes. The waiting and running
    /// lists are adjacent sections of the same arrival order.
    pub(crate) fn put_back_newest(&mut self) {
        assert!(self.running.len() > 1, "the oldest chat must fit alone");
        let at = self.running.len() - 1;
        let r = &self.running[at];
        let mut chat = r.chat.clone();
        assert!(self.running[at - 1].chat.no < chat.no);
        assert!(self.waiting.first().is_none_or(|w| w.chat.no > chat.no));
        match &r.doing {
            Doing::Reading => {}
            Doing::Writing { answer, next: Next::Ready { .. }, .. } => {
                let q = &mut chat.ask.question;
                // Include the last drawn word. Reading it draws the next
                // word at the same absolute position with the same seed.
                q.prompt = q.prompt.iter().chain(answer).copied().collect();
                q.most.0 -= answer.len() as u32;
                assert!(q.most.0 > 0);
            }
            _ => panic!("cannot put back a chat during a pass"),
        }
        let index = self.books.as_mut().unwrap().copies.remove(&chat.no);
        self.end(at);
        if let Some(index) = index {
            self.books.as_mut().unwrap().copies.insert(chat.no, index);
        }
        let waiting = self.waits(chat);
        self.waiting.insert(0, waiting);
    }

    fn end(&mut self, at: usize) {
        let mut r = self.running.remove(at);
        self.vain = Vain::default();
        // Leaving can free pages and queue a save while another pass is in flight.
        self.copied_beside = (0, None);
        if self.tower.as_ref().is_some_and(|t| t.chat == r.chat.no) { self.tower = None; }
        self.gallery.leave(r.chat.no);
        self.lanes.copies.remove(&r.chat.no);
        if let Some(books) = &mut self.books {
            books.copies.remove(&r.chat.no);
            match self.flight.iter_mut().find(|f| f.piece == r.last) {
                Some(flight) => flight.deserted = true,
                None => books.accept(&r, true),
            }
            r.done = books.release(r.chat.no);
        }
        self.crowd.retain(|chat| *chat != r.chat.no);
        let (chat, slot) = (r.chat.no, r.slot);
        if self.books.is_some() && !self.model.needs_slot() {
            self.given.releases += 1;
            self.slots[slot.0 as usize].holds = Holds::Free;
            return;
        }
        let record = Record::of(r);
        if self.reading(chat) {
            self.leaving.push(Leaving { chat, slot, record });
        } else {
            self.give_back(slot, record);
        }
    }

    /// The rows of a chat that was not read to its prompt's end are of no use to another one.
    fn give_back(&mut self, slot: SlotNo, record: Record) {
        self.given.releases += 1;
        let whole = record.done.0 as usize >= record.prompt.len();
        let place = &mut self.slots[slot.0 as usize];
        place.cache.record = if whole && self.books.is_none() {
            place.cache.copy.extend(&record.prompt, &record.answer)
        } else {
            Default::default()
        };
        place.cache.version = self.cache_clock.next();
        place.holds = if whole { Holds::Kept { record, since: self.given.releases } } else { Holds::Free };
    }

    pub fn is_idle(&self) -> bool {
        self.open() == 0 && self.flight.is_empty() && self.lanes.is_empty() && !self.store_busy()
    }
}
