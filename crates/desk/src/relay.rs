// SPDX-License-Identifier: Apache-2.0
//! A loan is one ordered pass. One contiguous successor can be reserved
//! before the return. Even an abandoned pass must be taken by the lender.
use crate::{ChatNo, Chunk, Order, Pass, PieceNo, Pos, Prompt, Rows, StageNo, Start, Work};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Off, Control, On }

pub fn tracing() -> bool {
    std::env::var_os("HONEYPOT_TRACE_STAGED").is_some()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State { Free, Offered, Running, DrainingOffer, Draining, Failed }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event { Book, Take, Leave, Return, Fail }

/// A shared opening (including the template) rides with the first hand-off.
/// Both sets of pages must be complete from row zero. On the lending desk
/// the slot's start is suppressed, but the page descriptions are identical.
pub const PREFIX: Rows = Rows(512);

pub fn prefix(p: &Prompt) -> Rows {
    if p.from.0 <= PREFIX.0 && [&p.pages.common, &p.pages.window].iter().all(|pages|
        pages.first == Pos::ZERO && pages.read_only == p.from && !pages.add.is_empty())
    {
        Rows(p.from.0)
    } else {
        Rows(0)
    }
}

impl State {
    pub fn step(self, event: Event) -> Result<Self, (Self, Event)> {
        use {Event::*, State::*};
        Ok(match (self, event) {
            (Failed, _) => return Err((self, event)),
            (_, Fail) => Failed,
            (Free, Book) => Offered,
            (Offered, Take) => Running,
            (Offered, Leave) => DrainingOffer,
            (DrainingOffer, Take) => Draining,
            (Running, Leave) => Draining,
            (Running | Draining, Return) => Free,
            _ => return Err((self, event)),
        })
    }
}

/// The two boards and a single-board control all take the same cuts.
/// Aim for a whole number of multiply tiles. Share the cost of a short
/// last pass between the last two instead of leaving a sliver.
pub fn pieces(rows: Rows, prompt: Rows) -> impl Iterator<Item = Rows> {
    let (width, tile) = match prompt.0 {
        ..=16384 => (1280, 128),
        16385..=65536 => (2048, 256),
        _ => (4096, 256),
    };
    let mut left = rows.0;
    std::iter::from_fn(move || {
        let n = match left {
            0 => return None,
            n if n <= width => n,
            n if n < width + width * 3 / 4 => n.div_ceil(2).next_multiple_of(tile),
            _ => width,
        };
        left -= n;
        Some(Rows(n))
    })
}

/// Endpoints are connected once, after both desks have warmed. The switch
/// lives in the engine. These calls never wait for the other desk.
pub trait Match: Send + Sync + std::fmt::Debug {
    fn turn(&self, idle: bool) -> Option<Prompt>;
    fn offer(&self, piece: PieceNo, prompt: &Prompt) -> bool;
    /// Reserve under the same lock as new arrivals. Assign pages only
    /// once the reservation is certain to succeed.
    fn follow(&self, previous: PieceNo, piece: PieceNo, issue: &mut dyn FnMut() -> Prompt) -> Option<Prompt>;
    fn leave(&self, chat: ChatNo);
    fn returned(&self, piece: PieceNo);
}

#[derive(Clone, Debug)]
pub struct Port {
    cut: u8,
    layers: u8,
    minimum: Rows,
    connected: Arc<OnceLock<Arc<dyn Match>>>,
}

impl Port {
    pub fn new(cut: u8, layers: u8, minimum: Rows) -> Self {
        assert!(0 < cut && cut < layers && minimum.0 > 80);
        Self { cut, layers, minimum, connected: Arc::default() }
    }

    pub fn connect(&self, switch: Arc<dyn Match>) {
        self.connected.set(switch).expect("a single owner of this desk");
    }

    pub fn with(self, mut pass: Pass) -> Pass {
        pass.relay = Some(self);
        pass
    }

    pub(crate) fn take(&self, idle: bool, piece: PieceNo) -> Option<Order> {
        let mut loan = self.suffix(self.connected.get()?.turn(idle)?);
        // Slot and chat numbers belong to the other team. Never announce
        // its prefix as a local chat's restored prefix.
        loan.chunk.start = None;
        Some(Order::Part { piece, work: vec![None, Some(loan)], out: None, told_by: StageNo(1) })
    }

    fn suffix(&self, chunk: Prompt) -> Work {
        Work { chunk, first: self.cut, end: self.layers, of: self.layers }
    }

    pub(crate) fn offer(&self, order: &Order) -> Option<Order> {
        let Order::Read { piece, chunks } = order else { return None };
        let [Chunk::Read(p)] = chunks.as_slice() else { return None };
        let seed = matches!(p.start, Some(Start::Pages { at }) if at == p.from) && prefix(p).0 > 0;
        if p.rows < self.minimum || !p.pictures.is_empty() || matches!(p.save, Some(crate::Save::Place))
            || !seed && (p.pages.common.fork.is_some() || p.pages.window.fork.is_some()
                || p.start.is_some() && p.from != Pos::ZERO)
            || !self.connected.get()?.offer(*piece, p)
        {
            return None;
        }
        let front = Work { chunk: p.clone(), first: 0, end: self.cut, of: self.layers };
        Some(Order::Part { piece: *piece, work: vec![Some(front), None], out: Some(p.no), told_by: StageNo(0) })
    }

    pub(crate) fn leave(&self, chat: ChatNo) {
        if let Some(link) = self.connected.get() { link.leave(chat) }
    }

    pub(crate) fn returned(&self, piece: PieceNo) {
        self.connected.get().expect("paired desk").returned(piece);
    }
}

impl<M: crate::Model> crate::Desk<M> {
    /// A lone text reader has no speculative tokens. Keep both page
    /// ranges pinned, with one receipt for each, even on departure.
    pub(crate) fn next_prefix(&mut self) -> Option<Order> {
        let [flight] = self.flight.as_slice() else { return None };
        let crate::desk::Kind::Borrow { chat, through } = flight.kind else { return None };
        let previous = flight.piece;
        let [reader] = self.running.as_slice() else { return None };
        if !reader.reads() || reader.chat.no != chat || reader.done != through
            || !self.waiting.is_empty() || self.stores_pages() { return None }
        let plan = self.model.batching()?;
        let limit = plan.max_read();
        let port = plan.relay()?.clone();
        if reader.left().min(limit) < port.minimum
            || self.books.as_ref()?.pass(chat).0 < limit.0.saturating_mul(2) { return None }
        let piece = PieceNo(self.given.pieces + 1);
        let chunk = port.connected.get()?.follow(previous, piece, &mut || {
            let (mut p, _) = self.read_rows(crate::policy::Reader::Here(chat), piece, limit);
            // A partial first page is copied by the original letter.
            // Its source stays pinned until that pass returns.
            p.pages.common.fork = None;
            p.pages.window.fork = None;
            p
        })?;
        let out = Some(chunk.no);
        let front = Work { chunk, first: 0, end: port.cut, of: port.layers };
        Some(self.send(Order::Part { piece, work: vec![Some(front), None], out, told_by: StageNo(0) }))
    }
}
