// SPDX-License-Identifier: Apache-2.0
//! Layers 0 to 19 of several pieces of a prompt, one layer after the other.
//! Their board parks only its own residual rows, plus the per-piece
//! attention indices and the expert inputs. A writer may use all the
//! ordinary scratch between parts. The end rides with the rows before it: the
//! experts that a layer misses travel once for all of them. Behind layer 19
//! only layer 20's compressed keys are made of the rows before the end. They
//! and the end go to the second board, or stay where one board has all layers.
use super::*;
use crate::family::{FEATURES, Memory, PASS, Streams};
use crate::share::{Share, pair};
use crate::{Table, Wanted, sight};
use desk::{Depth, Order, Prompt, Save, Start, Work};
use model::{Lay, Letter, Plan};
use std::cmp::Ordering;
use std::ops::Range;

#[path = "sweep/experts.rs"]
mod products;

/// The two boards' work slots of a paired eight-card order.
#[derive(Clone, Copy)]
pub(crate) struct Paired<'a> {
    pub first: Option<&'a Work>,
    pub last: Option<&'a Work>,
}

impl<'a> Paired<'a> {
    pub(crate) fn from_work(work: &'a [Option<Work>]) -> Option<Self> {
        let [first, last] = work else { return None };
        let (first, last) = (first.as_ref(), last.as_ref());
        let paired = first.is_some_and(|w| w.of == PARTS)
            || last.is_some_and(|w| w.of > 20 && Group::is(&w.chunk));
        paired.then_some(Self { first, last })
    }

    pub(crate) fn of(order: &'a Order) -> Option<Self> {
        let Order::Part { work, .. } = order else { return None };
        Self::from_work(work)
    }

    pub(crate) fn restores(self) -> bool {
        self.first.is_none_or(|x| x.of != PARTS)
    }
}

/// What a paired eight-card order asks of board P's loaned places (`29..40`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Loan {
    /// `Split::Start { part: 0 }`: borrow layers 29..40's own places for layers 9..20.
    Open,
    /// Loan stays open across `Split::Start { part: 1.. }` and `Split::Last` before final restore join.
    Hold,
    /// Final part of `Split::Last` with `restore`: `refills.before_work` joins all restores on `main`.
    Close,
}

impl Loan {
    pub(crate) fn of(order: &Order, board: usize) -> Option<Self> {
        if board != 1 {
            return None;
        }
        let paired = Paired::of(order)?;
        if let Some(p) = paired.last {
            return Some(if paired.restores() && p.end == p.of { Self::Close } else { Self::Hold });
        }
        Some(if paired.first.unwrap().first == 0 { Self::Open } else { Self::Hold })
    }
}

/// Through layer eight X owns each group. P takes these layers,
/// except in the last group where it returns the borrowed blocks.
pub(crate) const PARTNER: Range<usize> = 9..20;
/// Handoff, eleven times eight attention calls and a product, then keys.
pub(crate) const PARTS: u8 = 1 + 11 * 9 + 1;

#[path = "sweep/partner.rs"]
mod partner;
pub(crate) use partner::{borrow, reserve};
#[path = "sweep/layers.rs"]
mod layers;
#[path = "sweep/handoff.rs"]
mod handoff;
use layers::Split;

struct Saved {
    wide: Spot,
    pre: Spot,
    chosen: Spot,
    hidden: Spot,
    mix: Spot,
}

pub(crate) struct Space {
    /// Of the full pieces, then of the few rows that end a prompt.
    pieces: Vec<Saved>,
    ending: Saved,
    gains: Spot,
    ids: Spot,
    pub(crate) meta: Spot,
    sending: Spot,
    head: Spot,
}

impl Space {
    /// All that a group works in.
    pub fn works(&self) -> Spot {
        let first = self.pieces[0].wide;
        Spot { bytes: self.head.end() - first.at, ..first }
    }

    pub fn capacity(&self) -> usize {
        self.pieces.len()
    }

    /// Room for so many full pieces and a prompt's end.
    pub fn new(plan: &mut Plan, count: u64) -> Self {
        assert!((1..=8).contains(&count));
        const ENDING: u64 = desk::ALONE as u64 + 3;
        let mut lay = Lay::default();
        lay.take(plan.here);
        let mut keep = |bytes| {
            let spot = lay.take(bytes);
            plan.kept.push(spot);
            spot
        };
        let mut saved = |rows: u64| Saved {
            wide: keep(rows.div_ceil(4) * 81920),
            pre: keep(rows.div_ceil(4) * 16),
            chosen: keep(rows * 2048),
            hidden: keep(rows * 10240),
            mix: keep(rows * 80),
        };
        let pieces = (0..count).map(|_| saved(PASS)).collect();
        let ending = saved(ENDING);
        let rows = count * PASS + ENDING;
        let gains = keep(rows * 24);
        let ids = keep(rows * 24);
        let meta = keep((count + 1) * 32);
        let sending = keep((count + 2) * 32);
        let head = lay.take(32);
        plan.here = lay.used();
        plan.letter += meta.bytes + sending.bytes;
        Self {
            pieces,
            ending,
            gains,
            ids,
            meta,
            sending,
            head,
        }
    }
}

/// How a group's rows are cut. The first board takes them in as few pieces as hold them, and never cuts the prompt's
/// end. To the second one go the keys of all rows before the end, and then the end.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Cuts {
    rows: usize,
    ends: bool,
}

impl Cuts {
    const FULL: usize = PASS as usize;

    pub fn new(rows: usize, ends: bool) -> Self {
        let cuts = Self { rows, ends };
        assert!(cuts.head() > 0 && cuts.head().is_multiple_of(4));
        cuts
    }

    /// The rows of a prompt's end. All before them is a multiple of four.
    fn end(rows: usize) -> usize {
        desk::ALONE as usize + rows % 4
    }

    pub fn rows(self) -> usize {
        self.rows
    }

    /// The rows before the end.
    fn head(self) -> usize {
        if self.ends { self.rows.saturating_sub(Self::end(self.rows)) } else { self.rows }
    }

    /// So many packets of keys, each of a piece of the first board.
    pub fn keys(self) -> usize {
        self.head().div_ceil(Self::FULL)
    }

    /// Whether the last of those pieces has room for the end.
    fn joined(self) -> bool {
        self.ends && self.rows <= self.keys() * Self::FULL
    }

    /// The pieces of the first board.
    pub fn count(self) -> usize {
        self.keys() + usize::from(self.ends && !self.joined())
    }

    pub fn piece(self, index: usize) -> Range<usize> {
        let at = |k: usize| {
            if k < self.keys() {
                k * Self::FULL
            } else if k < self.count() {
                self.head()
            } else {
                self.rows
            }
        };
        at(index)..at(index + 1)
    }

    /// What crosses to the second board: the keys of so many rows, or behind the last of them the end.
    pub fn packet(self, index: usize) -> Range<usize> {
        let at = |k: usize| if k <= self.keys() { (k * Self::FULL).min(self.head()) } else { self.rows };
        at(index)..at(index + 1)
    }

    pub fn packets(self) -> usize {
        self.keys() + usize::from(self.ends)
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Group {
    cuts: Cuts,
    slot: usize,
    bank: usize,
    after: usize,
}

impl Group {
    /// The desk makes a group of what single chunks would read one after the other (`Policy::group`). Its rows tell.
    pub fn is(p: &Prompt) -> bool {
        let rows = p.rows.0 as usize;
        rows > if matches!(p.depth, Depth::Alone { .. }) { Cuts::end(rows) } else { Cuts::FULL }
    }

    fn new(m: &Memory, p: &Prompt) -> Self {
        let end = p.from.plus(p.rows).0;
        assert!(end <= m.cap && end as usize <= p.words.len());
        assert!((p.slot.0 as usize) < m.slots.len() && p.pictures.is_empty() && p.scores.is_none());
        assert!(matches!(p.start, None | Some(Start::Empty | Start::Slot { .. })));
        let ends = match p.depth {
            Depth::First { layers: 21 } => false,
            Depth::Alone { from: 20 } => true,
            _ => panic!("invalid grouped depth"),
        };
        assert_eq!((p.last.is_some(), p.save), (ends, ends.then_some(Save::Prompt)));
        assert!(p.last.is_none_or(|draw| crate::share::plain(&draw)));
        let group = Self {
            cuts: Cuts::new(p.rows.0 as usize, ends),
            slot: p.slot.0 as usize,
            bank: p.no.0 as usize % 3,
            after: p.words.len() - end as usize,
        };
        assert_eq!(group.after == 0, ends);
        assert!(group.cuts.keys() <= 8);
        if m.stage != Stage::Last {
            assert!(group.cuts.keys() <= group.space(m).capacity(), "group exceeds the plan");
        }
        group
    }

    /// Parts of its first twenty layers: every piece's attention and then all their experts, a layer at a time.
    fn sweeps(self) -> usize {
        20 * (self.cuts.count() + 1)
    }

    fn space(self, m: &Memory) -> &Space {
        m.streams.as_ref().expect("group without first-board streams")
    }

    /// A pass of these rows, from the first board as the packet of this number.
    fn run(self, span: Range<usize>, layer: usize, packet: usize) -> Run {
        let ending = self.cuts.ends && span.end == self.cuts.rows;
        Run {
            rows: span.len() as i32,
            slot: self.slot,
            layers: layer..layer + 1,
            after: (self.after + self.cuts.rows - span.end) as i32,
            bank: 1 + (self.bank + packet) % 3,
            job: if ending { Job::Last { save: true } } else { Job::Short },
            begin: false,
            finish: false,
            seen: false,
            alone: ending,
        }
    }

    fn packet(self, index: usize) -> Run {
        self.run(self.cuts.packet(index), 20, index)
    }

    /// The end from layer 20 on, a part of it a layer: all that the second board does, the last parts where one board has all layers.
    pub fn last_layers(m: &Memory, p: &Prompt, first: usize, end: usize, of: usize) -> Run {
        let group = Self::new(m, p);
        let one = m.stage == Stage::Only;
        let before = if one { group.sweeps() + 1 } else { 0 };
        assert!(group.cuts.ends && of == before + 20 && (before..end).contains(&first));
        Run {
            layers: 20 + first - before..20 + end - before,
            // One board has put it in its place already.
            begin: first == 0 && !one,
            finish: end == of,
            ..group.packet(group.cuts.keys())
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum Phase {
    Attention { layer: usize, index: usize },
    Experts { layer: usize },
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, Default)]
pub(crate) enum Turn {
    #[default]
    Ordinary,
    Split(Split),
    Send(Group),
    First {
        send: Option<Group>,
        group: Group,
        phase: Phase,
    },
    Last(Group),
    /// Behind layer 19 where one board has all layers.
    Over(Group),
}

impl Turn {
    pub fn of(m: &Memory, order: &Order) -> Self {
        let Order::Part { work, .. } = order else {
            return Self::Ordinary;
        };
        let wide = |w: &&Work| Group::is(&w.chunk);
        if let [only] = &work[..] {
            return only.as_ref().filter(wide).map_or(Self::Ordinary, |w| Self::on_one_board(m, w));
        }
        if let Some(paired) = Paired::from_work(work) {
            return Self::Split(Split::new(m, paired));
        }
        let [first, last] = &work[..] else {
            return Self::Ordinary;
        };
        // All pieces cross in the part that takes them. Further parts of a prompt's end are the second board's alone.
        let send = last.as_ref().filter(wide).filter(|w| w.first == 0).map(|w| {
            let group = Group::new(m, &w.chunk);
            assert_eq!(w.of, if group.cuts.ends { 20 } else { 1 }, "incomplete hand-off");
            group
        });
        if m.stage == Stage::Last {
            return send.map_or(Self::Ordinary, Self::Last);
        }
        let Some(w) = first.as_ref().filter(wide) else {
            return send.map_or(Self::Ordinary, Self::Send);
        };
        assert_eq!(m.stage, Stage::First);
        let group = Group::new(m, &w.chunk);
        assert_eq!(w.of as usize, group.sweeps());
        assert!(send.is_none() || w.first == 0, "late hand-off");
        Self::First { send, group, phase: group.phase(w) }
    }

    fn on_one_board(m: &Memory, w: &Work) -> Self {
        assert_eq!(m.stage, Stage::Only);
        let group = Group::new(m, &w.chunk);
        assert_eq!(w.of as usize, group.sweeps() + 1 + if group.cuts.ends { 20 } else { 0 });
        match (w.first as usize).cmp(&group.sweeps()) {
            Ordering::Less => Self::First { send: None, group, phase: group.phase(w) },
            Ordering::Equal => Self::Over(group),
            Ordering::Greater => Self::Ordinary,
        }
    }

    /// No ordinary pass of this board stands in the same order.
    pub fn owns_pass(self) -> bool {
        match self {
            Self::First { .. } | Self::Over(_) | Self::Split(_) => true,
            Self::Last(group) => !group.cuts.ends,
            Self::Ordinary | Self::Send(_) => false,
        }
    }

    /// With four pieces or more the transfers already overlap the products.
    pub fn asks_processor(self) -> bool {
        matches!(self, Self::First { group, phase: Phase::Experts { .. }, .. } if group.cuts.count() <= 3)
    }

    /// True on board P's empty parts while X finishes its ending group and P's restores run on `refills.queue`.
    pub fn is_idle_split(self) -> bool {
        matches!(self, Self::Split(split) if split.is_idle())
    }

    /// The first board begins with a group.
    pub fn opens(self) -> bool {
        matches!(self.current(), Some((_, Phase::Attention { layer: 0, index: 0 }, _)))
    }

    fn current(self) -> Option<(Group, Phase, usize)> {
        match self {
            Self::First { group, phase, .. } => Some((group, phase, 0)),
            Self::Split(split) => split.current(),
            _ => None,
        }
    }
}

impl Group {
    fn phase(self, w: &Work) -> Phase {
        assert!(w.end == w.first + 1, "expected one part of the group");
        self.phase_at(w.first as usize)
    }

    fn phase_at(self, part: usize) -> Phase {
        let phases = self.cuts.count() + 1;
        let (layer, index) = (part / phases, part % phases);
        if index < self.cuts.count() { Phase::Attention { layer, index } } else { Phase::Experts { layer } }
    }

    fn wanted(self, p: &Prompt, table: Table, index: usize) -> Wanted {
        let span = self.cuts.piece(index);
        Wanted {
            table,
            words: p.words.clone(),
            from: p.from.0 as usize + span.start,
            rows: span.len(),
        }
    }

    fn headers(self, p: &Prompt, number: u64, spans: impl Iterator<Item = Range<usize>>, to: Spot, letter: &mut Letter) {
        let [a, b] = pair(p.no.0);
        let [lo, hi] = pair(number);
        let told: Vec<_> = spans.flat_map(|span| [1, p.from.0 as i32 + span.start as i32, a, b, lo, hi, self.slot as i32, span.len() as i32]).collect();
        letter.numbers(to.part(0, told.len() as u64 * 4), told);
    }

    /// Of all that crosses, and behind it of the first board's last piece, which can hold rows of two packets.
    fn sent(self) -> impl Iterator<Item = Range<usize>> {
        (0..self.cuts.packets()).map(move |k| self.cuts.packet(k)).chain([self.cuts.piece(self.cuts.keys() - 1)])
    }

    fn resume(self, m: &Memory, p: &Prompt, letter: &mut Letter) {
        if let Some(start) = p.start {
            assert_eq!(start.at(), p.from);
            assert!(p.from.0.is_multiple_of(16), "resume at a pair boundary");
            if matches!(start, Start::Slot { from_copy: true, .. }) {
                let slot = &m.slots[self.slot];
                letter.copy(slot.history, slot.saved);
            }
        }
    }

    fn attention_letter(self, share: &Share, p: &Prompt, phase: Phase, letter: &mut Letter) {
        let Phase::Attention { layer, index } = phase else {
            return;
        };
        let m = &share.m;
        let span = self.cuts.piece(index);
        let (from, rows) = (p.from.0 as usize + span.start, span.len());
        if layer == 0 {
            if index == 0 {
                self.resume(m, p, letter);
            }
            letter.numbers(m.ids.part(0, rows as u64 * 4), sight::told(&p.words[from..from + rows]));
        }
        let (table, dest) = match layer {
            1 => (Table::BeforeOne, m.features[0]),
            14 => (Table::BeforeFourteen, m.features[1]),
            _ => return,
        };
        let wanted = self.wanted(p, table, index);
        share
            .tables()
            .rows(&wanted, letter.put(dest.part(0, rows as u64 * FEATURES)));
    }
}

impl Turn {
    /// The products before layers 1 and 14 pay for the first table
    /// lookup. Each attention then asks for its successor. Asking for
    /// all at once would evict the first rows before use.
    pub fn coming(self, order: &Order) -> Option<Wanted> {
        let (group, phase, board) = self.current()?;
        let (layer, index) = match phase {
            Phase::Experts { layer } => (layer + 1, 0),
            Phase::Attention { layer, index } => (layer, index + 1),
        };
        if index >= group.cuts.count() {
            return None;
        }
        let table = match layer {
            1 => Table::BeforeOne,
            14 => Table::BeforeFourteen,
            _ => return None,
        };
        let (p, ..) = crate::share::prompt(order, board).expect("group without prompt");
        Some(group.wanted(p, table, index))
    }

    pub fn letter(self, share: &Share, order: &Order, letter: &mut Letter) {
        let Order::Part { work, piece, .. } = order else { return };
        let m = &share.m;
        let older = || &work[1].as_ref().unwrap().chunk;
        match self {
            Self::Ordinary => (),
            Self::Split(split) => {
                split.letter(share, work, piece.0, letter);
                if let Some(of) = self.coming(order) {
                    share.tables().ahead(&of);
                }
            }
            Self::Send(g) => g.headers(older(), piece.0, g.sent(), g.space(m).sending, letter),
            Self::Over(g) => g.headers(&work[0].as_ref().unwrap().chunk, piece.0, g.sent(), g.space(m).sending, letter),
            Self::First { send, group, phase } => {
                let room = group.space(m);
                if let Some(g) = send {
                    g.headers(older(), piece.0, g.sent(), room.sending, letter);
                }
                let p = &work[0].as_ref().unwrap().chunk;
                group.headers(p, piece.0, (0..group.cuts.count()).map(|k| group.cuts.piece(k)), room.meta, letter);
                group.attention_letter(share, p, phase, letter);
                if let Some(of) = self.coming(order) {
                    share.tables().ahead(&of);
                }
            }
            Self::Last(g) => {
                g.headers(older(), piece.0, (0..g.cuts.packets()).map(|k| g.cuts.packet(k)), arrivals(m), letter);
                // Before a prompt's end its own pass sees to that.
                if !g.cuts.ends {
                    g.resume(m, older(), letter);
                }
            }
        }
    }

    pub fn steps(self, share: &Share, traffic: Traffic, out: &mut Vec<Step>) {
        let m = &share.m;
        match self {
            Self::Ordinary => (),
            Self::Split(split) => split.steps(m, traffic, out),
            Self::Last(g) => {
                for k in 0..g.cuts.packets() {
                    out.push(Step::Copy {
                        from: arrivals(m).part(32 * k as u64, 32),
                        to: m.meta,
                    });
                    // The end's pass follows in this order, with its own numbers in place.
                    if k < g.cuts.keys() {
                        Pass { m, r: &g.packet(k), v: &m.read }.mirror(false, m.slots[g.slot].cache[&20], out);
                    }
                }
            }
            Self::Send(g) | Self::First { group: g, .. } | Self::Over(g) => {
                // Preserve the ordinary pass or receipt in this same order.
                let space = g.space(m);
                out.push(Step::Copy {
                    from: m.meta,
                    to: space.head,
                });
                match self {
                    Self::Send(g) => g.send(m, out),
                    Self::Over(g) => g.stay(m, out),
                    Self::First { send, group, phase } => {
                        if let Some(older) = send {
                            older.send(m, out);
                        }
                        group.work(m, phase, 0..20, traffic, out);
                    }
                    _ => unreachable!(),
                }
                out.push(Step::Copy {
                    from: space.head,
                    to: m.meta,
                });
            }
        }
    }
}

/// Where the second board is told of the pieces that arrive, behind the few words of a prompt's end.
fn arrivals(m: &Memory) -> Spot {
    m.ids.from(8192)
}

impl Pass<'_> {
    fn mirror(&self, send: bool, cache: Spot, out: &mut Vec<Step>) {
        out.push(links::Stage {
            wide: None,
            pre: None,
            mirror: Some(cache),
            blocks: None,
            chosen: None,
            ..self.packet(send)
        }.into());
    }

    /// Layer 20's keys of these rows, and nothing else of that layer. `hidden`: what it reads.
    pub(crate) fn leave_keys(&self, hidden: Spot, cache: Spot, out: &mut Vec<Step>) {
        let m = self.m;
        let matrix = m.span("20.six.compress");
        self.append_keys(attention::Compress {
            rows: self.r.rows,
            ratio: 1,
            groups: m.cap as i32,
            meta: m.meta,
            matrix,
            span: bytes(matrix),
            hidden,
            temp: m.temp,
            tails: None,
            cache,
        }, out);
    }

    fn send_keys(&self, hidden: Spot, out: &mut Vec<Step>) {
        // The residuals live in their own stripes. Borrow the ordinary
        // read buffer until this packet has taken its quarter of the keys.
        let cache = self.m.read.wide.part(0, u64::from(self.m.cap) * 356);
        self.leave_keys(hidden, cache, out);
        self.mirror(true, cache, out);
    }
}

impl Saved {
    fn live(&self, m: &Memory) -> Live {
        Live {
            streams: Streams::Local,
            wide: self.wide,
            pre: self.pre,
            chosen: self.chosen,
            ..m.read
        }
    }

    /// Their places in the ordinary streams, for a transfer.
    fn unpack(&self, pass: &Pass) -> [Step; 2] {
        let (at, rows) = pass.stream_rows();
        [(pass.v.wide, self.wide, 81920), (pass.v.pre, self.pre, 16)].map(|(field, parked, width)| {
            let bytes = rows as u64 * width;
            Step::Copy {
                from: parked.part(0, bytes),
                to: field.part(at * width, bytes),
            }
        })
    }

    fn routes(&self, space: &Space, span: Range<usize>) -> Routed {
        let rows = span.len() as u64;
        let strip = |s: Spot| s.part(span.start as u64 * 24, rows * 24);
        Routed {
            hidden: self.hidden.part(0, rows * 10240),
            gains: strip(space.gains),
            ids: strip(space.ids),
        }
    }
}

impl Group {
    fn saved(self, m: &Memory, index: usize) -> &Saved {
        let space = self.space(m);
        if index < self.cuts.keys() { &space.pieces[index] } else { &space.ending }
    }

    fn work(self, m: &Memory, phase: Phase, range: Range<usize>, traffic: Traffic, out: &mut Vec<Step>) {
        let space = self.space(m);
        let (layer, indices) = match phase {
            Phase::Attention { layer, index } => (layer, index..index + 1),
            Phase::Experts { layer } if self.is_one() => (layer, 0..1),
            Phase::Experts { layer } => {
                self.together(m, layer, range.clone(), traffic, out);
                (layer, 0..0)
            }
        };
        for k in indices {
            out.push(Step::Copy {
                from: space.meta.part(32 * k as u64, 32),
                to: m.meta,
            });
            let saved = self.saved(m, k);
            let span = self.cuts.piece(k);
            let r = self.run(span.clone(), layer, k);
            let live = saved.live(m);
            let pass = Pass { m, r: &r, v: &live };
            let route = saved.routes(space, span);
            match phase {
                Phase::Attention { .. } => {
                    self.choose(m, layer, k, range.clone(), out);
                    let (at, count) = pass.stream_rows();
                    if layer == 0 {
                        out.push(
                            state::Seed {
                                rows: count,
                                ids: m.ids.part(at * 4, count as u64 * 4),
                                table: m.span("embed"),
                                wide: live.wide,
                                pre: live.pre,
                                mix: None,
                            }
                            .into(),
                        );
                    }
                    if matches!(layer, 1 | 14) {
                        pass.read_engram(layer, out);
                    }
                    let hidden = pass.read_mix(layer, Mix::Attention, out);
                    pass.attention_at(layer, r.rows, Where::Here(hidden), out);
                    let expand = pass.read_sum(m.result, m.mix, out);
                    let hidden = pass.read_mix(layer, Mix::Experts(expand), out);
                    let active = pass.read_routes(layer, hidden, out);
                    let mix = |s: Spot| s.part(at * 80, count as u64 * 80);
                    out.push(Step::Copy {
                        from: active.hidden,
                        to: route.hidden,
                    });
                    out.push(Step::Copy {
                        from: active.gains,
                        to: route.gains,
                    });
                    out.push(Step::Copy {
                        from: active.ids,
                        to: route.ids,
                    });
                    out.push(Step::Copy {
                        from: mix(m.mix),
                        to: mix(saved.mix),
                    });
                    self.send_for(m, layer, k, range.clone(), out);
                }
                Phase::Experts { .. } => {
                    pass.products(layer, route, traffic, out);
                    if let Some(write) = pass.read_sum(m.hidden, saved.mix, out) {
                        out.push(write.into());
                    }
                }
            }
            // A writer or the next piece can claim the boxes immediately.
            let (mut release, _) = pass.read_board(layer);
            out.push(release());
        }
        if self.cuts.ends && m.stage == Stage::First && matches!(phase, Phase::Experts { layer: 19 }) {
            let slot = &m.slots[self.slot];
            out.push(Step::Copy {
                from: slot.history,
                to: slot.saved,
            });
        }
    }

    /// Headers of the packets, then the last piece's.
    fn told(self, m: &Memory, n: usize) -> Step {
        Step::Copy { from: self.space(m).sending.part(32 * n as u64, 32), to: m.meta }
    }

    /// The last piece, if the end is in it too.
    fn joined(self) -> Option<Run> {
        let last = self.cuts.keys() - 1;
        self.cuts.joined().then(|| self.run(self.cuts.piece(last), 20, last))
    }

    /// Layer 20's keys of all rows before the end, a packet at a time. `leave`: makes them of what that layer reads.
    fn keys(self, m: &Memory, leave: impl Fn(&Pass, Spot, &mut Vec<Step>), out: &mut Vec<Step>) {
        let cuts = self.cuts;
        let told = |n| self.told(m, n);
        let last = cuts.keys() - 1;
        let joined = self.joined();
        for k in 0..cuts.keys() {
            let saved = self.saved(m, k);
            let keys = self.packet(k);
            let joined = joined.as_ref().filter(|_| k == last);
            let piece = joined.unwrap_or(&keys);
            if joined.is_some() {
                // Layer 20's question changes `pre`, and the end has yet to cross with it as it is.
                let [_, pre] = saved.unpack(&Pass { m, r: piece, v: &m.read });
                out.extend([pre, told(cuts.packets())]);
            } else {
                out.push(told(k));
            }
            let live = saved.live(m);
            let hidden = Pass { m, r: piece, v: &live }.read_mix(20, Mix::Attention, out);
            if joined.is_some() {
                out.push(told(k));
            }
            leave(&Pass { m, r: &keys, v: &live }, hidden, out);
        }
    }

    /// The four cards share the rows of the last piece. Now each takes a quarter of the end's, behind the rows before it in the ordinary streams.
    fn part_with_the_end(self, m: &Memory, piece: &Run, end: &Run, out: &mut Vec<Step>) -> u64 {
        let pass = Pass { m, r: piece, v: &m.read };
        // `keys` has laid `pre` there.
        let [wide, _] = self.saved(m, self.cuts.keys() - 1).unpack(&pass);
        out.extend([wide, self.told(m, self.cuts.packets())]);
        pass.move_rows(20, end.rows, RowsFor::NextBoard, out);
        (piece.rows - end.rows) as u64
    }

    /// Where one board has all layers. The end takes the place of an ordinary pass, which goes on at layer 20.
    fn stay(self, m: &Memory, out: &mut Vec<Step>) {
        let cache = m.slots[self.slot].cache[&20];
        self.keys(m, |pass, hidden, out| pass.leave_keys(hidden, cache, out), out);
        if !self.cuts.ends {
            return;
        }
        let end = self.packet(self.cuts.keys());
        let pass = Pass { m, r: &end, v: &m.read };
        let parked = &self.space(m).ending;
        if let Some(piece) = self.joined() {
            let skip = self.part_with_the_end(m, &piece, &end, out);
            // To the front, by way of the place that such an end leaves free: the two can overlap.
            let (at, rows) = pass.stream_rows();
            out.extend([(m.read.wide, parked.wide, 81920), (m.read.pre, parked.pre, 16)].map(|(field, parked, width)| {
                let bytes = rows as u64 * width;
                Step::Copy { from: field.part((skip + at) * width, bytes), to: parked.part(0, bytes) }
            }));
        }
        out.extend(parked.unpack(&pass));
    }

    fn send(self, m: &Memory, out: &mut Vec<Step>) {
        let cuts = self.cuts;
        // Pair every send with a take in this order. There are only
        // three banks, so queuing nine sends an order earlier can stall.
        self.keys(m, |pass, hidden, out| pass.send_keys(hidden, out), out);
        if !cuts.ends {
            return;
        }
        let end = self.packet(cuts.keys());
        let mut skip = 0;
        if let Some(piece) = self.joined() {
            skip = self.part_with_the_end(m, &piece, &end, out);
        } else {
            out.extend(self.saved(m, cuts.keys()).unpack(&Pass { m, r: &end, v: &m.read }));
        }
        out.push(self.told(m, cuts.keys()));
        let live = Live { wide: m.read.wide.from(skip * 81920), pre: m.read.pre.from(skip * 16), ..m.read };
        let pass = Pass { m, r: &end, v: &live };
        if end.rows % 4 != 0 {
            pass.stage_edges(out);
        }
        out.push(pass.stage(true));
    }
}
