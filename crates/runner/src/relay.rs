// SPDX-License-Identifier: Apache-2.0
//! A rank exchanges one completed interval at a time with its counterpart.
//! The desk has already decided the split. No card waits on another card
//! from inside a graph.
use super::*;
use desk::{Chunk, Prompt, StageNo, Tables, Work};
use doors::On;
#[cfg(test)]
use pack::Crc32c;
use pipeline::Pipeline;
use units::Rows;

#[cfg(all(test, feature = "rail-trial"))]
#[path = "relay_peer.rs"]
mod relay_peer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Leg { Across, Back }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tag([u64; 8]);

impl Tag {
    fn new(p: &Prompt, cut: u8, leg: Leg, host: Spot) -> Self {
        Self([p.chat.0, p.no.0, u64::from(p.slot.0), u64::from(p.from.0), u64::from(p.rows.0),
            u64::from(cut) * 2 + u64::from(leg == Leg::Back), host.at, host.bytes])
    }

    fn check(self, got: Self) -> Done {
        if self != got {
            return Err(Fault::refused(format!("relay received {got:?}, expected {self:?}")));
        }
        Ok(())
    }
}

#[cfg(test)]
fn verify(expected: u64, bytes: &[u8], crc: Crc32c) -> Done {
    let actual = crc.checksum(bytes);
    if u64::from(actual) != expected {
        return Err(Fault::refused(format!("damaged relay payload, CRC-32C {actual:08x}, expected {expected:08x}")));
    }
    Ok(())
}

/// Subdivide a desk order, preserving its table additions only on the first
/// piece and its score request, save and draw only on the last.
fn split(p: &Prompt) -> impl Iterator<Item = Prompt> + '_ {
    let mut from = p.from;
    desk::relay::pieces(p.rows, Rows(p.words.len() as u32)).map(move |rows| {
        let mut part = p.clone();
        part.from = from;
        part.rows = rows;
        if from != p.from {
            part.pages = Tables::default();
            part.start = None;
        }
        from = from.plus(rows);
        if from != p.from.plus(p.rows) {
            part.last = None;
            part.scores = None;
            part.save = None;
        }
        part
    })
}

pub(super) enum Mode<'id> {
    Local,
    Control,
    Paired(Box<Link<'id>>),
}

// The existing links_shuttle frame carries up to 4092 * 5120 half
// values divided over four ranks. Its length is in bytes. The tag and
// the two ends' desk letters separately identify the actual Muse cut.
const FRAME: u64 = 10_475_520;
const HEADER: u64 = 64;

struct Bank<'id> {
    rows: Spot,
    packet: rails::Buffer<'id>,
    meta: Spot,
    checks: Spot,
    status: Spot,
}

impl<'id> Bank<'id> {
    fn new(card: &Card<'id>, space: Spot, span: u64, packet: u64) -> Done<Self> {
        let work = span + packet;
        Ok(Self {
            rows: space.part(0, span),
            packet: rails::Buffer::new(card, space.part(span, packet))?,
            meta: space.part(work, 32),
            status: space.part(work + 32, 16),
            checks: space.part(work + 256, 16384 - 256),
        })
    }
}

struct Receipt<'id> {
    status: Place<'id>,
    copied: std::cell::Cell<Option<(u32, PieceNo)>>,
    trace: Option<Timing<'id>>,
}

fn checked_return(rank: usize, report: &[u8]) -> Done {
    let report: &[u8; 32] = report.try_into().map_err(|_| Fault::refused("missing paired exchange report"))?;
    peers::check(rank, &report[..16]).at(|| "damaged relay payload".into())?;
    peers::check(rank, &report[16..]).at(|| "paired sender".into())
}

/// Last cut of each desk pass, on rank zero only. Use a host origin
/// once at fit so traces from the two contexts have a common scale.
struct Timing<'id> {
    from: std::cell::Cell<(Leg, u32, u32)>,
    layers: [card::Stamp<'id>; 2],
    receive: [card::Stamp<'id>; 2],
    sample: std::cell::RefCell<Option<Sample<'id>>>,
}

/// One real cut, measured in place. Both the main queue and the
/// incoming queue have passed their ticks before we read the stamps.
struct Sample<'id> {
    from: u32,
    rows: u32,
    steps: Vec<(&'static str, card::Stamp<'id>, card::Stamp<'id>)>,
    next: std::cell::Cell<usize>,
}

impl<'id> Sample<'id> {
    fn new(card: &Card<'id>, p: &Prompt, steps: &[Step]) -> Done<Self> {
        let steps = steps.iter().map(|s| Ok((name(s), card.stamp()?, card.stamp()?))).collect::<Done<_>>()?;
        Ok(Self { from: p.from.0, rows: p.rows.0, steps, next: 0.into() })
    }

    fn tell(self, side: &str) -> Done {
        if self.next.get() != self.steps.len() { return Err(Fault::refused("short relay step table")) }
        let mut sums = std::collections::BTreeMap::new();
        for (door, start, end) in self.steps {
            let (count, total) = sums.entry(door).or_insert((0, Duration::ZERO));
            *count += 1;
            *total += end.since(&start)?;
        }
        for (door, (count, total)) in sums {
            eprintln!("relay-door {side} {} {} {door} {count} {:.3}", self.from, self.rows, total.as_secs_f64() * 1e6);
        }
        Ok(())
    }
}

struct Origin<'id> {
    stamp: card::Stamp<'id>,
    micros: u128,
    sample: std::cell::Cell<Option<u32>>,
}

impl<'id> Origin<'id> {
    fn new(card: &Card<'id>, q: &Queue<'id>) -> Done<Self> {
        static ZERO: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        let zero = ZERO.get_or_init(Instant::now);
        let stamp = card.stamp()?;
        q.look(&stamp)?;
        q.finish(START)?;
        let micros = zero.elapsed().as_micros();
        let sample = std::env::var_os("HONEYPOT_TRACE_RELAY_ROW").map(|s| {
            s.to_str().and_then(|v| v.parse::<u32>().ok())
                .ok_or_else(|| Fault::refused("HONEYPOT_TRACE_RELAY_ROW must name the first row of a cut"))
        }).transpose()?;
        Ok(Self { stamp, micros, sample: sample.into() })
    }

    fn tell(&self, t: &Timing<'id>) -> Done {
        let (leg, from, rows) = t.from.get();
        let at = |stamp: &card::Stamp<'id>| stamp.since(&self.stamp).map(|d| d.as_micros() + self.micros);
        let side = if leg == Leg::Across { "home" } else { "helper" };
        eprintln!("relay us {side} from {from} rows {rows} layers {} {} incoming {} {}",
            at(&t.layers[0])?, at(&t.layers[1])?, at(&t.receive[0])?, at(&t.receive[1])?);
        if let Some(sample) = t.sample.take() { sample.tell(side)? }
        Ok(())
    }
}

pub(super) struct Link<'id> {
    rank: usize,
    status: Spot,
    pair: peers::Crossings<'id>,
    board: peers::Crossings<'id>,
    tx: Bank<'id>,
    rx: Bank<'id>,
    out: Queue<'id>,
    incoming: Queue<'id>,
    posted: card::Event<'id>,
    receipts: Vec<Receipt<'id>>,
    origin: Option<Origin<'id>>,
}

impl<'id> Mode<'id> {
    pub(super) fn open(mode: desk::relay::Mode, card: &Card<'id>, plan: &Plan, rank: pack::Rank, ordinal: u8, host: &mut Option<Place<'id>>) -> Done<Self> {
        match mode {
            desk::relay::Mode::Off => Ok(Self::Local),
            desk::relay::Mode::Control => Ok(Self::Control),
            desk::relay::Mode::On => {
                let span = rails::span(plan)?;
                let packet = (span + span.div_ceil(FRAME) * HEADER).next_multiple_of(4096);
                let bank = span + packet + 16384;
                let space = plan.kept.last().filter(|s| s.on == On::Here && s.bytes == 2 * bank && s.end() == plan.here)
                    .ok_or_else(|| Fault::refused("paired pack lacks disjoint local packets"))?;
                let team = usize::from(ordinal) / rank.count();
                let (rail, pair) = card.pair(team, rank.index(), 2 * packet)?;
                let board = card.team_passes(team, rank.index(), rank.count())?;
                if host.replace(rail).is_some() { return Err(Fault::refused("a paired pass cannot share a staged rail")) }
                let incoming = card.queue(1, 0)?;
                let origin = (rank.index() == 0 && desk::relay::tracing()).then(|| Origin::new(card, &incoming)).transpose()?;
                let receipts = (0..AHEAD).map(|_| Ok(Receipt {
                    status: card.host_block(32)?.place().part(0, 32).unwrap(),
                    copied: None.into(),
                    trace: if origin.is_some() { Some(Timing {
                        from: (Leg::Across, 0, 0).into(),
                        layers: [card.stamp()?, card.stamp()?], receive: [card.stamp()?, card.stamp()?],
                        sample: None.into(),
                    }) } else { None },
                })).collect::<Done<_>>()?;
                let tx = Bank::new(card, space.part(0, bank), span, packet)?;
                let status = if rank.count() == 1 { tx.status } else { plan.answer.part(plan.answer.bytes - 16, 16) };
                Ok(Self::Paired(Box::new(Link {
                    rank: rank.index(),
                    status,
                    pair: pair.connect(card)?,
                    board: board.connect(card)?,
                    tx,
                    rx: Bank::new(card, space.part(bank, bank), span, packet)?,
                    out: card.queue(1, 0)?, incoming, origin,
                    posted: card.event()?, receipts,
                })))
            }
        }
    }

    pub(super) fn ready(&self, desk: usize) -> Done<bool> {
        if let Self::Paired(link) = self {
            let receipt = &link.receipts[desk];
            let Some((tick, piece)) = receipt.copied.get() else { return Ok(true) };
            if link.incoming.passed() < tick { return Ok(false) }
            // SAFETY: the incoming queue passed the last write to this
            // desk. The desk cannot be reused until the receipt is taken.
            let header = unsafe { receipt.status.on_host() }.unwrap();
            checked_return(link.rank, header)?;
            // A successor may already own this bank. Only this piece
            // and earlier ones have to have a reader for this receipt.
            link.pair.through(&link.out, piece.0)?;
            if let (Some(origin), Some(t)) = (&link.origin, &receipt.trace) { origin.tell(t)? }
            receipt.copied.set(None);
        }
        Ok(true)
    }
}

/// Each side can scatter to different pages. It must describe the same
/// contiguous interval of host memory, once, in the same order.
fn interval(steps: &[Step], send: bool) -> Done<Spot> {
    let mut span: Option<Spot> = None;
    for step in steps {
        let Step::Copy { to, from } = step else { continue };
        let (there, here) = if send { (to, from) } else { (from, to) };
        if there.on != On::Host { continue }
        if here.on != On::Here || there.bytes == 0 || there.bytes != here.bytes || there.at.checked_add(there.bytes).is_none() {
            return Err(Fault::refused("invalid paired copy"));
        }
        match &mut span {
            Some(total) if total.end() == there.at => total.bytes += there.bytes,
            Some(_) => return Err(Fault::refused("gap or overlap on a paired rail")),
            None => span = Some(*there),
        }
    }
    span.ok_or_else(|| Fault::refused("empty paired rail"))
}

struct Wire<'a, 'id> {
    board: &'a peers::Crossings<'id>,
    sample: Option<&'a Sample<'id>>,
    ground: &'a Ground<'id>,
    queue: &'a Queue<'id>,
    kernels: &'a Kernels,
    cut: u8,
}

impl<'id> Wire<'_, 'id> {
    fn put(&self, queue: &Queue<'id>, step: &Step) -> Done {
        let Some(sample) = self.sample else { return graphs::put(self.kernels, self.ground, queue, step) };
        let i = sample.next.get();
        let Some((door, start, end)) = sample.steps.get(i) else { return Err(Fault::refused("extra relay step")) };
        if *door != name(step) { return Err(Fault::refused("relay step out of order")) }
        queue.look(start)?;
        graphs::put(self.kernels, self.ground, queue, step)?;
        queue.look(end)?;
        sample.next.set(i + 1);
        Ok(())
    }

    fn run(&self, steps: &[Step]) -> Done {
        // Readiness only within this board. A rank may be late accepting
        // its input. No peer starts the 100 ms exchange clock before it.
        let mut entering = self.board.passes.ranks() > 1;
        for step in steps {
            if entering && matches!(step, Step::Run(_)) {
                self.board.together(self.queue)?;
                entering = false;
            }
            self.put(self.queue, step)?;
        }
        Ok(())
    }

    /// Replace logical rail offsets by local flat rows. This also saves
    /// each tap at the precise layer before the next one replaces it.
    fn local(&self, steps: &[Step], bank: &Bank, rail: Spot, send: bool) -> Vec<Step> {
        steps.iter().map(|s| match *s {
            Step::Copy { to, from } if send && to.on == On::Host =>
                Step::Copy { to: bank.rows.part(to.at - rail.at, to.bytes), from },
            Step::Copy { to, from } if !send && from.on == On::Host =>
                Step::Copy { to, from: bank.rows.part(from.at - rail.at, from.bytes) },
            _ => *s,
        }).collect()
    }

    fn shuttle(&self, link: &Link<'id>, p: &Prompt, leg: Leg, send: bool, bytes: u64) -> Done {
        let (q, bank) = if send { (self.queue, &link.tx) } else { (&link.incoming, &link.rx) };
        // Use the X/P shuttle's framing and lane numbers on a local
        // packet. Its fixed 4092 identifies the frame format. The actual
        // byte count and sequence number are checked on both devices.
        let id = p.no.0;
        let meta = [1, p.from.0, id as u32, (id >> 32) as u32, 0, 0, u32::from(p.slot.0), 4092];
        for (i, v) in meta.into_iter().enumerate() {
            q.fill(self.ground.place(bank.meta.part(i as u64 * 4, 4))?, Fill::Words(v))?;
        }
        let peer = (1 - link.pair.passes.rank()) * 8 + link.rank;
        for (i, at) in (0..bytes).step_by(FRAME as usize).enumerate() {
            let length = FRAME.min(bytes - at);
            let raw = bank.rows.part(at, length);
            let rail = bank.packet.spot.part(at + i as u64 * HEADER, HEADER + length);
            if send { q.fill(self.ground.place(rail.part(0, 4))?, Fill::Words(0))? }
            let d = doors::links::Shuttle {
                send, peer: peer as i32, tag: 1 + 2 * i as i32 + i32::from(leg == Leg::Back),
                length: length as i32, meta: bank.meta, status: bank.status, rail, checks: bank.checks,
                input: send.then_some(raw), output: (!send).then_some(raw),
            };
            graphs::put(self.kernels, self.ground, q, &d.into())?;
        }
        Ok(())
    }

    fn packet(&self, link: &Link<'id>, rail: Spot, leg: Leg) -> Done<(Spot, peers::Packet)> {
        let bytes = rail.bytes + HEADER * rail.bytes.div_ceil(FRAME);
        let size = link.tx.packet.spot.bytes;
        if bytes > size || rail.bytes > link.tx.rows.bytes || !rail.bytes.is_multiple_of(16) {
            return Err(Fault::refused("paired packet exceeds fitted bank or is not aligned"));
        }
        let bank = if leg == Leg::Across { 0 } else { size };
        Ok((Spot { on: On::Host, at: bank, bytes }, peers::Packet::Shuttle {
            bank, tag: 1 + i32::from(leg == Leg::Back), bytes,
        }))
    }

    fn send(&self, link: &Link<'id>, desk: usize, p: &Prompt, leg: Leg, steps: &[Step]) -> Done {
        let rail = interval(steps, true)?;
        let payload = Spot { bytes: rail.bytes + 16, ..rail };
        let (host, packet) = self.packet(link, payload, leg)?;
        let there = self.ground.place(host)?;
        let here = self.ground.place(link.tx.packet.spot.part(0, host.bytes))?;
        let peer = 1 - link.pair.passes.rank();
        let trace = &link.receipts[desk].trace;
        if let Some(t) = trace {
            t.from.set((leg, p.from.0, p.rows.0));
            if leg == Leg::Across { self.queue.look(&t.layers[0])? }
        }
        self.run(&self.local(steps, &link.tx, rail, true))?;
        self.queue.copy(self.ground.place(link.tx.rows.part(rail.bytes, 16))?, self.ground.place(link.status)?)?;
        if let Some(t) = trace { self.queue.look(&t.layers[1])? }
        for n in Tag::new(p, self.cut, leg, rail).0 { link.pair.passes.paired_send(n)? }
        link.tx.packet.lend(self.queue, &link.out,
            || self.shuttle(link, p, leg, true, payload.bytes),
            || link.pair.put(&link.out, peer, packet, || link.out.peer_copy(there, here)))
    }

    fn receive(&self, link: &Link<'id>, desk: usize, p: &Prompt, leg: Leg, steps: &[Step]) -> Done {
        let rail = interval(steps, false)?;
        let payload = Spot { bytes: rail.bytes + 16, ..rail };
        let (host, packet) = self.packet(link, payload, leg)?;
        let mut tag = Tag([0; 8]);
        for n in &mut tag.0 { *n = link.pair.passes.paired_receive()? }
        Tag::new(p, self.cut, leg, rail).check(tag)?;
        let there = self.ground.place(host)?;
        let here = self.ground.place(link.rx.packet.spot.part(0, host.bytes))?;
        let q = &link.incoming;
        let peer = 1 - link.pair.passes.rank();
        let copies_only = leg == Leg::Back && steps.iter().all(|s| matches!(s, Step::Copy { from, .. } if from.on == On::Host));
        // A plain KV return touches only the suffix's private planes.
        // The next prefix and the home copy engine can both keep going.
        // Taps, the last row and the head still use the main stream.
        let consumer = if copies_only { q } else { self.queue };
        let local = self.local(steps, &link.rx, rail, false);
        let receipt = &link.receipts[desk];
        link.rx.packet.lend(q, consumer, || {
            link.pair.take(q, peer, packet, || {
                if let Some(t) = &receipt.trace { q.look(&t.receive[0])? }
                q.peer_copy(here, there)
            })?;
            self.shuttle(link, p, leg, false, payload.bytes)?;
            if let Some(t) = &receipt.trace { q.look(&t.receive[1])? }
            q.copy(receipt.status.part(0, 16).unwrap(), self.ground.place(link.rx.status)?)?;
            q.copy(receipt.status.part(16, 16).unwrap(), self.ground.place(link.rx.rows.part(rail.bytes, 16))?)
        }, || {
            if copies_only {
                return local.iter().try_for_each(|s| self.put(q, s));
            }
            if leg == Leg::Across {
                // A damaged input must poison the outgoing packet, too.
                consumer.copy(self.ground.place(link.tx.status)?, self.ground.place(link.rx.status)?)?;
                if let Some(t) = &receipt.trace { consumer.look(&t.layers[0])? }
            }
            self.run(&local)
        })?;
        Ok(())
    }
}

/// Each host checks its two-stage history independently, in local layer
/// numbers. An incoming message must also match its own desk's order.
fn stage(pipe: &mut Pipeline, stage: usize, layers: u8, p: &Prompt) -> Done {
    let mut parts = [None, None];
    parts[stage] = Some(Work { first: 0, end: layers, of: layers, chunk: p.clone() });
    pipe.advance(&parts).map_err(Fault::refused)?;
    Ok(())
}

impl<'id, P: Part> Runner<'_, 'id, P> {
    pub(super) fn paired(&mut self, desk: usize, order: &Order) -> Done<Option<Tick<'id>>> {
        match (&mut self.relay, order) {
            (Mode::Control, Order::Read { piece, chunks }) => {
                let [Chunk::Read(p)] = chunks.as_slice() else { return Ok(None) };
                if p.rows.0 <= 80 || !p.pictures.is_empty() || p.pages.common.read_only > p.from || p.pages.window.read_only > p.from {
                    return Ok(None);
                }
                let mut last = None;
                for part in split(p) {
                    let read = Order::Read { piece: *piece, chunks: vec![Chunk::Read(part)] };
                    // SAFETY: this desk was unused and each preceding
                    // subpass has finished reading its letter.
                    let bytes = unsafe { self.desks[desk].letter.on_host() }.unwrap();
                    let mut letter = Letter::new(bytes);
                    let shape = self.part.letter(&read, &mut letter);
                    last = Some(self.send(desk, letter.parts(), letter.copies(), &shape, true)?);
                    self.queue.finish(START)?;
                    self.answer(desk)?;
                }
                Ok(last)
            }
            (Mode::Paired(link), Order::Part { piece, work, told_by, out }) if work.len() == 2 => {
                let (home, w) = match work.as_slice() {
                    [Some(w), None] if *told_by == StageNo(0) && *out == Some(w.chunk.no) && w.first == 0 => (true, w),
                    [None, Some(w)] if *told_by == StageNo(1) && out.is_none() && w.end == w.of => (false, w),
                    _ => return Err(Fault::refused("wrong paired stage or exit")),
                };
                link.pair.begin(piece.0);
                self.lend(desk, *piece, w, home).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn lend(&mut self, desk: usize, piece: PieceNo, w: &Work, home: bool) -> Done<Tick<'id>> {
        let cut = if home { w.end } else { w.first };
        if cut == 0 || cut >= w.of || w.chunk.rows.0 <= 80 || !w.chunk.pictures.is_empty() {
            return Err(Fault::refused("invalid paired pass"));
        }
        let Mode::Paired(link) = &self.relay else { unreachable!() };
        let mut pipe = Pipeline::new(2).map_err(Fault::refused)?;
        let mut last = None;
        let mut count = 0;
        for p in split(&w.chunk) {
            if count > 0 {
                // Only the little letter must be free on the host. The
                // preceding pass and both copy engines may still be busy.
                link.posted.finish(START)?;
            }
            count += 1;
            let index = usize::from(!home);
            let mut work = vec![None; 2];
            work[index] = Some(Work { chunk: p.clone(), ..w.clone() });
            let part = Order::Part { piece, work, out: home.then_some(p.no), told_by: StageNo(index as u8) };
            // SAFETY: this desk was free or its last post has completed.
            let bytes = unsafe { self.desks[desk].letter.on_host() }.unwrap();
            let mut letter = Letter::new(bytes);
            let shape = self.part.letter(&part, &mut letter);
            let steps = self.part.steps(&shape);
            let sample = if let Some(origin) = &link.origin && origin.sample.get() == Some(p.from.0) {
                origin.sample.set(None);
                Some(Sample::new(self.card, &p, &steps)?)
            } else { None };
            let wire = Wire { board: &link.board, sample: sample.as_ref(), ground: &self.ground, queue: &self.queue, kernels: self.kernels, cut };
            self.post(desk, letter.parts(), letter.copies())?;
            self.queue.set(&link.posted)?;
            let from = steps.iter().position(|s| matches!(s, Step::Copy { to, .. } if to.on == On::Host))
                .ok_or_else(|| Fault::refused("paired pass without an outgoing packet"))?;
            stage(&mut pipe, 0, cut, &p)?;
            if home {
                let through = from + steps[from..].iter().take_while(|s| matches!(s, Step::Copy { to, .. } if to.on == On::Host)).count();
                wire.send(link, desk, &p, Leg::Across, &steps[..through])?;
                wire.receive(link, desk, &p, Leg::Back, &steps[through..])?;
            } else {
                wire.receive(link, desk, &p, Leg::Across, &steps[..from])?;
                wire.send(link, desk, &p, Leg::Back, &steps[from..])?;
            }
            stage(&mut pipe, 1, w.of - cut, &p)?;
            if let Some(sample) = sample {
                link.receipts[desk].trace.as_ref().expect("the sampled rank has a clock").sample.replace(Some(sample));
            }
            if p.from.plus(p.rows) == w.chunk.from.plus(w.chunk.rows) {
                last = Some(self.report(desk, &shape)?);
            }
        }
        if !pipe.empty() { return Err(Fault::refused("undrained paired pass")) }
        link.receipts[desk].copied.set(Some((link.incoming.tick()?, piece)));
        if self.me == CardNo(0) && desk::relay::tracing() {
            eprintln!("relay queued {} piece {} from {} rows {} cuts {count}", if home { "home" } else { "helper" }, piece.0, w.chunk.from.0, w.chunk.rows.0);
        }
        last.ok_or_else(|| Fault::refused("empty paired pass"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use desk::{Depth, Draw, Start};
    use units::{ChatNo, ChunkNo, PageNo, Pos, SlotNo, Word};

    #[test]
    fn a_correct_crc_must_not_hide_a_failed_lender() {
        // V100 report of 05:06:59. Rank two, peer zero, exchange
        // 34131. exchange.cuh sets the timeout code to 4 + peer.
        let mut report = [0u8; 32];
        report[16..20].copy_from_slice(&4u32.to_le_bytes());
        report[24..32].copy_from_slice(&34130u64.to_le_bytes());
        let why = checked_return(2, &report).unwrap_err().to_string();
        assert!(why.contains("card 2 and card 0, exchange 34131: timed out"), "{why}");
        assert!(checked_return(2, &report[..16]).is_err());
    }

    fn prompt() -> Prompt {
        let mut pages = Tables::default();
        pages.common.add = (0..386).map(PageNo).collect();
        Prompt {
            words: (0..6162).map(Word).collect(), pictures: Arc::default(), no: ChunkNo(33),
            chat: ChatNo(1), slot: SlotNo(2), pages, start: Some(Start::Empty), from: Pos::ZERO, rows: Rows(6162),
            depth: Depth::All, scores: None, last: Some(Draw::Greedy), save: Some(desk::Save::Prompt),
        }
    }

    #[test]
    fn only_the_first_and_last_pieces_touch_the_chat_boundaries() {
        let p = prompt();
        let parts: Vec<_> = split(&p).collect();
        assert_eq!(parts.len(), 5);
        for (i, part) in parts.iter().enumerate() {
            assert_eq!(part.from, Pos(1280 * i as u32));
            assert_eq!(part.rows, Rows(if i == 4 { 1042 } else { 1280 }));
            assert_eq!(part.pages.common.add.len(), if i == 0 { 386 } else { 0 });
            assert_eq!(part.start.is_some(), i == 0);
            assert_eq!(part.last.is_some(), i == 4);
            assert_eq!(part.save.is_some(), i == 4);
        }
    }

    #[test]
    fn wrong_bank_stale_row_and_damaged_byte_fail() {
        let p = prompt();
        let rail = Spot { on: On::Host, at: 0, bytes: 9 };
        let tag = Tag::new(&p, 24, Leg::Across, rail);
        let mut stale = p.clone();
        stale.from = Pos(16);
        assert!(tag.check(Tag::new(&stale, 24, Leg::Across, rail)).is_err());
        assert!(tag.check(Tag::new(&p, 24, Leg::Back, rail)).is_err());
        assert!(tag.check(Tag::new(&p, 24, Leg::Across, rail.part(0, 8))).is_err());
        // CRC-32C check value for the standard nine ASCII digits.
        let crc = Crc32c::new().unwrap();
        verify(0xe3069283, b"123456789", crc).unwrap();
        assert!(verify(0xe3069283, b"123456780", crc).is_err());
    }
}
