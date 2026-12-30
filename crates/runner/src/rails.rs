// SPDX-License-Identifier: Apache-2.0
//! A recorded write needs no host rendezvous. X and Y release
//! their working rows to the next order as soon as the outgoing rail has
//! been taken. The runner takes their reports in issue order.
use super::*;
use doors::{Launch, On};
use pipeline::Pipeline;

pub(crate) struct Rails<'id> {
    wire: peers::Crossings<'id>,
    stage: Buffer<'id>,
    answer: Buffer<'id>,
    question: Buffer<'id>,
    tables: Option<Tables<'id>>,
    incoming: Queue<'id>,
    beside: Beside<'id>,
    out: Queue<'id>,
    stages: Pipeline,
    /// A pass that is not short (`Order::is_short`) was put in line since the last meeting of all threads.
    long_pass: bool,
    status: Spot,
    crc: pack::Crc32c,
    pub back: Queue<'id>,
    events: Vec<card::Event<'id>>,
}

/// A device-local packet is on loan to the copy queue between these
/// two records. Reuse only waits at the next pack of this packet.
struct Buffer<'id> {
    spot: Spot,
    packed: card::Event<'id>,
    copied: card::Event<'id>,
    busy: std::cell::Cell<bool>,
}

impl<'id> Buffer<'id> {
    fn new(card: &Card<'id>, spot: Spot) -> Done<Self> {
        Ok(Self { spot, packed: card.event()?, copied: card.event()?, busy: false.into() })
    }

    fn lend(&self, main: &Queue<'id>, copy: &Queue<'id>, pack: impl FnOnce() -> Done, send: impl FnOnce() -> Done) -> Done {
        if self.busy.get() {
            main.after(&self.copied)?;
        }
        pack()?;
        main.set(&self.packed)?;
        copy.after(&self.packed)?;
        send()?;
        copy.set(&self.copied)?;
        self.busy.set(true);
        Ok(())
    }
}

/// The recorded turn names the full rail, including its largest read.
/// Keep the CUDA door's extent, but move only the fields present.
/// Hears of the start of a pass (0) and of each of its steps (n of `steps[n - 1]`) once it is in line.
pub(crate) type Seen<'a> = dyn Fn(usize, Option<&Step>) -> Done + 'a;

pub(crate) fn stage<P: Part>(part: &P) -> Done<Spot> {
    let shape = part.recorded().into_iter().next().ok_or_else(|| Fault::refused("missing recorded turn"))?;
    let bytes = part.steps(&shape).into_iter().filter_map(|step| match step {
        Step::Run(Launch::LinksStage(d)) if d.rail.on != On::Here => Some(d.rail.bytes),
        _ => None,
    }).max().unwrap_or(0);
    let at = part.plan().here.checked_next_multiple_of(256).filter(|&at| at.checked_add(bytes).is_some())
        .ok_or_else(|| Fault::refused("stage buffer exceeds address space"))?;
    Ok(Spot { at, bytes, on: On::Here })
}

/// Every cross-board command is at most 64 KiB (DESIGN rule 8).
fn move_bytes<'id>(q: &Queue<'id>, to: Place<'id>, from: Place<'id>, bytes: u64) -> Done {
    if bytes > to.bytes().min(from.bytes()) {
        return Err(Fault::refused(format!("short bank for {bytes} bytes")));
    }
    // Staged traffic is two ordinary pinned host transfers. Neither
    // leg addresses a BAR on a different board. Splitting each one into
    // hundreds of commands exhausts a parked stream before a piece fits.
    if to.sort() == card::Sort::Host || from.sort() == card::Sort::Host {
        return q.copy(to.part(0, bytes).unwrap(), from.part(0, bytes).unwrap());
    }
    q.peer_copy(to.part(0, bytes).unwrap(), from.part(0, bytes).unwrap())
}

fn receive_bytes<'id>(q: &Queue<'id>, packet: peers::Packet, local: Place<'id>, bank: Place<'id>, bytes: u64) -> Done {
    move_bytes(q, local, bank, bytes)?;
    if matches!(packet, peers::Packet::Stage { .. }) {
        // The gather clears the local copy. A recorded turn (including
        // the first probe after warm-up) reads the pinned header itself.
        // Return it empty before the release event, after copying Ready.
        q.write_value(bank.part(0, 4).unwrap(), card::Value::Word(0))?;
    }
    Ok(())
}

// links_shuttle allows one quarter of 4092 rows of 5120 halves.
const SHUTTLE: u64 = 64 + 4092 / 4 * 5120 * 2;

fn answers(stage: Spot, rank: usize, cards: usize) -> Spot {
    let bytes = if cards == 12 && !(4..8).contains(&rank) { SHUTTLE } else { 0 };
    Spot { on: On::Here, at: stage.end().next_multiple_of(256), bytes }
}

fn questions(answer: Spot) -> Spot {
    Spot { at: answer.end().next_multiple_of(256), ..answer }
}

/// Two letters, each with up to two tables. Upload separately from the
/// incoming answers: a wait for the last answer would park the next letter.
/// The recorded writer retains its original, disjoint features.
struct Tables<'id> {
    upload: Queue<'id>,
    rooms: Vec<Buffer<'id>>,
    next: std::cell::Cell<usize>,
}

fn tables(after: Spot, rank: usize, letter: u64) -> Spot {
    let one = doors::state::FlashReadRows::features_bytes(4092).unwrap();
    let bytes = if rank < 4 { 4 * one.min(letter).next_multiple_of(256) } else { 0 };
    Spot { on: On::Here, at: after.end().next_multiple_of(256), bytes }
}

impl<'id> Tables<'id> {
    fn new(card: &Card<'id>, space: Spot) -> Done<Self> {
        let size = space.bytes / 4;
        let rooms = (0..4).map(|i| Buffer::new(card, space.part(i * size, size))).collect::<Done<_>>()?;
        Ok(Self { upload: card.queue(1, 0)?, rooms, next: 0.into() })
    }

    /// Letter::put coalesces adjacent fields. Peel off just the bytes of
    /// each table, preserving both neighbours on the ordinary queue.
    fn post(&self, ground: &Ground<'id>, letter: Place<'id>, parts: &mut Vec<(Spot, usize)>, steps: &mut [Step]) -> Done {
        let mut count = 0;
        for step in steps {
            let Step::Run(Launch::StateFlashReadRows(d)) = step else { continue };
            d.check().map_err(Fault::refused)?;
            let src = d.features.part(0, doors::state::FlashReadRows::features_bytes(d.rows).unwrap());
            let index = parts.iter().position(|(p, _)| p.on == src.on && p.at <= src.at && src.end() <= p.end())
                .ok_or_else(|| Fault::refused(format!("missing Engram rows at {src:?}")))?;
            let (p, from) = parts.remove(index);
            let at = from + (src.at - p.at) as usize;
            if src.end() < p.end() {
                parts.insert(index, (p.from(src.end() - p.at), at + src.bytes as usize));
            }
            if src.at != p.at {
                parts.insert(index, (p.part(0, src.at - p.at), from));
            }
            let next = self.next.get();
            let room = &self.rooms[next];
            if count == 2 || room.spot.bytes < src.bytes {
                return Err(Fault::refused("Engram letter exceeds two tables"));
            }
            if room.busy.get() {
                self.upload.after(&room.copied)?;
            }
            d.features = room.spot.part(0, src.bytes);
            let from = letter.part(at as u64, src.bytes).ok_or_else(|| Fault::refused("short Engram letter"))?;
            self.upload.copy(ground.place(d.features)?, from)?;
            self.upload.set(&room.packed)?;
            self.next.set((next + 1) % self.rooms.len());
            count += 1;
        }
        Ok(())
    }

    fn read(&self, q: &Queue<'id>, features: Spot, launch: impl FnOnce() -> Done) -> Done {
        let room = self.rooms.iter().find(|b| b.spot.at == features.at)
            .ok_or_else(|| Fault::refused("Engram launch without a posted table"))?;
        q.after(&room.packed)?;
        launch()?;
        q.set(&room.copied)?;
        room.busy.set(true);
        Ok(())
    }
}

pub(crate) fn extent<P: Part>(part: &P, rank: usize, cards: usize) -> Done<u64> {
    Ok(tables(questions(answers(stage(part)?, rank, cards)), rank, part.plan().letter).end())
}

pub(crate) const STATUS: u64 = 64;
pub(crate) const POCKET: u64 = STATUS + 16;

/// Pinned allocation shared by the ranks of one team.
pub fn span(plan: &Plan) -> Done<u64> {
    plan.kept.iter().filter(|s| s.on == On::Host)
        .map(|s| s.at.checked_add(s.bytes).ok_or_else(|| Fault::refused("rail address overflow")))
        .try_fold(0u64, |end, next| next.map(|n| end.max(n)))?
        .checked_next_multiple_of(4096).filter(|&n| n != 0)
        .ok_or_else(|| Fault::refused("missing host rails"))
}

impl<'id> Rails<'id> {
    pub(crate) fn new<P: Part>(card: &Card<'id>, passes: peers::Passes, part: &P) -> Done<Self> {
        let shape = part.recorded().into_iter().next().ok_or_else(|| Fault::refused("missing recorded turn"))?;
        let status = part.steps(&shape).into_iter().find_map(|step| match step {
            Step::Run(Launch::LinksStage(d)) => [d.box0, d.box1, d.box2, d.box3].get(d.rank as usize).copied(),
            _ => None,
        }).filter(|s| s.on == On::Here && s.bytes >= 16).ok_or_else(|| Fault::refused("missing local stage box"))?.part(0, 16);
        if part.plan().answer.bytes != mail::REPORT as u64 {
            return Err(Fault::refused("expected a 56-byte stage report"));
        }
        Self::open(card, passes, status, stage(part)?, part.plan().letter)
    }

    fn open(card: &Card<'id>, passes: peers::Passes, status: Spot, stage: Spot, letter: u64) -> Done<Self> {
        let answer = answers(stage, passes.rank(), passes.ranks());
        let room = tables(questions(answer), passes.rank(), letter);
        Ok(Self {
            stages: Pipeline::new(passes.ranks() / 4).map_err(Fault::refused)?,
            answer: Buffer::new(card, answer)?,
            question: Buffer::new(card, questions(answer))?,
            tables: (room.bytes > 0).then(|| Tables::new(card, room)).transpose()?,
            incoming: card.queue(1, 0)?,
            beside: Beside::new(card)?,
            wire: passes.connect(card)?,
            stage: Buffer::new(card, stage)?,
            out: card.queue(1, 0)?,
            status, long_pass: false,
            crc: pack::Crc32c::new().map_err(|e| Fault::refused(e.to_string()))?,
            back: card.queue(1, 0)?,
            events: (0..AHEAD).map(|_| card.event()).collect::<Done<_>>()?,
        })
    }

    /// Goes on when the threads of all cards have come here.
    pub(crate) fn meet(&self) -> Done {
        self.wire.passes.boundary()
    }

    /// The first number that a card's queue writes into the rail between two boards holds its thread for 31 to 49 ms, and the four cards of a board stand in line for
    /// it (MEASURED, 2026-12-29, driver 580: the last of twelve threads came 148 ms late to its first pass, where a card then waited a tenth of a second at most for another one). So each
    /// receiver marks its rail empty, which it is, before the first run.
    pub(crate) fn acquaint(&self, ground: &Ground<'id>, steps: &[Step]) -> Done {
        for step in steps {
            if let Step::Run(Launch::LinksStage(d)) = step && d.send == 0 && d.rail.on == On::Host {
                self.incoming.write_value(ground.place(d.rail)?.part(0, 4).expect("a rail begins with its header"), card::Value::Word(0))?;
            }
        }
        self.incoming.finish(START)
    }

    fn between_prompts(&self) -> Done {
        if self.stages.empty() { Ok(()) } else { Err(Fault::refused("unfinished prompt at a stage boundary")) }
    }

    pub(crate) fn drained(&self) -> Done {
        self.between_prompts()?;
        self.wire.drain(&self.out)
    }

    pub(crate) fn returned(&self, piece: PieceNo) -> Done {
        self.wire.through(&self.out, piece.0)
    }

    pub(crate) fn order(&mut self, main: &Queue<'id>, errand: &Errand) -> Done {
        let pass = match errand {
            Errand::Order(order, _) => match order.as_ref() {
                Order::Part { work, out, .. } => {
                    let leaving = work.last().and_then(Option::as_ref).filter(|w| w.end == w.of).map(|w| w.chunk.no);
                    if leaving != *out {
                        return Err(Fault::refused(format!("last stage releases {leaving:?}, desk expects {out:?}")));
                    }
                    self.stages.advance(work).map_err(Fault::refused)?;
                    true
                }
                Order::Read { .. } => {
                    // Different banks may be filled while the earlier
                    // reader has yet to issue its gather. Check its release
                    // on return or before the same bank is used again.
                    self.between_prompts()?;
                    true
                }
                // It stays on the first board.
                Order::See { .. } => true,
                Order::Write { .. } | Order::Guess { .. } => false,
            },
            Errand::Probe(_) => false,
        };
        if self.long_pass && !pass {
            // End an arbitrarily long preceding prompt before any board
            // starts the next turn's bounded device clock. Behind parts of
            // about 30 ms no board waits so long for another one.
            main.finish(START)?;
            self.meet()?;
            self.long_pass = false;
        }
        if pass && let Errand::Order(order, clock) = errand {
            self.wire.begin(order.piece().0);
            // Keep the host watchdog armed through the return tick, even
            // when a peer dies after publishing a record that never fires.
            clock.step(CardNo(self.wire.passes.rank() as u8), "read and copy", START)?;
        }
        self.long_pass |= pass && matches!(errand, Errand::Order(order, _) if !order.is_short());
        Ok(())
    }

    /// X -> Y already lands in Y's memory. Host-backed edges need one
    /// local packet at either end. All sums use the unmodified device doors.
    fn transfer(&self, q: &Queue<'id>, kernels: &Kernels, ground: &Ground<'id>, step: &Step) -> Done {
        let (peer, packet, send, bank, buffer, packed) = match step {
            Step::Run(Launch::LinksStage(d)) => {
                let peer = d.peer as usize;
                let size = 20484 * u64::from(d.wide.is_some()) + 89 * u64::from(d.mirror.is_some())
                    + 2048 * u64::from(d.blocks.is_some());
                if d.turn || !(1..=4092).contains(&d.rows) || size == 0 {
                    return Err(Fault::refused(format!("bad stage to card {peer} in pass")));
                }
                let packet = peers::Packet::Stage { bank: d.rail.at, bytes: 64 + d.rows as u64 * size };
                match (d.send, d.rail.on) {
                    (0, On::Here) => {
                        // Return this bank only after the local gather and checksum.
                        return self.wire.take(q, peer, packet, || graphs::put(kernels, ground, q, step));
                    }
                    (1, On::Peer(i)) if i as usize == peer => (),
                    (0 | 1, On::Host) => (),
                    _ => return Err(Fault::refused(format!("bad stage {packet:?} to card {peer}"))),
                }
                let packed = doors::links::Stage { rail: self.stage.spot, ..*d };
                (peer, packet, d.send == 1, d.rail, &self.stage, packed.into())
            }
            Step::Run(Launch::LinksShuttle(d)) => {
                let peer = d.peer as usize;
                if d.rail.on != On::Host || !(4..=10475520).contains(&d.length) {
                    return Err(Fault::refused(format!("bad shuttle tag {} to card {peer}", d.tag)));
                }
                let packet = peers::Packet::Shuttle { bank: d.rail.at, tag: d.tag, bytes: 64 + d.length as u64 };
                let from_x = if d.send { self.wire.passes.rank() < 4 } else { peer < 4 };
                let buffer = if from_x { &self.question } else { &self.answer };
                let packed = doors::links::Shuttle { rail: buffer.spot, ..*d };
                (peer, packet, d.send, d.rail, buffer, packed.into())
            }
            _ => unreachable!("only data transfers reach this path"),
        };
        let bytes = match packet {
            peers::Packet::Stage { bytes, .. } | peers::Packet::Shuttle { bytes, .. } => bytes,
        };
        let remote = ground.place(bank)?;
        let local = ground.place(buffer.spot)?;
        if !remote.address().is_multiple_of(16) || bytes > remote.bytes().min(local.bytes()) {
            return Err(Fault::refused(format!("unmapped {packet:?}")));
        }
        if send {
            buffer.lend(q, &self.out, || {
                q.fill(local.part(0, 4).unwrap(), Fill::Words(0))?;
                graphs::put(kernels, ground, q, &packed)
            }, || self.wire.put(&self.out, peer, packet, || move_bytes(&self.out, remote, local, bytes)))?;
            self.back.after(&buffer.copied)
        } else {
            // The rail is free once the incoming engine has read it. The
            // local packet stays live through the last checksum launch.
            buffer.lend(&self.incoming, q, || {
                self.wire.take(&self.incoming, peer, packet, || {
                    receive_bytes(&self.incoming, packet, local, remote, bytes)
                })
            }, || graphs::put(kernels, ground, q, &packed))
        }
    }

    pub(crate) fn post(&self, ground: &Ground<'id>, host: Place<'id>, parts: &mut Vec<(Spot, usize)>, steps: &mut [Step]) -> Done {
        if let Some(tables) = &self.tables {
            tables.post(ground, host, parts, steps)?;
        }
        Ok(())
    }

    /// A Part may park a bank until a different order. Arm a device
    /// wait only after the matching event has been recorded.
    /// `stamps`: one before the first step and one behind each.
    pub(crate) fn pass(&self, q: &Queue<'id>, kernels: &Kernels, ground: &Ground<'id>, steps: &[Step], seen: &Seen) -> Done {
        let look = |n: usize| seen(n, n.checked_sub(1).map(|k| &steps[k]));
        look(0)?;
        let mut joined = false;
        for (n, step) in steps.iter().enumerate() {
            match step {
                Step::Run(Launch::LinksShuttle(_) | Launch::LinksStage(_)) => {
                    self.transfer(q, kernels, ground, step)?;
                    look(n + 1)?;
                    continue;
                }
                Step::Run(Launch::StateFlashReadRows(d)) => {
                    let tables = self.tables.as_ref().ok_or_else(|| Fault::refused("missing Engram rooms"))?;
                    tables.read(q, d.features, || graphs::put(kernels, ground, q, step))?;
                    look(n + 1)?;
                    continue;
                }
                Step::Run(Launch::LinksReceipt(_)) if !joined => {
                    self.wire.together(q)?;
                    joined = true;
                }
                _ => (),
            }
            self.beside.put(kernels, ground, q, step)?;
            look(n + 1)?;
        }
        Ok(())
    }

    /// A writing receiver needs only its own immutable status and a main
    /// tick. Reading passes and the last board keep their return events.
    pub(crate) fn complete(
        &self, q: &Queue<'id>, ground: &Ground<'id>,
        id: usize, pocket: Place<'id>, reply: Option<doors::links::Receipt>,
    ) -> Done<Tick<'id>> {
        q.copy(pocket.part(STATUS, 16).expect("stage pocket"), ground.place(self.status)?)?;
        if let Some(d) = reply {
            let rank = self.wire.passes.rank();
            let peer = self.wire.passes.ranks() - 4 + rank % 4;
            if d.rail.on != On::Host || d.peer != peer as i32 || rank >= peer {
                return Err(Fault::refused(format!("card {rank} and card {}: invalid writing receipt", d.peer)));
            }
            // SAFETY: the fabric retains the pinned rail. P sends to
            // this rank alone and only the oldest errand can release it.
            let inbox = unsafe { mail::Inbox::mapped(ground.place(d.rail)?, rank, peer, self.crc)? };
            return Ok(Tick::Write(q.tick()?, inbox));
        }
        let event = &self.events[id];
        q.set(event)?;
        self.back.after(event)?;
        Ok(Tick::Back(self.back.tick()?))
    }
}

// These trials share the two primary contexts. Loading modules or mapping
// memory in one while the other has stopped a stream can park the driver.
#[cfg(all(test, feature = "rail-trial"))]
static PAIR: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Real door launches, two physical contexts. Each round reuses a bank
/// and a different generation of the same device-local packet.
#[cfg(all(test, feature = "rail-trial"))]
#[test]
#[ignore = "two cards with CUDA_DEVICE_MAX_CONNECTIONS=32 and RAIL_KERNELS"]
fn shuttle_packets() -> Done {
    let _pair = PAIR.lock().unwrap();
    use std::sync::atomic::AtomicBool;
    static STOP: AtomicBool = AtomicBool::new(false);
    const REPLY: u64 = 4092 / 4 * 10240;
    const BANK: u64 = REPLY + 256;
    const ROOM: u64 = 96 << 20;
    let machine = &card::Machine::start(&STOP)?;
    let buses = machine.cards()?;
    assert_eq!(buses.len(), 2);
    let kernels = &Kernels::open(std::path::Path::new(&std::env::var_os("RAIL_KERNELS").unwrap()))?;
    std::thread::scope(|scope| {
        let mut jobs = vec![];
        for (i, port) in peers::on_pair(12)?.into_iter().enumerate() {
            let bus = &buses[usize::from(i >= 4)].0;
            jobs.push(scope.spawn(move || card::Machine::start(&STOP)?.on(bus, i as u32, move |card| {
                let q = card.queue(0, 0)?;
                let (base, mut space) = card.trial_space(ROOM)?;
                space.lay(base, &[&card.pages(ROOM)?])?;
                let here = space.place(base, ROOM).unwrap();
                let peers::Fabric { passes, host, peers, ready } = port.fabric(card, &q, here, 6 * BANK)?;
                q.fill(here, Fill::Bytes(0))?;
                q.finish(START)?;
                ready.wait(|| Ok(()))?;
                if !matches!(i, 0 | 8) { return Ok(()); }
                kernels.prepare(&q)?;
                let ground = Ground { here, host: host.unwrap(), peers };
                let local = |at, bytes| Spot { on: On::Here, at, bytes };
                let status = local(0, 16);
                let meta = local(256, 32);
                let checks = local(512, 16384);
                let rails = Rails::open(card, passes.unwrap(), status, local(12 << 20, 0), 0)?;
                let result = card.host_block((REPLY * 3) as usize)?.place().part(0, REPLY * 3).unwrap();
                let data = local(40 << 20, REPLY);
                let peer = i ^ 8;
                let send = i == 8;
                let times = 9u64;
                // Neither compute queue can advance until the entire train
                // has been submitted. A finish anywhere in pass will time out.
                // Assemble the letter before the gate. The live path copies
                // from pinned host storage, never from a pageable Vec.
                let letter = card.host_block(4096)?.place();
                for n in 0..times {
                    let words: [u32; 8] = [1, 4092, 6 + n as u32, 0, 55, 0, 1, 4092];
                    let row = letter.part(32 * n, 32).unwrap();
                    // SAFETY: one writer, before the first use of the letter.
                    let dst = unsafe { row.on_host().unwrap() };
                    for (at, v) in dst.chunks_exact_mut(4).zip(words) { at.copy_from_slice(&v.to_le_bytes()); }
                }
                let question = |n| if matches!(n, 1 | 7) { 4_460_280 } else { 3_666_432 };
                let issue = |n: u64, reply: bool| -> Done {
                    let sending = send == reply;
                    let tag = n as i32 + 1;
                    let length = if reply { REPLY } else { question(n) };
                    q.copy(ground.place(meta)?, letter.part(32 * n, 32).unwrap())?;
                    let slot = (2 * (n % 3) + u64::from(reply)) * BANK;
                    let field = data.part(0, length);
                    let d = doors::links::Shuttle {
                        send: sending, peer: peer as i32, tag, length: length as i32, meta, status,
                        rail: Spot { on: On::Host, at: slot, bytes: length + 64 },
                        checks, input: sending.then_some(field), output: (!sending).then_some(field),
                    };
                    if sending {
                        let word = if reply { 0x10203040 } else { 0xa1b2c3d0 };
                        q.fill(ground.place(field)?, Fill::Words(word + tag as u32))?;
                    }
                    rails.pass(&q, kernels, &ground, &[d.into()], None)?;
                    if !sending && n >= times - 3 {
                        q.copy(result.part((n % 3) * REPLY, length).unwrap(), ground.place(field)?)?;
                    }
                    Ok(())
                };
                // Force any one-time driver module initialization before
                // deliberately stopping the queue that would service it.
                issue(0, false)?;
                issue(0, true)?;
                rails.drained()?;
                q.finish(START)?;
                card.gated(&q, || {
                    for n in 0..times {
                        if !send && n >= 3 { issue(n - 3, true)?; }
                        issue(n, false)?;
                        if send { issue(n, true)?; }
                    }
                    if !send {
                        for n in times - 3..times { issue(n, true)?; }
                    }
                    rails.drained()
                })?;
                let box0 = card.host_block(16)?.place().part(0, 16).unwrap();
                q.copy(box0, ground.place(status)?)?;
                q.finish(START)?;
                rails.back.finish(START)?;
                // SAFETY: the local status and all retained replies are complete.
                peers::check(i, unsafe { box0.on_host().unwrap() })?;
                // SAFETY: no writes to result after the finish.
                let bytes = unsafe { result.on_host().unwrap() };
                for (r, row) in bytes.chunks_exact(REPLY as usize).enumerate() {
                    let length = if send { question(6 + r as u64) } else { REPLY };
                    let base = if send { 0xa1b2c3d0u32 } else { 0x10203040u32 };
                    let expected = (base + 7 + r as u32).to_le_bytes();
                    assert!(row[..length as usize].chunks_exact(4).all(|word| word == expected));
                }
                // One more real packet. Corrupt its final word after DMA,
                // before checking the CRC. Only the reader should complain.
                let d = doors::links::Shuttle {
                    send, peer: peer as i32, tag: 10, length: REPLY as i32, meta, status,
                    rail: Spot { on: On::Host, at: 5 * BANK, bytes: REPLY + 64 },
                    checks, input: send.then_some(data), output: (!send).then_some(data),
                };
                if send {
                    rails.pass(&q, kernels, &ground, &[d.into()], None)?;
                    rails.drained()?;
                } else {
                    let wire = peers::Packet::Shuttle { bank: d.rail.at, tag: 10, bytes: REPLY + 64 };
                    let here = ground.place(rails.answer.spot)?;
                    rails.wire.take(&q, 8, wire, || move_bytes(&q, here, ground.place(d.rail)?, REPLY + 64))?;
                    q.fill(here.part(REPLY + 60, 4).unwrap(), Fill::Words(0))?;
                    let check = doors::links::Shuttle { rail: rails.answer.spot, ..d };
                    graphs::put(kernels, &ground, &q, &check.into())?;
                    q.copy(box0, ground.place(status)?)?;
                    q.finish(START)?;
                    // SAFETY: no pending writes to this pocket.
                    let fault = peers::check(i, unsafe { box0.on_host().unwrap() }).unwrap_err();
                    assert!(fault.to_string().contains("rail CRC32C mismatch, bank 2 tag 10"), "{fault}");
                }
                if i == 0 {
                    // One real full-width handoff. Unblock even a failing
                    // implementation so this test can report a blocked submit.
                    let bytes = 64 + 4092 * 20484;
                    let witness = card.host_block(bytes as usize)?.place().part(0, bytes).unwrap();
                    // Different words at 64 KiB offsets reveal dropped or
                    // transposed windows as well as a missing last byte.
                    // SAFETY: only the host uses witness before submission.
                    let original = unsafe { witness.on_host().unwrap() };
                    for (n, word) in original.chunks_exact_mut(4).enumerate() {
                        word.copy_from_slice(&(n as u32 + 1).to_le_bytes());
                    }
                    rails.out.copy(here.part(0, bytes).unwrap(), witness)?;
                    card.gated(&rails.out, || move_bytes(&rails.out, ground.peers[4], here, bytes))?;
                    // Clear the witness before reading back the remote bank.
                    rails.out.finish(START)?;
                    // SAFETY: upload and peer transfer have both finished.
                    unsafe { witness.on_host().unwrap() }.fill(0);
                    rails.out.copy(witness, ground.peers[4].part(0, bytes).unwrap())?;
                    rails.out.finish(START)?;
                    // SAFETY: the return copy finished on this stream.
                    let returned = unsafe { witness.on_host().unwrap() };
                    assert!(returned.chunks_exact(4).enumerate().all(|(n, w)| w == (n as u32 + 1).to_le_bytes()));
                }
                Ok(())
            })));
        }
        let results: Vec<_> = jobs.into_iter().map(|job| job.join().unwrap()).collect();
        for fault in results.iter().filter_map(|r| r.as_ref().err()) { eprintln!("{fault}"); }
        results.into_iter().collect()
    })
}

/// Two entire letters reach the card while computing is held still. A
/// third may be submitted but may not overwrite either unread table.
#[cfg(all(test, feature = "rail-trial"))]
#[test]
#[ignore = "CUDA_DEVICE_MAX_CONNECTIONS=32 and RAIL_KERNELS"]
fn letters_ahead() -> Done {
    let _pair = PAIR.lock().unwrap();
    use std::sync::atomic::AtomicBool;
    static STOP: AtomicBool = AtomicBool::new(false);
    const ROWS: u64 = 4092;
    const TABLE: u64 = ROWS * 24 * 264;
    const RESULT: u64 = ROWS * 6144 * 2;
    const ROOM: u64 = 512 << 20;
    let machine = card::Machine::start(&STOP)?;
    let kernels = &Kernels::open(std::path::Path::new(&std::env::var_os("RAIL_KERNELS").unwrap()))?;
    machine.on(&machine.cards()?[0].0, 0, |card| {
        let q = card.queue(0, 0)?;
        let (base, mut space) = card.trial_space(ROOM)?;
        space.lay(base, &[&card.pages(ROOM)?])?;
        let here = space.place(base, ROOM).unwrap();
        let data = card.host_block((3 * (2 * TABLE + 32)) as usize)?.place();
        let result = card.host_block((6 * RESULT) as usize)?.place();
        let ground = Ground { here, host: data, peers: vec![] };
        let local = |at, bytes| Spot { on: On::Here, at, bytes };
        let source = local(0, 2 * TABLE + 32);
        let tables = Tables::new(card, tables(local(64 << 20, 0), 0, source.bytes))?;
        let letter = |n| data.part(n * source.bytes, source.bytes).unwrap();
        for n in 0..3 {
            let row = letter(n);
            // SAFETY: no card has been given this letter yet.
            let bytes = unsafe { row.on_host().unwrap() };
            bytes.fill(0xab);
            for t in 0..2 {
                let start = 16 + t * TABLE as usize;
                for row in bytes[start..start + TABLE as usize].chunks_exact_mut(264) {
                    row[..256].fill(0x38); // E4M3 one
                    row[256..].fill(127 + (n * 2 + t as u64) as u8); // E8M0 powers of two
                }
            }
        }
        kernels.prepare(&q)?;
        // Runner::warm makes this first launch before any queue can wait.
        q.fill(ground.place(source)?, Fill::Bytes(0))?;
        graphs::put(kernels, &ground, &q, &doors::state::FlashReadRows {
            rows: ROWS as i32, features: source.part(16, TABLE), output: local(192 << 20, RESULT),
        }.into())?;
        q.finish(START)?;
        card.gated(&q, || {
            for n in 0..3 {
                let mut steps = Vec::new();
                for t in 0..2 {
                    let output = local((192 << 20) + (2 * n + t) * RESULT, RESULT);
                    steps.push(doors::state::FlashReadRows {
                        rows: ROWS as i32, features: source.part(16 + t * TABLE, TABLE), output,
                    }.into());
                }
                let mut parts = vec![(source, 0)];
                tables.post(&ground, letter(n), &mut parts, &mut steps)?;
                assert_eq!(parts, [(source.part(0, 16), 0), (source.from(16 + 2 * TABLE), (16 + 2 * TABLE) as usize)]);
                for step in &steps {
                    let Step::Run(Launch::StateFlashReadRows(d)) = step else { unreachable!() };
                    tables.read(&q, d.features, || graphs::put(kernels, &ground, &q, step))?;
                }
                if n == 1 {
                    tables.upload.finish(Duration::from_millis(500))?;
                }
            }
            Ok(())
        })?;
        q.copy(result.part(0, 6 * RESULT).unwrap(), here.part(192 << 20, 6 * RESULT).unwrap())?;
        q.finish(START)?;
        // SAFETY: every output is on the completed stream.
        let bytes = unsafe { result.on_host().unwrap() };
        for (t, table) in bytes[..(6 * RESULT) as usize].chunks_exact(RESULT as usize).enumerate() {
            let expected = (0x3c00u16 + (t as u16) * 0x400).to_le_bytes();
            assert!(table.chunks_exact(2).all(|x| x == expected), "wrong Engram table {t}");
        }
        Ok(())
    })
}

/// The first three cuts of 6695 rows have different banks. X must be
/// able to fill all three before Y even issues the first gather.
#[cfg(all(test, feature = "rail-trial"))]
#[test]
#[ignore = "two cards with CUDA_DEVICE_MAX_CONNECTIONS=32"]
fn short_head_and_tail() -> Done {
    // The first three of the best cuts. 6695 - 3879 - 1408 - 960 = 448.
    delayed_gather(6695, [(1, 0, 3879), (2, 0, 1408), (3, 0, 960)])
}

/// Y has not gathered either piece of A. After the first 4092 of A,
/// X can still send A's 2244, A's 1280 and B's 4092 on banks 2, 0, 1.
#[cfg(all(test, feature = "rail-trial"))]
#[test]
#[ignore = "two cards with CUDA_DEVICE_MAX_CONNECTIONS=32"]
fn next_prompt_before_y() -> Done {
    delayed_gather(8192, [(2, 0, 2244), (3, 0, 1280), (4, 1, 4092)])
}

#[cfg(all(test, feature = "rail-trial"))]
fn delayed_gather(len: usize, expected: [(u64, u8, u32); 3]) -> Done {
    use desk::{Ask, Chunk, DeepSeekV41, Desk, Draw, Pos, Question, Rows, Settings, Time, Word};
    use std::sync::{atomic::AtomicBool, mpsc};
    static STOP: AtomicBool = AtomicBool::new(false);
    const BANK: u64 = 4092 * 20484 + 256;
    let _pair = PAIR.lock().unwrap();
    let machine = &card::Machine::start(&STOP)?;
    let buses = machine.cards()?;
    assert_eq!(buses.len(), 2);
    let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: 3, longest: Pos(524288), company_us: 60_000_000 });
    for _ in 0..=expected[2].1 {
        let prompt = [Word(2581), Word(270), Word(9637)].into_iter().cycle().take(len).collect();
        desk.arrive(Ask {
            question: Question { prompt, most: Rows(1024), ends: [].into(), draw: Draw::Greedy, more: None },
            alone: false, every_row: false,
        }, Time(0)).unwrap();
    }
    if expected[0].0 == 2 {
        let Some(desk::Command::Pass(first @ Order::Read { .. })) = desk.next_pipeline(Time(0)) else { panic!("no admission") };
        desk.done(first.piece(), vec![]);
    }
    let watch = watch::Watch::without_end(12.try_into().unwrap(), 3.try_into().unwrap());
    let mut errands = vec![];
    for (no, slot, rows) in expected {
        let Some(desk::Command::Pass(order @ Order::Read { .. })) = desk.next_pipeline(Time(0)) else { panic!("missed cut") };
        let Order::Read { chunks, .. } = &order else { unreachable!() };
        assert!(matches!(&chunks[..], [Chunk::Read(p)] if (p.no.0, p.slot.0, p.rows) == (no, slot, Rows(rows))));
        let clock = watch.order(order.piece(), "head and tail", START)?;
        errands.push(Errand::Order(Arc::new(order), clock));
    }
    assert!(desk.next_pipeline(Time(0)).is_none());
    let mut sender = Some(errands);
    let (sent, rx) = mpsc::channel();
    let mut receiver = Some(rx);
    let (go, started) = mpsc::channel();
    let mut begin = Some(started);
    std::thread::scope(|scope| {
        let mut jobs = vec![];
        for (i, port) in peers::on_pair(12)?.into_iter().enumerate() {
            let bus = &buses[usize::from(i >= 4)].0;
            let issue = (i == 0).then(|| (sender.take().unwrap(), begin.take().unwrap(), sent.clone()));
            let read = (i == 4).then(|| (receiver.take().unwrap(), go.clone()));
            jobs.push(scope.spawn(move || card::Machine::start(&STOP)?.on(bus, i as u32, move |card| {
                let q = card.queue(0, 0)?;
                let bytes = if matches!(i, 0 | 4) { 256 << 20 } else { 2 << 20 };
                let (base, mut space) = card.trial_space(bytes)?;
                space.lay(base, &[&card.pages(bytes)?])?;
                let here = space.place(base, bytes).unwrap();
                let fabric = port.fabric(card, &q, here, 4096)?;
                fabric.ready.wait(|| Ok(()))?;
                let packet = |n: u64| {
                    let (no, _, rows) = expected[n as usize];
                    let bank = no % 3 * BANK;
                    let bytes = 64 + u64::from(rows) * 20484;
                    (peers::Packet::Stage { bank, bytes }, bank, bytes)
                };
                if let Some((rx, go)) = read {
                    let wire = fabric.passes.unwrap().connect(card)?;
                    let output = card.host_block((3 * BANK) as usize)?.place();
                    go.send(()).unwrap();
                    rx.recv_timeout(Duration::from_millis(500)).map_err(|e| Fault::refused(format!("X waited for Y before the tail: {e}")))?;
                    for n in 0..3 {
                        let (packet, at, size) = packet(n);
                        wire.take(&q, 0, packet, || q.copy(output.part(at, size).unwrap(), here.part(at, size).unwrap()))?;
                    }
                    q.finish(START)?;
                    // SAFETY: the only queue writing this pocket is done.
                    let data = unsafe { output.on_host().unwrap() };
                    for n in 0..3 {
                        let (_, at, size) = packet(n);
                        let expected = (n as u32 + 1).to_le_bytes();
                        assert!(data[at as usize..(at + size) as usize].chunks_exact(4).all(|v| v == expected));
                    }
                    // Replay the first packet (Ready = 1) through a pinned
                    // rail as at Y -> P. The first recorded probe must see
                    // Empty = 0, but the local gather must see the original 1.
                    let (head, at, size) = packet(0);
                    let pinned = output.part(at, size).unwrap();
                    let saved = output.part(0, 4).unwrap(); // different bank than the head
                    receive_bytes(&q, head, here, pinned, size)?;
                    q.copy(saved, here.part(0, 4).unwrap())?;
                    q.finish(START)?;
                    // SAFETY: the copies and release on q are through.
                    let data = unsafe { output.on_host().unwrap() };
                    assert_eq!(data[at as usize..at as usize + 4], 0u32.to_le_bytes());
                    assert_eq!(data[..4], 1u32.to_le_bytes());
                } else if let Some((orders, started, sent)) = issue {
                    let spot = Spot { on: On::Here, at: 0, bytes: BANK };
                    let mut rails = Rails::open(card, fabric.passes.unwrap(), spot.part(0, 16), spot, 0)?;
                    started.recv_timeout(START).map_err(|e| Fault::refused(e.to_string()))?;
                    for (n, order) in orders.iter().enumerate() {
                        rails.order(&q, order)?;
                        let (packet, at, size) = packet(n as u64);
                        let from = here.part(0, size).unwrap();
                        let to = fabric.peers[4].part(at, size).unwrap();
                        rails.stage.lend(&q, &rails.out, || q.fill(from, Fill::Words(n as u32 + 1)),
                            || rails.wire.put(&rails.out, 4, packet, || move_bytes(&rails.out, to, from, size)))?;
                    }
                    rails.out.finish(START)?;
                    sent.send(()).map_err(|e| Fault::refused(e.to_string()))?;
                    for order in &orders {
                        let Errand::Order(order, _) = order else { unreachable!() };
                        rails.returned(order.piece())?;
                    }
                    rails.drained()?;
                }
                Ok(())
            })));
        }
        drop((sent, go));
        let results: Vec<_> = jobs.into_iter().map(|job| job.join().unwrap()).collect();
        for fault in results.iter().filter_map(|r| r.as_ref().err()) { eprintln!("{fault}"); }
        results.into_iter().collect()
    })
}
