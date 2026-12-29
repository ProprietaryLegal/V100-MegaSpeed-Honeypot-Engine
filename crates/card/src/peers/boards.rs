// SPDX-License-Identifier: Apache-2.0
//! Permission to map a second board is restricted to the matched X-Y
//! pair under a switch. P can only see the shared host mapping.
use super::*;
use std::{ffi::CStr, path::PathBuf};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Path {
    Local,
    Switch,
    Closed,
}

pub(super) fn path(cards: usize, a: usize, b: usize) -> Path {
    if a / 4 == b / 4 {
        Path::Local
    } else if cards == 12 && a < 8 && a ^ 4 == b {
        Path::Switch
    } else {
        Path::Closed
    }
}

fn location(card: &Card<'_>, device: i32) -> Done<PathBuf> {
    let mut bus = [0; 32];
    // SAFETY: a driver device and an output buffer of the stated length.
    unsafe { card.driver.bus(bus.as_mut_ptr(), 32, device)? };
    // SAFETY: cuDeviceGetPCIBusId terminates its string on success.
    let name = unsafe { CStr::from_ptr(bus.as_ptr()) }.to_string_lossy().to_ascii_lowercase();
    let place = PathBuf::from("/sys/bus/pci/devices").join(&name);
    place.canonicalize().map_err(|e| Fault::refused(format!("PCI path for {name}: {e}")))
}

pub(super) fn switch(card: &Card<'_>, peer: i32) -> Done {
    let a = location(card, card.device)?;
    let b = location(card, peer)?;
    // Share at least the upstream bridge of the switch in addition to
    // the root port. Siblings of different root ports are never eligible.
    let common = a.components().zip(b.components()).take_while(|(x, y)| x == y)
        .filter(|(x, _)| x.as_os_str().as_encoded_bytes().contains(&b':') && x.as_os_str().as_encoded_bytes().contains(&b'.'))
        .count();
    if common < 2 {
        return Err(Fault::refused(format!("no common PCI switch for {a:?} and {b:?}")));
    }
    Ok(())
}

impl<'id> Card<'id> {
    /// Host pages for a mapped rail, bound near the device. A single-node
    /// kernel may report -1 for every device even though only node 0 exists.
    pub fn near(&self, bytes: usize) -> Done<crate::HostBlock<'id>> {
        let node = location(self, self.device)?.join("numa_node");
        let read = |path| std::fs::read_to_string(path).map_err(|e| Fault::refused(format!("read NUMA placement: {e}")));
        let value = read(node)?;
        let node = match value.trim() {
            "-1" if read(PathBuf::from("/sys/devices/system/node/online"))?.trim() == "0" => 0,
            n => n.parse().map_err(|_| Fault::refused(format!("no NUMA node for card, got {n}")))?,
        };
        self.pinned(bytes, Some(node))
    }
}

/// Passes can run much longer than a device deadline. A producer announces
/// a completed pass on its own channel. The next board may start a later
/// part independently. Writers use the devices alone.
pub struct Passes {
    rank: usize,
    arrivals: Meeting<u64>,
    offers: Meeting<Offer>,
    records: Meeting<Recorded>,
    boundary: Meeting<()>,
}

pub(super) fn passes(cards: usize) -> Vec<Passes> {
    let mail = meetings(cards).into_iter().zip(meetings(cards));
    let events = meetings(cards).into_iter().zip(meetings(cards));
    mail.zip(events).enumerate()
        .map(|(rank, ((arrivals, boundary), (offers, records)))| Passes { rank, arrivals, boundary, offers, records })
        .collect()
}

impl Passes {
    pub fn rank(&self) -> usize { self.rank }

    pub fn ranks(&self) -> usize { self.arrivals.take.len() }

    pub fn sent(&self, to: usize, bank: u64) -> Done {
        if to != self.rank + 4 || to >= self.ranks() {
            return Err(Fault::refused(format!("invalid outgoing rail {} to {to}", self.rank)));
        }
        self.arrivals.give[to].send(bank).map_err(|_| Fault::refused(format!("lost card {to} on pass send")))
    }

    pub fn receive(&self, from: usize, bank: u64) -> Done {
        if Some(from) != self.rank.checked_sub(4) {
            return Err(Fault::refused(format!("invalid incoming rail {from} to {}", self.rank)));
        }
        let got = self.take(from)?;
        if got != bank {
            return Err(Fault::refused(format!("card {from} sent bank {got}, expected {bank}")));
        }
        Ok(())
    }

    fn take(&self, from: usize) -> Done<u64> {
        inside("a wait for another card's pass", || self.arrivals.take[from].recv_timeout(START))
            .map_err(|e| Fault::refused(format!("card {} waiting for pass from card {from}: {e}", self.rank)))
    }

    /// At the transition out of a long pass only. No serving graph or
    /// device flag depends on a thread returning here during a write.
    pub fn boundary(&self) -> Done {
        let at = Instant::now();
        for (i, tx) in self.boundary.give.iter().enumerate() {
            tx.send(()).map_err(|_| Fault::refused(format!("lost card {i} at pass boundary")))?;
        }
        for (i, rx) in self.boundary.take.iter().enumerate() {
            inside("a wait for all cards at a pass's end", || rx.recv_timeout(START.saturating_sub(at.elapsed())))
                .map_err(|e| Fault::refused(format!("waiting for card {i} at pass boundary: {e}")))?;
        }
        Ok(())
    }
}

/// One matched rank on each of two independent teams. Either side can
/// send first. Their pinned rail is portable across contexts, including
/// pairs where mapping the other card itself is forbidden.
pub struct Pair(Passes);

impl Pair {
    pub fn connect<'id>(self, card: &Card<'id>) -> Done<Crossings<'id>> {
        self.0.connect(card)
    }

    pub fn sent(&self, tag: u64) -> Done {
        self.0.paired_send(tag)
    }

    pub fn receive(&self) -> Done<u64> {
        self.0.paired_receive()
    }
}

impl Passes {
    pub fn paired_send(&self, tag: u64) -> Done {
        if self.ranks() != 2 { return Err(Fault::refused("expected a paired rail")) }
        self.arrivals.give[1 - self.rank].send(tag).map_err(|_| Fault::refused("paired rank left during pass"))
    }

    pub fn paired_receive(&self) -> Done<u64> {
        if self.ranks() != 2 { return Err(Fault::refused("expected a paired rail")) }
        self.take(1 - self.rank)
    }
}

struct Waiting {
    team: usize,
    device: i32,
    base: u64,
    span: u64,
    other: Pair,
}

#[derive(Default)]
pub(crate) struct Pairs {
    pending: Mutex<std::collections::BTreeMap<usize, Waiting>>,
    boards: [Mutex<Vec<Option<Passes>>>; 2],
}

impl<'id> Card<'id> {
    /// A meeting of the ranks of this board only. A different peer can
    /// be the last one to have its incoming rows on every pass.
    pub fn team_passes(&self, team: usize, rank: usize, count: usize) -> Done<Passes> {
        if team > 1 || rank >= count || !matches!(count, 1 | 2 | 4) {
            return Err(Fault::refused("invalid relay team"));
        }
        let mut group = self.pairs.boards[team].lock().unwrap();
        if group.is_empty() {
            *group = passes(count).into_iter().map(Some).collect();
        }
        if group.len() != count {
            return Err(Fault::refused("relay ranks disagree on the team size"));
        }
        group[rank].take().ok_or_else(|| Fault::refused("duplicate relay rank"))
    }

    /// Called once per card at layout. Only the first of a pair pins the rail.
    pub fn pair(&self, team: usize, rank: usize, span: u64) -> Done<(Place<'id>, Pair)> {
        if team > 1 || span == 0 { return Err(Fault::refused("expected a nonempty rail between two teams")) }
        let mut pairs = self.pairs.pending.lock().unwrap();
        if let Some(p) = pairs.remove(&rank) {
            if team == p.team || span != p.span || self.device == p.device {
                return Err(Fault::refused(format!("inconsistent rail for rank {rank}")));
            }
            return Ok((Place::new(p.base, span, Sort::Host), p.other));
        }
        let host = self.host_block(span.try_into().map_err(|_| Fault::refused("rail too large"))?)?.place();
        let mut ends = passes(2);
        let other = Pair(ends.remove(1 - team));
        pairs.insert(rank, Waiting { team, device: self.device, span, base: host.address(), other });
        Ok((host, Pair(ends.pop().unwrap())))
    }
}

use crate::{Event, queue::Recorded, stands::inside};
use std::cell::{Cell, RefCell};

/// The offset is the physical slot on this edge. Different letters may
/// use the same slot. The card also checks the chunk and slot in the header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Packet {
    Stage { bank: u64, bytes: u64 },
    Shuttle { bank: u64, tag: i32, bytes: u64 },
}

impl Packet {
    fn bank(self) -> u64 {
        match self {
            Self::Stage { bank, .. } | Self::Shuttle { bank, .. } => bank,
        }
    }
}

struct Offer {
    packet: Packet,
    ready: Recorded,
    release: Sender<Recorded>,
}

struct Pending {
    piece: u64,
    release: Receiver<Recorded>,
}

struct Slot<'id> {
    key: Cell<Option<(usize, u64)>>,
    event: Event<'id>,
    pending: RefCell<Option<Pending>>,
}

pub struct Crossings<'id> {
    pub passes: Passes,
    out: Vec<Slot<'id>>,
    incoming: Vec<Slot<'id>>,
    join: [Event<'id>; 2],
    next: Cell<usize>,
    piece: u64,
}

impl Passes {
    pub fn connect<'id>(self, card: &Card<'id>) -> Done<Crossings<'id>> {
        // One startup bank and three parked chunks for a stage, plus
        // the three rotating questions or answers on the X/P edge.
        let slots = || (0..7).map(|_| Ok(Slot {
            key: Cell::new(None),
            event: card.event()?,
            pending: RefCell::new(None),
        })).collect::<Done<_>>();
        Ok(Crossings {
            passes: self, out: slots()?, incoming: slots()?,
            join: [card.event()?, card.event()?], next: Cell::new(0), piece: 0,
        })
    }
}

impl<'id> Crossings<'id> {
    fn slot(&self, peer: usize, packet: Packet, sending: bool) -> Done<&Slot<'id>> {
        let rank = self.passes.rank;
        let (a, b) = if sending { (rank, peer) } else { (peer, rank) };
        let valid = peer < self.passes.ranks() && match packet {
            Packet::Stage { .. } => a + 4 == b,
            // A Muse pair consists of the two ends of one pinned rail.
            // No peer mapping is opened between their devices.
            Packet::Shuttle { .. } if self.passes.ranks() == 2 => a ^ 1 == b,
            Packet::Shuttle { .. } => a ^ 8 == b,
        };
        if !valid {
            return Err(Fault::refused(format!("invalid pass {a} to {b} for {packet:?}")));
        }
        let slots = if sending { &self.out } else { &self.incoming };
        let key = Some((peer, packet.bank()));
        if let Some(slot) = slots.iter().find(|s| s.key.get() == key) {
            return Ok(slot);
        }
        let slot = slots.iter().find(|s| s.key.get().is_none())
            .ok_or_else(|| Fault::refused(format!("too many banks on card {rank} at {packet:?}")))?;
        slot.key.set(key);
        Ok(slot)
    }

    /// Every rank records before it receives. Before reusing event n at
    /// n+2, all peers have issued n+1, hence installed their waits for n.
    /// No participant has to reach the end of its device work here.
    pub fn together(&self, q: &Queue<'id>) -> Done {
        let index = self.next.get();
        let here = q.record(&self.join[index])?;
        let all = &self.passes.records;
        for (peer, tx) in all.give.iter().enumerate() {
            tx.send(here.clone()).map_err(|_| Fault::refused(format!("lost card {peer} before receipt")))?;
        }
        let start = Instant::now();
        for (peer, rx) in all.take.iter().enumerate() {
            let record = inside("a wait for all cards before the receipts", || rx.recv_timeout(START.saturating_sub(start.elapsed())))
                .map_err(|e| Fault::refused(format!("waiting for card {peer} before receipt: {e}")))?;
            q.follow(record)?;
        }
        self.next.set(1 - index);
        Ok(())
    }

    /// Piece numbers increase in issue order. Startup is piece zero.
    pub fn begin(&mut self, piece: u64) {
        self.piece = piece;
    }

    /// At a drained pipeline there must be a reader for every published
    /// bank, including the last use of banks that will never rotate again.
    pub fn drain(&self, out: &Queue<'id>) -> Done {
        self.through(out, self.piece)
    }

    /// A whole read may return before the next one has a reader. Confirm
    /// its own releases and any earlier parts. Reused banks have already
    /// consumed their previous release in put.
    pub fn through(&self, out: &Queue<'id>, piece: u64) -> Done {
        let start = Instant::now();
        for slot in &self.out {
            if let Some(pending) = slot.pending.borrow_mut().take_if(|p| p.piece <= piece) {
                let (peer, bank) = slot.key.get().expect("pending bank");
                let released = inside("a wait for the last release of a rail", || pending.release.recv_timeout(START.saturating_sub(start.elapsed())))
                    .map_err(|e| Fault::refused(format!("card {peer} never released bank {bank} for piece {}: {e}", pending.piece)))?;
                out.follow(released)?;
            }
        }
        Ok(())
    }

    /// One receipt per publication. Re-recording ready requires the reader's
    /// release, which it records only AFTER submitting its wait on ready.
    pub fn put(&self, q: &Queue<'id>, peer: usize, packet: Packet, write: impl FnOnce() -> Done) -> Done {
        let slot = self.slot(peer, packet, true)?;
        if let Some(pending) = slot.pending.take() {
            let released = inside("a wait for the release of a rail", || pending.release.recv_timeout(START))
                .map_err(|e| Fault::refused(format!("card {peer} did not release {packet:?}: {e}")))?;
            q.follow(released)?;
        }
        write()?;
        let ready = q.record(&slot.event)?;
        let (release, rx) = channel();
        self.passes.offers.give[peer].send(Offer { packet, ready, release })
            .map_err(|_| Fault::refused(format!("lost card {peer} sending {packet:?}")))?;
        slot.pending.replace(Some(Pending { piece: self.piece, release: rx }));
        Ok(())
    }

    /// Receiving the next publication proves the previous release was
    /// already waited on. No host needs to poll either device.
    pub fn take(&self, q: &Queue<'id>, peer: usize, packet: Packet, read: impl FnOnce() -> Done) -> Done {
        let slot = self.slot(peer, packet, false)?;
        let offer = inside("a wait for another card's packet", || self.passes.offers.take[peer].recv_timeout(START))
            .map_err(|e| Fault::refused(format!("waiting for {packet:?} from card {peer}: {e}")))?;
        if offer.packet != packet {
            return Err(Fault::refused(format!("card {peer} sent {:?}, expected {packet:?}", offer.packet)));
        }
        q.follow(offer.ready)?;
        read()?;
        offer.release.send(q.record(&slot.event)?)
            .map_err(|_| Fault::refused(format!("lost card {peer} releasing {packet:?}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_can_turn_around_and_loses_a_failed_peer() {
        let mut ends = passes(2).into_iter().map(Pair);
        let (a, b) = (ends.next().unwrap(), ends.next().unwrap());
        a.sent(31).unwrap();
        assert_eq!(b.receive().unwrap(), 31);
        b.sent(32).unwrap();
        assert_eq!(a.receive().unwrap(), 32);
        drop(b);
        assert!(a.sent(33).is_err());
        assert!(a.receive().is_err());
    }

    #[test]
    fn never_map_the_other_root_port() {
        for cards in [8, 12] {
            for i in 0..cards {
                let allowed: Vec<_> = (0..cards).filter(|&j| path(cards, i, j) != Path::Closed).collect();
                assert_eq!(allowed.len(), if cards == 12 && i < 8 { 5 } else { 4 });
                assert!(allowed.iter().all(|&j| i / 4 == j / 4 || i < 8 && j < 8 && i % 4 == j % 4));
            }
        }
    }

    #[test]
    fn parked_pass_and_wrong_bank() {
        let all = passes(12);
        all[0].sent(4, 3).unwrap();
        all[0].sent(4, 1).unwrap();
        all[4].receive(0, 3).unwrap();
        assert!(all[4].receive(0, 2).is_err());
        assert!(all[8].sent(0, 0).is_err());
        assert!(all[0].receive(8, 0).is_err());
    }
}

// Two different contexts. The consumer goes first. Until publication it
// cannot submit a wait. After publication it can submit one even though
// the producer is deliberately parked behind a closed device gate.
#[cfg(all(test, feature = "rail-trial"))]
#[test]
#[ignore = "two idle cards, CUDA_DEVICE_MAX_CONNECTIONS=32"]
fn late_sender() -> Done {
    use std::sync::atomic::AtomicBool;
    use crate::Machine;
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = &Machine::start(&STOP)?;
    let devices = &machine.cards()?;
    assert_eq!(devices.len(), 2);
    let mut all = passes(12);
    let (rx, tx) = (all.remove(4), all.remove(0));
    let (ready, started) = channel();
    let (taken, got) = channel();
    let packet = Packet::Stage { bank: 4096, bytes: 20484 };
    std::thread::scope(|s| {
        let receiver = s.spawn(move || machine.on(&devices[1].0, 4, move |card| {
            let wire = rx.connect(card)?;
            let q = card.queue(1, 0)?;
            ready.send(()).unwrap();
            wire.take(&q, 0, packet, || Ok(()))?;
            let end = q.tick()?;
            let limit = Duration::from_millis(30);
            assert_eq!(q.finish(limit).unwrap_err().what, What::Late { after: limit });
            assert!(q.passed() < end);
            taken.send(()).unwrap();
            q.finish(START)?;
            assert_eq!(q.passed(), end);
            // Spoil the address of the second transfer.
            let wrong = Packet::Stage { bank: 8192, bytes: 20484 };
            let fault = wire.take(&q, 0, wrong, || Ok(())).unwrap_err();
            assert!(fault.to_string().contains("8192"), "{fault}");
            Ok(())
        }));
        machine.on(&devices[0].0, 0, move |card| {
            let wire = tx.connect(card)?;
            let q = card.queue(1, 0)?;
            started.recv_timeout(START).unwrap();
            card.gated(&q, || {
                assert_eq!(got.recv_timeout(Duration::from_millis(30)), Err(RecvTimeoutError::Timeout));
                wire.put(&q, 4, packet, || Ok(()))?;
                got.recv_timeout(START).unwrap();
                wire.put(&q, 4, packet, || Ok(()))
            })
        })?;
        receiver.join().unwrap()
    })
}
