// SPDX-License-Identifier: Apache-2.0
//! Permission to map a second board is restricted to the matched X-Y
//! pair under a switch. P can only see the shared host mapping.
use super::*;
use std::{ffi::CStr, path::PathBuf};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Path {
    Local,
    Switch,
    Closed,
}

pub fn path(cards: usize, a: usize, b: usize) -> Path {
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
    offers: Meeting<Offer<Recorded>>,
    records: Meeting<Recorded>,
    boundary: Meeting<()>,
    pub(super) row: LastRow,
}

/// `limit` counts from `start`, or from the last row that came from a drive after it: the other card's thread may wait for those.
fn wait<T>(rx: &Receiver<T>, row: &LastRow, start: Instant, limit: Duration) -> Result<T, RecvTimeoutError> {
    loop {
        match rx.recv_timeout(limit.saturating_sub(start.max(row.at()).elapsed())) {
            Err(RecvTimeoutError::Timeout) if start.max(row.at()).elapsed() < limit => (),
            result => return result,
        }
    }
}

pub(super) fn passes(cards: usize) -> Vec<Passes> {
    let mail = meetings(cards).into_iter().zip(meetings(cards));
    let events = meetings(cards).into_iter().zip(meetings(cards));
    mail.zip(events).enumerate()
        .map(|(rank, ((arrivals, boundary), (offers, records)))| Passes { rank, arrivals, boundary, offers, records, row: LastRow::default() })
        .collect()
}

impl Passes {
    pub fn rank(&self) -> usize { self.rank }

    pub fn ranks(&self) -> usize { self.arrivals.take.len() }

    pub fn sent(&self, to: usize, bank: u64) -> Done {
        if !units::may_send(self.ranks(), units::Wire::Stage, self.rank, to) {
            return Err(Fault::refused(format!("invalid outgoing rail {} to {to}", self.rank)));
        }
        self.arrivals.give[to].send(bank).map_err(|_| Fault::refused(format!("lost card {to} on pass send")))
    }

    pub fn receive(&self, from: usize, bank: u64) -> Done {
        if !units::may_send(self.ranks(), units::Wire::Stage, from, self.rank) {
            return Err(Fault::refused(format!("invalid incoming rail {from} to {}", self.rank)));
        }
        let got = self.take(from)?;
        if got != bank {
            return Err(Fault::refused(format!("card {from} sent bank {got}, expected {bank}")));
        }
        Ok(())
    }

    fn take(&self, from: usize) -> Done<u64> {
        inside("a wait for another card's pass", || wait(&self.arrivals.take[from], &self.row, Instant::now(), START))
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
            inside("a wait for all cards at a pass's end", || wait(rx, &self.row, at, START))
                .map_err(|e| Fault::refused(format!("waiting for card {i} at pass boundary: {e}")))?;
        }
        Ok(())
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

    pub fn wire(self) -> units::Wire {
        match self {
            Self::Stage { .. } => units::Wire::Stage,
            Self::Shuttle { .. } => units::Wire::Shuttle,
        }
    }
}

/// One startup bank and three parked chunks for a stage, plus
/// the three rotating questions or answers on the X/P edge.
const SLOTS: usize = 7;

struct Offer<E> {
    packet: Packet,
    ready: E,
    release: Sender<E>,
}

struct Pending<E> {
    piece: u64,
    release: Receiver<E>,
}

struct SlotState<E> {
    key: Cell<Option<(usize, u64)>>,
    pending: RefCell<Option<Pending<E>>>,
}

impl<E> SlotState<E> {
    fn empty() -> Self {
        Self { key: Cell::new(None), pending: RefCell::new(None) }
    }
}

struct WireCore<E> {
    out: [SlotState<E>; SLOTS],
    incoming: [SlotState<E>; SLOTS],
    piece: u64,
}

struct Link<'a, E> {
    rank: usize,
    offers: &'a Meeting<Offer<E>>,
    row: &'a LastRow,
    limit: Duration,
}

impl<E> WireCore<E> {
    fn new() -> Self {
        Self {
            out: std::array::from_fn(|_| SlotState::empty()),
            incoming: std::array::from_fn(|_| SlotState::empty()),
            piece: 0,
        }
    }

    fn slot_index(&self, cards: usize, rank: usize, peer: usize, packet: Packet, sending: bool) -> Done<usize> {
        check_pass(cards, rank, peer, packet, sending)?;
        let slots = if sending { &self.out } else { &self.incoming };
        let key = Some((peer, packet.bank()));
        if let Some(index) = slots.iter().position(|s| s.key.get() == key) {
            return Ok(index);
        }
        let index = slots.iter().position(|s| s.key.get().is_none())
            .ok_or_else(|| Fault::refused(format!("too many banks on card {rank} at {packet:?}")))?;
        slots[index].key.set(key);
        Ok(index)
    }

    fn begin(&mut self, piece: u64) {
        self.piece = piece;
    }

    fn through(&self, row: &LastRow, limit: Duration, piece: u64, mut follow: impl FnMut(E) -> Done) -> Done {
        let start = Instant::now();
        for slot in &self.out {
            if let Some(pending) = slot.pending.borrow_mut().take_if(|p| p.piece <= piece) {
                let (peer, bank) = slot.key.get().expect("pending bank");
                let released = inside("a wait for the last release of a rail", || wait(&pending.release, row, start, limit))
                    .map_err(|e| Fault::refused(format!("card {peer} never released bank {bank} for piece {}: {e}", pending.piece)))?;
                follow(released)?;
            }
        }
        Ok(())
    }

    fn drain(&self, row: &LastRow, limit: Duration, follow: impl FnMut(E) -> Done) -> Done {
        self.through(row, limit, self.piece, follow)
    }

    fn put(
        &self,
        link: Link<'_, E>,
        peer: usize,
        packet: Packet,
        mut follow: impl FnMut(E) -> Done,
        write: impl FnOnce(usize) -> Done<E>,
    ) -> Done {
        let index = self.slot_index(link.offers.take.len(), link.rank, peer, packet, true)?;
        let slot = &self.out[index];
        if let Some(pending) = slot.pending.take() {
            let released = inside("a wait for the release of a rail", || wait(&pending.release, link.row, Instant::now(), link.limit))
                .map_err(|e| Fault::refused(format!("card {peer} did not release {packet:?}: {e}")))?;
            follow(released)?;
        }
        let ready = write(index)?;
        let (release, rx) = channel();
        link.offers.give[peer].send(Offer { packet, ready, release })
            .map_err(|_| Fault::refused(format!("lost card {peer} sending {packet:?}")))?;
        slot.pending.replace(Some(Pending { piece: self.piece, release: rx }));
        Ok(())
    }

    fn take(
        &self,
        link: Link<'_, E>,
        peer: usize,
        packet: Packet,
        mut follow: impl FnMut(E) -> Done,
        read: impl FnOnce(usize) -> Done<E>,
    ) -> Done {
        let index = self.slot_index(link.offers.take.len(), link.rank, peer, packet, false)?;
        let offer = inside("a wait for another card's packet", || wait(&link.offers.take[peer], link.row, Instant::now(), link.limit))
            .map_err(|e| Fault::refused(format!("waiting for {packet:?} from card {peer}: {e}")))?;
        if offer.packet != packet {
            return Err(Fault::refused(format!("card {peer} sent {:?}, expected {packet:?}", offer.packet)));
        }
        follow(offer.ready)?;
        let released = read(index)?;
        offer.release.send(released)
            .map_err(|_| Fault::refused(format!("lost card {peer} releasing {packet:?}")))
    }

    fn used_slots(&self, sending: bool) -> usize {
        let slots = if sending { &self.out } else { &self.incoming };
        slots.iter().filter(|s| s.key.get().is_some()).count()
    }
}

/// Pure host-side wire endpoint sharing the exact slot-table, FIFO offer,
/// and release/drain protocol of [`Crossings`] without needing CUDA events.
pub struct Wire {
    rank: usize,
    offers: Meeting<Offer<()>>,
    row: LastRow,
    limit: Duration,
    core: WireCore<()>,
}

pub fn wires(cards: usize, limit: Duration) -> Vec<Wire> {
    meetings(cards)
        .into_iter()
        .enumerate()
        .map(|(rank, offers)| Wire { rank, offers, row: LastRow::default(), limit, core: WireCore::new() })
        .collect()
}

impl Wire {
    pub fn rank(&self) -> usize { self.rank }

    pub fn begin(&mut self, piece: u64) {
        self.core.begin(piece);
    }

    pub fn put(&self, peer: usize, packet: Packet) -> Done {
        let link = Link { rank: self.rank, offers: &self.offers, row: &self.row, limit: self.limit };
        self.core.put(link, peer, packet, |_| Ok(()), |_| Ok(()))
    }

    pub fn take(&self, peer: usize, packet: Packet) -> Done {
        let link = Link { rank: self.rank, offers: &self.offers, row: &self.row, limit: self.limit };
        self.core.take(link, peer, packet, |_| Ok(()), |_| Ok(()))
    }

    pub fn through(&self, piece: u64) -> Done {
        self.core.through(&self.row, self.limit, piece, |_| Ok(()))
    }

    pub fn drain(&self) -> Done {
        self.core.drain(&self.row, self.limit, |_| Ok(()))
    }

    pub fn used_slots(&self, sending: bool) -> usize {
        self.core.used_slots(sending)
    }
}

pub struct Crossings<'id> {
    pub passes: Passes,
    core: WireCore<Recorded>,
    out: Vec<Event<'id>>,
    incoming: Vec<Event<'id>>,
    join: [Event<'id>; 2],
    next: Cell<usize>,
}

impl Passes {
    pub fn connect<'id>(self, card: &Card<'id>) -> Done<Crossings<'id>> {
        let events = || (0..SLOTS).map(|_| card.event()).collect::<Done<_>>();
        Ok(Crossings {
            passes: self,
            core: WireCore::new(),
            out: events()?,
            incoming: events()?,
            join: [card.event()?, card.event()?],
            next: Cell::new(0),
        })
    }
}

pub fn check_pass(cards: usize, rank: usize, peer: usize, packet: Packet, sending: bool) -> Done {
    let (a, b) = if sending { (rank, peer) } else { (peer, rank) };
    if !units::may_send(cards, packet.wire(), a, b) {
        return Err(Fault::refused(format!("invalid pass {a} to {b} for {packet:?}")));
    }
    Ok(())
}

impl<'id> Crossings<'id> {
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
            let record = inside("a wait for all cards before the receipts", || wait(rx, &self.passes.row, start, START))
                .map_err(|e| Fault::refused(format!("waiting for card {peer} before receipt: {e}")))?;
            q.follow(record)?;
        }
        self.next.set(1 - index);
        Ok(())
    }

    /// Piece numbers increase in issue order. Startup is piece zero.
    pub fn begin(&mut self, piece: u64) {
        self.core.begin(piece);
    }

    /// At a drained pipeline there must be a reader for every published
    /// bank, including the last use of banks that will never rotate again.
    pub fn drain(&self, out: &Queue<'id>) -> Done {
        self.core.drain(&self.passes.row, START, |released| out.follow(released))
    }

    /// A whole read may return before the next one has a reader. Confirm
    /// its own releases and any earlier parts. Reused banks have already
    /// consumed their previous release in put.
    pub fn through(&self, out: &Queue<'id>, piece: u64) -> Done {
        self.core.through(&self.passes.row, START, piece, |released| out.follow(released))
    }

    /// One receipt per publication. Re-recording ready requires the reader's
    /// release, which it records only AFTER submitting its wait on ready.
    pub fn put(&self, q: &Queue<'id>, peer: usize, packet: Packet, write: impl FnOnce() -> Done) -> Done {
        let link = Link { rank: self.passes.rank, offers: &self.passes.offers, row: &self.passes.row, limit: START };
        self.core.put(
            link, peer, packet,
            |released| q.follow(released),
            |slot| { write()?; q.record(&self.out[slot]) },
        )
    }

    /// Receiving the next publication proves the previous release was
    /// already waited on. No host needs to poll either device.
    pub fn take(&self, q: &Queue<'id>, peer: usize, packet: Packet, read: impl FnOnce() -> Done) -> Done {
        let link = Link { rank: self.passes.rank, offers: &self.passes.offers, row: &self.passes.row, limit: START };
        self.core.take(
            link, peer, packet,
            |ready| q.follow(ready),
            |slot| { read()?; q.record(&self.incoming[slot]) },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

#[cfg(test)]
#[test]
fn a_wait_for_another_card_goes_on_while_rows_come_from_a_drive() {
    const LIMIT: Duration = Duration::from_millis(200);
    let row = LastRow::default();
    let (tx, rx) = channel();
    let mut start = Instant::now();
    assert_eq!(wait(&rx, &row, start, LIMIT), Err(RecvTimeoutError::Timeout), "no row and no packet");
    assert!((LIMIT..LIMIT * 2).contains(&start.elapsed()), "{:?}", start.elapsed());
    std::thread::scope(|s| {
        for sends in [true, false] {
            start = Instant::now();
            let (row, tx) = (&row, tx.clone());
            let drive = s.spawn(move || {
                for _ in 0..50 {
                    std::thread::sleep(LIMIT / 10);
                    row.came();
                }
                if sends { tx.send(()).unwrap(); }
            });
            let got = wait(&rx, row, start, LIMIT);
            let (whole, after) = (start.elapsed(), row.at().elapsed());
            drive.join().unwrap();
            assert!(whole > LIMIT * 5, "{whole:?}");
            if sends {
                assert_eq!(got, Ok(()));
            } else {
                assert_eq!(got, Err(RecvTimeoutError::Timeout), "a card that hangs");
                assert!((LIMIT..LIMIT * 2).contains(&after), "found {after:?} after the last row");
            }
        }
    });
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
