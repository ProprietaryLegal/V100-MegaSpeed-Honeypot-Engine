// SPDX-License-Identifier: Apache-2.0
//! The runner gives each card one Port before starting its thread. Exchange only
//! the descriptions of permanent card mappings. A Place never changes threads.

mod boards;
pub use boards::{Crossings, Packet, Passes};
use boards::Path;
use crate::driver::Access;
use crate::{At, Card, Done, Fault, Fill, Library, Orders, Place, Queue, Sort, What};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use units::LastRow;

const START: Duration = Duration::from_secs(60);
const PIECE: u64 = 65536;

#[derive(Clone, Copy)]
struct Block {
    device: i32,
    base: u64,
    bytes: u64,
    host: u64,
    span: u64,
    fill: Option<(u64, u64)>,
}

fn check_blocks(all: &[Block], span: u64, trial: bool) -> Done {
    for (rank, block) in all.iter().enumerate() {
        let Some((start, end)) = block.fill else { continue };
        if start >= end || end > span {
            return Err(Fault::refused(format!("rank {rank} host load {start}..{end} outside {span} bytes or empty")));
        }
        for (other, previous) in all[..rank].iter().enumerate() {
            if let Some((lo, hi)) = previous.fill && start < hi && lo < end {
                return Err(Fault::refused(format!("rank {other} host load {lo}..{hi} overlaps rank {rank} at {start}..{end}")));
            }
        }
    }
    if all.iter().enumerate().any(|(i,b)| {
        b.span != span || all[..i].iter().enumerate().any(|(j, a)| {
            let shared = trial && (i < 4) == (j < 4);
            (a.device == b.device) != shared || (a.base < b.base + b.bytes && b.base < a.base + a.bytes)
        })
    }) {
        return Err(Fault::refused("inconsistent host extent or duplicate device in peer group"));
    }
    Ok(())
}

/// Page ownership follows the rank that fills the bytes. Include the rail
/// prefix with the first writer. A page straddling two loads goes with the
/// later one. Even with gaps, each page gets registered exactly once.
fn registration(all: &[Block], rank: usize) -> std::ops::Range<u64> {
    let Some((at, _)) = all[rank].fill else { return 0..0 };
    let mut start = 0;
    let mut end = all[rank].span;
    for (other, _) in all.iter().filter_map(|block| block.fill) {
        if other < at {
            start = at & !4095;
        } else if other > at {
            end = end.min(other & !4095);
        }
    }
    start..end
}

fn pin_ranges(owned: std::ops::Range<u64>) -> impl Iterator<Item = std::ops::Range<u64>> {
    // One registration can hold the driver's lock against all other cards.
    // Bound that call without changing page ownership or card addresses.
    const GIB: usize = 1 << 30;
    let end = owned.end;
    owned.step_by(GIB).map(move |at| at..at + (end - at).min(GIB as u64))
}

// Each rank starts its own sequence, possibly between two GiB marks.
// Copies on any queue must respect the boundaries of all those sequences.
fn pin_ends(all: &[Block]) -> Vec<u64> {
    let mut ends: Vec<_> = (0..all.len()).flat_map(|rank| pin_ranges(registration(all, rank)))
        .map(|r| all[0].host + r.end).collect();
    ends.sort_unstable();
    ends
}

/// Each meeting is consumed once. A failed thread drops its senders, waking
/// the others even if it never got as far as opening its card.
struct Meeting<T> {
    give: Vec<Sender<T>>,
    take: Vec<Receiver<T>>,
}

impl<T: Copy> Meeting<T> {
    fn join(self, me: usize, mine: T, most: Duration) -> Done<Vec<T>> {
        let start = Instant::now();
        let gone = |rank| Fault::refused(format!("card {me} lost card {rank} at startup"));
        for (rank, to) in self.give.into_iter().enumerate() {
            to.send(mine).map_err(|_| gone(rank))?;
        }
        self.take
            .into_iter()
            .enumerate()
            .map(|(rank, from)| {
                from.recv_timeout(most.saturating_sub(start.elapsed())).map_err(|why| match why {
                    RecvTimeoutError::Disconnected => gone(rank),
                    RecvTimeoutError::Timeout => Fault::new(What::Late { after: most }),
                })
                .at(|| format!("card {me} waiting for card {rank}"))
            })
            .collect()
    }
}

fn meetings<T>(cards: usize) -> Vec<Meeting<T>> {
    let mut all: Vec<_> = (0..cards)
        .map(|_| Meeting {
            give: vec![],
            take: vec![],
        })
        .collect();
    for from in 0..cards {
        for to in 0..cards {
            let (give, take) = channel();
            all[from].give.push(give);
            all[to].take.push(take);
        }
    }
    all
}

pub struct Port {
    rank: usize,
    placement: Placement,
    blocks: Meeting<Block>,
    mapped: Meeting<()>,
    sent: Meeting<()>,
    checked: Meeting<()>,
    ready: Ready,
    passes: Option<Passes>,
}

impl Port {
    /// Its card waits for others that wait for rows from this drive.
    pub fn fed_by(mut self, row: &LastRow) -> Self {
        if let Some(passes) = &mut self.passes {
            passes.row = row.clone();
        }
        self
    }
}

/// Every rank can name every global ordinal. Unreachable ranks have empty
/// extents. Only actual mappings can satisfy a nonempty door argument.
pub struct Fabric<'id> {
    pub peers: Vec<Place<'id>>,
    pub ready: Ready,
    pub host: Option<Place<'id>>,
    pub passes: Option<Passes>,
}

/// Wait after the last graph was recorded and the startup queue drained,
/// before warming the first shape. The other cards may still be loading, from
/// a slower drive or behind other readers, so this wait has no clock of its
/// own: a card that fails wakes the others, and the program's time for a whole
/// start ends a load that hangs. Every wait after it has a clock. So whatever
/// only some of the cards have to wait for goes in `first`.
pub struct Ready {
    rank: usize,
    all: Arc<(Mutex<Loading>, Condvar)>,
}

enum Loading {
    Left(usize),
    Lost(usize),
    Complete,
}

impl Ready {
    pub fn wait(self, first: impl FnOnce() -> Done) -> Done {
        first()?;
        let (state, wake) = &*self.all;
        let mut loading = state.lock().expect("loading meeting");
        if let Loading::Left(left) = *loading {
            if left == 1 {
                *loading = Loading::Complete;
                wake.notify_all();
            } else {
                *loading = Loading::Left(left - 1);
            }
        }
        while matches!(*loading, Loading::Left(_)) {
            loading = wake.wait(loading).expect("loading meeting");
        }
        if let Loading::Lost(rank) = *loading {
            return Err(Fault::refused(format!("card {} lost card {rank} at startup", self.rank)));
        }
        Ok(())
    }
}

impl Drop for Ready {
    fn drop(&mut self) {
        // Only a failed loader can leave before the meeting ends. Wake everyone,
        // even when another rank is still reading its weights.
        let (state, wake) = &*self.all;
        let mut loading = state.lock().expect("loading meeting");
        if matches!(*loading, Loading::Left(_)) {
            *loading = Loading::Lost(self.rank);
            wake.notify_all();
        }
    }
}

#[derive(Clone, Copy)]
enum Placement {
    Physical,
    #[cfg(feature = "rail-trial")]
    Pair,
}

/// Exercise pipeline threads on exactly two physical devices. X and
/// the two later boards use separate streams in their primary contexts.
/// No production caller can select this placement.
#[cfg(feature = "rail-trial")]
pub fn on_pair(cards: usize) -> Done<Vec<Port>> {
    if !matches!(cards, 8 | 12) {
        return Err(Fault::refused("trial needs two or three groups of four"));
    }
    let mut ports = ports(cards)?;
    for port in &mut ports {
        port.placement = Placement::Pair;
    }
    Ok(ports)
}

/// One port per rank, in order. Two or four on a board, or two or three whole boards in pipeline order.
pub fn ports(cards: usize) -> Done<Vec<Port>> {
    if !matches!(cards, 2 | 4 | 8 | 12) {
        return Err(Fault::refused(format!("expected 2, 4, 8 or 12 cards, got {cards}")));
    }
    let mut ports = Vec::new();
    let mut passes = if cards > 4 { boards::passes(cards) } else { vec![] };
    let mut blocks = meetings(cards);
    let [mut mapped, mut sent, mut checked] = std::array::from_fn(|_| meetings::<()>(cards));
    let ready = Arc::new((Mutex::new(Loading::Left(cards)), Condvar::new()));
    for rank in (0..cards).rev() {
        ports.push(Port {
            rank,
            placement: Placement::Physical,
            blocks: blocks.pop().unwrap(),
            passes: passes.pop(),
            mapped: mapped.pop().unwrap(),
            sent: sent.pop().unwrap(),
            checked: checked.pop().unwrap(),
            ready: Ready {
                rank,
                all: Arc::clone(&ready),
            },
        });
    }
    ports.reverse();
    Ok(ports)
}

impl Port {
    #[cfg(feature = "rail-trial")]
    pub fn paired(&self) -> bool { matches!(self.placement, Placement::Pair) }

    /// Call on a fresh, entire block, before zeroing and loading it. The first
    /// page is scratch until every card has checked both directions.
    pub fn open<'id>(self, card: &Card<'id>, queue: &Queue<'id>, here: Place<'id>) -> Done<(Vec<Place<'id>>, Ready)> {
        let f = self.fabric(card, queue, here, 0)?;
        Ok((f.peers, f.ready))
    }

    /// A multi-board model shares one permanent host region. All parts
    /// describe the same region, including any disjoint mailbox slots.
    pub fn fabric<'id>(self, card: &Card<'id>, queue: &Queue<'id>, here: Place<'id>, span: u64) -> Done<Fabric<'id>> {
        self.fabric_for_load(card, queue, here, span, None)
    }

    fn check_span(&self, span: u64, load: bool) -> Done {
        if (self.passes.is_some() || load) != (span > 0) {
            return Err(Fault::refused(format!(
                "shared host extent {span} inconsistent with stages {} and host load {load}", self.passes.is_some()
            )));
        }
        Ok(())
    }

    /// Exchange the initial writers with the mappings. No rank can begin a
    /// load until everyone has declared which bytes they will write.
    pub fn fabric_for_load<'id>(
        self, card: &Card<'id>, queue: &Queue<'id>, here: Place<'id>, span: u64, fill: Option<std::ops::Range<u64>>,
    ) -> Done<Fabric<'id>> {
        let me = self.rank;
        let count = self.blocks.give.len();
        self.check_span(span, fill.is_some())?;
        let host = if span > 0 && me == 0 {
            if fill.is_some() {
                crate::memory::shared_pages(span)?
            } else {
                card.near(span.try_into().map_err(|_| Fault::refused("host extent too large"))?)?.place().address()
            }
        } else {
            0
        };
        let page = Sort::Card.page();
        if here.sort() != Sort::Card
            || here.bytes() < page
            || !here.bytes().is_multiple_of(page)
            || !here.address().is_multiple_of(page)
        {
            return Err(Fault::refused("peers need a whole fresh card mapping"));
        }
        let mine = Block {
            device: card.device,
            base: here.address(),
            bytes: here.bytes(),
            host,
            span,
            fill: fill.map(|r| (r.start, r.end)),
        };
        let all = self.blocks.join(me, mine, START)?;
        let trial = match self.placement {
            Placement::Physical => false,
            #[cfg(feature = "rail-trial")]
            Placement::Pair => true,
        };
        check_blocks(&all, span, trial)?;
        if all[0].fill.is_some() {
            for pages in pin_ranges(registration(&all, me)) {
                crate::memory::pin_shared(card.driver, all[0].host + pages.start, pages.end - pages.start)
                    .at(|| format!("rank {me} registering shared host pages {pages:?}"))?;
            }
        }
        let shared = (span != 0).then(|| {
            // The map and this small index both live for the process.
            let ends = if all[0].fill.is_some() { pin_ends(&all).leak() } else { &[][..] };
            Place::shared(all[0].host, span, ends)
        });
        let driver = Library::open("libcuda.so.1")?;
        let mut peers = Vec::new();
        for (rank, other) in all.into_iter().enumerate() {
            if rank == me {
                peers.push(here);
            } else if boards::path(count, me, rank) == Path::Closed {
                peers.push(here.part(0, 0).unwrap());
            } else if trial && other.device == mine.device {
                // This is already mapped on the same physical device.
                peers.push(Place::new(other.base, other.bytes, Sort::Card));
            } else {
                let local = trial || boards::path(count, me, rank) == Path::Local;
                if !local {
                    boards::switch(card, other.device).at(|| format!("cards {rank} and {me}"))?;
                }
                grant(card, &driver, mine, other, local).at(|| format!("card {rank} accessing card {me}"))?;
                peers.push(Place::new(other.base, other.bytes, Sort::Card));
            }
        }

        // Each sender owns a separate 64 KiB strip at each destination.
        let strip = |block: Place<'id>, n: usize| block.part(n as u64 * PIECE, PIECE).unwrap();
        let host = card.host_block(PIECE as usize)?;
        // SAFETY: fresh, private staging block. Only the queue below will use it.
        for (i, word) in unsafe { host.bytes() }.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            word.copy_from_slice(&pattern(me, i).to_le_bytes());
        }
        queue.copy(strip(here, me), host.place())?;
        queue.finish(START)?;
        self.mapped.join(me, (), START)?;
        for (rank, &peer) in peers.iter().enumerate().filter(|(rank, p)| *rank != me && p.bytes() != 0) {
            queue
                .copy(strip(peer, me), strip(here, me))
                .and_then(|()| queue.finish(START))
                .at(|| format!("card {me} writing card {rank}"))?;
        }
        self.sent.join(me, (), START)?;
        for (rank, &peer) in peers.iter().enumerate().filter(|(rank, p)| *rank != me && p.bytes() != 0) {
            let pulled = strip(here, peers.len());
            queue
                .copy(pulled, strip(peer, rank))
                .and_then(|()| queue.finish(START))
                .at(|| format!("card {me} reading card {rank}"))?;
            for (way, from) in [("push", strip(here, rank)), ("pull", pulled)] {
                queue
                    .copy(host.place(), from)
                    .and_then(|()| queue.finish(START))
                    .at(|| format!("{way} from card {rank} to card {me}"))?;
                // SAFETY: the copy finished, only this thread uses the staging block.
                verify(unsafe { host.bytes() }, rank, me, way)?;
            }
        }
        self.checked.join(me, (), START)?;
        queue.fill(here.part(0, page).unwrap(), Fill::Bytes(0))?;
        queue.finish(START)?;
        Ok(Fabric { peers, ready: self.ready, host: shared, passes: self.passes })
    }
}

fn grant(card: &Card<'_>, library: &Library, mine: Block, other: Block, local: bool) -> Done {
    if mine.device == other.device || (mine.base < other.base + other.bytes && other.base < mine.base + mine.bytes) {
        return Err(Fault::refused("duplicate device or overlapping peer blocks"));
    }
    type Attribute = unsafe extern "C" fn(*mut i32, i32, i32, i32) -> i32;
    const ACCESS: i32 = 2;
    const NATIVE_ATOMICS: i32 = 3;
    // SAFETY: signature and attribute numbers from CUDA 12.8 cuda.h. Both
    // devices were opened by this Machine. The output is one writable int.
    let attribute = unsafe { library.entry::<Attribute>("cuDeviceGetP2PAttribute")? };
    for (key, name) in [(ACCESS, "peer access"), (NATIVE_ATOMICS, "native peer atomics")] {
        if key == NATIVE_ATOMICS && !local { continue; }
        let mut value = 0;
        // SAFETY: as above. This is the direction that the permission below grants.
        let code = unsafe { attribute(&mut value, key, other.device, mine.device) };
        if code != 0 {
            return Err(card.driver.fault("cuDeviceGetP2PAttribute", code));
        }
        if value != 1 {
            return Err(Fault::refused(format!("no {name}")));
        }
    }
    let permission = Access {
        place: 1,
        id: other.device,
        allowed: 3,
    };
    // SAFETY: Space::lay has already mapped these pages in the process.
    // cuMemSetAccess adds a device to that mapping at its existing address.
    unsafe { card.driver.allow(mine.base, mine.bytes as usize, &permission, 1) }
}

fn pattern(rank: usize, offset: usize) -> u32 {
    (1 + ((rank as u32) << 16) + offset as u32).wrapping_mul(0x9e37_79b1)
}

fn verify(bytes: &[u8], from: usize, to: usize, way: &str) -> Done {
    if bytes.len() != PIECE as usize {
        return Err(Fault::refused(format!("short {way} from card {from} to card {to}")));
    }
    for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        if *word != pattern(from, i).to_le_bytes() {
            return Err(Fault::refused(format!("{way} from card {from} to card {to}, wrong word {i}")));
        }
    }
    Ok(())
}

/// Check the first 16 bytes of the local box copied to the host after each round.
pub fn check(rank: usize, header: &[u8]) -> Done {
    let header: &[u8; 16] = header.try_into().map_err(|_| Fault::refused("missing peer status"))?;
    let fault = u32::from_le_bytes(header[0..4].try_into().unwrap());
    if fault == 0 {
        return Ok(());
    }
    // These faults belong to the local expert table. The low bits do not name a peer.
    let local = match fault {
        22 => Some("invalid expert number"),
        23 => Some("invalid expert tile height"),
        26 => Some("expert placement is inconsistent"),
        27 => Some("expert admission failed"),
        _ => None,
    };
    if let Some(why) = local {
        return Err(Fault::refused(format!("card {rank}: {why}")));
    }
    if fault >= 256 {
        let detail = u32::from_le_bytes(header[4..8].try_into().unwrap());
        let peer = detail & 15;
        let why = match fault {
            256 => "rail timed out",
            257 => "wrong chunk or header",
            258 => "rail CRC32C mismatch",
            259 => "wrong receipt piece",
            260 => "partner rejected the rail",
            261 => "rail rows outside the slot",
            _ => "bad rail status",
        };
        let mut message = format!("card {rank} and card {peer}: {why}");
        if detail >> 31 == 1 {
            let (bank, tag) = (detail >> 16 & 3, detail >> 4 & 0x7ff);
            message.push_str(&format!(", bank {bank} tag {tag}"));
        }
        return Err(Fault::refused(message));
    }
    let peer = rank / 4 * 4 + (fault & 3) as usize;
    let failed = u64::from_le_bytes(header[8..16].try_into().unwrap()).saturating_add(1);
    let why = match fault >> 2 {
        1 => "timed out",
        2 => "exchange differs",
        _ => "bad peer status",
    };
    Err(Fault::refused(format!("card {rank} and card {peer}, exchange {failed}: {why}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_board_host_experts_need_no_stage_rails() {
        let bytes = 40 * 384 * 4 * 4_700_160u64;
        for port in ports(4).unwrap() {
            assert!(port.passes.is_none());
            port.check_span(bytes, true).unwrap();
            port.check_span(0, false).unwrap();
            assert!(port.check_span(bytes, false).is_err());
            assert!(port.check_span(0, true).is_err());
        }
    }

    #[test]
    fn shared_pins_cover_the_four_and_eight_card_maps_in_gib_or_less() {
        let experts = 40 * 384 * 4 * 4_700_160u64;
        for (ranks, rails) in [(4, 0), (8, 1_481_044_480u64.next_multiple_of(4096))] {
            let chunk = experts / ranks;
            let mut at = 0;
            for rank in 0..ranks {
                let stop = rails + (rank + 1) * chunk;
                let start = if rank == 0 { 0 } else { rails + rank * chunk };
                for pages in pin_ranges(start..stop) {
                    assert_eq!(pages.start, at);
                    assert!(!pages.is_empty() && pages.end - pages.start <= 1 << 30, "{pages:?}");
                    assert!(pages.end.is_multiple_of(4096));
                    at = pages.end;
                }
                assert_eq!(at, stop);
            }
            assert_eq!(at, rails + experts);
        }
        assert!(pin_ranges(0..0).next().is_none());
    }

    #[test]
    fn disjoint_host_loads_before_any_rank_fills() {
        // Eight TP4 ranks, 20 layers apiece, 384 quarters of 4,700,160 bytes.
        let first = 1_481_044_480u64.next_multiple_of(4096);
        let bytes = 20 * 384 * 4_700_160u64;
        let span = first + 8 * bytes;
        let mut team: [Block; 8] = std::array::from_fn(|rank| {
            let at = first + rank as u64 * bytes;
            Block { device: rank as i32, base: 0x1000_0000_0000 + ((rank as u64) << 40),
                bytes: 32 << 30, host: 0, span, fill: Some((at, at + bytes)) }
        });
        check_blocks(&team, span, false).unwrap();
        let pins = pin_ends(&team);
        assert!(pins.contains(&76_896_731_136));
        assert!(pins.contains(&(1 << 30)));
        assert_eq!(pins.last(), Some(&span));
        assert!(pins.windows(2).all(|p| p[0] < p[1] && p[1] - p[0] <= 1 << 30));
        let mut end = 0;
        for rank in 0..8 {
            let pages = registration(&team, rank);
            assert_eq!(pages.start, end);
            assert_eq!(pages.end, first + (rank as u64 + 1) * bytes);
            assert!(pages.end.is_multiple_of(4096));
            end = pages.end;
        }
        assert_eq!(end, span);
        team[7].fill = Some((span - bytes - 1, span));
        let why = check_blocks(&team, span, false).unwrap_err().to_string();
        assert!(why.contains("host") && why.contains("rank 6") && why.contains("rank 7"), "{why}");
        for bad in [(span, span + 1), (span, span), (span, first)] {
            team[7].fill = Some(bad);
            let why = check_blocks(&team, span, false).unwrap_err().to_string();
            assert!(why.contains("host") && why.contains("rank 7"), "{why}");
        }
        team[7].fill = None;
        check_blocks(&team, span, false).unwrap();
    }

    #[test]
    fn a_slow_first_loader_cannot_hide_a_later_failure() {
        let mut team = ports(12).unwrap();
        let failed = team.pop().unwrap();
        let waiter = team.pop().unwrap().ready;
        let (send, receive) = channel();
        let thread = std::thread::spawn(move || send.send(waiter.wait(|| Ok(()))).unwrap());
        // Leave rank zero loading throughout. Rank ten must hear about eleven independently.
        std::thread::sleep(Duration::from_millis(50));
        drop(failed);
        let result = receive.recv_timeout(Duration::from_secs(1));
        drop(team);
        thread.join().unwrap();
        let why = result.expect("still waiting for rank zero").unwrap_err().to_string();
        assert!(why.contains("card 10 lost card 11"), "{why}");
    }

    #[test]
    fn a_loading_card_is_waited_for_and_a_failed_one_wakes_the_others() {
        const STEP: Duration = Duration::from_millis(50);
        let two = || <[Meeting<()>; 2]>::try_from(meetings(2)).unwrap_or_else(|_| panic!("two cards"));
        // a step of the exchange has its clock
        let [first, _second] = two();
        let late = first.join(0, (), STEP).unwrap_err().to_string();
        assert!(late.contains("card 0 waiting for card 1") && late.contains("not done after"), "{late}");
        // the load has none, however much longer it takes
        let pair = || <[Port; 2]>::try_from(ports(2).unwrap()).unwrap_or_else(|_| panic!("two ports"));
        let [first, second] = pair();
        let loads = std::thread::spawn(move || {
            std::thread::sleep(4 * STEP);
            second.ready.wait(|| Ok(()))
        });
        first.ready.wait(|| Ok(())).unwrap();
        loads.join().unwrap().unwrap();
        // nor has what only one card waits for on the host: nobody goes on without it
        let [first, second] = pair();
        let there = Arc::new(Mutex::new(false));
        let tables = Arc::clone(&there);
        let loads = std::thread::spawn(move || {
            second.ready.wait(|| {
                std::thread::sleep(4 * STEP);
                *tables.lock().unwrap() = true;
                Ok(())
            })
        });
        first.ready.wait(|| Ok(())).unwrap();
        assert!(*there.lock().unwrap(), "card 0 went on without card 1's tables");
        loads.join().unwrap().unwrap();
        let [first, second] = pair();
        let fails = std::thread::spawn(move || second.ready.wait(|| Err(Fault::refused("no tables"))));
        let gone = first.ready.wait(|| Ok(())).unwrap_err().to_string();
        assert!(gone.contains("card 0 lost card 1"), "{gone}");
        assert!(fails.join().unwrap().unwrap_err().to_string().contains("no tables"));
        // and whoever fails while it loads never comes, but is missed at once
        let [first, second] = pair();
        let fails = std::thread::spawn(move || {
            std::thread::sleep(STEP);
            drop(second);
        });
        let gone = first.ready.wait(|| Ok(())).unwrap_err().to_string();
        assert!(gone.contains("card 0 lost card 1"), "{gone}");
        fails.join().unwrap();
    }

    #[test]
    fn a_bad_direction_names_both_ends() {
        assert!(ports(3).is_err());
        for why in ["push", "pull"] {
            let text = verify(&vec![0; PIECE as usize], 3, 1, why).unwrap_err().to_string();
            assert!(text.contains("card 3 to card 1") && text.contains(why));
        }
        assert!(check(0, &[]).is_err());
        for (word, why) in [(7, "timed out"), (11, "exchange differs")] {
            let mut header = [0; 16];
            header[0] = word;
            header[8] = 32;
            let text = check(1, &header).unwrap_err().to_string();
            assert!(text.contains("card 1 and card 3, exchange 33") && text.contains(why));
        }
    }
}
