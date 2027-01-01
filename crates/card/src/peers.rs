// SPDX-License-Identifier: Apache-2.0
//! The runner gives each card one Port before starting its thread. Exchange only
//! the descriptions of permanent card mappings. A Place never changes threads.

mod boards;
pub use boards::{Crossings, Packet, Passes, Path, Wire, check_pass, path, wires};
use crate::memory::{self, Reach};
use crate::driver::Access;
use crate::{At, Card, Done, Fault, Fill, Library, Orders, Place, Queue, Sort, What};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use units::LastRow;

const START: Duration = Duration::from_secs(60);
const PIECE: u64 = 65536;

pub fn check_span(staged: bool, span: u64, load: bool) -> Done {
    if (staged || load) != (span > 0) {
        return Err(Fault::refused(format!(
            "shared host extent {span} inconsistent with stages {staged} and host load {load}"
        )));
    }
    Ok(())
}

/// What a rank fills of the host memory that all of them share.
pub struct Load {
    pub range: std::ops::Range<u64>,
    /// Of the range, what no other card reads. Either every rank has such a part, or none.
    pub alone: Option<std::ops::Range<u64>>,
    /// Of the range, what only this rank and one named partner rank read.
    pub partner: Option<(std::ops::Range<u64>, usize)>,
    /// The range from its start on, part after part: how many bytes, and in which of the host's memories, by turns if there are several. None: anywhere.
    pub homes: Vec<(u64, Vec<u32>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    All,
    Alone,
    Pair(usize),
}

#[derive(Clone, Copy)]
pub struct Block {
    pub device: i32,
    pub base: u64,
    pub bytes: u64,
    pub host: u64,
    pub span: u64,
    pub fill: Option<(u64, u64)>,
    pub alone: Option<(u64, u64)>,
    pub partner: Option<(u64, u64, usize)>,
}

pub fn check_blocks(all: &[Block], span: u64, trial: bool) -> Done {
    for (rank, block) in all.iter().enumerate() {
        let Some((start, end)) = block.fill else { continue };
        if start >= end || end > span {
            return Err(Fault::refused(format!("rank {rank} host load {start}..{end} outside {span} bytes or empty")));
        }
        if block.alone.is_some_and(|(from, to)| from < start || to > end || from > to) {
            return Err(Fault::refused(format!("rank {rank} is alone with {:?}, which is not in its host load {start}..{end}", block.alone)));
        }
        if let Some((from, to, peer)) = block.partner {
            if from < start || to > end || from > to || peer >= all.len() || peer == rank {
                return Err(Fault::refused(format!("rank {rank} partner range {from}..{to} for peer {peer} invalid in {start}..{end}")));
            }
            if block.alone.is_some_and(|(af, at)| af < to && from < at) {
                return Err(Fault::refused(format!("rank {rank} partner range {from}..{to} overlaps alone {:?}", block.alone)));
            }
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
    if all.iter().any(|block| block.alone.is_some() != all[0].alone.is_some()) {
        return Err(Fault::refused("some ranks have host memory of their own and others have none"));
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

/// What a rank brings of the host's memory, piece by piece, and which cards see each piece.
pub fn pins(all: &[Block], rank: usize) -> Vec<(std::ops::Range<u64>, Scope)> {
    // One call can hold the driver's lock against all other cards.
    // Bound it without changing page ownership or card addresses.
    const GIB: usize = 1 << 30;
    let owned = registration(all, rank);
    let mut special: Vec<(u64, u64, Scope)> = Vec::new();
    if let Some((from, to)) = all[rank].alone {
        special.push((from, to, Scope::Alone));
    }
    if let Some((from, to, peer)) = all[rank].partner {
        special.push((from, to, Scope::Pair(peer)));
    }
    special.sort_by_key(|&(from, _, _)| from);
    let mut spans = Vec::new();
    let mut cursor = owned.start;
    for (from, to, scope) in special {
        if cursor < from {
            spans.push((cursor..from, Scope::All));
        }
        if from < to {
            spans.push((from..to, scope));
        }
        cursor = to;
    }
    if cursor < owned.end {
        spans.push((cursor..owned.end, Scope::All));
    }
    spans
        .into_iter()
        .flat_map(|(part, scope)| part.clone().step_by(GIB).map(move |at| (at..at + (part.end - at).min(GIB as u64), scope)))
        .collect()
}

/// The memory of the host in which each of a rank's pieces is to lie.
pub fn nodes(pieces: &[(std::ops::Range<u64>, Scope)], load: &Load) -> Done<Vec<Option<u32>>> {
    let mut homes = load.homes.iter().scan(load.range.start, |from, (bytes, nodes)| {
        *from += bytes;
        Some((*from - bytes..*from, nodes))
    }).collect::<Vec<_>>();
    if homes.last().is_none_or(|(part, _)| part.end != load.range.end) {
        return Err(Fault::refused(format!("homes for {:?} and not for {:?}", homes.iter().map(|(part, _)| part).collect::<Vec<_>>(), load.range)));
    }
    homes.retain(|(part, _)| !part.is_empty());
    pieces.iter().enumerate().map(|(n, (piece, _))| {
        let (_, nodes) = homes.iter().find(|(part, _)| part.start <= piece.start && piece.end <= part.end)
            .ok_or_else(|| Fault::refused(format!("host memory {piece:?} lies in two homes")))?;
        Ok((!nodes.is_empty()).then(|| nodes[n % nodes.len()]))
    }).collect()
}

// Each rank starts its own sequence, possibly between two GiB marks.
// Copies on any queue must respect the boundaries of all those sequences.
pub fn pin_ends(all: &[Block]) -> Vec<u64> {
    let mut ends: Vec<_> = (0..all.len()).flat_map(|rank| pins(all, rank)).map(|(part, _)| all[0].host + part.end).collect();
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
        check_span(self.passes.is_some(), span, load)
    }

    /// Exchange the initial writers with the mappings. No rank can begin a
    /// load until everyone has declared which bytes they will write. What stands there before is nothing that anybody may read.
    pub fn fabric_for_load<'id>(self, card: &Card<'id>, queue: &Queue<'id>, here: Place<'id>, span: u64, load: Option<Load>) -> Done<Fabric<'id>> {
        let me = self.rank;
        let count = self.blocks.give.len();
        self.check_span(span, load.is_some())?;
        let host = match &load {
            _ if span == 0 || me != 0 => 0,
            None => card.near(span.try_into().map_err(|_| Fault::refused("host extent too large"))?)?.place().address(),
            Some(Load { alone: None, .. }) => memory::shared_pages(span)?,
            Some(Load { alone: Some(_), .. }) => memory::host_space(card.driver, span)?,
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
            fill: load.as_ref().map(|load| (load.range.start, load.range.end)),
            alone: load.as_ref().and_then(|load| load.alone.as_ref()).map(|r| (r.start, r.end)),
            partner: load.as_ref().and_then(|load| load.partner.as_ref()).map(|(r, p)| (r.start, r.end, *p)),
        };
        let all = self.blocks.join(me, mine, START)?;
        let trial = match self.placement {
            Placement::Physical => false,
            #[cfg(feature = "rail-trial")]
            Placement::Pair => true,
        };
        check_blocks(&all, span, trial)?;
        if let Some(load) = &load {
            bring(card, &all, me, load).at(|| format!("rank {me} and its part of the shared host memory"))?;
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

/// This rank's part of the host memory that all share: pinned, seen by the cards that are to read it, and where it is to lie.
fn bring(card: &Card<'_>, all: &[Block], me: usize, load: &Load) -> Done {
    let host = all[0].host;
    let pieces = pins(all, me);
    if load.alone.is_some() || load.partner.is_some() {
        let everybody: Vec<_> = all.iter().map(|block| block.device).collect();
        for ((piece, scope), node) in pieces.iter().zip(nodes(&pieces, load)?) {
            let pair;
            let readers: &[i32] = match *scope {
                Scope::All => &everybody,
                Scope::Alone => &everybody[me..=me],
                Scope::Pair(peer) => {
                    pair = [everybody[me], everybody[peer]];
                    &pair
                }
            };
            memory::make(card.driver, host + piece.start, piece.end - piece.start, node, readers)?;
        }
        return Ok(());
    }
    let mut at = host + load.range.start;
    for (bytes, nodes) in &load.homes {
        memory::settle(at, *bytes, nodes)?;
        at += bytes;
    }
    // SAFETY: check_blocks found this range inside the mapping and apart from the other ranks'. No card knows the mapping yet.
    memory::take_pages((host + load.range.start) as *mut _, (load.range.end - load.range.start) as usize)?;
    pieces.iter().try_for_each(|(piece, _)| memory::pin(card.driver, host + piece.start, piece.end - piece.start, Reach::EveryCard).at(|| format!("bytes {piece:?}")))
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
        21 => Some("expert crew wait timed out"),
        22 => Some("invalid expert number"),
        23 => Some("invalid expert tile height"),
        26 => Some("expert placement is inconsistent"),
        27 => Some("expert admission failed"),
        30 => Some("invalid EXL3 route count or wave"),
        31 => Some("invalid EXL3 block count"),
        32 => Some("invalid EXL3 bit width"),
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
    fn local_expert_fault_codes_do_not_collide_with_peer_status() {
        for (code, expected) in [
            (21u32, "expert crew wait timed out"),
            (22, "invalid expert number"),
            (23, "invalid expert tile height"),
            (26, "expert placement is inconsistent"),
            (27, "expert admission failed"),
            (30, "invalid EXL3 route count or wave"),
            (31, "invalid EXL3 block count"),
            (32, "invalid EXL3 bit width"),
        ] {
            let mut header = [0u8; 16];
            header[0..4].copy_from_slice(&code.to_le_bytes());
            let err = check(5, &header).unwrap_err().to_string();
            assert_eq!(err, format!("card 5: {expected}"));
        }
    }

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

    /// Ranks with so many bytes of experts each, behind `first` others that all cards see, and `last` more of these behind the last one's.
    fn loads(ranks: u64, first: u64, bytes: u64, last: u64, alone: bool) -> Vec<Block> {
        (0..ranks).map(|rank| {
            let at = first + rank * bytes;
            let fill = (if rank == 0 { 0 } else { at }, at + bytes + if rank + 1 == ranks { last } else { 0 });
            Block {
                device: rank as i32, base: 0x1000_0000_0000 + (rank << 40), bytes: 32 << 30, host: 0, span: first + ranks * bytes + last, fill: Some(fill),
                alone: alone.then_some((at, at + bytes)),
                partner: None,
            }
        }).collect()
    }

    #[test]
    fn shared_pins_cover_the_four_and_eight_card_maps_in_gib_or_less() {
        let experts = 40 * 384 * 4 * 4_700_160u64;
        for (ranks, rails) in [(4, 0), (8, 1_481_044_480u64.next_multiple_of(4096))] {
            let team = loads(ranks, rails, experts / ranks, 0, false);
            check_blocks(&team, rails + experts, false).unwrap();
            let mut at = 0;
            for rank in 0..ranks {
                for (pages, scope) in pins(&team, rank as usize) {
                    assert_eq!((pages.start, scope), (at, Scope::All));
                    assert!(!pages.is_empty() && pages.end - pages.start <= 1 << 30, "{pages:?}");
                    assert!(pages.end.is_multiple_of(4096));
                    at = pages.end;
                }
                assert_eq!(at, rails + (rank + 1) * (experts / ranks));
            }
            assert_eq!(at, rails + experts);
        }
        let mut none = loads(4, 0, experts / 4, 0, false);
        none[3].fill = None;
        assert!(pins(&none, 3).is_empty());
    }

    #[test]
    fn what_one_card_reads_alone_no_other_card_has_pages_for() {
        const MIB: u64 = 1 << 20;
        // The table of 129,280 words with 5,120 halves each up to a whole page of 2 MiB, the experts of four cards, and an exchange of 84 MiB.
        let (table, quarter, exchange) = ((129_280 * 5_120 * 2u64).next_multiple_of(2 * MIB), 40 * 384 * 4_700_160u64, 84 * MIB);
        assert_eq!((table, quarter), (632 * 2 * MIB, 34_425 * 2 * MIB), "whole pages of the driver's");
        let mut team = loads(4, table, quarter, exchange, true);
        check_blocks(&team, table + 4 * quarter + exchange, false).unwrap();
        let all: Vec<_> = (0..4).flat_map(|rank| pins(&team, rank)).collect();
        assert!(all.windows(2).all(|two| two[0].0.end == two[1].0.start) && all[0].0.start == 0, "no gap, and nothing twice");
        assert!(all.iter().all(|(piece, _)| piece.start.is_multiple_of(2 * MIB) && piece.end - piece.start <= 1 << 30));
        assert_eq!(pin_ends(&team), all.iter().map(|(pages, _)| pages.end).collect::<Vec<_>>());
        for rank in 0..4 {
            let of = |whose| pins(&team, rank).iter().filter(|(_, scope)| *scope == whose).map(|(pages, _)| pages.end - pages.start).sum::<u64>();
            assert_eq!((of(Scope::Alone), of(Scope::All)), (quarter, [table, 0, 0, exchange][rank]));
            // The table anywhere, the first two cards' experts in one memory, the others' in another or by turns, the exchange in the first.
            let (range, alone) = (team[rank].fill.unwrap(), team[rank].alone.unwrap());
            let mut load = Load { range: range.0..range.1, alone: Some(alone.0..alone.1), partner: None, homes: vec![] };
            for (told, first, last) in [([vec![0], vec![1]], 0, 1), ([vec![0, 1], vec![0, 1]], 2, 2)] {
                load.homes = vec![(alone.0 - range.0, vec![]), (quarter, told[rank / 2].clone()), (range.1 - alone.1, vec![0])];
                let pieces = pins(&team, rank);
                let nodes = nodes(&pieces, &load).unwrap();
                assert_eq!(nodes.len(), pieces.len());
                for ((piece, scope), node) in pieces.iter().zip(&nodes) {
                    let is_alone = *scope == Scope::Alone;
                    let whole = if is_alone { [first, last][rank / 2] } else { 0 };
                    assert!(*node == (piece.start >= table).then_some(whole) || (is_alone && whole == 2), "{piece:?} {node:?}");
                }
                let second = nodes.iter().filter(|node| **node == Some(1)).count();
                assert!(told[0].len() == 1 || second.abs_diff(34) <= 1, "{second} of 68 pieces in the second memory");
            }
            load.homes.pop();
            assert_eq!(nodes(&pins(&team, rank), &load).is_err(), rank == 3, "no home for the exchange");
            load.homes = vec![(range.1 - range.0 - MIB, vec![0]), (MIB, vec![1])];
            assert!(nodes(&pins(&team, rank), &load).unwrap_err().to_string().contains("two homes"));
        }
        let good = team[1].alone;
        team[1].alone = None;
        assert!(check_blocks(&team, table + 4 * quarter + exchange, false).unwrap_err().to_string().contains("others have none"));
        team[1].alone = good.map(|(_, to)| (0, to));
        assert!(check_blocks(&team, table + 4 * quarter + exchange, false).unwrap_err().to_string().contains("rank 1 is alone with"));
    }

    /// 4 GiB for each of two cards alone, behind a page that both read and before one that both write. Each card copies across the edge of two pieces.
    #[test]
    #[ignore = "two cards with 100 MiB free on each, 9 GiB of host memory, CUDA_DEVICE_MAX_CONNECTIONS=8"]
    fn a_card_pays_for_what_it_sees_alone() {
        static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        const PAGE: u64 = 2 << 20;
        const OWN: u64 = 4 << 30;
        let machine = &crate::Machine::start(&STOP).unwrap();
        let cards = &machine.cards().unwrap();
        assert_eq!(cards.len(), 2);
        std::thread::scope(|scope| {
            let threads: Vec<_> = ports(2).unwrap().into_iter().enumerate().map(|(me, port)| scope.spawn(move || machine.on(&cards[me].0, 0, move |card| {
                let queue = card.queue(1, 0)?;
                let base = (32 + me as u64) << 40;
                let mut space = card.space(&[base..base + (64 << 20)])?;
                space.lay(base, &[&card.pages(64 << 20)?])?;
                let block = space.place(base, 64 << 20).unwrap();
                let own = PAGE + me as u64 * OWN..PAGE + (me as u64 + 1) * OWN;
                let range = if me == 0 { 0..own.end } else { own.start..own.end + PAGE };
                let node = vec![0];
                let homes = if me == 0 { vec![(PAGE, vec![]), (OWN, node)] } else { vec![(OWN, node), (PAGE, vec![])] };
                let free = card.room()?.0;
                let fabric = port.fabric_for_load(card, &queue, block, 2 * PAGE + 2 * OWN, Some(Load { range, alone: Some(own.clone()), partner: None, homes }))?;
                let took = free - card.room()?.0;
                eprintln!("card {me}: {took} bytes of its memory for {OWN} bytes of the host's");
                assert!((OWN / 512..OWN / 512 + 3 * PAGE).contains(&took), "{took}: 8 bytes for each 4,096, and not for the other card's");
                let host = fabric.host.unwrap();
                let edge = host.part(own.start + (1 << 30) - 8192, 16384).unwrap();
                let word = |k: usize| (k as u32).wrapping_mul(0x9e37_79b1) ^ me as u32;
                // SAFETY: this rank's own part, before any copy.
                unsafe { edge.on_host() }.unwrap().as_chunks_mut::<4>().0.iter_mut().enumerate().for_each(|(k, bytes)| *bytes = word(k).to_le_bytes());
                let front = host.part(0, 16384).unwrap();
                if me == 0 {
                    // SAFETY: before the other card is told that it is there.
                    unsafe { front.on_host() }.unwrap().fill(77);
                }
                fabric.ready.wait(|| Ok(()))?;
                let there = block.part(PAGE, 16384).unwrap();
                queue.copy(there, edge)?;
                let both = host.part(PAGE + 2 * OWN + me as u64 * 65536, 65536).unwrap();
                queue.copy(both.part(0, 16384).unwrap(), there)?;
                queue.copy(there, front)?;
                queue.copy(both.part(16384, 16384).unwrap(), there)?;
                queue.finish(START)?;
                // SAFETY: the copies have ended, and the other card has the 64 KiB beside these.
                let back = unsafe { both.on_host() }.unwrap();
                assert!(back[..16384].as_chunks::<4>().0.iter().enumerate().all(|(k, bytes)| *bytes == word(k).to_le_bytes()), "across two pieces");
                assert!(back[16384..32768].iter().all(|&byte| byte == 77), "what the first rank wrote for all");
                Ok(())
            }))).collect();
            threads.into_iter().for_each(|thread| thread.join().unwrap().unwrap());
        });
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
                bytes: 32 << 30, host: 0, span, fill: Some((at, at + bytes)), alone: None, partner: None }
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
    fn standalone_front_load_registers_whole_span_on_rank_zero_alone() {
        // Two-board resident pack (e.g. EXL3): rails + receipts (1,481,044,480 -> 4096-aligned 1,481,048,064)
        // plus the words' table (129,280 * 5,120 * 2 = 1,323,827,200) = 2,804,875,264 B, filled by rank 0 alone.
        let span = 1_481_044_480u64.next_multiple_of(4096) + 129_280 * 5_120 * 2;
        assert_eq!(span, 2_804_875_264);
        assert!(span.is_multiple_of(4096));
        let team: [Block; 8] = std::array::from_fn(|rank| Block {
            device: rank as i32,
            base: 0x1000_0000_0000 + ((rank as u64) << 40),
            bytes: 32 << 30,
            host: 0,
            span,
            fill: (rank == 0).then_some((0, span)),
            alone: None,
            partner: None,
        });
        check_blocks(&team, span, false).unwrap();
        assert_eq!(registration(&team, 0), 0..span);
        for rank in 1..8 {
            assert_eq!(registration(&team, rank), 0..0);
            assert!(pins(&team, rank).is_empty());
        }
        let pieces = pins(&team, 0);
        assert_eq!(pieces, [
            (0..1 << 30, Scope::All),
            (1 << 30..2 << 30, Scope::All),
            (2 << 30..span, Scope::All),
        ]);
        assert_eq!(pin_ends(&team), [1 << 30, 2 << 30, span]);
    }

    #[test]
    fn partner_host_range_splits_alone_and_checks_validity() {
        const LAYER: u64 = 384 * 4_538_368;
        const PAGE: u64 = 2 << 20;
        let front = (2_804_875_264u64).next_multiple_of(PAGE);
        let bytes = 20 * LAYER;
        let exchange = 2 * PAGE;
        let span = front + 8 * bytes + exchange;
        let mut team: [Block; 8] = std::array::from_fn(|rank| {
            let at = front + rank as u64 * bytes;
            let fill = (if rank == 0 { 0 } else { at }, at + bytes + if rank == 7 { exchange } else { 0 });
            let (alone, partner) = if rank < 4 {
                let split = at + 9 * LAYER;
                (Some((at, split)), Some((split, at + bytes, rank + 4)))
            } else {
                (Some((at, at + bytes)), None)
            };
            Block {
                device: rank as i32,
                base: 0x1000_0000_0000 + ((rank as u64) << 40),
                bytes: 32 << 30,
                host: 0,
                span,
                fill: Some(fill),
                alone,
                partner,
            }
        });
        check_blocks(&team, span, false).unwrap();
        for rank in 0..8 {
            let pieces = pins(&team, rank);
            assert!(pieces.iter().all(|(p, _)| p.start < p.end && p.start.is_multiple_of(PAGE) && p.end.is_multiple_of(PAGE) && p.end - p.start <= 1 << 30));
            let at = front + rank as u64 * bytes;
            let split = at + 9 * LAYER;
            if rank == 0 {
                assert!(pieces.iter().filter(|(p, _)| p.end <= front).all(|(_, s)| *s == Scope::All));
            }
            if rank < 4 {
                assert!(pieces.iter().filter(|(p, _)| p.start >= at && p.end <= split).all(|(_, s)| *s == Scope::Alone));
                assert!(pieces.iter().filter(|(p, _)| p.start >= split && p.end <= at + bytes).all(|(_, s)| *s == Scope::Pair(rank + 4)));
            } else {
                assert!(pieces.iter().filter(|(p, _)| p.start >= at && p.end <= at + bytes).all(|(_, s)| *s == Scope::Alone));
            }
            if rank == 7 {
                assert!(pieces.iter().filter(|(p, _)| p.start >= at + bytes).all(|(_, s)| *s == Scope::All));
            }
            let (fill_start, fill_end) = team[rank].fill.unwrap();
            let load = Load {
                range: fill_start..fill_end,
                alone: team[rank].alone.map(|(a, b)| a..b),
                partner: team[rank].partner.map(|(a, b, p)| (a..b, p)),
                homes: vec![
                    (if rank == 0 { front } else { 0 }, vec![]),
                    (bytes, vec![0]),
                    (if rank == 7 { exchange } else { 0 }, vec![0]),
                ],
            };
            nodes(&pieces, &load).unwrap();
        }
        // Invalid partner peer (self or out of bounds) and overlap with alone must be refused.
        let orig = team[0].partner.unwrap();
        team[0].partner = Some((orig.0, orig.1, 0));
        assert!(check_blocks(&team, span, false).is_err());
        team[0].partner = Some((orig.0, orig.1, 8));
        assert!(check_blocks(&team, span, false).is_err());
        team[0].partner = Some((orig.0 - PAGE, orig.1, 4));
        assert!(check_blocks(&team, span, false).is_err());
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
