// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
//! PLI Labs V-4 a0a16b1c, v41ram/lane.cpp, adapted to the engine's four
//! borrowed planes. Workers own a core until the team is dropped. They sleep
//! after five idle seconds. No thread keeps a borrowed row after a turn.

mod learned;
mod memory;
pub mod service;
mod simd;

use pack::deepseek::words::{PLANES, QUARTER};
use simd::{Block, Machine, Plane};
use std::{
    cell::UnsafeCell,
    fs, io,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

const WIDTH: usize = 5120;
const TILES: usize = WIDTH / 32;
const INNER: usize = 576 / 32;
const GROUP: usize = 6;
// The original short products have an exact row count at compile time.
const SHORT: usize = 9;
/// V-4 takes up to ten groups of six routes in one part.
pub const LIMIT: usize = 10 * GROUP;
const PICKS: usize = 6;
const EXPERTS: usize = 384;
/// The first half of the workers computes the quarters of a board's first two cards, the second half those of the other two, and at the end both sums meet. So where the
/// processor has two memories each half reads its own (memory.rs).
const HALVES: usize = 2;
const RANKS: usize = 4 / HALVES;
/// Two tiles of an output row are a unit of work.
const PAIRS: usize = TILES / 2;
// At most one short part per expert in addition to the full parts.
fn capacity(rows: usize) -> usize {
    (rows * PICKS).min(EXPERTS + rows * PICKS / LIMIT)
}
pub type Row = [u16; WIDTH];

#[derive(Clone, Copy)]
pub struct Quarter<'a> {
    up: Plane<'a>,
    down: Plane<'a>,
}

impl<'a> Quarter<'a> {
    /// One quarter with its scales packed twenty to a word.
    pub fn record(bytes: &'a [u8]) -> Result<Self, &'static str> {
        Self::at(bytes, 0, 1)
    }
    /// One expert from a whole rank's layer, without a copy or any repacking.
    pub fn panel(bytes: &'a [u8], id: usize) -> Result<Self, &'static str> {
        Self::at(bytes, id, EXPERTS)
    }
    fn at(bytes: &'a [u8], id: usize, count: usize) -> Result<Self, &'static str> {
        if bytes.len() != count * QUARTER || id >= count {
            return Err("expert outside the four host planes");
        }
        let mut rest = bytes;
        let [up, gate_words, down, down_words] = PLANES.map(|size| {
            let plane = rest.split_off(..count * size).expect("four complete planes");
            &plane[id * size..][..size]
        });
        Ok(Self {
            up: Plane::new(up, gate_words),
            down: Plane::new(down, down_words),
        })
    }
}

#[derive(Clone, Copy, Default)]
pub struct Pick {
    pub row: usize,
    pub weight: f32,
}

/// The ordered rows of one part of a missing expert.
#[derive(Clone, Copy)]
pub struct Request<'a> {
    four: [Quarter<'a>; 4],
    picks: [Pick; LIMIT],
    rows: usize,
    /// The cards compute so many of each quarter's inner blocks, the first ones.
    done: usize,
}

impl<'a> Request<'a> {
    pub fn new(four: [Quarter<'a>; 4], picks: &[Pick]) -> Result<Self, &'static str> {
        if !(1..=LIMIT).contains(&picks.len())
            || picks.iter().any(|p| !p.weight.is_finite())
            || picks.windows(2).any(|p| p[0].row >= p[1].row)
        {
            return Err("expert needs one to sixty ordered distinct rows and finite weights");
        }
        let mut request = Self {
            four,
            picks: [Pick::default(); LIMIT],
            rows: picks.len(),
            done: 0,
        };
        request.picks[..picks.len()].copy_from_slice(picks);
        Ok(request)
    }

    /// The same without the first `done` of a quarter's eighteen inner blocks. In a layer only the last request may be such a part.
    pub fn after(self, done: usize) -> Result<Self, &'static str> {
        if done >= INNER {
            return Err("nothing of an expert is left for the processor");
        }
        Ok(Self { done, ..self })
    }

    /// What is left of a tile of a quarter's third matrix.
    fn down(&self, rank: usize, tile: usize) -> Plane<'a> {
        self.four[rank].down.tile(tile, INNER).from(self.done)
    }
}

/// What one thread computes for the others, once a turn. Two can compute the same; whoever has it first makes it known. What an older turn left counts as nothing, so
/// nobody has to clear it: its line would have to come from the core that wrote it.
struct Slot<T> {
    /// Twice the turn's number while somebody writes, and one more once it is there.
    state: AtomicUsize,
    value: UnsafeCell<T>,
}

// SAFETY: `value` is written by the one thread that has set the turn's first state, and read by others after its second one.
unsafe impl<T: Copy + Send + Sync> Sync for Slot<T> {}

impl<T: Copy> Slot<T> {
    fn new(value: T) -> Self {
        Self { state: AtomicUsize::new(0), value: UnsafeCell::new(value) }
    }

    /// Whether it is there. If not, another thread is writing it just now.
    #[must_use]
    fn set(&self, turn: usize, value: T) -> bool {
        let there = turn << 1 | 1;
        let was = self.state.load(Ordering::Acquire);
        if was >> 1 == turn {
            return was == there;
        }
        if let Err(now) = self.state.compare_exchange(was, turn << 1, Ordering::Relaxed, Ordering::Acquire) {
            return now == there;
        }
        // SAFETY: only this thread has made this turn's state out of an older one, and nobody reads before the next state. Who worked in an older turn has left: `prepare`
        // has the workspace for itself.
        unsafe { self.value.get().write(value) };
        self.state.store(there, Ordering::Release);
        true
    }

    fn get(&self, turn: usize) -> Option<&T> {
        // SAFETY: it was written before this state, and nobody writes it again in this turn.
        (self.state.load(Ordering::Acquire) == turn << 1 | 1).then(|| unsafe { &*self.value.get() })
    }
}

fn slots<T: Copy>(count: usize, value: T) -> Vec<Slot<T>> {
    (0..count).map(|_| Slot::new(value)).collect()
}

struct Work<'a> {
    turn: usize,
    requests: Vec<Request<'a>>,
    local: Vec<Row>,
    pairs: Vec<service::RowPair>,
    input: Vec<Slot<[Block; TILES]>>,
    /// First inner block of each part. Only actual picks take space.
    starts: Vec<usize>,
    inner: Vec<Slot<Block>>,
    /// Of each half, two tiles and row: what its two cards' quarters of all experts give.
    sums: Vec<Slot<[[f32; 32]; 2]>>,
    /// So many halves have theirs.
    met: Vec<Meeting>,
    output: Vec<Slot<[u16; 32]>>,
    next: Counter,
    gates: Ranges,
    columns: Ranges,
    gate_help: Vec<AtomicBool>,
    writers: [Writer; HALVES * PAIRS],
    finished: Counter,
    nonfinite: AtomicBool,
    rows: usize,
}

impl<'a> Work<'a> {
    fn new(rows: usize, workers: usize, max: usize) -> Self {
        Self {
            turn: 0,
            requests: Vec::with_capacity(max),
            local: Vec::new(),
            pairs: Vec::with_capacity(rows),
            input: slots(rows, [Block::default(); TILES]),
            starts: Vec::with_capacity(max),
            inner: slots(rows * PICKS * 4 * INNER, Block::default()),
            sums: slots(HALVES * PAIRS * rows, [[0.; 32]; 2]),
            met: (0..PAIRS).map(|_| Meeting::default()).collect(),
            output: slots(rows * TILES, [0; 32]),
            next: Counter::new(),
            gates: Ranges::new(workers),
            columns: Ranges::new(workers),
            gate_help: (0..max * 4 * INNER)
                .map(|_| AtomicBool::new(false))
                .collect(),
            writers: std::array::from_fn(|_| Writer::default()),
            finished: Counter::new(),
            nonfinite: AtomicBool::new(false),
            rows: 0,
        }
    }

    fn prepare(&mut self, turn: usize, rows: usize, jobs: &[Request<'a>], source: Source<'_>) {
        self.turn = turn;
        self.requests.clear();
        self.requests.extend_from_slice(jobs);
        self.starts.clear();
        let mut at = 0;
        for job in jobs {
            self.starts.push(at);
            at += job.rows * 4 * INNER;
        }
        self.local.clear();
        self.pairs.clear();
        match source {
            Source::Local(x) => self.local.extend_from_slice(x),
            Source::Board(pairs) => self.pairs.extend_from_slice(pairs),
        }
        self.rows = rows;
        for helping in &mut self.gate_help[..jobs.len() * 4 * INNER] {
            *helping.get_mut() = false;
        }
        self.next.reset();
        self.gates.split(self.up_units());
        self.columns.split(HALVES * PAIRS);
        self.finished.reset();
        *self.nonfinite.get_mut() = false;
    }

    fn pack_row(&self, m: &Machine, row: usize) {
        let mut packed = [Block::default(); TILES];
        let finite = if let Some(pair) = self.pairs.get(row) {
            m.input(&pair.read(), &mut packed)
        } else {
            m.input(&self.local[row], &mut packed)
        };
        if !finite {
            self.nonfinite.store(true, Ordering::Relaxed);
        }
        assert!(self.input[row].set(self.turn, packed), "one worker packs a row");
    }

    /// Inner blocks of all experts, a unit each. The last request may have fewer of them.
    fn up_units(&self) -> usize {
        let done = self.requests.last().map_or(0, |last| last.done);
        (self.requests.len() * INNER - done) * 4
    }

    /// Which gate and up a unit of work is: the request, the quarter and the inner block. One half's come before the other's.
    fn gate(&self, unit: usize) -> (usize, usize, usize) {
        let (each, last) = (self.up_units() / HALVES, self.requests.len() - 1);
        let (half, unit) = (unit / each, unit % each);
        let j = (unit / (RANKS * INNER)).min(last);
        let done = if j == last { self.requests[last].done } else { 0 };
        let (unit, blocks) = (unit - j * RANKS * INNER, INNER - done);
        (j, half * RANKS + unit / blocks, done + unit % blocks)
    }

    fn block(&self, job: usize, rank: usize, tile: usize, r: usize) -> &Slot<Block> {
        &self.inner[self.starts[job] + (rank * INNER + tile) * self.requests[job].rows + r]
    }

    fn sum(&self, half: usize, pair: usize, row: usize) -> &Slot<[[f32; 32]; 2]> {
        &self.sums[(half * PAIRS + pair) * self.rows + row]
    }
    fn up<const R: usize>(
        &self,
        m: &Machine,
        j: usize,
        rank: usize,
        tile: usize,
        next: Option<Plane<'_>>,
        stopped: &AtomicBool,
    ) {
        let req = &self.requests[j];
        let count = if R <= SHORT { R } else { req.rows };
        let plane = req.four[rank].up;
        let gate = plane.tile(tile, TILES);
        let up = plane.tile(INNER + tile, TILES);
        // Only the worker that claimed the row packs it. Others fetch
        // their own weights while it writes, without parking on the row.
        let mut ahead = 0;
        let picks = &req.picks[..count];
        let mut input = [None; R];
        for (to, pick) in input.iter_mut().zip(picks) {
            loop {
                if let Some(row) = self.input[pick.row].get(self.turn) {
                    *to = Some(row);
                    break;
                }
                if stopped.load(Ordering::Acquire) {
                    return;
                }
                if ahead < TILES {
                    m.prefetch(gate, ahead);
                    ahead += 2;
                } else {
                    std::hint::spin_loop();
                }
            }
        }
        // Read each gate strip for every group before moving to the next strip.
        let mut gates = [[0.; 32]; R];
        let gates = &mut gates[..count];
        let input = |r: usize, b: usize| &input[r].expect("packed row")[b];
        m.product::<R>(gate, Some(up), input, gates);
        let mut values = [[0.; 32]; R];
        m.product::<R>(up, next, input, &mut values[..count]);
        // A helper may publish any of the same blocks. If another writer
        // is busy, leave the rest to it. Row zero must come last of all.
        for r in (0..count).rev() {
            let block = match m.inner(&gates[r], &values[r], picks[r].weight) {
                Some(block) => block,
                None => {
                    self.nonfinite.store(true, Ordering::Relaxed);
                    Block::default()
                }
            };
            if !self.block(j, rank, tile, r).set(self.turn, block) {
                return;
            }
        }
    }

    /// Two output tiles of one half's quarters of an expert.
    #[allow(clippy::too_many_arguments)]
    fn down<const R: usize>(
        &self,
        m: &Machine,
        j: usize,
        half: usize,
        tile: usize,
        acc: &mut [[f32; 32]],
        next: Option<Plane<'_>>,
        stopped: &AtomicBool,
    ) {
        let req = &self.requests[j];
        let count = if R <= SHORT { R } else { req.rows };
        let first = half * RANKS;
        for (rank, quarter) in req.four.iter().enumerate().skip(first).take(RANKS) {
            // Start down as soon as this quarter is ready. While waiting,
            // pull the next sixteen cache lines of this tile into our core.
            let mut ahead = req.done & !1;
            for b in req.done..INNER {
                while self.block(j, rank, b, 0).get(self.turn).is_none() {
                    if stopped.load(Ordering::Acquire) {
                        return;
                    }
                    if ahead < INNER {
                        m.prefetch(quarter.down, tile * INNER + ahead);
                        ahead += 2;
                    } else {
                        let help = &self.gate_help[(j * 4 + rank) * INNER + b];
                        if !help.load(Ordering::Relaxed) && !help.swap(true, Ordering::Relaxed) {
                            self.up::<R>(m, j, rank, b, None, stopped);
                        } else {
                            std::hint::spin_loop();
                        }
                    }
                }
            }
            // Read adjacent tiles before crossing to another plane. Each
            // output still adds the half's ranks in order, expert by expert.
            let second = req.down(rank, tile + 1);
            let after = if rank + 1 < first + RANKS {
                Some(req.down(rank + 1, tile))
            } else {
                self.requests
                    .get(j + 1)
                    .map(|next| next.down(first, tile))
                    .or(next)
            };
            let tiles = [
                (req.down(rank, tile), Some(second)),
                (second, after),
            ];
            let at = self.starts[j] + (rank * INNER + req.done) * count;
            let blocks = &self.inner[at..][..(INNER - req.done) * count];
            for (rows, (current, next)) in acc.chunks_exact_mut(self.rows).zip(tiles) {
                let mut part = [[0.; 32]; R];
                m.product::<R>(current, next, |r, b| {
                    blocks[b * count + r].get(self.turn).expect("quarter ready")
                }, &mut part[..count]);
                for (pick, values) in req.picks[..count].iter().zip(&part) {
                    let row = &mut rows[pick.row];
                    for (dst, &v) in row.iter_mut().zip(values) {
                        *dst += v;
                    }
                }
            }
        }
    }

    fn work(&self, worker: usize, m: &Machine, acc: &mut [[f32; 32]], stopped: &AtomicBool) {
        // Specialize short turns. Longer parts share one decode across all groups.
        macro_rules! by_rows {
            ($j:expr, $f:ident, $($arg:expr),*) => {
                match self.requests[$j].rows {
                    1=>self.$f::<1>(m,$j,$($arg),*), 2=>self.$f::<2>(m,$j,$($arg),*),
                    3=>self.$f::<3>(m,$j,$($arg),*), 4=>self.$f::<4>(m,$j,$($arg),*),
                    5=>self.$f::<5>(m,$j,$($arg),*), 6=>self.$f::<6>(m,$j,$($arg),*),
                    7=>self.$f::<7>(m,$j,$($arg),*), 8=>self.$f::<8>(m,$j,$($arg),*),
                    9=>self.$f::<9>(m,$j,$($arg),*),
                    10..=18=>self.$f::<18>(m,$j,$($arg),*),
                    19..=36=>self.$f::<36>(m,$j,$($arg),*),
                    _=>self.$f::<LIMIT>(m,$j,$($arg),*),
                }
            }
        }
        loop {
            let unit = self.next.claim();
            if unit >= self.rows {
                break;
            }
            self.pack_row(m, unit);
        }
        for (unit, following) in self.gates.take(worker) {
            let (j, rank, block) = self.gate(unit);
            let next = following.map(|u| {
                let (j, rank, block) = self.gate(u);
                self.requests[j].four[rank].up.tile(block, TILES)
            });
            by_rows!(j, up, rank, block, next, stopped);
        }
        // Once the ranges are empty a worker can finish an interrupted
        // pair. At most one helper may join the original worker.
        let help = self
            .writers
            .iter()
            .enumerate()
            .filter_map(|(i, w)| w.help(self.turn).then_some((i, None)));
        for (unit, following) in self.columns.take(worker).chain(help) {
            let (half, pair) = (unit / PAIRS, unit % PAIRS);
            let next = following.and_then(|n| self.requests.first().map(|r| r.down(n / PAIRS * RANKS, 2 * (n % PAIRS))));
            let rows = &mut acc[..2 * self.rows];
            rows.fill([0.; 32]);
            for j in 0..self.requests.len() {
                by_rows!(j, down, half, 2 * pair, rows, next, stopped);
            }
            if !self.writers[unit].own(self.turn) {
                continue;
            }
            let (one, other) = rows.split_at(self.rows);
            for (r, (one, other)) in one.iter().zip(other).enumerate() {
                assert!(self.sum(half, pair, r).set(self.turn, [*one, *other]), "one worker makes a half's sums known");
            }
            if self.met[pair].came(self.turn) {
                self.hand_over(m, pair);
            }
        }
    }

    /// Both halves have their sums of these two tiles.
    fn hand_over(&self, m: &Machine, pair: usize) {
        for r in 0..self.rows {
            let [one, other] = [0, 1].map(|half| self.sum(half, pair, r).get(self.turn).expect("both halves are here"));
            for (offset, (one, other)) in one.iter().zip(other).enumerate() {
                let tile = 2 * pair + offset;
                let sum = m.half(&std::array::from_fn(|i| one[i] + other[i]));
                if sum.iter().any(|v| v & 0x7c00 == 0x7c00) {
                    self.nonfinite.store(true, Ordering::Relaxed);
                }
                if let Some(pair) = self.pairs.get(r) {
                    pair.write(tile, sum);
                } else {
                    assert!(self.output[r * TILES + tile].set(self.turn, sum), "one worker hands two tiles over");
                }
            }
        }
        self.finished.0.fetch_add(2, Ordering::Release);
    }
}

// Only the thread that changes a pair to WRITING can make its sums known.
// A late multiply can still finish in its own scratch after the reply.
// A state of another turn counts as UNASSISTED.
#[derive(Default)]
struct Writer(AtomicUsize);

impl Writer {
    const ASSISTED: usize = 1;
    const WRITING: usize = 2;

    fn help(&self, turn: usize) -> bool {
        let was = self.0.load(Ordering::Relaxed);
        was >> 2 != turn && self.0.compare_exchange(was, turn << 2 | Self::ASSISTED, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    }

    fn own(&self, turn: usize) -> bool {
        let writing = turn << 2 | Self::WRITING;
        self.0.swap(writing, Ordering::Relaxed) != writing
    }
}

/// Where the two halves meet: the number of the turn in which one of them was here last.
#[derive(Default)]
struct Meeting(AtomicUsize);

impl Meeting {
    /// Whether the other half was here before. Then what it has written is to be seen, too.
    fn came(&self, turn: usize) -> bool {
        self.0.swap(turn, Ordering::AcqRel) == turn
    }
}

// Each writer publishes an immutable request. Readers can join it late or
// miss it entirely. The last tile, not the last thread, ends the turn.
#[repr(align(64))]
struct Counter(AtomicUsize);
impl Counter {
    fn new() -> Self {
        Self(AtomicUsize::new(0))
    }
    fn claim(&self) -> usize {
        self.0.fetch_add(1, Ordering::Relaxed)
    }
    fn reset(&mut self) {
        *self.0.get_mut() = 0;
    }
}

// A worker walks forward through a contiguous range. Idle workers take
// from the far ends. Both ends fit in a word, so a tile has one owner.
struct Ranges(Vec<Counter>);

impl Ranges {
    fn new(workers: usize) -> Self {
        Self((0..workers).map(|_| Counter::new()).collect())
    }

    fn split(&mut self, count: usize) {
        let workers = self.0.len();
        for (i, range) in self.0.iter_mut().enumerate() {
            let first = count * i / workers;
            let end = count * (i + 1) / workers;
            *range.0.get_mut() = (end << 32) | first;
        }
    }

    /// First this worker's own, then what the others of its half have left, then the other half's.
    fn take(&self, worker: usize) -> impl Iterator<Item = (usize, Option<usize>)> + '_ {
        let all = self.0.len();
        let half = move |worker: usize| worker * HALVES / all;
        let from = move |offset: usize| (worker + offset) % all;
        let near = (0..all).filter(move |&offset| half(from(offset)) == half(worker));
        let far = (0..all).filter(move |&offset| half(from(offset)) != half(worker));
        near.chain(far).flat_map(move |offset| {
            let range = &self.0[from(offset)].0;
            std::iter::from_fn(move || {
                let mut state = range.load(Ordering::Relaxed);
                loop {
                    let first = state as u32 as usize;
                    let end = state >> 32;
                    if first == end {
                        return None;
                    }
                    let (new, unit, next) = if offset == 0 {
                        (state + 1, first, first + 1)
                    } else {
                        (state - (1 << 32), end - 1, end.saturating_sub(2))
                    };
                    match range.compare_exchange_weak(
                        state,
                        new,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => return Some((unit, (end - first > 1).then_some(next))),
                        Err(changed) => state = changed,
                    }
                }
            })
        })
    }
}

struct Shared<'a> {
    turn: Counter,
    sleeping: AtomicUsize,
    stopped: AtomicBool,
    slot: AtomicUsize,
    work: Vec<RwLock<Work<'a>>>,
}

const IDLE: Duration = Duration::from_secs(5);
const SHORT_ROWS: usize = 64;
const SHORT_JOBS: usize = 6 * PICKS;

impl<'a> Shared<'a> {
    fn current(&self) -> &RwLock<Work<'a>> {
        &self.work[self.slot.load(Ordering::Acquire)]
    }

    // One full prompt workspace, plus room for short turns that arrive
    // before an interrupted worker has let go of a previous request.
    fn reserve(
        &self,
        rows: usize,
        jobs: usize,
    ) -> Result<(usize, std::sync::RwLockWriteGuard<'_, Work<'a>>), &'static str> {
        if rows <= SHORT_ROWS && jobs <= SHORT_JOBS {
            for (slot, work) in self.work.iter().enumerate() {
                match work.try_write() {
                    Ok(guard) => return Ok((slot, guard)),
                    Err(std::sync::TryLockError::WouldBlock) => continue,
                    Err(std::sync::TryLockError::Poisoned(_)) => return Err("host worker failed"),
                }
            }
        }
        Ok((0, self.work[0].write().map_err(|_| "host worker failed")?))
    }
    fn listen(&self, worker: usize, m: Machine, acc: &mut [[f32; 32]]) {
        let mut seen = 0;
        let mut last = Instant::now();
        let mut polls = 0u16;
        while !self.stopped.load(Ordering::Acquire) {
            let turn = self.turn.0.load(Ordering::Acquire);
            if seen != turn {
                seen = turn;
                let work = self.current().read().expect("expert turn");
                if work.turn == turn {
                    work.work(worker, &m, acc, &self.stopped);
                }
                last = Instant::now();
                continue;
            }
            std::hint::spin_loop();
            polls = polls.wrapping_add(1);
            if polls == 0 && last.elapsed() >= IDLE {
                // With these operations in a single order either the sender
                // sees a sleeper or this second check sees the new turn.
                self.sleeping.fetch_add(1, Ordering::SeqCst);
                if self.turn.0.load(Ordering::SeqCst) == seen
                    && !self.stopped.load(Ordering::SeqCst)
                {
                    thread::park();
                }
                self.sleeping.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }
}

// An unwinding worker must release anyone still waiting for its tiles.
struct OnExit<'a>(&'a AtomicBool);
impl Drop for OnExit<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

pub struct Processor<'a> {
    workers: Vec<thread::Thread>,
    shared: Arc<Shared<'a>>,
}

impl Drop for Processor<'_> {
    fn drop(&mut self) {
        self.shared.stopped.store(true, Ordering::SeqCst);
        for worker in &self.workers {
            worker.unpark();
        }
    }
}

enum Source<'a> {
    Local(&'a [Row]),
    Board(&'a [service::RowPair]),
}

impl<'a> Processor<'a> {
    /// `meanwhile`: called again and again until the workers are through.
    fn run(&mut self, source: Source<'_>, jobs: &[Request<'a>], mut meanwhile: impl FnMut()) -> Result<(), &'static str> {
        let shared = &self.shared;
        let rows = match source {
            Source::Local(x) => x.len(),
            Source::Board(pairs) => pairs.len(),
        };
        let (slot, mut work) = shared.reserve(rows, jobs.len())?;
        if rows == 0 || rows > work.input.len() || jobs.len() > work.requests.capacity()
            || jobs.iter().map(|j| j.rows).sum::<usize>() > rows * PICKS
        {
            return Err("expert layer outside reserved host workspace");
        }
        if jobs.iter().any(|j| j.picks[j.rows - 1].row >= rows) {
            return Err("expert pick outside hidden rows");
        }
        if jobs.iter().rev().skip(1).any(|j| j.done != 0) {
            return Err("a part of an expert before the last request");
        }
        let turn = shared.turn.0.load(Ordering::Relaxed) + 1;
        work.prepare(turn, rows, jobs, source);
        drop(work);
        shared.slot.store(slot, Ordering::Release);
        shared.turn.0.store(turn, Ordering::SeqCst);
        if shared.sleeping.load(Ordering::SeqCst) != 0 {
            for worker in &self.workers {
                worker.unpark();
            }
        }
        let work = shared.current().read().map_err(|_| "host worker failed")?;
        while work.finished.0.load(Ordering::Acquire) < TILES {
            if shared.stopped.load(Ordering::Acquire) {
                return Err("host worker exited during a job");
            }
            meanwhile();
            std::hint::spin_loop();
        }
        if shared.stopped.load(Ordering::Acquire) {
            return Err("host worker exited during a job");
        }
        if work.nonfinite.load(Ordering::Relaxed) {
            return Err("nonfinite host expert sum");
        }
        Ok(())
    }

    /// One layer. Outputs include the gains. A row with no picks gets zero.
    pub fn compute(
        &mut self,
        x: &[Row],
        jobs: &[Request<'a>],
        y: &mut [Row],
    ) -> Result<(), &'static str> {
        if x.len() != y.len() {
            return Err("expert layer outside reserved host workspace");
        }
        self.run(Source::Local(x), jobs, || ())?;
        let work = self
            .shared
            .current()
            .read()
            .map_err(|_| "host worker failed")?;
        for (dst, src) in y.iter_mut().zip(work.output.chunks_exact(TILES)) {
            for (tile, cell) in dst.chunks_exact_mut(32).zip(src) {
                tile.copy_from_slice(cell.get(work.turn).expect("all output tiles complete"));
            }
        }
        Ok(())
    }
}

type Mask = [u64; 16];
unsafe extern "C" {
    fn sched_getaffinity(pid: i32, bytes: usize, mask: *mut Mask) -> i32;
    fn sched_setaffinity(pid: i32, bytes: usize, mask: *const Mask) -> i32;
}

fn allowed() -> io::Result<impl Iterator<Item = usize>> {
    let mut mask = [0; 16];
    // SAFETY: mask has the declared size. Zero means the calling thread.
    if unsafe { sched_getaffinity(0, size_of::<Mask>(), &mut mask) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((0..1024).filter(move |&i| mask[i / 64] & (1 << (i % 64)) != 0))
}

/// Whether this processor has the instructions for an expert.
pub(crate) fn able() -> bool {
    Machine::detect().is_ok()
}

/// One allowed hardware thread of every physical core.
fn one_a_core() -> io::Result<Vec<usize>> {
    let mut seen = std::collections::BTreeSet::new();
    let mut cores = Vec::new();
    for i in allowed()? {
        let siblings = fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list"
        ))?;
        if seen.insert(siblings) {
            cores.push(i);
        }
    }
    Ok(cores)
}

/// Pick one allowed hardware thread per physical core.
pub fn cores(n: usize) -> io::Result<Vec<usize>> {
    let mut cores = one_a_core()?;
    if cores.len() < n {
        return Err(io::Error::other(format!(
            "need {n} distinct cores, found {}",
            cores.len()
        )));
    }
    cores.truncate(n);
    Ok(cores)
}

fn pin(cpu: usize) -> io::Result<()> {
    let mut mask = [0; 16];
    mask[cpu / 64] = 1 << (cpu % 64);
    // SAFETY: a complete Linux affinity mask, only for this worker.
    if unsafe { sched_setaffinity(0, size_of::<Mask>(), &mask) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Start once, before any work arrives. Dropping the processor wakes and
/// stops the workers. Scope joins them before the borrowed weights can go.
pub fn with_workers<'a, R>(
    cores: &[usize],
    rows: usize,
    serve: impl FnOnce(&mut Processor<'a>) -> R,
) -> io::Result<R> {
    if cores.is_empty()
        || cores
            .iter()
            .enumerate()
            .any(|(i, c)| *c >= 1024 || cores[..i].contains(c))
        || !(1..=4092).contains(&rows)
    {
        return Err(io::Error::other("invalid host processor team or row count"));
    }
    let machine = Machine::detect().map_err(io::Error::other)?;
    thread::scope(|scope| {
        let mut team = Processor {
            workers: Vec::with_capacity(cores.len()),
            shared: Arc::new(Shared {
                turn: Counter::new(),
                sleeping: AtomicUsize::new(0),
                stopped: AtomicBool::new(false),
                slot: AtomicUsize::new(0),
                work: (0..=cores.len())
                    .map(|i| {
                        let max = capacity(rows);
                        let workspace = if i == 0 {
                            Work::new(rows, cores.len(), max)
                        } else {
                            Work::new(rows.min(SHORT_ROWS), cores.len(), max.min(SHORT_JOBS))
                        };
                        RwLock::new(workspace)
                    })
                    .collect(),
            }),
        };
        for (worker, &cpu) in cores.iter().enumerate() {
            let shared = team.shared.clone();
            let (ready, at) = mpsc::sync_channel(1);
            let handle = thread::Builder::new()
                .name(format!("expert {cpu}"))
                .spawn_scoped(scope, move || {
                    let _exit = OnExit(&shared.stopped);
                    let mut acc = vec![[0.; 32]; 2 * rows];
                    let status = pin(cpu);
                    let ok = status.is_ok();
                    if ready.send(status).is_ok() && ok {
                        shared.listen(worker, machine, &mut acc);
                    }
                })?;
            team.workers.push(handle.thread().clone());
            at.recv()
                .map_err(|_| io::Error::other("expert worker lost at startup"))??;
        }
        Ok(serve(&mut team))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_two_threads_compute_counts_when_all_of_it_is_there() {
        // An expert of ones: codes 0x11, and scales of 2^(118 - 127).
        let mut bytes = vec![0x11; QUARTER];
        let [gate, words, down, _] = PLANES;
        for range in [gate..gate + words, gate + words + down..QUARTER] {
            for word in bytes[range].as_chunks_mut::<8>().0 {
                *word = 6u64.to_le_bytes();
            }
        }
        let four = [Quarter::record(&bytes).unwrap(); 4];
        let picks = [0, 1].map(|row| Pick { row, weight: 1. });
        let job = Request::new(four, &picks).unwrap();
        let (m, never) = (Machine::detect().unwrap(), AtomicBool::new(false));
        let x = [[0x3c00; 5120]; 2];
        let mut work = Work::new(2, 1, 1);
        for turn in 1..=2 {
            work.prepare(turn, 2, &[job], Source::Local(&x));
            work.pack_row(&m, 0);
            work.pack_row(&m, 1);
            // Another worker is in the middle of the second row, and may be for long: the system can take its core away.
            let second = &work.block(0, 3, 7, 1).state;
            second.store(turn << 1, Ordering::Relaxed);
            work.up::<2>(&m, 0, 3, 7, None, &never);
            assert!(work.block(0, 3, 7, 0).get(turn).is_none(), "the first row says that all are there");
            // It goes on.
            second.store(turn << 1 | 1, Ordering::Release);
            work.up::<2>(&m, 0, 3, 7, None, &never);
            assert!((0..2).all(|row| work.block(0, 3, 7, row).get(turn).is_some()));
            assert!(work.block(0, 3, 8, 0).get(turn).is_none());
        }
    }

    #[test]
    fn nan_in_early_lane_of_input_block_is_reported_not_quantized() {
        let mut bytes = vec![0x11; QUARTER];
        let [gate, words, down, _] = PLANES;
        for range in [gate..gate + words, gate + words + down..QUARTER] {
            for word in bytes[range].as_chunks_mut::<8>().0 {
                *word = 6u64.to_le_bytes();
            }
        }
        let four = [Quarter::record(&bytes).unwrap(); 4];
        let picks = [Pick { row: 0, weight: 1. }];
        let job = Request::new(four, &picks).unwrap();

        // A single FP16 NaN at element 0 with finite 1.0 at element 31 inside the same 32-element block:
        // AVX2 _mm256_max_ps(NaN, 1.0) returns 1.0, bypassing assert!(power < 255) and quantizing NaN to -32768.
        let mut bad = [[0u16; WIDTH]; 1];
        bad[0][0] = 0x7e00;
        bad[0][31] = 0x3c00;
        let mut out = [[0u16; WIDTH]; 1];
        let cpu = cores(1).unwrap();
        let res = with_workers(&cpu, 1, |team| team.compute(&bad, &[job], &mut out)).unwrap();
        assert!(
            res.is_err(),
            "Processor::compute silently turned FP16 NaN input into finite output (first 4 half words: {:04x?})",
            &out[0][..4]
        );
    }
}
