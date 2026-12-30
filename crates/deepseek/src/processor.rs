// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
//! PLI Labs V-4 a0a16b1c, v41ram/lane.cpp, adapted to the engine's four
//! borrowed planes. Workers own a core until the team is dropped. They sleep
//! after five idle seconds. No thread keeps a borrowed row after a turn.

pub mod service;
mod simd;

use pack::deepseek::QUARTER;
use simd::{Block, Machine, Plane};
use std::{
    fs, io,
    sync::{
        Arc, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

const WIDTH: usize = 5120;
const TILES: usize = WIDTH / 32;
const INNER: usize = 576 / 32;
const LIMIT: usize = 9;
const PICKS: usize = 6;
const EXPERTS: usize = 384;
// One partial block per expert and one additional block per nine picks.
fn capacity(rows: usize) -> usize {
    (rows * PICKS).min(EXPERTS + rows * PICKS / LIMIT)
}
const GATE: usize = 1152 * 2560;
const DOWN: usize = 5120 * 288;
pub type Row = [u16; WIDTH];

#[derive(Clone, Copy)]
pub struct Quarter<'a> {
    up: Plane<'a>,
    down: Plane<'a>,
}

impl<'a> Quarter<'a> {
    /// A single record as used by the V-4 reference cases.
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
        let (up, down) = bytes.split_at(count * (GATE + GATE / 16));
        fn plane(part: &[u8], width: usize, id: usize, n: usize) -> Plane<'_> {
            let (codes, scales) = part.split_at(n * width);
            Plane {
                codes: &codes[id * width..][..width],
                scales: &scales[id * (width / 16)..][..width / 16],
            }
        }
        Ok(Self {
            up: plane(up, GATE, id, count),
            down: plane(down, DOWN, id, count),
        })
    }
}

#[derive(Clone, Copy, Default)]
pub struct Pick {
    pub row: usize,
    pub weight: f32,
}

/// The ordered rows of one missing expert. One traversal serves them all.
#[derive(Clone, Copy)]
pub struct Request<'a> {
    four: [Quarter<'a>; 4],
    picks: [Pick; LIMIT],
    rows: usize,
}

impl<'a> Request<'a> {
    pub fn new(four: [Quarter<'a>; 4], picks: &[Pick]) -> Result<Self, &'static str> {
        if !(1..=LIMIT).contains(&picks.len())
            || picks.iter().any(|p| !p.weight.is_finite())
            || picks.windows(2).any(|p| p[0].row >= p[1].row)
        {
            return Err("expert needs one to nine ordered distinct rows and finite weights");
        }
        let mut request = Self {
            four,
            picks: [Pick::default(); LIMIT],
            rows: picks.len(),
        };
        request.picks[..picks.len()].copy_from_slice(picks);
        Ok(request)
    }
}

struct Work<'a> {
    turn: usize,
    requests: Vec<Request<'a>>,
    local: Vec<Row>,
    pairs: Vec<service::RowPair>,
    input: Vec<OnceLock<[Block; TILES]>>,
    inner: Vec<OnceLock<Block>>,
    output: Vec<OnceLock<[u16; 32]>>,
    next: Counter,
    gates: Ranges,
    columns: Ranges,
    gate_help: Vec<AtomicBool>,
    writers: [Writer; TILES / 2],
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
            input: (0..rows).map(|_| OnceLock::new()).collect(),
            inner: (0..max * LIMIT * 4 * INNER)
                .map(|_| OnceLock::new())
                .collect(),
            output: (0..rows * TILES).map(|_| OnceLock::new()).collect(),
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

    fn prepare(&mut self, rows: usize, jobs: &[Request<'a>], source: Source<'_>) {
        // Only touch the tiles this turn will use. A small writing turn
        // need not clear a preceding prompt's thousands of rows.
        for cell in &mut self.input[..rows] {
            cell.take();
        }
        if matches!(source, Source::Local(_)) {
            for cell in &mut self.output[..rows * TILES] {
                cell.take();
            }
        }
        for (job, cells) in jobs
            .iter()
            .zip(self.inner.chunks_exact_mut(4 * INNER * LIMIT))
        {
            for cell in &mut cells[..job.rows * 4 * INNER] {
                cell.take();
            }
        }
        self.requests.clear();
        self.requests.extend_from_slice(jobs);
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
        for writer in &mut self.writers {
            *writer = Writer::default();
        }
        self.next.reset();
        self.gates.split(jobs.len() * 4 * INNER);
        self.columns.split(TILES / 2);
        self.finished.reset();
        *self.nonfinite.get_mut() = false;
    }

    fn pack_row(&self, m: &Machine, row: usize) {
        let mut packed = [Block::default(); TILES];
        if let Some(pair) = self.pairs.get(row) {
            m.input(&pair.read(), &mut packed);
        } else {
            m.input(&self.local[row], &mut packed);
        }
        assert!(self.input[row].set(packed).is_ok());
    }

    fn block(&self, job: usize, rank: usize, tile: usize, r: usize) -> &OnceLock<Block> {
        &self.inner[((job * LIMIT + r) * 4 + rank) * INNER + tile]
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
        let plane = req.four[rank].up;
        let gate = plane.tile(tile, TILES);
        let up = plane.tile(INNER + tile, TILES);
        // Only the worker that claimed the row packs it. Others fetch
        // their own weights while it writes, without parking on the row.
        let mut ahead = 0;
        for pick in &req.picks[..R] {
            while self.input[pick.row].get().is_none() {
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
        let input: [_; R] =
            std::array::from_fn(|r| self.input[req.picks[r].row].get().expect("packed row"));
        let x = |r: usize, b: usize| &input[r][b];
        let gate = m.product::<R>(gate, Some(up), x);
        let up = m.product::<R>(up, next, x);
        // Row zero publishes the tile after every other row is present.
        for r in (0..R).rev() {
            let block = m.inner(&gate[r], &up[r], req.picks[r].weight);
            // A helper computes the identical values. Whichever arrives
            // first publishes the block. A late worker cannot replace it.
            let _ = self.block(j, rank, tile, r).set(block);
        }
    }
    fn down<const R: usize>(
        &self,
        m: &Machine,
        j: usize,
        tile: usize,
        acc: &mut [[f32; 32]],
        next: Option<Plane<'_>>,
        stopped: &AtomicBool,
    ) {
        let req = &self.requests[j];
        for (rank, quarter) in req.four.iter().enumerate() {
            // Start down as soon as this quarter is ready. While waiting,
            // pull the next sixteen cache lines of this tile into our core.
            let mut ahead = 0;
            for b in 0..INNER {
                while self.block(j, rank, b, 0).get().is_none() {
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
            // output still adds the four ranks in order, expert by expert.
            let second = quarter.down.tile(tile + 1, INNER);
            let after = if rank < 3 {
                Some(req.four[rank + 1].down.tile(tile, INNER))
            } else {
                self.requests
                    .get(j + 1)
                    .map(|next| next.four[0].down.tile(tile, INNER))
                    .or(next)
            };
            let tiles = [
                (quarter.down.tile(tile, INNER), Some(second)),
                (second, after),
            ];
            for (rows, (current, next)) in acc.chunks_exact_mut(self.rows).zip(tiles) {
                let part = m.product::<R>(current, next, |r, b| {
                    self.block(j, rank, b, r).get().expect("quarter ready")
                });
                for (pick, values) in req.picks.iter().zip(part) {
                    let row = &mut rows[pick.row];
                    for (dst, v) in row.iter_mut().zip(values) {
                        *dst += v;
                    }
                }
            }
        }
    }

    fn work(&self, worker: usize, m: &Machine, acc: &mut [[f32; 32]], stopped: &AtomicBool) {
        // Keep row count constant inside the multiply, including a ragged last job.
        macro_rules! by_rows {
            ($j:expr, $f:ident, $($arg:expr),*) => {
                match self.requests[$j].rows {
                    1=>self.$f::<1>(m,$j,$($arg),*), 2=>self.$f::<2>(m,$j,$($arg),*),
                    3=>self.$f::<3>(m,$j,$($arg),*), 4=>self.$f::<4>(m,$j,$($arg),*),
                    5=>self.$f::<5>(m,$j,$($arg),*), 6=>self.$f::<6>(m,$j,$($arg),*),
                    7=>self.$f::<7>(m,$j,$($arg),*), 8=>self.$f::<8>(m,$j,$($arg),*),
                    9=>self.$f::<9>(m,$j,$($arg),*), _=>unreachable!(),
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
            let j = unit / (4 * INNER);
            let next = following.map(|u| {
                self.requests[u / (4 * INNER)].four[u / INNER % 4]
                    .up
                    .tile(u % INNER, TILES)
            });
            by_rows!(j, up, unit / INNER % 4, unit % INNER, next, stopped);
        }
        // Once the ranges are empty a worker can finish an interrupted
        // pair. At most one helper may join the original worker.
        let help = self
            .writers
            .iter()
            .enumerate()
            .filter_map(|(i, w)| w.help().then_some((i, None)));
        for (unit, following) in self.columns.take(worker).chain(help) {
            let tile = 2 * unit;
            let next = following.and_then(|n| {
                self.requests
                    .first()
                    .map(|r| r.four[0].down.tile(2 * n, INNER))
            });
            let rows = &mut acc[..2 * self.rows];
            rows.fill([0.; 32]);
            for j in 0..self.requests.len() {
                by_rows!(j, down, tile, rows, next, stopped);
            }
            if !self.writers[unit].own() {
                continue;
            }
            for (offset, chunk) in rows.chunks_exact(self.rows).enumerate() {
                let tile = tile + offset;
                for (r, row) in chunk.iter().enumerate() {
                    let sum = m.half(row);
                    if sum.iter().any(|v| v & 0x7c00 == 0x7c00) {
                        self.nonfinite.store(true, Ordering::Relaxed);
                    }
                    if let Some(pair) = self.pairs.get(r) {
                        pair.write(tile, sum);
                    } else {
                        assert!(self.output[r * TILES + tile].set(sum).is_ok());
                    }
                }
            }
            self.finished.0.fetch_add(2, Ordering::Release);
        }
    }
}

// Only the thread that changes a pair to WRITING can touch the mailbox.
// A late multiply can still finish in its own scratch after the reply.
#[derive(Default)]
struct Writer(AtomicUsize);

impl Writer {
    const UNASSISTED: usize = 0;
    const ASSISTED: usize = 1;
    const WRITING: usize = 2;

    fn help(&self) -> bool {
        self.0.load(Ordering::Relaxed) == Self::UNASSISTED
            && self
                .0
                .compare_exchange(
                    Self::UNASSISTED,
                    Self::ASSISTED,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
    }

    fn own(&self) -> bool {
        self.0.swap(Self::WRITING, Ordering::Relaxed) != Self::WRITING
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

    fn take(&self, worker: usize) -> impl Iterator<Item = (usize, Option<usize>)> + '_ {
        (0..self.0.len()).flat_map(move |offset| {
            let range = &self.0[(worker + offset) % self.0.len()].0;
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
    fn run(&mut self, source: Source<'_>, jobs: &[Request<'a>]) -> Result<(), &'static str> {
        let shared = &self.shared;
        let rows = match source {
            Source::Local(x) => x.len(),
            Source::Board(pairs) => pairs.len(),
        };
        let (slot, mut work) = shared.reserve(rows, jobs.len())?;
        if rows == 0 || rows > work.input.len() || jobs.len() > work.requests.capacity() {
            return Err("expert layer outside reserved host workspace");
        }
        if jobs.iter().any(|j| j.picks[j.rows - 1].row >= rows) {
            return Err("expert pick outside hidden rows");
        }
        work.prepare(rows, jobs, source);
        let turn = shared.turn.0.load(Ordering::Relaxed).wrapping_add(1);
        work.turn = turn;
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
        self.run(Source::Local(x), jobs)?;
        let work = self
            .shared
            .current()
            .read()
            .map_err(|_| "host worker failed")?;
        for (dst, src) in y.iter_mut().zip(work.output.chunks_exact(TILES)) {
            for (tile, cell) in dst.chunks_exact_mut(32).zip(src) {
                tile.copy_from_slice(cell.get().expect("all output tiles complete"));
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
