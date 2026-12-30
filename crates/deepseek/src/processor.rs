// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
//! PLI Labs V-4 a0a16b1c, v41ram/lane.cpp, adapted to the engine's four
//! borrowed planes. Workers own a core until the team is dropped. They sleep
//! on a channel between requests. No thread keeps a borrowed row after a turn.

mod simd;
pub mod service;

use pack::deepseek::QUARTER;
use simd::{Block, Machine, Plane};
use std::{
    fs, io,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread,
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
    requests: Vec<Request<'a>>,
    input: Vec<[Block; TILES]>,
    inner: Vec<OnceLock<Block>>,
    output: Vec<OnceLock<[u16; 32]>>,
    next: AtomicUsize,
    rows: usize,
}

#[derive(Clone, Copy)]
enum Phase {
    Up,
    Down,
}

impl Work<'_> {
    fn new(rows: usize) -> Self {
        let max = capacity(rows);
        Self {
            requests: Vec::with_capacity(max),
            input: vec![[Block::default(); TILES]; rows],
            inner: (0..max * LIMIT * 4 * INNER)
                .map(|_| OnceLock::new())
                .collect(),
            output: (0..rows * TILES).map(|_| OnceLock::new()).collect(),
            next: AtomicUsize::new(0),
            rows: 0,
        }
    }
    fn block(&self, job: usize, rank: usize, tile: usize, r: usize) -> &OnceLock<Block> {
        &self.inner[(((job * 4 + rank) * INNER + tile) * LIMIT) + r]
    }
    fn up<const R: usize>(&self, m: &Machine, j: usize, rank: usize, tile: usize) {
        let req = &self.requests[j];
        let x = |r: usize, b: usize| &self.input[req.picks[r].row][b];
        let gate = m.product::<R>(req.four[rank].up, TILES, tile, x);
        let up = m.product::<R>(req.four[rank].up, TILES, INNER + tile, x);
        for r in 0..R {
            let block = m.inner(&gate[r], &up[r], req.picks[r].weight);
            assert!(self.block(j, rank, tile, r).set(block).is_ok());
        }
    }
    fn down<const R: usize>(&self, m: &Machine, j: usize, tile: usize, acc: &mut [[f32; 32]]) {
        let req = &self.requests[j];
        for (rank, quarter) in req.four.iter().enumerate() {
            let part = m.product::<R>(quarter.down, INNER, tile, |r, b| {
                self.block(j, rank, b, r).get().expect("all gates complete")
            });
            for (pick, values) in req.picks.iter().zip(part) {
                let row = &mut acc[pick.row];
                for (dst, v) in row.iter_mut().zip(values) {
                    *dst += v;
                }
            }
        }
    }

    fn work(&self, m: &Machine, phase: Phase, acc: &mut [[f32; 32]]) {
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
            let unit = self.next.fetch_add(1, Ordering::Relaxed);
            match phase {
                Phase::Up => {
                    let j = unit / (4 * INNER);
                    if j >= self.requests.len() {
                        break;
                    }
                    by_rows!(j, up, unit / INNER % 4, unit % INNER);
                }
                Phase::Down => {
                    if unit >= TILES {
                        break;
                    }
                    let rows = &mut acc[..self.rows];
                    rows.fill([0.; 32]);
                    for j in 0..self.requests.len() {
                        by_rows!(j, down, unit, rows);
                    }
                    for (r, row) in rows.iter().enumerate() {
                        assert!(self.output[r * TILES + unit].set(m.half(row)).is_ok());
                    }
                }
            }
        }
    }
}

struct Worker<'a> {
    start: SyncSender<(Phase, Arc<Work<'a>>)>,
    finished: Receiver<()>,
}

pub struct Processor<'a> {
    workers: Vec<Worker<'a>>,
    work: Arc<Work<'a>>,
    machine: Machine,
}

impl<'a> Processor<'a> {
    fn run(&self, phase: Phase) -> Result<(), &'static str> {
        self.work.next.store(0, Ordering::Relaxed);
        for worker in &self.workers {
            worker
                .start
                .send((phase, self.work.clone()))
                .map_err(|_| "host worker exited before its job")?;
        }
        for worker in &self.workers {
            worker
                .finished
                .recv()
                .map_err(|_| "host worker exited during a job")?;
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
        let work = Arc::get_mut(&mut self.work).expect("workers released the last layer");
        if x.is_empty()
            || x.len() > work.input.len()
            || x.len() != y.len()
            || jobs.len() > work.requests.capacity()
        {
            return Err("expert layer outside reserved host workspace");
        }
        if jobs.iter().any(|j| j.picks[j.rows - 1].row >= x.len()) {
            return Err("expert pick outside hidden rows");
        }
        work.rows = x.len();
        work.requests.clear();
        work.requests.extend_from_slice(jobs);
        for (input, row) in work.input.iter_mut().zip(x) {
            self.machine.input(row, input);
        }
        for cell in &mut work.inner[..jobs.len() * 4 * INNER * LIMIT] {
            cell.take();
        }
        self.run(Phase::Up)?;
        self.run(Phase::Down)?;
        let work = Arc::get_mut(&mut self.work).expect("workers released the sums");
        for (dst, src) in y.iter_mut().zip(work.output.chunks_exact_mut(TILES)) {
            for (tile, cell) in dst.chunks_exact_mut(32).zip(src) {
                let sum = cell.take().expect("all output tiles complete");
                if sum.iter().any(|v| v & 0x7c00 == 0x7c00) {
                    return Err("nonfinite host expert sum");
                }
                tile.copy_from_slice(&sum);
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

/// Start once, before any work arrives. Dropping the senders wakes and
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
        let mut workers = Vec::with_capacity(cores.len());
        for &cpu in cores {
            let (start, rx) = mpsc::sync_channel::<(Phase, Arc<Work<'a>>)>(1);
            let (tx, finished) = mpsc::sync_channel(1);
            let (ready, at) = mpsc::sync_channel(1);
            thread::Builder::new()
                .name(format!("expert {cpu}"))
                .spawn_scoped(scope, move || {
                    let mut acc = vec![[0.; 32]; rows];
                    let status = pin(cpu);
                    let ok = status.is_ok();
                    ready.send(status).expect("team waiting for startup");
                    if ok {
                        while let Ok((phase, work)) = rx.recv() {
                            work.work(&machine, phase, &mut acc);
                            drop(work);
                            if tx.send(()).is_err() {
                                break;
                            }
                        }
                    }
                })?;
            at.recv()
                .map_err(|_| io::Error::other("expert worker lost at startup"))??;
            workers.push(Worker { start, finished });
        }
        let mut team = Processor {
            workers,
            work: Arc::new(Work::new(rows)),
            machine,
        };
        Ok(serve(&mut team))
    })
}
