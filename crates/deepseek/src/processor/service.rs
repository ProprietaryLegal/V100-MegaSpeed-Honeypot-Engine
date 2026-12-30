// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Copyright 2026 Proprietary Legal Intelligence LLC
//! V-4 mailbox.h. One writer and one reader per board. Only rows and
//! routing decisions move. A ticket owns both halves until its reply.

use super::{
    EXPERTS, LIMIT, PICKS, Pick, Processor, Quarter, Request, Row, WIDTH, with_workers,
};
use pack::deepseek::recut::LAYER;
use std::{
    io,
    sync::{
        Arc, Mutex,
        atomic::{
            AtomicBool, AtomicU32,
            Ordering::{Acquire, Relaxed, Release},
        },
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub const BYTES: u64 = 84 << 20;
const WORDS: usize = BYTES as usize / 4;
const ROWS: usize = 4092;
const MAX_VISITS: usize = 64;
const PICKS_AT: usize = 32;
const INPUT: usize = PICKS_AT + ROWS * PICKS * 2;
const PAIRS: usize = WIDTH / 2;
const OUTPUT: usize = INPUT + ROWS * PAIRS;
const _: () = assert!(OUTPUT + ROWS * PAIRS <= WORDS);

type Panel = &'static [u8];
type Mail = &'static [AtomicU32];

// The first checked block of rank zero holds complete BF16 embeddings.
// No side file or request is needed to time the processor before serving.
fn embeddings(pack: &pack::Pack) -> io::Result<Vec<Row>> {
    let w = pack.head().weight("embed.weight")?;
    if w.offset != 0 || w.bytes < MAX_VISITS * size_of::<Row>() {
        return Err(io::Error::other("expected word embeddings at the start of the 1214 pack"));
    }
    let machine = super::Machine::detect().map_err(io::Error::other)?;
    let mut storage = vec![0; pack::BLOCK + pack::PAGE];
    let buffer = pack::aligned(&mut storage, pack::BLOCK)?;
    pack.with_blocks(1, &mut [buffer], |blocks| {
        let head = blocks.next().ok_or_else(|| io::Error::other("empty pack"))??;
        let mut rows = vec![[0; WIDTH]; MAX_VISITS];
        for (row, bytes) in rows.iter_mut().zip(head.bytes().chunks_exact(size_of::<Row>())) {
            for (dst, src) in row.as_chunks_mut::<32>().0.iter_mut().zip(bytes.as_chunks::<64>().0) {
                let floats = std::array::from_fn(|i| f32::from_le_bytes([0, 0, src[i * 2], src[i * 2 + 1]]));
                *dst = machine.half(&floats);
            }
        }
        blocks.cancel();
        Ok(rows)
    })
}

struct Board {
    panels: [Panel; 4],
    first: usize,
    layers: usize,
    words: Mail,
    done: u32,
}

#[derive(Clone, Copy)]
pub(super) struct RowPair {
    input: Mail,
    output: Mail,
}

impl RowPair {
    pub(super) fn read(self) -> Row {
        let mut row = [0; WIDTH];
        for (x, pair) in row.as_chunks_mut::<2>().0.iter_mut().zip(self.input) {
            let v = pair.load(Relaxed);
            *x = [v as u16, (v >> 16) as u16];
        }
        row
    }

    pub(super) fn write(self, tile: usize, sum: [u16; 32]) {
        for (word, &[a, b]) in self.output[tile * 16..].iter().zip(sum.as_chunks::<2>().0) {
            word.store(u32::from(a) | (u32::from(b) << 16), Relaxed);
        }
    }
}

struct Rows {
    pairs: Vec<RowPair>,
    jobs: Vec<Request<'static>>,
    picks: Vec<[Pick; MAX_VISITS]>,
}

impl Rows {
    fn new() -> Self {
        Self {
            pairs: Vec::with_capacity(ROWS),
            jobs: Vec::with_capacity(super::capacity(ROWS)),
            picks: vec![[Pick::default(); MAX_VISITS]; EXPERTS],
        }
    }

    // Use the same mailbox path as a round. The first pass wakes the workers.
    // Rotate experts even between sizes so none of the samples reuses hot panels.
    fn measure(&mut self, board: &Board, team: &mut Processor<'static>, x: &[Row]) -> Result<(), &'static str> {
        const SAMPLES: usize = 9;
        let words = board.words;
        words[1].store(board.first as u32, Relaxed);
        for (row, input) in x.iter().enumerate() {
            let dst = &words[INPUT + row * PAIRS..][..PAIRS];
            for (pair, &[a, b]) in dst.iter().zip(input.as_chunks::<2>().0) {
                pair.store(u32::from(a) | (u32::from(b) << 16), Relaxed);
            }
            for pick in 0..PICKS {
                let i = PICKS_AT + 2 * (row * PICKS + pick);
                words[i].store(u32::MAX, Relaxed);
                words[i + 1].store(1f32.to_bits(), Relaxed);
            }
        }
        let mut times = [[0; 5]; SAMPLES + 1];
        for (sample, pass) in times.iter_mut().enumerate() {
            for (slot, n) in [1, 2, 4, 16, 64].into_iter().enumerate() {
                words[2].store(n as u32, Relaxed);
                for row in 0..n {
                    words[PICKS_AT + 2 * row * PICKS].store((5 * sample + slot) as u32, Relaxed);
                }
                let start = Instant::now();
                self.answer(board, team)?;
                let us = u32::try_from(start.elapsed().as_nanos().div_ceil(1000))
                    .map_err(|_| "expert time does not fit the board clock")?;
                if us == 0 {
                    return Err("expert clock did not advance");
                }
                pass[slot] = us;
            }
        }
        let costs: [u32; 5] = std::array::from_fn(|slot| {
            let mut samples = times.map(|pass| pass[slot]);
            samples[1..].sort_unstable();
            samples[1 + SAMPLES / 2]
        });
        // The prompt planner reads 1/4/16/64 in consecutive words starting at 20.
        for (word, us) in [20, 19, 21, 22, 23].into_iter().zip(costs) {
            words[word].store(us, Release);
        }
        eprintln!("1214 layer {} processor us per expert at 1/2/4/16/64 rows {costs:?}", board.first);
        Ok(())
    }

    fn answer(&mut self, board: &Board, team: &mut Processor<'static>) -> Result<(), &'static str> {
        let words = board.words;
        let read = |i: usize| words[i].load(Relaxed);
        let layer = read(1) as usize;
        let rows = read(2) as usize;
        if !(board.first..board.first + board.layers).contains(&layer)
            || !(1..=ROWS).contains(&rows)
        {
            return Err("wrong board, layer or row count for host expert work");
        }
        let start = (layer - board.first) * LAYER;
        let four = board.panels.map(|p| &p[start..][..LAYER]);
        self.pairs.clear();
        self.jobs.clear();
        let mut counts = [0usize; EXPERTS];
        for row in 0..rows {
            let local = self.pairs.len();
            let mut used = false;
            for pick in 0..PICKS {
                let i = PICKS_AT + 2 * (row * PICKS + pick);
                let id = read(i);
                if id == u32::MAX {
                    continue;
                }
                let id = id as usize;
                if id >= EXPERTS || counts[id] == MAX_VISITS {
                    return Err("invalid host expert or too many rows for one expert");
                }
                if counts[id] != 0 && self.picks[id][counts[id] - 1].row == local {
                    return Err("duplicate host expert in one row");
                }
                self.picks[id][counts[id]] = Pick {
                    row: local,
                    weight: f32::from_bits(read(i + 1)),
                };
                counts[id] += 1;
                used = true;
            }
            if used {
                self.pairs.push(RowPair {
                    input: &words[INPUT + row * PAIRS..][..PAIRS],
                    output: &words[OUTPUT + row * PAIRS..][..PAIRS],
                });
            }
        }
        for (id, count) in counts.into_iter().enumerate().filter(|&(_, n)| n != 0) {
            let [a, b, c, d] = four.map(|panel| Quarter::panel(panel, id));
            let panels = [a?, b?, c?, d?];
            for block in self.picks[id][..count].chunks(LIMIT) {
                self.jobs.push(Request::new(panels, block)?);
            }
        }
        team.run(super::Source::Board(&self.pairs), &self.jobs)
    }
}

struct Running {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}
impl Drop for Running {
    fn drop(&mut self) {
        self.stop.store(true, Release);
        let join = self.join.take().expect("one owner of the service");
        join.thread().unpark();
        if join.join().is_err() {
            eprintln!("host expert service panicked")
        }
    }
}

fn start(mut boards: Vec<Board>, cpu: Vec<usize>, receiver: usize, x: Vec<Row>) -> Result<Running, String> {
    let (tx, rx) = mpsc::sync_channel(1);
    let stop = Arc::new(AtomicBool::new(false));
    let ended = stop.clone();
    let join = thread::Builder::new()
        .name("expert requests".into())
        .spawn(move || {
            if let Err(e) = super::pin(receiver) {
                let _ = tx.send(Err(e));
                return;
            }
            let run = with_workers(&cpu, ROWS, |team| {
                let mut rows = Rows::new();
                for board in &boards {
                    if let Err(why) = rows.measure(board, team, &x) {
                        let _ = tx.send(Err(io::Error::other(why)));
                        return;
                    }
                }
                drop(x);
                if tx.send(Ok(())).is_err() {
                    return;
                }
                let mut last = Instant::now();
                while !ended.load(Acquire) {
                    for board in &mut boards {
                        let next = board.words[0].load(Acquire);
                        if next == board.done {
                            continue;
                        }
                        let result = rows.answer(board, team);
                        if let Err(why) = result {
                            eprintln!("host expert request {next} failed: {why}");
                            board.words[17].store(1, Relaxed);
                        }
                        board.words[16].store(next, Release);
                        board.done = next;
                        if result.is_err() {
                            return;
                        }
                        last = Instant::now();
                    }
                    if last.elapsed() > super::IDLE {
                        thread::park_timeout(Duration::from_micros(50));
                    } else {
                        std::hint::spin_loop();
                    }
                }
            });
            if let Err(e) = run {
                let _ = tx.send(Err(e));
            }
        })
        .map_err(|e| e.to_string())?;
    let running = Running {
        stop,
        join: Some(join),
    };
    rx.recv()
        .map_err(|_| "expert service stopped at startup")?
        .map_err(|e: io::Error| e.to_string())?;
    Ok(running)
}

// A late card thread can run at SCHED_RR while it waits for the very
// worker it displaced. Give each a separate hardware thread. The receiver
// must also be able to run before the waiting cards can make progress.
struct Cpus {
    workers: Vec<usize>,
    cards: Vec<usize>,
    receiver: usize,
}

impl Cpus {
    /// So many workers, or as many as this machine has cores and threads for.
    /// Their speed is measured before the first word, so fewer of them get fewer experts.
    fn choose(most: usize, cards: usize) -> io::Result<Self> {
        let threads: Vec<_> = super::allowed()?.collect();
        Self::of(&threads, &super::one_a_core()?, most, cards).ok_or_else(|| {
            io::Error::other(format!(
                "host experts need a hardware thread per card, one for requests and one or more for experts, {} in all, found {}",
                cards + 2, threads.len()
            ))
        })
    }
    /// `cores` are those of the `threads` that are the first of their physical core.
    fn of(threads: &[usize], cores: &[usize], most: usize, cards: usize) -> Option<Self> {
        let n = most.min(cores.len()).min(threads.len().checked_sub(cards + 1)?);
        let workers = cores[..n].to_vec();
        if workers.is_empty() {
            return None;
        }
        let mut spare = threads.iter().copied().filter(|c| !workers.contains(c));
        let cards = spare.by_ref().take(cards).collect();
        let receiver = spare.next()?;
        Some(Self { workers, cards, receiver })
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::Cpus;

    /// `n` physical cores of two threads, numbered as Linux does: the second threads behind all first ones.
    fn machine(n: usize) -> (Vec<usize>, Vec<usize>) {
        ((0..2 * n).collect(), (0..n).collect())
    }

    #[test]
    fn every_card_and_the_receiver_keep_a_thread_on_large_and_small_machines() {
        // Physical cores, cards, then the workers that arithmetic leaves: at most 12, at most one a core, and cards + 1 threads beside them.
        for (n, cards, workers) in [(12, 8, 12), (24, 8, 12), (10, 8, 10), (8, 8, 7), (6, 8, 3), (5, 8, 1), (8, 4, 8), (4, 4, 3), (3, 4, 1)] {
            let (threads, cores) = machine(n);
            let c = Cpus::of(&threads, &cores, 12, cards).unwrap_or_else(|| panic!("{n} cores, {cards} cards"));
            assert_eq!((c.workers.len(), c.cards.len()), (workers, cards), "{n} cores, {cards} cards");
            let mut all = [&c.workers[..], &c.cards[..], &[c.receiver][..]].concat();
            all.sort_unstable();
            all.dedup();
            assert_eq!(all.len(), workers + cards + 1, "a thread twice");
            assert!(all.iter().all(|t| threads.contains(t)));
        }
        let (threads, cores) = machine(4);
        assert!(Cpus::of(&threads, &cores, 12, 8).is_none(), "eight threads for eight cards leave none for the experts");
        // Without a second thread a core: 12 cores, eight cards.
        let threads: Vec<_> = (0..12).collect();
        assert_eq!(Cpus::of(&threads, &threads, 12, 8).unwrap().workers.len(), 3);
    }
}

struct Load {
    sample: Option<Vec<Row>>,
    cpus: Option<Cpus>,
    panels: Vec<Option<Panel>>,
    exchange: Option<Mail>,
    running: Option<Running>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Duty {
    Reads,
    ReadsAndWrites,
}

/// All rank threads contribute their own completed grant. The last one
/// starts the workers before the runner's existing ready barrier.
pub struct Team(Mutex<Load>, Duty);

impl Team {
    pub(crate) fn new(cards: usize, duty: Duty) -> Self {
        assert!(matches!(cards, 4 | 8));
        let load = Load {
            sample: None,
            cpus: None,
            panels: vec![None; cards],
            exchange: None,
            running: None,
        };
        Self(Mutex::new(load), duty)
    }

    pub(crate) fn writes(&self) -> bool {
        self.1 == Duty::ReadsAndWrites
    }

    pub(crate) fn sample(&self, pack: &pack::Pack) -> Result<(), String> {
        let x = embeddings(pack).map_err(|e| e.to_string())?;
        let mut state = self.0.lock().map_err(|_| "failed host expert load")?;
        if state.sample.is_some() {
            return Err("duplicate calibration rows".into());
        }
        state.sample = Some(x);
        Ok(())
    }

    pub fn loaded(&self, rank: usize, panel: Panel, words: Mail) -> Result<(), String> {
        let mut state = self.0.lock().map_err(|_| "failed host expert load")?;
        let cards = state.panels.len();
        let layers = 40 * 4 / cards;
        let last = rank + 1 == cards;
        if rank >= cards
            || panel.len() != layers * LAYER
            || words.len() != if last { WORDS * cards / 4 } else { 0 }
        {
            return Err("wrong expert panel or exchange extent".into());
        }
        if state.panels[rank].replace(panel).is_some() {
            return Err("duplicate rank in host expert team".into());
        }
        if last {
            state.exchange = Some(words)
        }
        if state.cpus.is_none() {
            state.cpus = Some(Cpus::choose(12, cards).map_err(|e| e.to_string())?);
        }
        let cpus = state.cpus.as_ref().expect("processor placement chosen");
        super::pin(cpus.cards[rank]).map_err(|e| e.to_string())?;
        if state.panels.iter().all(Option::is_some) {
            let boards = state
                .panels
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .map(|(i, p)| Board {
                    panels: p.map(|q| q.expect("all grants are present")),
                    first: i * layers,
                    layers,
                    words: &state.exchange.expect("last rank granted its mailbox")[i * WORDS..]
                        [..WORDS],
                    done: 0,
                })
                .collect();
            eprintln!(
                "1214 host experts on cores {:?}, cards {:?}, receiver {}, {} board(s), through {MAX_VISITS} rows per expert, {:?}",
                cpus.workers, cpus.cards, cpus.receiver,
                cards / 4, self.1
            );
            let (workers, receiver) = (cpus.workers.clone(), cpus.receiver);
            let x = state.sample.take().ok_or("missing expert calibration rows")?;
            state.running = Some(start(boards, workers, receiver, x)?);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "board_test.rs"]
mod board_test;
