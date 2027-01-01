// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Copyright 2026 Proprietary Legal Intelligence LLC
//! V-4 mailbox.h. One writer and one reader per board. Only rows and
//! routing decisions move. A ticket owns both halves until its reply.

use super::learned::{Division, Learned};
use super::{
    EXPERTS, LIMIT, PICKS, Pick, Processor, Quarter, Request, Row, WIDTH, with_workers,
};
use pack::deepseek::words::LAYER;
use std::{
    io,
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{
            AtomicBool, AtomicU32, AtomicU64,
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
/// Each of a board's cards says here that its own part of a layer is done, if the processor was asked: the number of that request.
const HERE: usize = 4;

/// What lies in a board's mailbox beside the rows, in words. The cards' programs have the same numbers (kernels/common/mailbox.cuh).
pub(crate) mod room {
    use super::{Asked, EXPERTS, HERE, OUTPUT, PAIRS, PICKS, ROWS, WORDS};
    use std::ops::Range;
    use std::sync::atomic::{AtomicU32, Ordering::{Acquire, Relaxed, Release}};
    use units::PieceNo;

    /// The number of a prompt's last request, and of the last answer to one.
    pub(super) const TICKET: usize = 0;
    pub(super) const DONE: usize = 16;
    pub(super) const FAILED: usize = 17;
    /// Of how much of the missing experts the cards compute themselves, as twelve bytes: the cards have it from the letters.
    pub(super) const SHARES: usize = 8;
    /// Of so many orders in line each has its own place for what it leaves.
    const ORDERS: usize = 4;
    /// What each of forty layers chose for six rows. A word says which expert, and from bit 9 on of which order: the lower bits of its number.
    const LOG: usize = OUTPUT + ROWS * PAIRS;
    const LAYER: usize = 6 * PICKS;
    const LEFT: usize = LOG + ORDERS * 40 * LAYER;
    /// A round's request: 36 routes and its head, eight bytes each, which are zero until the first card has written them. Then what all four cards say of their rows.
    pub(super) const ASKS: usize = LEFT + ORDERS * 2 * 40 * EXPERTS;
    pub(crate) const BELLS: usize = ASKS + 80;
    /// The number of the last round's request that has its answer, for each of a card's twenty blocks that wait for it in 32 bytes of its own.
    pub(crate) const ANSWERED: usize = ASKS + 96;
    pub(crate) const WAITING: usize = 20;
    pub(crate) const APART: usize = 8;
    /// Only the processor's threads write and read this one (`Link`).
    pub(crate) const LINK: usize = ASKS + 256;
    const _: () = assert!(ASKS.is_multiple_of(16) && ANSWERED + WAITING * APART <= LINK && LINK < WORDS);

    pub(crate) fn shares(words: super::Mail) -> [i32; 3] {
        std::array::from_fn(|k| words[SHARES + k].load(Relaxed) as i32)
    }

    /// Expert number that no card writes: a log word left here has not come from any round.
    const EMPTY: u32 = 511;

    pub(crate) fn log(layers: &Range<usize>, piece: PieceNo) -> Range<usize> {
        let at = LOG + (piece.0 as usize % ORDERS * 40 + layers.start) * LAYER;
        at..at + layers.len() * LAYER
    }

    /// Mark every word of one round's log lane empty before it can be reused.
    pub(crate) fn clear_log(layers: &Range<usize>, piece: PieceNo, words: super::Mail) {
        for word in &words[log(layers, piece)] {
            word.store(EMPTY, Relaxed);
        }
    }

    /// Mark all log lanes of these layers empty before any round begins.
    pub(crate) fn clear_logs(layers: &Range<usize>, words: super::Mail) {
        for lane in 0..ORDERS as u64 {
            clear_log(layers, PieceNo(lane), words);
        }
    }

    /// Zero round-tagged mailbox words (`Bells`, `Answered`, `Here`) while no round is in flight.
    /// Zero is never a valid `mailbox::number(turn, layer) = turn * 64 + layer + 1` (layers are 0..40).
    pub(crate) fn clear_mailbox(words: super::Mail) {
        for word in &words[BELLS..BELLS + 4] {
            word.store(0, Release);
        }
        for word in words[ANSWERED..].iter().step_by(APART).take(WAITING) {
            word.store(0, Release);
        }
        for word in &words[HERE..HERE + 4] {
            word.store(0, Release);
        }
    }

    /// Clear `Bells`, `Answered`, and `Here` words still carrying this finished round's 26-bit turn tag.
    /// Safe while up to `runner::AHEAD` (4) later orders are in flight: piece numbers are strictly
    /// monotonic so 4 consecutive orders are at most 4 apart (`<< 2^26`) and never share this 26-bit
    /// tag; CAS leaves any newer round's tag or `Asked::BROKEN` untouched.
    pub(crate) fn clear_turn(piece: PieceNo, words: super::Mail) {
        let tag = piece.0 as u32 & ((1 << 26) - 1);
        let clear = |word: &AtomicU32| {
            let val = word.load(Acquire);
            if val != 0 && val != Asked::BROKEN && (val.wrapping_sub(1) >> 6) == tag {
                let _ = word.compare_exchange(val, 0, Release, Relaxed);
            }
        };
        for word in &words[BELLS..BELLS + 4] {
            clear(word);
        }
        for word in words[ANSWERED..].iter().step_by(APART).take(WAITING) {
            clear(word);
        }
        for word in &words[HERE..HERE + 4] {
            clear(word);
        }
    }

    /// The expert of a word in this order's log, or `EXPERTS` for no route. None: it is empty or another order's, and this one's has not come yet.
    pub(crate) fn logged(word: u32, piece: PieceNo) -> Option<u16> {
        let expert = (word & 511) as u16;
        (word >> 9 == piece.0 as u32 & (u32::MAX >> 9) && usize::from(expert) <= EXPERTS).then_some(expert)
    }

    /// Where a part of a prompt leaves the directory of these layers and how much each expert is used.
    pub(crate) fn left(layers: &Range<usize>, piece: PieceNo) -> [Range<usize>; 2] {
        let (at, words) = (LEFT + piece.0 as usize % ORDERS * 2 * 40 * EXPERTS, layers.len() * EXPERTS);
        [at..at + words, at + words..at + 2 * words]
    }
}

/// Microseconds since this program first asked, for what several threads compare. It runs over after an hour.
pub(crate) fn clock() -> u32 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_micros() as u32
}

/// Microseconds after the processor posts an answer during which the cards read it over PCIe, so expert copies stay off the link.
const ANSWER_TAKEN_US: u32 = 20;

/// Who has a board's link to the host. Copies of experts that are in line are what an answer would wait for: MEASURED on one card, from the answer until the sums are there
/// 27 us alone and 99 behind three pieces of 256 KiB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Link {
    Free,
    /// The processor is at work for a round, probably for so many microseconds more.
    Work(u32),
    /// The cards bring the answer.
    Answer,
}

impl Link {
    pub(crate) fn of(words: Mail) -> Self {
        Self::at(words[room::LINK].load(Acquire), clock())
    }

    /// Whether the processor is at work for a round, and when it will be through, or was: in one word, so that nobody finds the one new and the other old.
    pub(crate) fn said(works: bool, end: u32) -> u32 {
        end << 1 | u32::from(works)
    }

    fn at(said: u32, now: u32) -> Self {
        let left = (said & !1).wrapping_sub(now << 1).cast_signed() / 2;
        match said & 1 {
            1 => Self::Work(left.max(0).cast_unsigned()),
            _ if (0..ANSWER_TAKEN_US as i32).contains(&-left) => Self::Answer,
            _ => Self::Free,
        }
    }
}

type Panel = &'static [u8];
pub(crate) type Mail = &'static [AtomicU32];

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
    learned: Learned,
    /// The last round's layer, as long as a card is still at it.
    watch: Option<Watch>,
    /// How long a round's request took lately for each expert, in us.
    pace: f32,
}

impl Board {
    fn new(panels: [Panel; 4], first: usize, layers: usize, words: Mail) -> Self {
        let this = Self { panels, first, layers, words, done: 0, learned: Learned::new(), watch: None, pace: 300. };
        this.tell();
        this
    }

    /// The keeper takes it from here for the next letter.
    fn tell(&self) {
        for (word, bytes) in self.words[room::SHARES..].iter().zip(self.learned.table().as_chunks::<4>().0) {
            word.store(u32::from_le_bytes(*bytes), Relaxed);
        }
    }

    /// Looks at a layer that has its answer: once the last card is through, too, it says who waited for whom.
    fn look(&mut self) {
        let Some(watch) = &mut self.watch else { return };
        watch.look(self.words);
        if let Some(waited) = watch.waited() {
            self.learned.turn(watch.division, waited);
            self.watch = None;
            self.tell();
        }
    }
}

/// What a board asks: for whose number, in which layer, of how many rows, and what of the missing experts the cards have for themselves, as `Division` counts them.
#[derive(Clone, Copy)]
struct Asked {
    number: u32,
    layer: usize,
    rows: usize,
    whole: u32,
    /// A round's routes. A prompt's lie in the mailbox, for thousands of rows.
    routes: Option<[(u32, f32); 6 * PICKS]>,
}

impl Asked {
    /// In the lower half of each of a round's 37 words: it has come.
    const THERE: u32 = 1 << 31;
    /// For the cards in place of a number: this answer never comes.
    const BROKEN: u32 = u32::MAX;

    /// `done`: the last one.
    fn prompt(words: Mail, done: u32) -> Option<Self> {
        let number = words[room::TICKET].load(Acquire);
        let [layer, rows] = [1, 2].map(|at| words[at].load(Relaxed) as usize);
        (number != done).then_some(Self { number, layer, rows, whole: 0, routes: None })
    }

    /// Once the routes, the head and all four cards' rows are there. Then the next request finds the room empty.
    fn round(words: Mail) -> Option<Self> {
        let of = |word: u64| (word as u32, (word >> 32) as u32);
        // SAFETY: the area begins at a multiple of 64 bytes, and the cards write each of its 37 words with one store of eight bytes.
        let slots: &[AtomicU64; 6 * PICKS + 1] = unsafe { &*words[room::ASKS..room::BELLS].as_ptr().cast() };
        let [routes @ .., head] = slots;
        let (what, number) = of(head.load(Acquire));
        if what == 0 || words[room::BELLS..][..4].iter().any(|bell| bell.load(Acquire) != number) {
            return None;
        }
        let routes = routes.each_ref().map(|slot| of(slot.load(Acquire)));
        if routes.iter().any(|&(word, _)| word == 0) {
            return None;
        }
        slots.iter().for_each(|slot| slot.store(0, Relaxed));
        let routes = routes.map(|(word, gain)| (if word == u32::MAX { word } else { word & !Self::THERE }, f32::from_bits(gain)));
        let what = what & !Self::THERE;
        Some(Self { number, layer: (what & 63) as usize, rows: (what >> 6 & 7) as usize, whole: what >> 12, routes: Some(routes) })
    }

    /// How much of a round's experts is the processor's.
    fn experts(&self) -> f32 {
        let mut asked: Vec<u32> = self.routes.iter().flatten().map(|&(word, _)| word).filter(|&word| word != u32::MAX).collect();
        asked.sort_unstable();
        asked.dedup();
        asked.iter().map(|word| 1. - (word >> 16) as f32 / super::INNER as f32).sum()
    }

    /// Which expert a route wants, with how many of its first blocks left out, and its weight. None: nothing of the processor.
    fn route(&self, words: Mail, at: usize) -> Option<(usize, usize, f32)> {
        let (word, gain) = match &self.routes {
            Some(routes) => routes[at],
            None => {
                let [word, gain] = [0, 1].map(|half| words[PICKS_AT + 2 * at + half].load(Relaxed));
                (word, f32::from_bits(gain))
            }
        };
        (word != u32::MAX).then_some(((word & 0xffff) as usize, (word >> 16) as usize, gain))
    }
}

/// When the cards were through with their own part of a layer, and when the answer was there.
struct Watch {
    number: u32,
    division: Division,
    cards: [Option<Instant>; 4],
    answer: Option<Instant>,
}

impl Watch {
    /// From a request on.
    const fn new(number: u32) -> Self {
        Self { number, division: Division { experts: 0, routes: 0, tiles: 0 }, cards: [None; 4], answer: None }
    }

    fn look(&mut self, words: Mail) {
        for (at, word) in self.cards.iter_mut().zip(&words[HERE..]).filter(|(at, _)| at.is_none()) {
            if word.load(Relaxed) == self.number {
                *at = Some(Instant::now());
            }
        }
    }

    /// So many us the last card was through before the answer was there; below zero it was there first. None: somebody is still at it.
    fn waited(&self) -> Option<f32> {
        /// From the answer's last word until a card has seen it.
        const ANSWER: f32 = 2.;
        let last = self.cards.iter().copied().collect::<Option<Vec<_>>>()?.into_iter().max()?;
        let answer = self.answer?;
        Some(ANSWER + (answer - last).as_secs_f32() * 1e6 - (last - answer).as_secs_f32() * 1e6)
    }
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

    /// What this request's layer missed, all together. `whole`: how many experts the cards have for themselves, and with how many routes.
    fn division(&self, whole: u32) -> Division {
        let whole = whole as usize;
        self.jobs.iter().fold(Division { experts: whole & 0xff, routes: whole >> 8, tiles: super::INNER * (whole & 0xff) }, |all, job| {
            Division { experts: all.experts + 1, routes: all.routes + job.rows, tiles: all.tiles + job.done }
        })
    }

    // Use the same mailbox path as a round. The first pass wakes the workers.
    // Rotate experts even between sizes so none of the samples reuses hot panels.
    fn measure(&mut self, board: &Board, team: &mut Processor<'static>, x: &[Row]) -> Result<(), &'static str> {
        const SAMPLES: usize = 9;
        let words = board.words;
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
        let mut times = [[0; 4]; SAMPLES + 1];
        for (sample, pass) in times.iter_mut().enumerate() {
            for (slot, n) in [1, 4, 16, 64].into_iter().enumerate() {
                for row in 0..n {
                    words[PICKS_AT + 2 * row * PICKS].store((4 * sample + slot) as u32, Relaxed);
                }
                let start = Instant::now();
                self.answer(board, &Asked { number: 0, layer: board.first, rows: n, whole: 0, routes: None }, team, || ())?;
                let us = u32::try_from(start.elapsed().as_nanos().div_ceil(1000))
                    .map_err(|_| "expert time does not fit the board clock")?;
                if us == 0 {
                    return Err("expert clock did not advance");
                }
                pass[slot] = us;
            }
        }
        let costs: [u32; 4] = std::array::from_fn(|slot| {
            let mut samples = times.map(|pass| pass[slot]);
            samples[1..].sort_unstable();
            samples[1 + SAMPLES / 2]
        });
        // The prompt planner reads 1/4/16/64 in consecutive words starting at 20.
        for (word, us) in words[20..].iter().zip(costs) {
            word.store(us, Release);
        }
        eprintln!("1214 layer {} processor us per expert at 1/4/16/64 rows {costs:?}", board.first);
        Ok(())
    }

    fn answer(&mut self, board: &Board, asked: &Asked, team: &mut Processor<'static>, meanwhile: impl FnMut()) -> Result<(), &'static str> {
        let words = board.words;
        let &Asked { layer, rows, .. } = asked;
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
        // So many blocks of each the cards compute: of one expert at most a part, the same for all its rows (kernels/experts/host.cuh).
        let mut done = [0; EXPERTS];
        let mut part = None;
        for row in 0..rows {
            let local = self.pairs.len();
            let mut used = false;
            for pick in 0..PICKS {
                let Some((id, blocks, weight)) = asked.route(words, row * PICKS + pick) else { continue };
                if id >= EXPERTS || counts[id] == MAX_VISITS {
                    return Err("invalid host expert or too many rows for one expert");
                }
                if counts[id] == 0 {
                    done[id] = blocks;
                }
                if done[id] != blocks || (blocks != 0 && *part.get_or_insert(id) != id) {
                    return Err("the cards compute parts of two experts, or two parts of one");
                }
                if counts[id] != 0 && self.picks[id][counts[id] - 1].row == local {
                    return Err("duplicate host expert in one row");
                }
                self.picks[id][counts[id]] = Pick {
                    row: local,
                    weight,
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
        for (id, count) in counts.into_iter().enumerate().filter(|&(id, n)| n != 0 && Some(id) != part) {
            let panels = quarters(four, id)?;
            for block in self.picks[id][..count].chunks(LIMIT) {
                self.jobs.push(Request::new(panels, block)?);
            }
        }
        if let Some(id) = part {
            self.jobs.push(Request::new(quarters(four, id)?, &self.picks[id][..counts[id]])?.after(done[id])?);
        }
        team.run(super::Source::Board(&self.pairs), &self.jobs, meanwhile)
    }
}

/// An expert's four quarters, from the four cards' panels of a layer.
fn quarters(four: [Panel; 4], id: usize) -> Result<[Quarter<'static>; 4], &'static str> {
    let [a, b, c, d] = four.map(|panel| Quarter::panel(panel, id));
    Ok([a?, b?, c?, d?])
}

/// To each of a card's blocks that wait for a round's answer in a place of its own.
fn answer(words: Mail, number: u32) {
    words[room::ANSWERED..].iter().step_by(room::APART).take(room::WAITING).for_each(|word| word.store(number, Release));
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
                        board.look();
                        let words = board.words;
                        let Some(asked) = Asked::round(words).or_else(|| Asked::prompt(words, board.done)) else { continue };
                        let (round, came) = (asked.routes.is_some(), clock());
                        let experts = asked.experts();
                        if round {
                            words[room::LINK].store(Link::said(true, came.wrapping_add((board.pace * experts) as u32)), Release);
                        }
                        let mut watch = Watch::new(asked.number);
                        let result = rows.answer(board, &asked, team, || watch.look(words));
                        if let Err(why) = result {
                            eprintln!("host expert request {} of layer {} failed: {why}", asked.number, asked.layer);
                        }
                        if round && result.is_ok() {
                            answer(words, asked.number);
                            watch.answer = Some(Instant::now());
                            words[room::LINK].store(Link::said(false, clock()), Release);
                            board.pace += (clock().wrapping_sub(came) as f32 / experts - board.pace) / 16.;
                            watch.division = rows.division(asked.whole);
                            board.watch = Some(watch);
                        } else {
                            words[room::FAILED].store(result.is_err().into(), Relaxed);
                            words[room::DONE].store(asked.number, Release);
                            board.done = asked.number;
                        }
                        if result.is_err() {
                            // Nobody answers any more, on no board.
                            boards.iter().for_each(|board| answer(board.words, Asked::BROKEN));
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
        Self::of(&threads, &super::one_a_core()?, super::memory::half()?, most, cards).ok_or_else(|| {
            io::Error::other(format!(
                "host experts need a hardware thread per card, one for requests and one or more for experts, {} in all, found {}",
                cards + 2, threads.len()
            ))
        })
    }
    /// `cores` are those of the `threads` that are the first of their physical core, and `half` says in which half of the processor one is. Both halves give as many
    /// workers, and those of the first one come first (processor.rs, HALVES). Whoever shares a core with a worker takes some of it, so both halves have as many of these, too.
    fn of(threads: &[usize], cores: &[usize], half: impl Fn(usize) -> usize, most: usize, cards: usize) -> Option<Self> {
        let by_turns = |cpus: &mut dyn Iterator<Item = usize>| -> Vec<usize> {
            let (first, second): (Vec<_>, Vec<_>) = cpus.partition(|&cpu| half(cpu) == 0);
            let (mut one, mut other) = (first.into_iter(), second.into_iter());
            let mut both = vec![];
            while both.len() < both.len() + one.len() + other.len() {
                both.extend(one.next());
                both.extend(other.next());
            }
            both
        };
        let n = most.min(cores.len()).min(threads.len().checked_sub(cards + 1)?);
        let mut workers = by_turns(&mut cores.iter().copied());
        workers.truncate(n);
        workers.sort_by_key(|&cpu| (half(cpu), cpu));
        if workers.is_empty() {
            return None;
        }
        let mut spare = by_turns(&mut threads.iter().copied().filter(|cpu| !workers.contains(cpu))).into_iter();
        let cards = spare.by_ref().take(cards).collect();
        let receiver = spare.next()?;
        Some(Self { workers, cards, receiver })
    }
}

#[cfg(test)]
mod request_tests {
    use super::*;

    /// What the first card writes for a layer, eight bytes at a time: 36 routes and the head, each with bit 31 of its lower half set.
    fn writes(words: Mail, number: u32, [layer, rows, whole]: [u32; 3], routes: &[(u32, f32)]) -> Vec<(usize, u64)> {
        assert_eq!(words.len(), WORDS);
        let slot = |k: usize, low: u32, high: u32| (room::ASKS + 2 * k, u64::from(high) << 32 | 1 << 31 | u64::from(low));
        let routes = (0..36).map(|k| routes.get(k).map_or(slot(k, u32::MAX, 0), |&(what, gain)| slot(k, what, gain.to_bits())));
        routes.chain([slot(36, layer | rows << 6 | whole << 12, number)]).collect()
    }

    fn put(words: Mail, (at, value): (usize, u64)) {
        words[at + 1].store((value >> 32) as u32, Relaxed);
        words[at].store(value as u32, Release);
    }

    #[test]
    fn a_round_is_served_once_all_its_words_and_all_four_bells_are_there() {
        let words: Mail = Vec::from_iter((0..WORDS).map(|_| AtomicU32::new(0))).leak();
        // Two rows: expert 17 for a route of each, 5 tiles of its 18 computed by the cards, and expert 200 whole.
        let routes: Vec<_> = (0..12).map(|k| match k { 1 | 7 => (17 | 5 << 16, 0.25 * k as f32), 3 => (200, 0.5), _ => (u32::MAX, 0.) }).collect();
        let number = 9 * 64 + 23 + 1;
        let request = writes(words, number, [23, 2, 3 | 4 << 8], &routes);
        // The words come in any order. Nothing is served before the last of the 37, nor before the last bell, and a bell of the layer before does not count.
        for last in [0, 11, 36] {
            for bell in &words[room::BELLS..][..4] {
                bell.store(number, Relaxed);
            }
            for (k, &word) in request.iter().enumerate().filter(|&(k, _)| k != last) {
                assert!(Asked::round(words).is_none(), "served before word {k}");
                put(words, word);
            }
            words[room::BELLS + 2].store(number - 1, Relaxed);
            put(words, request[last]);
            assert!(Asked::round(words).is_none(), "served without the third card's rows");
            words[room::BELLS + 2].store(number, Relaxed);
            let asked = Asked::round(words).expect("everything is there");
            assert_eq!((asked.number, asked.layer, asked.rows, asked.whole), (number, 23, 2, 3 | 4 << 8));
            assert_eq!([1, 3, 7].map(|at| asked.route(words, at)), [Some((17, 5, 0.25)), Some((200, 0, 0.5)), Some((17, 5, 1.75))]);
            assert!((0..36).filter(|at| ![1, 3, 7].contains(at)).all(|at| asked.route(words, at).is_none()));
            assert_eq!(asked.experts(), 1. + (1. - 5. / super::super::INNER as f32));
            // The room is empty for the next one.
            assert!(Asked::round(words).is_none());
            assert!(words[room::ASKS..][..74].iter().all(|word| word.load(Relaxed) == 0));
        }
    }

    #[test]
    fn copies_leave_the_link_to_an_answer() {
        let taken = ANSWER_TAKEN_US;
        // Also where the clock runs over.
        for end in [1_000, 5, u32::MAX - 3] {
            let at = |works, after: i32| Link::at(Link::said(works, end), end.wrapping_add_signed(after));
            assert_eq!([-300, -1, 0, 40].map(|after| at(true, after)), [Link::Work(300), Link::Work(1), Link::Work(0), Link::Work(0)]);
            assert_eq!([0, taken as i32 - 1, taken as i32, 1_000_000].map(|after| at(false, after)), [Link::Answer, Link::Answer, Link::Free, Link::Free]);
        }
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
            let c = Cpus::of(&threads, &cores, |_| 0, 12, cards).unwrap_or_else(|| panic!("{n} cores, {cards} cards"));
            assert_eq!((c.workers.len(), c.cards.len()), (workers, cards), "{n} cores, {cards} cards");
            let mut all = [&c.workers[..], &c.cards[..], &[c.receiver][..]].concat();
            all.sort_unstable();
            all.dedup();
            assert_eq!(all.len(), workers + cards + 1, "a thread twice");
            assert!(all.iter().all(|t| threads.contains(t)));
        }
        let (threads, cores) = machine(4);
        assert!(Cpus::of(&threads, &cores, |_| 0, 12, 8).is_none(), "eight threads for eight cards leave none for the experts");
        // Without a second thread a core: 12 cores, eight cards.
        let threads: Vec<_> = (0..12).collect();
        assert_eq!(Cpus::of(&threads, &threads, |_| 0, 12, 8).unwrap().workers.len(), 3);
    }

    #[test]
    fn both_halves_of_a_processor_get_as_many_workers_and_as_many_others() {
        // Twelve cores, six in each half, their second threads behind them: as Linux numbers a Threadripper PRO 3945WX that is cut in two.
        let (threads, cores) = machine(12);
        let c = Cpus::of(&threads, &cores, |cpu| cpu % 12 / 6, 12, 4).unwrap();
        assert_eq!((c.workers, c.cards, c.receiver), ((0..12).collect(), vec![12, 18, 13, 19], 14));
        // Two processors with eight cores each, numbered by turns, and six workers.
        let (threads, cores) = machine(16);
        let c = Cpus::of(&threads, &cores, |cpu| cpu % 2, 6, 4).unwrap();
        assert_eq!((c.workers, c.cards, c.receiver), (vec![0, 2, 4, 1, 3, 5], vec![6, 7, 8, 9], 10));
        // One half of which this program may use a single core.
        let c = Cpus::of(&[0, 1, 2, 3, 8, 9, 10, 11, 12], &[0, 1, 2, 3, 8], |cpu| cpu / 8, 12, 4).unwrap();
        assert_eq!((c.workers, c.cards, c.receiver), (vec![0, 1, 2, 8], vec![3, 9, 10, 11], 12));
    }
}

struct Load {
    sample: Option<Vec<Row>>,
    cpus: Option<Cpus>,
    panels: Vec<Option<Panel>>,
    exchange: Option<Mail>,
    running: Option<Running>,
}

/// All rank threads contribute their own completed grant. The last one
/// starts the workers before the runner's existing ready barrier.
pub struct Team(Mutex<Load>, super::memory::Memory);

impl Team {
    pub(crate) fn new(cards: usize) -> Self {
        assert!(matches!(cards, 4 | 8));
        let load = Load {
            sample: None,
            cpus: None,
            panels: vec![None; cards],
            exchange: None,
            running: None,
        };
        Self(Mutex::new(load), super::memory::Memory::default())
    }

    /// Where a card's experts are to lie: beside the workers that will compute them.
    pub(crate) fn homes(&self, card: usize) -> Result<Vec<u32>, String> {
        self.1.homes(card % 4 * super::HALVES / 4, (40 * 4 * LAYER) as u64).map_err(|why| format!("a place for the experts in the host's memory: {why}"))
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
                .map(|(i, p)| {
                    let words = &state.exchange.expect("last rank granted its mailbox")[i * WORDS..][..WORDS];
                    Board::new(p.map(|q| q.expect("all grants are present")), i * layers, layers, words)
                })
                .collect();
            eprintln!(
                "1214 host experts on cores {:?}, cards {:?}, receiver {}, {} board(s), through {MAX_VISITS} rows per expert",
                cpus.workers, cpus.cards, cpus.receiver,
                cards / 4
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
