// SPDX-License-Identifier: Apache-2.0
use crate::family::{FEATURES, Memory, PASS};
use crate::read::sweep::{Group, Turn};
use crate::read::Traffic;
use crate::sight::{self, Eyes, FILLER};
use crate::tower::See;
use crate::{Engram, Lexicon, Table, Wanted, verify};
use desk::{Chance, Chunk, Depth, Drafts, Draw, Order, Overlap, Prompt, Save, Start};
use model::{Letter, Part, Plan, Said, Step, numbers};
use std::{
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};
use units::{LastRow, PieceNo, Pos, Rows, Word};

/// Every part of an interrupted prompt stays on its own board until sent.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct Shape {
    sweep: Turn,
    pub(crate) traffic: Traffic,
    pub(crate) run: Option<Run>,
    pub(crate) receipt: Option<usize>,
    tick: Option<crate::read::assist::Tick>,
    /// Board P guesses on in this slot.
    pub(crate) onward: Option<usize>,
    /// The first board looks at a picture.
    pub(crate) see: Option<See>,
}
impl Shape {
    /// Nothing to do.
    const NONE: Self = Self { sweep: Turn::Ordinary, traffic: Traffic::Cards, run: None, receipt: None, tick: None, onward: None, see: None };
}
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Run {
    pub slot: usize,
    pub rows: i32,
    /// Tokens between this pass and the prompt boundary.
    pub after: i32,
    pub layers: Range<usize>,
    pub begin: bool,
    pub finish: bool,
    pub job: Job,
    /// Of the rail to the next board: a pass has one of the banks 1 to 3, a round one of the two places in bank zero.
    pub bank: usize,
    /// Some of its rows are a picture's.
    pub seen: bool,
    /// From layer 20 on its rows see no row before it.
    pub alone: bool,
}
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum Job {
    Short,
    Read,
    Last { save: bool },
    Write,
}

/// One validation and one pair of file handles per family. Cache the first
/// failure as well so a second rank cannot silently switch the source.
/// To lock and check 203 GB takes about a minute. The cards load meanwhile.
pub(crate) struct HostFiles {
    config: json::Object,
    mode: Engram,
    tables: Option<PathBuf>,
    /// The last row from the drive, for whoever waits with a limit.
    pub(crate) row: LastRow,
    opened: OnceLock<Result<(PathBuf, Arc<Lexicon>), String>>,
}
impl HostFiles {
    pub fn new(config: json::Object) -> Self {
        Self {
            config,
            mode: Engram::Memory,
            tables: None,
            row: LastRow::default(),
            opened: OnceLock::new(),
        }
    }
    pub fn select(&mut self, mode: Engram, tables: PathBuf) -> Result<(), String> {
        if self.opened.get().is_some() {
            return Err("Engram tables already opened".into());
        }
        self.mode = mode;
        self.tables = Some(tables);
        Ok(())
    }
    /// Reads on a thread of its own. `get` waits for it, or reads itself where nobody has begun.
    pub(crate) fn begin(self: &Arc<Self>, folder: &Path) -> Result<(), String> {
        let (files, folder) = (self.clone(), folder.to_owned());
        let read = move || drop(files.get(&folder));
        std::thread::Builder::new().name("host tables".into()).spawn(read).map(drop).map_err(|e| format!("a thread for the host tables: {e}"))
    }
    pub(crate) fn get(&self, folder: &Path) -> Result<Arc<Lexicon>, String> {
        let (root, tables) = self
            .opened
            .get_or_init(|| {
                let tables = self.tables.clone().unwrap_or_else(|| folder.join("engram"));
                let lexicon = Lexicon::open_at(folder, &self.config, self.mode, &tables, self.row.clone())
                    .map_err(|e| format!("Engram at {}: {e}", folder.display()))?;
                Ok((folder.to_owned(), lexicon.staffed().map_err(|e| format!("threads for the host tables: {e}"))?))
            })
            .as_ref()
            .map_err(Clone::clone)?;
        if folder != root {
            return Err("different Engram folders for one family".into());
        }
        Ok(tables.clone())
    }
}

enum Binding {
    OtherBoard,
    Waiting(Arc<HostFiles>),
    Coming(Arc<HostFiles>, PathBuf),
    Ready(Arc<Lexicon>),
}

pub(crate) enum Experts {
    Resident,
    Waiting(Arc<pack::Head>),
    Open(pack::deepseek::recut::Panels),
    Loaded,
}

pub struct Share {
    pub(crate) m: Memory,
    experts: Experts,
    tables: Binding,
    // Position tags stop a missing input from being treated as padding.
    recent: Vec<[Option<(u32, Word)>; 256]>,
    eyes: Eyes,
}

pub(crate) fn prompt(order: &Order, board: usize) -> Option<(&Prompt, usize, usize, usize)> {
    match order {
        // A pack without the extra planes executes an entire X chunk
        // at its release, and the desk gives it whole turns alone.
        Order::Part { work, .. } if work.len() == 5 && board == 0 => work[2]
            .as_ref().map(|w| (&w.chunk, 0, 1, 1)),
        Order::Part { work, .. } if work.len() == 5 => work[board + 2]
            .as_ref().map(|w| (&w.chunk, w.first as usize, w.end as usize, w.of as usize)),
        Order::Part { work, .. } => work[board]
            .as_ref()
            .map(|w| (&w.chunk, w.first as usize, w.end as usize, w.of as usize)),
        Order::Read { chunks, .. } => {
            let [Chunk::Read(p)] = &chunks[..] else {
                panic!("one 1214 prompt per pass")
            };
            Some((p, 0, 1, 1))
        }
        Order::Write { .. } | Order::Guess { .. } | Order::See { .. } => None,
    }
}

/// The words that a chunk reads.
pub(crate) fn chunk(p: &Prompt) -> &[Word] {
    &p.words[p.from.0 as usize..][..p.rows.0 as usize]
}


/// The rows for a full chunk that lies so many chunks behind this one.
fn whole(table: Table, chunk: &Prompt, behind: usize) -> Wanted {
    let rows = PASS as usize;
    Wanted { table, words: chunk.words.clone(), from: chunk.from.0 as usize + behind * rows, rows }
}

/// The rows that the first stage needs for its pieces of this order: before layer 1 of the youngest chunk, and those that go to the next board with the oldest one.
pub(crate) fn needed(run: &Overlap) -> [Option<Wanted>; 2] {
    let of = |age: usize, piece: u8, table| run.0[age].as_ref().filter(|w| (w.first..w.end).contains(&piece)).map(|w| whole(table, &w.chunk, 0));
    [of(0, 1, Table::BeforeOne), of(2, 15, Table::BeforeFourteen)]
}

/// The rows that a shared run needs next. The chunk behind the youngest one begins with the next turn of the first stage, the middle one leaves it at that turn's end: so there is a turn's
/// time, a quarter of a second and more, for what takes some milliseconds.
pub(crate) fn coming(run: &Overlap) -> impl Iterator<Item = Wanted> {
    let [youngest, middle, ..] = run.0;
    let next = youngest.as_ref().filter(|w| w.first < w.end).map(|w| whole(Table::BeforeOne, &w.chunk, 1));
    let next = next.filter(|of| of.from + of.rows + Overlap::MIN_TAIL.0 as usize <= of.words.len());
    next.into_iter().chain(middle.as_ref().map(|w| whole(Table::BeforeFourteen, &w.chunk, 0)))
}

fn writing(order: &Order) -> Option<&desk::Round> {
    if let Order::Write { rounds, .. } = order {
        let [r] = &rounds[..] else {
            panic!("one 1214 writer per round")
        };
        assert!(
            r.parents.is_empty()
                && r.scores.is_empty()
                && r.words.len() == r.rows.0 as usize
                && (1..=6).contains(&r.rows.0),
            "expected an explicit chain"
        );
        Some(r)
    } else {
        None
    }
}

/// One row of six takes this part of a full round's time. The drafter knows how sure each of its five guesses is, and the last board keeps as many as bring the
/// most words for the time. MEASURED, twelve V100s, 2026-12-29, one chat: 9.0, 9.8, 10.5, 11.3, 12.1 and 12.9 ms for a round of one to six rows, 8.2 and 0.78 a row, that is
/// 6 % of a full round. But the drafter is a little too modest about code: of 0.03, 0.05, 0.07 and 0.09, each with the same six answers of 1,024 words, 0.05 wrote fastest, 0.6 % faster than 0.07
/// and 2.8 % where a program follows a short question. The answers were the same word for word, and as fast to within 1 % between 0.03 and 0.07 for all others.
const ROW: f32 = 0.05;
/// No guess costs anything: all five are given, however unsure.
const FREE: f32 = -1.0;
/// The same while a layer of somebody's prompt goes between two rounds: ESTIMATE, 0.3 ms on the first board of some 21 from round to round, and a little behind it.
const ROW_BESIDE_PROMPT: f32 = 0.02;

/// As the last board's draw takes it. A word is the best of logit / temperature + noise, and the noise hangs on the key, the word's place and the word alone: the
/// text is the same however many guesses a round has.
fn dice(draw: Draw, row: f32) -> [i32; 4] {
    let ([lo, hi], temperature) = match draw {
        Draw::Greedy => ([0; 2], 0.0),
        Draw::Sampled(d) => {
            assert!(plain(&draw), "1214 draws from the whole vocabulary");
            (pair(d.seed()), d.temperature())
        }
    };
    [lo, hi, temperature.to_bits() as i32, row.to_bits() as i32]
}

/// Whether the cards can draw so: the likeliest word, or any word at a temperature. They do not cut the vocabulary by top_k, top_p or min_p.
pub fn plain(draw: &Draw) -> bool {
    match draw {
        Draw::Greedy => true,
        Draw::Sampled(d) => d.top_k() == 0 && d.top_p() == 1.0 && d.min_p() == 0.0,
    }
}

impl Share {
    pub(crate) fn new(m: Memory, slots: u8, files: &Arc<HostFiles>, eyes: Eyes, experts: Experts) -> Self {
        let tables = if m.stage.layers().start == 0 {
            Binding::Waiting(files.clone())
        } else {
            Binding::OtherBoard
        };
        Self {
            experts,
            m,
            tables,
            recent: vec![[None; 256]; slots as usize],
            eyes,
        }
    }
    /// Processor preflight only. A real pack must use Part::bind.
    pub fn bind_source(&mut self, tables: Arc<Lexicon>) -> Result<(), String> {
        let Binding::Waiting(files) = &self.tables else {
            return Err("unexpected Engram binding".into());
        };
        if files.config.get("host_tables").is_some() || files.opened.get().is_some() {
            return Err("cannot replace packed Engram with unchecked data".into());
        }
        self.tables = Binding::Ready(tables);
        Ok(())
    }

    pub(crate) fn tables(&self) -> &Arc<Lexicon> {
        let Binding::Ready(tables) = &self.tables else { panic!("bind 1214 host tables before serving") };
        tables
    }

    fn program(&self, s: &Shape) -> Vec<Step> {
        let mut steps = vec![];
        s.sweep.steps(self, s.traffic, &mut steps);
        if let Some(tick) = &s.tick {
            tick.steps(&self.m, &mut steps);
        }
        if let (Some(tower), Some(see)) = (&self.m.tower, &s.see) {
            tower.steps(&self.m, see, &mut steps);
        }
        steps.extend(crate::round::steps(self, s));
        // An intermediate tail can still need Y's layers while nothing
        // behind layer 27 can reach this chunk. Both ends send only keys.
        if self.m.fast.is_some() && s.run.as_ref().is_some_and(Run::mirror_only) {
            for step in &mut steps {
                if let Step::Run(doors::Launch::LinksStage(d)) = step
                    && d.mirror.is_some()
                {
                    d.wide = None;
                    d.pre = None;
                    d.blocks = None;
                }
            }
        }
        steps
    }

    /// The three words before this place of a slot, which a round's first table row hangs on.
    pub(crate) fn before(&self, slot: usize, at: u32) -> [Word; 3] {
        std::array::from_fn(|j| {
            let Some(p) = at.checked_sub(3 - j as u32) else { return FILLER };
            let (pos, id) = self.recent[slot][p as usize % 256].expect("missing 1214 history");
            assert_eq!(pos, p, "stale 1214 history");
            id
        })
    }

    pub fn shape(&self, order: &Order) -> Shape {
        let board = self.m.rank.index() / 4;
        let cap = self.m.cap;
        let layers = self.m.stage.layers();
        let tick = self.m.assist.as_ref().and_then(|_| crate::read::assist::Tick::of(order, self.m.stage));
        let sweep = Turn::of(&self.m, order);
        let run = if sweep.owns_pass() || tick.is_some() && board == 0 {
            None
        } else if let Some(r) = writing(order) {
            assert!(r.from.plus(r.rows).0 <= cap);
            Some(Run {
                slot: r.slot.0 as usize,
                rows: r.rows.0 as i32,
                after: 0,
                layers,
                begin: true,
                finish: true,
                job: Job::Write,
                bank: order.piece().0 as usize % 2,
                seen: false,
                alone: false,
            })
        } else {
            prompt(order, board).map(|(p, first, end, of)| {
                if Group::is(p) {
                    return Group::last_layers(&self.m, p, first, end, of);
                }
                assert!(
                    first < end
                        && end <= of
                        && p.from.plus(p.rows).0 <= cap
                        && p.rows.0 > 0
                        && p.rows.0 <= PASS as u32
                );
                assert!(p.scores.is_none(), "expected unmodified scores");
                let seen = sight::any(chunk(p));
                // A round's own programs read up to six rows, and they know words alone.
                assert!(!seen || self.m.sight.is_some() && p.rows.0 > 6, "a picture's rows that nobody can place");
                assert!(
                    matches!(p.save, None | Some(Save::Prompt))
                        && p.last.is_none_or(|d| plain(&d))
                );
                assert!(
                    matches!(p.start, None | Some(Start::Empty | Start::Slot { .. })),
                    "unbound store"
                );
                let job = match (p.depth, p.last) {
                    (Depth::First { layers: 21 }, None) => Job::Short,
                    (Depth::All | Depth::Alone { from: 20 }, Some(_)) => Job::Last {
                        save: p.save.is_some(),
                    },
                    (Depth::All, None) => Job::Read,
                    _ => panic!("invalid 1214 depth"),
                };
                let n = if job == Job::Short {
                    layers.end.min(21).saturating_sub(layers.start)
                } else {
                    layers.len()
                };
                let at = |part| layers.start + n * part / of;
                Run {
                    slot: p.slot.0 as usize,
                    rows: p.rows.0 as i32,
                    after: i32::try_from(p.words.len() - p.from.plus(p.rows).0 as usize)
                        .expect("prompt length"),
                    layers: at(first)..at(end),
                    begin: first == 0,
                    finish: end == of,
                    job,
                    // Bank zero must remain free while readers wait downstream.
                    bank: 1 + p.no.0 as usize % 3,
                    seen,
                    alone: matches!(p.depth, Depth::Alone { .. }),
                }
            })
        };
        if let Order::Guess { slot, .. } = order {
            return self.guess(slot.0.into());
        }
        if let Some(see) = See::of(order) {
            return self.see(see);
        }
        let receipt = (!order.answers().is_empty()).then_some(order.piece().0 as usize % 2);
        let reads = run.as_ref().is_some_and(|r| r.rows > 6) || sweep.asks_processor();
        let traffic = if self.m.prices.is_none() || !reads {
            Traffic::Cards
        } else if matches!(order, Order::Part { work, .. } if work.iter().flatten().filter(|w| w.first < w.end).count() > 1) {
            Traffic::Together
        } else {
            Traffic::Alone
        };
        Shape { run, receipt, tick, sweep, traffic, ..Shape::NONE }
    }

    /// Board P guesses on in this slot, and tells the host itself. The other boards have nothing to do with it.
    fn guess(&self, slot: usize) -> Shape {
        Shape { onward: self.m.onward.map(|_| slot), ..Shape::NONE }
    }

    /// The first board has the tower. The others have nothing to do with it.
    fn see(&self, see: See) -> Shape {
        Shape { see: self.m.tower.as_ref().map(|_| see), ..Shape::NONE }
    }

    /// Board P's letter for that. `word` stands at `at`: the last of a round that nobody has checked yet.
    fn guess_on(&self, piece: PieceNo, at: Pos, slot: usize, word: Word, draw: Draw, letter: &mut Letter) {
        let Some(five) = self.m.onward else { return };
        assert!(sight::text(word), "invalid 1214 text input");
        let [lo, hi] = pair(piece.0);
        let numbers = [1, at.0 as i32, 0, 0, lo, hi, slot as i32, 5];
        letter.numbers(self.m.head, numbers.into_iter().chain(dice(draw, FREE)));
        letter.numbers(five.meta, numbers);
        letter.numbers(five.words, [word.0 as i32, OPEN, OPEN, OPEN, OPEN]);
        // The drafter fills in its words, and takes the 1 away where one of them is none.
        // NONE is a valid reply. A word the drafter never wrote must fail decoding.
        const UNWRITTEN: i32 = -3;
        letter.numbers(self.m.plan.answer, [lo, hi, 1].into_iter().chain([NONE; 6]).chain([UNWRITTEN; 5]));
    }

    /// The first board's letter for a part of the tower's work.
    fn look(&self, piece: PieceNo, see: &See, samples: Option<&[u8]>, letter: &mut Letter) {
        let [lo, hi] = pair(piece.0);
        letter.numbers(self.m.head, [1, see.place as i32, 0, 0, lo, hi, 0, see.grid.rows() as i32].into_iter().chain(dice(Draw::Greedy, ROW)));
        if see.begins() {
            self.m.tower.as_ref().expect("a tower").told(self.m.rank.index() % 4, see, samples, letter);
        }
    }

    // A short chat can only take the text dispatch, even with a tower in the pack.
    fn warms_pictures(&self) -> bool {
        self.m.sight.is_some() && self.m.cap > 6
    }

    fn warm(&self, job: Job, n: i32, slot: usize, parity: usize, seen: bool) -> Shape {
        let n = n.min(self.m.cap as i32);
        let mut layers = self.m.stage.layers();
        if job == Job::Short {
            layers.end = layers.start.max(layers.end.min(21));
        }
        Shape {
            run: Some(Run {
                slot,
                rows: n,
                after: if job == Job::Short { 3072 } else { 0 },
                layers,
                begin: true,
                finish: true,
                job,
                // A pass leaves its packet as it was sent. Bank zero is the rounds', and the first of them would take it for its own.
                bank: if job == Job::Write { parity } else { 1 },
                seen,
                alone: false,
            }),
            receipt: (job != Job::Short).then_some(parity),
            ..Shape::NONE
        }
    }

    /// Check the two row dispatches at their bounds, each decode width,
    /// every cut point, rail and receipt. An interrupted pass consists of
    /// adjacent singleton steps with the same kept state. A smaller pass
    /// uses prefixes of those same allocations. Check the exact list again
    /// when materialising an unrecorded shape.
    pub fn audit_shapes(&self) -> Result<(), String> {
        self.each_shape(|s, steps| {
            self.plan().audit(steps).map_err(|e| format!("rank {} {s:?}: {e}", self.m.rank.index()))
        })
    }

    /// Every kind of shape that an order can ask of this card, with its steps.
    fn each_shape(&self, mut visit: impl FnMut(&Shape, &[Step]) -> Result<(), String>) -> Result<(), String> {
        let mut audit = |s: Shape| visit(&s, &self.program(&s));
        for receipt in [None, Some(0), Some(1)] {
            audit(Shape { receipt, ..Shape::NONE })?;
        }
        for see in See::all().filter(|_| self.m.tower.is_some()) {
            audit(self.see(see))?;
        }
        // Uneven quarters take a different transfer path from a full
        // pass. At 9 rows the last rank owns none. At 23 (served bread)
        // all four own rows and the single board must use no rail.
        for rows in [9, 23, 512, 515] {
            if rows <= self.m.cap as i32 {
                let mut shape = self.warm(Job::Last { save: true }, rows, 0, 0, false);
                shape.run.as_mut().unwrap().alone = rows >= 512;
                audit(shape)?;
            }
        }
        let seen = if self.warms_pictures() { &[false, true][..] } else { &[false] };
        for slot in 0..self.m.slots.len() {
            if self.m.onward.is_some() {
                audit(self.guess(slot))?;
            }
            if self.m.assist.is_some() {
                for tick in seen.iter().flat_map(|&seen| crate::read::assist::Tick::check(self.m.cap, self.m.stage, slot, seen)) {
                    audit(Shape { tick: Some(tick), ..Shape::NONE })?;
                }
            }
            for n in 1..=6.min(self.m.cap as i32) {
                for parity in 0..2 {
                    audit(self.warm(Job::Write, n, slot, parity, false))?;
                }
            }
            for job in [
                Job::Short,
                Job::Read,
                Job::Last { save: false },
                Job::Last { save: true },
            ] {
                for (n, &seen) in [1, 6, 7, PASS as i32].into_iter().flat_map(|n| seen.iter().map(move |seen| (n, seen))) {
                    if n > self.m.cap as i32 && n != PASS as i32 || seen && n <= 6 {
                        continue;
                    }
                    let mut s = self.warm(job, n, slot, 0, seen);
                    for (bank, receipt) in [None, Some(0), Some(1)].into_iter().enumerate() {
                        s.receipt = receipt;
                        s.run.as_mut().unwrap().bank = bank + 1;
                        audit(s.clone())?;
                    }
                    let layers = s.run.as_ref().unwrap().layers.clone();
                    for i in layers.clone() {
                        let r = s.run.as_mut().unwrap();
                        r.begin = i == layers.start;
                        r.finish = i + 1 == layers.end;
                        r.layers = i..i + 1;
                        s.receipt = None;
                        audit(s.clone())?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn engram(&self, r: &Run) -> [bool; 2] {
        let entry = self.m.stage.layers().start == 0;
        [
            entry && r.layers.contains(&1),
            entry && (r.layers.contains(&14) || self.m.stage == crate::Stage::X && r.finish),
        ]
    }
}

pub(crate) fn pair(n: u64) -> [i32; 2] {
    [n as i32, (n >> 32) as i32]
}
fn word(id: i32) -> Result<Word, String> {
    u32::try_from(id).ok().map(Word).filter(|&word| sight::text(word)).ok_or_else(|| format!("invalid text id {id}"))
}

impl Part for Share {
    type Shape = Shape;
    fn bind(&mut self, folder: &Path) -> Result<(), String> {
        match &self.experts {
            Experts::Resident => (),
            Experts::Waiting(checked) => {
                let rank = self.m.rank.index();
                let path = folder.join(format!("rank{rank}.hpk"));
                let resident = pack::Pack::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                if checked.rank != self.m.rank || resident.head().json() != checked.json() {
                    return Err(format!("rank {rank} resident pack head changed before binding target experts"));
                }
                if rank == 0 && let Some(team) = &self.m.team {
                    team.sample(&resident)?;
                }
                self.experts = Experts::Open(pack::deepseek::recut::Panels::open(folder, checked)
                    .map_err(|e| format!("rank {rank} target experts: {e}"))?);
            }
            Experts::Open(_) | Experts::Loaded => return Err("target experts already bound".into()),
        }
        if let Some(borrow) = &self.m.borrow {
            borrow.bind(folder, &mut self.m.plan.fixed)?;
            self.m.borrow = None;
        }
        match (&self.m.sight, std::mem::replace(&mut self.eyes, Eyes::Planned)) {
            (None, _) => {}
            (Some(sight), Eyes::File(file)) => {
                sight.read(&file, &mut self.m.plan.fixed)?;
                if let Some(tower) = &mut self.m.tower {
                    tower.bind(file);
                }
            }
            (Some(_), _) => return Err("a plan with pictures, and no file of them, or one already bound".into()),
        }
        match &self.tables {
            Binding::OtherBoard => return Ok(()),
            Binding::Coming(..) | Binding::Ready(_) => return Err("Engram already bound".into()),
            Binding::Waiting(files) => self.tables = Binding::Coming(files.clone(), folder.to_owned()),
        }
        Ok(())
    }
    fn host_range(&self) -> Option<Range<u64>> {
        self.m.panels.map(|s| s.at..s.end())
    }
    fn host_exchange(&self) -> u64 {
        let rank = self.m.rank;
        if self.m.team.is_some() && rank.index() + 1 == rank.count() {
            rank.count() as u64 / 4 * crate::processor::service::BYTES
        } else { 0 }
    }
    fn host_loaded(&mut self, panel: &'static [u8], mail: &'static [std::sync::atomic::AtomicU32]) -> Result<(), String> {
        if let Some(team) = &self.m.team {
            team.loaded(self.m.rank.index(), panel, mail)?;
        }
        Ok(())
    }
    fn fill_host(&mut self, into: &mut [u8]) -> Result<(), String> {
        let Experts::Open(panels) = &mut self.experts else {
            return Err("no bound target panels to load".into());
        };
        panels.fill(into).map_err(|e| e.to_string())?;
        self.experts = Experts::Loaded;
        Ok(())
    }
    fn beside(&self) -> Vec<(Arc<pack::Pack>, model::Spot)> {
        self.m.tower.iter().filter_map(crate::tower::Tower::beside).collect()
    }
    fn settle(&mut self) -> Result<(), String> {
        if !matches!(self.experts, Experts::Resident | Experts::Loaded) {
            return Err("target experts were not loaded".into());
        }
        if let Binding::Coming(files, folder) = &self.tables {
            self.tables = Binding::Ready(files.get(folder)?);
        }
        Ok(())
    }
    fn plan(&self) -> &Plan {
        &self.m.plan
    }
    /// Board P reads its quarter of the head in five bits, and the full one word by word: it makes both out of what the pack has. The room for
    /// that is the streams of a prompt's pass, which no pass has filled yet.
    fn begin(&self) -> Vec<Step> {
        let few = self.m.fast.as_ref().and_then(|f| f.few);
        let make = |f: crate::family::Few| {
            let matrix = self.m.span("six.head");
            doors::draft::SparkPanel { matrix, room: self.m.read.wide.part(0, matrix.bytes), panel: f.panel, miss: f.miss }.into()
        };
        self.m.preload.iter().copied().chain(few.map(make)).collect()
    }
    fn recorded(&self) -> Vec<Shape> {
        // The widest first. A round has as many rows as its guesses are worth.
        let slots = 0..self.m.slots.len();
        let all = slots.clone().flat_map(|slot| (0..2).map(move |parity| (slot, parity)));
        let rounds = all.flat_map(|(slot, parity)| (1..=6).rev().map(move |rows| self.warm(Job::Write, rows, slot, parity, false)));
        // As many on each board, though only the last one has anything to do: at the start all cards begin every round together.
        rounds.chain(slots.filter(|_| self.m.fast.is_some() && self.m.panels.is_none()).map(|slot| self.guess(slot))).collect()
    }
    fn others(&self) -> Vec<Shape> {
        let mut words = [Job::Last { save: true }, Job::Short].map(|job| self.warm(job, 7, 0, 0, false));
        if self.m.prices.is_some() && self.m.cap >= 7 {
            words[0].traffic = Traffic::Measure;
        }
        // As many on each board: all cards begin together. The tower's programs, and those that take a picture's rows.
        let pictures = self.warms_pictures().then(|| [self.see(See::least()), self.warm(Job::Short, 7, 0, 0, true)]);
        words.into_iter().chain(pictures.into_iter().flatten()).collect()
    }
    fn steps(&self, s: &Shape) -> Vec<Step> {
        let steps = self.program(s);
        self.plan()
            .audit(&steps)
            .unwrap_or_else(|e| panic!("invalid 1214 program {s:?}: {e}"));
        steps
    }
    fn blank(&self, s: &Shape, letter: &mut Letter) {
        if let Some(see) = &s.see {
            self.look(PieceNo(0), see, None, letter);
            return;
        }
        let Some(r) = &s.run else {
            self.guess_on(PieceNo(0), Pos(0), s.onward.unwrap_or(0), Word(0), Draw::Greedy, letter);
            return;
        };
        letter.numbers(self.m.head, [1, 0, 0, 0, 0, 0, r.slot as i32, r.rows].into_iter().chain(dice(Draw::Greedy, ROW)));
        letter.put(self.m.ids.part(0, r.rows as u64 * 4)).fill(0);
        if let Some(tower) = self.m.tower.as_ref().filter(|_| r.seen) {
            tower.no_sources(r.rows, letter);
        }
        for (take, spot) in self.engram(r).into_iter().zip(self.m.features) {
            if take {
                letter.put(spot.part(0, r.rows as u64 * FEATURES)).fill(0);
            }
        }
    }
    fn letter(&mut self, order: &Order, letter: &mut Letter) -> Shape {
        let s = self.shape(order);
        s.sweep.letter(self, order, letter);
        if s.sweep.opens() {
            // The rounds behind a prompt that ends with this group look up their table rows with the words before their own.
            let (p, ..) = prompt(order, 0).expect("a group without its chunk");
            let end = p.from.plus(p.rows).0;
            for at in end.saturating_sub(256)..end {
                self.recent[p.slot.0 as usize][at as usize % 256] = Some((at, p.words[at as usize]));
            }
        }
        let [lo, hi] = pair(order.piece().0);
        if let Some(step) = Overlap::of(order) && let Some(space) = &self.m.assist {
            // Of a chunk that has nothing to do in this order the card still has what it was told last.
            for w in step.0[..3].iter().flatten().filter(|w| w.first < w.end) {
                let p = &w.chunk;
                let [a,b] = pair(p.no.0);
                letter.numbers(space.meta[p.no.0 as usize % 3],
                    [1, p.from.0 as i32, a, b, lo, hi, p.slot.0 as i32, p.rows.0 as i32]);
            }
            if self.m.stage == crate::Stage::X {
                // The run opens with the chat's first chunk: its slot goes on from the copy of the last prompt.
                if step.opens() && let Some(Start::Slot { from_copy: true, .. }) = step.0[0].as_ref().and_then(|w| w.chunk.start) {
                    let slot = &self.m.slots[step.0[0].as_ref().unwrap().chunk.slot.0 as usize];
                    letter.copy(slot.history, slot.saved);
                }
                if let Some(w) = step.0[0].as_ref().filter(|w| w.first == 0 && w.end > 0) {
                    let ids = chunk(&w.chunk);
                    letter.numbers(self.m.ids, sight::told(ids));
                    if sight::any(ids) {
                        sight::kinds(ids, letter.put(space.rows[w.chunk.no.0 as usize % 3].kinds));
                        self.m.tower.as_ref().expect("a tower").sources(&w.chunk, letter);
                    }
                }
                for (of, dest) in needed(&step).into_iter().zip(self.m.features) {
                    if let Some(of) = of {
                        self.tables().rows(&of, letter.put(dest));
                    }
                }
                for of in coming(&step) {
                    self.tables().ahead(&of);
                }
            }
        }
        if let Order::Guess { piece, from, words, draw, slot, .. } = order {
            self.guess_on(*piece, from.plus(Rows(5)), slot.0.into(), words[5], *draw, letter);
            return s;
        }
        if let (Order::See { piece, picture, .. }, Some(see)) = (order, &s.see) {
            self.look(*piece, see, Some(picture.picture.samples()), letter);
            return s;
        }
        let Some(r) = &s.run else {
            letter.numbers(self.m.head, [1, 0, 0, 0, lo, hi, 0, 0].into_iter().chain(dice(Draw::Greedy, ROW)));
            return s;
        };
        let slot = &self.m.slots[r.slot];
        let mut past = [FILLER; 3];
        let mut text = None;
        let (from, no, ids, draw, row) = if let Some(w) = writing(order) {
            let at = w.from.0;
            if self.m.stage.layers().start == 0 {
                past = self.before(r.slot, at);
            }
            (at, w.no.0 as u64, w.words.as_slice(), w.draw, if w.beside_prompt { ROW_BESIDE_PROMPT } else { ROW })
        } else {
            let (p, ..) = prompt(order, self.m.rank.index() / 4).expect("active prompt");
            text = Some(p);
            // Of a group the last board passes only the rows that end the prompt.
            let at = (p.from.plus(p.rows).0 - r.rows as u32) as usize;
            if r.begin
                && let Some(start) = p.start
            {
                assert_eq!(start.at(), p.from);
                assert!(p.from.0.is_multiple_of(16), "resume at a pair boundary");
                if matches!(
                    start,
                    Start::Slot {
                        from_copy: true,
                        ..
                    }
                ) {
                    letter.copy(slot.history, slot.saved);
                }
            }
            let n = at.min(3);
            past[3 - n..].copy_from_slice(&p.words[at - n..at]);
            (at as u32, p.no.0, &p.words[at..at + r.rows as usize], p.last.unwrap_or(Draw::Greedy), ROW)
        };
        let [a, b] = pair(no);
        letter.numbers(self.m.head, [1, from as i32, a, b, lo, hi, r.slot as i32, r.rows].into_iter().chain(dice(draw, row)));
        if self.m.stage.layers().start == 0 || matches!(r.job, Job::Write | Job::Last { .. }) {
            letter.numbers(self.m.ids.part(0, ids.len() as u64 * 4), sight::told(ids));
        }
        // They lie there until this board is through with the chunk.
        if r.begin && r.seen {
            sight::kinds(ids, letter.put(self.m.read.kinds.part(0, r.rows as u64)));
            if let Some(tower) = &self.m.tower {
                tower.sources(text.expect("a round of writing has no pictures"), letter);
            }
        }
        for ((take, spot), table) in self
            .engram(r)
            .into_iter()
            .zip(self.m.features)
            .zip([Table::BeforeOne, Table::BeforeFourteen])
        {
            if take {
                let room = letter.put(spot.part(0, r.rows as u64 * FEATURES));
                match text {
                    Some(p) if ids.len() >= self.tables().shared_from() => {
                        self.tables().rows(&Wanted { table, words: p.words.clone(), from: from as usize, rows: ids.len() }, room);
                    }
                    _ => self.tables().gather(table, past, ids, room).expect("Engram read failed"),
                }
            }
        }
        if r.begin && self.m.stage.layers().start == 0 {
            let recent = &mut self.recent[r.slot];
            // A copied prompt can resume with fewer than three new ids.
            for (j, &id) in past.iter().enumerate() {
                if let Some(p) = from.checked_sub(3 - j as u32) {
                    recent[p as usize % 256] = Some((p, id));
                }
            }
            for (j, &id) in ids.iter().enumerate() {
                let p = from + j as u32;
                recent[p as usize % 256] = Some((p, id));
            }
        }
        s
    }
    fn said(&self, order: &Order, answer: &[u8]) -> Result<Vec<Said>, String> {
        if order.answers().is_empty() {
            return Ok(vec![]);
        }
        if answer.len() != 56 {
            return Err("expected a 56-byte 1214 report".into());
        }
        let a: Vec<_> = numbers(answer).collect();
        if a[..2] != pair(order.piece().0) {
            return Err("stale 1214 report".into());
        }
        if let Order::Guess { .. } = order {
            return Ok(vec![Said { words: vec![], logs: None, drafts: further(&a)? }]);
        }
        let writer = writing(order);
        let n = writer.map_or(1, |r| r.words.len());
        let keep = usize::try_from(a[2]).map_err(|_| "negative accepted count")?;
        if !(1..=n).contains(&keep) {
            return Err(broken(order, n, a[2], &a[3..]));
        }
        let words = a[3..3 + keep]
            .iter()
            .copied()
            .map(word)
            .collect::<Result<Vec<_>, _>>()?;
        if a[3 + keep..9].iter().any(|&v| v != -1) {
            return Err("unused 1214 target rows filled".into());
        }
        if let Some(r) = writer {
            let prefix = verify(&r.words[..keep], &words)?;
            if prefix.0 as usize != keep || (keep < n && words[keep - 1] == r.words[keep]) {
                return Err("report did not stop at the first disagreement".into());
            }
        }
        let (proposals, numbers) = guesses(&a[9..])?;
        if !numbers {
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| {
                eprintln!("deepseek: the drafter gave no number for {}. The words are right, but come one by one until it is through with that text. This is said once.", asked(order));
            });
        }
        Ok(vec![Said {
            logs: None,
            words,
            drafts: Drafts {
                chances: vec![],
                words: proposals,
                parents: vec![],
            },
        }])
    }
}

/// In a guess's place on the last board's report: not worth its row; and the same because its certainty is no number (kernels/draft/flash.cu, note).
const NONE: i32 = -1;
const NO_NUMBER: i32 = -2;

/// The word of a place that the drafter is to fill.
const OPEN: i32 = 128799;

/// What may follow the words that are being checked, and how likely each is right with all before it, if those are.
fn further(report: &[i32]) -> Result<Drafts, String> {
    if report[2] != 1 {
        return Err("1214 guessed on with what is no word".into());
    }
    let (words, _) = guesses(&report[9..])?;
    let mut all = 1.0;
    let chances = report[crate::draft::SURE as usize / 4..].iter().take(words.len()).map(|&sure| {
        all /= 1.0 + (-f32::from_bits(sure as u32)).exp();
        Chance::of(all).ok_or_else(|| format!("1214 guessed on with a chance of {all}"))
    });
    Ok(Drafts { chances: chances.collect::<Result<_, _>>()?, words, parents: vec![] })
}

/// The guesses that are worth their rows, and whether the drafter gave a number for each of the five.
fn guesses(report: &[i32]) -> Result<(Vec<Word>, bool), String> {
    let none = |v: &i32| matches!(*v, NONE | NO_NUMBER);
    let (worth, rest) = report.split_at(report.iter().position(none).unwrap_or(report.len()));
    if !rest.iter().all(none) {
        return Err("1214 guess behind one that is not worth its row".into());
    }
    Ok((worth.iter().copied().map(word).collect::<Result<_, _>>()?, !rest.contains(&NO_NUMBER)))
}

/// Which round or which prompt an order's report answers.
fn asked(order: &Order) -> String {
    match (writing(order), prompt(order, 2)) {
        (Some(r), _) => format!("a round of slot {} behind {} words", r.slot.0, r.from.0),
        (None, Some((p, ..))) => format!("the end of a prompt of slot {}, {} words", p.slot.0, p.from.0 + p.rows.0),
        (None, None) => "a pass that nobody asked for a word".into(),
    }
}

/// Why a report cannot be believed: what it answers, and what stands where its words belong. The words themselves stay out of the log.
fn broken(order: &Order, rows: usize, kept: i32, words: &[i32]) -> String {
    let there: String = words.iter().map(|&w| if w == NONE { '-' } else if word(w).is_ok() { 'w' } else { '!' }).collect();
    format!("{}, {rows} rows: {kept} accepted (0 says that a score was not finite), words and guesses {there}", asked(order))
}

#[cfg(test)]
mod tests {
    use super::*;
    use units::{ChatNo, PieceNo, Pos, RoundNo, Rows, SlotNo};

    #[test]
    fn only_a_complete_guess_answers_its_own_piece() {
        use model::{Family, Wishes};
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
        let mut fit = family.fit(32 << 30, &Wishes { longest: Some(Pos(4096)), chats: Some(2), ..Wishes::default() }).unwrap();
        for lo in [6i32, 7] {
            let order = Order::Guess {
                piece: PieceNo((3 << 32) + lo as u64), chat: ChatNo(1), slot: SlotNo(1),
                from: Pos(254), words: [5, 6, 7, 8, 9, 10].map(Word), draw: Draw::Greedy,
            };
            assert_eq!(order.teller(12), 8);
            for (rank, part) in fit.parts.iter_mut().enumerate() {
                let shape = part.shape(&order);
                assert!(shape.receipt.is_none() && shape.run.is_none());
                assert_eq!(shape.onward, (rank >= 8).then_some(1));
                let steps = part.steps(&shape);
                if rank < 8 {
                    assert!(steps.is_empty());
                    continue;
                }
                let answer = part.plan().answer;
                assert!(matches!(steps.last(), Some(Step::Copy { to, from }) if *to == answer.part(12, 20) && *from == part.m.confidence));
                let five = part.m.onward.unwrap();
                let mut room = [0u8; 256];
                let mut letter = Letter::new(&mut room);
                assert_eq!(part.letter(&order, &mut letter), shape);
                let parts = letter.parts().to_vec();
                let bytes = |spot: doors::Spot| {
                    let &(s, at) = parts.iter().find(|(s, _)| s.at <= spot.at && s.end() >= spot.end()).unwrap();
                    let i = at + (spot.at - s.at) as usize;
                    &room[i..i + spot.bytes as usize]
                };
                assert_eq!(numbers(bytes(five.meta)).collect::<Vec<_>>(), [1, 259, 0, 0, lo, 3, 1, 5]);
                assert_eq!(numbers(bytes(five.words)).collect::<Vec<_>>(), [10, 128799, 128799, 128799, 128799]);
                let blank = bytes(answer);
                let mut report = blank.to_vec();
                report[12..32].fill(0);
                report[36..].copy_from_slice(&[11i32, 12, 13, 14, 15].map(i32::to_le_bytes).concat());
                let said = part.said(&order, &report).unwrap();
                assert!(said[0].words.is_empty());
                assert_eq!(said[0].drafts.words, [11, 12, 13, 14, 15].map(Word));
                for i in [0, 4] {
                    report[i] ^= 2; // wrong piece, same parity
                    assert!(part.said(&order, &report).is_err());
                    report[i] ^= 2;
                }
                for i in (12..32).chain(36..56).step_by(4) {
                    let mut torn = report.clone();
                    torn[i..i + 4].copy_from_slice(&blank[i..i + 4]);
                    assert!(part.said(&order, &torn).is_err(), "accepted missing field at byte {i}");
                }
                assert!(part.said(&order, blank).is_err());
            }
        }
    }

    /// A card with experts in the host's memory carries nothing for programs that never run there: what it saves holds experts.
    #[test]
    fn with_experts_in_the_hosts_memory_every_array_of_a_card_is_read() {
        use model::{Family, Wishes};
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let config = root.at("config").object().unwrap();
        let sizes = crate::Sizes::read(config).unwrap();
        for cards in [4, 8] {
            let images: Vec<_> = (0..cards).map(|rank| crate::Image::with_planes(&sizes, pack::Rank::new(rank, cards).unwrap()).unwrap()).collect();
            let index = include_str!("../tests/index.sha256").trim();
            let heads: Vec<_> = images.iter().map(|image| image.reserved_head(config.clone(), index).unwrap()).collect();
            let family = crate::DeepSeek::read(&heads.iter().collect::<Vec<_>>()).unwrap();
            let fit = family.fit(33_775_157_248, &Wishes { chats: Some(1), ..Wishes::default() }).unwrap();
            // One card of each board: the four differ in nothing but their quarter.
            for (image, part) in images.iter().zip(&fit.parts).step_by(4) {
                let mut read = Vec::new();
                part.each_shape(|_, steps| {
                    for step in steps {
                        match step {
                            Step::Run(launch) => read.extend(launch.touches().into_iter().map(|(_, _, spot)| spot)),
                            Step::Copy { from, .. } => read.push(*from),
                        }
                    }
                    Ok(())
                })
                .unwrap();
                read.sort();
                read.dedup();
                for array in &image.stripes {
                    let whole = part.m.plan.weights.part(array.offset as u64, array.bytes() as u64);
                    // The parts of a bundle begin at multiples of ALIGN, so less than that between two of them is nothing's.
                    let spots = read.iter().filter(|spot| spot.on == whole.on && spot.meets(whole)).map(|spot| (spot.at, spot.end()));
                    let mut unread = whole.at;
                    for (at, end) in spots.chain([(whole.end(), whole.end())]) {
                        assert!(
                            at < unread + pack::ALIGN as u64,
                            "{cards} cards, rank {}: nothing reads {} from byte {} to {}",
                            image.rank.index(), array.name, unread - whole.at, at - whole.at,
                        );
                        unread = unread.max(end);
                    }
                }
            }
        }
    }

    #[test]
    fn the_last_board_hears_how_to_draw() {
        // as floats 0.05 is 3d4ccccd, 0.02 is 3ca3d70a and 0.7 is 3f333333
        assert_eq!(dice(Draw::Greedy, ROW), [0, 0, 0, 0x3d4c_cccd]);
        assert_eq!(dice(Draw::Greedy, ROW_BESIDE_PROMPT), [0, 0, 0, 0x3ca3_d70a]);
        let draw = |top_p, top_k, min_p| Draw::new(0.7, top_p, top_k, min_p, 0x1234_5678_9abc_def0).unwrap();
        assert_eq!(dice(draw(1.0, 0, 0.0), ROW), [0x9abc_def0_u32 as i32, 0x1234_5678, 0x3f33_3333, 0x3d4c_cccd]);
        assert!(plain(&Draw::Greedy) && plain(&draw(1.0, 0, 0.0)));
        // the cards do not cut the vocabulary
        assert!(![draw(0.95, 0, 0.0), draw(1.0, 40, 0.0), draw(1.0, 0, 0.05)].iter().any(plain));
    }

    #[test]
    fn a_guess_without_a_certainty_is_no_guess_and_is_told() {
        let words = |n: &[u32]| n.iter().map(|&w| Word(w)).collect::<Vec<_>>();
        assert_eq!(guesses(&[5, 6, 7, 8, 9]), Ok((words(&[5, 6, 7, 8, 9]), true)));
        assert_eq!(guesses(&[5, 6, -1, -1, -1]), Ok((words(&[5, 6]), true)));
        // the third guess has no certainty; the two behind it hang on it
        assert_eq!(guesses(&[5, 6, -2, -2, -2]), Ok((words(&[5, 6]), false)));
        assert_eq!(guesses(&[5, -1, -1, -2, -2]), Ok((words(&[5]), false)));
        assert!(guesses(&[5, -2, 6, -1, -1]).is_err() && guesses(&[129280, -1, -1, -1, -1]).is_err());
    }

    #[test]
    fn a_guess_behind_guesses_is_as_likely_as_all_before_it_together() {
        // The drafter's certainties are logits: 0 is one half, the logarithm of three is three quarters.
        let report = |sure: [f32; 5], words: [i32; 5]| [7, 0, 1].into_iter().chain(sure.map(|s| s.to_bits() as i32)).chain([NONE]).chain(words).collect::<Vec<_>>();
        let parts = |of: &[f32]| of.iter().map(|&p| Chance::of(p).unwrap()).collect::<Vec<_>>();
        let found = further(&report([0.; 5], [5, 6, 7, 8, 9])).unwrap();
        assert_eq!((found.words, found.chances), ([5, 6, 7, 8, 9].map(Word).to_vec(), parts(&[0.5, 0.25, 0.125, 0.0625, 0.03125])));
        let found = further(&report([3f32.ln(), 0., 40., 40., 40.], [5, 6, 7, 8, 9])).unwrap();
        assert_eq!(found.chances, parts(&[0.75, 0.375, 0.375, 0.375, 0.375]));
        // The third has no certainty: it and what hangs on it are left out.
        let found = further(&report([0., 0., f32::NAN, 0., 0.], [5, 6, NO_NUMBER, NO_NUMBER, NO_NUMBER])).unwrap();
        assert_eq!((found.words, found.chances), ([5, 6].map(Word).to_vec(), parts(&[0.5, 0.25])));
        // The drafter has taken the 1 away, or has put in what is no word.
        let mut spoiled = report([0.; 5], [5, 6, 7, 8, 9]);
        spoiled[2] = 0;
        assert!(further(&spoiled).is_err() && further(&report([0.; 5], [5, 129280, 7, 8, 9])).is_err());
    }

    #[test]
    fn a_broken_report_says_what_it_answers_and_keeps_the_words_to_itself() {
        let round = desk::Round {
            words: vec![Word(5); 3],
            parents: vec![],
            no: RoundNo(7),
            chat: ChatNo(1),
            slot: SlotNo(2),
            from: Pos(1800),
            rows: Rows(3),
            draw: Draw::Greedy,
            scores: vec![],
            pages: Default::default(),
            beside_prompt: false, copies_on: false,
        };
        let order = Order::Write { piece: PieceNo(42651), rounds: vec![round] };
        let text = broken(&order, 3, 0, &[17, -1, -1, -1, -1, -1, 129280, 4, -1, -1, -1]);
        assert_eq!(text, "a round of slot 2 behind 1800 words, 3 rows: 0 accepted (0 says that a score was not finite), words and guesses w-----!w---");
    }
}
