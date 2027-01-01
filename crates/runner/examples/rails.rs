// SPDX-License-Identifier: Apache-2.0
//! Run the real startup, weight reader, graph recorder, queues, fault
//! checks and desk. The only model work here is moving a checked row
//! across the boards and returning a selection of its words.
use card::{Done, Fault, Layout, Machine, peers};
use desk::{Ask, Chunk, DeepSeekV41, Desk, Draw, Layers, Order, Pos, Question, Rows, Settings, Time, Word};
use doors::{Kernels, On, Spot, links};
use model::{Lay, Letter, Part, Plan, Said, Step};
use pack::{Crc32c, Head, Pack, Rank};
use runner::{Bare, Errand, Receipt};
use std::fs::File;
use std::io::{Error, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::time::Duration;
use units::CardNo;

const ROWS: u64 = 192;
const FIRST: u64 = 7;
const STRIDE: u64 = 1 << 20;
const BANK: u64 = (64 + ROWS * 23133).next_multiple_of(256);
const MAIL: u64 = 16 * BANK;
const WAIT: Duration = Duration::from_secs(30);

/// Make a transport-only image with one real weight. Exercise direct I/O
/// and every CRC instead of requiring the complete model to fit the pair.
fn cut(source: &Path, out: &Path, cards: usize) -> std::io::Result<()> {
    let pack = Pack::open(source)?;
    let old = pack.head();
    let w = old
        .tensors
        .iter()
        .find(|t| matches!(t.layout, pack::Layout::Fp16) && t.bytes < pack::STEP)
        .ok_or_else(|| Error::other("no small FP16 tensor"))?;
    let mut data = vec![0; pack::STEP];
    File::open(source)?.read_exact_at(&mut data[..w.bytes], (pack.data_offset() + w.offset) as u64)?;
    let crc = Crc32c::new()?;
    std::fs::create_dir(out)?;
    for i in 0..cards {
        let head = Head {
            family: "rail_trial".into(),
            drafter: None,
            rank: Rank::new(i, cards)?,
            data_bytes: data.len(),
            crc32c: vec![crc.checksum(&data)],
            tensors: vec![pack::Weight { offset: 0, ..w.clone() }],
            ..old.clone()
        };
        let json = head.json().to_string().into_bytes();
        let mut first = b"HONEYPK\0".to_vec();
        for word in [1, json.len() as u32, crc.checksum(&json), 0] {
            first.extend(word.to_le_bytes());
        }
        first.extend(json);
        first.resize(first.len().next_multiple_of(pack::STEP), 0);
        let mut f = File::create_new(out.join(format!("rank{i}.hpk")))?;
        f.write_all(&first)?;
        f.write_all(&data)?;
        f.sync_all()?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Shape {
    rows: u32,
    begin: bool,
    finish: bool,
    bank: usize,
    answer: Option<usize>,
}

struct Test {
    stale: bool,
    rank: usize,
    last: usize,
    plan: Plan,
    boxes: [Spot; 4],
    meta: Spot,
    wide: [Spot; 2],
    pre: Spot,
    mirror: Spot,
    blocks: Spot,
    checks: Spot,
}

impl Test {
    fn new(rank: usize, cards: usize, stale: bool) -> Self {
        let mut lay = Lay::default();
        let own = lay.take(256 + 6 * STRIDE);
        let boxes = std::array::from_fn(|lane| {
            let peer = rank / 4 * 4 + lane;
            Spot {
                on: if peer == rank { On::Here } else { On::Peer(peer as u8) },
                ..own
            }
        });
        if cards == 12 && rank / 4 == 1 {
            lay.take(4 * BANK);
        }
        let weights = lay.take(pack::STEP as u64);
        let meta = lay.take(32);
        let answer = lay.take(56);
        let wide = [lay.take(6 * 81920), lay.take(ROWS * 81920)];
        let pre = lay.take(ROWS * 16);
        let mirror = lay.take(356 * (FIRST + ROWS));
        let blocks = lay.take(8192 * ROWS);
        let checks = lay.take(BANK.div_ceil(4096) * 4 + 1024);
        let mut kept = boxes.to_vec();
        kept.extend([
            meta,
            answer,
            wide[0],
            wide[1],
            pre,
            mirror,
            blocks,
            Spot {
                on: On::Host,
                at: 0,
                bytes: MAIL + 1024,
            },
        ]);
        let plan = Plan {
            weights,
            answer,
            kept,
            here: lay.used(),
            letter: 512,
            fixed: vec![],
        };
        Self {
            stale,
            rank,
            last: cards / 4 - 1,
            plan,
            boxes,
            meta,
            wide,
            pre,
            mirror,
            blocks,
            checks,
        }
    }

    fn hop(&self, s: &Shape, send: bool) -> Step {
        let edge = self.rank / 4 - usize::from(!send);
        let lane = self.rank % 4;
        let at = s.bank as u64 * BANK;
        let direct = self.last == 2 && edge == 0;
        let rail = if direct {
            Spot {
                on: if send { On::Peer((4 + lane) as u8) } else { On::Here },
                at: self.boxes[0].bytes + at,
                bytes: BANK,
            }
        } else {
            Spot {
                on: On::Host,
                at: 4 * BANK * lane as u64 + at,
                bytes: BANK,
            }
        };
        let [box0, box1, box2, box3] = self.boxes;
        links::Stage {
            box0,
            box1,
            box2,
            box3,
            rank: lane as i32,
            peer: (self.rank as i32) + if send { 4 } else { -4 },
            send: i32::from(send),
            turn: s.bank == 0,
            rows: s.rows as i32,
            meta: self.meta,
            rail,
            checks: self.checks,
            stride: STRIDE as i32,
            groups: (FIRST + ROWS) as i32,
            wide: Some(self.wide[usize::from(s.bank != 0)]),
            pre: Some(self.pre),
            mirror: (edge == 1).then_some(self.mirror),
            blocks: (edge == 1).then_some(self.blocks),
            chosen: None,
        }
        .into()
    }

    fn stamp(&self, s: &Shape, l: &mut Letter, piece: u64, no: u64, slot: u8) {
        l.numbers(
            self.meta,
            [
                1,
                FIRST as i32,
                no as i32,
                (no >> 32) as i32,
                piece as i32,
                (piece >> 32) as i32,
                slot as i32,
                s.rows as i32,
            ],
        );
        if self.rank < 4 && s.begin {
            let n = u64::from(s.rows);
            let wide = self.wide[usize::from(s.bank != 0)];
            for k in 0..4 {
                l.numbers(wide.part(n * 20480 * k, 12), [no as i32, (no >> 32) as i32, k as i32]);
            }
        }
    }
}

impl Part for Test {
    type Shape = Shape;
    fn plan(&self) -> &Plan {
        &self.plan
    }
    fn recorded(&self) -> Vec<Shape> {
        (0..2)
            .map(|p| Shape {
                rows: 6,
                bank: 0,
                begin: true,
                finish: true,
                answer: Some(p),
            })
            .collect()
    }
    fn others(&self) -> Vec<Shape> {
        vec![Shape {
            rows: ROWS as u32,
            bank: 1,
            begin: true,
            finish: true,
            answer: Some(0),
        }]
    }
    fn steps(&self, s: &Shape) -> Vec<Step> {
        let mut steps = vec![];
        let board = self.rank / 4;
        if s.begin && board > 0 {
            steps.push(self.hop(s, false));
        }
        if s.finish && board < self.last {
            steps.push(self.hop(s, true));
        }
        if let Some(p) = s.answer {
            let report = self.plan.answer;
            if board == self.last {
                let wide = self.wide[usize::from(s.bank != 0)];
                steps.push(Step::Copy {
                    from: self.meta.part(16, 8),
                    to: report.part(0, 8),
                });
                for k in 0..4 {
                    steps.push(Step::Copy {
                        from: wide.part(u64::from(s.rows) * 20480 * k, 12),
                        to: report.part(8 + k * 12, 12),
                    });
                }
            }
            for edge in 0..self.last {
                if board != self.last && board != edge {
                    continue;
                }
                let lane = self.rank % 4;
                let at = MAIL + (2 * (4 * edge + lane) + p) as u64 * 64;
                steps.push(
                    links::Receipt {
                        send: i32::from(board == self.last),
                        report,
                        peer: (4 * if board == self.last { edge } else { self.last } + lane) as i32,
                        status: self.boxes[lane].part(0, 16),
                        meta: self.meta,
                        rail: Spot {
                            on: On::Host,
                            at,
                            bytes: 64,
                        },
                    }
                    .into(),
                );
            }
        }
        steps
    }
    fn blank(&self, s: &Shape, l: &mut Letter) {
        self.stamp(s, l, 0, u64::from(self.stale && self.rank / 4 == 1), 0);
    }
    fn letter(&mut self, o: &Order, l: &mut Letter) -> Shape {
        let board = self.rank / 4;
        let piece = o.piece().0;
        let answer = (!o.answers().is_empty()).then_some(piece as usize % 2);
        let mut s = Shape {
            rows: 0,
            bank: 0,
            begin: false,
            finish: false,
            answer,
        };
        let (no, slot) = match o {
            Order::Write { rounds, .. } => {
                s.rows = rounds[0].rows.0;
                s.begin = true;
                s.finish = true;
                (piece, rounds[0].slot.0)
            }
            Order::Read { chunks, .. } => {
                let Chunk::Read(p) = &chunks[0] else { unreachable!() };
                s.rows = p.rows.0;
                s.bank = 1 + p.no.0 as usize % 3;
                s.begin = true;
                s.finish = true;
                (p.no.0, p.slot.0)
            }
            Order::Guess { .. } | Order::See { .. } => panic!("no guesses and no pictures in this example"),
            Order::Part { work, .. } => match &work[board] {
                None => (0, 0),
                Some(w) => {
                    s.rows = w.chunk.rows.0;
                    s.bank = 1 + w.chunk.no.0 as usize % 3;
                    s.begin = w.first == 0;
                    s.finish = w.end == w.of;
                    (w.chunk.no.0, w.chunk.slot.0)
                }
            },
        };
        self.stamp(&s, l, piece, no, slot);
        s
    }
    fn said(&self, o: &Order, answer: &[u8]) -> Result<Vec<Said>, String> {
        if o.answers().is_empty() {
            return Ok(vec![]);
        }
        let piece = o.piece().0;
        let no = match o {
            Order::Write { .. } => piece,
            Order::Read { chunks, .. } => match &chunks[0] {
                Chunk::Read(p) => p.no.0,
                _ => unreachable!(),
            },
            Order::Part { out, .. } => out.unwrap().0,
            Order::Guess { .. } | Order::See { .. } => panic!("no guesses and no pictures in this example"),
        };
        let mut want = vec![piece as i32, (piece >> 32) as i32];
        for k in 0..4 {
            want.extend([no as i32, (no >> 32) as i32, k]);
        }
        if model::numbers(answer).collect::<Vec<_>>() != want {
            return Err(format!("bad reply for {o:?}"));
        }
        Ok(vec![Said {
            words: vec![Word(734)],
            logs: None,
            drafts: Default::default(),
        }])
    }
}

fn ask(n: usize) -> Ask {
    Ask {
        question: Question {
            prompt: [Word(2581), Word(270), Word(9637)].repeat(n).into(),
            most: Rows(32),
            ends: [Word(1)].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    }
}

fn orders(cards: usize) -> Vec<Arc<Order>> {
    let model = if cards == 12 {
        DeepSeekV41::three_stages()
    } else {
        DeepSeekV41 {
            stages: vec![Layers { count: 20, full_ms: 30. }, Layers { count: 20, full_ms: 34. }],
            lag: vec![2],
            ending: desk::Ending::Exact,
            lends: false,
        }
    };
    let mut desk = Desk::new(
        model,
        Settings {
            slots: 4,
            longest: Pos(524288),
            company_us: 60_000_000,
        },
    );
    let writer = desk.arrive(ask(1), Time(0)).unwrap();
    let mut out = vec![];
    let mut gone = false;
    let mut reader = None;
    let mut together = false;
    let mut writers = 0;
    let mut cancelled = false;
    while let Some(o) = desk.next(Time(2)) {
        if let Order::Part { work, .. } = &o {
            together |= work.iter().flatten().count() >= 2;
            if !gone && work[0].is_some() {
                assert!(desk.leave(reader.unwrap()));
                gone = true;
            }
        }
        if matches!(o, Order::Write { .. }) {
            writers += 1;
            if together && !cancelled {
                assert!(desk.leave(writer));
                cancelled = true;
            }
        }
        let answers = o.answers();
        let got = desk.done(
            o.piece(),
            answers
                .iter()
                .map(|_| desk::Said {
                    words: vec![Word(734)],
                    logs: None,
                    drafts: Rows(5),
                })
                .collect(),
        );
        if cancelled && answers.contains(&writer) {
            assert!(got.is_empty());
        }
        if writers == 3 && reader.is_none() {
            reader = Some(desk.arrive(ask(64), Time(2)).unwrap());
            // Start at different words of the public text. An identical
            // prefix would intentionally wait for the departing slot.
            for (n, skip) in [(60, 1), (57, 2)] {
                let mut other = ask(n);
                other.question.prompt = other.question.prompt[skip..].into();
                desk.arrive(other, Time(2)).unwrap();
            }
        }
        for word in got {
            if word.chat != writer {
                assert!(desk.leave(word.chat));
            }
        }
        out.push(Arc::new(o));
    }
    assert!(
        together && gone && cancelled && desk.is_idle(),
        "together {together} gone {gone} cancelled {cancelled} idle {} writes {writers} stages {:?}",
        desk.is_idle(),
        out.iter()
            .map(|o| match o.as_ref() {
                Order::Part { work, .. } => work.iter().map(|w| if w.is_some() { 'x' } else { '-' }).collect::<String>(),
                Order::Read { .. } => "read".into(),
                Order::Write { .. } => "write".into(),
                Order::Guess { .. } => "guess".into(),
                Order::See { .. } => "see".into(),
            })
            .collect::<Vec<_>>()
    );
    // Feed Runner::serve three six-row writes of the same chat without
    // waiting for a receipt. The third reuses the first parity.
    for (i, order) in out[1..=3].iter().enumerate() {
        let Order::Write { piece, rounds } = order.as_ref() else { panic!("missing consecutive write {i}") };
        assert_eq!(piece.0, out[0].piece().0 + 1 + i as u64);
        assert_eq!(rounds.len(), 1);
        assert_eq!((rounds[0].chat, rounds[0].rows), (writer, Rows(6)));
    }
    println!(
        "{cards} ranks, {} orders including {writers} writes, cancelled reader and writer",
        out.len()
    );
    out
}

fn run(folder: &Path, kit: &Path, cards: usize, stale: bool) -> Done {
    let tasks = orders(cards);
    let watch = watch::Watch::without_end((cards as u8).try_into().unwrap(), (tasks.len() + 1).try_into().unwrap());
    let buses = Machine::start(watch.stop())?.cards()?;
    let pair = buses.len() == 2;
    let ports = if pair {
        #[cfg(feature = "rail-trial")]
        {
            peers::on_pair(cards)?
        }
        #[cfg(not(feature = "rail-trial"))]
        {
            return Err(Fault::refused("rehearsal requires the test build"));
        }
    } else {
        if buses.len() != cards {
            return Err(Fault::refused("wrong physical rank count"));
        }
        peers::ports(cards)?
    };
    let kernels = Kernels::open(kit)?;
    let mut txs = vec![];
    let mut jobs = vec![];
    let kernels = Arc::new(kernels);
    let (ready, ready_rx) = mpsc::channel();
    for (i, port) in ports.into_iter().enumerate() {
        let bus = buses[if pair { usize::from(i >= 4) } else { i }].0.clone();
        let pack = Pack::open(folder.join(format!("rank{i}.hpk"))).map_err(|e| Fault::refused(e.to_string()))?;
        let (tx, rx) = mpsc::channel();
        txs.push(tx);
        let (ready, kernels, stop) = (ready.clone(), kernels.clone(), watch.stop());
        jobs.push(std::thread::spawn(move || {
            // Each trial rank retains the primary context so the queues
            // of one simulated board can actually run at the same time.
            Machine::start(stop)?.on(&bus, i as u32, move |card| {
                let bare = Bare::new(card, CardNo(i as u8), &kernels)?;
                let runner = bare.lay_with(Test::new(i, cards, stale), &pack, Some(port), i as u8)?;
                ready.send(i).unwrap();
                let mut replies = vec![];
                runner.serve(&rx, |reply| match reply {
                    Receipt::Soon => (),
                    Receipt::Answer(piece, said) => {
                        assert_eq!(i, 0);
                        replies.push((piece, Some(said.len())));
                    }
                    Receipt::Checked(piece) => {
                        assert_ne!(i, 0);
                        replies.push((piece, None));
                    }
                })?;
                Ok(replies)
            })
        }));
    }
    drop(ready);
    let mut seen = 0;
    while seen != cards {
        match ready_rx.recv_timeout(WAIT) {
            Ok(_) => seen += 1,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(e) => return Err(Fault::refused(e.to_string())),
        }
    }
    if seen == cards {
        let watch::Idle::Probe(probe) = watch.idle(WAIT)? else {
            return Err(Fault::refused("expected the first probe after warm-up"));
        };
        for tx in &txs {
            tx.send(Errand::Probe(probe.clone())).map_err(|_| Fault::refused("rank left before probe"))?;
        }
        for order in &tasks {
            let clock = watch.order(order.piece(), "rail trial", WAIT)?;
            for tx in &txs {
                tx.send(Errand::Order(order.clone(), clock.clone()))
                    .map_err(|_| Fault::refused("rank left early"))?;
            }
        }
    }
    drop(txs);
    let results: Vec<_> = jobs.into_iter().map(|t| t.join().unwrap()).collect();
    for f in results.iter().filter_map(|r| r.as_ref().err()) {
        eprintln!("{f}");
    }
    for (i, result) in results.into_iter().enumerate() {
        let replies = result?;
        assert_eq!(replies.len(), tasks.len());
        for (o, (piece, count)) in tasks.iter().zip(replies) {
            assert_eq!(o.piece(), piece);
            assert_eq!(count, (i == 0).then(|| o.answers().len()));
        }
    }
    println!("all {cards} runners completed through the final desk tick");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [what, path, directory, n] = &args[..] else {
        return Err("cut SOURCE PACK N | run|stale PACK KIT N".into());
    };
    let n = n.parse()?;
    if !matches!(n, 8 | 12) {
        return Err("expected 8 or 12 ranks".into());
    }
    match what.as_str() {
        "cut" => cut(Path::new(path), Path::new(directory), n)?,
        "run" | "stale" => {
            card::prepare(Layout::Usual)?;
            run(Path::new(path), Path::new(directory), n, what == "stale")?;
        }
        _ => return Err("expected cut, run or stale".into()),
    }
    Ok(())
}

#[test]
fn exercise_both_desk_cuts() {
    for n in [8, 12] {
        orders(n);
    }
}
