// SPDX-License-Identifier: Apache-2.0
//! Two test stages. Issue the published TP4 stripes one after another
//! on each card. Only the router's actual selections cross the PCIe link.
use card::{Card, HostBlock, Machine, Orders, Queue};
use deepseek::{Image, Lexicon, Sizes, Table};
use desk::{
    Ask, DeepSeekV41, Desk, Draw, Layers, Order, Pos, Question, Rows, Said, Settings, Time, Word,
};
use doors::{Ground, Kernels, Launch, Spot, attention, draft, experts, state};
use model::{Lay, Step};
use pack::{Rank, safetensors::Checkpoint};
use std::io::Read;
use std::{
    env, fs,
    io::{Error, Result},
    path::Path,
    sync::{atomic::AtomicBool, mpsc},
    time::Duration,
};

const H: u64 = 5120;
const COPY: usize = 16 << 20;
const LIMIT: Duration = Duration::from_secs(30);
struct Gpu<'a, 'id> {
    banks: &'a [Image],
    source: &'a Checkpoint,
    kernels: &'a Kernels,
    ground: Ground<'id>,
    queue: Queue<'id>,
    scratch: HostBlock<'id>,
}

fn bytes(values: impl IntoIterator<Item = i32>) -> Vec<u8> {
    values.into_iter().flat_map(i32::to_le_bytes).collect()
}

impl Gpu<'_, '_> {
    fn launch(&self, d: impl Into<Launch>) -> Result<()> {
        let op = d.into();
        op.check().map_err(Error::other)?;
        self.kernels.launch(&self.queue, &self.ground, &op)?;
        Ok(())
    }
    fn copy(
        &mut self,
        spot: Spot,
        mut fill: impl FnMut(usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        for at in (0..spot.bytes as usize).step_by(COPY) {
            let len = COPY.min(spot.bytes as usize - at);
            // SAFETY: only this worker uses its pinned block. Each transfer
            // completes before the next mutable borrow.
            fill(at, &mut unsafe { self.scratch.bytes() }[..len])?;
            self.queue.copy(
                self.ground.place(spot.part(at as u64, len as u64))?,
                self.scratch.place().part(0, len as u64).unwrap(),
            )?;
            self.queue.finish(LIMIT)?;
        }
        Ok(())
    }
    fn put(&mut self, spot: Spot, data: &[u8]) -> Result<()> {
        assert_eq!(data.len() as u64, spot.bytes);
        self.copy(spot, |at, dst| {
            dst.copy_from_slice(&data[at..at + dst.len()]);
            Ok(())
        })
    }
    fn plane(&mut self, folder: &Path, name: &str, spot: Spot) -> Result<()> {
        let mut f = fs::File::open(folder.join(name))?;
        assert_eq!(f.metadata()?.len(), spot.bytes);
        self.copy(spot, |_, dst| f.read_exact(dst))
    }
    fn get(&mut self, spot: Spot) -> Result<Vec<u8>> {
        let len = spot.bytes as usize;
        self.queue.copy(
            self.scratch.place().part(0, spot.bytes).unwrap(),
            self.ground.place(spot)?,
        )?;
        self.queue.finish(LIMIT)?;
        // SAFETY: exclusive worker, completed transfer, copied before reuse.
        Ok(unsafe { self.scratch.bytes() }[..len].to_vec())
    }
    fn load(&mut self, area: Spot, rank: usize, name: &str, chosen: &[usize]) -> Result<Spot> {
        let image = &self.banks[rank];
        let range = &image.spans[name];
        let dest = area.part(0, range.len() as u64);
        let start = image.stripes.partition_point(|s| s.offset < range.start);
        for s in image.stripes[start..]
            .iter()
            .take_while(|s| s.offset < range.end)
        {
            if let Some((_, rest)) = s.name.split_once(".experts.") {
                let id: usize = rest.split('.').next().unwrap().parse().unwrap();
                if !chosen.contains(&id) {
                    continue;
                }
            }
            let t = s.tensor(self.source, None)?;
            self.copy(
                dest.part((s.offset - range.start) as u64, s.bytes() as u64),
                |at, dst| s.read(t, at, dst),
            )?;
        }
        Ok(dest)
    }

    fn run(&mut self, stage: usize, words: &[Word], input: &[u8], table: Spot) -> Result<Vec<u8>> {
        let n = words.len() as u64;
        let rows = n as i32;
        let mut l = Lay::default();
        assert_eq!(l.take(table.bytes), table);
        let area = l.take(1900 << 20);
        let status = l.take(4);
        let meta = l.take(32);
        let ids = l.take(n * 4);
        let wide = l.take(n * 4 * H * 4);
        let pre = l.take(n * 16);
        let temp = l.take(2 << 20);
        let mix = l.take(n * 20 * 4);
        let hidden = l.take(n * H * 2);
        let partial = l.take(n * H * 8);
        let low = l.take(6 * 1280 * 2);
        let stripe = l.take(6 * H * 2);
        let folder = env::var_os("DEEPSEEK_CUT_PLANES").map(std::path::PathBuf::from);
        let query = l.take(6 * 8192 * 2);
        let window = l.take(8 * 1024);
        let ring = l.take(256 * 1024);
        let tails = l.take(256 * 4096);
        let cache = l.take(n * 356);
        let selected = l.take(6 * 512 * 4);
        let features = l.take(n * 24 * 264);
        let router = l.take(384 * H * 2);
        let bias = l.take(384 * 4);
        let lines = l.take(384 * 16);
        let [gains, perm, active, offsets] = std::array::from_fn(|_| l.take((n * 6 + 1) * 4));
        let report = l.take(56);
        let next = l.take(32);
        let noise = l.take(20);
        let logits = l.take(129280 * 4);
        assert!(l.used() <= self.ground.here.bytes());
        self.put(meta, &bytes([1, 0, 0, 0, 0, 0, 0, rows]))?;
        self.put(ids, &bytes(words.iter().map(|w| w.0 as i32)))?;
        if stage == 0 {
            self.launch(state::Seed {
                mix: None,
                rows,
                ids,
                table,
                wide,
                pre,
            })?;
            self.put(features, input)?;
        } else {
            let (a, b) = input.split_at(wide.bytes as usize);
            self.put(wide, a)?;
            self.put(pre, b)?;
        }
        for i in if stage == 0 { 0..2 } else { 2..3 } {
            let get = |what: &str| format!("{i}.{what}");
            if i == 1 {
                let matrix = self.load(area, 0, &get("engram"), &[])?;
                self.launch(state::Engram {
                    rows,
                    span: matrix.bytes as i32,
                    features,
                    matrix,
                    wide,
                    temp,
                })?;
            }
            let matrix = self.load(area, 0, &get("attn"), &[])?;
            self.launch(state::Sinkhorn {
                rows,
                span: matrix.bytes as i32,
                wide,
                matrix,
                pre,
                hidden,
                mix,
            })?;
            for rank in 0..4 {
                let matrix = if let Some(path) = &folder {
                    let w = area.part(64 << 20, deepseek::LATENT);
                    self.plane(path, &format!("{i}.{rank}.latent"), w)?;
                    w
                } else {
                    self.load(area, rank, &get("latent"), &[])?
                };
                let latent = attention::Latent {
                    rows,
                    span: matrix.bytes as i32,
                    indexed: i32::from(i == 2),
                    meta,
                    matrix,
                    hidden,
                    low,
                    query,
                    window,
                };
                if folder.is_some() {
                    self.put(status, &[0; 4])?;
                    for op in deepseek::plane_queries(latent, temp, status) {
                        self.launch(op)?;
                    }
                    assert_eq!(self.get(status)?, [0; 4]);
                } else {
                    self.launch(deepseek::raw(latent))?;
                }
                if i == 2 && rank == 0 {
                    let matrix = if let Some(path) = &folder {
                        let w = area.part(0, deepseek::KEYS);
                        self.plane(path, "2.compress", w)?;
                        w
                    } else {
                        self.load(area, 0, &get("compress"), &[])?
                    };
                    self.put(status, &[0; 4])?;
                    for op in deepseek::compress(attention::Compress {
                        rows,
                        span: matrix.bytes as i32,
                        ratio: 2,
                        groups: rows,
                        meta,
                        matrix,
                        hidden,
                        tails: Some(tails),
                        cache,
                        temp,
                    }, status) {
                        self.launch(op)?;
                    }
                    assert_eq!(self.get(status)?, [0; 4]);
                    let matrix = self.load(area, 0, &get("index"), &[])?;
                    self.put(status, &[0; 4])?;
                    for op in deepseek::search(attention::Select {
                        rows,
                        span: matrix.bytes as i32,
                        ratio: 2,
                        groups: rows,
                        level: 0,
                        meta,
                        matrix,
                        hidden,
                        low,
                        cache,
                        blocks: None,
                        chosen: selected,
                        temp,
                    }, status) {
                        self.launch(op)?;
                    }
                    assert_eq!(self.get(status)?, [0; 4]);
                    let actual = self.get(selected.part(0, n * 2048))?;
                    for (j, row) in actual.chunks_exact(2048).enumerate() {
                        assert!(
                            model::numbers(row)
                                .enumerate()
                                .all(|(k, v)| v == if k < j.div_ceil(2) { k as i32 } else { -1 })
                        );
                    }
                }
                let matrix = if let Some(path) = &folder {
                    let w = area.part(0, deepseek::OUT);
                    self.plane(path, &format!("{i}.{rank}.out"), w)?;
                    w
                } else {
                    self.load(area, rank, &get("out"), &[])?
                };
                let dest = partial.part(rank as u64 * n * H * 2, n * H * 2);
                let read = attention::Attend {
                    rows,
                    span: matrix.bytes as i32,
                    groups: rows,
                    draft: 0,
                    meta,
                    matrix,
                    query,
                    window,
                    ring,
                    cache: (i == 2).then_some(cache),
                    chosen: (i == 2).then_some(selected),
                    temp,
                    partial: if folder.is_some() { stripe } else { dest },
                };
                self.put(status, &[0; 4])?;
                let ops = if folder.is_some() {
                    deepseek::plane_read(read, 2, latent.matrix, status)
                } else {
                    deepseek::quick(read, 2, status)
                };
                for op in ops {
                    self.launch(op)?;
                }
                assert_eq!(self.get(status)?, [0; 4]);
                if folder.is_some() {
                    self.queue.copy(
                        self.ground.place(dest)?,
                        self.ground.place(stripe.part(0, dest.bytes))?,
                    )?;
                }
            }
            let add = state::Transport {
                rows,
                mix,
                result: partial,
                shares: 4,
                wide,
            };
            self.launch(add)?;
            let matrix = self.load(area, 0, &get("ffn"), &[])?;
            self.launch(state::Sinkhorn {
                rows,
                span: matrix.bytes as i32,
                wide,
                matrix,
                pre,
                hidden,
                mix,
            })?;
            self.load(router, 0, &get("router"), &[])?;
            self.load(bias, 0, &get("bias"), &[])?;
            self.launch(experts::RankSlots {
                rows,
                count: 384,
                picks: 6,
                hidden,
                router,
                bias,
                gains,
                perm,
                ids: active,
                offsets,
                kinds: None,
                picture_bias: None,
            })?;
            let chosen: Vec<_> = model::numbers(&self.get(active.part(0, n * 24))?)
                .take_while(|&i| i >= 0)
                .map(|i| i as usize)
                .collect();
            assert!((6..=6 * words.len()).contains(&chosen.len()));
            for rank in 0..4 {
                let matrix = self.load(area, rank, &get("bank"), &chosen)?;
                self.put(
                    lines,
                    &bytes(
                        self.banks[rank].banks[&i]
                            .iter()
                            .flat_map(|l| l.words())
                            .map(|v| v as i32),
                    ),
                )?;
                self.launch(experts::Bank {
                    rows,
                    picks: 6,
                    count: 384,
                    rank: rank as i32,
                    blocks: (matrix.bytes / 256) as i32,
                    hidden,
                    gains,
                    perm,
                    ids: active,
                    offsets,
                    lines: Some(lines),
                    up: None,
                    down: None,
                    matrix,
                    temp,
                    partial: partial.part(rank as u64 * n * H * 2, n * H * 2),
                })?;
            }
            self.launch(add)?;
            println!(
                "stage {stage} layer {i} rows {rows} experts {}",
                chosen.len()
            );
        }
        if stage == 0 {
            let mut result = self.get(wide)?;
            result.extend(self.get(pre)?);
            return Ok(result);
        }
        // greedy: no key and no temperature
        let dice = area.part(5120 * 4, 16);
        self.put(dice, &[0; 16])?;
        let make = |norm| draft::Verify {
            rows: 1,
            meta,
            dice,
            wide: wide.from((n - 1) * 4 * H * 4),
            pre: pre.from((n - 1) * 16),
            words: ids.from((n - 1) * 4),
            norm,
            head: table,
            logits,
            report,
            next,
            noise,
        };
        if let Some(folder) = env::var_os("DEEPSEEK_CUT_PLANES") {
            let norm = area.part(0, 5120 * 4);
            self.plane(Path::new(&folder), "norm", norm)?;
            let mut out = vec![];
            deepseek::spark_verify(&mut out, make(norm), dice, hidden);
            for op in out {
                let Step::Run(d) = op else { unreachable!() };
                self.launch(d)?;
            }
        } else {
            let norm = self.load(area, 4, "norm", &[])?;
            self.launch(make(norm))?;
        }
        self.get(report)
    }
}

struct Work {
    words: Vec<Word>,
    input: Vec<u8>,
}
struct Worker {
    send: mpsc::Sender<Work>,
    receive: mpsc::Receiver<Vec<u8>>,
}
fn serve(
    card: &Card<'_>,
    stage: usize,
    root: &Path,
    libs: &Kernels,
    rx: mpsc::Receiver<Work>,
    tx: mpsc::Sender<Vec<u8>>,
) -> Result<()> {
    let queue = card.queue(0, 0)?;
    libs.prepare(&queue)?;
    queue.finish(LIMIT)?;
    let memory = 3500 << 20;
    let base = 0x1000_0000_0000u64 + ((stage as u64) << 40);
    let available = card.room()?.0;
    if available < memory {
        return Err(Error::other("insufficient room"));
    }
    let mut space = card.space(std::slice::from_ref(&(base..base + memory)))?;
    space.lay(base, &[&card.pages(memory)?])?;
    let here = space.place(base, memory).unwrap();
    let ground = Ground {
        here,
        host: here.part(0, 0).unwrap(),
        peers: vec![],
    };
    let source = Checkpoint::open(root)?;
    let config = json::parse(&fs::read(root.join("config.json"))?).unwrap();
    let sizes = Sizes::read(config.at("1214").object().unwrap())?;
    let banks = [0, 1, 2, 3, 8]
        .into_iter()
        .map(|i| Image::new(&sizes, Rank::new(i, 12)?))
        .collect::<Result<Vec<_>>>()?;
    let mut gpu = Gpu {
        ground,
        banks: &banks,
        source: &source,
        kernels: libs,
        queue,
        scratch: card.host_block(COPY)?,
    };
    let table = Lay::default().take(129280 * H * 2);
    let (rank, name) = if stage == 0 {
        (0, "embed")
    } else {
        (4, "head")
    };
    if let (1, Some(folder)) = (stage, env::var_os("DEEPSEEK_CUT_PLANES")) {
        gpu.plane(Path::new(&folder), "head", table)?;
        println!("input-major half head");
    } else {
        gpu.load(table, rank, name, &[])?;
    }
    println!("stage {stage} allocated {memory} bytes, loaded {name}");
    for action in rx {
        let answer = gpu.run(stage, &action.words, &action.input, table)?;
        tx.send(answer).map_err(|_| Error::other("desk closed"))?;
    }
    Ok(())
}

fn read(workers: &[Worker], lexicon: &Lexicon, checks: &[(Vec<Word>, Word)]) -> Result<()> {
    let policy = DeepSeekV41 {
        stages: vec![
            Layers {
                count: 2,
                full_ms: 29.,
            },
            Layers {
                count: 1,
                full_ms: 30.,
            },
        ],
        lag: vec![1],
        ending: desk::Ending::Exact,
        lends: false,
    };
    let mut desk = Desk::new(
        policy,
        Settings {
            slots: 2,
            longest: Pos(256),
            company_us: 60_000_000,
        },
    );
    let mut expected = Vec::new();
    for (prompt, word) in checks {
        let ask = Ask {
            question: Question {
                prompt: prompt.clone().into(),
                most: Rows(1),
                ends: [Word(1)].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        let id = desk.arrive(ask, Time(0)).unwrap();
        expected.push((id, *word));
    }
    let mut pipe = runner::pipeline::Pipeline::new(2).map_err(Error::other)?;
    let mut waiting = std::collections::BTreeMap::new();
    let mut parts = 0;
    while !expected.is_empty() {
        let order = desk.next(Time(1)).expect("the desk stalled");
        let mut reply = vec![];
        let mut run = |first: bool, last: bool, p: &desk::Prompt| -> Result<()> {
            let key = p.no.0;
            let words = p.words.to_vec();
            assert_eq!(p.rows.0 as usize, words.len());
            if first {
                let mut input = vec![0; words.len() * 24 * 264];
                lexicon.gather(Table::BeforeOne, [Word(2); 3], &words, &mut input)?;
                workers[0]
                    .send
                    .send(Work {
                        words: words.clone(),
                        input,
                    })
                    .map_err(|_| Error::other("first stage closed"))?;
                let output = workers[0].receive.recv().map_err(Error::other)?;
                assert!(waiting.insert(key, output).is_none());
            }
            if last {
                let input = waiting.remove(&key).expect("missing first stage");
                workers[1]
                    .send
                    .send(Work { words, input })
                    .map_err(|_| Error::other("last stage closed"))?;
                let wire = workers[1].receive.recv().map_err(Error::other)?;
                let answer: Vec<_> = model::numbers(&wire).collect();
                assert_eq!(answer[2], 1);
                reply.push(Said {
                    words: vec![Word(answer[3].try_into().unwrap())],
                    logs: None,
                    drafts: Rows(0),
                });
            }
            Ok(())
        };
        match &order {
            Order::Part { work, .. } => {
                pipe.advance(work).map_err(Error::other)?;
                parts += 1;
                for (stage, part) in work.iter().enumerate() {
                    if let Some(w) = part {
                        assert_eq!((w.first, w.end, w.of), (0, 1, 1));
                        run(stage == 0, stage == 1, &w.chunk)?;
                    }
                }
            }
            Order::Read { chunks, .. } => {
                for c in chunks {
                    let desk::Chunk::Read(p) = c else {
                        panic!("expected prompt")
                    };
                    run(true, true, p)?;
                }
            }
            _ => panic!("the cut asks for one word"),
        }
        for got in desk.done(order.piece(), reply) {
            let index = expected.iter().position(|(id, _)| *id == got.chat).unwrap();
            let (_, word) = expected.remove(index);
            assert_eq!(got.words, [word], "publisher disagrees");
            println!("{} chats {:?} answer {}", checks.len(), got.chat, word.0);
        }
    }
    assert!(waiting.is_empty() && pipe.empty());
    if checks.len() > 1 {
        assert!(parts > 0);
    }
    println!("{parts} staged orders drained");
    Ok(())
}

fn main() -> Result<()> {
    card::prepare(card::Layout::Usual)?;
    let args: Vec<_> = env::args_os().collect();
    let root = Path::new(&args[1]);
    let libs = Kernels::open(Path::new(&args[2]))?;
    let checks: Vec<_> = fs::read_to_string(&args[3])?
        .lines()
        .map(|line| {
            let mut ids: Vec<_> = line
                .split_whitespace()
                .map(|w| Word(w.parse().unwrap()))
                .collect();
            let last = ids.pop().unwrap();
            (ids, last)
        })
        .collect();
    assert_eq!(checks.len(), 2);
    let lexicon = Lexicon::from_source(
        &fs::read(root.join("token-map.bin"))?,
        Checkpoint::open(root)?,
    )?;
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = Machine::start(&STOP)?;
    let cards = machine.cards()?;
    assert_eq!(cards.len(), 2);
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        let mut threads = Vec::new();
        for (stage, (bus, name)) in cards.iter().enumerate() {
            assert!(name.contains("3090"));
            let (send, rx) = mpsc::channel();
            let (tx, receive) = mpsc::channel();
            workers.push(Worker { send, receive });
            let (machine, kernels) = (&machine, &libs);
            threads.push(scope.spawn(move || {
                machine.on(bus, stage as u32, move |card| {
                    serve(card, stage, root, kernels, rx, tx)
                        .map_err(|e| card::Fault::refused(e.to_string()))
                })
            }));
        }
        let result = [&checks[..1], &checks[1..], &checks[..]]
            .into_iter()
            .try_for_each(|test| read(&workers, &lexicon, test));
        drop(workers);
        for t in threads {
            t.join().unwrap()?;
        }
        result
    })
}
