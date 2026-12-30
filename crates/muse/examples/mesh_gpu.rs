// SPDX-License-Identifier: Apache-2.0
//! Full Muse on a pair of small cards. As in honeypot time, alias the leading
//! weight GiBs and stage each door's real inputs inside the recording.
//! mesh_gpu PACK_DIRECTORY LIBRARIES DRAFTER_FIXTURES chain|tree|sample|mixed|spoiled

use card::{Card, Done, Fault, Fill, HostBlock, Layout, Machine, Orders, Queue, peers};
use desk::{Chunk, Depth, Draw, Order, PageNo, Prompt, Round, Said, Start, Tables};
use doors::{Ground, Kernels, Launch, Spot, Use};
use model::{Family, Letter, Part, Plan, Step, Wishes, numbers};
use muse::{Muse, Need, Pages, Share};
use pack::{BLOCK, BadBlock, Crc32c, Pack};
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};
use units::*;

const BASE: u64 = 0x1000_0000_0000;
const SLAB: u64 = 1 << 30;
const WAIT: Duration = Duration::from_secs(5);

fn room(bytes: u64) -> u64 {
    bytes / SLAB * SLAB + 2 * SLAB
}

/// Read and check the whole pack before taking a card.
fn weights(pack: &Pack, path: &Path) -> std::io::Result<Vec<u8>> {
    // These short experiments repeatedly use the same file. Let the host cache its pages.
    let file = File::open(path)?;
    let crc = Crc32c::new()?;
    let mut weights = vec![0; pack.head().data_bytes];
    file.read_exact_at(&mut weights, pack.data_offset() as u64)?;
    for (block, data) in weights.chunks(BLOCK).enumerate() {
        let expected = pack.head().crc32c[block];
        let actual = crc.checksum(data);
        if expected != actual {
            let bad = BadBlock { rank: pack.head().rank.index(), block, expected, actual };
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, bad));
        }
    }
    Ok(weights)
}

/// Refuse simultaneous reads from two virtual ranges that would overwrite one another.
fn inputs(step: &Step, weights: Spot) -> Done<Vec<Spot>> {
    let uses = match step {
        Step::Run(launch) => launch.touches(),
        Step::Copy { to, from } => vec![(Use::In, "from", *from), (Use::Out, "to", *to)],
    };
    let mut used = vec![];
    let mut inputs = vec![];
    for (role, name, spot) in uses {
        if !spot.meets(weights) {
            continue;
        }
        if role != Use::In || spot.bytes > SLAB || spot.end() > weights.end() {
            return Err(Fault::refused(format!("cannot stream weight {name} at {spot:?}")));
        }
        let first = spot.at % SLAB;
        let end = first + spot.bytes;
        for range in [first..end.min(SLAB), 0..end.saturating_sub(SLAB)] {
            if !range.is_empty() {
                if used.iter().any(|&(lo, hi)| range.start < hi && lo < range.end) {
                    return Err(Fault::refused(format!("weight {name} would overwrite another input of this step")));
                }
                used.push((range.start, range.end));
            }
        }
        inputs.push(spot);
    }
    Ok(inputs)
}

struct Stream<'a, 'id> {
    card: &'a Card<'id>,
    kernels: &'a Kernels,
    rank: usize,
    launch: (Sender<()>, Receiver<()>),
    queue: Queue<'id>,
    ground: Ground<'id>,
    letter: HostBlock<'id>,
    weights: HostBlock<'id>,
    plan: Plan,
}

impl<'a, 'id> Stream<'a, 'id> {
    fn new(rank: usize, port: peers::Port, launch: (Sender<()>, Receiver<()>), card: &'a Card<'id>, kernels: &'a Kernels, plan: &Plan, data: &[u8]) -> Done<Self> {
        let queue = card.queue(0, 0)?;
        kernels.prepare(&queue)?;
        let bytes = plan.here.next_multiple_of(card::Sort::Card.page());
        let prefix = plan.weights.end() / SLAB * SLAB;
        if plan.weights.at != 0 || plan.weights.bytes != data.len() as u64 || prefix == 0 || bytes > room(plan.weights.bytes) {
            return Err(Fault::refused("streaming needs a pack at offset zero and at most 3 GiB of physical pages"));
        }
        let physical = SLAB + bytes - prefix;
        if physical > card.room()?.0 {
            return Err(Fault::refused(format!("no room for {physical} bytes of physical pages")));
        }
        println!("streaming {} weight bytes through {physical} bytes of physical pages including work and KV", data.len());
        let base = BASE + ((rank as u64) << 40);
        let mut space = card.space(std::slice::from_ref(&(base..base + bytes)))?;
        let slab = card.pages(SLAB)?;
        let suffix = card.pages(bytes - prefix)?;
        let mut pages = vec![&slab; (prefix / SLAB) as usize];
        pages.push(&suffix);
        space.lay(base, &pages)?;
        let here = space.place(base, bytes).expect("just laid");
        let letter = card.host_block(plan.letter as usize)?;
        let host = card.host_block(plan.answer.bytes as usize)?.place().part(0, plan.answer.bytes).unwrap();
        let (peers, ready) = port.open(card, &queue, here)?;
        let ground = Ground { here, host, peers };
        let weights = card.host_block(data.len())?;
        // SAFETY: this fresh host block is filled before any transfer is queued.
        (unsafe { weights.bytes() })[..data.len()].copy_from_slice(data);
        queue.fill(here.part(plan.weights.end(), bytes - plan.weights.end()).unwrap(), Fill::Bytes(0))?;
        for (spot, fixed) in &plan.fixed {
            queue.write(ground.place(*spot)?, fixed.clone().leak())?;
        }
        queue.finish(WAIT)?;
        ready.wait(|| Ok(()))?;
        Ok(Self { rank, launch, card, kernels, queue, ground, letter, weights, plan: plan.clone() })
    }

    fn prepare<P: Part>(&mut self, part: &mut P, order: &Order) -> Done<Vec<Step>> {
        self.queue.finish(WAIT)?;
        // SAFETY: no outstanding reader of this host block, and we have the stream exclusively.
        let mut letter = Letter::new(unsafe { self.letter.bytes() });
        let shape = part.letter(order, &mut letter);
        let steps = part.steps(&shape);
        self.plan.audit(&steps).map_err(Fault::refused)?;
        for &(spot, offset) in letter.parts() {
            self.queue.copy(self.ground.place(spot)?, self.letter.place().part(offset as u64, spot.bytes).unwrap())?;
        }
        for &(to, from) in letter.copies() {
            self.queue.copy(self.ground.place(to)?, self.ground.place(from)?)?;
        }
        Ok(steps)
    }

    fn load(&self, on: &impl Orders<'id>, step: &Step) -> Done {
        for spot in inputs(step, self.plan.weights)? {
            on.copy(self.ground.place(spot)?, self.weights.place().part(spot.at, spot.bytes).unwrap())?;
        }
        Ok(())
    }

    fn put(&self, on: &impl Orders<'id>, step: &Step) -> Done {
        match step {
            Step::Run(launch) => self.kernels.launch(on, &self.ground, launch),
            Step::Copy { to, from } => on.copy(self.ground.place(*to)?, self.ground.place(*from)?),
        }
    }

    fn run(&mut self, steps: &[Step]) -> Done<Vec<u8>> {
        let start = Instant::now();
        let answer = self.ground.place(self.plan.answer)?;
        let end = self.plan.answer.bytes - 16;
        // Never overwrite the sticky fault or generation across launches.
        self.queue.fill(answer.part(0, end).unwrap(), Fill::Bytes(0xff))?;
        let round = self.card.record(0, |lane| {
            for step in steps {
                self.load(&lane, step)?;
                self.put(&lane, step)?;
            }
            Ok(())
        })?;
        // Unlike serving, this test must build a new graph with weight
        // transfers even on its second order. Finish both recordings first.
        self.queue.finish(WAIT)?;
        eprintln!("rank {} recorded in {:?}", self.rank, start.elapsed());
        self.launch.0.send(()).map_err(|_| Fault::refused("other rank left before recording"))?;
        self.launch.1.recv_timeout(WAIT).map_err(|e| Fault::refused(format!("other rank did not record: {e}")))?;
        let start = Instant::now();
        self.queue.run(&round)?;
        self.queue.copy(self.ground.host, answer)?;
        self.queue.finish(WAIT)?;
        // SAFETY: the preceding finish completed the only writer.
        let bytes = unsafe { self.ground.host.on_host() }.expect("host answer");
        let (words, header) = bytes.split_at(end as usize);
        peers::check(self.rank, header)?;
        eprintln!("rank {} transferred weights and ran in {:?}", self.rank, start.elapsed());
        Ok(words.to_vec())
    }
}

fn read(slot: u8, ids: &[Word], from: usize, end: usize, draw: Draw) -> Chunk {
    let pages = || desk::Pages {
        add: if from == 0 { (0..ids.len().div_ceil(16)).map(|i| PageNo(8 * u32::from(slot) + i as u32)).collect() } else { vec![] },
        ..Default::default()
    };
    Chunk::Read(Prompt {
        pictures: Default::default(),
        shown: vec![],
        scores: None,
        words: ids.into(),
        no: ChunkNo(1 + u64::from(from != 0)),
        chat: ChatNo(1 + u64::from(slot)),
        slot: SlotNo(slot),
        start: (from == 0).then_some(Start::Empty),
        pages: Tables { common: pages(), window: pages() },
        from: Pos(from as u32),
        rows: Rows((end - from) as u32),
        depth: Depth::All,
        last: (end == ids.len()).then_some(draw),
        save: None,
    })
}

fn words(file: &Path, count: usize) -> Vec<Word> {
    let bytes = fs::read(file).unwrap();
    numbers(&bytes).take(count).map(|n| Word(n.try_into().unwrap())).collect()
}

fn run(stream: &mut Stream, share: &mut Share, order: Order, spoil: bool) -> Done<Vec<Said>> {
    let mut steps = stream.prepare(share, &order)?;
    if spoil {
        for step in &mut steps {
            if let Step::Run(Launch::DraftTap(d)) = step {
                d.tap = 4 - d.tap;
            }
        }
    }
    println!("{} steps, {} answers", steps.len(), order.answers().len());
    let reply = stream.run(&steps)?;
    let said = share.said(&order, &reply).unwrap();
    for one in &said {
        println!("target {:?} drafts {:?} parents {:?}", one.words, one.drafts.words, one.drafts.parents);
    }
    Ok(said)
}

fn check(stream: &mut Stream, part: &mut Share, folder: &Path, case: &str, chats: u8) -> Done {
    let short = [200000, 954, 7963, 323, 11698, 373].map(Word);
    let long = words(&folder.join("long.ids"), usize::MAX);
    let sampled = case == "sample";
    let draw = if sampled {
        let seed = fs::read_to_string(folder.join("sample.seed")).unwrap().parse().unwrap();
        Draw::new(1., 0.95, 64, 0., seed).unwrap()
    } else {
        Draw::Greedy
    };
    let split = match case {
        "split" => 65,
        "note" => 5,
        _ => 0,
    };
    let prompt = |slot| if matches!(case, "pass" | "split") || (case == "mixed" && slot == 1) { &long[..] } else { &short[..] };
    if split != 0 {
        let chunks = vec![read(0, prompt(0), 0, split, draw)];
        let first = run(stream, part, Order::Read { piece: PieceNo(1), chunks }, false)?;
        assert!(first.is_empty());
    }
    let chunks = (0..chats).rev().map(|slot| read(slot, prompt(slot), split, prompt(slot).len(), draw)).collect();
    let answers = run(stream, part, Order::Read { piece: PieceNo(2), chunks }, case == "spoiled")?;
    assert_eq!(answers.len(), usize::from(chats));
    for (slot, one) in (0..chats).rev().zip(&answers) {
        let bench = prompt(slot) == long;
        if case == "tree" {
            let tree = words(&folder.join("short.tree"), usize::MAX);
            let n = tree[1].0 as usize;
            assert_eq!(one.words, [tree[0]]);
            assert_eq!(one.drafts.words, tree[2..2 + n]);
            assert_eq!(one.drafts.parents, tree[2 + n..].iter().map(|p| p.0 as u8).collect::<Vec<_>>());
        } else {
            let width = match chats {
                1 => 7,
                2..=8 => 4,
                _ => 3,
            };
            let name = if bench { "long" } else { "short" };
            let expected = words(&folder.join(format!("{name}{width}.bin")), width + 1);
            assert_eq!(one.words, [expected[0]]);
            assert_eq!(one.drafts.words, expected[1..]);
            assert!(one.drafts.parents.is_empty());
        }
    }
    if matches!(case, "chain" | "sample" | "branch" | "tree") {
        let one = &answers[0];
        let mut input = one.words.iter().chain(&one.drafts.words).copied().collect::<Vec<_>>();
        let mut parents = one.drafts.parents.clone();
        if case == "branch" {
            // The first sibling misses. The accepted second child must move into its place.
            input.insert(1, Word(24));
            input.truncate(8);
            parents = vec![0, 0, 2, 3, 4, 5, 6];
        }
        let write = Round {
            scores: vec![],
            rows: Rows(input.len() as u32),
            words: input,
            parents,
            draw,
            no: RoundNo(1),
            chat: ChatNo(1),
            slot: SlotNo(0),
            from: Pos(6),
            pages: Tables::default(),
            beside_prompt: false, copies_on: false,
        };
        let order = Order::Write { piece: PieceNo(3), rounds: vec![write] };
        let verified = run(stream, part, order, false)?;
        let expected = words(&folder.join(if sampled { "sample.bin" } else { "next.bin" }), 16);
        let got = &verified[0];
        assert_eq!(got.words, expected[..expected[8].0 as usize]);
        if case == "tree" {
            // Argmax of the first selector edge is shared by tree and chain.
            assert_eq!(got.drafts.words[0], expected[9]);
        } else {
            assert_eq!(got.drafts.words, expected[9..9 + got.drafts.words.len()]);
        }
    }
    Ok(())
}

fn main() -> Done {
    card::prepare(Layout::Usual)?;
    let args: Vec<_> = std::env::args().collect();
    let [_, folder, library, fixtures, case] = &args[..] else { panic!("mesh_gpu PACK_DIRECTORY LIBRARIES DRAFTER_FIXTURES CASE") };
    let chats = match case.as_str() {
        "chain" | "sample" | "tree" | "pass" | "note" | "split" | "branch" | "spoiled" => 1,
        "mixed" | "two" => 2,
        "four" => 4,
        "eight" => 8,
        "sixteen" => 16,
        _ => panic!("unknown case {case}"),
    };
    let paths = [0, 1].map(|i| Path::new(folder).join(format!("rank{i}.hpk")));
    let packs = paths.each_ref().map(|path| Pack::open(path).unwrap());
    let family = Muse::read(&packs.each_ref().map(Pack::head)).unwrap();
    let pages = Pages { common: 8 * u32::from(chats), window: 8 * u32::from(chats) };
    let need = Need { longest: Pos(256), chats, pass: 128 };
    let wishes = Wishes { chain: case != "tree", ..Wishes::default() };
    let parts = family.shares(pages, need, &wishes).unwrap();
    let data = std::thread::scope(|scope| {
        let reads = packs.iter().zip(&paths).map(|(p, path)| scope.spawn(|| weights(p, path))).collect::<Vec<_>>();
        reads.into_iter().map(|job| job.join().unwrap().unwrap()).collect::<Vec<_>>()
    });
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = Machine::start(&STOP)?;
    let cards = machine.cards()?;
    assert!(cards.len() == 2 && cards.iter().all(|(_, name)| name.contains("RTX 3090")), "select both 3090s");
    let kernels = Kernels::open(Path::new(library))?;
    let (a, b) = channel();
    let (c, d) = channel();
    let ports = peers::ports(2)?.into_iter().zip([(a, d), (c, b)]);
    std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for (rank, (((port, launch), mut part), data)) in ports.zip(parts).zip(data).enumerate() {
            let (machine, kernels, bus) = (&machine, &kernels, &cards[rank].0);
            jobs.push(scope.spawn(move || {
                machine.on(bus, rank as u32, move |card| {
                    let mut stream = Stream::new(rank, port, launch, card, kernels, part.plan(), &data)?;
                    check(&mut stream, &mut part, Path::new(fixtures), case, chats)
                })
            }));
        }
        jobs.into_iter().map(|job| job.join().unwrap().inspect_err(|fault| eprintln!("{fault}"))).collect::<Vec<_>>()
            .into_iter().collect()
    })
}
