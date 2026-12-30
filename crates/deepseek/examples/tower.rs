// SPDX-License-Identifier: Apache-2.0
//! The tower on the four cards of the first board, by the plan, the letters and the launches of a served pack, but without the text model: the pictures' weights alone are loaded.
//! tower PACK KERNELS REFERENCES [NAME...], with the four cards of the board as the visible ones.
//!
//! REFERENCES is what kernels/vision/tests/deepseek_reference.py wrote: of each picture its patches and the rows of its cells from the maker's code, in FP32 and in the BF16 it is run in.
//! Every picture is looked at in the parts in which the desk sends it, and before it one that is left in the middle. All four galleries must hold the same bits, and the rows must be at least
//! as near to FP32 as BF16's, in the mean and in the worst one.
use card::{Card, Done, Fault, Fill, HostBlock, Layout, Machine, Orders, Queue, peers};
use deepseek::{DeepSeek, Share};
use desk::{Order, pictures::{Id, Named, Picture}};
use doors::{Ground, Kernels, Launch, Spot};
use images::deepseek::Grid;
use model::{Family, Letter, Part, Step, Wishes};
use pack::{Pack, deepseek_eyes::FILE};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Barrier, atomic::AtomicBool};
use std::time::{Duration, Instant};
use units::{PieceNo, Pos};

const BASE: u64 = 0x1000_0000_0000;
const WAIT: Duration = Duration::from_secs(5);
const TEXT: usize = 5120;

struct Seen {
    name: String,
    picture: Named,
    grid: Grid,
    float: Vec<f32>,
    half16: Vec<f32>,
}

fn open(folder: &Path, number: u8) -> Seen {
    let read = |file: &str| std::fs::read(folder.join(file)).unwrap_or_else(|e| panic!("{}: {e}", folder.join(file).display()));
    let sides: Vec<usize> = String::from_utf8(read("grid")).unwrap().split_whitespace().map(|n| n.parse().unwrap()).collect();
    let grid = Grid { lines: sides[0], columns: sides[1] };
    let patches: Vec<[u8; 588]> = read("patches").as_chunks::<588>().0.to_vec();
    let floats = |file: &str| read(file).as_chunks::<4>().0.iter().map(|four| f32::from_le_bytes(*four)).collect::<Vec<_>>();
    let picture = Picture::with_rows(Id([number; 32]), grid.lines, grid.columns, grid.rows(), &patches).unwrap();
    Seen { name: folder.file_name().unwrap().to_string_lossy().into(), picture: Named::new(picture).unwrap(), grid, float: floats("float"), half16: floats("half16") }
}

fn number(half: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_le_bytes(half));
    let (sign, power, rest) = (bits >> 15 << 31, bits >> 10 & 31, bits & 1023);
    match power {
        0 => f32::from_bits(sign | (rest as f32 / 16_777_216.0).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | rest << 13),
        _ => f32::from_bits(sign | (power + 112) << 23 | rest << 13),
    }
}

/// How far each row is from FP32's, by the length of that: in the mean and in the worst row.
fn off(rows: &[f32], exact: &[f32]) -> (f64, f64) {
    assert_eq!(rows.len(), exact.len());
    let far = rows.chunks(TEXT).zip(exact.chunks(TEXT)).map(|(row, want)| {
        let [away, long] = row.iter().zip(want).fold([0f64; 2], |[away, long], (a, b)| [away + (f64::from(*a) - f64::from(*b)).powi(2), long + f64::from(*b).powi(2)]);
        (away / long).sqrt()
    }).collect::<Vec<_>>();
    (far.iter().sum::<f64>() / far.len() as f64, far.iter().copied().fold(0.0, f64::max))
}

struct One<'a, 'id> {
    card: &'a Card<'id>,
    kernels: &'a Kernels,
    queue: Queue<'id>,
    ground: Ground<'id>,
    letter: HostBlock<'id>,
    part: Share,
}

impl<'a, 'id> One<'a, 'id> {
    fn new(rank: usize, port: peers::Port, card: &'a Card<'id>, kernels: &'a Kernels, part: Share, weights: &File) -> Done<Self> {
        let queue = card.queue(0, 0)?;
        kernels.prepare(&queue)?;
        let bytes = part.plan().here.next_multiple_of(card::Sort::Card.page());
        let base = BASE + ((rank as u64) << 40);
        let mut space = card.space(std::slice::from_ref(&(base..base + bytes)))?;
        space.lay(base, &[&card.pages(bytes)?])?;
        let here = space.place(base, bytes).expect("just laid");
        let letter = card.host_block(part.plan().letter as usize)?;
        let host = letter.place().part(0, 0).unwrap();
        let (peers, ready) = port.open(card, &queue, here)?;
        let ground = Ground { here, host, peers };
        queue.fill(here, Fill::Bytes(0))?;
        for (file, spot) in part.beside() {
            let room = card.host_block(64 << 20)?;
            for at in (0..spot.bytes).step_by(64 << 20) {
                let count = (spot.bytes - at).min(64 << 20);
                // SAFETY: the copy before this one is over.
                weights.read_exact_at(&mut unsafe { room.bytes() }[..count as usize], file.data_offset() as u64 + at).map_err(|e| Fault::refused(e.to_string()))?;
                queue.copy(ground.place(spot.part(at, count))?, room.place().part(0, count).unwrap())?;
                queue.finish(WAIT)?;
            }
        }
        queue.finish(WAIT)?;
        ready.wait(|| Ok(()))?;
        Ok(Self { card, kernels, queue, ground, letter, part })
    }

    /// Carries an order out as the runner does. Where a picture is finished, its place in this card's gallery.
    fn order(&mut self, order: &Order, all: &Barrier) -> Done<(Option<Spot>, Duration)> {
        // SAFETY: the queue was empty at the end of the order before this one.
        let mut letter = Letter::new(unsafe { self.letter.bytes() });
        let shape = self.part.letter(order, &mut letter);
        let steps = self.part.steps(&shape);
        all.wait();
        let began = Instant::now();
        for &(spot, from) in letter.parts() {
            self.queue.copy(self.ground.place(spot)?, self.letter.place().part(from as u64, spot.bytes).unwrap())?;
        }
        let mut hung = None;
        for step in &steps {
            let Step::Run(launch) = step else { panic!("the tower copies nothing") };
            self.kernels.launch(&self.queue, &self.ground, launch)?;
            if let Launch::VisionFlashFrame(d) = launch { hung = Some(d.output) }
        }
        self.queue.finish(WAIT)?;
        Ok((hung, began.elapsed()))
    }

    fn fetch(&self, spot: Spot) -> Done<Vec<u8>> {
        let room = self.card.host_block(spot.bytes as usize)?;
        self.queue.copy(room.place().part(0, spot.bytes).unwrap(), self.ground.place(spot)?)?;
        self.queue.finish(WAIT)?;
        // SAFETY: the copy is over.
        Ok(unsafe { room.bytes() }[..spot.bytes as usize].to_vec())
    }
}

/// What one card says of each picture: its rows, and the time of each part.
fn look(one: &mut One, album: &[Seen], all: &Barrier) -> Done<Vec<(Vec<u8>, Vec<Duration>)>> {
    let mut piece = 0;
    let mut see = |one: &mut One, picture: &Named, place: u32, part: u8, of: u8| {
        piece += 1;
        one.order(&Order::See { piece: PieceNo(piece), picture: picture.clone(), place, part, of }, all)
    };
    let mut place = 0;
    let mut out = vec![];
    for (n, seen) in album.iter().enumerate() {
        // Its chat leaves in the middle of it.
        for part in 0..2 { see(one, &album[(n + 1) % album.len()].picture, 0, part, 5)?; }
        let rows = seen.grid.rows() as u32;
        if place + rows > 16_384 { place = 0 }
        let of = ((rows + 111) / 222).clamp(1, 32) as u8;
        let mut times = vec![];
        for part in 0..of {
            let (hung, time) = see(one, &seen.picture, place, part, of)?;
            times.push(time);
            assert_eq!(hung.is_some(), part + 1 == of);
            if let Some(spot) = hung { out.push((one.fetch(spot)?, std::mem::take(&mut times))) }
        }
        place += rows;
    }
    let status = one.fetch(one.ground_box())?;
    assert!(status[..4] == [0; 4], "a meeting has failed: {:?}", &status[..16]);
    Ok(out)
}

impl One<'_, '_> {
    /// The first bytes of a card's box say whether a meeting went wrong.
    fn ground_box(&self) -> Spot {
        Spot { on: doors::On::Here, at: 0, bytes: 256 }
    }
}

fn main() -> Done {
    card::prepare(Layout::Usual)?;
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [pack, libraries, references, names @ ..] = &args[..] else { panic!("tower PACK KERNELS REFERENCES [NAME...]") };
    let mut names: Vec<String> = names.iter().map(|name| name.to_string_lossy().into()).collect();
    if names.is_empty() {
        names = std::fs::read_dir(references).unwrap().map(|e| e.unwrap()).filter(|e| e.path().join("half16").exists()).map(|e| e.file_name().to_string_lossy().into()).collect();
        names.sort();
    }
    let album: Vec<_> = names.iter().zip(1..).map(|(name, n)| open(&references.join(name), n)).collect();
    let packs: Vec<_> = (0..12).map(|rank| Pack::open(pack.join(format!("rank{rank}.hpk"))).unwrap()).collect();
    let heads: Vec<_> = packs.iter().map(Pack::head).collect();
    let family = DeepSeek::read(&heads).unwrap().with_pictures(pack, heads[0]).unwrap();
    let mut parts = family.fit(32 << 30, &Wishes { longest: Some(Pos(4096)), chats: Some(1), ..Wishes::default() }).unwrap().parts;
    parts.truncate(4);
    for part in &mut parts {
        part.bind(pack).unwrap();
        assert_eq!(part.beside().len(), 1, "no file with pictures beside this pack");
    }
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = Machine::start(&STOP)?;
    let cards = machine.cards()?;
    assert!(cards.len() == 4 && cards.iter().all(|(_, name)| name.contains("V100")), "four V100s are wanted: {cards:?}");
    let kernels = Kernels::open(libraries)?;
    let weights = File::open(pack.join(FILE)).unwrap();
    let all = Barrier::new(4);
    let told = std::thread::scope(|scope| {
        let jobs: Vec<_> = peers::ports(4)?.into_iter().zip(parts).enumerate().map(|(rank, (port, part))| {
            let (machine, kernels, bus, album, all, weights) = (&machine, &kernels, &cards[rank].0, &album, &all, &weights);
            scope.spawn(move || machine.on(bus, rank as u32, move |card| look(&mut One::new(rank, port, card, kernels, part, weights)?, album, all)))
        }).collect();
        jobs.into_iter().map(|job| job.join().unwrap().inspect_err(|fault| eprintln!("{fault}"))).collect::<Done<Vec<_>>>()
    })?;
    let mut good = true;
    for (n, seen) in album.iter().enumerate() {
        let (rows, _) = &told[0][n];
        let alike = told.iter().all(|card| card[n].0 == *rows);
        let (down, across) = seen.grid.cells();
        let cells: Vec<f32> = rows.chunks(TEXT * 2).enumerate().filter(|(row, _)| (1..=down * (across + 1)).contains(row) && row % (across + 1) != 0).flat_map(|(_, row)| row.as_chunks::<2>().0.iter().map(|h| number(*h))).collect();
        let ((mean, worst), (their_mean, their_worst)) = (off(&cells, &seen.float), off(&seen.half16, &seen.float));
        let near = mean <= their_mean && worst <= their_worst;
        let times: Vec<_> = (0..told[0][n].1.len()).map(|part| told.iter().map(|card| card[n].1[part].as_secs_f64() * 1000.0).fold(0.0, f64::max)).collect();
        println!("{}: {} rows, off by {mean:.5} in the mean and {worst:.5} in the worst row, the maker's BF16 by {their_mean:.5} and {their_worst:.5}; the four cards {}; {:.1} ms in parts of {:.1?}{}",
            seen.name, seen.grid.rows(), if alike { "agree to the bit" } else { "DIFFER" }, times.iter().sum::<f64>(), times, if near && alike { "" } else { "  FAILS" });
        good &= near && alike;
    }
    if good { Ok(()) } else { Err(Fault::refused("the tower is not what it should be")) }
}
