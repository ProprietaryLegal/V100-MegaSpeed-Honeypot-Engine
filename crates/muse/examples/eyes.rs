// SPDX-License-Identifier: Apache-2.0
//! Run the same launch list on a card or audit it without one.
use card::{Done, Fault, Fill, Orders};
use doors::{Ground, Kernels, Launch, On, Spot, Use, norm};
use layers::Weights;
use model::{Lay, Letter, Step};
use muse::Table;
use muse::eyes::{Batch, Eyes, Id, Picture, Prompt, Row};
use pack::{Layout, Pack};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

const ROW: usize = 2 * 6656;
const WAIT: Duration = Duration::from_secs(10);

struct Trial {
    folder: PathBuf,
    steps: Vec<Step>,
    data: Vec<u8>,
    parts: Vec<(Spot, usize)>,
    prompt: Prompt,
    sources: Vec<Option<usize>>,
    bytes: u64,
}

fn read_numbers(data: &[u8], parts: &[(Spot, usize)], spot: Spot) -> Vec<i32> {
    let (whole, start) = parts.iter().find(|(p, _)| p.at <= spot.at && spot.end() <= p.end()).unwrap();
    let at = start + (spot.at - whole.at) as usize;
    model::numbers(&data[at..at + spot.bytes as usize]).collect()
}

fn exercise(eyes: &Eyes, weights: Spot, table: Table, first: Spot, folder: PathBuf) -> Trial {
    let grid = fs::read_to_string(folder.join("grid")).unwrap();
    let input = if std::env::var_os("VISION_FROM_IMAGES").is_some() { "images" } else { "patches" };
    let file = fs::read(folder.join(input)).unwrap();
    let samples: Vec<f32> = file.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let (raw, tail) = samples.as_chunks::<1176>();
    assert!(file.len().is_multiple_of(4) && tail.is_empty());
    let ids = fs::read(folder.join("ids")).unwrap();
    let mut pictures = vec![];
    let mut rows = vec![];
    let mut sources = vec![];
    let mut tokens = vec![];
    let markers = raw.len() / 4 + 2 * grid.lines().count() <= 4096;
    let mut count = 0;
    for (i, line) in grid.lines().enumerate() {
        let dims: Vec<usize> = line.split_whitespace().map(|s| s.parse().unwrap()).collect();
        let [h, w] = dims[..] else { panic!("bad grid") };
        let id = Id(ids[32 * i..32 * (i + 1)].try_into().unwrap());
        let from = count * 4;
        let part = &raw[from..from + h * w * 4];
        assert!(Picture::new(id, h, w, &part[1..]).is_err());
        assert!(Picture::new(id, h, 4097, part).is_err());
        let mut spoiled = part.to_vec();
        spoiled[0][588] = -spoiled[0][0];
        assert!(Picture::new(id, h, w, &spoiled).is_err());
        spoiled[0][0] = 0.;
        spoiled[0][588] = 0.;
        assert!(Picture::new(id, h, w, &spoiled).is_err());
        pictures.push(Picture::new(id, h, w, part).unwrap());
        if markers {
            tokens.push(200080);
            rows.push(Row::Word);
            sources.push(None);
        }
        for cell in 0..h * w {
            tokens.push(200092);
            rows.push(Row::Cell { picture: id, cell });
            sources.push(Some(count + cell));
        }
        if markers {
            tokens.push(200081);
            rows.push(Row::Word);
            sources.push(None);
        }
        count += h * w;
    }
    assert_eq!(raw.len(), count * 4);
    if folder.ends_with("mixed") {
        // Another chat uses the same pictures. Give it the same cells without
        // adding any second copy of their patches to the letter.
        assert!(Batch::new(&pictures[1..], &rows).is_err());
        tokens.extend_from_within(..);
        rows.extend_from_within(..);
        sources.extend_from_within(..);
    }
    assert!(Batch::new(&pictures, &[Row::Cell { picture: pictures[0].id(), cell: count }]).is_err());
    let batch = Batch::new(&pictures, &rows).unwrap();
    let mut lay = Lay::default();
    lay.take(first.end());
    assert_eq!(lay.take(weights.bytes), weights);
    let word = lay.take((rows.len() * 4) as u64);
    let past = lay.take((rows.len() * ROW) as u64);
    let hidden = lay.take(past.bytes);
    let prompt = Prompt { past, hidden, first };
    let work = lay.take(batch.workspace());
    let mut data = vec![0; word.bytes as usize + batch.letter_bytes()];
    let mut letter = Letter::new(&mut data);
    assert!(eyes.place(&batch, work.part(0, work.bytes - 1), prompt, &mut letter).is_err());
    let bad = Prompt { hidden: work, ..prompt };
    assert!(eyes.place(&batch, work, bad, &mut letter).is_err());
    assert!(letter.parts().is_empty());
    letter.numbers(word, tokens);
    let (many, eps, next) = (rows.len() as i32, 1e-5, first);
    let (words, mut given) = match table {
        Table::Quantized(table) => {
            let step = norm::First {
                rows: many, width: 6656, words: 202240, eps, scale: table.scale[0],
                word, codes: table.codes, scales: table.scales, next, past, hidden,
            };
            (Step::from(step), vec![weights, first, table.codes, table.scales])
        }
        Table::Half(table) => {
            (norm::FirstHalf { rows: many, words: 202240, eps, word, table, next, past, hidden }.into(), vec![weights, first])
        }
    };
    let mut steps = vec![words];
    let pass = eyes.place(&batch, work, prompt, &mut letter).unwrap();
    steps.extend(eyes.steps(pass));
    let parts = letter.parts().to_vec();
    let mut short = given.clone();
    short.push(word);
    given.extend(parts.iter().map(|p| p.0));
    model::audit(&steps, &given).unwrap();
    assert!(model::audit(&steps, &short).is_err());
    assert!(model::audit(&steps[1..], &given).is_err());
    let numbers = |s| read_numbers(&data, &parts, s);
    let ends = fs::read(folder.join("windows")).unwrap();
    let mut full = vec![0];
    for line in grid.lines() {
        let cells: i32 = line.split_whitespace().map(|x| x.parse::<i32>().unwrap()).product();
        full.push(full.last().unwrap() + 4 * cells);
    }
    let tiles = |ends: Vec<i32>| -> Vec<i32> {
        ends.windows(2).flat_map(|w| (w[0]..w[1]).step_by(64).flat_map(move |q| [q, w[0], w[1]])).collect()
    };
    let windows = tiles(model::numbers(&ends).collect());
    let pictures = tiles(full);
    let mut layers = 0;
    let mut names = BTreeSet::new();
    for step in &steps {
        let Step::Run(d) = step else { panic!("unexpected copy") };
        names.insert(d.name());
        assert!(d.touches().iter().all(|(_, _, spot)| spot.end() <= lay.used()));
        match d {
            Launch::VisionAttend(a) => {
                layers += 1;
                let want = if layers % 4 == 0 || layers == 50 { &pictures } else { &windows };
                assert_eq!(&numbers(a.spans), want);
            }
            Launch::VisionShuffle(a) => {
                let reference = fs::read(folder.join("shuffle")).unwrap();
                assert!(model::numbers(&reference).eq(numbers(a.source)));
            }
            Launch::VisionPut(a) => {
                let want: Vec<_> = sources.iter().map(|x| x.map_or(-1, |i| i as i32)).collect();
                assert_eq!(numbers(a.source), want);
            }
            _ => {}
        }
    }
    assert_eq!(layers, 50);
    assert_eq!(names.iter().filter(|k| k.starts_with("vision_")).count(), 10);
    println!(
        "{}: {count} cells, {} launches, {} scratch bytes, {} letter bytes",
        folder.display(),
        steps.len(),
        work.bytes,
        data.len()
    );
    Trial { folder, steps, data, parts, prompt, sources, bytes: lay.used() }
}

fn io_error(e: std::io::Error) -> Fault {
    Fault::refused(e.to_string())
}

struct Device<'a, 'id> {
    ground: Ground<'id>,
    queue: card::Queue<'id>,
    kernels: &'a Kernels,
    host: card::HostBlock<'id>,
}

impl Device<'_, '_> {
    fn load(&self, f: &File, mut offset: u64, spot: Spot) -> Done {
        let block = self.host.place();
        for start in (0..spot.bytes).step_by(block.bytes() as usize) {
            let n = (spot.bytes - start).min(block.bytes());
            // SAFETY: every copy finishes before the next use of these pinned bytes.
            f.read_exact_at(&mut unsafe { self.host.bytes() }[..n as usize], offset).map_err(io_error)?;
            self.queue.copy(self.ground.place(spot.part(start, n))?, block.part(0, n).unwrap())?;
            self.queue.finish(WAIT)?;
            offset += n;
        }
        Ok(())
    }

    fn read(&self, spot: Spot) -> Done<Vec<u8>> {
        self.queue.copy(self.host.place().part(0, spot.bytes).unwrap(), self.ground.place(spot)?)?;
        self.queue.finish(WAIT)?;
        // SAFETY: all preceding transfers have finished. The copy is owned.
        Ok(unsafe { self.host.bytes() }[..spot.bytes as usize].to_vec())
    }

    fn run(&self, trial: &Trial, spoil: Option<&str>) -> Done<Vec<u8>> {
        let q = &self.queue;
        let host = self.host.place();
        // SAFETY: the previous run or load has drained this queue.
        (unsafe { self.host.bytes() })[..trial.data.len()].copy_from_slice(&trial.data);
        for &(to, from) in &trial.parts {
            q.copy(self.ground.place(to)?, host.part(from as u64, to.bytes).unwrap())?;
        }
        let [Step::Run(first @ (Launch::NormFirst(_) | Launch::NormFirstHalf(_))), steps @ ..] = &trial.steps[..] else { unreachable!() };
        self.kernels.launch(q, &self.ground, first)?;
        let Prompt { past, hidden, .. } = trial.prompt;
        let initial = [(hidden, self.read(hidden)?), (past, self.read(past)?)];
        let profile = spoil.is_none() && std::env::var_os("VISION_PROFILE").is_some();
        let mut times = BTreeMap::<_, Duration>::new();
        let mut layer = 0;
        let start = Instant::now();
        let mut spoiled = false;
        for step in steps {
            let Step::Run(launch) = step else { unreachable!() };
            let before = profile.then(Instant::now);
            self.kernels.launch(q, &self.ground, launch)?;
            if let Some(tick) = before {
                q.finish(WAIT)?;
                let key = if matches!(launch, Launch::VisionAttend(_)) {
                    layer += 1;
                    if layer % 4 == 0 || layer == 50 { "full attention" } else { "window attention" }
                } else {
                    launch.name()
                };
                *times.entry(key).or_default() += tick.elapsed();
            }
            if !spoiled && Some(launch.name()) == spoil {
                let (_, _, output) =
                    launch.touches().into_iter().find(|(usage, _, _)| matches!(usage, Use::Out | Use::InOut)).unwrap();
                q.fill(self.ground.place(output)?, Fill::Bytes(0))?;
                spoiled = true;
            }
        }
        q.finish(WAIT)?;
        assert_eq!(spoiled, spoil.is_some());
        if !spoiled {
            println!("{} queued and finished in {:.3} ms", trial.folder.display(), start.elapsed().as_secs_f64() * 1000.);
            for (name, elapsed) in times {
                println!("{name} {:.3} ms including waits", elapsed.as_secs_f64() * 1000.);
            }
        }
        let mut features = vec![];
        for (spot, original) in initial {
            features.clear();
            let answer = self.read(spot)?;
            let pairs = answer.as_chunks::<ROW>().0.iter().zip(original.as_chunks::<ROW>().0);
            for ((row, old), src) in pairs.zip(&trial.sources) {
                if let Some(index) = src {
                    let at = *index * ROW;
                    if at == features.len() {
                        features.extend_from_slice(row);
                    } else {
                        assert_eq!(row, &features[at..at + ROW], "repeated picture changed");
                    }
                } else if spoil != Some("vision_put") {
                    assert_eq!(row, old, "marker changed");
                }
            }
            if spot == hidden && !spoiled {
                fs::write(trial.folder.join("hidden"), &features).map_err(io_error)?;
            }
        }
        Ok(features)
    }
}

fn main() -> Done {
    card::prepare(card::Layout::Usual)?;
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [path, cases, libraries, names @ ..] = args.as_slice() else { panic!("PACK REF DIR_OR_cpu CASE...") };
    assert!(!names.is_empty());
    let pack = Pack::open(path).map_err(io_error)?;
    let mut head = pack.head().clone();
    let all = Spot { on: On::Here, at: 0, bytes: head.data_bytes as u64 };
    Eyes::read(&head, all).unwrap();
    head.pictures = false;
    assert!(Eyes::read(&head, all).is_err());
    head.pictures = true;
    // Only the table, layer zero's norm and the picture section go to the card. An FP16 table stands behind the pictures.
    let prefix = Weights::new(&head, all);
    let first = prefix.vector("layers.0.input_layernorm.weight", 6656).unwrap();
    let words = head.weight("embed_tokens.weight").unwrap().clone();
    let quantized = (words.layout != Layout::Fp16).then(|| prefix.rows("embed_tokens.weight", 202240, 6656).unwrap());
    assert!(quantized.is_none_or(|t| t.codes.end() <= first.at && t.scales.end() <= first.at));
    head.tensors.retain(|w| w.name.starts_with("vision_"));
    let base = head.tensors[0].offset;
    for t in &mut head.tensors {
        t.offset -= base;
    }
    head.data_bytes -= base;
    let mut lay = Lay::default();
    let text = lay.take(first.end());
    let weights = lay.take(head.data_bytes as u64);
    let eyes = Eyes::read(&head, weights).unwrap();
    let table = quantized.map_or_else(
        || {
            assert_eq!(words.shape, [202240, 6656]);
            Table::Half(weights.part((words.offset - base) as u64, words.bytes as u64))
        },
        Table::Quantized,
    );
    let trials: Vec<_> = names.iter().map(|name| exercise(&eyes, weights, table, first, cases.join(name))).collect();
    if libraries.as_path() == Path::new("cpu") {
        return Ok(());
    }
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = card::Machine::start(&STOP)?;
    let cards = machine.cards()?;
    let [(bus, model)] = cards.as_slice() else { return Err(Fault::refused("pin one card by UUID")) };
    let bytes = trials.iter().map(|t| t.bytes).max().unwrap().next_multiple_of(card::Sort::Card.page());
    assert!(bytes < 8_000_000_000);
    println!("{model}, {bytes} device bytes");
    let f = File::open(path).map_err(io_error)?;
    let start = pack.data_offset();
    machine.on(bus, 0, |card| {
        let kernels = Kernels::open(libraries)?;
        let queue = card.queue(0, 0)?;
        kernels.prepare(&queue)?;
        queue.finish(WAIT)?;
        let at = 0x1000_0000_0000;
        let mut space = card.space(std::slice::from_ref(&(at..at + bytes)))?;
        let (free, _) = card.room()?;
        println!("{free} bytes free after preparing the kernel libraries");
        if free < bytes {
            return Err(Fault::refused(format!("inconclusive, need {bytes} bytes but only {free} remain")));
        }
        space.lay(at, &[&card.pages(bytes)?])?;
        let host = card.host_block(64 << 20)?;
        let ground = Ground { here: space.place(at, bytes).unwrap(), host: host.place(), peers: vec![] };
        let device = Device { ground, queue, kernels: &kernels, host };
        device.load(&f, (start + base) as u64, weights)?;
        device.load(&f, start as u64, text)?;
        for trial in &trials {
            if trial.folder.ends_with("one") {
                let mut seen = BTreeSet::new();
                for step in &trial.steps {
                    let Step::Run(d) = step else { unreachable!() };
                    if d.name().starts_with("vision_") && seen.insert(d.name()) {
                        let filename = format!("bad-{}", d.name().strip_prefix("vision_").unwrap());
                        fs::write(trial.folder.join(filename), device.run(trial, Some(d.name()))?).map_err(io_error)?;
                    }
                }
                assert_eq!(seen.len(), 10);
            }
            let cells = device.run(trial, None)?;
            if trial.folder.ends_with("mixed") {
                assert_eq!(cells, device.run(trial, None)?, "mixed replay changed a bit");
            }
            fs::write(trial.folder.join("gpu"), cells).map_err(io_error)?;
        }
        Ok(())
    })
}
