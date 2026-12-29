// SPDX-License-Identifier: Apache-2.0
//! Drive an actual first reply and proposal through the desk, then interrupt
//! a long read with this writer. The card-facing check stops at the launch list.
use deepseek::{DeepSeek, Lexicon, Table};
use desk::{Ask, Desk, Draw, Order, Pos, Question, Rows, Time, Word};
use model::{Family, Letter, Part, Step, Wishes};
use pack::safetensors::Checkpoint;
use std::{env, fs, path::PathBuf, sync::Arc};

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

/// Exercise the host half of an actual pack without copying 203 GB or
/// writing pretend rank files. The checksum list covers both whole shards.
fn check_host(source: &std::path::Path, path: &std::path::Path, mut obj: json::Object) -> Result<DeepSeek, Box<dyn std::error::Error>> {
    use std::{fmt::Write, io::Read, os::unix::fs::symlink};
    let crc = pack::Crc32c::new()?;
    fs::create_dir(path)?;
    let host = path.join("engram");
    fs::create_dir(&host)?;
    symlink(source.join("token-map.bin").canonicalize()?, path.join("token-map.bin"))?;
    let map = fs::read(path.join("token-map.bin"))?;
    let checksum = crc.checksum(&map);
    obj.set("map_crc32c", checksum ^ 1);
    assert!(matches!(Lexicon::open(path,&obj),Err(e) if e.to_string()=="Engram map CRC mismatch"));
    obj.set("map_crc32c", checksum);
    let mut sums = vec![];
    let mut block = vec![0; 64 << 20];
    for i in [47, 48] {
        let name = format!("model-{i:05}-of-00048.safetensors");
        symlink(source.join(&name).canonicalize()?, host.join(&name))?;
        let mut f = fs::File::open(host.join(&name))?;
        let size = f.metadata()?.len() as usize;
        for pos in (0..size).step_by(block.len()) {
            let n = (size - pos).min(block.len());
            f.read_exact(&mut block[..n])?;
            sums.push(crc.checksum(&block[..n]));
        }
        println!("shard {i} checked {size} bytes");
    }
    obj.set("host_crc32c", sums);
    let mut digest = String::new();
    for byte in pack::sha256(&fs::read(source.join("model.safetensors.index.json"))?) {
        write!(digest, "{byte:02x}").unwrap();
    }
    let sizes = deepseek::Sizes::read(&obj)?;
    let mut heads = vec![];
    for i in 0..12 {
        let image = deepseek::Image::new(&sizes, pack::Rank::new(i, 12)?)?;
        heads.push(image.reserved_head(obj.clone(), &digest)?);
    }
    Ok(DeepSeek::read(&heads.iter().collect::<Vec<_>>())?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let original = PathBuf::from(args.next().ok_or("expected original 1214")?);
    if original.as_os_str() == "sample" {
        let src = PathBuf::from(args.next().ok_or("missing source")?);
        let out = PathBuf::from(args.next().ok_or("missing output")?);
        let digest = args.next().ok_or("missing index digest")?.into_string().expect("digest");
        let mia = args.next().map(PathBuf::from);
        return Ok(pack::deepseek::sample(&src, mia.as_deref(), &out, &digest)?);
    }
    let oracle = PathBuf::from(args.next().ok_or("expected processor reference directory")?);
    let mut reading = ask(6820);
    let mut continuation = None;
    let mut host = None;
    if let Some(mode) = args.next() {
        if mode == "host" {
            host = Some(PathBuf::from(args.next().ok_or("missing new host folder")?));
        } else if mode == "verify" {
            continuation = Some(PathBuf::from(args.next().ok_or("missing verification directory")?));
        } else {
            assert_eq!(mode, "record");
            let tokens = fs::read(oracle.join("preamble.bin"))?;
            assert!(tokens.len().is_multiple_of(4));
            reading.question.prompt = model::numbers(&tokens).map(|id| Word(id as u32)).collect();
        }
    }
    let config = json::parse(&fs::read(original.join("config.json"))?)?;
    let map = fs::read(oracle.join("token-map.bin"))?;
    let tables = Arc::new(Lexicon::from_source(&map, Checkpoint::open(&original)?)?);
    let mut past = [Word(2); 4];
    let mut hashes = vec![];
    for w in ask(1).question.prompt.iter() {
        past.rotate_left(1);
        past[3] = *w;
        for table in [Table::BeforeOne, Table::BeforeFourteen] {
            hashes.extend(tables.hashes(table, past).map(|x| x as u64));
        }
    }
    assert_eq!(
        hashes.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>(),
        fs::read(oracle.join("hashes.bin"))?
    );
    let ids = fs::read(oracle.join("proposal.bin"))?;
    assert_eq!(ids.len(), 24);
    let proposal: Vec<_> = model::numbers(&ids).collect();
    let features = fs::read(oracle.join("features.bin"))?;
    assert_eq!(features.len(), 3 * 2 * 24 * 264);
    for cards in [12, 8] {
        let choices = if cards == 8 {
            pack::deepseek::Choices::mia()
        } else {
            pack::deepseek::Choices::published()
        };
        let obj = config.at("config").object()?;
        let family = if let Some(dir) = &host {
            check_host(&original, dir, obj.clone())?
        } else {
            DeepSeek::with_choices(obj, cards, &choices)?
        };
        let wishes = Wishes {
            longest: Some(Pos(1048576)),
            chats: Some(3),
            ..Wishes::default()
        };
        let mut fit = family.fit(31998 << 20, &wishes)?;
        let mut desk = Desk::new(fit.batching, fit.settings);
        let mut room = vec![0; fit.parts[0].plan().letter as usize];
        if let Some(dir) = &host {
            for p in &mut fit.parts {
                p.bind(dir)?;
                p.settle()?;
            }
            assert!(fit.parts[0].bind(dir).is_err());
            assert!(fit.parts[1].bind_source(tables.clone()).is_err());
        } else {
            for p in fit.parts.iter_mut().take(4) {
                p.bind_source(tables.clone())?;
            }
        }
        let writer = desk.arrive(ask(1), Time(0)).unwrap();
        let first = desk.next(Time(0)).unwrap();
        let piece = first.piece().0;
        let mut report = [-1; 14];
        report[..4].copy_from_slice(&[piece as i32, (piece >> 32) as i32, 1, proposal[0]]);
        report[9..].copy_from_slice(&proposal[1..]);
        let bytes: Vec<_> = report.into_iter().flat_map(i32::to_le_bytes).collect();
        for (i, p) in fit.parts.iter_mut().enumerate() {
            let mut l = Letter::new(&mut room);
            let shape = p.letter(&first, &mut l);
            p.plan().audit(&p.steps(&shape))?;
            let mut stale = bytes.clone();
            stale[0] ^= 1;
            assert!(p.said(&first, &stale).is_err());
            let out = p.said(&first, &bytes)?;
            assert_eq!(out[0].words, [Word(proposal[0] as u32)]);
            assert_eq!(out[0].drafts.words.len(), 5);
            if i == 0 {
                let starts: Vec<_> = l
                    .parts()
                    .iter()
                    .filter(|(spot, _)| spot.bytes == 3 * 24 * 264)
                    .map(|(_, offset)| *offset)
                    .collect();
                assert_eq!(starts.len(), 2);
                for (n, at) in starts.into_iter().enumerate() {
                    let len = 3 * 24 * 264;
                    assert_eq!(&room[at..at + len], &features[n * len..(n + 1) * len]);
                }
            }
        }
        if host.is_some() {
            println!("One host binding on four ranks, two Engram rows per token matched the publisher");
            return Ok(());
        }
        let real = fit.parts[0].said(&first, &bytes)?;
        let got = desk.done(first.piece(), real.clone());
        assert_eq!(got[0].words, real[0].words);
        if let Some(dir) = &continuation {
            let verify = desk.next(Time(1)).unwrap();
            let piece = verify.piece().0;
            let raw = fs::read(dir.join("answer.bin"))?;
            let all: Vec<_> = model::numbers(&raw).collect();
            let keep = all.len() - 5;
            assert!((1..=6).contains(&keep));
            let mut reply = [-1; 14];
            reply[..3].copy_from_slice(&[piece as i32, (piece >> 32) as i32, keep as i32]);
            reply[3..3 + keep].copy_from_slice(&all[..keep]);
            reply[9..].copy_from_slice(&all[keep..]);
            let wire: Vec<_> = reply.into_iter().flat_map(i32::to_le_bytes).collect();
            for p in &mut fit.parts {
                let mut l = Letter::new(&mut room);
                let shape = p.letter(&verify, &mut l);
                p.plan().audit(&p.steps(&shape))?;
                assert_eq!(p.said(&verify, &wire)?[0].words.len(), keep);
            }
            let got = desk.done(verify.piece(), fit.parts[0].said(&verify, &wire)?);
            assert_eq!(got[0].words.iter().map(|w| w.0 as i32).collect::<Vec<_>>(), all[..keep]);
            let next = desk.next(Time(2)).ok_or("expected another round")?;
            let Order::Write { rounds, .. } = &next else {
                panic!("expected a write")
            };
            assert_eq!(rounds[0].from, Pos(3 + keep as u32));
            assert_eq!(rounds[0].words.iter().map(|w| w.0 as i32).collect::<Vec<_>>(), all[keep - 1..]);
            let expected = fs::read(dir.join("resumed.bin"))?;
            let len = 6 * 24 * 264;
            assert_eq!(expected.len(), 2 * len);
            for (i, p) in fit.parts.iter_mut().enumerate() {
                let mut l = Letter::new(&mut room);
                let shape = p.letter(&next, &mut l);
                p.plan().audit(&p.steps(&shape))?;
                if i < 4 {
                    let starts: Vec<_> = l
                        .parts()
                        .iter()
                        .filter(|(s, _)| s.bytes == len as u64)
                        .map(|(_, offset)| *offset)
                        .collect();
                    assert_eq!(starts.len(), 2);
                    for (at, want) in starts.into_iter().zip(expected.chunks_exact(len)) {
                        assert_eq!(&room[at..at + len], want);
                    }
                }
            }
            println!(
                "{cards} cards, kept {keep} inputs, resumed at {}, next {:?}, Engram matched",
                3 + keep,
                &all[keep - 1..]
            );
            continue;
        }
        let end = reading.question.prompt.len();
        let reader = desk.arrive(reading.clone(), Time(1)).unwrap();
        let mut positions = vec![0usize; cards / 4];
        let mut writes = 0;
        let mut parts = 0;
        let mut overlap = false;
        let mut pipe = runner::pipeline::Pipeline::new(cards / 4)?;
        let mut short = false;
        let mut outstanding = std::collections::BTreeSet::new();
        let mut traces = std::collections::BTreeMap::new();
        loop {
            let order = desk.next(Time(2)).expect("stalled before the final chunk");
            if let Order::Part { work, .. } = &order {
                pipe.advance(work)?;
            }
            let mut sent = vec![];
            let mut received = vec![];
            for (i, p) in fit.parts.iter_mut().enumerate() {
                let mut l = Letter::new(&mut room);
                let shape = p.letter(&order, &mut l);
                let steps = p.steps(&shape);
                p.plan().audit(&steps)?;
                for step in steps {
                    if let Step::Run(doors::Launch::LinksStage(hop)) = step {
                        if hop.send == 1 {
                            sent.push((i % 4, hop.rail.at));
                        } else {
                            received.push((i % 4, hop.rail.at));
                        }
                        if matches!(order, Order::Write { .. }) {
                            assert!(!outstanding.contains(&(i % 4, hop.rail.at)));
                        }
                        if cards == 12 && hop.wide.is_none() {
                            assert!(hop.mirror.is_some());
                            short = true;
                        }
                    }
                    if i % 4 == 0
                        && let Step::Run(doors::Launch::StateTransport(_) | doors::Launch::LinksCarry(_)) = step
                        && let Order::Part { work, .. } = &order
                    {
                        let w = work[i / 4].as_ref().unwrap();
                        *traces.entry((w.chunk.no, w.chunk.depth == desk::Depth::All)).or_insert(0) += 1;
                    }
                }
            }
            match &order {
                Order::Write { rounds, .. } => {
                    writes += 1;
                    assert_eq!(rounds[0].from, Pos(3));
                    assert_eq!(rounds[0].words.iter().map(|w| w.0 as i32).collect::<Vec<_>>(), proposal);
                    assert!(desk.leave(writer));
                    // A cancelled chat still drains its outstanding piece. The
                    // desk explicitly ignores the old reply after cancellation.
                    assert!(desk.done(order.piece(), real.clone()).is_empty());
                }
                Order::Part { work, .. } => {
                    parts += 1;
                    overlap |= work.iter().flatten().count() >= 2;
                    for (position, item) in positions.iter_mut().zip(work) {
                        if let Some(w) = item {
                            assert_eq!(w.chunk.from.0 as usize, *position);
                            if w.end == w.of {
                                *position += w.chunk.rows.0 as usize;
                            }
                        }
                    }
                    for k in received {
                        assert!(outstanding.remove(&k));
                    }
                    for k in sent {
                        assert!(outstanding.insert(k));
                    }
                    if order.answers() == [reader] {
                        break;
                    }
                    assert!(desk.done(order.piece(), vec![]).is_empty());
                }
                _ => panic!("expected staged work"),
            }
        }
        assert_eq!(positions, vec![end; cards / 4]);
        assert!(pipe.empty());
        assert!(overlap && outstanding.is_empty() && writes == 1);
        assert!(cards == 8 || short);
        let mut full = 0;
        for ((_, all), n) in traces {
            if all {
                full += 1;
            }
            // Two operations per target layer. Three draft blocks at the end only.
            assert_eq!(
                n,
                if !all {
                    42
                } else if full == 3 {
                    86
                } else {
                    80
                }
            );
        }
        assert_eq!(full, 3);
        println!("{cards} cards, {end} tokens, {parts} part orders, real 6-input write, no outstanding rails");
    }
    Ok(())
}
