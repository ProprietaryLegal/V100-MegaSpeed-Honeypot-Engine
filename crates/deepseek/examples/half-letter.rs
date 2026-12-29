// SPDX-License-Identifier: Apache-2.0
//! Check the actual letters against the publisher's Engram rows from replay.py.
use deepseek::{DeepSeek, Lexicon};
use desk::{Ask, Command, Desk, Draw, Overlap, Pos, Question, Rows, Time, Word};
use model::{Family, Letter, Part, Wishes};
use pack::safetensors::Checkpoint;
use std::{env, fs, path::PathBuf, sync::Arc};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let source = args.next().ok_or("need source")?;
    let reference = args.next().ok_or("need replay output")?;
    let expected = fs::read(reference.join("features.bin"))?;
    let table = Arc::new(Lexicon::from_source(
        &fs::read(reference.join("token-map.bin"))?,
        Checkpoint::open(&source)?,
    )?);
    let config = json::parse(&fs::read(source.join("config.json"))?)?;
    let family = DeepSeek::with_planes(config.at("config").object()?)?;
    let mut fit = family.fit(
        31998 << 20,
        &Wishes {
            longest: Some(Pos(131072)),
            chats: Some(1),
            ..Wishes::default()
        },
    )?;
    fit.parts[0].bind_source(table)?;
    let mut resume = Desk::new(fit.batching.clone(), fit.settings);
    let mut desk = Desk::new(fit.batching, fit.settings);
    let mut prompt: Vec<_> = model::numbers(&fs::read(reference.join("preamble.bin"))?)
        .take(54000)
        .map(|n| Word(n as u32))
        .collect();
    assert_eq!(prompt.len(), 54000);
    let mut room = vec![0; fit.parts[0].plan().letter as usize];
    // Exhaust the live 256-row window. The next question starts from
    // the saved ring and has enough new words to use X and P together.
    let ask = |end: usize| Ask {
        question: Question {
            prompt: prompt[..end].into(),
            most: Rows(512),
            ends: [Word(1)].into(),
            draw: Draw::Greedy,
            more: None,
        },
        alone: false,
        every_row: false,
    };
    resume.arrive(ask(8192), Time(0)).expect("first question");
    let mut replied = 0;
    while let Some(Command::Pass(order)) = resume.next_pipeline(Time(1)) {
        let said = order
            .answers()
            .iter()
            .map(|_| {
                let token = prompt[replied];
                replied += 1;
                desk::Said {
                    words: vec![token],
                    logs: None,
                    drafts: desk::Drafts::default(),
                }
            })
            .collect();
        resume.done(order.piece(), said);
    }
    assert_eq!(replied, 512);
    resume.arrive(ask(54000), Time(2)).expect("continuation");
    let Some(Command::Pass(order)) = resume.next_pipeline(Time(3)) else {
        return Err("no continuation".into());
    };
    let desk::Order::Read { chunks, .. } = &order else {
        return Err("continuation first restores the whole slot".into());
    };
    let [desk::Chunk::Read(first)] = &chunks[..] else {
        return Err("one reader at the slot boundary".into());
    };
    assert_eq!(
        first.start,
        Some(desk::Start::Slot {
            at: Pos(8176),
            from_copy: true
        })
    );
    for rank in [0, 4, 8] {
        let mut letter = Letter::new(&mut room);
        fit.parts[rank].letter(&order, &mut letter);
        assert_eq!(
            letter.copies().len(),
            1,
            "restore before the opening X transfer"
        );
    }
    resume.done(order.piece(), vec![]);
    let Some(Command::Pass(next)) = resume.next_pipeline(Time(4)) else {
        return Err("no continuation after restore".into());
    };
    let open = Overlap::of(&next).expect("share after restore");
    assert!(open.opens());
    assert_eq!(open.0[0].as_ref().unwrap().chunk.from, Pos(12268));
    for rank in [0, 8] {
        let part = &mut fit.parts[rank];
        let mut letter = Letter::new(&mut room);
        let shape = part.letter(&next, &mut letter);
        let sizes: Vec<_> = part
            .steps(&shape)
            .into_iter()
            .filter_map(|s| match s {
                model::Step::Run(doors::Launch::LinksShuttle(d)) if d.tag >= 16 => Some(d.length),
                _ => None,
            })
            .collect();
        assert_eq!(sizes, [13 * 256 * 1024, 6134 * 356, 6134 * 356]);
    }
    println!("Saved windows restored at 8176, X and P opened with 6134 pairs of each source");
    // Put the publisher's three-word probe at a different offset in each
    // chunk. The preceding three pad IDs reproduce its initial history.
    for k in 1..=5 {
        let at = k * 4092 + k * 17;
        prompt[at - 3..at].fill(Word(2));
        prompt[at..at + 3].copy_from_slice(&[Word(2581), Word(270), Word(9637)]);
    }
    desk.arrive(
        Ask {
            question: Question {
                prompt: prompt.into(),
                most: Rows(20),
                ends: [Word(1)].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        },
        Time(0),
    )
    .expect("admit a public prompt");
    while let Some(Command::Pass(order)) = desk.next_pipeline(Time(1)) {
        if let Some(shared) = Overlap::of(&order)
            && shared.0.iter().all(Option::is_some)
        {
            for rank in [0, 4, 8] {
                let part = &mut fit.parts[rank];
                let mut letter = Letter::new(&mut room);
                let shape = part.letter(&order, &mut letter);
                let steps = part.steps(&shape);
                part.plan().audit(&steps)?;
                let parts = letter.parts().to_owned();
                if rank != 4 {
                    for w in shared.0[..3].iter().flatten() {
                        let p = &w.chunk;
                        let stamp = parts
                            .iter()
                            .filter(|(s, _)| s.bytes == 32)
                            .map(|(_, at)| model::numbers(&room[*at..*at + 32]).collect::<Vec<_>>())
                            .find(|v| v[1] == p.from.0 as i32)
                            .expect("missing stamp");
                        assert_eq!(stamp[2] as u64, p.no.0);
                        assert_eq!(stamp[7], 4092);
                    }
                }
                if rank == 0 {
                    let row = 24 * 264;
                    let len = row * 3;
                    // Adjacent fields can share a single DMA. Check the addresses
                    // actually passed to each gather, including its byte offset.
                    let starts: Vec<_> = steps
                        .iter()
                        .filter_map(|step| {
                            let model::Step::Run(doors::Launch::StateFlashReadRows(d)) = step
                            else {
                                return None;
                            };
                            let (s, at) = parts
                                .iter()
                                .find(|(s, _)| s.at <= d.features.at && d.features.end() <= s.end())
                                .expect("unposted Engram field");
                            Some(at + (d.features.at - s.at) as usize)
                        })
                        .collect();
                    assert_eq!(starts.len(), 2);
                    for (n, age) in [0, 2].into_iter().enumerate() {
                        let k = shared.0[age].as_ref().unwrap().chunk.from.0 as usize / 4092;
                        let at = starts[n] + k * 17 * row;
                        assert!(
                            room[at..at + len] == expected[n * len..(n + 1) * len],
                            "wrong table or chunk {k}"
                        );
                    }
                }
            }
            println!(
                "Three X stamps, matching P stamps, Y and P mirrors, both publisher Engram probes matched"
            );
            return Ok(());
        }
        desk.done(order.piece(), vec![]);
    }
    Err("no five-chunk desk step".into())
}
