// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "registered")]

use desk::{Chunk, Depth, Draw, Order, Pages, Prompt, Round, Save, Start, Tables};
use model::{Family, Letter, Part, Wishes};
use nano::Nano;
use pack::Pack;
use std::path::PathBuf;
use units::{ChatNo, ChunkNo, PageNo, PieceNo, Pos, RoundNo, Rows, SlotNo, Word};

// Tekken v15, "The capital of France is Paris, a city on the Seine in northern France."
const TEXT: [u32; 16] = [
    2599, 9056, 1398, 10188, 1460, 13125, 1044, 1263, 11205, 1517, 1327, 59500, 1320, 50580, 10188, 1046,
];

fn read(chats: u8) -> Order {
    Order::Read {
        piece: PieceNo(1),
        chunks: (0..chats)
            .map(|i| {
                Chunk::Read(Prompt {
                    slot: SlotNo(i),
                    chat: ChatNo(i as u64 + 1),
                    no: ChunkNo(i as u64 + 1),
                    from: Pos(0),
                    rows: Rows(5),
                    words: TEXT.map(Word)[..5].into(),
                    start: Some(Start::Empty),
                    pictures: Default::default(),
                    depth: Depth::All,
                    save: Some(Save::Prompt),
                    last: Some(Draw::Greedy),
                    scores: None,
                    pages: Tables {
                        common: Pages {
                            add: vec![PageNo(u32::from(i))],
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                })
            })
            .collect(),
    }
}

fn write(chats: u8, n: usize) -> Order {
    Order::Write {
        piece: PieceNo(2),
        rounds: (0..chats)
            .rev()
            .map(|i| Round {
                slot: SlotNo(i),
                chat: ChatNo(i as u64 + 1),
                no: RoundNo(1),
                from: Pos(5),
                rows: Rows(n as u32),
                words: TEXT[5..5 + n].iter().copied().map(Word).collect(),
                draw: Draw::Greedy,
                scores: vec![],
                parents: vec![],
                pages: Tables::default(),
                beside_prompt: false,
            })
            .collect(),
    }
}

#[test]
fn real_four_ranks() -> Result<(), String> {
    let dir = PathBuf::from(std::env::var_os("NANO_PACK").expect("set NANO_PACK to the four Nano HPKs"));
    let packs: Vec<_> = (0..4)
        .map(|i| Pack::open(dir.join(format!("rank{i}.hpk"))).unwrap())
        .collect();
    let mut refs: Vec<_> = packs.iter().map(Pack::head).collect();
    refs.swap(0, 1);
    assert!(Nano::read(&refs).is_err());
    refs.swap(0, 1);
    let model = Nano::read(&refs)?;
    verify_drafts(&model)?;
    verify_draws(&model)?;
    verify_plain_batch(&model)?;
    verify_mixed_head(&model)?;
    verify_repeated_prompt(&model)?;
    let wishes = Wishes {
        chats: Some(24),
        longest: Some(Pos(65536)),
        pass: Some(Rows(4096)),
        ..Default::default()
    };
    assert!(model.fit(15_296_626_688, &wishes).is_err());
    assert!(
        model
            .fit(
                32 << 30,
                &Wishes {
                    chats: Some(25),
                    ..wishes
                }
            )
            .is_err()
    );
    let mut fit = model.fit(32 << 30, &wishes)?;
    assert_eq!(fit.settings.slots, 24);
    assert_eq!(fit.words, 262144);
    assert_eq!(fit.parts.len(), 4);
    for part in &mut fit.parts {
        let plan = part.plan().clone();
        println!("{} B/rank, {} pages", plan.here, fit.batching.common);
        assert!(plan.here <= 32 << 30);
        assert!(plan.here >= 15_296_626_688 + 1_704_591_360 + u64::from(fit.batching.common) * 16 * 8 * 1280);
        let mut room = vec![0; plan.letter as usize];
        for shape in part.recorded().into_iter().chain(part.others()) {
            part.blank(&shape, &mut Letter::new(&mut room));
            let steps = part.steps(&shape);
            plan.audit(&steps)?;
            // Target body only, after the embedding fork through the readout.
            let launches: usize = steps
                .iter()
                .filter_map(|s| match s {
                    model::Step::Run(l) => Some(l.name()),
                    _ => None,
                })
                .skip_while(|&name| name != "state_triple")
                .skip(1)
                .take_while(|&name| name != "head_shortlist")
                .map(|name| match name {
                    "state_gdp" => 3,
                    "attention_sparse_mqa" | "experts_latent" => 2,
                    "links_sum" => 3,
                    "attention_nano_read" | "state_nano_read" => 4,
                    "attention_nano_read_tp" | "state_nano_read_latent" => 5,
                    "attention_nano_read_raw" | "state_nano_read_wide" => 3,
                    "experts_nano_read_router" | "experts_nano_read_join" => 2,
                    "experts_nano_read" => 6,
                    _ => 1,
                })
                .sum();
            // More than 64 rows go through the programs for prompts: a state in 4 launches in place of 3, a layer's experts in 6 in place of 2.
            let calls = |name: &str| steps.iter().filter(|s| matches!(s, model::Step::Run(l) if l.name() == name)).count();
            let (long, states) = (calls("experts_nano_read"), calls("state_nano_read"));
            let rows = steps.iter().find_map(|s| match s {
                model::Step::Run(doors::Launch::StateTriple(a)) => Some(a.rows),
                _ => None,
            }).unwrap();
            let prompt = usize::from(rows > 64);
            let split = usize::from(rows >= 512);
            let tiles = usize::from(rows % 512 == 0);
            assert_eq!(long, prompt * 28);
            assert_eq!(launches, 32 * 5 + 8 * 8 + 4 * 3 + 28 * 8 + 28 + 1 + states + 4 * long
                 + prompt * (8*2 + 28 + 72*2) + split * (8 + 8*2) + tiles * (28*2 + 28*4));
            assert!([0, 28].contains(&long) && calls("experts_latent") == 28 - long);
            assert!(states == 0 || (states, long) == (32, 28), "{states} states and {long} layers of experts by the programs for prompts");
            for step in &steps {
                match step {
                    model::Step::Run(doors::Launch::StateGdp(a)) => assert!(a.rows <= 64 || a.groups > 1, "one chat's long prompt has a program of its own"),
                    model::Step::Run(doors::Launch::ExpertsLatent(a)) => assert!(a.rows <= 64),
                    _ => (),
                }
            }
            for (name, n) in [
                ("state_gdp", 32 - states),
                ("attention_sparse_mqa", 8 - prompt * 8),
                ("attention_nano_read", (prompt - split) * 8),
                ("attention_nano_read_tp", split * 8),
                ("attention_nano_read_raw", split * 8),
                ("experts_choose_ten", 28 - long),
                ("experts_nano_read_router", long),
                ("experts_nano_read_join", tiles * 28),
                ("links_nano_wide", 72 - prompt * 72),
                ("state_nano_read_wide", prompt * 72),
                ("links_nano_latent", 28 - tiles * 28),
                ("state_nano_read_latent", tiles * 28),
                ("links_sum", 0),
            ] {
                assert_eq!(
                    steps
                        .iter()
                        .filter(|s| matches!(s,model::Step::Run(l) if l.name()==name))
                        .count(),
                    n,
                    "{name}"
                );
            }
        }
        for (chats, n) in (1..=8).map(|r| (1, r)).chain([(2, 3), (24, 1), (24, 8)]) {
            let shape = part.letter(&read(chats), &mut Letter::new(&mut room));
            plan.audit(&part.steps(&shape))?;
            let order = write(chats, n);
            let mut letter = Letter::new(&mut room);
            let shape = part.letter(&order, &mut letter);
            plan.audit(&part.steps(&shape))?;
            assert_eq!(letter.copies().len(), 64 * usize::from(chats));
            let mut answer = vec![0u8; plan.answer.bytes as usize - 16];
            // Each row predicts the following real token. Spoil the second prediction.
            for r in 0..n * usize::from(chats) {
                let word = if r == 1 { TEXT[0] } else { TEXT[6 + r % n] };
                answer[4 * r..4 * r + 4].copy_from_slice(&word.to_le_bytes());
            }
            let said = part.said(&order, &answer)?;
            assert_eq!(said.len(), usize::from(chats));
            assert_eq!(said[0].words.len(), n.min(2));
            if chats > 1 {
                assert_eq!(said.last().unwrap().words.len(), n)
            }
            // The runner checks and strips 16 status bytes before Part::said.
            assert!(part.said(&order, &answer[..answer.len() - 4]).is_err());
            let mut raw = answer.clone();
            raw.extend_from_slice(&[0; 16]);
            assert!(part.said(&order, &raw).is_err());
            answer[..4].fill(255);
            assert!(part.said(&order, &answer).is_err());
        }
        // The two accepted rows are the anchor and first proposal. Preserve the prompt bank.
        let Order::Write { mut rounds, piece } = write(1, 1) else {
            unreachable!()
        };
        rounds[0].from = Pos(7);
        let mut letter = Letter::new(&mut room);
        part.letter(&Order::Write { piece, rounds }, &mut letter);
        assert!(letter.copies().iter().all(|(to, from)| from.at - to.at == 2 * to.bytes));
        let Order::Read { mut chunks, piece } = read(1) else {
            unreachable!()
        };
        let Chunk::Read(p) = &mut chunks[0] else { unreachable!() };
        p.start = Some(Start::Slot {
            at: Pos(5),
            from_copy: true,
        });
        p.from = Pos(5);
        p.words = TEXT.map(Word).into();
        p.rows = Rows(11);
        p.pages.common = Pages {
            first: Pos(0),
            add: vec![PageNo(24)],
            read_only: Pos(5),
            fork: Some((PageNo(0), Rows(5))),
        };
        let mut letter = Letter::new(&mut room);
        let shape = part.letter(&Order::Read { piece, chunks }, &mut letter);
        assert_eq!(letter.copies().iter().filter(|(to, _)| to.bytes == 5 * 1280).count(), 8);
        assert_eq!(
            letter
                .copies()
                .iter()
                .filter(|(to, from)| from.at == to.at + 9 * to.bytes)
                .count(),
            64
        );
        plan.audit(&part.steps(&shape))?;
    }
    Ok(())
}

// The 8,000-token chat must leave at least one row to draw again.
fn verify_repeated_prompt(model: &Nano) -> Result<(), String> {
    use desk::{Model, Reading, Record};
    let wishes = Wishes {
        chats: Some(8),
        longest: Some(Pos(8192)),
        pass: Some(Rows(1024)),
        drafts: Some(Rows(3)),
        ..Default::default()
    };
    let policy = Nano::policy(model.fit(32 << 30, &wishes)?.batching);
    let mut r = Reading {
        began: Pos::ZERO,
        at: Pos::ZERO,
        end: Pos(8000),
        every_row: false,
        from_edge: true,
    };
    let mut saved = None;
    while r.at < r.end {
        let cut = policy.next_chunk(&r);
        assert!(cut.rows.0 > 0 && cut.rows.0 <= 1024);
        r.at = r.at.plus(cut.rows);
        if cut.save == Some(Save::Prompt) {
            saved = Some(r.at);
        }
    }
    assert_eq!(saved, Some(Pos(7984)));
    assert_eq!(r.at, r.end);

    let prompt: std::sync::Arc<[Word]> = TEXT.into_iter().map(Word).cycle().take(8000).collect();
    let record = Record {
        prompt: prompt.clone(),
        answer: vec![],
        done: r.end,
    };
    let mut memory = policy.unused();
    policy.begin(&mut memory, Start::Empty, None);
    policy.ordered(&mut memory, Pos(7984), &prompt);
    policy.ordered(&mut memory, r.end, &prompt);
    let expected = Some(Start::Slot {
        at: Pos(7984),
        from_copy: true,
    });
    assert_eq!(policy.pick_up(&memory, Some(&record), &prompt), expected);
    let mut altered = prompt.to_vec();
    altered.swap(7982, 7983);
    assert_eq!(policy.pick_up(&memory, Some(&record), &altered), None);
    assert_eq!(policy.fork(&memory, &prompt, &prompt), None);
    Ok(())
}

// The existing vocabulary workspace holds eight rows. Three four-row
// chains therefore take two full-vocabulary exchanges on each rank.
fn verify_plain_batch(model: &Nano) -> Result<(), String> {
    let wishes = Wishes {
        chats: Some(3),
        longest: Some(Pos(4096)),
        drafts: Some(Rows(3)),
        ..Default::default()
    };
    let mut fit = model.fit(32 << 30, &wishes)?;
    let mut verify = write(3, 4);
    let Order::Write { rounds, .. } = &mut verify else {
        unreachable!()
    };
    for (i, r) in rounds.iter_mut().enumerate() {
        r.draw = Draw::new(0.7, 0.95, 0, 0.0, i as u64 + 1).unwrap();
    }
    for part in &mut fit.parts {
        let plan = part.plan().clone();
        let mut room = vec![0; plan.letter as usize];
        part.letter(&read(3), &mut Letter::new(&mut room));
        let shape = part.letter(&verify, &mut Letter::new(&mut room));
        let steps = part.steps(&shape);
        plan.audit(&steps)?;
        for name in ["links_scores", "draw_pick"] {
            let calls = steps
                .iter()
                .filter(|s| matches!(s, model::Step::Run(l) if l.name() == name));
            assert_eq!(calls.count(), 2, "{name} for three chains");
        }
    }
    Ok(())
}

// Each chain needs its own four predictions. Only the middle chain
// asks for FP32 winners. The drafter must still see all twelve words.
fn verify_mixed_head(model: &Nano) -> Result<(), String> {
    let wishes = Wishes {
        chats: Some(3),
        longest: Some(Pos(4096)),
        drafts: Some(Rows(3)),
        ..Default::default()
    };
    let mut fit = model.fit(32 << 30, &wishes)?;
    let mut order = write(3, 4);
    let Order::Write { rounds, .. } = &mut order else {
        unreachable!()
    };
    rounds[0].draw = Draw::new(0.7, 0.95, 0, 0.0, 7).unwrap();
    rounds[2].draw = Draw::new(1., 1., 0, 0.0, 123).unwrap();
    for part in &mut fit.parts {
        let plan = part.plan().clone();
        let mut room = vec![0; plan.letter as usize];
        part.letter(&read(3), &mut Letter::new(&mut room));
        let shape = part.letter(&order, &mut Letter::new(&mut room));
        let steps = part.steps(&shape);
        plan.audit(&steps)?;
        let mut winners = Vec::new();
        let mut asks = Vec::new();
        let branch = steps.iter().find_map(|step| {
            match step {
                model::Step::Run(model::Launch::HeadShortlist(h)) => asks.push((h.rows, h.ask.at)),
                model::Step::Run(model::Launch::HeadWinner(w)) => winners.push((w.rows, w.best.at)),
                model::Step::Run(model::Launch::DraftBranch(b)) => return Some(b),
                _ => (),
            }
            None
        });
        let branch = branch.expect("missing draft branch");
        assert_eq!(branch.asks, 12);
        assert_eq!(asks, [(4, branch.ask.at + 4 * 4)]);
        assert_eq!(winners, [(4, plan.answer.at + 4 * 4)]);
    }
    Ok(())
}

fn verify_draws(model: &Nano) -> Result<(), String> {
    let wishes = Wishes {
        chats: Some(2),
        longest: Some(Pos(4096)),
        drafts: Some(Rows(3)),
        ..Default::default()
    };
    let mut fit = model.fit(32 << 30, &wishes)?;
    let draw = Draw::new(0.7, 0.95, 0, 0.0, 7).unwrap();
    let mut prompt = read(2);
    let Order::Read { chunks, .. } = &mut prompt else {
        unreachable!()
    };
    let Chunk::Read(last) = &mut chunks[1] else {
        unreachable!()
    };
    last.last = Some(draw);
    let mut verify = write(2, 4);
    let Order::Write { rounds, .. } = &mut verify else {
        unreachable!()
    };
    rounds[1].draw = draw;
    rounds[1].scores = (0..4)
        .map(|i| desk::Scores {
            penalties: [0., 0., 1.],
            changes: vec![desk::Change {
                word: Word(TEXT[6 + i]),
                bias: 1.,
                count: 0,
                prompt: false,
            }],
            allowed: Some(vec![u64::MAX; 4096]),
            top: Some(3),
        })
        .collect();
    for part in &mut fit.parts {
        let plan = part.plan().clone();
        let mut room = vec![0; plan.letter as usize];
        for order in [&prompt, &verify] {
            let shape = part.letter(order, &mut Letter::new(&mut room));
            let steps = part.steps(&shape);
            plan.audit(&steps)?;
            let names: Vec<_> = steps
                .iter()
                .filter_map(|s| match s {
                    model::Step::Run(l) => Some(l.name()),
                    _ => None,
                })
                .collect();
            let at = |name: &str| names.iter().position(|&n| n == name).unwrap();
            assert!(at("links_scores") < at("draw_pick"));
            assert!(at("draw_pick") < at("draft_branch"));
            if matches!(order, Order::Write { .. }) {
                assert!(at("draw_adjust") < at("draw_mask"));
                assert!(at("draw_mask") < at("links_scores"));
                assert!(at("draw_pick") < at("draw_logprobs"));
                assert!(at("draw_logprobs") < at("draft_branch"));
            }
        }
    }
    Ok(())
}

fn verify_drafts(model: &Nano) -> Result<(), String> {
    let mut wishes = Wishes {
        chats: Some(24),
        longest: Some(Pos(4096)),
        drafts: Some(Rows(4)),
        ..Default::default()
    };
    assert!(model.fit(32 << 30, &wishes).is_err());
    for depth in 1..=3 {
        wishes.drafts = Some(Rows(depth));
        let mut fit = model.fit(32 << 30, &wishes)?;
        assert_eq!(fit.batching.drafts, vec![Rows(depth); 24]);
        for part in &mut fit.parts {
            let plan = part.plan().clone();
            let mut room = vec![0; plan.letter as usize];
            let read_order = read(24);
            let prompt = part.letter(&read_order, &mut Letter::new(&mut room));
            plan.audit(&part.steps(&prompt))?;
            let order = write(24, 8);
            let mut letter = Letter::new(&mut room);
            let shape = part.letter(&order, &mut letter);
            assert_eq!(letter.copies().len(), 24 * 65);
            let steps = part.steps(&shape);
            plan.audit(&steps)?;
            let mut answer = vec![0; plan.answer.bytes as usize - 16];
            let mut proposals = Vec::new();
            let mut draft = false;
            for step in &steps {
                match step {
                    model::Step::Run(model::Launch::DraftPrior(_)) => draft = true,
                    model::Step::Run(model::Launch::HeadWinner(w)) if draft => {
                        let start = (w.best.at - plan.answer.at) as usize;
                        for group in 0..24 {
                            let at = start + group * 4;
                            let word = TEXT[(group + proposals.len()) % TEXT.len()];
                            answer[at..at + 4].copy_from_slice(&word.to_le_bytes());
                        }
                        proposals.push(start);
                    }
                    _ => (),
                }
            }
            assert_eq!(proposals.len(), depth as usize);
            let results = part.said(&order, &answer)?;
            for (g, row) in results.iter().enumerate() {
                let expected = (0..depth as usize)
                    .map(|i| Word(TEXT[(g + i) % TEXT.len()]))
                    .collect::<Vec<_>>();
                assert_eq!(row.drafts.words, expected);
            }
            answer[proposals[0]..proposals[0] + 4].fill(255);
            assert!(part.said(&order, &answer).is_err());
        }
    }
    Ok(())
}
