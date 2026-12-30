// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "registered")]

use desk::{Chunk, Depth, Draw, Order, Pages, Prompt, Round, Save, Start, Tables};
use model::{Family, Letter, Part, Wishes};
use nano::Nano;
use pack::Pack;
use std::path::PathBuf;
use units::{ChatNo, ChunkNo, PAGE, PageNo, PieceNo, Pos, RoundNo, Rows, SlotNo, Word};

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
                    shown: vec![],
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
                beside_prompt: false, copies_on: false,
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
    // Only the extended HPKs carry the 40 whole mixer projections and 32 W1/W2 pairs.
    let whole = refs[0].tensors.iter().any(|t| t.name.starts_with("rows."));
    verify_drafts(&model)?;
    verify_banks(&model)?;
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
                    "attention_nano_read_tp" | "state_nano_read_latent" | "state_nano_read_up" => 5,
                    "attention_nano_read_raw" | "state_nano_read_wide" | "state_nano_read_own" => 3,
                    "state_nano_read_share" => 2,
                    "experts_nano_read_router" | "experts_nano_read_join" => 2,
                    "experts_nano_read" => 6,
                    "experts_nano_read_beside" => 9,
                    _ => 1,
                })
                .sum();
            // More than 64 rows go through the programs for prompts: a state in 4 launches in place of 3, a layer's experts in 6 in place of 2, or both beside each other in 9.
            let calls = |name: &str| steps.iter().filter(|s| matches!(s, model::Step::Run(l) if l.name() == name)).count();
            let both = calls("experts_nano_read_beside");
            let (long, states) = (calls("experts_nano_read"), calls("state_nano_read"));
            let rows = steps.iter().find_map(|s| match s {
                model::Step::Run(doors::Launch::StateTriple(a)) => Some(a.rows),
                _ => None,
            }).unwrap();
            let prompt = usize::from(rows > 64);
            let split = usize::from(rows >= 512);
            let tiles = usize::from(rows % 512 == 0);
            let own = usize::from(whole && matches!(rows, 1024 | 4096));
            assert_eq!(long + both, prompt * 28);
            assert_eq!(launches, 32 * 5 + 8 * 8 + 4 * 3 + 28 * 8 + 28 + 1 + states + 4 * long + 4 * both
                 + prompt * (8*2 + 28 + 72*2) + split * (8 + 8*2) + tiles * (28*2 + 28*4) + own * 40*2);
            assert!([0, 28].contains(&(long + both)) && calls("experts_latent") == 28 - long - both);
            assert!(states + both == 0 || (states + both, long + both) == (32, 28), "{states} states, {long} layers of experts and {both} of both by the programs for prompts");
            for step in &steps {
                match step {
                    model::Step::Run(doors::Launch::StateGdp(a)) => assert!(a.rows <= 64 || a.groups > 1, "one chat's long prompt has a program of its own"),
                    model::Step::Run(doors::Launch::ExpertsLatent(a)) => assert!(a.rows <= 64),
                    _ => (),
                }
            }
            for (name, n) in [
                ("state_gdp", 32 - states - both),
                ("attention_sparse_mqa", 8 - prompt * 8),
                ("attention_nano_read", (prompt - split) * 8),
                ("attention_nano_read_tp", split * 8),
                ("attention_nano_read_raw", split * 8),
                ("experts_choose_ten", 28 - long - both),
                ("experts_nano_read_router", long + both),
                ("experts_nano_read_join", tiles * 28),
                ("links_nano_wide", 72 - prompt * 72),
                ("state_nano_read_wide", (prompt - own) * 72),
                ("state_nano_read_own", own * 72),
                ("state_nano_read_share", own * 40),
                ("links_nano_latent", 28 - tiles * 28),
                ("state_nano_read_latent", (tiles - own) * 28),
                ("state_nano_read_up", own * 28),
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
            assert_eq!(letter.copies().len(), 0, "a round takes nothing back by copying");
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
// asks for FP32 winners, so its rows stand behind the eight that are drawn,
// and these share one draw. The drafter must still see all twelve words,
// and each chat gets its own back.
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
        let mut draws = Vec::new();
        let branch = steps.iter().find_map(|step| {
            match step {
                model::Step::Run(model::Launch::DrawPick(d)) => draws.push(d.rows),
                model::Step::Run(model::Launch::HeadShortlist(h)) => asks.push((h.rows, h.ask.at)),
                model::Step::Run(model::Launch::HeadWinner(w)) => winners.push((w.rows, w.best.at)),
                model::Step::Run(model::Launch::DraftBranch(b)) => return Some(b),
                _ => (),
            }
            None
        });
        let branch = branch.expect("missing draft branch");
        assert_eq!(branch.asks, 12);
        assert_eq!(asks, [(4, branch.ask.at + 8 * 4)]);
        assert_eq!(winners, [(4, plan.answer.at + 8 * 4)]);
        assert_eq!(draws, [8]);
        // The word of row r is the r-th of the text: the first chat has rows 0 to 3, the last 4 to 7, the one between them 8 to 11.
        let mut answer = vec![0; plan.answer.bytes as usize - 16];
        for (row, word) in TEXT[..12].iter().enumerate() {
            answer[row * 4..row * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        let first: Vec<_> = part.said(&order, &answer)?.iter().map(|said| said.words[0]).collect();
        assert_eq!(first, [0, 8, 4].map(|row: usize| Word(TEXT[row])));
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

// Played with labels in place of states, as the doors of the mixers say it: a span begins with what lies in its bank, and leaves what its r-th row makes in the (r + 1)-th behind that, going round
// through nine; of more than eight rows only the last. Whatever was right of a round, the next one has to begin with what came just before its first row. So has a chat that is taken up again, where its
// last round was right or at its prompt's end, which alone is brought back by copying.
fn verify_banks(model: &Nano) -> Result<(), String> {
    const CHATS: usize = 3;
    let wishes = Wishes {
        chats: Some(CHATS as u8),
        longest: Some(Pos(4096)),
        ..Default::default()
    };
    let mut fit = model.fit(32 << 30, &wishes)?;
    let part = &mut fit.parts[0];
    let mut room = vec![0; part.plan().letter as usize];
    let mut banks = [[None; 10]; CHATS];
    let (mut at, mut pages, mut last) = ([Pos(0); CHATS], [0; CHATS], [0; CHATS]);
    let (mut planes, mut again) = (vec![], [0; 3]);
    let mut dice = 1u32;
    let mut throw = |sides: u32| {
        dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (dice >> 16) % sides
    };
    for turn in 0..200 {
        // Now and then a chat reads more: a few rows or many. It goes on where the last round was right, and what it leaves is kept as the prompt's end.
        let reads = turn == 0 || turn % 23 == 0;
        let rows: Vec<_> = (0..CHATS).map(|_| if turn % 46 == 0 { 9 + throw(40) } else { 1 + throw(8) }).collect();
        let common = |c: usize, pages: &mut [u32; CHATS], end: u32| {
            let first = pages[c];
            pages[c] = pages[c].max(end.div_ceil(PAGE));
            Pages { first: Pos(first * PAGE), add: (first..pages[c]).map(|p| PageNo(p * CHATS as u32 + c as u32)).collect(), ..Default::default() }
        };
        let mut starts = [None; CHATS];
        let order = if reads {
            let Order::Read { mut chunks, piece } = read(CHATS as u8) else { unreachable!() };
            for (c, chunk) in chunks.iter_mut().enumerate() {
                let Chunk::Read(p) = chunk else { unreachable!() };
                let how = throw(3) as usize;
                starts[c] = match how {
                    _ if turn == 0 => Some(Start::Empty),
                    0 => None,
                    1 => Some(Start::Slot { at: at[c], from_copy: false }),
                    _ => Some(Start::Slot { at: banks[c][9].expect("a prompt's end"), from_copy: true }),
                };
                again[how] += u32::from(turn > 0);
                if let Some(start) = starts[c] {
                    (at[c], pages[c]) = (start.at(), 0);
                }
                let end = at[c].0 + rows[c];
                p.words = TEXT.map(Word).iter().copied().cycle().take(end as usize).collect();
                (p.from, p.rows, p.start) = (at[c], Rows(rows[c]), starts[c]);
                p.pages.common = common(c, &mut pages, end);
            }
            Order::Read { piece, chunks }
        } else {
            let Order::Write { mut rounds, piece } = write(CHATS as u8, 1) else { unreachable!() };
            for r in &mut rounds {
                let c = usize::from(r.slot.0);
                (r.from, r.rows, r.words) = (at[c], Rows(rows[c]), TEXT[..rows[c] as usize].iter().copied().map(Word).collect());
                r.pages.common = common(c, &mut pages, at[c].0 + rows[c]);
            }
            Order::Write { piece, rounds }
        };
        let mut letter = Letter::new(&mut room);
        let shape = part.letter(&order, &mut letter);
        let seeds = letter.copies().to_vec();
        let parts = letter.parts().to_vec();
        let banked = part.steps(&shape).iter().find_map(|s| match s {
            model::Step::Run(doors::Launch::StateGdp(d)) => Some(d.banked),
            _ => None,
        });
        let banked = banked.expect("mixers");
        if turn == 0 {
            assert_eq!(seeds.len(), 65 * CHATS, "a new chat begins with noughts in its first bank");
            planes = seeds[..65].iter().map(|&(to, _)| to).collect();
        }
        // Nothing is copied from one round to the next: only noughts and a prompt's end, into the first bank.
        let mut copies = seeds.iter();
        for (c, start) in starts.iter().enumerate() {
            let whence = match start {
                Some(Start::Empty) => None,
                Some(Start::Slot { from_copy: true, .. }) => Some(9),
                _ => continue,
            };
            for (plane, (to, from)) in planes.iter().zip(copies.by_ref()) {
                let first = plane.at + 10 * c as u64 * plane.bytes;
                assert_eq!((to.at, to.bytes, from.bytes), (first, plane.bytes, plane.bytes), "chat {c}, turn {turn}");
                assert!(whence.is_none_or(|k| from.at == first + k * plane.bytes), "chat {c}, turn {turn}: the prompt's end");
            }
            banks[c][0] = whence.map_or(Some(Pos(0)), |k| banks[c][k as usize]);
        }
        assert_eq!(copies.next(), None, "turn {turn}: more copies than chats that begin");
        let (spot, from) = parts.iter().find(|(spot, _)| spot.at <= banked.at && banked.end() <= spot.end()).expect("spans in the letter");
        let text = &room[from + (banked.at - spot.at) as usize..][..banked.bytes as usize];
        for span in text.as_chunks::<4>().0.iter().map(|n| i32::from_le_bytes(*n)).collect::<Vec<_>>().chunks(4) {
            let [_, n, slot, word] = span else { unreachable!() };
            let (c, n, begin) = (*slot as usize, *n as u32, (word >> 4) as usize);
            assert_eq!(n, rows[c]);
            assert_eq!(word & 1 == 1, reads, "only a prompt's end is kept");
            assert!(begin < 9, "a span begins in one of the nine");
            assert_eq!(banks[c][begin], Some(at[c]), "chat {c}, turn {turn}: what came just before its first row");
            for r in 0..n {
                let to = if n <= 8 { (begin + r as usize + 1) % 9 } else { (begin + 1) % 9 };
                assert_ne!(to, begin, "a span never writes what it began with");
                banks[c][to] = Some(Pos(at[c].0 + r + 1));
            }
            // All that was read counts; of a round at least one row, and now and then the whole round comes again.
            last[c] = if reads { n } else if throw(9) == 0 { 0 } else { 1 + throw(n) };
            if reads {
                banks[c][9] = Some(Pos(at[c].0 + n));
            }
        }
        for c in 0..CHATS {
            at[c].0 += last[c];
        }
    }
    assert!(again.iter().all(|&n| n > 0), "a chat that reads goes on in each way: {again:?}");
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
            assert_eq!(letter.copies().len(), 0);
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
