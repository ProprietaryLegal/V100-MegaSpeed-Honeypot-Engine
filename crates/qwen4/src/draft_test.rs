// SPDX-License-Identifier: Apache-2.0
//! Inspect the same launch list the runner records, with the real draft packs.
use crate::{Batch, End, Qwen4, Shape, round::Drafter};
use model::{Family, Launch, Part, Step, Wishes, numbers};
use pack::Pack;
use std::path::PathBuf;
use units::{Pos, Rows};

fn packs(cards: usize) -> Vec<Pack> {
    let path = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").expect("path to tp1"));
    let folder = path.with_file_name(format!("tp{cards}"));
    (0..cards).map(|i| Pack::open(folder.join(format!("rank{i}.hpk"))).unwrap()).collect()
}

#[test]
fn one_product_builds_the_five_history_pairs() {
    let packs = packs(2);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { pass: Some(Rows(16)), longest: Some(Pos(8192)), chats: Some(4), drafts: Some(Rows(7)), ..Wishes::default() };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    for (part, pack) in fit.parts.iter().zip(&packs) {
        for widths in [&[1][..], &[8], &[1, 8], &[4, 4, 4, 4]] {
            let mut shapes = Vec::new();
            for (slot, &rows) in widths.iter().enumerate() {
                let mut shape = Shape::new(rows, End::Verify);
                shape.slot = slot;
                shapes.push(shape);
            }
            let steps = part.steps(&Batch(shapes));
            part.plan().audit(&steps).unwrap();
            let mut products = steps.iter().filter_map(|step| match step {
                Step::Run(Launch::DraftQwenHistory(p)) => Some(p),
                _ => None,
            });
            let p = products.next().unwrap();
            assert!(products.next().is_none());
            for (i, pair) in [p.layer0, p.layer1, p.layer2, p.layer3, p.layer4].iter().enumerate() {
                let plane = |side| pack.head().weight(&format!("dflash2.layers.{i}.self_attn.{side}_proj.weight")).unwrap();
                let (k, v) = (plane("k"), plane("v"));
                assert_eq!(pair.at, part.plan().weights.at + k.offset as u64);
                assert_eq!(pair.end(), part.plan().weights.at + (v.offset + v.bytes) as u64);
            }
            let keeps = steps
                .iter()
                .filter_map(|step| match step {
                    Step::Run(Launch::DraftDenseKeep(k)) => Some(k),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(keeps.len(), 5 * widths.len());
            let mut at = p.output.at;
            for layer in keeps.chunks_exact(widths.len()) {
                for row in layer {
                    assert_eq!(row.k.at, at);
                    assert_eq!(row.v.at, at + p.rows as u64 * 512);
                    at += row.rows as u64 * 512;
                }
                at += p.rows as u64 * 512;
            }
        }
    }
}

/// Four cards keep a batch's rows in one launch for up to sixteen: each row once and in its order, with its own chat's sheet, and of the first matrix every card has its quarter.
fn keeps(part: &crate::share::Share, batch: &Batch, steps: &[Step]) -> usize {
    let m = &part.memory;
    let draft = m.draft.as_ref().unwrap();
    let mut rows = batch.0.iter().flat_map(|shape| (0..shape.rows()).map(|nth| (shape.slot, nth)));
    let (mut launches, mut at) = (0, draft.taps.at);
    for step in steps {
        let Step::Run(Launch::DraftQwenPast(p)) = step else {
            // None of the launches that this one takes the place of.
            assert!(!matches!(step, Step::Run(Launch::DraftHalfFeatures(_) | Launch::DraftQwenHistory(_) | Launch::DraftDenseKeep(_))));
            continue;
        };
        assert!((1..=16).contains(&p.rows));
        assert_eq!((p.rank as usize, p.taps.at), (m.rank.index(), at));
        at = p.taps.end();
        for (&slot, &nth) in p.which.iter().zip(&p.nth).take(p.rows as usize) {
            assert_eq!(Some((slot as usize, nth as usize)), rows.next(), "a row that the batch has");
            let sheet = &draft.sheets[slot as usize];
            let on = |place: i32| p.sheets.at + slot as u64 * p.stride as u64 + place as u64;
            assert_eq!([p.first, p.angles, p.ring].map(on), [sheet.first, sheet.angles, sheet.ring].map(|s| s.at));
        }
        launches += 1;
    }
    assert!(rows.next().is_none(), "every row of the batch is kept");
    launches
}

#[test]
fn one_launch_keeps_the_rows_of_all_chats_on_four_ranks() {
    let packs = packs(4);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { pass: Some(Rows(16)), longest: Some(Pos(8192)), chats: Some(5), drafts: Some(Rows(7)), ..Wishes::default() };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    for (part, pack) in fit.parts.iter().zip(&packs) {
        let fc = pack.head().weight("dflash2.fc.weight").unwrap();
        for (widths, launches) in [(&[1][..], 1), (&[8], 1), (&[1, 8], 1), (&[4, 4, 4, 4], 1), (&[8, 8, 1], 2), (&[7, 7, 7, 7, 7], 3)] {
            let shape = |(slot, &rows): (usize, &usize)| {
                let mut shape = Shape::new(rows, End::Verify);
                shape.slot = widths.len() - 1 - slot;
                shape
            };
            let batch = Batch(widths.iter().enumerate().map(shape).collect());
            let steps = part.steps(&batch);
            part.plan().audit(&steps).unwrap();
            assert_eq!(keeps(part, &batch, &steps), launches);
            for step in &steps {
                let Step::Run(Launch::DraftQwenPast(p)) = step else { continue };
                let quarter = fc.bytes as u64 / 4;
                assert_eq!((p.matrix.at, p.matrix.bytes), (part.plan().weights.at + fc.offset as u64 + p.rank as u64 * quarter, quarter));
            }
        }
        // The last words of a prompt, if they are so few, go the same way.
        let batch = Batch(vec![Shape::new(5, End::Prompt { last: true, save: false })]);
        assert_eq!(keeps(part, &batch, &part.steps(&batch)), 1);
    }
}

#[test]
fn a_round_that_copies_keeps_its_rows_for_the_drafter_and_guesses_nothing() {
    let packs = packs(4);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { pass: Some(Rows(16)), longest: Some(Pos(8192)), chats: Some(2), drafts: Some(Rows(7)), ..Wishes::default() };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    let second = |mut shape: Shape| { shape.slot = 1; shape };
    for part in &fit.parts {
        let steps = |shapes: &[Shape]| {
            let steps = part.steps(&Batch(shapes.to_vec()));
            part.plan().audit(&steps).unwrap();
            steps
        };
        let text = |steps: &[Step]| steps.iter().map(|s| format!("{s:?}")).collect::<Vec<_>>();
        let guessed = |steps: &[Step]| {
            let blocks = steps.iter().filter_map(|s| match s { Step::Run(Launch::DraftQwenBlock(b)) => Some(b.which[..(b.rows / b.block) as usize].to_vec()), _ => None });
            (blocks.flatten().collect::<Vec<_>>(), steps.iter().filter(|s| matches!(s, Step::Run(Launch::DraftQwenPick(_)))).count())
        };
        let (plain, copying) = (steps(&[Shape::new(8, End::Verify)]), steps(&[Shape::copying()]));
        assert_eq!((guessed(&plain), guessed(&copying)), ((vec![0], 1), (vec![], 0)));
        // Step for step the same up to where the guessing begins: the next words, the rows that were right, the five layers' history of them.
        assert_eq!(text(&copying), text(&plain[..copying.len()]));
        assert_eq!(copying.iter().filter(|s| matches!(s, Step::Run(Launch::DraftQwenPast(_)))).count(), 1);
        // Of two chats in a round only the one that does not copy.
        assert_eq!(guessed(&steps(&[Shape::copying(), second(Shape::new(4, End::Verify))])), (vec![1], 1));
        assert_eq!(guessed(&steps(&[Shape::copying(), second(Shape::copying())])), (vec![], 0));
        // Its answer is the words alone.
        assert_eq!([Shape::copying(), Shape::new(8, End::Verify)].map(|s| part.answer_bytes(&Batch(vec![s]))), [8 * 4, crate::draft::REPLY]);
        assert!(part.recorded().contains(&Batch(vec![Shape::copying()])));
    }
}

#[test]
fn a_pass_far_from_the_end_of_its_prompt_brings_the_drafter_nothing() {
    let packs = packs(4);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { pass: Some(Rows(4096)), longest: Some(Pos(65_536)), chats: Some(2), drafts: Some(Rows(7)), ..Wishes::default() };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    let pass = |slot: usize, rows: usize, drafter: Drafter| {
        let mut shape = Shape::new(rows, End::Prompt { last: false, save: false });
        (shape.slot, shape.drafter) = (slot, drafter);
        shape
    };
    for part in &fit.parts {
        let steps = |shapes: &[Shape]| {
            let steps = part.steps(&Batch(shapes.to_vec()));
            part.plan().audit(&steps).unwrap();
            steps
        };
        let taps = |s: &&Step| matches!(s, Step::Run(Launch::DraftSizedTap(_)));
        let text = |steps: &[Step]| steps.iter().filter(|s| !taps(s)).map(|s| format!("{s:?}")).collect::<Vec<_>>();
        let (near, far) = (steps(&[pass(0, 4096, Drafter::Guesses)]), steps(&[pass(0, 4096, Drafter::Rests)]));
        // The model's own work is the same step for step. What the drafter takes stands between and behind it.
        assert_eq!([&near, &far].map(|s| s.iter().filter(taps).count()), [5, 0]);
        assert_eq!(text(&far), text(&near)[..text(&far).len()]);
        let kept = |steps: &[Step]| steps.iter().filter(|s| matches!(s, Step::Run(Launch::DraftDenseKeep(_)))).count();
        assert_eq!((kept(&near), kept(&far)), (5, 0));
        assert!(text(&far).iter().all(|s| !s.contains("Draft")), "a launch of the drafter in a pass that it does not want");
        // Two prompts in a pass, and only one of them ends soon.
        assert_eq!(kept(&steps(&[pass(0, 2048, Drafter::Rests), pass(1, 2048, Drafter::Guesses)])), 5);
    }
}

#[test]
fn twelve_masks_and_four_replies_in_one_launch() {
    let packs = packs(4);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { pass: Some(Rows(16)), longest: Some(Pos(8192)), chats: Some(4), drafts: Some(Rows(3)), ..Wishes::default() };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    let batch = Batch(
        (0..4)
            .map(|slot| {
                let mut shape = Shape::new(4, End::Verify);
                shape.slot = slot;
                shape
            })
            .collect(),
    );
    for part in &fit.parts {
        let steps = part.steps(&batch);
        part.plan().audit(&steps).unwrap();
        let mut heads = steps.iter().filter_map(|s| match s {
            Step::Run(Launch::DraftQwenPick(h)) => Some(h),
            _ => None,
        });
        let head = heads.next().unwrap();
        assert!(heads.next().is_none());
        assert_eq!(head.matrix, part.memory.head);
        assert_eq!((head.steps * head.chats, head.rank as usize), (12, part.memory.rank.index()));
        assert_eq!(head.codes.bytes, 62080 * 1024);
        assert_eq!(head.scales.bytes, 62080 * 4);
        assert_eq!(head.signs.bytes, 62080 * 128);
        assert_eq!(head.means.bytes, 62080 * 4);
        assert_eq!((head.steps, head.chats), (3, 4));
        assert_eq!(head.input.at, part.memory.work.hidden.at);
        assert_eq!(head.input.bytes, 16 * 4096);
        assert_eq!(head.projection.bytes, 64 * 4096);
        assert_eq!([head.before.bytes, head.after.bytes], [62080 * 512; 2]);
        assert!(!steps.iter().any(|s| matches!(s, Step::Run(Launch::DraftQwenHead(_)))));
        assert!(!steps.iter().any(|s| matches!(s, Step::Run(Launch::MultiplyHalfRows(p)) if p.matrix == head.matrix)));
        assert!(matches!(steps.last(), Some(Step::Run(Launch::DraftQwenPick(_)))));
        assert!(!steps.iter().any(|s| matches!(
            s, Step::Run(Launch::DraftQwenScreen(_) | Launch::LinksQwenRank(_) | Launch::LinksPropose(_))
        )));
        assert_eq!(five_layers(part, &batch, 4, &steps), 1);
    }
}

/// Four cards go through the five layers in one launch for up to sixteen rows: every chat of the batch once and in its order, its own sheet and answer, its rows where the head takes them.
fn five_layers(part: &crate::share::Share, batch: &Batch, block: i32, steps: &[Step]) -> usize {
    let m = &part.memory;
    let draft = m.draft.as_ref().unwrap();
    let mut shapes = batch.0.iter();
    let mut launches = 0;
    for step in steps {
        let Step::Run(Launch::DraftQwenBlock(b)) = step else {
            // None of the launches that take the layers step by step.
            assert!(!matches!(
                step,
                Step::Run(
                    Launch::DraftDenseSeed(_)
                        | Launch::DraftSizedFilter(_)
                        | Launch::DraftProduct(_)
                        | Launch::DraftQwenJoin(_)
                        | Launch::DraftQwenRings(_)
                        | Launch::DraftCausal(_)
                        | Launch::LinksQwenProject(_)
                )
            ));
            continue;
        };
        assert_eq!((b.rank as usize, b.block), (m.rank.index(), block));
        assert_eq!(b.output.at, m.work.hidden.at + launches as u64 * (16 / block * block) as u64 * 4096);
        let chats = (b.rows / block) as usize;
        assert!(b.rows % block == 0 && b.rows <= 16);
        for (&slot, &guessed) in b.which.iter().zip(&b.guessed).take(chats) {
            let shape = shapes.next().expect("a chat that the batch has");
            assert_eq!((slot as usize, guessed), (shape.slot, i32::from(shape.rows() > 1)));
            let sheet = &draft.sheets[shape.slot];
            let on = |place: i32| b.sheets.at + slot as u64 * b.stride as u64 + place as u64;
            assert_eq!(
                [b.root, b.extra, b.anchor, b.turns, b.ring].map(on),
                [sheet.root, sheet.extra, sheet.anchor, sheet.turns, sheet.ring].map(|s| s.at)
            );
            assert_eq!(b.answers.at + slot as u64 * b.answered as u64, m.reply(shape.slot).at);
        }
        launches += 1;
    }
    assert!(shapes.next().is_none(), "every chat of the batch has its rows");
    launches
}

/// Of two matrices a layer a card gets the columns that belong to its own heads and gated columns, for all rows; the pack gives it some rows with all columns.
#[test]
fn output_and_down_lie_by_columns_on_four_ranks() {
    use std::os::unix::fs::FileExt;
    let packs = packs(4);
    let folder = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").unwrap()).with_file_name("tp4");
    let files: Vec<_> = (0..4).map(|rank| std::fs::File::open(folder.join(format!("rank{rank}.hpk"))).unwrap()).collect();
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { longest: Some(Pos(8192)), pass: Some(Rows(16)), drafts: Some(Rows(7)), ..Wishes::default() };
    let mut fit = family.fit(32 << 30, &wishes).unwrap();
    for (rank, part) in fit.parts.iter_mut().enumerate() {
        super::bind(&mut part.memory, &folder).unwrap();
        let weights = part.memory.plan.weights.at;
        for (name, wide) in [("layers.0.self_attn.o_proj", 2048), ("layers.3.self_attn.o_proj", 2048), ("layers.2.mlp.down_proj", 6144), ("layers.4.mlp.down_proj", 6144)] {
            let name = format!("dflash2.{name}.weight");
            let place = weights + packs[rank].head().weight(&name).unwrap().offset as u64;
            let (_, turned) = part.memory.plan.fixed.iter().find(|(at, _)| at.at == place).unwrap();
            let own = wide / 4;
            assert_eq!(turned.len(), 2048 * own * 2);
            for row in [0, 1, 511, 512, 1300, 2047] {
                let of = packs[row / 512].head().weight(&name).unwrap();
                let at = (packs[row / 512].data_offset() + of.offset + (row % 512 * wide + rank * own) * 2) as u64;
                let mut want = vec![0; own * 2];
                files[row / 512].read_exact_at(&mut want, at).unwrap();
                assert!(want.iter().any(|&byte| byte != 0));
                assert_eq!(turned[row * own * 2..][..own * 2], want, "card {rank}, {name}, row {row}");
            }
        }
    }
}

/// With the longest chats that a card takes, what the driver and the graphs need is still free: so what is set aside for the drafter is enough.
#[test]
fn a_full_card_holds_the_drafter_for_any_number_of_chats() {
    let packs = packs(4);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let room = 16144 << 20;
    for chats in 1..=8 {
        for guesses in [1, 7] {
            let wishes = Wishes { pass: Some(Rows(256)), chats: Some(chats), drafts: Some(Rows(guesses)), ..Wishes::default() };
            let fit = family.fit(room, &wishes).unwrap();
            let free = fit.parts.iter().map(|part| room - part.plan().here).min().unwrap();
            println!("{chats} chats, {guesses} guesses: the longest has {} words, {:.1} MiB stay free", fit.settings.longest.0, free as f64 / 1048576.);
            assert!(free >= 384 << 20, "{chats} chats and {guesses} guesses leave {free} bytes");
        }
    }
}

#[test]
fn writers_share_the_five_layers_but_keep_their_own_history_and_draw() {
    for cards in [1, 2, 4] {
        let packs = packs(cards);
        let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
        for guesses in 1..=7 {
            let wishes = Wishes {
                pass: Some(Rows(8)),
                longest: Some(Pos(8192)),
                chats: Some(8),
                drafts: Some(Rows(guesses)),
                ..Wishes::default()
            };
            let fit = family.fit(32 << 30, &wishes).unwrap();
            for part in &fit.parts {
                for count in [2, 3, 4, 5, 8] {
                    let batch = Batch(
                        (0..count)
                            .map(|i| {
                                let mut shape = Shape::new([8, 1, 2, 4, 7, 5, 3, 6][i], End::Verify);
                                shape.slot = [6, 0, 4, 2, 7, 3, 1, 5][i];
                                if i % 2 == 0 {
                                    shape.route = layers::dice::Route::Full;
                                }
                                shape
                            })
                            .collect(),
                    );
                    let steps = part.steps(&batch);
                    part.plan().audit(&steps).unwrap();
                    let rings = steps
                        .iter()
                        .filter(|step| matches!(step, Step::Run(Launch::DraftCausal(_) | Launch::DraftQwenRings(_))))
                        .count();
                    let block = guesses as i32 + 1;
                    let together = cards == 4;
                    if together {
                        assert_eq!(five_layers(part, &batch, block, &steps), count.div_ceil(16 / block as usize));
                    }
                    assert_eq!(rings, if together { 0 } else { 5 * count.div_ceil(4) });
                    let mut filters = 0;
                    let mut products = 0;
                    let mut attentions = 0;
                    let mut heads = Vec::new();
                    let mut features = Vec::new();
                    let mut ranks = 0;
                    let mut qkv = 0;
                    let mut direct = 0usize;
                    let rows = block * count as i32;
                    let check_order = |pieces, entries: i32, word| {
                        assert_eq!(pieces, rows * 10);
                        let (_, ids) = part.plan().fixed.iter().find(|(s, _)| *s == word).unwrap();
                        let local = 8 / cards as i32;
                        for (i, id) in numbers(ids).enumerate() {
                            let i = i as i32;
                            let rank = id / entries;
                            let row = (id % entries) / (local + 2);
                            let stripe = id % (local + 2);
                            if i < rows * 8 {
                                assert_eq!(row, i / 8);
                                assert!(stripe >= 2);
                                assert_eq!(rank * local + stripe - 2, i % 8);
                            } else {
                                assert_eq!((row, stripe), (i % rows, i / rows - 8));
                            }
                        }
                    };
                    let mut joins = 0;
                    let mut joined = 0;
                    let mut tail = false;
                    let mut narrow = 0;
                    let mut slots = Vec::new();
                    let mut answers = Vec::new();
                    let m = &part.memory;
                    let draft = m.draft.as_ref().unwrap();
                    for step in &steps {
                        let Step::Run(op) = step else { continue };
                        match op {
                            Launch::DraftDenseSeed(_) | Launch::DraftQwenBlock(_) => tail = true,
                            Launch::MultiplyHalfRows(h)
                                if tail && cards == 4 && count == 4 && block == 4 && h.width == 2048 && h.columns <= 1024 =>
                            {
                                assert!((1..=8).contains(&h.rows));
                                narrow += 1;
                            }
                            Launch::MultiplyHalfRows(h) if tail && h.matrix == m.head => {
                                assert_ne!(cards, 4);
                                heads.push(h.rows);
                            }
                            Launch::DraftQwenPick(h) => {
                                assert!(tail && together);
                                assert_eq!(h.rank as usize, m.rank.index());
                                assert_eq!((h.steps, h.matrix), (block - 1, m.head));
                                let first = slots.len();
                                let n = (count - first).min(16 / guesses as usize);
                                assert_eq!(h.chats as usize, n);
                                assert_eq!(h.input.at, m.work.hidden.at + first as u64 * block as u64 * 4096);
                                assert_eq!(h.input.bytes, n as u64 * block as u64 * 4096);
                                let name = "dflash2.candidate_selector.hidden_projection.weight";
                                let plane = packs[m.rank.index()].head().weight(name).unwrap();
                                let projection = part.plan().weights.part(plane.offset as u64, plane.bytes as u64);
                                assert_eq!(h.projection, projection.part(h.rank as u64 * 64 * 4096, 64 * 4096));
                                for i in 0..n {
                                    let shape = batch.0[first + i];
                                    let slot = h.which[i] as usize;
                                    assert_eq!((slot, h.guessed[i]), (shape.slot, i32::from(shape.rows() > 1)));
                                    let sheet = &draft.sheets[slot];
                                    let base = h.sheets.at + h.stride as u64 * slot as u64;
                                    assert_eq!((base + h.anchor as u64, base + h.extra as u64), (sheet.anchor.at, sheet.extra.at));
                                    assert_eq!(h.letters.at + h.pitch as u64 * slot as u64 + h.dice as u64, m.sheets[slot].dice.at);
                                    assert_eq!(h.answers.at + h.answered as u64 * slot as u64, m.reply(slot).at);
                                    slots.push(slot);
                                }
                                heads.push(h.steps * h.chats);
                            }
                            Launch::DraftQwenHead(h) => {
                                assert_ne!(cards, 4);
                                assert_eq!(h.matrix, m.head);
                                assert!((9..=16).contains(&h.rows));
                                heads.push(h.rows);
                            }
                            Launch::DraftHalfFeatures(f) => features.push(f.rows),
                            Launch::LinksQwenRank(r) => {
                                assert_eq!(r.rows, count as i32 * guesses as i32);
                                ranks += 1;
                            }
                            Launch::DraftDenseJoin(_) => panic!("separate residual update"),
                            Launch::DraftQwenJoin(j) => {
                                assert_eq!(j.block, block);
                                assert!((2..=32).contains(&j.rows));
                                assert_eq!(j.rows % block, 0);
                                let first = joined % rows;
                                let mlp = (joined / rows) % 2 == 1;
                                assert_eq!(j.restore.is_some(), mlp);
                                let w = &m.work;
                                let (src, dst) = if mlp { (w.result, w.hidden) } else { (w.hidden, w.result) };
                                let part = |s: model::Spot| s.part(first as u64 * 4096, j.rows as u64 * 4096);
                                assert_eq!((j.input, j.output), (part(src), part(dst)));
                                assert!(first + j.rows <= rows);
                                joined += j.rows;
                                joins += 1;
                            }
                            Launch::LinksTable(t) if t.width == 256 && t.output == m.work.wide => {
                                check_order(t.rows, t.entries, t.word);
                                qkv += 1;
                            }
                            Launch::LinksQwenProject(t) => {
                                let n = cards as i32;
                                assert_eq!((t.cards, t.rows), (n, rows));
                                let expected = [
                                    (2048, 512 + 2048 / n, 256, rows * 10),
                                    (2048, 2048 / n, 2048 / n, rows * n),
                                    (2048, 12288 / n, 6144 / n, 2 * rows * n),
                                    (6144, 2048 / n, 2048 / n, rows * n),
                                ];
                                assert_eq!((t.width, t.columns, t.stripe, t.pieces), expected[direct % 4]);
                                if direct % 4 == 0 {
                                    assert_eq!(t.output, m.work.wide);
                                    check_order(t.pieces, rows * t.columns / t.stripe, t.order);
                                    qkv += 1;
                                }
                                direct += 1;
                            }
                            Launch::DraftSizedFilter(f) => {
                                assert_eq!(f.side, 0, "the second filter belongs to the residual update");
                                assert_eq!((f.chats, f.block), (count as i32, block));
                                filters += 1;
                            }
                            Launch::DraftProduct(p) => {
                                assert_eq!(p.rows, count as i32 * block);
                                products += 1;
                            }
                            Launch::DraftQwenRings(a) => {
                                assert_eq!(a.chats as usize, (count - attentions % count).min(4));
                                assert_eq!(a.rows, block);
                                let inputs = [
                                    (Some(a.first0), a.extra0, Some(a.angles0), Some(a.ring0)),
                                    (Some(a.first1), a.extra1, Some(a.angles1), Some(a.ring1)),
                                    (a.first2, a.extra2, a.angles2, a.ring2),
                                    (a.first3, a.extra3, a.angles3, a.ring3),
                                ];
                                for (index, input) in inputs.into_iter().enumerate() {
                                    if index >= a.chats as usize {
                                        assert_eq!(input, (None, None, None, None));
                                        continue;
                                    }
                                    let shape = batch.0[attentions % count];
                                    let s = &draft.sheets[shape.slot];
                                    let layer = super::RING / 5;
                                    let ring = s.ring.part((attentions / count) as u64 * layer, layer);
                                    assert_eq!(
                                        input,
                                        (Some(s.root), (shape.rows() > 1).then_some(s.extra), Some(s.turns), Some(ring))
                                    );
                                    attentions += 1;
                                }
                            }
                            Launch::DraftCausal(a) => {
                                let shape = batch.0[attentions % count];
                                let sheet = &draft.sheets[shape.slot];
                                assert_eq!(a.rows, block);
                                assert_eq!(a.first, sheet.root);
                                assert_eq!(a.extra.is_some(), shape.rows() > 1);
                                assert_eq!(a.keys.at, sheet.ring.at + (attentions / count) as u64 * super::RING / 5);
                                attentions += 1;
                            }
                            Launch::DraftPropose(p) => answers.push((p.requests, p.dice, p.picks, p.answer)),
                            Launch::LinksPropose(p) => answers.push((p.requests, p.dice, p.picks, p.answer)),
                            _ => (),
                        }
                    }
                    assert_eq!((filters, products, attentions), if together { (0, 0, 0) } else { (10, 5, 5 * count) });
                    if together {
                        let masks = |chunk: &[Shape]| chunk.len() as i32 * guesses as i32;
                        assert_eq!(heads, batch.0.chunks(16 / guesses as usize).map(masks).collect::<Vec<_>>());
                        assert_eq!(slots, batch.0.iter().map(|shape| shape.slot).collect::<Vec<_>>());
                    } else {
                        assert_eq!(heads, [count as i32 * guesses as i32]);
                    }
                    assert_eq!(joined, if together { 0 } else { 10 * rows });
                    assert_eq!(joins, if together { 0 } else { 10 * count.div_ceil(32 / block as usize) });
                    assert_eq!(direct, if cards == 2 && rows <= 16 { 4 * 5 } else { 0 });
                    if together && count == 4 && block == 4 {
                        assert_eq!(narrow, 0, "projection is in the draft head");
                    }
                    if cards > 1 {
                        if together {
                            assert_eq!(keeps(part, &batch, &steps), batch.rows().div_ceil(16));
                        } else {
                            assert_eq!(features, [batch.rows() as i32]);
                        }
                        assert_eq!(ranks, usize::from(!together));
                        assert_eq!(qkv, if together { 0 } else { 5 });
                    }
                    assert_eq!(answers.len(), if together { 0 } else { count });
                    for (shape, (requests, dice, picks, answer)) in batch.0.iter().zip(answers) {
                        assert_eq!(requests, draft.sheets[shape.slot].request);
                        assert_eq!(dice, m.sheets[shape.slot].dice);
                        assert_eq!(picks, shape.rows() as i32);
                        assert_eq!(answer.at, m.reply(shape.slot).at + super::OFFSET);
                    }
                }
            }
        }
    }
}

#[test]
fn gate_and_up_cross_two_cards_once_per_layer() {
    {
        let cards = 2;
        let packs = packs(cards);
        let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
        for guesses in [1, 3, 7] {
            let wishes = Wishes { pass: Some(Rows(8)), longest: Some(Pos(8192)), drafts: Some(Rows(guesses)), ..Wishes::default() };
            let fit = family.fit(32 << 30, &wishes).unwrap();
            let rows = guesses as i32 + 1;
            for (part, pack) in fit.parts.iter().zip(&packs) {
                let steps = part.steps(&Batch(vec![Shape::new(8, End::Verify)]));
                part.plan().audit(&steps).unwrap();
                let mut layers = 0;
                for pair in steps.windows(2) {
                    let [Step::Run(Launch::LinksQwenProject(t)), Step::Run(Launch::DraftProduct(p))] = pair else {
                        continue;
                    };
                    let plane = |which| pack.head().weight(&format!("dflash2.layers.{layers}.mlp.{which}_proj.weight")).unwrap();
                    let (gate, up) = (plane("gate"), plane("up"));
                    assert_eq!(t.matrix.at, part.plan().weights.at + gate.offset as u64);
                    assert_eq!(t.matrix.end(), part.plan().weights.at + (up.offset + up.bytes) as u64);
                    assert_eq!((t.rows, t.columns, t.width), (rows, 12288 / cards as i32, 2048));
                    assert!(t.local.bytes >= (rows * t.columns * 2) as u64);
                    assert_eq!(
                        (t.rows * t.columns / t.stripe, t.stripe, t.pieces),
                        (2 * rows, 6144 / cards as i32, 2 * rows * cards as i32)
                    );
                    assert_eq!(p.gate.at, t.output.at);
                    assert_eq!(p.up.at, p.gate.at + rows as u64 * 6144 * 2);
                    let (_, order) = part.plan().fixed.iter().find(|(spot, _)| *spot == t.order).unwrap();
                    // The checkpoint has [rank, row, gate/up]. Product reads [gate/up, row, rank].
                    for (i, id) in numbers(order).enumerate() {
                        let i = i as i32;
                        let rank = i % t.cards;
                        let row = (i / t.cards) % rows;
                        let side = i / (rows * t.cards);
                        assert_eq!(id, (rank * rows + row) * 2 + side);
                    }
                    layers += 1;
                }
                assert_eq!(layers, 5);
            }
        }
    }
}

// Word numbers, bit positions and the signed nibble value come from the
// layout, independent of the loader's loops through strips and steps.
#[test]
fn code_layout_on_the_real_quarters() {
    use std::os::unix::fs::FileExt;
    let root = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").unwrap()).with_file_name("tp4");
    let output = std::env::var_os("QWEN4_SCREEN_OUT").map(PathBuf::from);
    let packs = packs(4);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { longest: Some(Pos(8192)), pass: Some(Rows(16)), chats: Some(4), drafts: Some(Rows(3)), ..Wishes::default() };
    let mut fit = family.fit(32 << 30, &wishes).unwrap();
    for (rank, part) in fit.parts.iter_mut().enumerate() {
        let m = &mut part.memory;
        super::bind(m, &root).unwrap();
        let screen = m.draft.as_ref().unwrap().program.pick().unwrap();
        let (_, transfer) = m.plan.fixed.iter().find(|(place, _)| place.at == screen.codes.at).unwrap();
        let (codes, tail) = transfer.split_at(62080 * 1024);
        let (scales, tail) = tail.split_at(62080 * 4);
        let (signs, means) = tail.split_at(62080 * 128);
        assert_eq!(means.len(), 62080 * 4);
        assert_eq!(scales.len(), 62080 * 4);
        let file = std::fs::File::open(root.join(format!("rank{rank}.hpk"))).unwrap();
        let pack = &packs[rank];
        let head = pack.data_offset() + pack.head().weight("lm_head.weight").unwrap().offset;
        for id in [0, 1, 79, 80, 159, 160, 2048, 61836, 62079] {
            let mut bytes = [0; 4096];
            file.read_exact_at(&mut bytes, (head + 4096 * id) as u64).unwrap();
            let place = id % 80 * 776 + id / 80;
            let step = f32::from_le_bytes(scales[place * 4..][..4].try_into().unwrap());
            assert!(step.is_finite() && step > 0.);
            let mean = f32::from_le_bytes(means[place * 4..][..4].try_into().unwrap());
            let mut row = [0_f64; 2048];
            for (j, &pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let bits = u16::from_le_bytes(pair);
                let exponent = (bits >> 10) & 31;
                let fraction = f32::from(bits & 1023) + if exponent == 0 { 0. } else { 1024. };
                let value = fraction * 2_f32.powi(i32::from(exponent.max(1)) - 25) * if bits >= 32768 { -1. } else { 1. };
                row[j] = f64::from(value);
                if j < 1024 {
                    let strip = place / 8 * 1024 + (j % 256 / 32) * 128 + (j / 256) * 32 + place % 8 * 4;
                    let bit = (j % 2) * 16 + j % 32 / 2;
                    assert_eq!(signs[strip + bit / 8] >> (bit % 8) & 1, u8::from(value < 0.));
                }
            }
            // Fit directly in double precision, independently of the packed representation.
            let size = row.iter().map(|x| x.abs()).sum::<f64>() / 2048.;
            assert!((f64::from(mean) - size).abs() <= size * 2e-7);
            let mut scale = (row.iter().map(|x| x * x).sum::<f64>() / 2048.).sqrt().max(1e-10) * 0.35;
            let mut q = [0.; 2048];
            for _ in 0..3 {
                q = row.map(|w| (w / scale).round_ties_even().clamp(-7., 7.));
                let norm = q.iter().map(|x| x * x).sum::<f64>();
                scale = (row.iter().zip(q).map(|(w, k)| w * k).sum::<f64>() / norm.max(1.)).max(1e-10);
            }
            assert!((f64::from(step) - scale).abs() <= scale * 2e-7);
            for (j, &expected) in q.iter().enumerate() {
                let byte = codes[place * 1024 + j / 8 * 4 + j % 4];
                let code = i32::from((byte >> (j % 8 / 4 * 4)) & 15) - 8;
                assert_eq!(code, expected as i32, "card {rank} word {id} input {j}");
            }
        }
        if let Some(dir) = &output {
            std::fs::write(dir.join(format!("r{rank}.codes")), codes).unwrap();
            std::fs::write(dir.join(format!("r{rank}.scales")), scales).unwrap();
            std::fs::write(dir.join(format!("r{rank}.signs")), signs).unwrap();
            std::fs::write(dir.join(format!("r{rank}.means")), means).unwrap();
        }
    }
}
