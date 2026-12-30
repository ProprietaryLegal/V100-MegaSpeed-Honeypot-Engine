// SPDX-License-Identifier: Apache-2.0
//! The packed weights, page numbers, letters and answers of DFlash-2.
use desk::{Ask, Desk, Draw, Order, Question};
use doors::Launch;
use layers::dice::Route;
use model::{Family, Letter, Part, Step, Wishes};
use muse::{Asks, Muse, Need, Pages, Proposal, Shape};
use pack::Pack;
use units::*;

const PACK: &str = concat!(env!("PACKS"), "/tp1/rank0.hpk");

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn the_pack_decides_and_the_limit_can_only_shorten_the_list() {
    let pack = Pack::open(PACK).unwrap();
    let model = Muse::read(&[pack.head()]).unwrap();
    let wishes = Wishes { chats: Some(16), longest: Some(Pos(4096)), ..Wishes::default() };
    let fit = model.fit(32 << 30, &wishes).unwrap();
    assert_eq!(fit.batching.drafts[0], Rows(7));
    assert!(fit.batching.drafts.iter().enumerate().all(|(i, n)| n.0 > 0 && (n.0 + 1) * (i as u32 + 1) <= 64));
    for n in [0, 1, 2, 4, 7] {
        let smaller = model.fit(32 << 30, &Wishes { drafts: Some(Rows(n)), ..wishes }).unwrap();
        for (i, &width) in smaller.batching.drafts.iter().enumerate() {
            assert_eq!(width, Rows(n.min(fit.batching.drafts[i].0)));
        }
        if n == 0 {
            assert!(smaller.batching.common > fit.batching.common);
            assert_eq!(smaller.parts[0].plan().answer.bytes, 64 * 4 + 64 * 168);
        }
    }
    let mut bare = pack.head().clone();
    bare.drafter = None;
    let plain = Muse::read(&[&bare]).unwrap().fit(32 << 30, &wishes).unwrap();
    // The desk may still supply forced tokens. The pack itself proposes nothing.
    let part = &plain.parts[0];
    for shape in part.recorded().into_iter().chain(part.others()) {
        assert_eq!(shape.drafts(), Proposal::None);
        assert!(part.steps(&shape).iter().all(|s| !matches!(s, Step::Run(d) if d.name().starts_with("draft_"))));
    }
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn the_assistant_uses_raw_embeddings_and_logits() {
    let pack = Pack::open(PACK).unwrap();
    for name in ["input_embedding_scale", "output_multiplier", "final_logit_softcapping"] {
        for nested in [false, true] {
            let mut head = pack.head().clone();
            let config = head.drafter.as_mut().unwrap();
            if nested {
                let json::Value::Object(mut settings) = config.get("dflash_config").unwrap().clone() else { unreachable!() };
                settings.set(name, 20);
                config.set("dflash_config", json::Value::Object(settings));
            } else {
                config.set(name, 20);
            }
            let Err(message) = Muse::read(&[&head]) else { panic!("ignored {name}, nested {nested}") };
            assert!(message.contains(name));
        }
    }
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn a_page_fork_carries_the_five_draft_layers_and_protects_the_prefix() {
    let pack = Pack::open(PACK).unwrap();
    let model = Muse::read(&[pack.head()]).unwrap();
    let mut part = model.share(Pages { common: 2, window: 2 }, Need { longest: Pos(6), chats: 1, pass: 64 }).unwrap();
    let pages = || desk::Pages { first: Pos(0), add: vec![desk::PageNo(1)], read_only: Pos(4), fork: Some((desk::PageNo(0), Rows(4))) };
    let prompt = desk::Prompt {
        pictures: Default::default(),
        shown: vec![],
        scores: None,
        words: [200000, 954, 7963, 323, 11698, 373].map(Word).into(),
        no: ChunkNo(1),
        chat: ChatNo(1),
        slot: SlotNo(0),
        start: Some(desk::Start::Pages { at: Pos(4) }),
        pages: desk::Tables { common: pages(), window: pages() },
        from: Pos(0),
        rows: Rows(6),
        depth: desk::Depth::All,
        last: Some(Draw::Greedy),
        save: None,
    };
    let order = Order::Read { piece: PieceNo(1), chunks: vec![desk::Chunk::Read(prompt)] };
    let mut bytes = vec![0; part.plan().letter as usize];
    let mut letter = Letter::new(&mut bytes);
    let shape = part.letter(&order, &mut letter);
    let (writes, copies) = (letter.parts().to_vec(), letter.copies().to_vec());
    assert_eq!(copies.len(), (52 + 5) * 2);
    let mut saved = 0;
    for step in part.steps(&shape) {
        if let Step::Run(Launch::DraftRemember(d)) = step {
            for array in [d.keys, d.values] {
                let per_row = 8 * 128 * 2;
                assert!(copies.contains(&(array.part(16 * per_row, 4 * per_row), array.part(0, 4 * per_row))));
            }
            let (file, start) = writes.iter().find(|(s, _)| s.at <= d.places.at && d.places.end() <= s.end()).unwrap();
            let offset = start + (d.places.at - file.at) as usize;
            assert_eq!(model::numbers(&bytes[offset..][..24]).collect::<Vec<_>>(), [-1, -1, -1, -1, 20, 21]);
            saved += 1;
        }
    }
    assert_eq!(saved, 5);
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn check_every_recording_on_the_tp1_pack() {
    let pack = Pack::open(PACK).unwrap();
    let model = Muse::read(&[pack.head()]).unwrap();
    let share = |window| model.share(Pages { common: 300, window }, Need { longest: Pos(4096), chats: 1, pass: 4096 }).unwrap();
    let part = share(130);
    let plan = part.plan();
    assert_eq!(share(131).plan().here - plan.here, 16 * (39 * 2 + 5 * 8) * 2 * 128 * 2);
    assert_eq!(plan.answer.bytes, 64 * 4 + 64 * 12 + 64 * 168);
    assert_eq!(part.recorded().len(), 23);
    for shape in part.others() {
        if let Some((key, _)) = part.drawing(&shape) {
            let mut joined = part.steps(&key);
            let at = joined.iter().position(|s| matches!(s, Step::Run(Launch::HeadCapped(_)))).unwrap();
            joined.splice(at + 1..at + 1, part.draw_steps(&shape));
            assert_eq!(joined, part.steps(&shape));
        }
    }
    for shape in part.recorded().into_iter().chain(part.others()) {
        let mut bytes = vec![0u8; plan.letter as usize];
        part.blank(&shape, &mut Letter::new(&mut bytes));
        let all = part.steps(&shape);
        plan.audit(&all).unwrap_or_else(|err| panic!("{shape:?}: {err}"));
        let mut kept = vec![];
        let mut looks = 0;
        let mut timing = vec![];
        let mut layers = 0;
        let mut taps = vec![];
        for step in &all {
            if let Step::Run(d) = step {
                timing.push(d.name());
            }
            match step {
                Step::Run(Launch::NormSandwich(_)) => layers += 1,
                Step::Run(Launch::DraftTap(tap)) => {
                    assert_eq!(tap.tap as usize, taps.len());
                    assert_eq!(tap.rows, shape.rows());
                    taps.push(layers / 2 - 1);
                }
                Step::Run(Launch::DraftRemember(door)) => kept.push(door.keys),
                Step::Run(Launch::DraftLook(door)) => {
                    assert_eq!(door.keys, kept[looks]);
                    looks += 1;
                }
                _ => (),
            }
        }
        assert_eq!(taps, [1, 13, 25, 37, 49]);
        assert_eq!(kept.len(), 5);
        assert_eq!(looks, if shape.drafts().steps() == 0 { 0 } else { 5 });
        if looks != 0 {
            assert_eq!(timing.windows(3).filter(|s| *s == ["draft_turn", "draft_look", "draft_collect"]).count(), 5);
            assert!(timing.ends_with(&["draft_lists", "draft_rank", "draft_project", "draft_edges", "draft_propose"]));
        }
        let mut broken = all;
        // Without the context norm, the projected rows are still in the wrong buffer.
        let rms = broken.iter().position(|s| matches!(s, Step::Run(Launch::NormRms(_)))).unwrap();
        let all_norm_for_test = broken[rms];
        let Step::Run(Launch::NormRms(norm)) = &mut broken[rms] else { unreachable!() };
        norm.input = norm.output;
        assert!(plan.audit(&broken).is_err(), "aliased norm went unnoticed");
        broken.retain(|s| !matches!(s, Step::Run(Launch::DraftTap(_))));
        broken[rms - 5] = all_norm_for_test;
        assert!(plan.audit(&broken).unwrap_err().contains("taps"), "missing taps went unnoticed");
    }
    let mut broken = pack.head().clone();
    broken.drafter.as_mut().unwrap().set("head_dim", 64);
    assert!(Muse::read(&[&broken]).is_err());
    let mut broken = pack.head().clone();
    broken.tensors.retain(|x| x.name != "dflash2.layers.2.attention_conv.base_kernel");
    assert!(Muse::read(&[&broken]).is_err());
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn desk_writes_the_predictions_behind_the_anchor() {
    let pack = Pack::open(PACK).unwrap();
    let model = Muse::read(&[pack.head()]).unwrap();
    let settings = Wishes { longest: Some(Pos(4096)), windows: Some(1), chats: Some(1), ..Wishes::default() };
    assert!(model.fit(16 << 30, &settings).is_err());
    let mut fit = model.fit(32 << 30, &settings).unwrap();
    assert_eq!(fit.batching.drafts, [Rows(7)]);
    let mut share = fit.parts.pop().unwrap();
    assert!(share.plan().here < (32 << 30) - (512 << 20));
    let mut desk = Desk::new(fit.batching, fit.settings);
    // "The capital of France is" from the published tokenizer.
    let question = Question {
        more: None,
        prompt: [200000, 954, 7963, 323, 11698, 373].map(Word).into(),
        most: Rows(24),
        ends: [Word(200001)].into(),
        draw: Draw::Greedy,
    };
    desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let read = desk.next(Time(0)).unwrap();
    let mut room = vec![0u8; share.plan().letter as usize];
    let mut letter = Letter::new(&mut room);
    let shape = share.letter(&read, &mut letter);
    assert_eq!(shape, Shape::Alone { rows: 6, asks: Asks::Last, route: Route::Greedy, drafts: Proposal::Tree { chats: 1, steps: 7 } });
    assert!(letter.parts().iter().all(|(p, _)| p.end() <= share.plan().here));
    let piece = read.piece();
    // A wire-format check with the first two edges of the published CPU replay and five guesses more: count, anchor, seven words, their parents, their chances.
    let wire = |best: &[i32], anchor: i32, words: [i32; 7], parents: [i32; 7], chances: [f32; 7]| -> Vec<u8> {
        let mut answer = vec![-1i32; 64];
        answer[..best.len()].copy_from_slice(best);
        answer.extend([7, anchor].into_iter().chain(words).chain(parents).chain(chances.map(|c| c.to_bits() as i32)));
        answer.iter().flat_map(|i| i.to_le_bytes()).collect()
    };
    let (words, parents) = ([26, 200007, 24, 25, 27, 28, 29], [0, 1, 0, 2, 4, 5, 6]);
    let chances = [0.75, 0.5, 0.5, 0.25, 0.125, 0.0625, 0.0];
    let answer = wire(&[13796], 13796, words, parents, chances);
    assert_eq!(share.answer_bytes(&shape) as usize, answer.len());
    assert!(share.said(&read, &answer[..answer.len() - 1]).is_err());
    // The count, the anchor, a word outside the vocabulary, a parent that comes later, the same word twice behind one parent.
    for (field, value) in [(0, -1), (64, 6), (65, 26), (66, 202048), (73, 1), (74, 2), (68, 26)] {
        let mut wrong = answer.clone();
        wrong[4 * field..][..4].copy_from_slice(&i32::to_le_bytes(value));
        assert!(share.said(&read, &wrong).is_err(), "field {field}");
    }
    // A guess surer than the one before it, and chances that are none.
    for wrong in [[0.75, 0.5, 0.6, 0.25, 0.125, 0.0625, 0.0], [1.5, 0.5, 0.5, 0.25, 0.125, 0.0625, 0.0], [f32::NAN, 0.5, 0.5, 0.25, 0.125, 0.0625, 0.0]] {
        assert!(share.said(&read, &wire(&[13796], 13796, words, parents, wrong)).is_err(), "{wrong:?}");
    }
    let said = share.said(&read, &answer).unwrap();
    assert_eq!(said[0].drafts.chances, chances.map(|c| desk::Chance::of(c).unwrap()));
    desk.done(piece, said);
    let write = desk.next(Time(100_000)).unwrap();
    let Order::Write { rounds, .. } = &write else { panic!("expected a write") };
    // One chat has the round to itself. Up to eight rows cost it nearly the same, so all but the guess without a chance are checked.
    assert_eq!(rounds[0].words, [13796, 26, 200007, 24, 25, 27, 28].map(Word));
    assert_eq!(rounds[0].parents, [0, 1, 0, 2, 4, 5]);
    assert_eq!(
        share.letter(&write, &mut Letter::new(&mut room)),
        Shape::Alone { rows: 7, asks: Asks::All, route: Route::Greedy, drafts: Proposal::Tree { chats: 1, steps: 7 } }
    );
    assert!(share.said(&write, &answer).is_err());
    assert!(share.said(&write, &[]).is_err());
    // Rows 1, 2 and 4 are one branch, with 5 and 6 behind it; row 3 stands beside row 1. Each row's best word is followed down the branch as far as it is right, and
    // the anchor is the word at the last accepted row, even when a later one is valid.
    let mut best = [26, 200007, 25, 1, 8, 28, 7];
    let reply = |best: &[i32], anchor| share.said(&write, &wire(best, anchor, [140680, 328, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 6], chances));
    assert_eq!(reply(&best, 8).unwrap()[0].words, [26, 200007, 25, 8].map(Word));
    best[2] = 200022;
    let full = reply(&best, 200022).unwrap();
    assert_eq!(full[0].words, [26, 200007, 200022].map(Word));
    assert_eq!((full[0].drafts.words[..2].to_vec(), full[0].drafts.parents.is_empty()), ([140680, 328].map(Word).to_vec(), true));
    best[1] = 23;
    assert!(reply(&best, 200022).is_err());
    assert_eq!(reply(&best, 23).unwrap()[0].words, [Word(26), Word(23)]);
}

fn prompt(slot: u8, last: Option<Draw>) -> desk::Chunk {
    let pages = || desk::Pages { add: vec![desk::PageNo(u32::from(slot))], ..Default::default() };
    desk::Chunk::Read(desk::Prompt {
        pictures: Default::default(),
        shown: vec![],
        scores: None,
        words: [200000, 954, 7963, 323, 11698, 373].map(Word).into(),
        no: ChunkNo(1),
        chat: ChatNo(1 + u64::from(slot)),
        slot: SlotNo(slot),
        start: Some(desk::Start::Empty),
        pages: desk::Tables { common: pages(), window: pages() },
        from: Pos(0),
        rows: Rows(6),
        depth: desk::Depth::All,
        last,
        save: None,
    })
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn a_learned_round_follows_the_new_pages_and_sibling_depths() {
    let pack = Pack::open(PACK).unwrap();
    let model = Muse::read(&[pack.head()]).unwrap();
    let need = Need { longest: Pos(256), chats: 16, pass: 256 };
    let mut part = model.share(Pages { common: 16, window: 16 }, need).unwrap();
    let mut room = vec![0; part.plan().letter as usize];
    let mut recorded = None;
    for turn in 0..5u8 {
        let slots = [turn, 15 - turn];
        let draw = Draw::new(1., 0.95, 64, 0., u64::from(turn)).unwrap();
        let mut chunks = vec![];
        let mut rounds = vec![];
        for slot in slots {
            let mut chunk = prompt(slot, Some(draw));
            let desk::Chunk::Read(p) = &mut chunk else { unreachable!() };
            p.pages.window.add[0] = PageNo(u32::from(15 - slot));
            chunks.push(chunk);
            rounds.push(desk::Round {
                words: [13796, 24, 26].map(Word).into(), parents: vec![0, 0],
                no: RoundNo(1), chat: ChatNo(1 + u64::from(slot)), slot: SlotNo(slot),
                from: Pos(6), rows: Rows(3), draw, scores: vec![], pages: Default::default(), beside_prompt: false, copies_on: false,
            });
        }
        let order = Order::Read { piece: PieceNo(1), chunks };
        let read = part.letter(&order, &mut Letter::new(&mut room));
        assert!(!part.comes_again(&read));
        let order = Order::Write { piece: PieceNo(2), rounds };
        let mut letter = Letter::new(&mut room);
        let shape = part.letter(&order, &mut letter);
        assert!(part.comes_again(&shape));
        assert_eq!(&shape, recorded.get_or_insert_with(|| shape.clone()));
        let parts = letter.parts().to_vec();
        let numbers = |spot: doors::Spot, n: usize| {
            let (to, at) = parts.iter().find(|(to, _)| to.at == spot.at).unwrap();
            assert!(to.bytes >= (4 * n) as u64);
            model::numbers(&room[*at..*at + 4 * n]).collect::<Vec<_>>()
        };
        let sheet = &part.memory().sheet;
        assert_eq!(numbers(sheet.whose, 2), slots.map(i32::from));
        let places = |slots: [u8; 2]| slots.into_iter().flat_map(|slot| (6..9).map(move |i| i32::from(slot) * 16 + i)).collect::<Vec<_>>();
        assert_eq!(numbers(sheet.common, 6), places(slots));
        assert_eq!(numbers(sheet.window, 6), places(slots.map(|s| 15 - s)));
        let dice = numbers(sheet.dice, 48);
        for (r, row) in dice.chunks_exact(8).enumerate() {
            assert_eq!(row[4], i32::from(turn));
            assert_eq!(row[6], [7, 8, 8][r % 3]);
        }
    }
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn several_writers_get_a_tree_each_and_each_draw_selects_its_own_branch() {
    let pack = Pack::open(PACK).unwrap();
    let model = Muse::read(&[pack.head()]).unwrap();
    let draw = Draw::new(1., 0.95, 64, 0., 7).unwrap();
    let need = Need { longest: Pos(256), chats: 16, pass: 4096 };
    let mut part = model.share(Pages { common: 16, window: 16 }, need).unwrap();
    let steps = model.fit(32 << 30, &Wishes { chats: Some(16), longest: Some(Pos(256)), ..Wishes::default() }).unwrap().batching.drafts[1].0 as i32;
    let drafts = Proposal::Tree { chats: 2, steps };
    assert!((3..=7).contains(&steps));
    let order = Order::Read { piece: PieceNo(1), chunks: vec![prompt(9, Some(draw)), prompt(14, None), prompt(2, Some(draw))] };
    let mut room = vec![0; part.plan().letter as usize];
    let shape = part.letter(&order, &mut Letter::new(&mut room));
    assert_eq!(shape, Shape::Groups { rows: 18, groups: 3, asks: vec![5, 17], route: Route::Bounded, drafts });
    part.plan().audit(&part.steps(&shape)).unwrap();
    let round = |slot, words: &[i32], parents: &[u8]| desk::Round {
        scores: vec![],
        words: words.iter().map(|n| Word(*n as u32)).collect(),
        parents: parents.into(),
        no: RoundNo(1),
        chat: ChatNo(1 + u64::from(slot)),
        slot: SlotNo(slot),
        from: Pos(6),
        rows: Rows(words.len() as u32),
        draw,
        pages: desk::Tables::default(),
        beside_prompt: false, copies_on: false,
    };
    let order = Order::Write { piece: PieceNo(2), rounds: vec![round(2, &[13796, 24, 26, 200007], &[0, 0, 2]), round(9, &[13796, 26], &[])] };
    let mut letter = Letter::new(&mut room);
    let shape = part.letter(&order, &mut letter);
    assert_eq!(shape.drafts(), drafts);
    let all = part.steps(&shape);
    part.plan().audit(&all).unwrap();
    let draw = all.iter().position(|s| matches!(s, Step::Run(Launch::DrawChoose(_)))).unwrap();
    let Step::Run(Launch::DraftFollow(walk)) = all[draw + 1] else { panic!("no draw to walk") };
    assert_eq!(walk.best, part.memory().best);
    let parts = letter.parts().to_vec();
    let (spot, offset) = parts.iter().find(|(at, _)| at.at <= walk.requests.at && walk.requests.at < at.end()).unwrap();
    let start = offset + (walk.requests.at - spot.at) as usize;
    assert_eq!(model::numbers(&room[start..start + 40]).collect::<Vec<_>>(), [0, 4, 0, 7, 2, 4, 2, 4, 7, 9]);
    let mut moves = vec![];
    for step in all {
        match step {
            Step::Run(Launch::DraftShift(d)) => moves.push((d.layers, d.rows)),
            Step::Run(Launch::DraftPropose(d)) => {
                assert_eq!((d.chats, d.steps, d.tree, d.picks), (2, steps, true, 6));
                // The dice of every draw of the round, of which each chat's first one says where it stands.
                assert_eq!((d.requests, d.extra, d.dice.at), (walk.requests, Some(walk.extra), part.memory().sheet.dice.at));
            }
            Step::Run(Launch::DraftRemember(d)) => assert_eq!((d.path, d.angles), (Some(walk.path), part.memory().sheet.angles)),
            _ => (),
        }
    }
    assert_eq!(moves, [(13, 6), (39, 6)]);
    let size = 2 + 3 * steps as usize;
    assert_eq!(part.answer_bytes(&shape) as usize, 256 + 2 * 4 * size);
    // Each chat's guesses are a chain from the anchor: the three words given, then others.
    let mut reply = vec![-1_i32; 64];
    reply[..6].copy_from_slice(&[26, 24, 589, 200022, 24, 589]);
    for (anchor, words) in [(589, [7963, 323, 11698]), (24, [26, 200007, 200022])] {
        reply.extend([steps, anchor]);
        reply.extend(words.into_iter().chain(1000..).take(steps as usize));
        reply.extend(0..steps);
        reply.extend((1..=steps).map(|i| (1. / i as f32).to_bits() as i32));
    }
    let said = |answer: &[i32]| part.said(&order, &answer.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let results = said(&reply).unwrap();
    assert_eq!(results[0].words, [Word(26), Word(589)]);
    assert_eq!(results[1].words, [Word(24)]);
    assert_eq!(results[0].drafts.words[..3], [7963, 323, 11698].map(Word));
    assert_eq!(results[1].drafts.words[..3], [26, 200007, 200022].map(Word));
    for result in &results {
        assert_eq!(result.drafts.chances, (1..=steps).map(|i| desk::Chance::of(1. / i as f32).unwrap()).collect::<Vec<_>>());
        assert!(result.drafts.parents.is_empty(), "a chain");
    }
    // Of the second chat's answer the count, the other chat's anchor, and a word twice behind one parent.
    let second = 64 + size;
    for (field, value) in [(second, 2), (second + 1, 589), (second + 3, 26)] {
        let mut wrong = reply.clone();
        wrong[field] = value;
        wrong[second + 2 + steps as usize + 1] = 0;
        assert!(said(&wrong).is_err(), "field {field}");
    }
    let mut scored = order.clone();
    let Order::Write { rounds, .. } = &mut scored else { unreachable!() };
    rounds[0].scores = vec![desk::Scores { penalties: [0., 0., 1.], changes: vec![], allowed: None, top: Some(0) }; 4];
    let mut next = Letter::new(&mut room);
    let shape = part.letter(&scored, &mut next);
    assert!(next.copies().is_empty(), "a second move would overwrite the taken branch");
    part.plan().audit(&part.steps(&shape)).unwrap();
    assert_eq!(part.answer_bytes(&shape), 1024 + 4 * 168);
    let mut bytes: Vec<_> = reply.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.resize(1024, 0);
    for (i, word) in reply[..4].iter().enumerate() {
        bytes.extend(word.to_le_bytes());
        bytes.extend((-(i as f32 + 1.)).to_le_bytes());
        for _ in 0..20 {
            bytes.extend((-1_i32).to_le_bytes());
            bytes.extend(f32::NEG_INFINITY.to_le_bytes());
        }
    }
    let results = part.said(&scored, &bytes).unwrap();
    let logs = results[0].logs.as_ref().unwrap();
    assert_eq!(logs.iter().map(|l| l.drawn.value()).collect::<Vec<_>>(), [-1., -3.]);
    assert_eq!(results[0].drafts.words[..3], [7963, 323, 11698].map(Word));
    assert!(results[1].logs.is_none());
    bytes[1024 + 2 * 168] ^= 1;
    assert!(part.said(&scored, &bytes).unwrap_err().contains("wrong word"));
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn prompt_only_rounds_and_the_widest_write_have_valid_storage() {
    let pack = Pack::open(PACK).unwrap();
    let model = Muse::read(&[pack.head()]).unwrap();
    let need = Need { longest: Pos(4096), chats: 64, pass: 4096 };
    let mut part = model.share(Pages { common: 256, window: 256 }, need).unwrap();
    for n in [1, 2, 4, 8, 16, 17, 64] {
        for last in [None, Some(Draw::Greedy)] {
            let order = Order::Read { piece: PieceNo(1), chunks: (0..n).map(|i| prompt(i, last)).collect() };
            let mut room = vec![0; part.plan().letter as usize];
            let shape = part.letter(&order, &mut Letter::new(&mut room));
            let steps = part.steps(&shape);
            part.plan().audit(&steps).unwrap();
            let mut kept = 0;
            let mut proposals = 0;
            for step in steps {
                match step {
                    Step::Run(Launch::DraftRemember(d)) => {
                        assert!(d.path.is_none());
                        assert_eq!(d.rows, 6 * i32::from(n));
                        kept += 1;
                    }
                    Step::Run(Launch::DraftPropose(d)) => {
                        assert_eq!(d.chats, i32::from(n));
                        proposals += 1;
                    }
                    _ => (),
                }
            }
            assert_eq!(kept, 5);
            assert_eq!(proposals, i32::from(last.is_some() && n <= 16));
        }
    }
}

/// The drafter looks back over 2,048 rows. Of 3,000 rows of one chat it needs the last 2,048, and all of the chat behind it. Of a piece with more than 2,048
/// words of its prompt behind it, it needs nothing.
#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn a_long_piece_gives_the_drafter_its_end_only() {
    let pack = Pack::open(PACK).unwrap();
    let model = Muse::read(&[pack.head()]).unwrap();
    let need = Need { longest: Pos(8192), chats: 2, pass: 4096 };
    let part = model.share(Pages { common: 512, window: 512 }, need).unwrap();
    let look = |line, rows, gone| muse::Look { line, rows, length: rows, gone };
    for (chats, skipped) in [
        (vec![look(0, 3000, 952), look(1, 500, 0)], 952),
        (vec![look(0, 2048, 0), look(1, 1000, 0)], 0),
        (vec![look(0, 4096, 2048)], 2048),
        (vec![look(0, 1000, 1000), look(1, 3000, 952)], 1952),
        (vec![look(0, 4096, 4090)], 4096 - 81), // so few rows would be shared out in another way
        (vec![look(0, 4096, 4096)], 4096),
    ] {
        let rows: i32 = chats.iter().map(|chat| chat.rows).sum();
        let whole = skipped == rows;
        let shape = Shape::Pass {
            chats,
            asks: if whole { vec![] } else { vec![rows - 1] },
            route: Route::Greedy,
            drafts: if whole { Proposal::None } else { Proposal::Tree { chats: 1, steps: 7 } },
        };
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();
        let sheet = &part.memory().sheet;
        if whole {
            let drafter = steps.iter().filter(|step| matches!(step, Step::Run(l) if l.name().starts_with("draft_"))).count();
            assert_eq!(drafter, 0, "the drafter has work with rows that it never sees");
            continue;
        }
        let mut kept = 0;
        for step in &steps {
            match step {
                Step::Run(Launch::DraftFeatures(d)) => assert_eq!(d.rows, rows - skipped),
                Step::Run(Launch::DraftRemember(d)) => {
                    kept += 1;
                    assert_eq!((d.rows, d.places.at, d.angles.at), (rows - skipped, sheet.window.at + 4 * skipped as u64, sheet.angles.at + 512 * skipped as u64));
                }
                _ => {}
            }
        }
        assert_eq!(kept, 5);
    }
}
