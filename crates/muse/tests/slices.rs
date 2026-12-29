// SPDX-License-Identifier: Apache-2.0
//! Real pack headers. Score rows keep global word IDs across the cuts.
use desk::{Ask, Chance, Desk, Drafts, Draw, Order, Question, Said, Scores};
use doors::Launch;
use model::{Family, Letter, Part, Step, Wishes};
use muse::Muse;
use pack::Pack;
use units::*;

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
fn every_word_has_one_owner_and_all_ranks_check_the_same_tree() {
    for cards in [2, 4] {
        let packs: Vec<_> =
            (0..cards).map(|rank| Pack::open(format!("{}/tp{cards}/rank{rank}.hpk", env!("PACKS"))).unwrap()).collect();
        let mut heads: Vec<_> = packs.iter().map(Pack::head).collect();
        let model = Muse::read(&heads).unwrap();
        heads.swap(0, 1);
        assert!(Muse::read(&heads).is_err(), "swapped ranks");
        let wishes = Wishes { chats: Some(2), longest: Some(Pos(4096)), pass: Some(Rows(513)), ..Default::default() };
        let mut fit = model.fit(32 << 30, &wishes).unwrap();
        assert_eq!(fit.parts.len(), cards);
        let (_, pools) = fit.store(1 << 30).unwrap();
        let mut desk = Desk::new(fit.batching, fit.settings);
        for (start, draw) in [(100, Draw::Greedy), (500, Draw::new(1., 0.95, 64, 0., 7).unwrap())] {
            let question = Question { prompt: (start..start + 6).map(Word).collect(), most: Rows(16), draw, ends: [].into(), more: None };
            desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        }
        let read = desk.next(Time(0)).unwrap();
        let drafts = Drafts { words: [50559, 50560, 101120].map(Word).to_vec(), parents: vec![0, 0, 2], chances: vec![Chance::SURE; 3] };
        desk.done(read.piece(), vec![Said { words: vec![Word(202047)], logs: None, drafts }; 2]);
        let mut write = desk.next(Time(0)).unwrap();
        let Order::Write { rounds, .. } = &mut write else { panic!("no tree") };
        assert_eq!(rounds.len(), 2);
        let r = &mut rounds[1];
        assert_eq!(r.words.len(), 4);
        let change = desk::Change { word: Word(202047), bias: 3., prompt: false, count: 1 };
        r.scores = vec![Scores { penalties: [1., 0.25, 2.], changes: vec![change], allowed: Some(vec![u64::MAX; 3157]), top: Some(2) }; 4];
        let mut previous = None;
        let mut words = 0;
        for (rank, part) in fit.parts.iter_mut().enumerate() {
            let mut bytes = vec![0; part.plan().letter as usize];
            part.letter(&read, &mut Letter::new(&mut bytes));
            let mut letter = Letter::new(&mut bytes);
            let shape = part.letter(&write, &mut letter);
            let fields = letter.parts().to_vec();
            let steps = part.steps(&shape);
            part.plan().audit(&steps).unwrap();
            let mut order = vec![];
            let mut cuts = vec![];
            let mut planes = vec![];
            for step in steps {
                let Step::Run(d) = step else { continue };
                order.push(d.name());
                match d {
                    Launch::NormFirst(n) => assert_eq!(n.words, 202240),
                    Launch::HeadCapped(h) => {
                        assert_eq!(h.columns as usize * cards, 202240);
                        assert_eq!(h.words, h.columns - if rank + 1 == cards { 192 } else { 0 });
                        words += h.words;
                    }
                    Launch::DrawAdjust(d) => cuts.push(d.first),
                    Launch::DrawMask(d) => cuts.push(d.first),
                    Launch::DrawTiles(d) => cuts.push(d.first),
                    Launch::DrawChoose(d) => assert_eq!((d.parts as usize, d.drawn), (cards, part.memory().best)),
                    Launch::DrawLogprobs(d) => assert_eq!((d.parts as usize, d.count, d.drawn), (cards, 4, part.memory().best)),
                    Launch::DraftFollow(d) => assert_eq!((d.chats, d.rows, d.best), (2, 8, part.memory().best)),
                    // All five layers in one program: their planes lie behind each other.
                    _ if d.name() == "links_keep" => {
                        for (_, field, at) in d.touches() {
                            if matches!(field, "keys" | "values") {
                                planes.extend((0..5).map(|layer| at.part(layer * at.bytes / 5, at.bytes / 5)));
                            }
                        }
                    }
                    _ => (),
                }
            }
            assert_eq!(cuts, [rank as i32 * (202240 / cards as i32); 3]);
            assert_eq!(planes.len(), 10);
            for plane in planes {
                assert!(pools[rank].window.planes.contains(&plane));
                assert_eq!(plane.bytes, u64::from(pools[rank].window.pages) * 16 * 2048 / cards as u64);
            }
            let pos = |name| order.iter().position(|&s| s == name).unwrap();
            assert!(pos("draw_choose") < pos("draw_logprobs") && pos("draw_logprobs") < pos("draft_follow"));
            let payload: Vec<_> = fields.into_iter().map(|(spot, i)| (spot, bytes[i..i + spot.bytes as usize].to_vec())).collect();
            let here = (shape, order, payload);
            if let Some(ref prev) = previous {
                assert!(prev == &here, "rank {rank} saw another letter or launch order");
            }
            previous = Some(here);
        }
        assert_eq!(words, 202048);
    }
}
