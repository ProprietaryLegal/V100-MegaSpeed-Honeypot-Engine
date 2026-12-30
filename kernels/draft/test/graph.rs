// SPDX-License-Identifier: Apache-2.0
//! Real Muse graph from prompt words to the next proposal. Run one case at a time on an idle RTX 3090.
//! Stream the real pack through the same low-memory mapping as honeypot time.

#[path = "../../../crates/honeypot/src/time/stream.rs"]
mod stream;

use card::{Done, Machine};
use desk::{Chunk, Depth, Draw, Order, PageNo, Prompt, Round, Said, Start, Tables};
use doors::{Kernels, Launch};
use model::{Family, Part, Step, Wishes, numbers};
use muse::{Muse, Need, Pages, Share};
use pack::Pack;
use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use stream::Stream;
use units::*;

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
    let (reply, _) = stream.run(&steps, false)?;
    let prefix = match &order {
        Order::Write { rounds, .. } if !rounds[0].scores.is_empty() => 768 + 168 * rounds.iter().map(|r| r.words.len()).sum::<usize>(),
        Order::Read { .. } if order.answers().is_empty() => 256,
        _ => {
            let chats = order.answers().len();
            let steps = match chats {
                1 => 7,
                2..=8 => 4,
                _ => 3,
            };
            256 + 4 * chats * (2 + 2 * steps)
        }
    };
    assert_eq!(reply.len(), prefix, "runner must only return the necessary bytes");
    let said = share.said(&order, &reply).unwrap();
    for one in &said {
        println!("target {:?} drafts {:?} parents {:?}", one.words, one.drafts.words, one.drafts.parents);
    }
    Ok(said)
}

fn check(stream: &mut Stream, part: &mut Share, folder: &Path, case: &str, chats: u8) -> Done {
    let short = [200000, 954, 7963, 323, 11698, 373].map(Word);
    let long = words(&folder.join("long.ids"), usize::MAX);
    let sampled = matches!(case, "sample" | "paired");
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
    let drawing = |slot| if case == "paired" && slot == 1 { Draw::Greedy } else { draw };
    let chunks = (0..chats).rev().map(|slot| read(slot, prompt(slot), split, prompt(slot).len(), drawing(slot))).collect();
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
    if case == "paired" {
        let round = |slot: u8, answer: &Said| {
            let mut input = answer.words.iter().chain(&answer.drafts.words).copied().collect::<Vec<_>>();
            let mut parents = vec![];
            if slot == 1 {
                // A tree can arrive for verification while another chat is writing a chain.
                input.insert(1, Word(24));
                parents = vec![0, 0, 2, 3, 4];
            }
            Round {
                scores: vec![desk::Scores { penalties: [0., 0., 1.], changes: vec![], allowed: None, top: Some(3) }; input.len()],
                rows: Rows(input.len() as u32),
                words: input,
                parents,
                draw: drawing(slot),
                no: RoundNo(1),
                chat: ChatNo(1 + u64::from(slot)),
                slot: SlotNo(slot),
                from: Pos(6),
                pages: Tables::default(),
                beside_prompt: false, copies_on: false,
            }
        };
        // Reverse the request order again. Both writers have the same first word but draw different second words.
        let rounds = vec![round(0, &answers[1]), round(1, &answers[0])];
        let result = run(stream, part, Order::Write { piece: PieceNo(3), rounds }, false)?;
        assert_eq!(result.len(), 2);
        for (answer, prefix) in result.iter().zip(["sample", "next"]) {
            let expected = words(&folder.join(format!("{prefix}.bin")), 9);
            assert_eq!(answer.words, expected[..expected[8].0 as usize]);
            assert_eq!(answer.drafts.words, words(&folder.join(format!("{prefix}4.bin")), 4));
            assert!(answer.drafts.parents.is_empty());
            let logs = answer.logs.as_ref().unwrap();
            assert_eq!(logs.len(), answer.words.len());
            for (&word, log) in answer.words.iter().zip(logs) {
                assert_eq!(log.drawn.word, word);
                assert_eq!(log.top.len(), 3);
                assert!(log.top.windows(2).all(|w| w[0].value() >= w[1].value()));
            }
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
    card::prepare(card::Layout::Usual)?;
    let args: Vec<_> = std::env::args().collect();
    let [_, pack, kernels, folder, case] = &args[..] else { panic!("draft_graph PACK KERNELS FIXTURES CASE") };
    let chats = match case.as_str() {
        "chain" | "sample" | "tree" | "pass" | "note" | "split" | "branch" | "spoiled" => 1,
        "mixed" | "two" | "paired" => 2,
        "four" => 4,
        "eight" => 8,
        "sixteen" => 16,
        _ => panic!("unknown case {case}"),
    };
    let path = Path::new(pack);
    let pack = Pack::open(path).unwrap();
    let family = Muse::read(&[pack.head()]).unwrap();
    let need = Need { longest: Pos(256), chats, pass: 128 };
    let pages = Pages { common: 8 * u32::from(chats), window: 8 * u32::from(chats) };
    let wishes = Wishes { chain: case != "tree", ..Wishes::default() };
    let mut part = family.share_with(pages, need, &wishes).unwrap();
    let weights = stream::read(&pack, path).unwrap();
    static STOP: AtomicBool = AtomicBool::new(false);
    let machine = Machine::start(&STOP)?;
    let cards = machine.cards()?;
    assert!(cards.len() == 1 && cards[0].1.contains("RTX 3090"), "select one free 3090");
    let kernels = Kernels::open(Path::new(kernels))?;
    machine.on(&cards[0].0, 0, |card| {
        let mut stream = Stream::new(card, &kernels, part.plan(), &weights)?;
        check(&mut stream, &mut part, Path::new(folder), case, chats)
    })
}
