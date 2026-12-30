// SPDX-License-Identifier: Apache-2.0
//! ./build.sh OUT test -p paper --release --test muse -- --ignored --nocapture --test-threads=1
use desk::{Chunk, Depth, Order, PageNo, Pages, Prompt, Start, Tables};
use model::{Family, Launch, Part, Step, Wishes};
use muse::Muse;
use pack::Pack;
use std::{
    io::Write,
    process::{Command, Stdio},
    sync::{Arc, mpsc},
    thread,
    time::Instant,
};
use talk::{Draw, Engine, Facts, News, Question};
use units::{ChatNo, ChunkNo, PieceNo, Pos, Rows, SlotNo, Word};
use watch::Watch;

const PACK: &str = concat!(env!("PACKS"), "/tp1/rank0.hpk");
fn pack() -> Pack {
    Pack::open(PACK).unwrap()
}

fn python(script: &str, args: &[&str]) -> Vec<u8> {
    let result = Command::new("python3")
        .args(["-B", &format!("tests/{script}.py")])
        .args(args)
        .env("OMP_NUM_THREADS", "16")
        .env("OPENBLAS_NUM_THREADS", "1")
        .stderr(std::process::Stdio::inherit())
        .output()
        .unwrap();
    assert!(result.status.success(), "{script} failed");
    result.stdout
}

fn example(index: usize) -> (Vec<Word>, Vec<Word>) {
    let out = String::from_utf8(python("prompts", &[])).unwrap();
    let mut ids: Vec<_> = out
        .lines()
        .nth(index)
        .unwrap()
        .split_whitespace()
        .map(|n| Word(n.parse().unwrap()))
        .collect();
    let answer = ids.split_off([70, 182, 1939][index]);
    assert_eq!(answer.len(), 64);
    (ids, answer)
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
#[cfg_attr(packs, ignore = "real pack, full server loop, greedy")]
fn greedy_reference() {
    let (prompt, want) = example(0);
    let pack = pack();
    let mut fit = Muse::read(&[pack.head()])
        .unwrap()
        .fit(
            24 << 30,
            &Wishes {
                windows: Some(1),
                pass: Some(Rows(4096)),
                chats: Some(1),
                longest: Some(Pos(4096)),
                drafts: Some(Rows(0)),
                ..Wishes::default()
            },
        )
        .unwrap();
    let part = fit.parts.remove(0);
    let facts = Facts {
        name: "muse-glimmer".into(),
        longest: fit.settings.longest,
        words: fit.words,
    };
    let watch = Watch::without_end(1.try_into().unwrap(), engine::UNDER_WAY.try_into().unwrap());
    let (send, errands) = mpsc::channel();
    let (engine, teller, desk) = engine::open(facts, fit.batching, fit.settings, vec![send], watch);
    let desk = thread::spawn(move || desk.run());
    let card = thread::spawn(move || paper::work(part, &pack, &errands, |piece, said| teller.done(piece, said)));
    let began = Instant::now();
    let reply = engine
        .ask(Question {
            more: None,
            prompt: prompt.into(),
            most: Rows(64),
            ends: [].into(),
            draw: Draw::Greedy,
        })
        .unwrap();
    let mut got = Vec::new();
    loop {
        match reply.news.recv().unwrap() {
            News::Words(words) => got.extend(words),
            News::Scored(_) => unreachable!("no scores requested"),
            News::Read { known } => assert_eq!(known, Rows(0)),
            News::End(end) => {
                assert_eq!(end, talk::End::Length);
                break;
            }
        }
    }
    eprintln!("prompt and 64 words after {:?}", began.elapsed());
    assert_eq!(got, want);
    // the door goes, then the desk, then the card
    drop(engine);
    desk.join().unwrap();
    card.join().unwrap().unwrap();
}

fn read(chats: &[Arc<[Word]>], from: usize, size: usize) -> Order {
    let mut page = 0;
    let chunks = chats
        .iter()
        .enumerate()
        .map(|(i, words)| {
            let rows = size.min(words.len() - from);
            let end = page + words.len().div_ceil(16) as u32;
            let pages = if from == 0 {
                Pages {
                    add: (page..end).map(PageNo).collect(),
                    ..Pages::default()
                }
            } else {
                Pages::default()
            };
            page = end;
            Chunk::Read(Prompt {
        pictures: Default::default(),
        shown: vec![],
                scores: None,
                words: words.clone(),
                no: ChunkNo((from + i) as u64),
                chat: ChatNo(i as u64 + 1),
                slot: SlotNo((chats.len() - 1 - i) as u8),
                start: (from == 0).then_some(Start::Empty),
                pages: Tables {
                    common: pages.clone(),
                    window: pages,
                },
                from: Pos(from as u32),
                rows: Rows(rows as u32),
                depth: Depth::All,
                last: (from + rows == words.len()).then_some(Draw::Greedy),
                save: None,
            })
        })
        .collect();
    Order::Read {
        piece: PieceNo(from as u64),
        chunks,
    }
}

fn setup(chats: u8) -> (muse::Share, paper::Card) {
    let pack = pack();
    let family = Muse::read(&[pack.head()]).unwrap();
    let share = family
        .share_with(
            muse::Pages { common: 512, window: 512 },
            muse::Need {
                longest: Pos(4096),
                chats,
                pass: 4096,
            },
            &Wishes { drafts: Some(Rows(0)), ..Wishes::default() },
        )
        .unwrap();
    // SAFETY: the finished TP1 artifact stays immutable during this test.
    let card = unsafe { paper::Card::map(share.plan(), PACK) }.unwrap();
    (share, card)
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
#[cfg_attr(packs, ignore = "time one complete 52-layer pass")]
fn pass512() {
    let (mut share, mut card) = setup(1);
    let order = read(&[Arc::from(&example(2).0[..512])], 0, 512);
    let shape = card.letter(|l| share.letter(&order, l)).unwrap();
    let steps = share.steps(&shape);
    let now = Instant::now();
    let mut layers = 0;
    for &step in &steps {
        card.run(&[step]).unwrap();
        if matches!(step, Step::Run(Launch::MultiplyTallSilu(_) | Launch::MultiplySilu(_))) {
            layers += 1;
            if layers % 4 == 0 {
                eprintln!("layer {layers} {:?}", now.elapsed());
            }
        }
    }
    assert_eq!(layers, 52);
    let said = share.said(&order, card.read(share.plan().answer).unwrap()).unwrap();
    assert_eq!(said.len(), 1);
    eprintln!("512 pass {:?} {:?}", now.elapsed(), said[0].words);
}

#[derive(Default)]
struct Trace {
    states: [Vec<u8>; 8],
    hidden: [Vec<u8>; 8],
    best: Vec<Word>,
}

// All chats here are equally long. Each cut is a count per chat.
fn layers(pair: &mut (muse::Share, paper::Card), chats: &[Arc<[Word]>], cuts: &[usize]) -> Vec<Trace> {
    let (share, card) = pair;
    let n = cuts.iter().sum::<usize>();
    assert!(chats.iter().all(|chat| chat.len() == n));
    let mut traces: Vec<Trace> = chats.iter().map(|_| Trace::default()).collect();
    let mut from = 0;
    for &size in cuts {
        let order = read(chats, from, size);
        let shape = card.letter(|l| share.letter(&order, l)).unwrap();
        eprintln!("{shape:?}");
        assert_eq!(shape.rows() as usize, size * chats.len());
        let steps = share.steps(&shape);
        let work = &share.memory().work;
        let mut start = 0;
        let mut norms = steps.iter().enumerate().filter_map(|(i, s)| match s {
            Step::Run(Launch::NormSandwich(norm)) => Some((i, norm)),
            _ => None,
        });
        for i in 0..8 {
            let (stop, norm) = norms.nth(1).unwrap();
            card.run(&steps[start..=stop]).unwrap();
            start = stop + 1;
            let bytes = 2 * size as u64 * norm.width as u64;
            for (j, t) in traces.iter_mut().enumerate() {
                let offset = j as u64 * bytes;
                t.states[i].extend_from_slice(card.read(work.past.part(offset, bytes)).unwrap());
                t.hidden[i].extend_from_slice(card.read(work.hidden.part(offset, bytes)).unwrap());
            }
        }
        from += size;
        if from == n {
            // Probe layer eight with the family's final norm, asking rows and head.
            let (last, norm) = norms.next_back().unwrap();
            let rms = doors::norm::Rms {
                rows: shape.rows(),
                width: norm.width,
                eps: norm.next_eps,
                gemma: norm.next_gemma,
                input: work.past,
                weight: norm.next,
                output: work.hidden,
            };
            card.run(&[rms.into()]).unwrap();
            let answer = card.run(&steps[last + 1..]).unwrap();
            let said = share.said(&order, answer).unwrap();
            assert_eq!(said.len(), chats.len());
            for (t, s) in traces.iter_mut().zip(said) {
                t.best = s.words;
            }
        }
    }
    traces
}

fn same(a: &Trace, b: &Trace) {
    for (kind, left, right) in [("residual", &a.states, &b.states), ("hidden", &a.hidden, &b.hidden)] {
        for (i, (x, y)) in left.iter().zip(right).enumerate() {
            assert_eq!(x.len(), y.len());
            assert_eq!(
                x.iter().zip(y).filter(|(a, b)| a != b).count(),
                0,
                "{kind} layer {} differing bytes",
                i + 1
            );
        }
    }
    assert_eq!(a.best, b.best);
    eprintln!("identical residual and hidden bytes at all eight layers, best {:?}", a.best);
}

fn reference(words: &[Word], trace: &Trace) {
    let n = words.len();
    assert_eq!(trace.best.len(), 1);
    let mut child = Command::new("python3")
        .args(["-B", "tests/reference.py", &n.to_string()])
        .env("OMP_NUM_THREADS", "16")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("HF_HUB_OFFLINE", "1")
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = child.stdin.take().unwrap();
    for id in words.iter() {
        pipe.write_all(&id.0.to_le_bytes()).unwrap()
    }
    for state in &trace.states {
        pipe.write_all(state).unwrap()
    }
    pipe.write_all(&trace.best[0].0.to_le_bytes()).unwrap();
    drop(pipe);
    assert!(child.wait().unwrap().success(), "Transformers comparison failed");
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
#[cfg_attr(packs, ignore = "eight layers of the real checkpoint against Meta's decoder")]
fn forty() {
    let chats = [Arc::from(&example(0).0[..40])];
    let result = layers(&mut setup(1), &chats, &[8; 5]);
    reference(&chats[0], &result[0])
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
#[cfg_attr(packs, ignore = "long window comparison with the same layers")]
fn beyond_window() {
    let (mut prompt, _) = example(2);
    prompt.extend_from_slice(&example(1).0[1..162]);
    let chats = [Arc::from(prompt)];
    let mut pair = setup(1);
    let whole = layers(&mut pair, &chats, &[2100]);
    let split = layers(&mut pair, &chats, &[1000, 1100]);
    same(&whole[0], &split[0]);
    drop(pair);
    reference(&chats[0], &whole[0])
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
#[cfg_attr(packs, ignore = "two chats in one pass, three grouped, one alone")]
fn several() {
    let chats: Vec<Arc<[Word]>> = (0..3).map(|i| Arc::from(&example(i).0[..70])).collect();
    let mut pair = setup(3);
    let both = layers(&mut pair, &chats[..2], &[70]);
    let groups = layers(&mut pair, &chats, &[20, 20, 20, 10]);
    let alone = layers(&mut pair, &chats[..1], &[8, 8, 8, 8, 8, 8, 8, 8, 6]);
    let single = layers(&mut pair, &chats[..1], &[70]);
    same(&single[0], &alone[0]);
    same(&both[0], &single[0]);
    same(&both[0], &groups[0]);
    same(&both[1], &groups[1]);
    drop(pair);
    for (chat, trace) in chats.iter().zip(&groups) {
        reference(chat, trace)
    }
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
#[cfg_attr(packs, ignore = "eight greedy words of the complete model across all three shapes")]
fn same_words() {
    let (prompt, want) = example(0);
    let (mut share, mut card) = setup(1);
    for size in [70, 35, 8] {
        let mut words = prompt.clone();
        let mut from = 0;
        // Seven extra inputs still fit the prompt's five pages.
        while words.len() < prompt.len() + 8 {
            let count = size.min(words.len() - from);
            let order = read(&[Arc::from(words.as_slice())], from, count);
            let shape = card.letter(|l| share.letter(&order, l)).unwrap();
            if from < prompt.len() {
                assert!(matches!(
                    (size, &shape),
                    (70, muse::Shape::Pass { .. }) | (35, muse::Shape::Groups { .. }) | (8, muse::Shape::Alone { .. })
                ));
            }
            let bytes = card.run(&share.steps(&shape)).unwrap();
            from += count;
            let said = share.said(&order, bytes).unwrap();
            if from == words.len() {
                assert_eq!(said.len(), 1);
                assert_eq!(said[0].words, [want[from - prompt.len()]]);
                words.push(said[0].words[0]);
            } else {
                assert!(said.is_empty());
            }
        }
        eprintln!("reference with cuts of {size}: {:?}", &words[prompt.len()..]);
    }
}

#[test]
#[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
#[cfg_attr(packs, ignore = "needs NumPy and a 12-layer Muse pack in HONEYPOT_PACKS/muse-cut12")]
fn seeded_head() {
    use std::io::{BufRead, BufReader};
    let path = format!("{}/muse-cut12/rank0.hpk", env!("PACKS"));
    let pack = Pack::open(&path).unwrap();
    let family = Muse::read(&[pack.head()]).unwrap();
    let mut share = family
        .share(
            muse::Pages { common: 64, window: 64 },
            muse::Need {
                longest: Pos(64),
                chats: 1,
                pass: 64,
            },
        )
        .unwrap();
    // SAFETY: the finished cut12 artifact stays immutable during this test.
    let mut card = unsafe { paper::Card::map(share.plan(), path) }.unwrap();
    let mut child = Command::new("python3")
        .args(["-B", "tests/sampled.py", &family.sizes.words.to_string()])
        .env("OPENBLAS_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut input = child.stdin.take().unwrap();
    let mut words: Vec<Word> = lines
        .next()
        .unwrap()
        .unwrap()
        .split_whitespace()
        .map(|v| Word(v.parse().unwrap()))
        .collect();
    assert_eq!(words.len(), 40);
    let mut from = 0;
    // The prompt's three pages include room for the next seven inputs.
    for _ in 0..8 {
        let mut order = read(&[Arc::from(words.as_slice())], from, words.len() - from);
        let Order::Read { chunks, .. } = &mut order else { unreachable!() };
        let Chunk::Read(prompt) = &mut chunks[0] else { unreachable!() };
        prompt.last = Some(Draw::new(1., 0.95, 64, 0., 7).unwrap());
        let shape = card.letter(|l| share.letter(&order, l)).unwrap();
        let steps = share.steps(&shape);
        let [
            ..,
            Step::Run(Launch::HeadCapped(head)),
            Step::Run(Launch::DrawTiles(_)),
            Step::Run(Launch::DrawChoose(_)),
        ] = steps.as_slice()
        else {
            panic!("expected bounded draw")
        };
        let answer = card.run(&steps).unwrap();
        let said = share.said(&order, answer).unwrap();
        input
            .write_all(card.read(head.scores.part(0, 2 * head.words as u64)).unwrap())
            .unwrap();
        let expected = Word(lines.next().unwrap().unwrap().parse().unwrap());
        assert_eq!(said[0].words, [expected], "predicted place {}", words.len());
        from = words.len();
        words.push(expected);
    }
    drop(input);
    assert!(child.wait().unwrap().success());
    eprintln!("forty seeded, NumPy and paper {:?}", &words[40..]);
}
