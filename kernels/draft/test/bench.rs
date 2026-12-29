// SPDX-License-Identifier: Apache-2.0
//! One resident pack, one queue, the production desk and runner. Only the policy changes, between completed sets of questions.
#[path = "../../../crates/honeypot/src/time/stream.rs"]
mod stream;

use card::{Done, Fault, Machine};
use desk::{Ask, Batching, Desk, Draw, Order, Question, Said, Settings};
use doors::Kernels;
use model::{Family, Letter, Part, Plan, Step, Wishes};
use muse::{Muse, Shape, Share};
use pack::Pack;
use runner::{Bare, Errand};
use std::collections::HashSet;
use std::io::BufRead;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};
use text::Form;
use units::{CardNo, Pos, Rows, Time};
use watch::Watch;

const LENGTH: Rows = Rows(64);
const CAPS: [u32; 4] = [1, 2, 4, 7];

/// Runner records the union of the eight variants just once. All eight plans must be the same down to the last offset.
struct Sweep {
    variants: Vec<Share>,
    current: Arc<AtomicUsize>,
}

impl Part for Sweep {
    type Shape = Shape;

    fn plan(&self) -> &Plan {
        self.variants[0].plan()
    }
    fn answer_bytes(&self, shape: &Shape) -> u64 {
        self.variants[0].answer_bytes(shape)
    }
    fn recorded(&self) -> Vec<Shape> {
        let mut seen = HashSet::new();
        self.variants.iter().flat_map(Part::recorded).filter(|s| seen.insert(s.clone())).collect()
    }
    fn drawing(&self, shape: &Shape) -> Option<(Shape, Option<u32>)> {
        self.variants[0].drawing(shape)
    }
    fn draw_steps(&self, shape: &Shape) -> Vec<Step> {
        self.variants[0].draw_steps(shape)
    }
    fn others(&self) -> Vec<Shape> {
        self.variants[3].others()
    }
    fn steps(&self, shape: &Shape) -> Vec<Step> {
        self.variants[0].steps(shape)
    }
    fn blank(&self, shape: &Shape, letter: &mut Letter) {
        self.variants[0].blank(shape, letter)
    }
    fn letter(&mut self, order: &Order, letter: &mut Letter) -> Shape {
        self.variants[self.current.load(Ordering::Acquire)].letter(order, letter)
    }
    fn said(&self, order: &Order, answer: &[u8]) -> Result<Vec<Said>, String> {
        self.variants[self.current.load(Ordering::Acquire)].said(order, answer)
    }
}

struct Case {
    policy: usize,
    kind: &'static str,
    chats: usize,
    sampled: bool,
    batching: Batching,
    settings: Settings,
}

fn plan(pack: &Pack, room: u64) -> Done<(Sweep, Vec<Case>)> {
    // The sweep keeps more recordings than an ordinary server. Leave room for those driver allocations.
    let room = room.min(26 << 30);
    let family = Muse::read(&[pack.head()]).map_err(Fault::refused)?;
    let mut sweep = Sweep { variants: Vec::new(), current: Arc::default() };
    let mut cases = Vec::new();
    for chain in [false, true] {
        for cap in CAPS {
            let wishes = Wishes { drafts: Some(Rows(cap)), chain, chats: Some(16), windows: Some(16), pass: Some(Rows(512)), longest: Some(Pos(4096)) };
            let mut fit = family.fit(room, &wishes).map_err(Fault::refused)?;
            let mut add = |chats| {
                for sampled in [false, true] {
                    cases.push(Case {
                        policy: sweep.variants.len(),
                        kind: if chain { "chain" } else { "tree" },
                        chats,
                        sampled,
                        batching: fit.batching.clone(),
                        settings: fit.settings,
                    });
                }
            };
            add(1);
            if chain && cap == 7 {
                for n in [2, 4, 8, 16] {
                    add(n);
                }
            }
            let share = fit.parts.pop().unwrap();
            if pack.head().drafter.is_none() {
                return Err(Fault::refused("this pack has no drafter"));
            }
            if !sweep.variants.is_empty() {
                assert!(share.plan() == sweep.plan(), "incompatible plans");
            }
            sweep.variants.push(share);
        }
    }
    Ok((sweep, cases))
}

struct Prompts {
    questions: Vec<Question>,
}

impl Prompts {
    fn read(folder: &Path, pack: &Pack) -> Done<Self> {
        let tok = text::Tokenizer::load(folder.join(&pack.head().tokenizer)).map_err(|e| Fault::refused(e.to_string()))?;
        let form = text::form(muse::FAMILY, tok).map_err(|e| Fault::refused(e.to_string()))?;
        let mut questions = Vec::new();
        for line in std::io::stdin().lock().lines() {
            let input = line.map_err(|e| Fault::refused(e.to_string()))?;
            let chat = text::Conversation {
                messages: vec![text::Message::User { parts: vec![text::Part::Text(input)] }],
                tools: vec![],
                choice: text::Choice::Free,
                thinking: text::Thinking::On(text::Effort::Low),
                own: Default::default(),
            };
            let words = form.prompt(&chat).map_err(|e| Fault::refused(e.to_string()))?;
            questions.push(Question { prompt: words.into(), most: LENGTH, ends: form.ends().into(), draw: Draw::Greedy, more: None });
        }
        assert_eq!(questions.len(), 4, "expected tools/bench prompts");
        eprintln!("prompt lengths {:?}, up to {} new words each", questions.iter().map(|q| q.prompt.len()).collect::<Vec<_>>(), LENGTH.0);
        Ok(Prompts { questions })
    }
    fn start(&self, case: &Case, batch: usize) -> Desk<Batching> {
        let mut desk = Desk::new(case.batching.clone(), case.settings);
        for i in batch * case.chats..(batch + 1) * case.chats {
            let mut question = self.questions[i % self.questions.len()].clone();
            if case.sampled {
                question.draw = Draw::new(1., 0.95, 64, 0., 1 + i as u64).unwrap();
            }
            desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        }
        desk
    }
}

fn check(mut sweep: Sweep, prompts: &Prompts, cases: &[Case]) -> Done {
    let mut storage = vec![0; sweep.plan().letter as usize];
    let audit = |sweep: &Sweep, s: &Shape| sweep.plan().audit(&sweep.steps(s)).map_err(Fault::refused);
    let recorded = sweep.recorded();
    let mut draws = HashSet::new();
    let mut masked = HashSet::new();
    for shape in sweep.others() {
        if let Some((key, index)) = sweep.drawing(&shape) {
            assert!(recorded.contains(&key), "the draw has no recorded target");
            if let Some(index) = index {
                match shape {
                    Shape::Scored { masks, .. } => {
                        assert_eq!(index, 8 + masks as u32);
                        masked.insert(index);
                    }
                    Shape::Alone { rows, .. } => {
                        assert_eq!(index, rows as u32);
                        draws.insert(index);
                    }
                    _ => panic!("only an isolated chat has a recorded draw"),
                }
            }
            let mut body = sweep.steps(&key);
            let head = body.iter().position(|s| matches!(s, Step::Run(doors::Launch::HeadCapped(_)))).unwrap();
            body.splice(head + 1..head + 1, sweep.draw_steps(&shape));
            assert_eq!(body, sweep.steps(&shape));
        }
    }
    assert_eq!(draws, (1..=8).collect(), "missing bounded draw recordings");
    assert_eq!(masked, (9..=16).collect(), "missing masked draw recordings");
    for s in recorded.iter().chain(&sweep.others()) {
        sweep.blank(s, &mut Letter::new(&mut storage));
        audit(&sweep, s)?;
    }
    let mut batches = 0;
    for case in cases {
        sweep.current.store(case.policy, Ordering::Release);
        for b in 0..prompts.questions.len().div_ceil(case.chats) {
            let mut desk = prompts.start(case, b);
            let order = desk.next(Time(0)).expect("a prompt pass");
            // These questions have the same initial pages. The desk waits for a shared header before admitting the rest.
            assert_eq!(order.answers().len(), 1);
            assert_eq!(desk.fault().len(), case.chats);
            let shape = sweep.letter(&order, &mut Letter::new(&mut storage));
            audit(&sweep, &shape)?;
            batches += 1;
        }
    }
    println!("checked {} cases, {batches} first orders, {} recorded shapes, {} bytes on one card", cases.len(), recorded.len(), sweep.plan().here);
    Ok(())
}

#[derive(Default)]
struct Totals {
    rounds: usize,
    writers: usize,
    rows: usize,
    kept: usize,
    time: Duration,
    all: usize,
    total: Duration,
    full_rounds: usize,
    full_words: usize,
    full_time: Duration,
}

/// Time the orders, including the trip to the runner and back and the desk taking the result. Count only words the desk delivered.
fn measure(prompts: &Prompts, case: &Case, submit: &mut impl FnMut(Order) -> Done<Vec<Said>>) -> Done<Totals> {
    let mut t = Totals::default();
    for b in 0..prompts.questions.len().div_ceil(case.chats) {
        let mut desk = prompts.start(case, b);
        let started = Instant::now();
        let mut finished = 0;
        while !desk.is_idle() {
            let now = Instant::now();
            let order = desk.next(Time(started.elapsed().as_micros() as u64)).expect("one stage, no orders in flight");
            let piece = order.piece();
            let writers = if let Order::Write { rounds, .. } = &order {
                t.rounds += 1;
                t.writers += rounds.len();
                t.rows += rounds.iter().map(|r| r.words.len()).sum::<usize>();
                rounds.len()
            } else {
                0
            };
            let said = submit(order)?;
            let got = desk.done(piece, said);
            let n = got.iter().map(|g| g.words.len()).sum::<usize>();
            finished += got.iter().filter(|g| g.finish.is_some()).count();
            t.all += n;
            if writers > 0 {
                let elapsed = now.elapsed();
                t.kept += n;
                t.time += elapsed;
                if writers == case.chats {
                    t.full_rounds += 1;
                    t.full_words += n;
                    t.full_time += elapsed;
                }
            }
        }
        assert_eq!(finished, case.chats);
        t.total += started.elapsed();
    }
    assert!(t.writers > 0 && t.kept > 0, "no timed words");
    assert!(t.full_words > 0, "no complete write group of {} chats", case.chats);
    Ok(t)
}

fn report(case: &Case, t: Totals) {
    let seconds = t.time.as_secs_f64();
    let full = t.full_time.as_secs_f64();
    println!(
        "{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.2},{:.2},{},{},{:.3},{:.3},{:.2}",
        if case.sampled { "t1-p95-k64" } else { "greedy" },
        case.kind,
        case.chats,
        case.batching.drafts[case.chats - 1].0,
        t.rounds,
        t.writers,
        t.rows,
        t.kept,
        1000. * seconds / t.rounds as f64,
        t.kept as f64 / t.writers as f64,
        t.writers as f64 / t.rounds as f64,
        t.kept as f64 / seconds,
        t.all as f64 / t.total.as_secs_f64(),
        t.full_rounds,
        t.full_words,
        1000. * full / t.full_rounds as f64,
        t.full_words as f64 / (t.full_rounds * case.chats) as f64,
        t.full_words as f64 / full
    );
}

/// A small-card check of the benchmark itself. The same desk and counters, with transfers excluded from any performance claim.
fn probe(pack: &Pack, folder: &Path, kernels: &Path, mut prompts: Prompts) -> Done {
    prompts.questions.truncate(2);
    for q in &mut prompts.questions {
        q.most = Rows(3);
    }
    let weights = stream::read(pack, &folder.join("rank0.hpk")).map_err(|why| Fault::refused(why.to_string()))?;
    let family = Muse::read(&[pack.head()]).map_err(Fault::refused)?;
    let wishes = Wishes { chats: Some(2), windows: Some(1), longest: Some(Pos(4096)), pass: Some(Rows(512)), chain: true, drafts: Some(Rows(7)) };
    let mut fit = family.fit(stream::room(weights.len() as u64), &wishes).map_err(Fault::refused)?;
    let mut part = fit.parts.pop().unwrap();
    let case = Case { policy: 0, kind: "chain", chats: 2, sampled: true, batching: fit.batching, settings: fit.settings };
    static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let machine = Machine::start(&STOP)?;
    let cards = machine.cards()?;
    assert!(cards.len() == 1 && cards[0].1.contains("RTX 3090"), "select one free RTX 3090");
    let kernels = Kernels::open(kernels)?;
    machine.on(&cards[0].0, 0, |card| {
        let mut stream = stream::Stream::new(card, &kernels, part.plan(), &weights)?;
        let totals = measure(&prompts, &case, &mut |order| {
            let steps = stream.prepare(&mut part, &order)?;
            let (answer, _) = stream.run(&steps, false)?;
            let said = part.said(&order, &answer).map_err(Fault::refused)?;
            println!("{} steps, {} replies, {} proposals", steps.len(), said.len(), said.iter().map(|s| s.drafts.words.len()).sum::<usize>());
            Ok(said)
        })?;
        assert_eq!((totals.all, totals.kept), (6, 4));
        println!("two sampled chats, {} full group writes, {} words including first draws", totals.full_rounds, totals.all);
        Ok(())
    })
}

fn main() -> Done {
    let args: Vec<_> = std::env::args().collect();
    let [_, folder, kernels, bus] = &args[..] else { panic!("draft_bench PACK KERNELS BUS|--check|--probe") };
    if bus != "--check" {
        card::prepare(card::Layout::Usual)?;
    }
    let folder = Path::new(folder);
    let pack = Pack::open(folder.join("rank0.hpk")).map_err(|e| Fault::refused(e.to_string()))?;
    let prompts = Prompts::read(folder, &pack)?;
    if bus == "--probe" {
        return probe(&pack, folder, Path::new(kernels), prompts);
    }
    if bus == "--check" {
        let (sweep, cases) = plan(&pack, 33_775_157_248)?;
        return check(sweep, &prompts, &cases);
    }
    let watch = Watch::without_end(1.try_into().unwrap(), runner::AHEAD.try_into().unwrap());
    let machine = Machine::start(watch.stop())?;
    let cards = machine.cards()?;
    let [(selected, name)] = &cards[..] else { return Err(Fault::refused("select one V100")) };
    if !selected.eq_ignore_ascii_case(bus) || !name.contains("V100") {
        return Err(Fault::refused(format!("{bus} is not the selected V100")));
    }
    let kernels = Kernels::open(Path::new(kernels))?;
    machine.on(bus, 0, |card| {
        let bare = Bare::new(card, CardNo(0), &kernels)?;
        let (sweep, cases) = plan(&pack, bare.room()?)?;
        let current = sweep.current.clone();
        let runner = bare.lay(sweep, &pack)?;
        println!("draw,policy,chats,cap,rounds,writers,rows,words,ms_per_round,words_per_writer,mean_writers,write_words_s,total_words_s,full_rounds,full_words,full_ms,full_words_per_chat,full_words_s");
        std::thread::scope(|scope| {
            let (send, orders) = mpsc::channel();
            let (tell, results) = mpsc::channel();
            let work = scope.spawn(move || {
                for case in cases {
                    current.store(case.policy, Ordering::Release);
                    let t=measure(&prompts, &case, &mut |order| {
                        let piece = order.piece();
                        let clock = watch.order(piece, "draft benchmark", Duration::from_secs(60))?;
                        send.send(Errand::Order(Arc::new(order), clock)).map_err(|_| Fault::refused("runner stopped before order"))?;
                        let (done, said) = results.recv().map_err(|_| Fault::refused("runner stopped before answer"))?;
                        assert_eq!(piece, done);
                        Ok(said)
                    })?;
                    report(&case,t);
                }
                Ok(())
            });
            let result = runner.work(&orders, move |piece, said| tell.send((piece, said)).expect("desk stopped"));
            drop(orders);
            result?;
            work.join().unwrap()
        })
    })
}
