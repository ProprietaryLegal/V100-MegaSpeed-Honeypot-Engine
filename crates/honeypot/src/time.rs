// SPDX-License-Identifier: Apache-2.0
//! Where the time of a round goes: the round as it is served, and each of its steps where it stands in the round, added up by door. A step by itself would
//! work on what the round left behind: every layer's experts on the last layer's words. The chat before it holds zeros, which no kernel can tell from words.

mod stream;

use crate::options::Options;
use card::{Done, Fault, Machine, peers};
use desk::{Batching, Chunk, Depth, Draw, Order, PageNo, Pages, Prompt, Round, Start, Tables, Window};
use doors::Kernels;
use engine::times::{self, Prices, Trials};
use model::{Family, Fit, Part};
use pack::Pack;
use runner::Bare;
use std::collections::BTreeMap;
use std::sync::{Arc, Barrier, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};
use units::{CardNo, ChatNo, ChunkNo, PAGE, PieceNo, Pos, RoundNo, Rows, SlotNo, Time, Word};

pub fn run<F: Family>(family: &F, packs: &[Pack], options: &Options) -> Result<(), String> {
    static STOP: AtomicBool = AtomicBool::new(false);
    let refused = |fault: Fault| fault.to_string();
    let ([pack], [bus]) = (packs, &options.cards[..]) else {
        let machine = Machine::start(&STOP).map_err(refused)?;
        return group(family, packs, options, &machine).map_err(refused);
    };
    let weights = if options.stream_weights { Some(stream::read(pack, &options.pack.join("rank0.hpk")).map_err(|why| why.to_string())?) } else { None };
    let machine = Machine::start(&STOP).map_err(refused)?;
    let kernels = Kernels::open(&options.kernels).map_err(refused)?;
    machine
        .on(bus, 0, |card| {
            if let Some(weights) = &weights {
                let mut wishes = options.wishes;
                let chats = wishes.chats.unwrap_or(1);
                wishes.chats = Some(chats);
                wishes.windows.get_or_insert(u32::from(chats));
                wishes.pass.get_or_insert(Rows(64));
                let capacity = stream::room(weights.len() as u64);
                let mut fit = family.fit(capacity, &wishes).map_err(Fault::refused)?;
                let mut part = fit.parts.pop().expect("one card");
                let physical = (part.plan().here.next_multiple_of(1 << 21) + (3 << 30)) - capacity;
                let free = options.of(card.room()?.0).map_err(Fault::refused)?;
                if physical > free {
                    return Err(Fault::refused(format!("{physical} bytes of physical pages, only {free} available")));
                }
                let mut stream = stream::Stream::new(card, &kernels, part.plan(), weights)?;
                let before = Pos(options.behind);
                let width = 1 + fit.batching.drafts[usize::from(chats - 1)].0;
                let start = begin(&fit.batching, fit.settings.longest, before, chats, width, width)?;
                stream.prepare(&mut part, &start)?;
                let order = write(before, u32::from(chats), width, Draw::Greedy);
                let steps = stream.prepare(&mut part, &order)?;
                let (_, times) = stream.run(&steps, true)?;
                println!("writes {chats} chats of {width} rows behind {}, streamed weights, eight launches per step", before.0);
                breakdown(times);
                return Ok(());
            }
            let bare = Bare::new(card, CardNo(0), &kernels)?;
            let room = options.of(bare.room()?).map_err(Fault::refused)?;
            let mut fit = family.fit(room, &options.wishes).map_err(Fault::refused)?;
            take_text(options, fit.words).map_err(Fault::refused)?;
            let mut part = fit.parts.pop().expect("a model has a card");
            part.bind(&options.pack).map_err(Fault::refused)?;
            let mut runner = bare.lay(part, pack)?;
            let before = Pos(options.behind);
            let Timed { first, rounds } = Timed::of::<F>(&fit, before, options)?;
            for order in first {
                runner.trace(&order, 1)?;
            }
            for (does, rows, order) in rounds {
                let (round, steps) = runner.trace(&order, laps(rows))?;
                let sum: Duration = steps.iter().map(|(_, time)| *time).sum();
                println!(
                    "{does} {rows} rows behind {}: {} ms, {:.0} rows a second; its {} steps one after the other {} ms",
                    before.0,
                    ms(round),
                    f64::from(rows) / round.as_secs_f64(),
                    steps.len(),
                    ms(sum)
                );
                breakdown(steps);
            }
            Ok(())
        })
        .map_err(refused)
}

/// One list shared by the whole team, with a distinct return path for each rank.
pub struct Plan {
    pass: desk::Pass,
    first: Vec<Order>,
    trials: Trials,
    writes: Vec<Order>,
    before: Pos,
}

pub struct Run {
    plan: Arc<Plan>,
    rank: usize,
    pub end: Instant,
    report: Sender<(usize, Vec<Time>)>,
    decision: Receiver<Result<Arc<[Rows]>, String>>,
    finished: Sender<Instant>,
}

impl Plan {
    pub fn new(batching: &Batching, longest: Pos, carries: bool) -> Result<Self, String> {
        let pass = batching.write.last().expect("a family writes").clone();
        let slots = batching.drafts.len() as u8;
        let mut trials = Trials::new(pass.rows, &batching.drafts, pass.drafter());
        // Honour short contexts and small page pools. Each writer gets its own pages.
        let room = |pages: u32| (pages / u32::from(slots)).saturating_mul(PAGE);
        let mut length = longest.0.min(1000 + TOGETHER);
        if batching.common != 0 { length = length.min(room(batching.common)) }
        if let Window::Paged { pages, .. } = batching.window { length = length.min(room(pages)) }
        if length == 0 { return Err(format!("not enough pages for {slots} writers at startup")) }
        trials.shapes.retain(|s| s.width.0 <= length);
        let before = Pos(length.saturating_sub(TOGETHER));
        let width = length.min(TOGETHER);
        let start = begin(batching, longest, before, slots, width, width).map_err(|fault| fault.to_string())?;
        let first = if carries { before_it(start, batching.read.last().unwrap().rows.0) } else { vec![start] };
        let draw = Draw::new(1., 1., 0, 0., 7).expect("settings in range");
        let writes = trials.shapes.iter().map(|s| write(before, s.chats.into(), s.width.0, draw)).collect();
        Ok(Self { pass, first, trials, writes, before })
    }

    pub fn measure(self, names: &[String], send: Vec<Sender<Run>>) -> Result<Vec<Vec<Time>>, String> {
        let plan = Arc::new(self);
        let began = Instant::now();
        // A model that carries a state first reads what lies before the rounds, a pass a chat: half a second is more than any takes for a thousand words.
        let end = began + Duration::from_secs(match names.len() { 1 => 8, 2 => 5, _ => 3 }) + Duration::from_millis(500) * (plan.first.len() as u32 - 1);
        let (report, reports) = channel();
        let mut decisions = Vec::new();
        let mut recordings = Vec::new();
        for (rank, sender) in send.into_iter().enumerate() {
            let (pick, decision) = channel();
            let (finished, recorded) = channel();
            let run = Run { plan: plan.clone(), rank, end, report: report.clone(), decision, finished };
            sender.send(run).map_err(|_| format!("card {} never started timing", names[rank]))?;
            decisions.push(pick);
            recordings.push(recorded);
        }
        drop(report);
        let prices = times::collect(&reports, names, end).and_then(|times| plan.trials.prices(&times));
        // A waiting rank must report the slow card's name too, whichever thread reaches the watch first.
        let decision = prices.as_ref().map(|p| Arc::from(p.guesses.as_slice())).map_err(Clone::clone);
        for (rank, pick) in decisions.into_iter().enumerate() {
            pick.send(decision.clone()).map_err(|_| format!("card {} left before receiving the times", names[rank]))?;
        }
        let Prices { times, guesses } = prices?;
        for (name, recorded) in names.iter().zip(recordings) {
            let at = recorded.recv_timeout(end.saturating_duration_since(Instant::now()))
                .map_err(|why| format!("card {name} did not finish recording the timed rounds: {why}"))?;
            if at > end { return Err(format!("late recording on card {name}")) }
        }
        let full = times.len();
        let house = if full == 1 {
            " (full house)".to_string()
        } else {
            format!(", {full} chats {:.2} ms", times[full - 1][full - 1].0 as f64 / 1000.)
        };
        eprintln!(
            "honeypot: timed {} rounds in {:.3} s behind {} words, one row each, one chat {:.2} ms{house}{}",
            plan.trials.shapes.len(), began.elapsed().as_secs_f64(), plan.before.0, times[0][0].0 as f64 / 1000.,
            if plan.pass.drafter().is_some() { format!(", guesses for one chat and more {}", guesses.iter().map(|g| g.0.to_string()).collect::<Vec<_>>().join(" ")) } else { String::new() }
        );
        Ok(times)
    }
}

impl Run {
    /// The orders of the whole list, one after the other: those that lay the chats, then each round that is timed, in every turn.
    pub fn play(&self, put: &mut dyn FnMut(&Order) -> Done) -> Done {
        self.plan.first.iter().try_for_each(&mut *put)?;
        let pass = &self.plan.pass;
        for _ in 0..times::TURNS {
            for (shape, order) in self.plan.trials.shapes.iter().zip(&self.plan.writes) {
                if pass.drafter().is_some() {
                    pass.set_guesses(CardNo(self.rank as u8), shape.chats.into(), shape.guesses);
                }
                put(order)?;
            }
        }
        Ok(())
    }

    /// Says how long this card took for each round, in the sequence they were put in line, and takes over how many words are worth guessing.
    pub fn choose(&self, laps: &[Time]) -> Done {
        self.report.send((self.rank, times::shorter(laps))).map_err(|_| Fault::refused("nobody took the round times"))?;
        let guesses = self.decision.recv().map_err(|_| Fault::refused("team ended before choosing draft limits"))?
            .map_err(Fault::refused)?;
        let pass = &self.plan.pass;
        if pass.drafter().is_some() {
            for (i, &n) in guesses.iter().enumerate() {
                pass.set_guesses(CardNo(self.rank as u8), i + 1, n);
            }
        }
        Ok(())
    }

    pub fn finished(self) -> Done {
        self.finished.send(Instant::now()).map_err(|_| Fault::refused("team ended before recording finished"))
    }
}

/// What is timed: the orders that lay the chats, then each round with what it does and its rows.
struct Timed {
    first: Vec<Order>,
    rounds: Vec<(String, u32, Order)>,
}

impl Timed {
    fn of<F: Family>(fit: &Fit<F::Part>, before: Pos, options: &Options) -> Done<Self> {
        let batching = &fit.batching;
        let carries = desk::Model::needs_slot(&F::policy(batching.clone()));
        // the first chat reads, all of them write
        let longest = batching.read.last().expect("a model reads").rows.0;
        let widest = batching.write.last().expect("a model writes").rows.0;
        let sizes = if options.rounds.is_empty() { write_sizes(widest, &batching.drafts) } else { options.rounds.clone() };
        if let Some((n, w)) = sizes.iter().find(|&&(n, w)| n == 0 || w == 0 || w > TOGETHER || n * w > widest || n as usize > batching.drafts.len()) {
            return Err(Fault::refused(format!("a round of {n} chats with {w} rows each: this plan has {} chats, {TOGETHER} rows a chat and {widest} rows a round", batching.drafts.len())));
        }
        let draw = if options.drawn { Draw::new(1., 1., 0, 0., 7).expect("settings in range") } else { Draw::Greedy };
        let chats = sizes.iter().map(|(n, _)| *n).max().expect("a model writes");
        let start = begin(batching, fit.settings.longest, before, chats as u8, longest, TOGETHER)?;
        let first = if carries { before_it(start, longest) } else { vec![start] };
        let writes = sizes.into_iter().map(|(n, w)| (format!("writes {n} chats of {w} rows,"), n * w, write(before, n, w, draw)));
        let reads = batching.read.iter().filter(|_| options.rounds.is_empty()).map(|pass| {
            let rows = pass.rows.0;
            ("reads".to_owned(), rows, Order::Read { piece: PieceNo(1), chunks: vec![read(SlotNo(0), before, rows, None)] })
        });
        Ok(Timed { first, rounds: writes.chain(reads).collect() })
    }
}

/// How often a round of so many rows is timed.
fn laps(rows: u32) -> u32 {
    if rows <= 64 { 21 } else { 3 }
}

/// Every card's thread does the same orders in the same sequence; the first one's room and faults are everybody's.
fn group<F: Family>(family: &F, packs: &[Pack], options: &Options, machine: &Machine) -> Done {
    let cards = packs.len();
    if options.cards.len() != cards {
        return Err(Fault::refused(format!("this pack is for {cards} cards, {} are named", options.cards.len())));
    }
    let kernels = Kernels::open(&options.kernels)?;
    let (together, room, before) = (Barrier::new(cards), AtomicU64::new(u64::MAX), Pos(options.behind));
    let (tell, told) = channel();
    std::thread::scope(|scope| {
        for (k, ((pack, bus), port)) in packs.iter().zip(&options.cards).zip(peers::ports(cards)?).enumerate() {
            let (kernels, together, room, tell) = (&kernels, &together, &room, tell.clone());
            scope.spawn(move || {
                let done = machine.on(bus, k as u32, |card| {
                    let bare = Bare::new(card, CardNo(k as u8), kernels)?;
                    room.fetch_min(bare.room()?, Ordering::SeqCst);
                    together.wait();
                    let room = options.of(room.load(Ordering::SeqCst)).map_err(Fault::refused)?;
                    let mut fit = family.fit(room, &options.wishes).map_err(Fault::refused)?;
                    if k == 0 {
                        take_text(options, fit.words).map_err(Fault::refused)?;
                    }
                    together.wait();
                    let Timed { first, rounds } = Timed::of::<F>(&fit, before, options)?;
                    let mut part = fit.parts.swap_remove(k);
                    part.bind(&options.pack).map_err(Fault::refused)?;
                    let mut runner = bare.lay_with(part, pack, Some(port), k as u8)?;
                    for order in first {
                        runner.trace(&order, 1)?;
                    }
                    for (no, (does, rows, order)) in rounds.into_iter().enumerate() {
                        let _ = tell.send((no, does, rows, runner.trace(&order, laps(rows))?));
                    }
                    Ok(())
                });
                // the others wait for this card and would never end
                if let Err(fault) = done {
                    eprintln!("honeypot: {fault}");
                    std::process::exit(1);
                }
            });
        }
        drop(tell);
        let mut all = BTreeMap::new();
        for (no, does, rows, times) in told {
            let of: &mut Vec<_> = all.entry(no).or_default();
            of.push(times);
            if of.len() == cards {
                summary(&does, rows, before, of);
            }
        }
        Ok(())
    })
}

/// A step's time is the mean of all cards. What one card has more of the others have less of: who comes first waits.
fn summary(does: &str, rows: u32, before: Pos, cards: &[(Duration, stream::Times)]) {
    let n = cards.len() as u32;
    let round = cards.iter().map(|(round, _)| *round).max().expect("a group has cards");
    let steps: stream::Times = (0..cards[0].1.len()).map(|at| (cards[0].1[at].0, cards.iter().map(|(_, steps)| steps[at].1).sum::<Duration>() / n)).collect();
    let sum: Duration = steps.iter().map(|(_, time)| *time).sum();
    println!(
        "{does} {rows} rows behind {}, {n} cards: {} ms, {:.0} rows a second; its {} steps one after the other {} ms",
        before.0,
        ms(round),
        f64::from(rows) / round.as_secs_f64(),
        steps.len(),
        ms(sum)
    );
    breakdown(steps);
}

/// Charge shared multiplies and norms to the part that used them. A tap interrupts the target for one launch.
fn breakdown(steps: stream::Times) -> [Duration; 4] {
    let mut doors = BTreeMap::new();
    let mut totals = [Duration::ZERO; 4];
    let mut stage = 0;
    let mut joins = 0;
    let mut steps = steps.into_iter().peekable();
    while let Some((door, time)) = steps.next() {
        match door {
            // Nano saves the target rows, fills MTP history, then repeats block and head.
            "copy" if matches!(steps.peek(), Some(("draft_prior", _))) => stage = 1,
            "draft_prior" => stage = 1,
            "draft_branch" => stage = 2,
            "multiply_half_rows" | "multiply_nano_panel"
                if stage == 2 && matches!(steps.peek(), Some(("head_guess", _))) => stage = 3,
            "head_shortlist" | "head_nano_sift" | "head_guess" if stage == 2 => stage = 3,
            "draft_follow" | "draft_shift" | "draft_features" | "draft_remember" => stage = 1,
            "draft_begin" => stage = 2,
            _ => (),
        }
        let part = if door == "draft_tap" { 1 } else { stage };
        totals[part] += time;
        let sum = doors.entry((part, door)).or_insert((0, Duration::ZERO));
        sum.0 += 1;
        sum.1 += time;
        if door == "draft_join" {
            joins += 1;
            if joins == 10 {
                stage = 3;
            }
        }
    }
    let draft = totals[1..].iter().sum();
    println!(
        "  step sums in ms    target {}    context and moves {}    blocks {}    head and selector {}    draft total {}",
        ms(totals[0]),
        ms(totals[1]),
        ms(totals[2]),
        ms(totals[3]),
        ms(draft)
    );
    for ((part, door), (times, time)) in doors {
        let label = ["target", "context", "blocks", "selector"][part];
        println!("  {label:8} {times:4} x {door:24} {} ms", ms(time));
    }
    totals
}

fn ms(time: Duration) -> String {
    format!("{:8.3}", time.as_secs_f64() * 1e3)
}

/// Rows of one chat in a round: a word and its drafts.
const TOGETHER: u32 = 8;

/// Keep the original powers of two. Also measure what the desk normally issues at each group size.
fn write_sizes(widest: u32, caps: &[Rows]) -> Vec<(u32, u32)> {
    let mut sizes: Vec<_> = [1, 2, 4, 8, 16, 32, 64]
        .into_iter()
        .filter(|&rows| rows <= widest && rows <= caps.len() as u32 * TOGETHER)
        .map(|rows| (rows.div_ceil(TOGETHER), rows.min(TOGETHER)))
        .collect();
    for n in [1, 2, 4, 8, 16] {
        if n <= caps.len() as u32 && n <= widest {
            let width = (1 + caps[n as usize - 1].0).min(widest / n).min(TOGETHER);
            if !sizes.contains(&(n, width)) {
                sizes.push((n, width));
            }
        }
    }
    sizes
}

/// One pass establishes all page tables. The first slot must fit both the largest read and the widest write.
fn begin(batching: &Batching, longest: Pos, before: Pos, chats: u8, read_rows: u32, write_rows: u32) -> Done<Order> {
    let most = read_rows.max(write_rows);
    if before.0.checked_add(most).is_none_or(|end| end > longest.0) {
        return Err(Fault::refused(format!("{} words behind a pass of {most} exceed --longest {}", before.0, longest.0)));
    }
    let mut free = Tables::default();
    let mut chunks = Vec::new();
    for slot in 0..chats {
        let end = Pos(before.0 + if slot == 0 { most } else { write_rows });
        let pages = tables(batching, &mut free, before, end);
        if free.common.first.0 > batching.common || matches!(batching.window, Window::Paged {pages,..} if free.window.first.0 > pages) {
            return Err(Fault::refused(format!("not enough pages to time {chats} chats behind {} words", before.0)));
        }
        chunks.push(read(SlotNo(slot), before, 1, Some(pages)));
    }
    Ok(Order::Read { piece: PieceNo(1), chunks })
}

/// A model that carries a state from word to word gets none from a page table: its chats read what lies before.
fn before_it(start: Order, pass: u32) -> Vec<Order> {
    let Order::Read { piece, chunks } = start else { unreachable!("a start reads") };
    let whole = |chunk| {
        let Chunk::Read(prompt) = chunk else { unreachable!("a start reads") };
        let (slot, all, mut first) = (prompt.slot, prompt.from.0.max(1), Some(prompt.pages));
        (0..all).step_by(pass as usize).map(|at| Order::Read { piece, chunks: vec![read(slot, Pos(at), pass.min(all - at), first.take())] }).collect::<Vec<_>>()
    };
    chunks.into_iter().flat_map(whole).collect()
}

/// Pages for a chat that has rows up to `before` and will have them up to `end`. `free`: where the next chat's pages begin.
fn tables(batching: &Batching, free: &mut Tables, before: Pos, end: Pos) -> Tables {
    let pages = |free: &mut Pages, first: u32| {
        let from = free.first.0;
        let count = end.0.div_ceil(PAGE) - first;
        free.first = Pos(from + count);
        Pages { first: Pos(first * PAGE), add: (from..from + count).map(PageNo).collect(), ..Pages::default() }
    };
    let window = match batching.window {
        Window::Paged { rows, .. } => pages(&mut free.window, before.0.saturating_sub(rows.0) / PAGE),
        Window::None => Pages::default(),
    };
    Tables { common: if batching.common == 0 { Pages::default() } else { pages(&mut free.common, 0) }, window }
}

fn chat(slot: SlotNo) -> ChatNo {
    ChatNo(1 + u64::from(slot.0))
}

/// The words of --text, for all cards of a team.
static TEXT: OnceLock<Vec<Word>> = OnceLock::new();

/// Real text instead of made-up words. Every made-up word looks elsewhere in the chat: behind 60,000 of them Qwen4's search takes 356 ms a pass of 4,096 rows more
/// than behind 1,000, where a real text takes 66 (MEASURED 1 January 2027, one V100).
fn take_text(options: &Options, words: u32) -> Result<(), String> {
    let Some(path) = &options.text else { return Ok(()) };
    let text = std::fs::read_to_string(path).map_err(|why| format!("{}: {why}", path.display()))?;
    let text = numbers(&text, words).map_err(|why| format!("{}: {why}", path.display()))?;
    TEXT.set(text).map_err(|_| "a text is taken once".to_string())
}

fn numbers(text: &str, words: u32) -> Result<Vec<Word>, String> {
    let all = text
        .split_whitespace()
        .map(|n| match n.parse() {
            Ok(id) if id < words => Ok(Word(id)),
            Ok(id) => Err(format!("{id} is no word of this model, which has {words}")),
            Err(_) => Err(format!("{n:?} is not the number of a word")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if all.is_empty() { Err("holds no words".into()) } else { Ok(all) }
}

/// Every chat begins elsewhere in the text; a text that is too short begins anew.
fn of(text: &[Word], slot: SlotNo, at: u32) -> Word {
    text[(usize::from(slot.0) * (text.len() / 64) + at as usize) % text.len()]
}

/// The word that stands there in the chat of this slot: another one in every row and every chat, as in real texts. A model with experts asks for those that each word
/// needs. Rows all alike ask for the same few, and a round of many rows then looks far cheaper than it is.
fn word(slot: SlotNo, at: u32) -> Word {
    match TEXT.get() {
        Some(text) => of(text, slot, at),
        None => Word(1000 + (u32::from(slot.0) * 4_729 + at % 50_000 * 7_919) % 50_000),
    }
}

fn read(slot: SlotNo, before: Pos, rows: u32, begins: Option<Tables>) -> Chunk {
    let words: Arc<[Word]> = (0..before.0 + rows).map(|at| word(slot, at)).collect();
    let start = begins.is_some().then_some(if before.0 == 0 { Start::Empty } else { Start::Pages { at: before } });
    let prompt = Prompt {
        pictures: Default::default(),
        shown: vec![],
        scores: None,
        words,
        no: ChunkNo(1),
        chat: chat(slot),
        slot,
        start,
        pages: begins.unwrap_or_default(),
        from: before,
        rows: Rows(rows),
        depth: Depth::All,
        last: Some(Draw::Greedy),
        save: None,
    };
    Chunk::Read(prompt)
}

/// Up to 8 rows of one chat, more rows of several.
fn write(before: Pos, chats: u32, width: u32, draw: Draw) -> Order {
    let round = |slot: u32| Round {
        scores: vec![],
        words: (0..width).map(|row| word(SlotNo(slot as u8), before.0 + row)).collect(),
        parents: vec![],
        no: RoundNo(1),
        chat: chat(SlotNo(slot as u8)),
        slot: SlotNo(slot as u8),
        from: before,
        rows: Rows(width),
        draw,
        pages: Tables::default(),
        beside_prompt: false, copies_on: false,
    };
    Order::Write { piece: PieceNo(1), rounds: (0..chats).map(round).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(not(packs), ignore = "needs qwen4/tp1 in HONEYPOT_PACKS: docs/testing.md")]
    fn qwen4_can_resume_at_all_the_timed_boundaries() {
        let path = std::path::Path::new(concat!(env!("PACKS"), "/qwen4/tp1"));
        let pack = Pack::open(path.join("rank0.hpk")).unwrap();
        let family = qwen4::Qwen4::read(&[pack.head()]).unwrap();
        let wishes = model::Wishes { chats: Some(8), longest: Some(Pos(2048)), pass: Some(Rows(256)), ..model::Wishes::default() };
        let mut fit = family.fit(32 << 30, &wishes).unwrap();
        let mut part = fit.parts.pop().unwrap();
        part.bind(path).unwrap();
        let mut bytes = vec![0; part.plan().letter as usize];
        let policy = qwen4::Qwen4::policy(fit.batching.clone());
        let plan = Plan::new(&fit.batching, fit.settings.longest, desk::Model::needs_slot(&policy)).unwrap();
        assert!(plan.pass.needs_time());
        assert_eq!(plan.before, Pos(1000));
        for order in plan.first.iter().chain(&plan.writes) {
            let shape = part.letter(order, &mut model::Letter::new(&mut bytes));
            part.plan().audit(&part.steps(&shape)).unwrap();
            if let Order::Write { rounds, .. } = order {
                assert_eq!(shape.rows(), rounds.iter().map(|r| r.words.len()).sum::<usize>());
            }
        }
    }

    #[test]
    #[cfg_attr(not(packs), ignore = "needs muse-cut12 in HONEYPOT_PACKS: docs/testing.md")]
    fn a_late_fourth_card_ends_startup_with_its_name() {
        let pack = Pack::open(concat!(env!("PACKS"), "/muse-cut12/rank0.hpk")).unwrap();
        let family = muse::Muse::read(&[pack.head()]).unwrap();
        let fit = family.fit(5_490_000_000, &model::Wishes { chats: Some(1), windows: Some(1), pass: Some(Rows(64)), ..model::Wishes::default() }).unwrap();
        let plan = Plan::new(&fit.batching, fit.settings.longest, false).unwrap();
        let startup = crate::start::Schedule::Measure { plan, batches: fit.batching, policy: muse::Muse::policy };
        let names = ["north", "south", "east", "west"].map(str::to_owned);
        std::thread::scope(|scope| {
            let send = (0..4).map(|rank| {
                let (send, take) = channel::<Run>();
                scope.spawn(move || {
                    let run = take.recv().unwrap();
                    if rank == 3 {
                        // Hold this report until the team decides what to do with a missing rank.
                        assert_eq!(run.decision.recv().unwrap().unwrap_err(), "late timing rounds on card west");
                    } else {
                        assert!(run.choose(&vec![Time(100); times::TURNS * run.plan.writes.len()]).is_err());
                    }
                });
                send
            }).collect();
            let began = Instant::now();
            let error = startup.finish(&names, send).unwrap_err();
            assert_eq!(error, "late timing rounds on card west");
            assert!(began.elapsed() >= Duration::from_secs(3));
        });
    }

    #[test]
    #[cfg_attr(not(packs), ignore = "needs muse-cut12 in HONEYPOT_PACKS: docs/testing.md")]
    fn a_card_that_leaves_after_its_laps_cannot_open_the_desk() {
        let pack = Pack::open(concat!(env!("PACKS"), "/muse-cut12/rank0.hpk")).unwrap();
        let family = muse::Muse::read(&[pack.head()]).unwrap();
        let wishes = model::Wishes { chats: Some(1), windows: Some(1), pass: Some(Rows(64)), ..model::Wishes::default() };
        let fit = family.fit(5_490_000_000, &wishes).unwrap();
        let plan = Plan::new(&fit.batching, fit.settings.longest, false).unwrap();
        let (send, take) = channel::<Run>();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let run = take.recv().unwrap();
                run.choose(&vec![Time(100); times::TURNS * run.plan.writes.len()]).unwrap();
                // Leave before recording the chosen shapes.
            });
            let error = plan.measure(&["paper".into()], vec![send]).unwrap_err();
            assert!(error.contains("paper"), "{error}");
        });
    }

    #[test]
    #[cfg_attr(not(packs), ignore = "needs muse-cut12 in HONEYPOT_PACKS: docs/testing.md")]
    fn the_paper_card_times_the_served_orders_before_the_desk_opens() {
        use model::Wishes;
        use units::Time;
        let pack = Pack::open(concat!(env!("PACKS"), "/muse-cut12/rank0.hpk")).unwrap();
        let family = muse::Muse::read(&[pack.head()]).unwrap();
        let wishes = Wishes { chats: Some(4), windows: Some(2), longest: Some(Pos(2048)), pass: Some(Rows(64)), ..Wishes::default() };
        let mut fit = family.fit(5_490_000_000, &wishes).unwrap();
        let mut part = fit.parts.pop().unwrap();
        let mut paper = paper::Card::new(part.plan(), &pack).unwrap();
        let plan = Plan::new(&fit.batching, fit.settings.longest, false).unwrap();
        let (send, take) = channel();
        let startup = crate::start::Schedule::Measure { plan, batches: fit.batching, policy: muse::Muse::policy };
        let priced = std::thread::scope(|scope| {
            let task = scope.spawn(move || {
                let run: Run = take.recv().unwrap();
                let mut laps = vec![];
                run.play(&mut |order| {
                    let shape = paper.letter(|letter| part.letter(order, letter)).unwrap();
                    if let Order::Write { rounds, .. } = order {
                        assert!(rounds.iter().all(|r| r.from == Pos(1000) && r.draw != Draw::Greedy));
                        // Every other round is slow in the first turn through the list, and the others in the second.
                        let (turn, round) = (laps.len() / run.plan.writes.len(), laps.len() % run.plan.writes.len());
                        let slow = if (turn + round) % 2 == 0 { 901 } else { 0 };
                        laps.push(Time(100 + 10 * rounds.len() as u64 + 2 * shape.rows() as u64 + slow));
                    }
                    Ok(())
                }).unwrap();
                assert_eq!(laps.len(), 2 * run.plan.writes.len());
                run.choose(&laps).unwrap();
                run.finished().unwrap();
            });
            let priced = startup.finish(&["paper".into()], vec![send]).unwrap();
            task.join().unwrap();
            priced
        });
        assert_eq!(priced.round_time(1, Rows(8)), Time(126));
        assert_eq!(priced.round_time(4, Rows(8)), Time(156));
        let mut desk = desk::Desk::new(priced, fit.settings);
        assert_eq!(desk.next(Time(0)), None);
    }

    #[test]
    fn a_text_is_the_numbers_of_its_words() {
        assert_eq!(numbers("5 7\n\n9\t3", 10), Ok(vec![Word(5), Word(7), Word(9), Word(3)]));
        for (text, why) in [("5 10", "10 is no word of this model, which has 10"), ("5 x", "\"x\" is not the number of a word"), (" \n", "holds no words")] {
            assert_eq!(numbers(text, 10), Err(why.to_string()));
        }
        let text: Vec<Word> = (0..640).map(Word).collect();
        // Chat 2 begins a thirty-second of the text further on, and behind the last word comes the first.
        assert_eq!([(0, 0), (0, 639), (0, 640), (2, 0), (63, 9), (63, 10)].map(|(slot, at)| of(&text, SlotNo(slot), at).0), [0, 639, 0, 20, 639, 0]);
    }

    #[test]
    fn no_two_rows_of_a_timed_round_hold_the_same_word() {
        let Order::Write { rounds, .. } = write(Pos(1000), 16, 8, Draw::Greedy) else { panic!("a round writes") };
        let words: std::collections::BTreeSet<_> = rounds.iter().flat_map(|r| r.words.iter().map(|w| w.0)).collect();
        assert_eq!(words.len(), 16 * 8);
        // Behind a chat its last word follows what was read there, up to the longest text.
        let Chunk::Read(prompt) = read(SlotNo(23), Pos(1_048_000), 576, None) else { panic!("a read") };
        assert_eq!(prompt.words[1_048_100], word(SlotNo(23), 1_048_100));
        assert!(prompt.words.iter().all(|w| (1000..51_000).contains(&w.0)));
    }

    #[test]
    fn charge_the_shift_and_each_mtp_projection_to_its_own_stage() {
        let doors = [
            "head_shortlist", "head_winner", "copy", "draft_prior", "draft_pair", "attention_index_keys",
            "draft_branch", "multiply_half_rows", "head_shortlist", "head_winner",
            "draft_branch", "links_nano_wide", "head_shortlist", "head_winner",
        ];
        let stages = breakdown(doors.into_iter().map(|door| (door, Duration::from_nanos(1))).collect());
        assert_eq!(stages.map(|t| t.as_nanos()), [2, 4, 4, 4]);
    }

    #[test]
    fn charge_projected_proposals_to_the_selector() {
        for product in ["multiply_half_rows", "multiply_nano_panel"] {
            let doors = [
                "head_nano_sift", "copy", "draft_prior", "draft_pair", "draft_nano_keys",
                "draft_branch", "links_nano_wide", "norm_rms", product, "head_guess", "links_tiles", "head_winner",
            ];
            let stages = breakdown(doors.into_iter().map(|door| (door, Duration::from_nanos(1))).collect());
            assert_eq!(stages.map(|t| t.as_nanos()), [1, 4, 3, 4]);
        }
    }

    #[test]
    fn include_each_served_group_even_when_two_groups_have_the_same_number_of_rows() {
        let caps = [7, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3].map(Rows);
        let sizes = write_sizes(64, &caps);
        for pair in [(1, 8), (2, 5), (4, 5), (8, 5), (8, 8), (16, 4)] {
            assert_eq!(sizes.iter().filter(|&&p| p == pair).count(), 1);
        }
        assert!(sizes.iter().all(|(n, w)| n * w <= 64 && *w <= 8));
        assert_eq!(write_sizes(64, &[Rows(0)]), [(1, 1), (1, 2), (1, 4), (1, 8)]);
        assert!(write_sizes(64, &[Rows(7); 16]).iter().all(|(n, w)| n * w <= 64));
    }
}
