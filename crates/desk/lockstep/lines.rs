// SPDX-License-Identifier: Apache-2.0
//! The desk as a child of a test that drives it beside another scheduler: one event a line, the order as a line. "next" is tried on a copy; "go" makes the copy the desk, "stay" does not.
//!
//!     desk SLOTS LONGEST | arrive NOW MOST ALONE EVERY_ROW ENDS WORDS.. | offer CHAT (none | ENTRY AT prompt|place RING_FROM RING_END)
//!     leave CHAT | done PIECE [DRAFTS WORDS..] | next NOW | go | stay NOW | pool CHAT AT | cuts BEGAN END EDGE | times

use std::cell::RefCell;
use std::io::{BufRead, Write};
use std::rc::Rc;
use std::sync::Arc;

use desk::*;

type PoolHits = Rc<RefCell<Vec<(Arc<[Word]>, Pos)>>>;

/// DeepSeek-V4.1 as today's block pool lets it see a slot: for a chat named by "pool" the pool's own search says how many words are the same.
#[derive(Clone, Debug)]
struct AsToday {
    model: DeepSeekV41,
    pool: PoolHits,
}

impl Model for AsToday {
    type Memory = Memory;
    type Proposal = Rows;

    fn sizes(&self) -> Sizes {
        self.model.sizes()
    }
    fn lag(&self) -> &[u8] {
        self.model.lag()
    }
    fn next_chunk(&self, reading: &Reading) -> Cut {
        self.model.next_chunk(reading)
    }
    fn unused(&self) -> Memory {
        self.model.unused()
    }
    fn begin(&self, memory: &mut Memory, start: Start, saved: Option<Memory>) {
        self.model.begin(memory, start, saved)
    }
    fn ordered(&self, memory: &mut Memory, to: Pos, prompt: &Arc<[Word]>) {
        self.model.ordered(memory, to, prompt)
    }
    fn reach(&self) -> Rows {
        self.model.reach()
    }
    fn pick_up(&self, memory: &Memory, record: Option<&Record>, words: &[Word]) -> Option<Start> {
        match self.pool.borrow().iter().find(|(prompt, _)| prompt.as_ptr() == words.as_ptr()) {
            Some((_, same)) => self.model.go_on(memory, record, words, *same),
            None => self.model.pick_up(memory, record, words),
        }
    }
}

/// The chats by the numbers the test gives them, and those who wait.
#[derive(Default)]
struct Chats {
    numbers: Vec<ChatNo>,
    line: Vec<InLine>,
}

struct InLine {
    name: usize,
    ask: Ask,
    came: Time,
    offer: Option<Offer<Memory>>,
}

impl Chats {
    fn name(&self, chat: ChatNo) -> usize {
        1 + self.numbers.iter().position(|no| *no == chat).expect("a chat that never came")
    }

    /// Today a chat that wants to be alone goes before all others who wait. The desk keeps the line in order, so here the others come again behind it.
    fn arrive(&mut self, desk: &mut Desk<AsToday>, ask: Ask, came: Time) -> Result<usize, Refusal> {
        let no = desk.arrive(ask.clone(), came)?;
        self.numbers.push(no);
        let alone = ask.alone;
        self.line.push(InLine { name: self.numbers.len(), ask, came, offer: None });
        if alone {
            let (others, first): (Vec<_>, Vec<_>) = std::mem::take(&mut self.line).into_iter().partition(|w| !w.ask.alone);
            self.line = first;
            for w in others {
                desk.leave(self.numbers[w.name - 1]);
                let no = desk.arrive(w.ask.clone(), w.came).expect("it came before");
                desk.offer(no, w.offer.clone());
                self.numbers[w.name - 1] = no;
                self.line.push(w);
            }
        }
        Ok(self.numbers.len())
    }
}

fn prompt(chunks: &[Chunk]) -> &Prompt {
    let [Chunk::Read(p)] = chunks else { panic!("not one pipeline reader") };
    p
}

fn chunk(chats: &Chats, c: &Prompt) -> String {
    let start = match c.start {
        None => "goes-on".to_string(),
        Some(Start::Empty) => "empty".to_string(),
        Some(Start::Pages { .. }) => panic!("the pipeline has no common pages"),
        Some(Start::Fork { .. }) | Some(Start::Waypoint { .. }) => panic!("the pipeline has no prompt forks"),
        Some(Start::Slot { at, from_copy }) => format!("{}:{}", if from_copy { "copy" } else { "slot" }, at.0),
        Some(Start::Store { at, entry, of }) => format!("store:{}:{}:{}", at.0, entry.0, save(Some(of))),
    };
    let depth = match c.depth {
        Depth::All => "all".to_string(),
        Depth::First { layers } => format!("first{layers}"),
        Depth::Alone { from } => format!("alone{from}"),
    };
    let end = if c.last.is_some() { "last" } else { "more" };
    format!("{} s{} {}+{} {start} {depth} {end} {}", chats.name(c.chat), c.slot.0, c.from.0, c.rows.0, save(c.save))
}

fn save(save: Option<Save>) -> &'static str {
    match save {
        None => "-",
        Some(Save::Prompt) => "prompt",
        Some(Save::Place) => "place",
        Some(Save::Waypoint(_)) => "waypoint",
    }
}

fn line(chats: &Chats, order: &Order) -> String {
    match order {
        Order::Write { rounds, .. } => {
            let [r] = &rounds[..] else { panic!("not one pipeline writer") };
            format!("write {} s{} {}+{}", chats.name(r.chat), r.slot.0, r.from.0, r.rows.0)
        }
        Order::Guess { chat, slot, from, .. } => format!("guess {} s{} {}+6", chats.name(*chat), slot.0, from.0),
        Order::See { .. } => panic!("the desk of today sees nothing"),
        Order::Read { chunks, .. } => format!("read {}", chunk(chats, prompt(chunks))),
        Order::Part { work, out, told_by, .. } => {
            let stage = |w: &Option<Work>| w.as_ref().map_or("-".to_string(), |w| format!("{}@{}:{}-{}/{}", chats.name(w.chunk.chat), w.chunk.from.0, w.first, w.end, w.of));
            let works: Vec<String> = work.iter().map(stage).collect();
            let enters = work[0].as_ref().filter(|w| w.first == 0).map_or("-".to_string(), |w| chunk(chats, &w.chunk));
            format!("part {} {} told {} enters {enters}", works.join(" "), if out.is_some() { "out" } else { "in" }, told_by.0)
        }
    }
}

/// The chat that comes in with this order.
fn comes_in(order: &Order) -> Option<ChatNo> {
    let chunk = match order {
        Order::Read { chunks, .. } => prompt(chunks),
        Order::Part { work, .. } => &work[0].as_ref().filter(|w| w.first == 0)?.chunk,
        _ => return None,
    };
    chunk.start.map(|_| chunk.chat)
}

fn main() {
    let number = |s: &str| s.parse::<u64>().unwrap_or_else(|e| panic!("{s:?}: {e}"));
    let small = |s: &str| u32::try_from(number(s)).expect("a number above four billion");
    let word = |s: &str| Word(small(s));
    let mut out = std::io::stdout().lock();
    let mut desk: Option<Desk<AsToday>> = None;
    let mut tried: Option<Desk<AsToday>> = None;
    let mut came_in = None;
    let mut times: Vec<u64> = vec![];
    let mut chats = Chats::default();
    let pool = Rc::new(RefCell::new(vec![]));
    for text in std::io::stdin().lock().lines() {
        let text = text.expect("the pipe broke");
        let f: Vec<&str> = text.split(' ').collect();
        if f[0] == "desk" {
            let settings = Settings { slots: small(f[1]) as u8, longest: Pos(small(f[2])), company_us: 60_000_000 };
            pool.borrow_mut().clear();
            chats = Chats::default();
            desk = Some(Desk::new(AsToday { model: DeepSeekV41::three_stages(), pool: pool.clone() }, settings));
            continue;
        }
        let d = desk.as_mut().expect("first a desk");
        match f[0] {
            "arrive" => {
                let prompt = f[6..].iter().map(|w| word(w)).collect();
                let ends = if f[5] == "-" { Arc::from([]) } else { f[5].split(',').map(word).collect() };
                let question = Question { more: None, prompt, most: Rows(small(f[2])), ends, draw: Draw::Greedy };
                let ask = Ask { question, alone: f[3] == "1", every_row: f[4] == "1" };
                let said = chats.arrive(d, ask, Time(number(f[1])));
                writeln!(out, "{}", said.map_or_else(|no| format!("{no:?}"), |name| format!("chat {name}")))
            }
            "offer" => {
                let offer = (f[2] != "none").then(|| Offer {
                    entry: EntryNo(number(f[2])),
                    at: Pos(small(f[3])),
                    of: if f[4] == "place" { Save::Place } else { Save::Prompt },
                    memory: Memory::saved(Ring { from: Pos(small(f[5])), end: Pos(small(f[6])) }),
                });
                let name = number(f[1]) as usize;
                chats.line.iter_mut().find(|w| w.name == name).expect("an offer for a chat that does not wait").offer = offer.clone();
                d.offer(chats.numbers[name - 1], offer);
                Ok(())
            }
            "pool" => {
                let name = number(f[1]) as usize;
                let prompt = chats.line.iter().find(|w| w.name == name).expect("a chat that does not wait").ask.question.prompt.clone();
                pool.borrow_mut().push((prompt, Pos(small(f[2]))));
                Ok(())
            }
            "leave" => {
                let name = number(f[1]) as usize;
                chats.line.retain(|w| w.name != name);
                d.leave(chats.numbers[name - 1]);
                Ok(())
            }
            "done" => {
                let piece = PieceNo(number(f[1]));
                let said = (f.len() > 2).then(|| Said { logs: None, drafts: Rows(small(f[2])), words: f[3..].iter().map(|w| word(w)).collect() });
                let got = d.done(piece, said.into_iter().collect()).pop();
                writeln!(out, "{}", got.map_or("nothing".to_string(), |g| {
                    let how = match g.finish {
                        None => "goes on",
                        Some(Finish::EndWord(_)) => "stop",
                        Some(Finish::Length) => "length",
                    };
                    format!("{} got {} {how}", chats.name(g.chat), g.words.len())
                }))
            }
            "next" => {
                let mut copy = d.clone();
                let clock = std::time::Instant::now();
                let order = copy.next(Time(number(f[1])));
                times.push(clock.elapsed().as_nanos() as u64);
                came_in = order.as_ref().and_then(comes_in).map(|chat| chats.name(chat));
                tried = Some(copy);
                writeln!(out, "{}", order.map_or("wait".to_string(), |o| format!("{} {}", o.piece().0, line(&chats, &o))))
            }
            "go" => {
                desk = Some(tried.take().expect("go without next"));
                chats.line.retain(|w| Some(w.name) != came_in);
                Ok(())
            }
            // how a prompt is cut: for every chunk its rows, how deep it goes, its parts on every stage, what is saved behind it
            "cuts" => {
                let mut r = Reading { began: Pos(small(f[1])), at: Pos(small(f[1])), end: Pos(small(f[2])), every_row: false, from_edge: f[3] == "1" };
                let model = DeepSeekV41::three_stages();
                let mut cuts = vec![];
                while r.at < r.end {
                    let cut = model.next_chunk(&r);
                    let depth = if cut.depth == Depth::All { "all" } else { "first21" };
                    cuts.push(format!("{} {depth} {:?} {}", cut.rows.0, cut.parts, save(cut.save)));
                    r.at = r.at.plus(cut.rows);
                }
                writeln!(out, "{}", cuts.join("; "))
            }
            // how long the desk took for an answer, in microseconds
            "times" => {
                times.sort();
                let part = |share: f64| times[((times.len() - 1) as f64 * share) as usize] as f64 / 1000.0;
                writeln!(out, "{} decisions: half within {:.1} us, 99 of 100 within {:.1}, the longest {:.0}", times.len(), part(0.5), part(0.99), part(1.0))
            }
            "stay" => {
                d.settle(Time(number(f[1])));
                Ok(())
            }
            other => panic!("{other:?} is no event"),
        }
        .and_then(|()| out.flush())
        .expect("the pipe broke");
    }
}
