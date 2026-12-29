// SPDX-License-Identifier: Apache-2.0
//! What one card does of the model: an order becomes a letter and a shape, an answer becomes words.

use crate::{Proposal, draft};
use crate::memory::{GROUP, Memory, ROUND, Sheet};
use crate::round::{Asks, Look, Shape, steps};
use crate::sizes::{Sizes, WINDOW};
use desk::{Log, Logs, Scores, Chunk, Draw, Order, Prompt, Round, Said, Tables};
use layers::{Angles, Held, dice, dice::Route};
use model::{Letter, Part, Plan, Step, numbers};
use std::cell::Cell;
use std::sync::Arc;
use units::{ChatNo, Pos, SlotNo, Word};

#[path = "relay.rs"]
pub(crate) mod relay;

/// The pages of the chat that has a slot.
#[derive(Clone, Debug)]
struct Chat {
    no: ChatNo,
    visit: u64,
    common: Held,
    window: Held,
    draft: Held,
}

pub struct Share {
    loan: Option<relay::Space>,
    sizes: Sizes,
    memory: Memory,
    chats: Vec<Option<Chat>>,
    visits: u64,
    moves: Cell<Vec<Move>>,
    angles: Arc<Angles>,
    draft: Option<draft::Policy>,
}

struct Move {
    slot: SlotNo,
    from: Pos,
    to: Pos,
}

/// One chat's rows of an order, whichever sort it is.
struct Rows<'a> {
    chat: ChatNo,
    slot: SlotNo,
    /// The slot is this chat's from here on.
    begins: bool,
    pages: &'a Tables,
    from: Pos,
    words: &'a [Word],
    /// Words of the prompt that are still to be read behind these.
    left: usize,
    /// Of a tree: whom each row but the first hangs on. Empty: a chain.
    parents: &'a [u8],
    asks: Asks,
    draw: Draw,
    scores: &'a [Scores],
}

/// What the sheet of a round says, row by row and group by group.
#[derive(Default)]
struct Note {
    word: Vec<i32>,
    common: Vec<i32>,
    window: Vec<i32>,
    family: Vec<i32>,
    places: Vec<Pos>,
    starts: Vec<i32>,
    length: Vec<i32>,
    whose: Vec<i32>,
    /// Of each row that asks: how it draws, and which place of the chat the word is for.
    dice: Vec<(Draw, Pos)>,
}

impl Note {
    /// Some rows of one chat behind each other; in a round no more than belong together.
    fn group(&mut self, line: usize, length: Pos, family: &[i32]) {
        self.starts.push(self.family.len() as i32);
        self.length.push(length.0 as i32);
        self.whose.push(line as i32);
        self.family.extend(family);
    }

    /// `whole`: a small sheet travels as one piece, of a large one only what is filled.
    fn send(mut self, sheet: &Sheet, angles: &Angles, whole: bool, letter: &mut Letter) -> Route {
        if !self.starts.is_empty() {
            self.starts.push(self.family.len() as i32);
        }
        let mut put = |at: doors::Spot, mut numbers: Vec<i32>, nothing: i32| {
            let room = if whole { at.bytes as usize / 4 } else { numbers.len().next_multiple_of(4) };
            numbers.resize(room, nothing);
            if room > 0 {
                letter.numbers(at.part(0, 4 * room as u64), numbers);
            }
        };
        put(sheet.word, self.word, -1);
        put(sheet.common, self.common, -1);
        put(sheet.window, self.window, -1);
        put(sheet.family, self.family, 0);
        put(sheet.starts, self.starts, 0);
        put(sheet.length, self.length, 0);
        put(sheet.whose, self.whose, 0);
        if whole {
            self.dice.resize(GROUP as usize, (Draw::Greedy, Pos(0)));
        }
        // the drafter looks at the dice of every row that says a word, also where the best word is found already
        let route = if self.dice.is_empty() { Route::Greedy } else { dice::put(letter, sheet.dice, &self.dice).expect("a question with settings that a card can draw by") };
        let room = if whole { sheet.angles.bytes } else { Angles::bytes(self.places.len() as u64) };
        angles.put(letter, sheet.angles.part(0, room), self.places.into_iter());
        route
    }
}

/// A chain of rows, as bits: each sees all before it and itself.
fn chain(rows: usize) -> Vec<i32> {
    family(rows, &[])
}

impl Share {
    pub(crate) fn new(sizes: Sizes, memory: Memory, slots: usize, angles: Arc<Angles>, draft: Option<draft::Policy>) -> Self {
        Share { sizes, memory, chats: vec![None; slots], visits: 0, moves: Cell::default(), angles, draft, loan: None }
    }

    pub(crate) fn limits(&self, limit: Option<units::Rows>) -> Vec<units::Rows> {
        // The desk also uses this cap for forced continuations. A pack with no drafter can verify them.
        let forced = units::Rows(GROUP - 1);
        self.draft.as_ref().map_or_else(|| vec![limit.unwrap_or(forced).min(forced); self.chats.len()], |policy| policy.limits.clone())
    }

    fn proposal(&self, chats: usize) -> Proposal {
        self.draft.as_ref().map_or(Proposal::None, |policy| policy.proposal(chats))
    }

    /// A pass over a whole prompt of so many rows.
    fn prompt(&self, rows: i32) -> Shape {
        Shape::Pass { chats: vec![Look { line: 0, rows, length: rows, gone: (rows - WINDOW as i32).max(0) }], asks: vec![rows - 1], route: Route::Greedy, drafts: self.proposal(1) }
    }

    fn requests(&self, letter: &mut Letter, proposal: Proposal, requests: &[[i32; 5]]) {
        let Some(d) = &self.memory.draft else { return };
        if requests.is_empty() {
            return;
        }
        let chats = proposal.chats();
        assert_eq!(requests.len(), chats as usize);
        let bytes = doors::draft::Follow::requests_bytes(chats).unwrap();
        letter.numbers(d.work.requests.part(0, bytes), requests.iter().flatten().copied());
        let steps = proposal.steps();
        if steps > 0 {
            let bytes = doors::draft::Turn::angles_bytes(chats, steps + 1).unwrap();
            let places = requests.iter().flat_map(|r| (0..steps + 8).map(|i| Pos((r[3] + i) as u32)));
            self.angles.put(letter, d.work.angles.part(0, bytes), places);
        }
    }

    pub fn memory(&self) -> &Memory {
        &self.memory
    }

    /// The pages an order names join their chat; the tables learn of them.
    fn join(&mut self, rows: &Rows, alone: bool, letter: &mut Letter) -> &Chat {
        let Memory { common, window, common_tables, window_tables, draft, .. } = &mut self.memory;
        let line = usize::from(rows.slot.0);
        let slot = &mut self.chats[line];
        if rows.begins {
            // A chat put back in line keeps its number, but can return with entirely different pages.
            self.visits += 1;
            *slot = Some(Chat { no: rows.chat, visit: self.visits, common: Held::default(), window: Held::default(), draft: Held::default() });
        }
        let chat = slot.as_mut().filter(|chat| chat.no == rows.chat).unwrap_or_else(|| panic!("{:?} has not begun in {:?}", rows.chat, rows.slot));
        chat.common.join(&rows.pages.common, common, letter);
        chat.window.join(&rows.pages.window, window, letter);
        if let Some(d) = draft {
            chat.draft.join(&rows.pages.window, &d.window, letter);
        }
        for (tables, held) in [(common_tables, &chat.common), (window_tables, &chat.window)] {
            let line = if alone { tables.lines.len() - 1 } else { line };
            tables.lines[line].show(chat.visit, held, letter);
        }
        chat
    }

    fn write(&mut self, all: &[Rows], letter: &mut Letter) -> Shape {
        let count: usize = all.iter().map(|rows| rows.words.len()).sum();
        assert!((1..=self.memory.pass.max(ROUND) as usize).contains(&count), "an order of {count} rows");
        let alone = all.len() == 1 && count <= GROUP as usize;
        let mut note = Note::default();
        let mut asks = vec![];
        let mut changes = vec![];
        let mut masks = vec![];
        let mut blocks = vec![];
        let mut requests = vec![];
        for rows in all {
            let first = note.word.len() as i32;
            let count = rows.words.len();
            let end = |rows_of_it: usize| Pos(rows.from.0 + rows_of_it as u32);
            let chat = self.join(rows, alone, letter);
            // Rows whose keys and values are there already are read again only because the last one has to say a word: their pages stay as they are.
            let places = |held: &Held, read_only: Pos| (0..count).map(|k| if end(k) < read_only { -1 } else { held.place(end(k)) }).collect::<Vec<_>>();
            note.common.extend(places(&chat.common, rows.pages.common.read_only));
            note.window.extend(places(&chat.window, rows.pages.window.read_only));
            note.word.extend(rows.words.iter().map(|word| desk::pictures::vocabulary(*word).0 as i32));
            match rows.asks {
                Asks::Nobody => (),
                Asks::Last => asks.push(first + count as i32 - 1),
                Asks::All => asks.extend(first..first + count as i32),
            }
            let asked = asks.len() - note.dice.len();
            let line = usize::from(rows.slot.0);
            // A copied chain can cross the eight-bit family mask. Use two
            // consecutive groups and retain draft features for every row.
            // No tree walk or new neural proposal on this pass.
            let wide = rows.asks == Asks::All && count > GROUP as usize;
            assert!(!wide || (all.len() == 1 && count <= 16 && rows.parents.is_empty()));
            if self.draft.is_some() && asked > 0 && !wide {
                let table = if alone { self.chats.len() } else { line };
                let check = if rows.asks == Asks::All { count as i32 } else { 0 };
                let base = end(if check == 0 { count } else { 1 });
                blocks.push([first, check, note.dice.len() as i32, base.0 as i32, table as i32]);
            }
            if rows.asks == Asks::All && !wide {
                // drafts at the same depth lie in different rows but stand at the same place of the chat
                let family = family(count, rows.parents);
                note.places.extend(family.iter().map(|sees| Pos(rows.from.0 + (sees >> 8) as u32)));
                note.group(line, end(count), &family);
            } else {
                note.places.extend((0..count).map(end));
                (0..count).step_by(GROUP as usize).for_each(|k| {
                    let these = (count - k).min(GROUP as usize);
                    note.group(line, end(k + these), &chain(these));
                });
            }
            // the word a row says stands behind the row
            let said = |row: &i32| (rows.draw, Pos(note.places[*row as usize].0 + 1));
            let dice: Vec<_> = asks[asks.len() - asked..].iter().map(said).collect();
            for (i, s) in rows.scores.iter().enumerate() {
                let row = (note.dice.len() + i) as u32;
                let [p, f, r] = s.penalties;
                let penalties = dice::Penalties::new(p, f, r).expect("checked penalties");
                changes.extend(s.changes.iter().map(|c| penalties.change(row, c.word, c.bias, c.prompt, c.count).expect("checked bias")));
                if let Some(bits) = &s.allowed { masks.push((row, bits.as_slice())) }
                if let Some(top) = s.top { requests.push(request(row, top)) }
            }
            note.dice.extend(dice);
        }
        let rows = count as i32;
        let drafts = self.proposal(blocks.len());
        self.requests(letter, drafts, &blocks);
        let scored = !changes.is_empty() || !masks.is_empty() || !requests.is_empty();
        if scored {
            let extra = &self.memory.extra;
            let b = dice::Batch::new(asks.len() as u32, self.sizes.words as u32).expect("asking rows");
            if !changes.is_empty() { b.changes(letter, extra.changes, &changes).expect("ordered scores") }
            if !masks.is_empty() { b.masks(letter, extra.which, extra.allowed, &masks).expect("vocabulary masks") }
            if !requests.is_empty() { b.requests(letter, extra.requests, &requests).expect("ordered requests") }
        }
        let route_for = |route| match route {
            Route::Greedy if !changes.is_empty() || !masks.is_empty() => Route::Bounded,
            other => other,
        };
        let finish = |base| if scored {
            Shape::Scored { base: Box::new(base), changes: changes.len() as i32, masks: masks.len() as i32, logs: requests.len() as i32 }
        } else { base };
        if alone {
            let asks = match all[0].asks {
                Asks::Last if rows == 1 => Asks::All,
                asks => asks,
            };
            let route = note.send(&self.memory.note, &self.angles, true, letter);
            return finish(Shape::Alone { rows, asks, route: route_for(route), drafts });
        }
        let groups = note.length.len() as i32;
        let pass = count > ROUND as usize;
        let mut chats = vec![];
        if pass {
            // In a pass each row sees all rows before it, so there is no place for drafts; and of each chat its rows go through at once, so it has one length.
            assert!(all.iter().all(|rows| rows.asks != Asks::All || rows.words.len() == 1), "drafts in a pass of {count} rows");
            chats = all.iter().map(|chat| {
                let rows = chat.words.len() as i32;
                let gone = (chat.words.len() + chat.left).saturating_sub(WINDOW as usize).min(chat.words.len()) as i32;
                Look { line: chat.slot.0, rows, length: chat.from.0 as i32 + rows, gone }
            }).collect();
            note.length = chats.iter().map(|chat| chat.length).collect();
            (note.starts, note.whose, note.family) = (vec![], vec![], vec![]);
        }
        let route = note.send(&self.memory.sheet, &self.angles, false, letter);
        let route = route_for(route);
        finish(if pass { Shape::Pass { chats, asks, route, drafts } } else { Shape::Groups { rows, groups, asks, route, drafts } })
    }
}

/// For each row of a group the rows of the group it sees, itself among them, as bits 0 to 7, and from bit 8 on how many of the group stand before it in the chat.
fn family(rows: usize, parents: &[u8]) -> Vec<i32> {
    assert!((1..=GROUP as usize).contains(&rows) && (parents.is_empty() || parents.len() == rows - 1), "{rows} rows, parents {parents:?}");
    let mut sees: Vec<i32> = vec![];
    for row in 0..rows {
        let before = match row {
            0 => 0,
            _ if parents.is_empty() => sees[row - 1],
            _ => sees[usize::from(parents[row - 1])],
        };
        sees.push(before | 1 << row);
    }
    sees.into_iter().map(|sees| sees | (sees.count_ones() as i32 - 1) << 8).collect()
}

fn read(prompt: &Prompt) -> Rows<'_> {
    let from = prompt.from.0 as usize;
    Rows {
        chat: prompt.chat,
        slot: prompt.slot,
        begins: prompt.start.is_some(),
        pages: &prompt.pages,
        from: prompt.from,
        words: &prompt.words[from..from + prompt.rows.0 as usize],
        left: prompt.words.len() - from - prompt.rows.0 as usize,
        parents: &[],
        asks: if prompt.last.is_some() { Asks::Last } else { Asks::Nobody },
        scores: prompt.scores.as_slice(),
        draw: prompt.last.unwrap_or(Draw::Greedy),
    }
}

fn write(round: &Round) -> Rows<'_> {
    assert_eq!(round.words.len(), round.rows.0 as usize, "a round's words are its rows");
    Rows {
        chat: round.chat,
        slot: round.slot,
        begins: false,
        pages: &round.pages,
        from: round.from,
        words: &round.words,
        left: 0,
        parents: &round.parents,
        asks: Asks::All,
        scores: &round.scores,
        draw: round.draw,
    }
}

fn request(row: u32, top: u8) -> dice::Request {
    dice::Request::new(row, top, dice::Basis::Full).expect("checked log probability request")
}

impl Part for Share {
    type Shape = Shape;

    fn answer_bytes(&self, shape: &Shape) -> u64 {
        let drafts = shape.drafts();
        match shape {
            Shape::Relay { base, .. } | Shape::Pictures { base, .. } => self.answer_bytes(base),
            Shape::Scored { logs, .. } if *logs > 0 => self.memory.extra.logs.at - self.memory.best.at + 168 * *logs as u64,
            _ if drafts.steps() > 0 => self.memory.best.bytes + doors::draft::Propose::answer_bytes(drafts.chats(), drafts.steps()).unwrap(),
            _ => self.memory.best.bytes,
        }
    }

    fn timed_without_weights(&self) -> bool {
        true // every row goes through every matrix
    }

    fn plan(&self) -> &Plan {
        &self.memory.plan
    }

    fn verification(&self, batching: desk::Batching) -> desk::Batching {
        batching.with_copy_rows(units::Rows(16), units::Rows(8))
    }

    fn page_pools(&self) -> Option<model::PagePools> {
        let pool = |p: &layers::Pool| model::PagePool {
            pages: p.pages,
            planes: p.keys.iter().chain(&p.values).copied().collect(),
        };
        let mut window = pool(&self.memory.window);
        if let Some(d) = &self.memory.draft {
            assert_eq!(window.pages, d.window.pages);
            window.planes.extend(pool(&d.window).planes);
        }
        Some(model::PagePools { common: pool(&self.memory.common), window })
    }

    /// A group that is alone, in every form. The other rounds last so long that launching them one by one costs nothing.
    fn recorded(&self) -> Vec<Shape> {
        let shapes = (1..=GROUP as i32).flat_map(|rows| [Asks::Nobody, Asks::Last, Asks::All].map(|asks| Shape::Alone {
            rows, asks, route: Route::Greedy, drafts: self.proposal(usize::from(asks != Asks::Nobody)),
        }));
        shapes.filter(|shape| !matches!(shape, Shape::Alone { rows: 1, asks: Asks::Last, .. })).collect()
    }

    fn drawing(&self, shape: &Shape) -> Option<(Shape, Option<u32>)> {
        let (base, fixed) = match shape {
            Shape::Scored { base, .. } => (base.as_ref(), false),
            _ => (shape, true),
        };
        let Shape::Alone { rows, asks, drafts, route } = *base else { return None };
        if fixed && route == Route::Greedy { return None }
        let count = if asks == Asks::All { rows as u32 } else { 1 };
        let body = Shape::Alone { rows, asks, drafts, route: Route::Greedy };
        let index = match shape {
            _ if route != Route::Bounded => None,
            Shape::Scored { changes: 0, masks, logs: 0, .. } if *masks == count as i32 => Some(GROUP + count),
            Shape::Scored { .. } => None,
            _ => Some(count),
        };
        Some((body, index))
    }

    /// Several chats that write.
    fn comes_again(&self, shape: &Shape) -> bool {
        matches!(shape, Shape::Groups { rows, asks, .. } if asks.len() == *rows as usize)
    }

    fn draw_steps(&self, shape: &Shape) -> Vec<Step> {
        crate::round::draw_steps(&self.sizes, &self.memory, shape)
    }

    fn others(&self) -> Vec<Shape> {
        let (round, pass) = (ROUND as i32, self.memory.pass as i32);
        let groups = round / GROUP as i32;
        let drafts = if self.draft.is_some() && self.chats.len() >= groups as usize { self.proposal(groups as usize) } else { Proposal::None };
        let mut others = vec![
            Shape::Scored { base: Box::new(Shape::Alone { rows: 1, asks: Asks::All, route: Route::Bounded, drafts: self.proposal(1) }), changes: 1, masks: 1, logs: 1 },
            Shape::Groups { rows: round, groups, asks: (0..round).collect(), route: Route::Bounded, drafts },
            Shape::Groups { rows: round, groups, asks: (0..round).collect(), route: Route::Full, drafts },
        ];
        // All and Last share the same draw for a single asking row.
        for rows in 1..=GROUP as i32 {
            let base = Shape::Alone { rows, asks: Asks::All, route: Route::Bounded, drafts: self.proposal(1) };
            others.push(base.clone());
            others.push(Shape::Scored { base: Box::new(base), changes: 0, masks: rows, logs: 0 });
        }
        if let Some(policy) = &self.draft {
            let n = self.chats.len().min(16);
            let drafts = policy.proposal(n);
            let rows = (drafts.steps() + 1) * n as i32;
            others.push(Shape::Groups { rows, groups: n as i32, asks: (0..rows).collect(), route: Route::Bounded, drafts });
        }
        if pass > round {
            others.push(self.prompt(pass));
        }
        others
    }

    fn shorter(&self, shape: &Shape, rows: u32) -> Option<Shape> {
        (matches!(shape, Shape::Pass { .. }) && (ROUND + 1..shape.rows() as u32).contains(&rows)).then(|| self.prompt(rows as i32))
    }

    fn steps(&self, shape: &Shape) -> Vec<Step> {
        match shape {
            Shape::Relay { base, slice } => {
                let transfer = relay::Transfer::new(slice, self.loan.as_ref().expect("a relay plan"), base.rows(), self.sizes.width, self.memory.mesh.as_ref());
                crate::round::between(&self.sizes, &self.memory, base, Some(transfer))
            }
            _ => steps(&self.sizes, &self.memory, shape),
        }
    }

    fn blank(&self, shape: &Shape, letter: &mut Letter) {
        if let Shape::Scored { base, masks, changes, logs } = shape {
            self.blank(base, letter);
            let extra = &self.memory.extra;
            let b = dice::Batch::new(base.asking().len() as u32, self.sizes.words as u32).unwrap();
            let c = dice::Penalties::new(0., 0., 1.).unwrap().change(0, Word(0), 0., false, 0).unwrap();
            if *changes > 0 { b.changes(letter, extra.changes, &[c]).unwrap() }
            let bits = vec![u64::MAX; (self.sizes.words as usize).div_ceil(64)];
            let rows: Vec<_> = (0..*masks as u32).map(|i| (i, bits.as_slice())).collect();
            b.masks(letter, extra.which, extra.allowed, &rows).unwrap();
            if *logs > 0 { b.requests(letter, extra.requests, &[request(0, 20)]).unwrap() }
            return;
        }
        let rows = shape.rows() as usize;
        let mut note = Note { word: vec![-1; rows], common: vec![-1; rows], window: vec![-1; rows], places: vec![Pos(0); rows], ..Note::default() };
        match shape {
            Shape::Relay { .. } | Shape::Tower(_) | Shape::Pictures { .. } | Shape::Scored { .. } => unreachable!(),
            Shape::Alone { .. } => note.group(0, Pos(rows as u32), &chain(rows)),
            Shape::Groups { groups, .. } => (0..*groups).for_each(|_| note.group(0, Pos(rows as u32 / *groups as u32), &chain(rows / *groups as usize))),
            Shape::Pass { chats, .. } => note.length = chats.iter().map(|chat| chat.length).collect(),
        }
        let draw = match shape.route() {
            Route::Greedy => Draw::Greedy,
            Route::Bounded => Draw::new(1.0, 0.95, 64, 0.0, 0).expect("settings in range"),
            Route::Full => Draw::new(1.0, 1.0, 0, 0.0, 0).expect("settings in range"),
        };
        note.dice = vec![(draw, Pos(1)); shape.asking().len()];
        let drafts = shape.drafts();
        if drafts.chats() > 0 {
            let width = shape.asking().len() as i32 / drafts.chats();
            let requests: Vec<_> = (0..drafts.chats()).map(|i| [i * width, width, i * width, 1, 0]).collect();
            self.requests(letter, drafts, &requests);
        }
        let alone = matches!(shape, Shape::Alone { .. });
        note.send(if alone { &self.memory.note } else { &self.memory.sheet }, &self.angles, alone, letter);
    }

    fn letter(&mut self, order: &Order, letter: &mut Letter) -> Shape {
        // A single-stage desk waits for said. Move the winning branch before any slot
        // changes hands or a new reader copies its prefix. Parents precede children,
        // so moving forward through the path never overwrites a later source.
        for Move { slot, from, to } in self.moves.get_mut().drain(..) {
            let chat = self.chats[usize::from(slot.0)].as_ref().expect("tree without a chat");
            for (pool, held) in [(&self.memory.common, &chat.common), (&self.memory.window, &chat.window)] {
                let row = |all: doors::Spot, pos| {
                    let bytes = all.bytes / pool.slots() as u64;
                    all.part(held.place(pos) as u64 * bytes, bytes)
                };
                for &all in pool.keys.iter().chain(&pool.values) {
                    letter.copy(row(all, to), row(all, from));
                }
            }
        }
        let rows: Vec<_> = match order {
            Order::Read { chunks, .. } => chunks.iter().map(|chunk| match chunk {
                Chunk::Read(prompt) => read(prompt),
                Chunk::Write(round) => write(round),
            }).collect(),
            Order::Write { rounds, .. } => rounds.iter().map(write).collect(),
            Order::Part { work, told_by, .. } if work.len() == 2 => {
                return self.lending(work[told_by.0 as usize].as_ref().expect("this team's part"), letter);
            }
            Order::Part { work, .. } => return crate::eyes::stage(&self.memory, work[0].as_ref().unwrap(), letter),
            Order::Guess { .. } => panic!("Muse has one stage"),
        };
        let base = self.write(&rows, letter);
        crate::eyes::place_order(&self.memory, order, base, letter)
    }

    fn said(&self, order: &Order, answer: &[u8]) -> Result<Vec<Said>, String> {
        // who asked, with how many rows; a round that writes has its drafts checked
        let writing = |round: &Round| (round.words.len(), round.scores.first().and_then(|s| s.top));
        let asked: Vec<_> = match order {
            Order::Write { rounds, .. } => rounds.iter().map(|r| (writing(r), Some(r))).collect(),
            Order::Read { chunks, .. } => chunks.iter().filter_map(|chunk| match chunk {
                Chunk::Read(p) => p.last.map(|_| ((1, p.scores.as_ref().and_then(|s| s.top)), None)),
                Chunk::Write(r) => Some((writing(r), Some(r))),
            }).collect(),
            Order::Part { work, out: Some(no), .. } => work.iter().flatten().filter_map(|w| {
                let p = &w.chunk;
                (p.no == *no && p.last.is_some()).then(|| ((1, p.scores.as_ref().and_then(|s| s.top)), None))
            }).collect(),
            Order::Part { out: None, .. } | Order::Guess { .. } => vec![],
        };
        let mut total = 0;
        let mut requests = vec![];
        for &((rows, top), _) in &asked {
            if let Some(n) = top { requests.extend((total..total + rows).map(|i| request(i as u32, n))) }
            total += rows;
        }
        let mut logs = if requests.is_empty() { vec![] } else {
            let batch = dice::Batch::new(total as u32, self.sizes.words as u32)?;
            let data = answer.get((self.memory.extra.logs.at - self.memory.best.at) as usize..).ok_or("missing log probabilities")?;
            batch.logprobs(data, &batch.words(answer)?, &requests)?
        }.into_iter();
        let mut answers = numbers(answer);
        let wide = matches!(order, Order::Write { rounds, .. } if rounds.len() == 1 && rounds[0].rows.0 > GROUP);
        let proposal = if wide { Proposal::None } else { self.proposal(asked.len()) };
        let mut moves = vec![];
        let said = asked.into_iter().enumerate().map(|(index, ((rows, top), round))| {
            let best = (0..rows).map(|_| match answers.next() {
                None => Err(format!("{} bytes are too few for the words of {:?}", answer.len(), order.piece())),
                Some(word) if word < 0 => Err("the scores of a row are no numbers".to_string()),
                Some(word) if word >= self.sizes.words => Err(format!("word {word} outside a vocabulary of {}", self.sizes.words)),
                Some(word) => Ok(Word(word as u32)),
            }).collect::<Result<Vec<_>, _>>()?;
            let mut chosen = top.map(|_| Vec::new());
            let mut selected = 0;
            let mut words = vec![];
            for row in 0..rows {
                let item = top.map(|_| logs.next().expect("one result per request"));
                if row != 0 {
                    let r = round.unwrap();
                    let parent = r.parents.get(row - 1).map_or(row - 1, |&p| usize::from(p));
                    if parent != selected || r.words[row] != best[selected] { continue }
                    // Compact the same branch whose scores we return.
                    if self.draft.is_none() && row != words.len() {
                        let place = |i: usize| Pos(r.from.0 + i as u32);
                        moves.push(Move { slot: r.slot, from: place(row), to: place(words.len()) });
                    }
                    selected = row;
                }
                words.push(best[row]);
                if let (Some(out), Some(item)) = (&mut chosen, item) {
                    let log = |l: dice::Log| Log::new(l.word, l.logprob);
                    out.push(Logs { drawn: log(item.drawn)?, top: item.top.into_iter().map(log).collect::<Result<_, _>>()? });
                }
            }
            let drafts = proposal.read(answer, index, *words.last().expect("an answer has a word"))?;
            Ok(Said { words, logs: chosen, drafts })
        }).collect::<Result<_, String>>()?;
        self.moves.set(moves);
        Ok(said)
    }
}

#[cfg(test)]
mod copies {
    use super::*;
    use model::{Family, Wishes};
    use units::{ChunkNo, PageNo, PieceNo, RoundNo, Rows as Count};

    #[test]
    #[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
    fn two_groups_keep_every_layer() {
        let pack = pack::Pack::open(concat!(env!("PACKS"), "/tp1/rank0.hpk")).unwrap();
        let model = crate::Muse::read(&[pack.head()]).unwrap();
        let mut fit = model.fit(32 << 30, &Wishes { chats: Some(1), ..Default::default() }).unwrap();
        let part = &mut fit.parts[0];
        let pages = desk::Pages { add: vec![PageNo(0), PageNo(1)], ..Default::default() };
        let read = Order::Read {
            piece: PieceNo(1),
            chunks: vec![Chunk::Read(Prompt {
                pictures: Default::default(),
                words: [Word(1)].into(),
                no: ChunkNo(1),
                chat: ChatNo(1),
                slot: SlotNo(0),
                start: Some(desk::Start::Empty),
                from: Pos(0),
                rows: Count(1),
                last: Some(Draw::Greedy),
                scores: None,
                depth: desk::Depth::All,
                save: None,
                pages: Tables { common: pages.clone(), window: pages },
            })],
        };
        let mut bytes = vec![0; part.plan().letter as usize];
        part.letter(&read, &mut Letter::new(&mut bytes));
        for n in 9..=16 {
            let order = Order::Write {
                piece: PieceNo(2),
                rounds: vec![Round {
                    words: (1..=n).map(Word).collect(),
                    parents: vec![],
                    no: RoundNo(1),
                    chat: ChatNo(1),
                    slot: SlotNo(0),
                    from: Pos(1),
                    rows: Count(n),
                    draw: Draw::Greedy,
                    scores: vec![],
                    pages: Tables::default(),
                    beside_prompt: false,
                }],
            };
            let shape = part.letter(&order, &mut Letter::new(&mut bytes));
            assert!(matches!(shape, Shape::Groups { groups: 2, drafts: Proposal::None, .. }));
            let steps = part.steps(&shape);
            assert_eq!(steps.iter().filter(|s| matches!(s, Step::Run(doors::Launch::DraftRemember(_)))).count(), 5);
            let answer = (2..=n + 1).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
            assert_eq!(part.said(&order, &answer).unwrap()[0].words.len(), n as usize);
        }
        let (_, planes) = fit.store(512 << 20).unwrap();
        assert_eq!(planes[0].common.planes.len(), 26);
        assert_eq!(planes[0].window.planes.len(), 88);
    }
}
