// SPDX-License-Identifier: Apache-2.0
//! The body ends at the capped head. When a drafter follows, it must see
//! the final sampled words, including all per-request changes.
use card::{Card, Done, Orders, Queue, Round};
use doors::{Ground, Kernels, Launch, On, Spot};
use model::{Part, Step};
use std::collections::HashMap;

struct Body<'id> {
    layers: Round<'id>,
    after: Option<Round<'id>>,
    reply: Option<doors::links::Receipt>,
}

pub struct Graphs<'id, S> {
    bodies: HashMap<S, Body<'id>>,
    draws: HashMap<u32, Round<'id>>,
    shelf: Shelf<S>,
    lists: Lists,
}

/// The rounds that were recorded while the server runs: which are there, and which gives way when there is no room for another.
struct Shelf<S> {
    /// Orders so far.
    turns: u64,
    /// The turn in which each was last asked for.
    used: HashMap<S, u64>,
    /// How often a shape has come that has no recording yet but is worth one.
    seen: HashMap<S, u32>,
}

#[derive(Debug, PartialEq)]
enum Place<S> {
    Free,
    /// This one has rested long enough to go.
    Instead(S),
    No,
}

/// A shape is recorded when it has come so often. The driver needs a few milliseconds for it, in which the card is at work on that very round.
const OFTEN: u32 = 3;
/// About as many shapes as a server at work has in a minute. MEASURED for Muse on four V100s: 1.8 MiB of a card for each (222 MiB for four minutes of sixteen chats).
const KEPT: usize = 128;
/// So much of the card stays free whatever is recorded: the driver lays its own things there, and without room it refuses the next recording.
const LEFT: u64 = 96 << 20;
/// A recording that was not asked for in so many orders gives way. One that is in use never does, or two that take turns would drive each other out.
const RESTED: u64 = 2048;
/// Shapes that are counted at one time. Most never come again.
const COUNTED: usize = 4096;

impl<S: Eq + std::hash::Hash + Clone> Shelf<S> {
    fn new() -> Self {
        Self { turns: 0, used: HashMap::new(), seen: HashMap::new() }
    }

    /// A round of this shape has been put in line. Is it time to record it?
    fn came(&mut self, shape: &S) -> bool {
        self.turns += 1;
        if let Some(used) = self.used.get_mut(shape) {
            *used = self.turns;
            return false;
        }
        if self.seen.len() == COUNTED {
            self.seen.clear();
        }
        let times = self.seen.entry(shape.clone()).or_insert(0);
        *times += 1;
        *times >= OFTEN
    }

    /// Where another recording can go while so many bytes of the card are free.
    fn place(&self, free: u64) -> Place<S> {
        if self.used.len() < KEPT && free >= LEFT {
            return Place::Free;
        }
        match self.used.iter().min_by_key(|(_, used)| **used) {
            Some((shape, used)) if self.turns - used > RESTED => Place::Instead(shape.clone()),
            _ => Place::No,
        }
    }

    fn keep(&mut self, shape: &S) {
        self.seen.remove(shape);
        self.used.insert(shape.clone(), self.turns);
    }
}
/// Room on the card for the lists of rounds that are recorded while the server runs. One has 40 to 80 KB.
pub const LEARNED: u64 = 8 << 20;

pub fn put<'id>(kernels: &Kernels, ground: &Ground<'id>, on: &impl Orders<'id>, step: &Step) -> Done {
    match step {
        // A launch goes through the door's own library, so no call of ours shows that it waits for room in the queue.
        Step::Run(launch) => card::stands::inside(launch.name(), || kernels.launch(on, ground, launch)),
        Step::Copy { to, from } => on.copy(ground.place(*to)?, ground.place(*from)?),
    }
}

/// A round as the card gets it, before it is recorded.
struct Written {
    layers: Vec<Step>,
    after: Vec<Step>,
    reply: Option<doors::links::Receipt>,
}

/// The recorded rounds, with launches that follow each other joined to walks where the kernels know how, and what the card must have for that.
pub struct Joined<S> {
    rounds: Vec<(S, Written)>,
    lists: Lists,
}

/// The lists of all walks, one behind the other; one that several rounds have is there once. In front the numbers that the blocks of a walk meet at: one walk
/// after the other goes through the queue, and each leaves them zero.
struct Lists {
    at: u64,
    bytes: Vec<u8>,
    known: HashMap<Vec<u8>, Spot>,
    /// So many of the bytes lie on the card.
    laid: usize,
    /// So many can.
    room: usize,
}

const COUNTS: u64 = 1024;

impl Lists {
    fn walk(&mut self, mut joined: doors::Joined) -> Launch {
        let (at, bytes) = (self.at, &mut self.bytes);
        bytes.resize(bytes.len().max(COUNTS as usize), 0);
        let list = *self.known.entry(std::mem::take(&mut joined.list)).or_insert_with_key(|list| {
            let spot = Spot { on: On::Here, at: at + bytes.len() as u64, bytes: list.len() as u64 };
            bytes.extend(list);
            spot
        });
        joined.launch(list, Spot { on: On::Here, at, bytes: COUNTS })
    }

    /// Puts what is new on its way to the card, behind everything that is in line.
    fn lay<'id>(&mut self, queue: &Queue<'id>, ground: &Ground<'id>) -> Done {
        // The driver takes pieces of this size along with the order; for larger ones the host would wait until the card has come to them.
        const PIECE: usize = 32 << 10;
        for piece in self.bytes[self.laid..].chunks(PIECE) {
            let to = Spot { on: On::Here, at: self.at + self.laid as u64, bytes: piece.len() as u64 };
            queue.write(ground.place(to)?, piece.to_vec().leak())?;
            self.laid += piece.len();
        }
        Ok(())
    }
}

/// One launch alone gains nothing in a walk.
const WORTH: usize = 2;

fn join(kernels: &Kernels, ground: &Ground, steps: &[Step], lists: &mut Lists) -> Done<Vec<Step>> {
    let mut out = vec![];
    let mut rest = steps;
    while let Some((first, behind)) = rest.split_first() {
        let launches: Vec<Launch> = rest.iter().map_while(|step| if let Step::Run(launch) = step { Some(*launch) } else { None }).collect();
        match kernels.join(ground, &launches)?.filter(|joined| joined.launches >= WORTH) {
            Some(joined) => {
                rest = &rest[joined.launches..];
                out.push(lists.walk(joined).into());
            }
            None => {
                out.push(*first);
                rest = behind;
            }
        }
    }
    Ok(out)
}

impl<S> Joined<S> {
    /// The most that the lists of this part's rounds can have.
    pub fn most(part: &impl Part<Shape = S>) -> u64 {
        COUNTS + part.recorded().iter().map(|shape| Kernels::list_bytes(part.steps(shape).len())).sum::<u64>()
    }

    /// `at`: where in the card's block the lists will lie.
    pub fn of(kernels: &Kernels, ground: &Ground, part: &impl Part<Shape = S>, at: u64) -> Done<Self> {
        let mut lists = Lists { at, bytes: vec![], known: HashMap::new(), laid: 0, room: 0 };
        let write = |shape: S| {
            let mut steps = part.steps(&shape);
            let reply = split_reply(&mut steps);
            let head = steps.iter().position(|s| matches!(s, Step::Run(Launch::HeadCapped(_))));
            // The winner of a local head is not the winner of the whole
            // vocabulary. Complete the greedy choice here, before any draw
            // can replace it and before the draft reads the accepted words.
            let (layers, after) = steps.split_at(head.map_or(steps.len(), |i| {
                i + 1 + usize::from(matches!(steps.get(i + 1), Some(Step::Run(Launch::LinksBest(_)))))
            }));
            let (layers, after) = (join(kernels, ground, layers, &mut lists)?, join(kernels, ground, after, &mut lists)?);
            Ok((shape, Written { layers, after, reply }))
        };
        let rounds = part.recorded().into_iter().map(write).collect::<Done<_>>()?;
        Ok(Self { rounds, lists })
    }

    /// So many bytes the card must have at the place that was named, with room for the rounds that are recorded later; 0 if nothing was joined.
    pub fn room(&mut self) -> u64 {
        let taken = self.lists.bytes.len() as u64;
        let room = if taken == 0 { 0 } else { (taken + LEARNED).next_multiple_of(card::Sort::Card.page()) };
        self.lists.room = room as usize;
        room
    }
}

impl<'id, S: Eq + std::hash::Hash + Clone> Graphs<'id, S> {
    pub fn record(card: &Card<'id>, queue: &Queue<'id>, kernels: &Kernels, ground: &Ground<'id>, part: &impl Part<Shape = S>, mut joined: Joined<S>) -> Done<Self> {
        joined.lists.lay(queue, ground)?;
        let record = |steps: &[Step]| card.record(0, |lane| steps.iter().try_for_each(|s| put(kernels, ground, &lane, s)));
        let mut bodies = HashMap::new();
        let mut draws = HashMap::new();
        for (shape, Written { layers, after, reply }) in joined.rounds {
            // Another card of the group has something to do then.
            if layers.is_empty() && after.is_empty() && reply.is_none() {
                continue;
            }
            let layers = record(&layers)?;
            let after = if after.is_empty() { None } else { Some(record(&after)?) };
            bodies.insert(shape, Body { layers, after, reply });
        }
        for shape in part.others() {
            if let Some((key, Some(index))) = part.drawing(&shape) {
                assert!(bodies.contains_key(&key));
                draws.insert(index, record(&part.draw_steps(&shape))?);
            }
        }
        Ok(Self { bodies, draws, shelf: Shelf::new(), lists: joined.lists })
    }

    /// A round of this shape has been put in line. One that comes again and again is recorded, so that the host puts it in line at once and no launch waits for it.
    pub fn learn(&mut self, card: &Card<'id>, queue: &Queue<'id>, kernels: &Kernels, ground: &Ground<'id>, part: &impl Part<Shape = S>, shape: &S) -> Done {
        if part.comes_again(shape) && self.shelf.came(shape) { self.keep(card, queue, kernels, ground, part, shape) } else { Ok(()) }
    }

    /// Records this shape now, if it is worth it, has no recording, and there is room.
    pub fn keep(&mut self, card: &Card<'id>, queue: &Queue<'id>, kernels: &Kernels, ground: &Ground<'id>, part: &impl Part<Shape = S>, shape: &S) -> Done {
        if self.bodies.contains_key(shape) || !part.comes_again(shape) {
            return Ok(());
        }
        match self.shelf.place(card.room()?.0) {
            Place::Free => {}
            Place::Instead(rested) => {
                self.shelf.used.remove(&rested);
                card.forget(self.bodies.remove(&rested).expect("a round that was recorded later").layers)?;
            }
            Place::No => return Ok(()),
        }
        let mut steps = part.steps(shape);
        let reply = split_reply(&mut steps);
        if self.lists.bytes.len() as u64 + Kernels::list_bytes(steps.len()) <= self.lists.room as u64 {
            steps = join(kernels, ground, &steps, &mut self.lists)?;
            self.lists.lay(queue, ground)?;
        }
        let layers = card.record(0, |lane| steps.iter().try_for_each(|s| put(kernels, ground, &lane, s)))?;
        self.bodies.insert(shape.clone(), Body { layers, after: None, reply });
        self.shelf.keep(shape);
        Ok(())
    }

    /// Upstream ranks need not wait on the main queue for the last
    /// board to draw. Return the terminal receive to the second queue.
    pub(crate) fn turn(
        &self,
        part: &impl Part<Shape = S>,
        queue: &Queue<'id>,
        kernels: &Kernels,
        ground: &Ground<'id>,
        shape: &S,
    ) -> Done<Option<doors::links::Receipt>> {
        if let Some(body) = self.bodies.get(shape) {
            queue.run(&body.layers)?;
            if let Some(after) = &body.after {
                queue.run(after)?;
            }
            return Ok(body.reply);
        }
        let mut steps = part.steps(shape);
        let reply = split_reply(&mut steps);
        for step in &steps {
            put(kernels, ground, queue, step)?;
        }
        Ok(reply)
    }

    pub fn run(
        &self,
        part: &impl Part<Shape = S>,
        queue: &Queue<'id>,
        kernels: &Kernels,
        ground: &Ground<'id>,
        shape: &S,
    ) -> Done {
        let launch = |steps: Vec<Step>| steps.iter().try_for_each(|s| put(kernels, ground, queue, s));
        let body = if let Some(body) = self.bodies.get(shape) {
            queue.run(&body.layers)?;
            body
        } else if let Some((key, draw)) = part.drawing(shape) {
            let body = &self.bodies[&key];
            queue.run(&body.layers)?;
            match draw {
                Some(index) => queue.run(&self.draws[&index])?,
                None => launch(part.draw_steps(shape))?,
            }
            body
        } else {
            return launch(part.steps(shape));
        };
        if let Some(after) = &body.after {
            queue.run(after)?
        }
        if let Some(reply) = body.reply {
            put(kernels, ground, queue, &reply.into())?;
        }
        Ok(())
    }
}

pub(crate) fn split_reply(steps: &mut Vec<Step>) -> Option<doors::links::Receipt> {
    if let Some(Step::Run(Launch::LinksReceipt(d))) = steps.last().copied()
        && d.send == 0
    {
        steps.pop();
        Some(d)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOM: u64 = LEFT + 1;

    #[test]
    fn a_shape_is_recorded_the_third_time() {
        let mut shelf = Shelf::new();
        assert_eq!([7, 8, 7, 7].map(|shape| shelf.came(&shape)), [false, false, false, true]);
        shelf.keep(&7);
        assert!(!shelf.came(&7), "it has a recording");
    }

    #[test]
    fn a_full_card_takes_no_more_and_what_is_in_use_stays() {
        let mut shelf = Shelf::new();
        assert_eq!(shelf.place(ROOM), Place::Free);
        assert_eq!(shelf.place(LEFT - 1), Place::No, "nothing is there that could go");
        for shape in 0..KEPT {
            assert_eq!(shelf.place(ROOM), Place::Free);
            shelf.keep(&shape);
        }
        assert_eq!(shelf.place(ROOM), Place::No, "all were asked for just now");
        // All but the fifth are asked for again and again.
        for turn in 0..RESTED as usize {
            shelf.came(&(turn % KEPT + usize::from(turn % KEPT == 5)));
        }
        assert_eq!(shelf.place(ROOM), Place::No, "it has rested for exactly so many orders");
        shelf.came(&0);
        assert_eq!(shelf.place(ROOM), Place::Instead(5));
        assert_eq!(shelf.place(0), Place::Instead(5));
    }

    #[test]
    fn shapes_that_never_come_again_take_no_memory_for_ever() {
        let mut shelf = Shelf::new();
        for shape in 0..10 * COUNTED {
            assert!(!shelf.came(&shape));
        }
        assert!(shelf.seen.len() <= COUNTED);
    }
}
