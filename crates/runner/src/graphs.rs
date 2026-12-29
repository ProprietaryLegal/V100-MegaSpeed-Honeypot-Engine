// SPDX-License-Identifier: Apache-2.0
//! The body ends at the capped head. When a drafter follows, it must see
//! the final sampled words, including all per-request changes.
use card::{Card, Done, Fault, Fill, Orders, Queue, Round};
use doors::{Ground, Kernels, Launch, On, Spot};
use model::{Letter, Part, Step};
use std::collections::HashMap;
use std::sync::Arc;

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
    /// So much of the lists' room is taken by rounds that were recorded at the start.
    begun: u64,
    passing: Passing<S>,
}

/// The rounds that were recorded while the server runs: which are there, and which gives way when there is no room for another.
struct Shelf<S> {
    /// So many may be there: `KEPT`, or fewer when the card had no room for another.
    most: usize,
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

/// A shape is recorded when it has come so often. The driver needs a millisecond for it and now and then more than ten, in which the card is at work on that very
/// round and the host stands.
const OFTEN: u32 = 3;
/// It saves about five microseconds for each step of the round, so one that is few steps once it is joined has to come so many times, divided by its steps.
/// MEASURED for Nano on four V100s, 2026-12-29: eight steps in line in 43 us, their recording in 8, and the recording made in 1 ms, at times in 4 to 26.
const PAID: u32 = 1000;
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
        Self { most: KEPT, turns: 0, used: HashMap::new(), seen: HashMap::new() }
    }

    /// A round of this shape has been put in line. Is it time to record it, if it is to come so often first?
    fn came(&mut self, shape: &S, often: u32) -> bool {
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
        *times >= often
    }

    /// Where another recording can go. `free` asks the card how many of its bytes are free, which can take the driver milliseconds. Only recordings take from them
    /// while the server runs, so a card that had no room for another is not asked again.
    fn place(&mut self, free: impl FnOnce() -> Done<u64>) -> Done<Place<S>> {
        if self.used.len() < self.most {
            if free()? >= LEFT {
                return Ok(Place::Free);
            }
            self.most = self.used.len();
        }
        Ok(match self.used.iter().min_by_key(|(_, used)| **used) {
            Some((shape, used)) if self.turns - used > RESTED => Place::Instead(shape.clone()),
            _ => Place::No,
        })
    }

    fn keep(&mut self, shape: &S) {
        self.seen.remove(shape);
        self.used.insert(shape.clone(), self.turns);
    }

    /// All that are there, which all go.
    fn all(&mut self) -> Vec<S> {
        self.used.drain().map(|(shape, _)| shape).collect()
    }
}
/// Room on the card for the lists of rounds that are recorded while the server runs. One has 40 to 80 KB.
const LEARNED: u64 = 6 << 20;
/// And for those of rounds without a recording.
const LOOSE: u64 = 2 << 20;
/// So many bytes more a letter must hold than the family says: the lists of one round.
pub const LISTS: u64 = 1 << 20;

/// Rounds of several rows that have no recording: their launches, joined all the same. A walk is up to three times faster than the launches it stands for, and for some
/// families its last digits are others, so a round must not go one way the first time and the other way the third. The lists travel with the letter of the first round
/// that needs them. When there is no room for another, all are forgotten and the first place is written anew, behind every round in line.
struct Passing<S> {
    lists: Lists,
    rounds: HashMap<S, (Vec<Piece>, Vec<Step>)>,
}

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
    new: New,
}

/// A walk's list, and where it is to lie on the card.
type New = Vec<(Spot, Arc<[u8]>)>;

/// The lists of walks, one behind the other in a part of the card; one that several rounds have is there once. In front the numbers that the blocks of a walk meet at:
/// one walk after the other goes through the queue, and each leaves them zero.
struct Lists {
    at: u64,
    room: u64,
    /// Up to here, the numbers in front among them.
    taken: u64,
    known: HashMap<Arc<[u8]>, Spot>,
}

const COUNTS: u64 = 1024;

impl Lists {
    fn new(at: u64, room: u64) -> Self {
        Lists { at, room, taken: COUNTS, known: HashMap::new() }
    }

    fn counts(&self) -> Spot {
        Spot { on: On::Here, at: self.at, bytes: COUNTS }
    }

    /// Takes room for those of these lists that are not there yet, and says where each is to lie. None if there is too little, and then nothing is taken.
    fn take<'a>(&mut self, lists: impl Iterator<Item = &'a Arc<[u8]>>) -> Option<New> {
        let (mut taken, mut new) = (self.taken, New::new());
        for list in lists {
            if !self.known.contains_key(list) && !new.iter().any(|(_, other)| other == list) {
                let bytes = list.len() as u64;
                new.push((Spot { on: On::Here, at: self.at + taken, bytes }, list.clone()));
                taken += bytes;
            }
        }
        if !new.is_empty() && taken > self.room {
            return None;
        }
        self.taken = taken;
        self.known.extend(new.iter().map(|(spot, list)| (list.clone(), *spot)));
        Some(new)
    }

    /// The steps with every walk's list in its place, and the lists that have to be brought there first. None if there is no room for them.
    fn place(&mut self, pieces: &[Piece]) -> Option<(Vec<Step>, New)> {
        let new = self.take(pieces.iter().filter_map(|piece| if let Piece::Walk(_, list) = piece { Some(list) } else { None }))?;
        let steps = pieces.iter().map(|piece| match piece {
            Piece::Step(step) => *step,
            Piece::Walk(joined, list) => joined.launch(self.known[list], self.counts()).into(),
        });
        Some((steps.collect(), new))
    }

    /// Forgets what lies behind this place.
    fn back_to(&mut self, taken: u64) {
        self.taken = taken;
        self.known.retain(|_, spot| spot.at < self.at + taken);
    }
}

/// One launch alone gains nothing in a walk.
const WORTH: usize = 2;

enum Piece {
    Step(Step),
    /// And its list.
    Walk(doors::Joined, Arc<[u8]>),
}

/// The steps with launches that follow each other joined to walks where the kernels know how.
fn join(kernels: &Kernels, ground: &Ground, steps: &[Step]) -> Done<Vec<Piece>> {
    let mut out = vec![];
    for block in steps.chunk_by(|a, b| matches!((a, b), (Step::Run(_), Step::Run(_)))) {
        let launches: Vec<Launch> = block.iter().filter_map(|step| if let Step::Run(launch) = step { Some(*launch) } else { None }).collect();
        if launches.is_empty() {
            out.extend(block.iter().copied().map(Piece::Step));
        }
        out.extend(kernels.joins(ground, &launches, WORTH)?.into_iter().map(|piece| match piece {
            doors::Piece::Launch(at) => Piece::Step(launches[at].into()),
            doors::Piece::Walk(mut joined) => {
                let list = std::mem::take(&mut joined.list).into();
                Piece::Walk(joined, list)
            }
        }));
    }
    Ok(out)
}

impl<S> Joined<S> {
    /// The most that the lists of this part's rounds can have, with those that come later.
    pub fn most(part: &impl Part<Shape = S>) -> u64 {
        COUNTS + part.recorded().iter().map(|shape| Kernels::list_bytes(part.steps(shape).len())).sum::<u64>() + LEARNED + LOOSE
    }

    /// `at`: where in the card's block the lists will lie.
    pub fn of(kernels: &Kernels, ground: &Ground, part: &impl Part<Shape = S>, at: u64) -> Done<Self> {
        // How much room there is, `room` says when it is known what they take.
        let (mut lists, mut new) = (Lists::new(at, u64::MAX), New::new());
        let mut place = |steps: &[Step]| {
            let (steps, more) = lists.place(&join(kernels, ground, steps)?).expect("room without an end");
            new.extend(more);
            Ok(steps)
        };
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
            let (layers, after) = (place(layers)?, place(after)?);
            Ok((shape, Written { layers, after, reply }))
        };
        let rounds = part.recorded().into_iter().map(write).collect::<Done<_>>()?;
        Ok(Self { rounds, lists, new })
    }

    /// So many bytes the card must have at the place that was named, with room for the rounds that come later; 0 if nothing was joined.
    pub fn room(&mut self) -> u64 {
        let room = if self.new.is_empty() { 0 } else { (self.lists.taken + LEARNED + LOOSE).next_multiple_of(card::Sort::Card.page()) };
        self.lists.room = room.saturating_sub(LOOSE);
        room
    }
}

impl<'id, S: Eq + std::hash::Hash + Clone> Graphs<'id, S> {
    pub fn record(card: &Card<'id>, queue: &Queue<'id>, kernels: &Kernels, ground: &Ground<'id>, part: &impl Part<Shape = S>, joined: Joined<S>) -> Done<Self> {
        let Joined { rounds, lists, new } = joined;
        let passing = Lists::new(lists.at + lists.room, if lists.room == 0 { 0 } else { LOOSE });
        if lists.room > 0 {
            for counts in [lists.counts(), passing.counts()] {
                queue.fill(ground.place(counts)?, Fill::Bytes(0))?;
            }
        }
        for (to, list) in new {
            // The driver takes pieces of this size along with the order; for larger ones the host would wait until the card has come to them.
            const PIECE: usize = 32 << 10;
            for (k, piece) in list.chunks(PIECE).enumerate() {
                queue.write(ground.place(to.part((k * PIECE) as u64, piece.len() as u64))?, piece.to_vec().leak())?;
            }
        }
        let record = |steps: &[Step]| card.record(0, |lane| steps.iter().try_for_each(|s| put(kernels, ground, &lane, s)));
        let mut bodies = HashMap::new();
        let mut draws = HashMap::new();
        for (shape, Written { layers, after, reply }) in rounds {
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
        Ok(Self { bodies, draws, shelf: Shelf::new(), begun: lists.taken, lists, passing: Passing { lists: passing, rounds: HashMap::new() } })
    }

    /// Called with the letter of a round of several rows, before it goes: whatever a round of this shape needs on the card is there or travels with it.
    pub fn ready(&mut self, kernels: &Kernels, ground: &Ground<'id>, part: &impl Part<Shape = S>, shape: &S, letter: &mut Letter) -> Done {
        if self.bodies.contains_key(shape) || self.passing.rounds.contains_key(shape) || !part.comes_again(shape) {
            return Ok(());
        }
        let steps = part.steps(shape);
        // Another card of the group has something to do then.
        if steps.is_empty() {
            return Ok(());
        }
        let pieces = if self.lists.room == 0 { steps.into_iter().map(Piece::Step).collect() } else { join(kernels, ground, &steps)? };
        let Passing { lists, rounds } = &mut self.passing;
        let placed = if rounds.len() < KEPT { lists.place(&pieces) } else { None };
        let (steps, new) = match placed {
            Some(placed) => placed,
            None => {
                rounds.clear();
                lists.back_to(COUNTS);
                lists.place(&pieces).ok_or_else(|| Fault::refused("the lists of one round need more room than all have"))?
            }
        };
        for (to, list) in new {
            letter.put(to).copy_from_slice(&list);
        }
        rounds.insert(shape.clone(), (pieces, steps));
        Ok(())
    }

    /// A round of this shape has been put in line. One that comes again and again is recorded, so that the host puts it in line at once and no launch waits for it.
    pub fn learn(&mut self, card: &Card<'id>, queue: &Queue<'id>, kernels: &Kernels, ground: &Ground<'id>, part: &impl Part<Shape = S>, shape: &S) -> Done {
        let often = self.passing.rounds.get(shape).map_or(OFTEN, |(_, steps)| OFTEN.max(PAID / steps.len() as u32));
        if part.comes_again(shape) && self.shelf.came(shape, often) { self.keep(card, queue, kernels, ground, shape) } else { Ok(()) }
    }

    /// Records this shape now, if it has no recording and there is room. `ready` has been called for it, and its lists are on their way to the card.
    pub fn keep(&mut self, card: &Card<'id>, queue: &Queue<'id>, kernels: &Kernels, ground: &Ground<'id>, shape: &S) -> Done {
        let Some((pieces, _)) = self.passing.rounds.get(shape) else { return Ok(()) };
        let mut place = self.shelf.place(|| Ok(card.room()?.0))?;
        if place == Place::No {
            return Ok(());
        }
        let (mut steps, new) = match self.lists.place(pieces) {
            Some(placed) => placed,
            None => {
                // The lists lie one behind the other, so their room comes back only as a whole: all rounds that were recorded since the start give way.
                for shape in self.shelf.all() {
                    card.forget(self.bodies.remove(&shape).expect("a round that was recorded later").layers)?;
                }
                self.lists.back_to(self.begun);
                place = Place::Free;
                self.lists.place(pieces).ok_or_else(|| Fault::refused("the lists of one round need more room than all have"))?
            }
        };
        for (to, list) in new {
            queue.copy(ground.place(to)?, ground.place(self.passing.lists.known[&list])?)?;
        }
        if let Place::Instead(rested) = place {
            self.shelf.used.remove(&rested);
            card.forget(self.bodies.remove(&rested).expect("a round that was recorded later").layers)?;
        }
        let reply = split_reply(&mut steps);
        let layers = card.record(0, |lane| steps.iter().try_for_each(|s| put(kernels, ground, &lane, s)))?;
        self.bodies.insert(shape.clone(), Body { layers, after: None, reply });
        self.shelf.keep(shape);
        self.passing.rounds.remove(shape);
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
        } else if let Some((_, steps)) = self.passing.rounds.get(shape) {
            return steps.iter().try_for_each(|s| put(kernels, ground, queue, s));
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

    #[test]
    fn a_shape_is_recorded_when_it_has_come_often_enough() {
        let mut shelf = Shelf::new();
        assert_eq!([7, 8, 7, 7].map(|shape| shelf.came(&shape, 3)), [false, false, false, true]);
        shelf.keep(&7);
        assert!(!shelf.came(&7, 3), "it has a recording");
        assert!((2..125).all(|_| !shelf.came(&8, 125)));
        assert!(shelf.came(&8, 125));
    }

    #[test]
    fn a_full_card_takes_no_more_and_what_is_in_use_stays() {
        let mut shelf = Shelf::new();
        let place = |shelf: &mut Shelf<usize>| shelf.place(|| Ok(LEFT)).unwrap();
        for shape in 0..KEPT {
            assert_eq!(place(&mut shelf), Place::Free);
            shelf.keep(&shape);
        }
        assert_eq!(place(&mut shelf), Place::No, "all were asked for just now");
        // All but the fifth are asked for again and again.
        for turn in 0..RESTED as usize {
            shelf.came(&(turn % KEPT + usize::from(turn % KEPT == 5)), OFTEN);
        }
        assert_eq!(place(&mut shelf), Place::No, "it has rested for exactly so many orders");
        shelf.came(&0, OFTEN);
        assert_eq!(place(&mut shelf), Place::Instead(5));
    }

    #[test]
    fn a_card_without_room_is_asked_once() {
        let (mut shelf, mut asked) = (Shelf::new(), 0);
        let mut place = |shelf: &mut Shelf<usize>, free: u64| {
            shelf.place(|| {
                asked += 1;
                Ok(free)
            })
        };
        assert_eq!(place(&mut shelf, LEFT).unwrap(), Place::Free);
        shelf.keep(&0);
        for _ in 0..3 {
            assert_eq!(place(&mut shelf, LEFT - 1).unwrap(), Place::No);
        }
        // All are forgotten: as many as were there have room again.
        assert_eq!(shelf.all(), [0]);
        assert_eq!(place(&mut shelf, LEFT).unwrap(), Place::Free);
        assert_eq!(asked, 3);
    }

    /// Room for the 1,024 bytes in front and 300 more, from byte 4,096 on.
    #[test]
    fn a_list_lies_there_once_and_the_room_comes_back_as_a_whole() {
        let list = |byte: u8, bytes: usize| -> Arc<[u8]> { vec![byte; bytes].into() };
        let places = |new: Option<New>| new.map(|new| new.iter().map(|(spot, list)| (spot.at, spot.bytes, list[0])).collect::<Vec<_>>());
        let mut lists = Lists::new(4096, 1024 + 300);
        assert_eq!(places(lists.take([list(1, 100), list(2, 80), list(1, 100)].iter())), Some(vec![(5120, 100, 1), (5220, 80, 2)]));
        assert_eq!(places(lists.take([list(2, 80)].iter())), Some(vec![]), "it is there");
        // Byte 180 to 300 is free: not enough for one of 121, and what stood before it in the same round is not taken either.
        assert_eq!(places(lists.take([list(3, 20), list(4, 121)].iter())), None);
        assert_eq!(places(lists.take([list(3, 20), list(4, 100)].iter())), Some(vec![(5300, 20, 3), (5320, 100, 4)]));
        lists.back_to(1024 + 100);
        assert_eq!(places(lists.take([list(1, 100), list(2, 80)].iter())), Some(vec![(5220, 80, 2)]), "only the first stayed");
        assert_eq!(places(Lists::new(0, 0).take([].iter())), Some(vec![]), "a round without a walk needs no room");
    }

    #[test]
    fn shapes_that_never_come_again_take_no_memory_for_ever() {
        let mut shelf = Shelf::new();
        for shape in 0..10 * COUNTED {
            assert!(!shelf.came(&shape, OFTEN));
        }
        assert!(shelf.seen.len() <= COUNTED);
    }
}
