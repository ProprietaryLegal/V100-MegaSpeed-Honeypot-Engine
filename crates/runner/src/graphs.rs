// SPDX-License-Identifier: Apache-2.0
//! The body ends at the capped head. When a drafter follows, it must see
//! the final sampled words, including all per-request changes.
use card::{Card, Done, Fault, Fill, Orders, Queue, Round};
use doors::{Ground, Kernels, Launch, On, Spot};
use model::{Letter, Part, Step};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Copy)]
pub(crate) enum Reply {
    Single(doors::links::Receipt),
    Multi(doors::links::ReceiptMulti),
}

impl From<Reply> for Step {
    fn from(r: Reply) -> Self {
        match r {
            Reply::Single(d) => d.into(),
            Reply::Multi(d) => d.into(),
        }
    }
}

struct Body<'id> {
    layers: Round<'id>,
    after: Option<Round<'id>>,
    reply: Option<Reply>,
    /// Its walks' lists, if it was recorded while the server runs.
    lists: Vec<Arc<[u8]>>,
}

pub struct Graphs<'id, S> {
    bodies: HashMap<S, Body<'id>>,
    draws: HashMap<u32, Round<'id>>,
    shelf: Shelf<S>,
    lists: Lists,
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
        Ok(self.rested().map_or(Place::No, Place::Instead))
    }

    /// The one that was not asked for the longest, if it has rested long enough to go.
    fn rested(&self) -> Option<S> {
        self.used.iter().min_by_key(|(_, used)| **used).filter(|(_, used)| self.turns - **used > RESTED).map(|(shape, _)| shape.clone())
    }

    fn keep(&mut self, shape: &S) {
        self.seen.remove(shape);
        self.used.insert(shape.clone(), self.turns);
    }

    fn gone(&mut self, shape: &S) {
        self.used.remove(shape).expect("a round that was recorded later");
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
    reply: Option<Reply>,
}

/// The recorded rounds, with launches that follow each other joined to walks where the kernels know how, and what the card must have for that.
pub struct Joined<S> {
    rounds: Vec<(S, Written)>,
    lists: Lists,
    new: New,
}

/// A walk's list, and where it is to lie on the card.
type New = Vec<(Spot, Arc<[u8]>)>;

/// The lists of walks in a part of the card. One that several rounds have is there once, and its place is free again when the last of them has gone. In front the numbers that the
/// blocks of a walk meet at: one walk after the other goes through the queue, and each leaves them zero.
struct Lists {
    at: u64,
    room: u64,
    /// Where nothing lies, from `at` on: first byte and the one behind the last. In order, and none touches the next.
    holes: Vec<(u64, u64)>,
    /// And how many walks have it.
    known: HashMap<Arc<[u8]>, (Spot, u32)>,
}

const COUNTS: u64 = 1024;

impl Lists {
    fn new(at: u64, room: u64) -> Self {
        Lists { at, room, holes: if room > COUNTS { vec![(COUNTS, room)] } else { vec![] }, known: HashMap::new() }
    }

    fn counts(&self) -> Spot {
        Spot { on: On::Here, at: self.at, bytes: COUNTS }
    }

    /// The last hole ends here from now on.
    fn end_at(&mut self, room: u64) {
        self.room = room;
        self.holes.last_mut().expect("room without an end").1 = room;
    }

    /// Up to where lists lie, as long as none has gone.
    fn taken(&self) -> u64 {
        self.holes.last().expect("room without an end").0
    }

    /// Finds a place for those of these lists that are not there yet, and says where each is to lie. None if there is too little room, and then nothing is taken.
    fn take<'a>(&mut self, lists: impl Iterator<Item = &'a Arc<[u8]>>) -> Option<New> {
        let (mut mine, mut new) = (vec![], New::new());
        for list in lists {
            if let Some((_, walks)) = self.known.get_mut(list) {
                *walks += 1;
            } else {
                let bytes = list.len() as u64;
                let Some(hole) = self.holes.iter_mut().find(|(from, to)| to - from >= bytes) else {
                    self.give(mine);
                    return None;
                };
                let spot = Spot { on: On::Here, at: self.at + hole.0, bytes };
                hole.0 += bytes;
                self.known.insert(list.clone(), (spot, 1));
                new.push((spot, list.clone()));
            }
            mine.push(list);
        }
        self.holes.retain(|(from, to)| from < to);
        Some(new)
    }

    /// The walks that had these lists have gone.
    fn give<'a>(&mut self, lists: impl IntoIterator<Item = &'a Arc<[u8]>>) {
        for list in lists {
            let (spot, walks) = self.known.get_mut(list).expect("a list that lies here");
            *walks -= 1;
            if *walks == 0 {
                let from = spot.at - self.at;
                let hole = (from, from + spot.bytes);
                self.known.remove(list);
                let k = self.holes.partition_point(|other| other.0 < hole.0);
                self.holes.insert(k, hole);
            }
        }
        self.holes.dedup_by(|next, hole| {
            let touch = hole.1 == next.0;
            if touch { hole.1 = next.1 }
            touch
        });
    }

    /// The steps with every walk's list in its place, and the lists that have to be brought there first. None if there is no room for them.
    fn place(&mut self, pieces: &[Piece]) -> Option<(Vec<Step>, New)> {
        let new = self.take(lists(pieces))?;
        let steps = pieces.iter().map(|piece| match piece {
            Piece::Step(step) => *step,
            Piece::Walk(joined, list) => joined.launch(self.known[list].0, self.counts()).into(),
        });
        Some((steps.collect(), new))
    }
}

/// One launch alone gains nothing in a walk.
const WORTH: usize = 2;

enum Piece {
    Step(Step),
    /// And its list.
    Walk(doors::Joined, Arc<[u8]>),
}

fn lists(pieces: &[Piece]) -> impl Iterator<Item = &Arc<[u8]>> {
    pieces.iter().filter_map(|piece| if let Piece::Walk(_, list) = piece { Some(list) } else { None })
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
        let room = if self.new.is_empty() { 0 } else { (self.lists.taken() + LEARNED + LOOSE).next_multiple_of(card::Sort::Card.page()) };
        self.lists.end_at(room.saturating_sub(LOOSE));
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
            bodies.insert(shape, Body { layers, after, reply, lists: vec![] });
        }
        for shape in part.others() {
            if let Some((key, Some(index))) = part.drawing(&shape) {
                assert!(bodies.contains_key(&key));
                draws.insert(index, record(&part.draw_steps(&shape))?);
            }
        }
        Ok(Self { bodies, draws, shelf: Shelf::new(), lists, passing: Passing { lists: passing, rounds: HashMap::new() } })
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
                *lists = Lists::new(lists.at, lists.room);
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

    /// Records this shape now, if it has no recording and there is room. `ready` has been called for it, and its lists are on their way to the card. One that has rested may give way
    /// for it, and if that is not enough the next order takes another: the driver needs some milliseconds for each, and all orders wait while a hundred go.
    pub fn keep(&mut self, card: &Card<'id>, queue: &Queue<'id>, kernels: &Kernels, ground: &Ground<'id>, shape: &S) -> Done {
        let Some((pieces, _)) = self.passing.rounds.get(shape) else { return Ok(()) };
        let mut placed = self.lists.place(pieces);
        let goes = if placed.is_none() {
            self.shelf.rested()
        } else {
            match self.shelf.place(|| Ok(card.room()?.0))? {
                Place::Free => None,
                Place::Instead(rested) => Some(rested),
                Place::No => {
                    self.lists.give(lists(pieces));
                    return Ok(());
                }
            }
        };
        if let Some(rested) = goes {
            let body = self.bodies.remove(&rested).expect("a round that was recorded later");
            self.shelf.gone(&rested);
            self.lists.give(&body.lists);
            card.forget(body.layers)?;
            placed = placed.or_else(|| self.lists.place(pieces));
        }
        let Some((mut steps, new)) = placed else { return Ok(()) };
        for (to, list) in new {
            queue.copy(ground.place(to)?, ground.place(self.passing.lists.known[&list].0)?)?;
        }
        let reply = split_reply(&mut steps);
        let layers = card.record(0, |lane| steps.iter().try_for_each(|s| put(kernels, ground, &lane, s)))?;
        self.bodies.insert(shape.clone(), Body { layers, after: None, reply, lists: lists(pieces).cloned().collect() });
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
    ) -> Done<Option<Reply>> {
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

    pub(crate) fn run(
        &self,
        part: &impl Part<Shape = S>,
        queue: &Queue<'id>,
        kernels: &Kernels,
        ground: &Ground<'id>,
        bank: &crate::Bank<'id>,
        shape: &S,
    ) -> Done {
        let launch = |steps: Vec<Step>| steps.iter().try_for_each(|s| bank.put(kernels, ground, queue, s));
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

pub(crate) fn split_reply(steps: &mut Vec<Step>) -> Option<Reply> {
    match steps.last().copied() {
        Some(Step::Run(Launch::LinksReceipt(d))) if d.send == 0 => {
            steps.pop();
            Some(Reply::Single(d))
        }
        Some(Step::Run(Launch::LinksReceiptMulti(d))) if d.send == 0 => {
            steps.pop();
            Some(Reply::Multi(d))
        }
        _ => None,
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
        // It is forgotten: as many as were there have room again.
        shelf.gone(&0);
        assert_eq!(place(&mut shelf, LEFT).unwrap(), Place::Free);
        assert_eq!(asked, 3);
    }

    /// Room for the 1,024 bytes in front and 300 more, from byte 4,096 on.
    #[test]
    fn a_list_lies_there_once_and_its_place_is_free_when_the_last_round_with_it_has_gone() {
        let list = |byte: u8, bytes: usize| -> Arc<[u8]> { vec![byte; bytes].into() };
        let places = |new: Option<New>| new.map(|new| new.iter().map(|(spot, list)| (spot.at, spot.bytes, list[0])).collect::<Vec<_>>());
        let mut lists = Lists::new(4096, 1024 + 300);
        let first = [list(1, 100), list(2, 80), list(1, 100)];
        assert_eq!(places(lists.take(first.iter())), Some(vec![(5120, 100, 1), (5220, 80, 2)]));
        let second = [list(2, 80)];
        assert_eq!(places(lists.take(second.iter())), Some(vec![]), "it is there");
        // Byte 180 to 300 is free: not enough for one of 121, and what stood before it in the same round is not taken either.
        assert_eq!(places(lists.take([list(3, 20), list(4, 121)].iter())), None);
        assert_eq!(places(lists.take([list(3, 20), list(4, 100)].iter())), Some(vec![(5300, 20, 3), (5320, 100, 4)]));
        // The first round goes. The second still has list 2, so only the 100 bytes in front of that are free.
        lists.give(&first);
        assert_eq!(places(lists.take([list(5, 101)].iter())), None);
        assert_eq!(places(lists.take([list(5, 60)].iter())), Some(vec![(5120, 60, 5)]));
        // With the second one 40 and 80 bytes beside each other are free, room for one list of 120.
        lists.give(&second);
        assert_eq!(places(lists.take([list(6, 121)].iter())), None);
        assert_eq!(places(lists.take([list(6, 120)].iter())), Some(vec![(5180, 120, 6)]));
        assert_eq!(places(Lists::new(0, 0).take([].iter())), Some(vec![]), "a round without a walk needs no room");
    }

    #[test]
    fn whatever_comes_and_goes_no_two_lists_lie_on_each_other() {
        const ROOM: u64 = 5000;
        let mut lists = Lists::new(0, COUNTS + ROOM);
        let mut rounds: Vec<Vec<Arc<[u8]>>> = vec![];
        let mut seed = 7u32;
        let mut dice = move |n: u32| { seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (seed >> 12) % n };
        let (mut refused, mut kept) = (0, 0);
        for _ in 0..4000 {
            if dice(3) == 0 && !rounds.is_empty() {
                let k = dice(rounds.len() as u32) as usize;
                lists.give(&rounds.swap_remove(k));
            } else {
                let round: Vec<Arc<[u8]>> = (0..1 + dice(3)).map(|_| { let kind = 1 + dice(30) as u8; vec![kind; 40 + 17 * usize::from(kind)].into() }).collect();
                if lists.take(round.iter()).is_some() { rounds.push(round); kept += 1 } else { refused += 1 }
            }
            // Every byte is some list's or in a hole, and none is both or in two.
            let mut all: Vec<_> = lists.known.values().map(|(spot, _)| (spot.at, spot.at + spot.bytes)).chain(lists.holes.iter().copied()).filter(|(from, to)| from < to).collect();
            all.sort_unstable();
            assert_eq!((all[0].0, all[all.len() - 1].1), (COUNTS, COUNTS + ROOM));
            assert!(all.windows(2).all(|two| two[0].1 == two[1].0));
            assert!(lists.holes.windows(2).all(|two| two[0].1 < two[1].0), "two holes beside each other");
            assert!(rounds.iter().flatten().all(|list| lists.known.contains_key(list)));
        }
        assert!(refused > 100 && kept > 1000, "{refused} {kept}");
        rounds.iter().for_each(|round| lists.give(round));
        assert_eq!((lists.known.len(), &lists.holes[..]), (0, &[(COUNTS, COUNTS + ROOM)][..]));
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
