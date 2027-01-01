// SPDX-License-Identifier: Apache-2.0
//! The places and who has them. Nothing here knows a card, a clock or an order but by its number.
use super::{CARDS, EXPERTS, rule::Rule};
use crate::places::Places;
use std::collections::VecDeque;
use std::ops::Range;

/// A newcomer is worth so much more than the one that it takes the place of, or the two would soon change again.
const MARGIN: f32 = 1.2;
/// So many experts are on their way at once. What no card has begun is chosen anew behind every round, but an expert is in the directory only two or three rounds after it was chosen.
/// REPLAYED with recorded chats: with 24 a round misses less than with 16, with more it does not.
const CALM: usize = 24;
/// The same while there are some in a hurry. Their places are empty meanwhile.
const BUSY: usize = 96;
/// An expert is in a hurry if within so many rows it is likely to be used once more than the one that it takes the place of.
/// The pace is that of PLI Labs' four-card build (v41ram/rule.h). MEASURED there: 0.69 ms of the link make what the processor reads 0.19 ms later, and a missing
/// expert costs 0.20 ms.
const SOON: f32 = 300.;
/// Between the layers that wait for the processor the link brings about ten experts in a round. With more than so many in a hurry they come beside the processor's work, too, and
/// the cards leave the missing experts to it; with fewer the link belongs to what a round misses as long as somebody waits for it. A chat that has found its experts still has
/// some twenty in a hurry at any time, and a new one begins with all that may be on their way.
const RUSH: usize = 64;

/// An expert is told by its layer and its number in it, all in one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Move {
    pub expert: u16,
    pub place: u16,
    /// A prompt has taken the place back. Nobody brings this expert, and what has come of it is lost.
    pub void: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// None at all, or lent and in use by a prompt.
    Shut,
    Free,
    Coming,
    Here,
    /// Lent to the partner board's layers (9..20) during a paired read.
    Loaned,
}

/// As wide as what an expert is worth, so that the processor compares both side by side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Stand {
    Away,
    Coming,
    Here,
    /// Its own place is lent to the partner board's layers; not readable, not evictable, not bringable.
    Loaned,
}

pub(super) struct Stock {
    /// A layer keeps so many experts at least in places of their own: what it misses has to fit where the cards put it while they read.
    least: Vec<u16>,
    /// Of the places that are not the experts' own, those where somebody works or may be about to. No expert lies there just now.
    shut: Vec<u16>,
    /// The experts' own places begin at this one.
    own: u16,
    /// Local layers whose own places are currently lent to the partner board (`9..20` on board P).
    loaned: Option<Range<usize>>,
    /// The place of every expert, or -1, as the next letter says it.
    directory: Vec<i32>,
    version: u64,
    stands: Vec<Stand>,
    places: Vec<Place>,
    /// By place: orders before this one may still read what lay there last.
    rests: Vec<u64>,
    free: Vec<u16>,
    /// By layer: how many are here in places of their own.
    here: Vec<u16>,
    /// In the order in which every card brings them. The first has the number `shown`.
    moves: VecDeque<Move>,
    shown: u64,
    /// Moves up to this one are in a hurry, or have one behind them that is. None is, unless there are many of them.
    hurried: u64,
    taken: [u64; CARDS],
    landed: [u64; CARDS],
    /// All orders up to this one are through on all cards.
    ended: u64,
}

/// The best of a layer that is away, and the least that is here, with what they are worth.
#[derive(Clone, Copy)]
struct Edge {
    away: (f32, usize),
    here: (f32, usize),
}

const NOBODY: usize = usize::MAX;

fn layer(expert: usize) -> usize {
    expert / EXPERTS
}

/// The first of the best and of the least. No branch for each of them, and what an expert is worth compares as its bits do: a round waits for this some sixty times.
/// `first`: the number of the layer's first expert.
fn edge(stands: &[Stand; EXPERTS], worth: &[f32; EXPERTS], first: usize) -> Edge {
    let away = |k: usize| if stands[k] == Stand::Away { worth[k].to_bits() as i32 } else { i32::MIN };
    let here = |k: usize| if stands[k] == Stand::Here { worth[k].to_bits() as i32 } else { i32::MAX };
    let most = (0..EXPERTS).fold(i32::MIN, |most, k| most.max(away(k)));
    let least = (0..EXPERTS).fold(i32::MAX, |least, k| least.min(here(k)));
    let who = |found: Option<usize>, worth: i32| (f32::from_bits(worth as u32), first + found.expect("the one that was found before"));
    Edge {
        away: if most == i32::MIN { (f32::NEG_INFINITY, NOBODY) } else { who((0..EXPERTS).find(|&k| away(k) == most), most) },
        here: if least == i32::MAX { (f32::INFINITY, NOBODY) } else { who((0..EXPERTS).find(|&k| here(k) == least), least) },
    }
}

impl Stock {
    pub(super) fn new(here: &[Vec<u16>], places: &Places, least: Vec<u16>) -> Self {
        let Range { start: own, end } = places.own;
        let mut directory = vec![-1; here.len() * EXPERTS];
        let mut taken = own;
        for (layer, experts) in here.iter().enumerate() {
            for &expert in experts {
                directory[layer * EXPERTS + usize::from(expert)] = taken.into();
                taken += 1;
            }
        }
        let place = |place| if place < own { Place::Shut } else if place < taken { Place::Here } else { Place::Free };
        Self {
            least,
            shut: places.lent.iter().copied().chain(places.keys.iter().map(|beyond| beyond.place)).collect(),
            own,
            loaned: None,
            stands: directory.iter().map(|&place| if place < 0 { Stand::Away } else { Stand::Here }).collect(),
            directory,
            version: 0,
            places: (0..end).map(place).collect(),
            rests: vec![0; end.into()],
            free: (taken..end).rev().collect(),
            here: here.iter().map(|layer| layer.len() as u16).collect(),
            moves: VecDeque::new(),
            shown: 0,
            hurried: 0,
            taken: [0; CARDS],
            landed: [0; CARDS],
            ended: 0,
        }
    }

    /// Before an order that works in these places, or with which the cards forget who lies there: nobody does any more, and nobody is on the way there. Orders before this one may
    /// still read what lay there. Which of the places that is new for.
    pub(super) fn shut(&mut self, works: &[u16], order: u64) -> Vec<u16> {
        let new: Vec<u16> = works.iter().copied().filter(|&place| self.places[usize::from(place)] != Place::Shut).collect();
        if new.is_empty() {
            return new;
        }
        let places = &mut self.places;
        for &place in &new {
            places[usize::from(place)] = Place::Shut;
            self.rests[usize::from(place)] = order;
        }
        for (place, stand) in self.directory.iter_mut().zip(&mut self.stands).filter(|(place, _)| usize::try_from(**place).is_ok_and(|place| places[place] == Place::Shut)) {
            *place = -1;
            *stand = Stand::Away;
        }
        for one in self.moves.iter_mut().filter(|one| !one.void && places[usize::from(one.place)] == Place::Shut) {
            one.void = true;
            let stand = &mut self.stands[usize::from(one.expert)];
            if *stand == Stand::Coming {
                *stand = Stand::Away;
            }
        }
        self.free.retain(|&place| places[usize::from(place)] != Place::Shut);
        self.shut.extend(&new);
        self.version += 1;
        new
    }

    /// Every prompt is through on all cards. Whether that has made room: `still` are those in which somebody has something.
    pub(super) fn open(&mut self, still: impl Fn(u16) -> bool) -> bool {
        let (shut, new): (Vec<u16>, _) = std::mem::take(&mut self.shut).into_iter().partition(|&place| still(place));
        self.shut = shut;
        new.iter().for_each(|&place| self.places[usize::from(place)] = Place::Free);
        self.free.extend(new.iter().rev());
        !new.is_empty()
    }

    pub(super) fn directory(&self) -> &[i32] {
        &self.directory
    }

    /// Changes with the directory.
    pub(super) fn version(&self) -> u64 {
        self.version
    }

    /// So many have come, from the start on.
    pub(super) fn came(&self) -> u64 {
        self.shown
    }

    /// So many moves there were or are, from the start on, and up to which of them there is a hurry.
    pub(super) fn offered(&self) -> [u64; 2] {
        [self.shown + self.moves.len() as u64, self.hurried]
    }

    /// Whether the link is needed for many in a hurry.
    pub(super) fn rushes(&self) -> bool {
        self.hurried > self.shown
    }

    /// The next move for this card, unless an order in line may still read what lay in its place.
    pub(super) fn take(&mut self, card: usize) -> Option<Move> {
        let it = *self.moves.get((self.taken[card] - self.shown) as usize)?;
        (it.void || self.rests[usize::from(it.place)] <= self.ended + 1).then(|| {
            self.taken[card] += 1;
            it
        })
    }

    /// Whether what this card took last, and does not have yet, has no place any more.
    pub(super) fn void(&self, card: usize) -> bool {
        self.taken[card] > self.landed[card] && self.moves[(self.taken[card] - self.shown) as usize - 1].void
    }

    /// This card has the first of its moves that it did not have yet.
    pub(super) fn landed(&mut self, card: usize) {
        self.landed[card] += 1;
        assert!(self.landed[card] <= self.taken[card], "an expert came that nobody brought");
    }

    /// All orders up to this one are through on all cards.
    pub(super) fn ended(&mut self, order: u64) {
        self.ended = order;
    }

    /// Whoever has come on all cards is in the directory from the next letter on.
    pub(super) fn show(&mut self) {
        let all = *self.landed.iter().min().expect("four cards");
        while self.shown < all {
            let Move { expert, place, void } = self.moves.pop_front().expect("a move that has landed");
            self.shown += 1;
            if void {
                continue;
            }
            let (new, at) = (usize::from(expert), usize::from(place));
            if self.stands[new] != Stand::Coming {
                // A prompt has brought it meanwhile. No order knows of this place.
                self.places[at] = Place::Free;
                self.free.push(place);
                continue;
            }
            self.directory[new] = place.into();
            self.stands[new] = Stand::Here;
            self.here[layer(new)] += u16::from(place >= self.own);
            self.places[at] = Place::Here;
            self.version += 1;
        }
    }

    fn edge(&self, rule: &Rule, layer: usize) -> Edge {
        edge(&self.stands.as_chunks().0[layer], &rule.worth().as_chunks().0[layer], layer * EXPERTS)
    }

    /// Who is here and worth least. A layer that has no more than its least gives none of these away.
    fn least_worth(&self, edges: &[Edge]) -> Option<usize> {
        let may = |&(layer, Edge { here: (_, who), .. }): &(usize, &Edge)| *who != NOBODY && (self.here[layer] > self.least[layer] || self.directory[*who] < self.own.into());
        edges.iter().enumerate().filter(may).map(|(_, edge)| edge.here).min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, who)| who)
    }

    /// Whether layers of this board currently have their own places lent to the partner board.
    pub(super) fn is_loaned(&self) -> bool {
        self.loaned.is_some()
    }

    /// Whether any card has begun a carrier copy that has not landed on all four cards yet.
    pub(super) fn has_in_flight(&self) -> bool {
        *self.taken.iter().max().expect("four cards") > *self.landed.iter().min().expect("four cards")
    }

    /// Drop planned moves that no card has begun yet.
    fn drop_unstarted(&mut self) {
        let begun = (*self.taken.iter().max().expect("four cards") - self.shown) as usize;
        while self.moves.len() > begun {
            let Move { expert, place, void } = self.moves.pop_back().expect("more than were begun");
            if void {
                continue;
            }
            self.places[usize::from(place)] = Place::Free;
            self.free.push(place);
            let stand = &mut self.stands[usize::from(expert)];
            if *stand == Stand::Coming {
                *stand = Stand::Away;
            }
        }
    }

    /// Lend every `Place::Here` own place of `layers` to the partner board.
    /// Lent places leave `Place::Here`/`Stand::Here` for `Place::Loaned`/`Stand::Loaned`:
    /// not free, not a target, not a source, and not up for exchange.
    pub(super) fn lend(&mut self, layers: Range<usize>) -> Result<Vec<Vec<u16>>, String> {
        if self.loaned.is_some() {
            return Err("a loan of expert places is already open".into());
        }
        self.drop_unstarted();
        let mut out = Vec::with_capacity(layers.len());
        let mut mark = Vec::new();
        for layer in layers.clone() {
            let mut places = Vec::new();
            for expert in 0..EXPERTS {
                let id = layer * EXPERTS + expert;
                let place = self.directory[id];
                if place < i32::from(self.own) {
                    continue;
                }
                let p = place as usize;
                if self.places[p] != Place::Here || self.stands[id] != Stand::Here {
                    return Err(format!("cannot lend place {p} of layer {layer}: {:?} / {:?}", self.places[p], self.stands[id]));
                }
                places.push(p as u16);
                mark.push((id, p));
            }
            if places.len() < usize::from(self.least[layer]) {
                return Err(format!("layer {layer} has {} own places to lend, need at least {}", places.len(), self.least[layer]));
            }
            out.push(places);
        }
        for (id, p) in mark {
            self.places[p] = Place::Loaned;
            self.stands[id] = Stand::Loaned;
        }
        self.loaned = Some(layers);
        Ok(out)
    }

    /// End the loan once `order` joins the return queue on the card.
    /// Each returned place rests until all four cards have ended `order`.
    pub(super) fn return_loan(&mut self, order: u64) -> Result<(), String> {
        let Some(layers) = self.loaned.take() else {
            return Err("cannot return an expert loan when none is open".into());
        };
        for layer in layers {
            for expert in 0..EXPERTS {
                let id = layer * EXPERTS + expert;
                let place = self.directory[id];
                if place >= i32::from(self.own) && self.places[place as usize] == Place::Loaned {
                    let p = place as usize;
                    self.places[p] = Place::Here;
                    self.stands[id] = Stand::Here;
                    self.rests[p] = self.rests[p].max(order + 1);
                }
            }
        }
        debug_assert!(!self.places.contains(&Place::Loaned) && !self.stands.contains(&Stand::Loaned));
        Ok(())
    }

    /// It is not in the letters from `order` on, and those before may still read it.
    fn leaves(&mut self, old: usize, order: u64) -> u16 {
        let place = std::mem::replace(&mut self.directory[old], -1) as u16;
        self.stands[old] = Stand::Away;
        self.here[layer(old)] -= u16::from(place >= self.own);
        self.rests[usize::from(place)] = self.rests[usize::from(place)].max(order);
        self.version += 1;
        place
    }

    /// Chooses who is to come next, and who goes for that. `order`: the next one that gets a letter. What no card has begun yet is forgotten first.
    pub(super) fn decide(&mut self, rule: &Rule, order: u64) {
        self.show();
        self.drop_unstarted();
        if self.loaned.is_some() {
            self.hurried = self.shown;
            return;
        }
        let mut edges: Vec<_> = (0..self.here.len()).map(|layer| self.edge(rule, layer)).collect();
        // The first ones are worth the most, so whoever is in a hurry is in front.
        let mut hurried = self.moves.len();
        loop {
            let (worth, new) = edges.iter().map(|edge| edge.away).max_by(|a, b| a.0.total_cmp(&b.0)).expect("a board has layers");
            if new == NOBODY {
                break;
            }
            let old = self.least_worth(&edges);
            let least = old.filter(|_| self.free.is_empty()).map_or(0., |old| rule.worth()[old]);
            let hurry = (worth - least) * SOON >= rule.rows();
            if self.moves.len() >= if hurry { BUSY } else { CALM } {
                break;
            }
            let place = match (self.free.pop(), old) {
                (Some(place), _) => place,
                (None, Some(old)) if worth > least * MARGIN => {
                    let place = self.leaves(old, order);
                    edges[layer(old)] = self.edge(rule, layer(old));
                    place
                }
                _ => break,
            };
            self.places[usize::from(place)] = Place::Coming;
            self.stands[new] = Stand::Coming;
            self.moves.push_back(Move { expert: new as u16, place, void: false });
            if hurry {
                hurried = self.moves.len();
            }
            edges[layer(new)] = self.edge(rule, layer(new));
        }
        self.hurried = self.shown + if hurried > RUSH { hurried as u64 } else { 0 };
    }

    /// The directory as the cards have left it behind a prompt. They exchange experts of a layer in their places and touch no other place. `own`: of whoever lies in a place that is not
    /// the experts' own they know nothing any more.
    pub(super) fn adopt(&mut self, directory: &[i32], own: bool) -> Result<(), String> {
        let lent = 0..if own { i32::from(self.own) } else { 0 };
        let directory: Vec<i32> = directory.iter().map(|place| if lent.contains(place) { -1 } else { *place }).collect();
        let mut lies = vec![false; self.places.len()];
        let mut here = vec![0; self.here.len()];
        for (id, &place) in directory.iter().enumerate().filter(|&(_, &place)| place != -1) {
            let place = usize::try_from(place).ok().filter(|&place| place < lies.len()).ok_or("a card says that an expert lies where no place is")?;
            if self.places[place] != Place::Here || std::mem::replace(&mut lies[place], true) {
                return Err(format!("behind a prompt a card has an expert in place {place}, which is {:?} or has another one", self.places[place]));
            }
            here[layer(id)] += u16::from(place >= usize::from(self.own));
        }
        if directory.len() != self.directory.len() || here != self.here {
            return Err(format!("behind a prompt the cards have {here:?} experts by layer where {:?} were", self.here));
        }
        for (stand, &place) in self.stands.iter_mut().zip(&directory) {
            *stand = if place == -1 { Stand::Away } else { Stand::Here };
        }
        for one in self.moves.iter().filter(|one| !one.void) {
            let stand = &mut self.stands[usize::from(one.expert)];
            if *stand == Stand::Away {
                *stand = Stand::Coming;
            }
        }
        self.directory = directory;
        self.version += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_best_that_is_away_and_the_least_that_is_here_are_those_that_come_first_when_all_are_sorted() {
        let mut seed = 1_u64;
        let mut dice = |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        for case in 0..600 {
            // Few different worths, so that many are alike, down to nothing and to less than a normal number has; and layers of which nobody is away or nobody is here.
            let kinds = [[0, 1, 2], [0, 0, 1], [2, 2, 1], [1, 1, 1], [0, 0, 0], [2, 2, 2]][case % 6].map(|kind| [Stand::Away, Stand::Coming, Stand::Here][kind]);
            let few = 1 + dice(1000);
            let stands: [Stand; EXPERTS] = std::array::from_fn(|_| kinds[dice(3) as usize]);
            let worth: [f32; EXPERTS] = std::array::from_fn(|_| [0., 1e-40, 3.8e-5, 0.7, 512.5][dice(5) as usize] * (dice(few) as f32));
            let sorted = |stand: Stand, up: bool| {
                let mut those: Vec<usize> = (0..EXPERTS).filter(|&k| stands[k] == stand).collect();
                those.sort_by(|&a, &b| if up { worth[a].total_cmp(&worth[b]) } else { worth[b].total_cmp(&worth[a]) });
                those.first().map(|&k| (worth[k], 7680 + k))
            };
            let found = edge(&stands, &worth, 7680);
            assert_eq!(found.away, sorted(Stand::Away, false).unwrap_or((f32::NEG_INFINITY, NOBODY)), "case {case}");
            assert_eq!(found.here, sorted(Stand::Here, true).unwrap_or((f32::INFINITY, NOBODY)), "case {case}");
        }
    }
}
