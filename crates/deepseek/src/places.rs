// SPDX-License-Identifier: Apache-2.0
//! All four ranks use the same expert numbers. The original planes never
//! change. A card's layers share one pool of places, each for a whole quarter,
//! and a directory that says which experts have one.

mod bank;
mod loans;
pub(crate) use bank::{Bank, least, places};
#[cfg(test)]
pub(crate) use bank::keep;
pub(crate) use loans::partner_table;

use crate::family::PASS;
use doors::experts;
use model::{On, Plan, Spot, Step};
use pack::deepseek::words::{self, LAYER, QUARTER};
use std::ops::Range;

// A permutation per layer, from tests/routing_prior.py on the public c1 fit set.
const ORDER: &[u8; 40 * 384 * 2] = include_bytes!("priority.bin");
const TABLE: u64 = 384 * 4;
pub const DIRECTORY: u64 = TABLE * 2;
/// Three numbers, and what follows still lies at a multiple of 256.
pub const SHARES: u64 = 256;

/// An expert's four planes on their way from the host's memory, where all experts of a layer lie plane by plane, to a place, which holds them together: to where, and from where.
pub(crate) fn planes(expert: u64, source: Spot, place: Spot) -> [(Spot, Spot); 4] {
    let mut before = 0;
    words::PLANES.map(|bytes| {
        let bytes = bytes as u64;
        let copy = (place.part(before, bytes), source.part(before * 384 + expert * bytes, bytes));
        before += bytes;
        copy
    })
}

/// So many quarters travel beside the attention of a full piece, or the same part of it for fewer rows. ESTIMATE: at 185 W a piece's
/// attention and routing take 17 ms, and one board reads a quarter for each of its cards in 0.71 ms.
const BESIDE: u64 = 24;

/// Each layer's first experts by how much public text uses them, in ascending order.
pub(crate) fn most_used(layer: usize, count: u64) -> Vec<u16> {
    let ranks = ORDER.as_chunks::<768>().0[layer].as_chunks::<2>().0.iter();
    (0..).zip(ranks).filter(|(_, rank)| u64::from(u16::from_le_bytes(**rank)) < count).map(|(expert, _)| expert).collect()
}

/// How the places are numbered. The experts' own ones are the last. Before them come those that lie where prompts work or where a longer chat would have its keys, and what lies
/// between these has numbers, too, that no place has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Places {
    /// Free only between two prompts.
    pub lent: Vec<u16>,
    /// Free as long as a chat is short.
    pub keys: Vec<Beyond>,
    pub own: Range<u16>,
}

/// The chat in this slot has keys in this place once it has more words than that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Beyond {
    pub place: u16,
    pub slot: usize,
    pub words: u32,
}

/// Where a slot has the keys of a layer: a row of 356 bytes for every word, or for two, from the first one on. No program looks behind the rows that a chat has.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Keys {
    pub slot: usize,
    pub array: Spot,
    pub words: u32,
}

impl Keys {
    const ROW: u64 = 356;

    fn beyond(self, place: u16, at: Spot) -> Option<Beyond> {
        let within = self.array.at <= at.at && at.end() <= self.array.end();
        within.then(|| Beyond { place, slot: self.slot, words: u32::try_from((at.at - self.array.at) / Self::ROW).expect("fewer rows") * self.words })
    }
}

/// The places of a card and who has them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pool {
    /// The card's first layer. For each layer 384 numbers: an expert's place, or -1.
    first: usize,
    directory: Spot,
    /// How much each of them was used lately.
    history: Spot,
    /// What a missing expert costs, as the letter says it: three numbers for kernels/experts/host.cuh, tiles.
    shares: Spot,
    /// All places, with what lies between the lent ones.
    records: Spot,
    /// The experts' own.
    own: Spot,
}

impl Pool {
    /// What a pool of so many layers takes ahead of its own places: directory, history and shares.
    pub fn head(layers: u64) -> u64 {
        layers * DIRECTORY + SHARES
    }

    /// So many places of their own for these layers, laid behind what the plan has, and as many more as lie whole in a loan or among a chat's keys.
    pub fn new(layers: Range<usize>, own: u64, loans: &[Spot], keys: &[Keys], plan: &mut Plan) -> (Self, Places) {
        let mut take = |bytes| {
            let spot = Spot { on: On::Here, at: plan.here, bytes };
            plan.here = spot.end();
            spot
        };
        let (count, quarter) = (layers.len() as u64, QUARTER as u64);
        let (directory, history, shares, records) = (take(count * TABLE), take(count * TABLE), take(SHARES), take(own * quarter));
        debug_assert_eq!(records.at - directory.at, Self::head(count));
        // A place's number times its bytes is its way from the first one, so all of them lie in one line with the pool's own.
        let first = loans.iter().chain(keys.iter().map(|keys| &keys.array)).map(|loan| (records.at - loan.at) / quarter).max().unwrap_or(0);
        let start = records.at - first * quarter;
        let number = |place: u64| u16::try_from(place).expect("a card has room for fewer");
        let at = |place: u16| Spot { at: start + u64::from(place) * quarter, bytes: quarter, ..records };
        let whole = |place: &u16| loans.iter().any(|loan| loan.at <= at(*place).at && at(*place).end() <= loan.end());
        let places = Places {
            lent: (0..number(first)).filter(whole).collect(),
            keys: (0..number(first)).filter_map(|place| keys.iter().find_map(|keys| keys.beyond(place, at(place)))).collect(),
            own: number(first)..number(first + own),
        };
        let this = Self { first: layers.start, directory, history, shares, records: Spot { at: start, bytes: records.end() - start, ..records }, own: records };
        plan.kept.extend([history, records]);
        // Until a letter says something else the processor computes all of it.
        plan.fixed.push((this.shares, vec![0; SHARES as usize]));
        (this, places)
    }

    pub fn places(self) -> u64 {
        self.records.bytes / QUARTER as u64
    }

    /// As the launches name them, and the part that nobody but the experts has.
    pub fn records(self) -> [Spot; 2] {
        [self.records, self.own]
    }

    fn of(self, table: Spot, layer: usize) -> Spot {
        table.part((layer - self.first) as u64 * TABLE, TABLE)
    }

    /// For each layer 384 numbers.
    pub fn directory(self) -> Spot {
        self.directory
    }

    pub fn history(self) -> Spot {
        self.history
    }

    pub fn shares(self) -> Spot {
        self.shares.part(0, 12)
    }

    /// Whoever lies in a lent place is nowhere from now on.
    pub fn forget(self) -> Step {
        let own = (self.own.at - self.records.at) / QUARTER as u64;
        experts::Forget { count: (self.directory.bytes / 4) as i32, own: own as i32, places: self.directory }.into()
    }

    pub fn place(self, number: u64) -> Spot {
        self.records.part(number * QUARTER as u64, QUARTER as u64)
    }
}

/// What one layer has of the pool, and where the pack has all its experts.
#[derive(Clone, Copy)]
pub(crate) struct Cache {
    layer: i32,
    residents: i32,
    /// Of the whole pool.
    slots: i32,
    places: Spot,
    history: Spot,
    /// What an expert costs that has no place.
    pub(crate) shares: Spot,
    cache: Spot,
    source: Spot,
    bank: Option<Bank>,
}

/// The pieces of a group up to one of them, by their rows: where the piece before it begins, where it begins itself, and where it ends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Come {
    pub piece: usize,
    pub before: usize,
    pub start: usize,
    pub end: usize,
}

/// The first products of a layer need the gate and up of an expert, the second ones its down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Half {
    Up = 0,
    Down = 1,
    Both = 2,
}

/// All routed experts of a layer for the rows of all pieces.
#[derive(Clone, Copy)]
pub(crate) struct Products {
    cache: Cache,
    bank: Bank,
    pub status: Spot,
    pub hidden: Spot,
    pub ids: Spot,
    pub gains: Spot,
    /// Not zero: the processor computes this expert's rows.
    selected: Option<Spot>,
    /// Where the last piece begins, or 0 where nothing was counted before.
    first: i32,
    plan: Spot,
    order: Spot,
    mid: Spot,
    band: Spot,
}

impl Cache {
    /// The layer begins with these experts, in as many places from `first` on.
    pub fn make(
        layer: usize,
        pool: Pool,
        (first, here): (u64, &[u16]),
        source: Spot,
        bank: Option<Bank>,
        plan: &mut Plan,
        preload: &mut Vec<Step>,
    ) -> Self {
        let residents = here.len();
        assert!(residents <= 384);
        assert_eq!(source.bytes, LAYER as u64);
        let mut table = [-1i32; 384];
        for (place, &expert) in (first..).zip(here) {
            let taken = std::mem::replace(&mut table[usize::from(expert)], place as i32);
            assert_eq!(taken, -1, "an expert twice");
            preload.extend(planes(expert.into(), source, pool.place(place)).map(|(to, from)| Step::Copy { to, from }));
        }
        let directory = pool.of(pool.directory, layer);
        plan.fixed.push((directory, table.iter().flat_map(|place| place.to_le_bytes()).collect()));
        Self {
            layer: layer as i32,
            residents: residents as i32,
            slots: pool.places() as i32,
            places: directory,
            history: pool.of(pool.history, layer),
            shares: pool.shares(),
            cache: pool.records,
            source,
            bank,
        }
    }

    /// Count only after routing. The fifths of the router are dead now
    /// and can hold a move list until the directory has been published.
    pub fn write(self, d: experts::SixMoe, scratch: Spot, out: &mut Vec<Step>) {
        // Prompt rows and Engram projection scratch are dead. Each of
        // the 36 routes can name a different expert.
        let carried = scratch.part(0, 36 * QUARTER as u64);
        let write = experts::PlacedSix {
            carried,
            slots: self.slots,
            places: self.places,
            cache: self.cache,
            status: d.status,
            rows: d.rows,
            hidden: d.hidden,
            router: d.router,
            bias: d.bias,
            sums: d.sums,
            half: d.half,
            pre: d.pre,
            mix: d.mix,
            up: d.up,
            up_scale: d.up_scale,
            down: d.down,
            down_scale: d.down_scale,
            codes0: d.codes0,
            high0: d.high0,
            scale0: d.scale0,
            codes1: d.codes1,
            high1: d.high1,
            scale1: d.scale1,
            low: d.low,
            step: d.step,
            top: d.top,
            scores: d.scores,
            weights: d.weights,
            ids: d.ids,
            jobs: d.jobs,
            work: d.work,
            middle: d.middle,
            routes: d.routes,
            shared: d.shared,
        };
        out.push(write.into());
        if self.residents < 384 {
            out.push(
                experts::KeepSix {
                    slots: self.slots,
                    places: self.places,
                    cache: self.cache,
                    history: self.history,
                    status: d.status,
                    rows: d.rows,
                    ids: d.ids,
                    moves: d.scores,
                    carried,
                }
                .into(),
            );
        }
    }

    #[cfg(test)]
    pub fn residents(&self) -> u64 {
        self.residents as u64
    }

    pub fn misses(self) -> Option<Spot> {
        (self.residents < 384).then_some(self.places)
    }

    /// Overlap a single piece's arrivals with gates that stay resident.
    /// No block can use an arriving slot until the recorded publication.
    pub fn read(self, d: experts::FlashRead, selected: Option<Spot>, out: &mut Vec<Step>) {
        if self.residents < 384 {
            out.push(
                experts::PrefetchRead {
                    selected,
                    history: self.history,
                    slots: self.slots,
                    places: self.places,
                    cache: self.cache,
                    status: d.status,
                    rows: d.rows,
                    hidden: d.hidden,
                    ids: d.ids,
                    gate: d.gate,
                    gate_scale: d.gate_scale,
                    down: d.down,
                    down_scale: d.down_scale,
                    plan: d.plan,
                    order: d.order,
                    mid: d.mid,
                    output: d.output,
                }
                .into(),
            );
            return;
        }
        self.placed(d, out);
    }

    fn bank(self) -> Bank {
        self.bank.expect("a group on a board without a bank")
    }

    /// Before a piece's attention: which experts this layer will miss, those first that the rows before ask for.
    pub(crate) fn choose(self, status: Spot, ids: Spot, come: Come) -> Step {
        let quota = (BESIDE * (come.end - come.start) as u64).div_ceil(PASS);
        self.choice(status, ids, come, quota)
    }

    /// Every expert that this layer has no place for, before anybody knows what its rows ask for. What an earlier choice sent for stays.
    pub(crate) fn choose_all(self, status: Spot, ids: Spot) -> Step {
        self.choice(status, ids, Come { piece: 0, before: 0, start: 0, end: 0 }, 384)
    }

    fn choice(self, status: Spot, ids: Spot, come: Come, quota: u64) -> Step {
        let bank = self.bank();
        experts::BankChoose {
            status,
            layer: self.layer,
            piece: come.piece as i32,
            rows: (ids.bytes / 24) as i32,
            first: come.before as i32,
            routed: come.start as i32,
            ids,
            slots: self.slots,
            places: self.places,
            history: self.history,
            quota: quota as i32,
            width: bank.width as i32,
            table: bank.table(self.layer),
            arrivals: bank.list(self.layer, come.piece as u64),
        }
        .into()
    }

    /// Their way here, on a queue of its own. `behind`: another layer uses their places until the main queue has come so far.
    pub(crate) fn bring(self, status: Spot, piece: usize, half: Half, behind: bool) -> Step {
        self.arrivals(status, self.bank().list(self.layer, piece as u64), half, behind)
    }

    fn arrivals(self, status: Spot, arrivals: Spot, half: Half, behind: bool) -> Step {
        let bank = self.bank();
        experts::BankBring { status, half: half as i32, behind: i32::from(behind), source: self.source, width: bank.width as i32, arrivals, pool: bank.pool }.into()
    }

    /// `first`: so many rows were counted by the choices before.
    pub(crate) fn grouped(self, status: Spot, hidden: Spot, [ids, gains]: [Spot; 2], selected: Option<Spot>, first: usize, scratch: Spot) -> Products {
        let rows = ids.bytes / 24;
        assert_eq!((ids.bytes, gains.bytes, hidden.bytes), (rows * 24, rows * 24, rows * 10240));
        let mut work = crate::round::Arrays(scratch);
        Products {
            cache: self,
            bank: self.bank(),
            status,
            hidden,
            ids,
            gains,
            selected,
            first: first as i32,
            plan: work.take(5760 * 16),
            order: work.take(rows * 6 * 4),
            mid: work.take(rows * 6 * 576 * 2),
            band: work.take(rows * 6 * 256 * 2),
        }
    }

    fn placed(self, d: experts::FlashRead, out: &mut Vec<Step>) {
        out.push(
            experts::PlacedRead {
                slots: self.slots,
                places: self.places,
                cache: self.cache,
                status: d.status,
                rows: d.rows,
                hidden: d.hidden,
                ids: d.ids,
                gate: d.gate,
                gate_scale: d.gate_scale,
                down: d.down,
                down_scale: d.down_scale,
                plan: d.plan,
                order: d.order,
                mid: d.mid,
                output: d.output,
            }
            .into(),
        );
    }
}

impl Products {
    pub fn rows(self) -> i32 {
        (self.ids.bytes / 24) as i32
    }

    /// The processor takes its part of what this layer still misses: what is not here and not on its way.
    pub fn split(self, processor: Spot, links: Spot, selected: Spot) -> Step {
        experts::SplitSweep {
            status: self.status,
            rows: self.rows(),
            layer: self.cache.layer,
            ids: self.ids,
            places: self.cache.places,
            history: self.cache.history,
            active: self.bank.table(self.cache.layer).part(0, 385 * 4),
            future_places: None,
            future_history: None,
            priority: None,
            processor,
            links,
            selected,
        }
        .into()
    }

    /// What is still missing after the last routing comes beside the products of what is there. `then`: what to send for when the first
    /// products are through with their places, and what behind the second ones.
    pub fn all(self, then: [Option<Step>; 2], out: &mut Vec<Step>) {
        let Self { cache, bank, status, hidden, ids, gains, selected, first, plan, order, mid, band } = self;
        let (rows, width) = (self.rows(), bank.width as i32);
        let (table, last, pool) = (bank.table(cache.layer), bank.last(cache.layer), bank.pool);
        let Cache { slots, places, history, layer, .. } = cache;
        let gate = |late| experts::BankGate { status, late, rows, hidden, plan, order, mid, slots, cache: cache.cache, width, pool };
        let keep = |half| experts::BankKeep { status, half: half as i32, rows, ids, slots, places, cache: cache.cache, history, width, table, pool, selected };
        let [up, down] = then;
        out.push(experts::BankRest { status, layer, rows, first, ids, slots, places, history, width, table, arrivals: last, selected, plan, order }.into());
        out.push(gate(0).into());
        out.push(cache.arrivals(status, last, Half::Both, false));
        out.push(gate(1).into());
        out.push(keep(Half::Up).into());
        out.extend(up);
        out.push(experts::BankDown { status, rows, hidden, ids, gains, plan, order, mid, band, slots, cache: cache.cache, width, pool, selected }.into());
        out.push(keep(Half::Down).into());
        out.extend(down);
    }
}

#[test]
fn every_layer_has_one_priority_per_expert() {
    for layer in ORDER.as_chunks::<768>().0 {
        let mut ranks: [u16; 384] =
            std::array::from_fn(|id| u16::from_le_bytes([layer[2 * id], layer[2 * id + 1]]));
        ranks.sort_unstable();
        assert_eq!(ranks, std::array::from_fn(|n| n as u16));
    }
}
