// SPDX-License-Identifier: Apache-2.0
//! All four ranks use the same expert numbers. The original planes never
//! change. The shorter local planes contain just the selected quarters.

mod bank;
pub(crate) use bank::{Bank, places};

use crate::family::PASS;
use doors::experts;
use model::{On, Plan, Spot, Step};
use pack::deepseek::{QUARTER, recut::LAYER};

// A permutation per layer, from tests/routing_prior.py on the public c1 fit set.
const ORDER: &[u8; 40 * 384 * 2] = include_bytes!("priority.bin");
const TABLE: u64 = 384 * 4;
pub const DIRECTORY: u64 = TABLE * 2;

/// So many quarters travel beside the attention of a full piece, or the same part of it for fewer rows. ESTIMATE: at 185 W a piece's
/// attention and routing take 17 ms, and one board reads a quarter for each of its cards in 0.71 ms.
const BESIDE: u64 = 24;

#[derive(Clone, Copy)]
pub(crate) struct Cache {
    layer: i32,
    slots: i32,
    places: Spot,
    history: Spot,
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

impl Cache {
    /// The table lists the local slot or -1 for a host read. Keep slots in
    /// ascending order of expert id, so neighbouring copies join.
    pub fn make(
        layer: usize,
        slots: u64,
        source: Spot,
        bank: Option<Bank>,
        plan: &mut Plan,
        preload: &mut Vec<Step>,
    ) -> Self {
        assert!((1..=384).contains(&slots));
        assert_eq!(source.bytes, LAYER as u64);
        let places = Spot {
            on: On::Here,
            at: plan.here,
            bytes: TABLE,
        };
        let history = Spot {
            at: places.end(),
            ..places
        };
        plan.kept.push(history);
        let cache = Spot {
            on: On::Here,
            at: history.end(),
            bytes: slots * QUARTER as u64,
        };
        plan.here = cache.end();
        plan.kept.push(cache);
        let mut local = Vec::with_capacity(slots as usize);
        let mut table = Vec::with_capacity(TABLE as usize);
        for (expert, bytes) in ORDER.as_chunks::<768>().0[layer]
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
        {
            let index = if u64::from(u16::from_le_bytes(*bytes)) < slots {
                let index = local.len() as i32;
                local.push(expert as u64);
                index
            } else {
                -1
            };
            table.extend(index.to_le_bytes());
        }
        assert_eq!(local.len() as u64, slots);
        plan.fixed.push((places, table));
        let mut start = 0;
        for bytes in [1152 * 2560, 1152 * 160, 5120 * 288, 5120 * 18] {
            let mut to = start * slots;
            for group in local.chunk_by(|a, b| *b == *a + 1) {
                let n = group.len() as u64 * bytes;
                preload.push(Step::Copy {
                    to: cache.part(to, n),
                    from: source.part(start * 384 + group[0] * bytes, n),
                });
                to += n;
            }
            start += bytes;
        }
        assert_eq!(start, QUARTER as u64);
        Self { layer: layer as i32, slots: slots as i32, places, history, cache, source, bank }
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
        if self.slots < 384 {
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
    pub fn slots(&self) -> u64 {
        self.slots as u64
    }

    pub fn misses(self) -> Option<Spot> {
        (self.slots < 384).then_some(self.places)
    }

    /// Overlap a single piece's arrivals with gates that stay resident.
    /// No block can use an arriving slot until the recorded publication.
    pub fn read(self, d: experts::FlashRead, selected: Option<Spot>, out: &mut Vec<Step>) {
        if self.slots < 384 {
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

    /// Before a piece's attention: which experts this layer will miss, and their way here on a queue of its own.
    pub(crate) fn bring(self, status: Spot, ids: Spot, come: Come) -> [Step; 2] {
        let bank = self.bank();
        let (layer, piece, width) = (self.layer, come.piece as i32, bank.width as i32);
        let quota = (BESIDE * (come.end - come.start) as u64).div_ceil(PASS);
        [
            experts::BankChoose {
                status,
                layer,
                piece,
                rows: (ids.bytes / 24) as i32,
                first: come.before as i32,
                routed: come.start as i32,
                ids,
                slots: self.slots,
                places: self.places,
                history: self.history,
                quota: quota as i32,
                width,
                table: bank.table,
            }
            .into(),
            experts::BankBring { status, layer, piece, source: self.source, width, table: bank.table, pool: bank.pool }.into(),
        ]
    }

    /// All products of a group's layer, when each piece has its routes. `last`: where the last piece begins.
    pub(crate) fn grouped(self, status: Spot, hidden: Spot, [ids, gains]: [Spot; 2], selected: Option<Spot>, last: usize, scratch: Spot) -> experts::BankSweep {
        let bank = self.bank();
        let rows = ids.bytes / 24;
        assert_eq!((ids.bytes, gains.bytes, hidden.bytes), (rows * 24, rows * 24, rows * 10240));
        let mut work = crate::round::Arrays(scratch);
        experts::BankSweep {
            status,
            rows: rows as i32,
            first: last as i32,
            hidden,
            ids,
            gains,
            plan: work.take(5760 * 16),
            order: work.take(rows * 6 * 4),
            mid: work.take(rows * 6 * 576 * 2),
            band: work.take(rows * 6 * 256 * 2),
            slots: self.slots,
            places: self.places,
            cache: self.cache,
            history: self.history,
            layer: self.layer,
            source: self.source,
            width: bank.width as i32,
            table: bank.table,
            pool: bank.pool,
            selected,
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

#[test]
fn every_layer_has_one_priority_per_expert() {
    for layer in ORDER.as_chunks::<768>().0 {
        let mut ranks: [u16; 384] =
            std::array::from_fn(|id| u16::from_le_bytes([layer[2 * id], layer[2 * id + 1]]));
        ranks.sort_unstable();
        assert_eq!(ranks, std::array::from_fn(|n| n as u16));
    }
}
