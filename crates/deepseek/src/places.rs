// SPDX-License-Identifier: Apache-2.0
//! All four ranks use the same expert numbers. The original planes never
//! change. The shorter local planes contain just the selected quarters.

mod layout;
pub(crate) use layout::Staging;
use layout::{Pass, Resident};

use doors::experts;
use model::{On, Plan, Spot, Step};
use pack::deepseek::{QUARTER, recut::LAYER};

// A permutation per layer, from tests/routing_prior.py on the public c1 fit set.
const ORDER: &[u8; 40 * 384 * 2] = include_bytes!("priority.bin");
const TABLE: u64 = 384 * 4;
pub const DIRECTORY: u64 = TABLE * 2;

#[derive(Clone, Copy)]
pub(crate) struct Cache {
    slots: i32,
    places: Spot,
    history: Spot,
    cache: Spot,
    pass: Pass,
}

impl Cache {
    /// The table lists the local slot or -1 for a host read. Keep slots in
    /// ascending order of expert id, so neighbouring copies join.
    pub fn make(
        layer: usize,
        slots: u64,
        source: Spot,
        stage: Staging,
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
        Self {
            slots: slots as i32,
            places,
            history,
            cache,
            pass: Pass::new(stage, layer, source),
        }
    }

    pub fn followed_by(&mut self, following: Self) {
        let (Pass::Ahead(now), Pass::Ahead(next)) = (&mut self.pass, following.pass) else {
            panic!("only two alternating banks can stage the next layer")
        };
        assert_eq!(now.layer + 1, next.layer);
        assert_eq!(now.pool, next.pool);
        now.next = Some(Resident { places: following.places, source: next.source });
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

    /// Overlap a single piece's arrivals with gates that stay resident.
    /// No block can use an arriving slot until the recorded publication.
    pub fn read(self, d: experts::FlashRead, out: &mut Vec<Step>) {
        self.sweep(d, d.ids.part(0, d.rows as u64 * 24), 0, 1, out);
    }

    /// All pieces of one layer share a directory and one set of IDs.
    /// Keep existing slots intact until the final piece. Promotions then
    /// come from the panel that served the misses, with no second fetch.
    pub fn sweep(
        self,
        mut d: experts::FlashRead,
        all_ids: Spot,
        index: usize,
        pieces: usize,
        out: &mut Vec<Step>,
    ) {
        assert!((1..=8).contains(&pieces) && index < pieces);
        assert!(all_ids.bytes.is_multiple_of(24));
        let rows = all_ids.bytes / 24;
        assert!((7 * pieces as u64..=4092 * pieces as u64).contains(&rows));
        if pieces > 1 && self.slots < 384 {
            assert!(
                d.ids.on == all_ids.on
                    && d.ids.at >= all_ids.at
                    && d.ids.at + d.rows as u64 * 24 <= all_ids.end()
            );
            let panel = match self.pass {
                Pass::Single => panic!("grouped pass requires a reserved panel"),
                Pass::Panel(panel) => panel,
                Pass::Ahead(pair) => {
                    out.push(
                        experts::AheadRead {
                            status: d.status,
                            rows: d.rows,
                            hidden: d.hidden,
                            ids: d.ids,
                            plan: d.plan,
                            order: d.order,
                            mid: d.mid,
                            output: d.output,
                            slots: self.slots,
                            places: self.places,
                            cache: self.cache,
                            history: self.history,
                            layer: pair.layer,
                            index: index as i32,
                            pieces: pieces as i32,
                            group_rows: rows as i32,
                            group_ids: all_ids,
                            source: pair.source,
                            width: pair.width,
                            tables: pair.tables,
                            pool: pair.pool,
                            future_places: pair.next.map(|next| next.places),
                            future: pair.next.map(|next| next.source),
                        }
                        .into(),
                    );
                    return;
                }
            };
            if index == 0 {
                out.push(
                    experts::GatherCold {
                        status: d.status,
                        rows: rows as i32,
                        ids: all_ids,
                        slots: self.slots,
                        places: self.places,
                        panel,
                        requested: d.plan.part(0, 384 * 4),
                        gate: d.gate,
                        gate_scale: d.gate_scale,
                        down: d.down,
                        down_scale: d.down_scale,
                    }
                    .into(),
                );
            }
            let split = 2 * (panel.bytes / 3);
            (d.gate, d.gate_scale) = crate::round::panels(panel.part(0, split), 384, 1152 * 2560);
            (d.down, d.down_scale) = crate::round::panels(panel.from(split), 384, 5120 * 288);
        }
        if pieces == 1 && self.slots < 384 {
            out.push(
                experts::PrefetchRead {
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
        if pieces > 1 && self.slots < 384 && index + 1 == pieces {
            out.push(
                experts::Keep {
                    slots: self.slots,
                    places: self.places,
                    cache: self.cache,
                    history: self.history,
                    status: d.status,
                    rows: rows as i32,
                    ids: all_ids,
                    moves: d.mid,
                    up: d.gate,
                    up_scale: d.gate_scale,
                    down: d.down,
                    down_scale: d.down_scale,
                }
                .into(),
            );
        }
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
