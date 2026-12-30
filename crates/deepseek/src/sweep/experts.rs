// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::places::Come;

const SHARED_BYTES: u64 = 5120 * 1152 * 2;

impl Group {
    /// Of a piece alone the processor can take some experts, once its routes are known.
    pub(super) fn is_one(self) -> bool {
        self.cuts.count() == 1
    }

    /// The experts that a layer misses come beside its attention.
    pub(super) fn bring(self, m: &Memory, layer: usize, k: usize, out: &mut Vec<Step>) {
        if self.is_one() {
            return;
        }
        let status = m.boxes[m.rank.index() % 4].part(0, 4);
        let ids = self.space(m).ids.part(0, self.cuts.rows as u64 * 24);
        let span = self.cuts.piece(k);
        let before = k.checked_sub(1).map_or(0, |k| self.cuts.piece(k).start);
        out.extend(m.caches[&layer].bring(status, ids, Come { piece: k, before, start: span.start, end: span.end }));
    }

    /// The experts of all pieces, each expert once for all their rows.
    pub(super) fn together(self, m: &Memory, layer: usize, traffic: Traffic, out: &mut Vec<Step>) {
        let space = self.space(m);
        let rows = self.cuts.rows as u64;
        let rank = m.rank.index() % 4;
        // Keep the front of temp for the shared weights. No other
        // projection uses temp until every piece has posted its result.
        let hidden = m.temp.part(SHARED_BYTES, rows * 10240);
        let flags = (m.stage == Stage::First && self.cuts.count() <= 3 && matches!(traffic, Traffic::Alone | Traffic::Together))
            .then(|| m.route[2].part(0, 770 * 4));
        let product = m.caches[&layer].grouped(
            m.boxes[rank].part(0, 4),
            hidden,
            [space.ids.part(0, rows * 24), space.gains.part(0, rows * 24)],
            flags.map(|f| f.part(0, 384 * 4)),
            self.cuts.piece(self.cuts.count() - 1).start,
            m.read.wide,
        );
        let packed = (0..self.cuts.count()).scan(0, |offset, k| {
            let run = self.run(self.cuts.piece(k), layer, k);
            let bytes = run.rows as u64 * 10240;
            let input = self.saved(m, k).hidden.part(0, bytes);
            let routed = hidden.part(*offset, bytes);
            *offset += bytes;
            Some((run, input, routed))
        });
        let mut bytes = 0;
        for (_, from, to) in packed.clone() {
            out.push(Step::Copy { from, to });
            bytes += to.bytes;
        }
        assert_eq!(bytes, hidden.bytes);
        let reply = if let Some(selected) = flags {
            let prices = m.prices.expect("processor and board times");
            // The individual routers are finished. Their scratch survives
            // the packed product and every shared product in this layer.
            let offsets = m.route[3].part(0, rows * 4);
            out.push(experts::SplitSweep {
                status: product.status,
                rows: product.rows,
                layer: product.layer,
                ids: product.ids,
                places: product.places,
                history: product.history,
                active: product.table.part(0, 385 * 4),
                future_places: None,
                future_history: None,
                priority: None,
                processor: prices.part(0, 16),
                links: prices.part(if traffic == Traffic::Together { 32 } else { 16 }, 16),
                selected,
            }.into());
            if let Some(mail) = m.processor_mail {
                out.push(experts::SweepSend {
                    status: product.status,
                    rows: product.rows,
                    layer: product.layer,
                    hidden,
                    ids: product.ids,
                    gains: product.gains,
                    mail,
                    selected,
                    offsets,
                }.into());
            }
            // Finish sending the rows before any rank starts the remaining copies.
            out.push(Step::Copy { from: space.meta.part(0, 32), to: m.meta });
            let run = self.run(self.cuts.piece(0), layer, 0);
            let pass = Pass { m, r: &run, v: &m.read };
            let (mut sent, _) = pass.read_board(layer);
            out.push(sent());
            m.processor_mail.map(|mail| (mail, selected, offsets))
        } else {
            None
        };
        out.push(product.into());

        for (k, (run, input, routed)) in packed.enumerate() {
            let saved = self.saved(m, k);
            let live = saved.live(m);
            let pass = Pass { m, r: &run, v: &live };
            out.push(Step::Copy {
                from: space.meta.part(32 * k as u64, 32),
                to: m.meta,
            });
            pass.shared_product(layer, input, out);
            if let Some((mail, selected, offsets)) = reply {
                let start = self.cuts.piece(k).start as u64;
                out.push(experts::SweepSum {
                    status: product.status,
                    rows: run.rows,
                    mail,
                    selected,
                    offsets: offsets.part(start * 4, run.rows as u64 * 4),
                    sum: m.result,
                }.into());
            }
            let d = pass.posted(m.hidden, run.rows);
            out.push(
                experts::SweepPost {
                    rows: run.rows,
                    rank: d.rank,
                    cards: d.cards,
                    stride: d.stride,
                    box0: d.box0,
                    box1: d.box1,
                    box2: d.box2,
                    box3: d.box3,
                    routed,
                    shared: m.result,
                    output: d.hidden,
                }
                .into(),
            );
            if let Some(write) = pass.read_sum(m.hidden, saved.mix, out) {
                out.push(write.into());
            }
            let (mut release, _) = pass.read_board(layer);
            out.push(release());
        }
    }
}
