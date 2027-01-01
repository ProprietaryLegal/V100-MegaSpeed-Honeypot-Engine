// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::places::{Come, Half};

const SHARED_BYTES: u64 = 5120 * 1152 * 2;

impl Group {
    /// Of a piece alone the processor can take some experts, once its routes are known.
    pub(super) fn is_one(self) -> bool {
        self.cuts.count() == 1
    }

    /// The rows of so many pieces ask for nearly every expert of a layer. All that are absent come before anybody has asked for them, and the
    /// processor takes no part (`Turn::asks_processor`).
    fn asks_for_all(self) -> bool {
        self.cuts.count() > 3
    }

    /// Whose experts the group sends for while it computes this layer's: the next one's in `range`,
    /// or behind layer 19 of a full 20-layer group layer 0's, if the next group has as many pieces.
    /// Odd-length paired ranges (`0..9` and `9..20`) do not wrap because their first and last layers
    /// share the same bank table parity (`0` and `8`, `9` and `19`).
    fn follows(self, layer: usize, range: Range<usize>) -> Option<usize> {
        if !self.asks_for_all() {
            return None;
        }
        if layer + 1 < range.end {
            Some(layer + 1)
        } else if range == (0..20) && self.after > 3 * Cuts::FULL {
            Some(0)
        } else {
            None
        }
    }

    /// Whether this group sends for layer 0's missing experts behind layer 19 (`follows(19, 0..20)`).
    pub(crate) fn has_head_start(p: &Prompt, of: usize) -> bool {
        if !Self::is(p) {
            return false;
        }
        let end = p.from.plus(p.rows).0 as usize;
        let after = p.words.len() - end;
        let ends = matches!(p.depth, Depth::Alone { from: 20 });
        let cuts = Cuts::new(p.rows.0 as usize, ends);
        let full_group = of == 20 * (cuts.count() + 1) || of == 20 * (cuts.count() + 1) + 1 + if ends { 20 } else { 0 };
        full_group && cuts.count() > 3 && after > 3 * Cuts::FULL
    }

    /// Before a piece's attention: the experts to come. The host needs their list some time before it sends them.
    pub(super) fn choose(self, m: &Memory, layer: usize, k: usize, range: Range<usize>, out: &mut Vec<Step>) {
        if self.is_one() {
            return;
        }
        let status = m.boxes[m.rank.index() % 4].part(0, 4);
        let ids = self.space(m).ids.part(0, self.cuts.rows as u64 * 24);
        if !self.asks_for_all() {
            let span = self.cuts.piece(k);
            let before = k.checked_sub(1).map_or(0, |k| self.cuts.piece(k).start);
            return out.push(m.caches[&layer].choose(status, ids, Come { piece: k, before, start: span.start, end: span.end }));
        }
        if (layer, k) == (range.start, 0) {
            out.push(m.caches[&range.start].choose_all(status, ids));
        }
        if k + 1 == self.cuts.count() && let Some(next) = self.follows(layer, range) {
            out.push(m.caches[&next].choose_all(status, ids));
        }
    }

    /// Behind that attention's own steps: so the card has work while the host waits for the list and sends for the experts.
    pub(super) fn send_for(self, m: &Memory, layer: usize, k: usize, range: Range<usize>, out: &mut Vec<Step>) {
        let status = m.boxes[m.rank.index() % 4].part(0, 4);
        let cache = &m.caches[&layer];
        if self.is_one() {
        } else if !self.asks_for_all() {
            out.push(cache.bring(status, k, Half::Both, false));
        } else if (layer, k) == (range.start, 0) {
            out.extend([Half::Up, Half::Down].map(|half| cache.bring(status, 0, half, false)));
        }
    }

    /// The experts of all pieces, each expert once for all their rows.
    pub(super) fn together(self, m: &Memory, layer: usize, range: Range<usize>, traffic: Traffic, out: &mut Vec<Step>) {
        let space = self.space(m);
        let rows = self.cuts.rows as u64;
        let rank = m.rank.index() % 4;
        // Keep the front of temp for the shared weights. No other
        // projection uses temp until every piece has posted its result.
        let hidden = m.temp.part(SHARED_BYTES, rows * 10240);
        let flags = (!self.asks_for_all() && matches!(traffic, Traffic::Alone | Traffic::Together))
            .then(|| m.route[2].part(0, 770 * 4));
        let first = if self.asks_for_all() { 0 } else { self.cuts.piece(self.cuts.count() - 1).start };
        let product = m.caches[&layer].grouped(
            m.boxes[rank].part(0, 4),
            hidden,
            [space.ids.part(0, rows * 24), space.gains.part(0, rows * 24)],
            flags.map(|f| f.part(0, 384 * 4)),
            first,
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
            let links = prices.part(if traffic == Traffic::Together { 32 } else { 16 }, 16);
            out.push(product.split(prices.part(0, 16), links, selected));
            if let Some(mail) = m.processor_mail {
                out.push(experts::SweepSend {
                    status: product.status,
                    rows: product.rows(),
                    layer: layer as i32,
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
        let next = self.follows(layer, range).map(|next| &m.caches[&next]);
        product.all([Half::Up, Half::Down].map(|half| next.map(|cache| cache.bring(product.status, 0, half, true))), out);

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
