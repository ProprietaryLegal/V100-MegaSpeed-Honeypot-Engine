// SPDX-License-Identifier: Apache-2.0
//! A checked stage packet carries all four FP32 streams and pre.
//! The checked shuttles carry the layer 8 choices, windows and keys.
//! Bank zero's first MiB stays with the writer frames.
use super::*;
use super::layers::Finish;

const LIMIT: u64 = PASS / 4 * 10240;
const CHECKS: u64 = (LIMIT.div_ceil(4096) + 256) * 4;

impl Finish {
    fn shuttle(self, m: &Memory, from: Stage, tag: i32, data: Spot, out: &mut Vec<Step>) {
        let send = m.stage == from;
        let lane = m.rank.index() % 4;
        assert!(data.bytes <= LIMIT && data.at.is_multiple_of(16));
        out.push(links::Shuttle {
            send,
            rank: m.rank.index() as i32,
            peer: (m.rank.index() ^ 4) as i32,
            tag,
            length: bytes(data),
            meta: self.group.space(m).sending.part(0, 32),
            status: m.boxes[lane].part(0, 16),
            rail: Memory::rail(m.rank, 0, 0).part(if from == Stage::First { 1 << 20 } else { 12 << 20 }, data.bytes + 64),
            checks: m.temp.part(0, CHECKS),
            input: send.then_some(data),
            output: (!send).then_some(data),
        }.into());
    }

    fn prefix(self, m: &Memory, out: &mut Vec<Step>) {
        let slot = &m.slots[self.group.slot];
        if self.opening && self.from > 0 {
            for layer in PARTNER {
                self.shuttle(m, Stage::First, layer as i32, slot.rings[&layer], out);
            }
            self.shuttle(m, Stage::First, 20, slot.tails[&14], out);
        }
        // The full prefix is needed only once, when resuming a
        // previous turn. P keeps what it computed for layer 14.
        let before = u64::from(self.from) / 2 * 356;
        if self.opening {
            for (layer, tag) in [(8, 48), (14, 96)] {
                for at in (0..before).step_by(LIMIT as usize) {
                    let data = slot.cache[&layer].part(at, LIMIT.min(before - at));
                    self.shuttle(m, Stage::First, tag + (at / LIMIT) as i32, data, out);
                }
            }
        }
        self.appended(m, Stage::First, 8, 32, out);
    }

    fn appended(self, m: &Memory, from: Stage, layer: usize, tag: i32, out: &mut Vec<Step>) {
        // A 356-byte key can begin between two aligned words.
        let cache = m.slots[self.group.slot].cache[&layer];
        let keys = cache.part(u64::from(self.from) / 2 * 356, self.group.cuts.rows as u64 / 2 * 356);
        let packed = m.q.part(0, keys.bytes);
        if m.stage == from {
            out.push(Step::Copy { from: keys, to: packed });
        }
        self.shuttle(m, from, tag, packed, out);
        if m.stage != from {
            out.push(Step::Copy { from: packed, to: keys });
        }
    }

    pub(super) fn handoff(self, m: &Memory, out: &mut Vec<Step>) {
        let g = self.group;
        let send = m.stage == Stage::First;
        self.prefix(m, out);
        for k in 0..g.cuts.keys() {
            self.shuttle(m, Stage::First, 1 + k as i32, g.saved(m, k).chosen, out);
        }
        for k in 0..g.cuts.keys() {
            let run = g.run(g.cuts.piece(k), PARTNER.start, k);
            assert_eq!(run.rows as u64, PASS);
            let pass = Pass { m, r: &run, v: &m.read };
            out.push(g.told(m, k));
            let unpack = g.saved(m, k).unpack(&pass);
            if send {
                out.extend(unpack);
                out.push(pass.packet(true).into());
            } else {
                out.push(pass.packet(false).into());
                for step in unpack {
                    let Step::Copy { from, to } = step else { unreachable!() };
                    out.push(Step::Copy { from: to, to: from });
                }
            }
        }
    }

    pub(super) fn return_layer(self, m: &Memory, layer: usize, out: &mut Vec<Step>) {
        let slot = &m.slots[self.group.slot];
        self.shuttle(m, Stage::Last, 64 + layer as i32, slot.rings[&layer], out);
        if layer == 14 {
            self.shuttle(m, Stage::Last, 84, slot.tails[&14], out);
            self.appended(m, Stage::Last, 14, 85, out);
        }
    }
}
