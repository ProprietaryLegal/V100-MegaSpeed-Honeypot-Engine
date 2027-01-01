// SPDX-License-Identifier: Apache-2.0
//! The same steps run on each of a board's four ranks. Only the rank's
//! cut of the matrices, the sum boxes and its stage rail differ.
use crate::Stage;
use crate::family::{Fast, Live, Memory, Multi, STRIDE};
use crate::share::{Job, Run, Shape, Share};
use crate::sight::Choice;
use desk::Order;
use doors::{Launch, attention, experts, links, state};
use model::{Spot, Step};
use std::ops::Range;

/// The single rule for whether a pass of `rows` rows runs through `Pass::six_layers`
/// (`ExpertsHostSix` + `LinksHostSettle` on offloaded boards).
pub(crate) const fn uses_six(rows: i32) -> bool {
    rows <= 6
}
const _: () = assert!(!uses_six(desk::ALONE as i32));

/// Whether `order` runs through `Pass::six_layers` on `board` (owning `board_layers`)
/// on an offloaded fast board. Both `Pass::run` and `Keeper` ask [`uses_six`].
pub(crate) fn order_runs_six(order: &Order, board: usize, board_layers: &Range<usize>) -> bool {
    if let Some(r) = crate::share::writing(order) {
        return uses_six(r.rows.0 as i32) && !board_layers.is_empty();
    }
    let Some((p, first, end, of)) = crate::share::prompt(order, board) else {
        return false;
    };
    if crate::read::sweep::Group::is(p) {
        return false;
    }
    let layers = crate::share::prompt_layers(p, board_layers, first, end, of);
    uses_six(p.rows.0 as i32) && !layers.is_empty()
}

pub(crate) fn bytes(s: Spot) -> i32 {
    i32::try_from(s.bytes).expect("weight span fits the door")
}

// A write borrows the cache's layout without changing its prompt policy.
// Work out the directory and local planes once, when the steps are built.
/// What the programs of a layer have to know that asks the processor for the experts that it misses.
#[derive(Clone, Copy)]
struct Hosted {
    layer: i32,
    /// The board's exchange with the processor.
    mail: Spot,
    /// The number of this round.
    turn: Spot,
    /// What the expert program leaves for the sum behind it.
    asked: Spot,
}

// The host path has no carried quarters to install after a round.
fn host_round(h: Hosted, rank: usize, shares: Spot, d: experts::PlacedSix) -> Step {
    experts::HostSix {
        layer: h.layer, rank: rank as i32, mail: h.mail, turn: h.turn, asked: h.asked, shares,
        slots: d.slots, places: d.places, cache: d.cache,
        status: d.status, rows: d.rows, hidden: d.hidden, router: d.router, bias: d.bias,
        sums: d.sums, half: d.half, pre: d.pre, mix: d.mix,
        up: d.up, up_scale: d.up_scale, down: d.down, down_scale: d.down_scale,
        codes0: d.codes0, high0: d.high0, scale0: d.scale0,
        codes1: d.codes1, high1: d.high1, scale1: d.scale1,
        low: d.low, step: d.step, top: d.top, scores: d.scores,
        weights: d.weights, ids: d.ids, jobs: d.jobs, work: d.work,
        middle: d.middle, routes: d.routes, shared: d.shared,
    }.into()
}

fn sum(m: &Memory, rows: i32) -> Step {
    let [box0, box1, b, c] = m.boxes;
    links::Sum {
        rank: (m.rank.index() % 4) as i32,
        cards: 4,
        stride: STRIDE as i32,
        box0,
        box1,
        box2: Some(b),
        box3: Some(c),
        rows,
        width: 5120,
        hidden: m.result,
    }
    .into()
}

/// The arrays of a span, one behind the other, each at a multiple of 256 bytes.
pub(crate) struct Arrays(pub(crate) Spot);
impl Arrays {
    pub(crate) fn take(&mut self, bytes: u64) -> Spot {
        let array = self.0.part(0, bytes);
        self.0 = self.0.from(bytes.next_multiple_of(256).min(self.0.bytes));
        array
    }
    /// The planes of a Q5_K matrix: low bits, fifth bits, scales.
    fn five(&mut self, n: u64, k: u64) -> [Spot; 3] {
        [2, 8, 8].map(|part| self.take(n * k / part))
    }
    pub(crate) fn end(self) {
        assert_eq!(self.0.bytes, 0, "a span with more than its arrays");
    }
}

/// All experts' codes, so many bytes each, then all their scales.
pub(crate) fn panels(all: Spot, experts: u64, codes: u64) -> (Spot, Spot) {
    (all.part(0, experts * codes), all.from(experts * codes))
}

/// Target-layer routed expert `(up, up_scale)` and `(down, down_scale)` panels: separate packed `u64`
/// scale spans on 12-card fast packs, or split from the host-backed packed panel on 8/4-card offloaded packs.
pub(crate) fn expert_panels(m: &Memory, i: usize) -> ((Spot, Spot), (Spot, Spot)) {
    let w = |name: &str| m.span(&format!("{i}.{name}"));
    if let (Some(up_scale), Some(down_scale)) = (m.try_span(&format!("{i}.up_scale")), m.try_span(&format!("{i}.down_scale"))) {
        ((w("up"), up_scale), (w("down"), down_scale))
    } else {
        (panels(w("up"), 384, 1152 * 2560), panels(w("down"), 384, 5120 * 288))
    }
}

pub(crate) struct Pass<'a> {
    pub(crate) m: &'a Memory,
    pub(crate) r: &'a Run,
    pub(crate) v: &'a Live,
}

impl Pass<'_> {
    /// Multi-chat stage transfer (`2..=4` chats, up to 8 rows).
    pub(crate) fn stage_eight(&self, chats: &[(usize, i32)], send: bool) -> Step {
        let Self { m, r, v } = *self;
        let edge = m.rank.index() / 4 - usize::from(!send);
        let crosses_20 = m.rank.count() == 12 && edge == 1;
        let [box0, box1, box2, box3] = m.boxes;
        let row_at = |c: usize| chats.get(c).map_or(0, |&(_, rc)| rc);
        let meta_at = |c: usize| (c < chats.len()).then(|| m.chat_meta(c));
        let mirror_at = |c: usize| {
            crosses_20
                .then(|| chats.get(c).map(|&(slot, _)| m.slots[slot].cache[&20]))
                .flatten()
        };
        let has_chosen = crosses_20 && m.yp_cut() == pack::deepseek::BALANCED_YP;
        let peer = if send {
            units::stage_peer(m.rank.count(), m.rank.index()).expect("outgoing stage peer")
        } else {
            m.rank
                .index()
                .checked_sub(4)
                .filter(|&from| units::may_send(m.rank.count(), units::Wire::Stage, from, m.rank.index()))
                .expect("incoming stage peer")
        } as i32;
        links::StageEight {
            rank: (m.rank.index() % 4) as i32,
            peer,
            stride: STRIDE as i32,
            box0,
            box1,
            box2,
            box3,
            rows: r.rows,
            chats: chats.len() as i32,
            send: i32::from(send),
            groups: m.cap as i32,
            rows0: row_at(0),
            rows1: row_at(1),
            rows2: row_at(2),
            rows3: row_at(3),
            meta0: m.chat_meta(0),
            meta1: meta_at(1),
            meta2: meta_at(2),
            meta3: meta_at(3),
            rail: Memory::frame(m.rank, edge, r.bank, true),
            checks: m.temp,
            wide: v.wide,
            pre: v.pre,
            mirror0: mirror_at(0),
            mirror1: mirror_at(1),
            mirror2: mirror_at(2),
            mirror3: mirror_at(3),
            blocks: crosses_20.then_some(v.blocks),
            chosen: has_chosen.then(|| v.chosen.part(0, r.rows as u64 * 2048)),
        }
        .into()
    }

    pub(crate) fn stage(&self, send: bool) -> Step {
        self.packet(send).into()
    }

    pub(crate) fn packet(&self, send: bool) -> links::Stage {
        let Self { m, r, v } = *self;
        let edge = m.rank.index() / 4 - usize::from(!send);
        let crosses_20 = m.rank.count() == 12 && edge == 1;
        let hidden = !(crosses_20 && r.job == Job::Short);
        let [box0, box1, box2, box3] = m.boxes;
        let peer = if send {
            units::stage_peer(m.rank.count(), m.rank.index()).expect("outgoing stage peer")
        } else {
            m.rank
                .index()
                .checked_sub(4)
                .filter(|&from| units::may_send(m.rank.count(), units::Wire::Stage, from, m.rank.index()))
                .expect("incoming stage peer")
        } as i32;
        links::Stage {
            rank: (m.rank.index() % 4) as i32,
            stride: STRIDE as i32,
            box0,
            box1,
            box2,
            box3,
            rows: r.rows,
            send: i32::from(send),
            groups: m.cap as i32,
            peer,
            turn: r.job == Job::Write,
            checks: m.temp,
            meta: m.meta,
            rail: if r.job == Job::Write {
                let has_multi = m.fast.as_ref().and_then(|f| f.multi.as_ref()).is_some();
                Memory::frame(m.rank, edge, r.bank, has_multi)
            } else {
                Memory::rail(m.rank, edge, r.bank)
            },
            wide: hidden.then_some(v.wide),
            pre: hidden.then_some(v.pre),
            mirror: crosses_20.then(|| m.slots[r.slot].cache[&20]),
            blocks: (crosses_20 && hidden).then_some(v.blocks),
            chosen: (crosses_20 && hidden && m.yp_cut() == pack::deepseek::BALANCED_YP).then_some(v.chosen),
        }
    }

    /// The four cards' parts of a half, the streams with them, and the normalized input of the half that `next` belongs to.
    fn settle(&self, f: &Fast, part: Spot, mix: Spot, routes: bool, next: Spot) -> Step {
        self.settled(f, part, mix, routes, next).into()
    }

    fn settle_tap(&self, f: &Fast, part: Spot, mix: Spot, routes: bool, next: Spot, tap: Option<Spot>) -> Step {
        let d = self.settled(f, part, mix, routes, next);
        match tap {
            Some(tap) => links::SixSettleTap {
                rows: d.rows, rank: d.rank, status: d.status, mail0: d.mail0, mail1: d.mail1, mail2: d.mail2, mail3: d.mail3,
                part: d.part, routes: d.routes, weights: d.weights, mix: d.mix, pre: d.pre, next: d.next, wide: d.wide,
                hidden: d.hidden, sums: d.sums, told: d.told, tap,
            }.into(),
            None => d.into(),
        }
    }

    fn settled(&self, f: &Fast, part: Spot, mix: Spot, routes: bool, next: Spot) -> links::SixSettle {
        let Self { m, r, v } = *self;
        let rank = m.rank.index() % 4;
        let [mail0, mail1, mail2, mail3] = f.settle;
        links::SixSettle {
            rows: r.rows,
            rank: rank as i32,
            status: m.boxes[rank].part(0, 256),
            mail0,
            mail1,
            mail2,
            mail3,
            part,
            routes: routes.then_some(f.routes),
            weights: routes.then_some(f.weights),
            mix,
            pre: v.pre,
            next,
            wide: v.wide,
            hidden: m.hidden,
            sums: f.sums,
            told: f.told,
        }
    }

    /// The same behind experts of which the processor has computed some.
    fn settle_hosted(&self, f: &Fast, h: Hosted, next: Spot, tap: Option<Spot>) -> Step {
        let d = self.settled(f, self.m.result, self.m.mix, true, next);
        match tap {
            Some(tap) => links::HostSettleTap {
                rows: d.rows, rank: d.rank, status: d.status, mail0: d.mail0, mail1: d.mail1, mail2: d.mail2, mail3: d.mail3,
                part: d.part, routes: f.routes, weights: f.weights, mix: d.mix, pre: d.pre, next: d.next, wide: d.wide,
                hidden: d.hidden, sums: d.sums, told: d.told,
                asked: h.asked, reply: h.mail, turn: h.turn, layer: h.layer, tap,
            }.into(),
            None => links::HostSettle {
                rows: d.rows, rank: d.rank, status: d.status, mail0: d.mail0, mail1: d.mail1, mail2: d.mail2, mail3: d.mail3,
                part: d.part, routes: f.routes, weights: f.weights, mix: d.mix, pre: d.pre, next: d.next, wide: d.wide,
                hidden: d.hidden, sums: d.sums, told: d.told,
                asked: h.asked, reply: h.mail, turn: h.turn, layer: h.layer,
            }.into(),
        }
    }

    /// The Engram before layer `i`.
    fn engram(&self, i: usize, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rows = r.rows;
        let features = m.features[usize::from(i == 14)];
        let Some(mails) = m.fast.as_ref().and_then(|f| f.gather).filter(|_| rows <= 6) else {
            let matrix = m.span(&format!("{i}.engram"));
            out.push(state::Engram { rows, span: bytes(matrix), features, matrix, wide: v.wide, temp: m.temp }.into());
            return;
        };
        let rank = m.rank.index() % 4;
        let mut arrays = Arrays(m.span(&format!("{i}.six.engram")));
        let [codes0, high0, scale0] = arrays.five(6400, 6144);
        let weight = arrays.take(4 * 5120 * 4);
        arrays.end();
        let mut room = Arrays(m.temp);
        let [table, part, vectors] = [6144, 6400, 4 * 6400].map(|width| room.take(6 * width * 2));
        let [mail0, mail1, mail2, mail3] = mails;
        out.push(state::EngramRows { rows, features, output: table }.into());
        out.push(attention::LatentEngram { hidden: table, codes0, high0, scale0, output: part }.into());
        out.push(links::SixGather { rows, rank: rank as i32, status: m.boxes[rank].part(0, 256), mail0, mail1, mail2, mail3, part, output: vectors }.into());
        out.push(state::EngramGate { rows, vectors, weight, wide: v.wide }.into());
    }

    /// The Engram before layer `i` for a multi-chat round of up to 8 rows.
    pub(crate) fn engram_eight(&self, multi: &Multi, i: usize, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rows = r.rows;
        let features = m.features[usize::from(i == 14)];
        let mails = multi.gather.expect("board X has 8-row Engram mails");
        let rank = m.rank.index() % 4;
        let mut arrays = Arrays(m.span(&format!("{i}.six.engram")));
        let [codes0, high0, scale0] = arrays.five(6400, 6144);
        let weight = arrays.take(4 * 5120 * 4);
        arrays.end();
        let mut room = Arrays(m.temp);
        let [table, part, vectors] = [6144, 6400, 4 * 6400].map(|width| room.take(8 * width * 2));
        let [mail0, mail1, mail2, mail3] = mails;
        out.push(state::EngramRows8 { rows, features, output: table }.into());
        out.push(attention::EightEngram { hidden: table, codes0, high0, scale0, output: part }.into());
        out.push(
            links::EightGather {
                rows,
                rank: rank as i32,
                status: m.boxes[rank].part(0, 256),
                mail0,
                mail1,
                mail2,
                mail3,
                part,
                output: vectors,
            }
            .into(),
        );
        out.push(state::EngramGate8 { rows, vectors, weight, wide: v.wide }.into());
    }

    pub(crate) fn settle_eight(&self, multi: &Multi, part: Spot, mix: Spot, routes: bool, next: Spot) -> Step {
        let Self { m, r, v } = *self;
        let rank = m.rank.index() % 4;
        let [mail0, mail1, mail2, mail3] = multi.settle;
        links::EightSettle {
            rows: r.rows,
            rank: rank as i32,
            status: m.boxes[rank].part(0, 256),
            mail0,
            mail1,
            mail2,
            mail3,
            part,
            routes: routes.then_some(multi.routes),
            weights: routes.then_some(multi.weights),
            mix,
            pre: v.pre,
            next,
            wide: v.wide,
            hidden: m.hidden,
            sums: multi.sums,
            told: multi.told,
        }
        .into()
    }

    fn settle_eight_tap(&self, multi: &Multi, part: Spot, mix: Spot, routes: bool, next: Spot, tap: Option<Spot>) -> Step {
        let Self { m, r, v } = *self;
        let rank = m.rank.index() % 4;
        let [mail0, mail1, mail2, mail3] = multi.settle;
        match tap {
            Some(tap) => links::EightSettleTap {
                rows: r.rows,
                rank: rank as i32,
                status: m.boxes[rank].part(0, 256),
                mail0,
                mail1,
                mail2,
                mail3,
                part,
                routes: routes.then_some(multi.routes),
                weights: routes.then_some(multi.weights),
                mix,
                pre: v.pre,
                next,
                wide: v.wide,
                hidden: m.hidden,
                sums: multi.sums,
                told: multi.told,
                tap,
            }
            .into(),
            None => self.settle_eight(multi, part, mix, routes, next),
        }
    }

    fn eight_layer(&self, f: &Fast, multi: &Multi, (chats, head_base): (&[(usize, i32)], usize), i: usize, last: bool, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rows = r.rows;
        let w = |name: &str| m.span(&format!("{i}.{name}"));
        if (37..40).contains(&i) && i == r.layers.start {
            out.push(state::Tap { rows, wide: v.wide, mean: v.taps[i - 37] }.into());
        }
        let tap_next = (!last && (36..39).contains(&i)).then(|| v.taps[i - 36]);
        self.attend_eight(f, multi, chats, head_base, i, out);
        out.push(self.settle_eight(multi, m.result, m.mix, false, w("ffn")));
        let mut arrays = Arrays(w("six.shared"));
        let [codes0, high0, scale0] = arrays.five(576, 5120);
        let [codes1, high1, scale1] = arrays.five(576, 5120);
        let third = 160 * 18 * 32;
        let [low, step, top] = [16, 8, 4].map(|bytes| arrays.take(third * bytes));
        arrays.end();
        let next = if last { w("attn") } else { m.span(&format!("{}.attn", i + 1)) };
        if let Some(exl3) = m.exl3.get(&i) {
            out.push(
                experts::CrewEight {
                    status: m.boxes[m.rank.index() % 4].part(0, 4),
                    rows,
                    hidden: m.hidden,
                    router: w("router"),
                    bias: w("bias"),
                    sums: multi.sums,
                    half: w("ffn"),
                    pre: v.pre,
                    mix: m.mix,
                    codes0,
                    high0,
                    scale0,
                    codes1,
                    high1,
                    scale1,
                    low,
                    step,
                    top,
                    scores: multi.scores,
                    weights: multi.weights,
                    ids: multi.ids,
                    jobs: multi.jobs,
                    work: f.work,
                    middle: multi.middle,
                    routes: multi.routes,
                    shared: m.result,
                    slots: exl3.native_count,
                    places: exl3.native_local,
                    cache: exl3.native_cache,
                    held: exl3.held,
                    words: exl3.words,
                    local: exl3.local,
                    blocks: exl3.blocks,
                    bits: exl3.bits,
                    off: exl3.off,
                    scales: exl3.scales,
                    tr: exl3.tr,
                    scratch: m.temp,
                }
                .into(),
            );
            out.push(self.settle_eight_tap(multi, m.result, m.mix, true, next, tap_next));
            return;
        }
        let ((up, up_scale), (down, down_scale)) = expert_panels(m, i);
        out.push(
            experts::EightMoe {
                status: m.boxes[m.rank.index() % 4].part(0, 4),
                rows,
                hidden: m.hidden,
                router: w("router"),
                bias: w("bias"),
                sums: multi.sums,
                half: w("ffn"),
                pre: v.pre,
                mix: m.mix,
                up,
                up_scale,
                down,
                down_scale,
                codes0,
                high0,
                scale0,
                codes1,
                high1,
                scale1,
                low,
                step,
                top,
                scores: multi.scores,
                weights: multi.weights,
                ids: multi.ids,
                jobs: multi.jobs,
                work: f.work,
                middle: multi.middle,
                routes: multi.routes,
                shared: m.result,
            }
            .into(),
        );
        out.push(self.settle_eight_tap(multi, m.result, m.mix, true, next, tap_next));
    }

    fn eight_layers(&self, f: &Fast, multi: &Multi, chats: &[(usize, i32)], head_base: usize, take: [bool; 2], out: &mut Vec<Step>) {
        let layers = self.r.layers.clone();
        let both = layers.start <= 1;
        let mut counts = [0i32; 4];
        let mut metas = [None; 4];
        let mut pos_i = [None; 4];
        let mut val_i = [None; 4];
        let mut ang_i = [None; 4];
        let mut pos_n = [None; 4];
        let mut val_n = [None; 4];
        let mut ang_n = [None; 4];
        for (c, &(_slot, rc)) in chats.iter().enumerate() {
            counts[c] = rc;
            metas[c] = Some(self.m.chat_meta(head_base + c));
            let [pi, vi, ai] = multi.clock(c, true);
            pos_i[c] = Some(pi);
            val_i[c] = Some(vi);
            ang_i[c] = Some(ai);
            if both {
                let [pn, vn, an] = multi.clock(c, false);
                pos_n[c] = Some(pn);
                val_n[c] = Some(vn);
                ang_n[c] = Some(an);
            }
        }
        out.push(
            attention::EightClock {
                counts,
                both,
                meta0: metas[0].expect("first chat meta"),
                meta1: metas[1],
                meta2: metas[2],
                meta3: metas[3],
                positions0: pos_i[0].expect("first chat positions"),
                positions1: pos_i[1],
                positions2: pos_i[2],
                positions3: pos_i[3],
                valid0: val_i[0].expect("first chat valid"),
                valid1: val_i[1],
                valid2: val_i[2],
                valid3: val_i[3],
                angles0: ang_i[0].expect("first chat angles"),
                angles1: ang_i[1],
                angles2: ang_i[2],
                angles3: ang_i[3],
                near_positions0: pos_n[0],
                near_positions1: pos_n[1],
                near_positions2: pos_n[2],
                near_positions3: pos_n[3],
                near_valid0: val_n[0],
                near_valid1: val_n[1],
                near_valid2: val_n[2],
                near_valid3: val_n[3],
                near_angles0: ang_n[0],
                near_angles1: ang_n[1],
                near_angles2: ang_n[2],
                near_angles3: ang_n[3],
            }
            .into(),
        );
        for i in layers.clone() {
            let changed = Self::changed(i, take);
            if changed {
                self.engram_eight(multi, i, out);
            }
            if changed || i == layers.start {
                out.push(self.settle_eight(multi, multi.nothing, multi.same, false, self.m.span(&format!("{i}.attn"))));
            }
            self.eight_layer(f, multi, (chats, head_base), i, i + 1 == layers.end, out);
        }
        if self.r.finish && self.m.stage == Stage::X {
            self.engram_eight(multi, 14, out);
        }
    }

    /// What a layer's attention reads, where no exchange of the layer before it has left it.
    fn open(&self, f: &Fast, i: usize, out: &mut Vec<Step>) {
        out.push(self.settle(f, f.nothing, f.same, false, self.m.span(&format!("{i}.attn"))));
    }

    /// The coefficients with which this half ends. A block more of the launch in which its attention reads makes them; the exchange behind is the first to
    /// want them. `sums`: what the exchange before it left of these `rows`.
    pub(crate) fn late(&self, rows: i32, sums: Spot, half: Spot, attention: &mut [Step]) {
        let given = (rows, Some(sums), Some(half), Some(self.v.pre), Some(self.m.mix));
        let reads = attention.iter_mut().filter_map(|step| match step {
            Step::Run(Launch::AttentionLatentNear(d)) => Some((&mut d.late, &mut d.sums, &mut d.half, &mut d.pre, &mut d.mix)),
            Step::Run(Launch::AttentionLatentMixed(d)) => Some((&mut d.late, &mut d.sums, &mut d.half, &mut d.pre, &mut d.mix)),
            Step::Run(Launch::AttentionLatentAttend(d)) => Some((&mut d.late, &mut d.sums, &mut d.half, &mut d.pre, &mut d.mix)),
            Step::Run(Launch::DraftSparkAttend(d)) => Some((&mut d.late, &mut d.sums, &mut d.half, &mut d.pre, &mut d.mix)),
            _ => None,
        });
        let count = reads.map(|(late, sums, half, pre, mix)| (*late, *sums, *half, *pre, *mix) = given).count();
        assert_eq!(count, 1, "an attention reads in one launch");
    }

    /// A layer of the target for up to six rows, with the programs of the fast round. `last`: nothing of this round follows it here.
    fn six(&self, f: &Fast, i: usize, last: bool, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rows = r.rows;
        let w = |name: &str| m.span(&format!("{i}.{name}"));
        if (37..40).contains(&i) && i == r.layers.start {
            out.push(state::Tap { rows, wide: v.wide, mean: v.taps[i - 37] }.into());
        }
        let tap_next = (!last && (36..39).contains(&i)).then(|| v.taps[i - 36]);
        let first = out.len();
        self.attend(i, out);
        self.late(rows, f.sums, w("attn"), &mut out[first..]);
        out.push(self.settle(f, m.result, m.mix, false, w("ffn")));
        let mut arrays = Arrays(w("six.shared"));
        let [codes0, high0, scale0] = arrays.five(576, 5120);
        let [codes1, high1, scale1] = arrays.five(576, 5120);
        let third = 160 * 18 * 32;
        let [low, step, top] = [16, 8, 4].map(|bytes| arrays.take(third * bytes));
        arrays.end();
        let next = if last { w("attn") } else { m.span(&format!("{}.attn", i + 1)) };
        if let Some(exl3) = m.exl3.get(&i) {
            out.push(
                experts::CrewSix {
                    status: m.boxes[m.rank.index() % 4].part(0, 4),
                    rows,
                    hidden: m.hidden,
                    router: w("router"),
                    bias: w("bias"),
                    sums: f.sums,
                    half: w("ffn"),
                    pre: v.pre,
                    mix: m.mix,
                    codes0,
                    high0,
                    scale0,
                    codes1,
                    high1,
                    scale1,
                    low,
                    step,
                    top,
                    scores: f.scores,
                    weights: f.weights,
                    ids: f.ids,
                    jobs: f.jobs,
                    work: f.work,
                    middle: f.middle,
                    routes: f.routes,
                    shared: m.result,
                    slots: exl3.native_count,
                    places: exl3.native_local,
                    cache: exl3.native_cache,
                    held: exl3.held,
                    words: exl3.words,
                    local: exl3.local,
                    blocks: exl3.blocks,
                    bits: exl3.bits,
                    off: exl3.off,
                    scales: exl3.scales,
                    tr: exl3.tr,
                    scratch: m.temp,
                }
                .into(),
            );
            out.push(self.settle_tap(f, m.result, m.mix, true, next, tap_next));
            return;
        }
        let ((up, up_scale), (down, down_scale)) = expert_panels(m, i);
        let moe = experts::SixMoe {
            status: m.boxes[m.rank.index() % 4].part(0, 4),
            rows,
            hidden: m.hidden,
            router: w("router"),
            bias: w("bias"),
            sums: f.sums,
            half: w("ffn"),
            pre: v.pre,
            mix: m.mix,
            up,
            up_scale,
            down,
            down_scale,
            codes0,
            high0,
            scale0,
            codes1,
            high1,
            scale1,
            low,
            step,
            top,
            scores: f.scores,
            weights: f.weights,
            ids: f.ids,
            jobs: f.jobs,
            work: f.work,
            middle: f.middle,
            routes: f.routes,
            shared: m.result,
        };
        match m.caches.get(&i) {
            Some(cache) if m.team.is_some() => {
                let start = out.len();
                cache.write(moe, m.temp, out);
                match out[start..] {
                    [Step::Run(Launch::ExpertsPlacedSix(d))]
                    | [Step::Run(Launch::ExpertsPlacedSix(d)), Step::Run(Launch::ExpertsKeepSix(_))] => {
                        out.truncate(start);
                        let h = Hosted { layer: i as i32, mail: m.quarters.expect("the exchange of a board whose processor writes"), turn: m.turn, asked: d.carried.part(0, 16) };
                        out.push(host_round(h, m.rank.index() % 4, cache.shares, d));
                        out.push(self.settle_hosted(f, h, next, tap_next));
                        return;
                    }
                    _ => panic!("unknown expert write layout at layer {i}"),
                }
            }
            Some(cache) => cache.write(moe, m.temp, out),
            None => out.push(moe.into()),
        }
        out.push(self.settle_tap(f, m.result, m.mix, true, next, tap_next));
    }

    pub(crate) fn layer(&self, i: usize, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let draft = i >= 40;
        let rows = if draft { 5 } else { r.rows };
        let w = |name| m.span(&format!("{i}.{name}"));
        let mix = |matrix| {
            Step::from(state::Sinkhorn {
                rows,
                span: bytes(matrix),
                wide: v.wide,
                matrix,
                pre: v.pre,
                hidden: m.hidden,
                mix: m.mix,
            })
        };
        let combine = |out: &mut Vec<Step>, ahead| {
            if rows <= 6 {
                let rank = m.rank.index() % 4;
                let [mail0, mail1, mail2, mail3] = m.mails;
                out.push(
                    links::Carry {
                        rows,
                        rank: rank as i32,
                        status: m.boxes[rank].part(0, 256),
                        mail0,
                        mail1,
                        mail2,
                        mail3,
                        partial: m.result,
                        mix: m.mix,
                        wide: v.wide,
                        ahead,
                    }
                    .into(),
                );
            } else {
                out.push(sum(m, rows));
                out.push(
                    state::Transport {
                        shares: 1,
                        rows,
                        mix: m.mix,
                        result: m.result,
                        wide: v.wide,
                    }
                    .into(),
                );
            }
        };
        if (37..40).contains(&i) {
            out.push(
                state::Tap {
                    rows,
                    wide: v.wide,
                    mean: v.taps[i - 37],
                }
                .into(),
            );
        }
        out.push(mix(w("attn")));
        self.attend(i, out);
        combine(out, Some(w("ffn")));
        out.push(mix(w("ffn")));
        let (count, picks) = if draft { (128, 3) } else { (384, 6) };
        let [gains, perm, ids, offsets] = m.route;
        let Choice { bias, kinds, picture_bias } = self.choice(i);
        out.push(
            experts::RankSlots {
                rows,
                count,
                picks,
                hidden: m.hidden,
                router: w("router"),
                bias,
                gains,
                perm,
                ids,
                offsets,
                kinds,
                picture_bias,
            }
            .into(),
        );
        let matrix = w("bank");
        let panels = m.fast.is_some();
        out.push(
            experts::Bank {
                rows,
                picks,
                rank: (m.rank.index() % 4) as i32,
                count,
                blocks: i32::try_from(matrix.bytes / 256).expect("bank block count"),
                lines: (!panels).then(|| w("lines")),
                up: panels.then(|| w("up")),
                down: panels.then(|| w("down")),
                hidden: m.hidden,
                gains,
                perm,
                ids,
                offsets,
                matrix,
                temp: m.temp,
                partial: m.result,
            }
            .into(),
        );
        let end = if draft { 43 } else { r.layers.end };
        combine(
            out,
            (i + 1 < end).then(|| m.span(&format!("{}.attn", i + 1))),
        );
    }

    /// Before which layers of this part the Engram stands (`take`: before layer 1, before layer 14).
    fn changed(i: usize, take: [bool; 2]) -> bool {
        (i == 1 && take[0]) || (i == 14 && take[1])
    }
    /// The part's layers with the reference's programs.
    pub(crate) fn layers(&self, take: [bool; 2], out: &mut Vec<Step>) {
        assert!(!self.r.alone, "published attention cannot isolate Depth::Alone");
        for i in self.r.layers.clone() {
            if Self::changed(i, take) {
                self.engram(i, out);
            }
            self.layer(i, out);
        }
        self.last_engram(out);
    }
    fn six_layers(&self, f: &Fast, take: [bool; 2], out: &mut Vec<Step>) {
        assert!(!self.r.seen, "a round's programs know words alone");
        assert!(!self.r.alone, "six_layers cannot isolate Depth::Alone");
        let layers = self.r.layers.clone();
        // Layers 0 and 1 have no picks.
        let (first, rows, meta) = (0, self.r.rows, self.m.meta);
        if layers.start <= 1 {
            let [positions0, valid0, angles0] = f.reading.clock(false);
            let [positions1, valid1, angles1] = f.reading.clock(true);
            out.push(
                attention::LatentClockBoth {
                    first,
                    rows,
                    meta,
                    positions0,
                    valid0,
                    angles0,
                    positions1,
                    valid1,
                    angles1,
                }
                .into(),
            );
        } else {
            let [positions, valid, angles] = f.reading.clock(true);
            out.push(
                attention::LatentClock {
                    first,
                    rows,
                    meta,
                    indexed: true,
                    positions,
                    valid,
                    angles,
                    scores: None,
                    taken: None,
                    made: None,
                }
                .into(),
            );
        }
        for i in layers.clone() {
            let changed = Self::changed(i, take);
            if changed {
                self.engram(i, out);
            }
            if changed || i == layers.start {
                self.open(f, i, out);
            }
            self.six(f, i, i + 1 == layers.end, out);
        }
        self.last_engram(out);
    }
    /// Board X ends with the Engram of the layer that board Y begins with: only X has the tables.
    fn last_engram(&self, out: &mut Vec<Step>) {
        if self.r.finish && self.m.stage == Stage::X {
            self.engram(14, out);
        }
    }

    /// Where a chunk's words have just been looked up: the rows of its pictures.
    pub(crate) fn pictures(&self, out: &mut Vec<Step>) {
        if self.r.seen {
            let tower = self.m.tower.as_ref().expect("a picture's rows on a board that has none");
            out.push(tower.over(self.m, self.r.rows, self.v.wide));
        }
    }

    /// Seed the four streams from the words table. On fast prompt reads (`rows >= 8`, words only)
    /// each rank only consumes its own quarter in `read_mix(0)`, so avoid reading the other
    /// three quarters across PCIe from the host-mapped embedding table. Writing rounds (including
    /// 7-8 row multi-chat and wide-copy rounds) run `links_{six,eight}_settle`, which reads every
    /// row on every rank, so they always seed all rows.
    pub(crate) fn seed(&self, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let table = m.span("embed");
        let (rows, ids, wide, pre) = if table.on == model::On::Host && m.fast.is_some() && !r.seen && r.job != Job::Write {
            let (at, count) = self.stream_rows();
            if count == 0 {
                return;
            }
            let (wide, pre) = v.local(at);
            (
                count,
                m.ids.part(at * 4, count as u64 * 4),
                wide.part(0, count as u64 * 81920),
                pre.part(0, count as u64 * 16),
            )
        } else {
            (r.rows, m.ids, v.wide, v.pre)
        };
        out.push(
            state::Seed {
                rows,
                ids,
                table,
                wide,
                pre,
                mix: None,
            }
            .into(),
        );
    }

    fn run(&self, share: &Share, chats: &[(usize, i32)], traffic: crate::read::Traffic, out: &mut Vec<Step>) {
        let Self { m, r, v: _ } = *self;
        let rows = r.rows;
        let multi_chats = !chats.is_empty();
        let wide_single = !multi_chats && r.job == Job::Write && rows > 6;
        let slices: Vec<(usize, i32)> = if wide_single { vec![(r.slot, 6), (r.slot, rows - 6)] } else { chats.to_vec() };
        let head_base = usize::from(wide_single);
        let use_eight = !slices.is_empty();
        if traffic == crate::read::Traffic::Measure && m.rank.count() == 8 {
            // Both boards start the warm-up together, before P waits for X.
            self.time_read(true, out);
        }
        if r.begin {
            if m.stage.layers().start == 0 {
                self.seed(out);
                self.pictures(out);
            } else if multi_chats {
                out.push(self.stage_eight(chats, false));
            } else {
                out.push(self.stage(false));
                if m.rank.count() == 12 && m.yp_cut() == pack::deepseek::BALANCED_YP && m.stage.layers().start > 20 && r.job == Job::Write {
                    if wide_single {
                        let multi = m.fast.as_ref().and_then(|f| f.multi.as_ref()).expect("wide-copy round requires multi buffers");
                        let pad = (12 - r.rows as u64) * 2048;
                        out.push(Step::Copy {
                            to: self.v.chosen.part(r.rows as u64 * 2048, pad),
                            from: multi.nothing.part(0, pad),
                        });
                    } else if r.rows < 6 && let Some(f) = &m.fast {
                        let bytes = r.rows as u64 * 2048;
                        let pad = (6 - r.rows) as u64 * 2048;
                        out.push(Step::Copy {
                            to: self.v.chosen.part(bytes, pad),
                            from: f.nothing.part(0, pad),
                        });
                    }
                }
            }
        }
        let take = share.engram(r);
        match &m.fast {
            Some(f) if use_eight => {
                let multi = f.multi.as_ref().expect("8-row writing round requires multi buffers");
                self.eight_layers(f, multi, &slices, head_base, take, out);
            }
            Some(f) if uses_six(rows) => self.six_layers(f, take, out),
            Some(_) => self.read_at(take, traffic, out),
            None => self.layers(take, out),
        }
        if r.finish {
            if m.stage.layers().end == 40 {
                if multi_chats {
                    self.finish_multi(chats, out);
                } else if wide_single {
                    self.finish_wide_single(&slices, out);
                } else {
                    self.finish(out);
                }
            } else if multi_chats {
                out.push(self.stage_eight(chats, true));
            } else {
                out.push(self.stage(true));
            }
            if r.job == (Job::Last { save: true }) {
                let slot = &m.slots[r.slot];
                out.push(Step::Copy {
                    to: slot.saved,
                    from: slot.history,
                });
            }
        }
    }
}

pub(crate) fn steps(share: &Share, shape: &Shape) -> Vec<Step> {
    let m = &share.m;
    let mut out = vec![];
    if let Some(r) = &shape.run {
        let v = if r.job == Job::Write {
            &m.write
        } else {
            &m.read
        };
        let pass = Pass { m, r, v };
        if shape.assist_stage {
            pass.receive_layer20(&mut out);
        } else {
            pass.run(share, &shape.chats, shape.traffic, &mut out);
        }
    }
    if let Some(slot) = shape.onward {
        crate::draft::onward(m, slot, &mut out);
    }
    if let Some(mailbox) = shape.receipt {
        let last = m.rank.count() / 4 - 1;
        let board = m.rank.index() / 4;
        for edge in 0..last {
            if board == edge || board == last {
                let send = i32::from(board == last);
                let peer = ((if board == last { edge } else { last }) * 4 + m.rank.index() % 4) as i32;
                let status = m.boxes[m.rank.index() % 4].part(0, 16);
                let has_multi = m.fast.as_ref().and_then(|f| f.multi.as_ref()).is_some();
                let rail = Memory::mail(m.rank, edge, mailbox, has_multi);
                if shape.chats.len() >= 2 || shape.wide_single() {
                    let chats = if shape.wide_single() { 2 } else { shape.chats.len() as i32 };
                    out.push(
                        links::ReceiptMulti {
                            send,
                            peer,
                            chats,
                            status,
                            meta0: m.chat_meta(0),
                            meta1: m.chat_meta(1),
                            meta2: (chats > 2).then(|| m.chat_meta(2)),
                            meta3: (chats > 3).then(|| m.chat_meta(3)),
                            rail,
                            report: m.plan.answer.part(0, chats as u64 * 56),
                        }
                        .into(),
                    );
                } else {
                    out.push(
                        links::Receipt {
                            send,
                            peer,
                            status,
                            meta: m.meta,
                            rail: rail.part(0, 64),
                            report: m.chat_report(0),
                        }
                        .into(),
                    );
                }
            }
        }
    }
    if m.stage == Stage::Only {
        out.push(Step::Copy {
            to: m.plan.answer.part(14 * 4, 16),
            from: m.boxes[m.rank.index()].part(0, 16),
        });
    }
    out
}
