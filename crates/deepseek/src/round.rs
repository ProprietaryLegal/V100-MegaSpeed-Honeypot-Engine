// SPDX-License-Identifier: Apache-2.0
//! The same steps run on each of a board's four ranks. Only the rank's
//! cut of the matrices, the sum boxes and its stage rail differ.
use crate::Stage;
use crate::family::{Fast, Live, Memory, STRIDE};
use crate::share::{Job, Run, Shape, Share};
use crate::sight::Choice;
use doors::{Launch, attention, experts, links, state};
use model::{Spot, Step};

pub(crate) fn bytes(s: Spot) -> i32 {
    i32::try_from(s.bytes).expect("weight span fits the door")
}

// A write borrows the cache's layout without changing its prompt policy.
// Work out the directory and local planes once, when the steps are built.
// The host path has no carried quarters to install after a round.
fn host_round(layer: usize, mail: Option<Spot>, d: experts::PlacedSix) -> Step {
    experts::HostSix {
        layer: layer as i32, mail, selected: d.carried.part(0, 386 * 4),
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

pub(crate) struct Pass<'a> {
    pub(crate) m: &'a Memory,
    pub(crate) r: &'a Run,
    pub(crate) v: &'a Live,
}

impl Pass<'_> {
    pub(crate) fn stage(&self, send: bool) -> Step {
        self.packet(send).into()
    }

    pub(crate) fn packet(&self, send: bool) -> links::Stage {
        let Self { m, r, v } = *self;
        let edge = m.rank.index() / 4 - usize::from(!send);
        let crosses_20 = m.rank.count() == 12 && edge == 1;
        let hidden = !(crosses_20 && r.job == Job::Short);
        let [box0, box1, box2, box3] = m.boxes;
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
            peer: (4 * (edge + usize::from(send)) + m.rank.index() % 4) as i32,
            turn: r.job == Job::Write,
            checks: m.temp,
            meta: m.meta,
            rail: if r.job == Job::Write { Memory::frame(m.rank, edge, r.bank) } else { Memory::rail(m.rank, edge, r.bank) },
            wide: hidden.then_some(v.wide),
            pre: hidden.then_some(v.pre),
            mirror: crosses_20.then(|| m.slots[r.slot].cache[&20]),
            blocks: (crosses_20 && hidden).then_some(v.blocks),
        }
    }

    /// The four cards' parts of a half, the streams with them, and the normalized input of the half that `next` belongs to.
    fn settle(&self, f: &Fast, part: Spot, mix: Spot, routes: bool, next: Spot) -> Step {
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
        .into()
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
        if (37..40).contains(&i) {
            out.push(state::Tap { rows, wide: v.wide, mean: v.taps[i - 37] }.into());
        }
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
        let (up, up_scale) = panels(w("up"), 384, 1152 * 2560);
        let (down, down_scale) = panels(w("down"), 384, 5120 * 288);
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
            Some(cache) if m.team.as_ref().is_some_and(|team| team.writes()) => {
                let start = out.len();
                cache.write(moe, m.temp, out);
                match out[start..] {
                    [Step::Run(Launch::ExpertsPlacedSix(d))] if d.slots == 384 => (),
                    [Step::Run(Launch::ExpertsPlacedSix(d)), Step::Run(Launch::ExpertsKeepSix(_))] => {
                        out.truncate(start);
                        out.push(host_round(i, m.processor_mail, d));
                    }
                    _ => panic!("unknown expert write layout at layer {i}"),
                }
            }
            Some(cache) => cache.write(moe, m.temp, out),
            None => out.push(moe.into()),
        }
        let next = if last { w("attn") } else { m.span(&format!("{}.attn", i + 1)) };
        out.push(self.settle(f, m.result, m.mix, true, next));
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
        let layers = self.r.layers.clone();
        // Layers 0 and 1 have no picks.
        for indexed in [false, true].into_iter().skip(usize::from(layers.start > 1)) {
            let [positions, valid, angles] = f.reading.clock(indexed);
            let (first, rows, meta) = (0, self.r.rows, self.m.meta);
            out.push(attention::LatentClock { first, rows, meta, indexed, positions, valid, angles, scores: None, taken: None, made: None }.into());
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

    fn run(&self, share: &Share, traffic: crate::read::Traffic, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rows = r.rows;
        if traffic == crate::read::Traffic::Measure && m.rank.count() == 8 {
            // Both boards start the warm-up together, before P waits for X.
            self.time_read(true, out);
        }
        if r.begin {
            if m.stage.layers().start == 0 {
                out.push(
                    state::Seed {
                        rows,
                        ids: m.ids,
                        table: m.span("embed"),
                        wide: v.wide,
                        pre: v.pre,
                        mix: None,
                    }
                    .into(),
                );
                self.pictures(out);
            } else {
                out.push(self.stage(false));
            }
        }
        let take = share.engram(r);
        match &m.fast {
            Some(f) if rows <= 6 => self.six_layers(f, take, out),
            Some(_) => self.read_at(take, traffic, out),
            None => self.layers(take, out),
        }
        if r.finish {
            if m.stage.layers().end == 40 {
                self.finish(out);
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
        Pass { m, r, v }.run(share, shape.traffic, &mut out);
    }
    if let Some(slot) = shape.onward {
        crate::draft::onward(m, slot, &mut out);
    }
    if let Some(parity) = shape.receipt {
        let last = m.rank.count() / 4 - 1;
        let board = m.rank.index() / 4;
        for edge in 0..last {
            if board == edge || board == last {
                out.push(
                    links::Receipt {
                        send: i32::from(board == last),
                        peer: ((if board == last { edge } else { last }) * 4 + m.rank.index() % 4)
                            as i32,
                        status: m.boxes[m.rank.index() % 4].part(0, 16),
                        meta: m.meta,
                        rail: Memory::mail(m.rank, edge, parity),
                        report: m.plan.answer,
                    }
                    .into(),
                );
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
