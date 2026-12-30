// SPDX-License-Identifier: Apache-2.0
use crate::draw::{Choice, LOG_BYTES, group_at};
use crate::family::{D, Draft, IndexCache, VOCAB};
use crate::proposal::{Coded, Proposal, Reduced, Words};
use crate::{Feed, Mixer, Shape, Share};
use doors::{Launch, attention, draft, draw, experts, head, links, multiply, norm, state};
use model::{Spot, Step};
use units::PAGE;

// Every exchange in one ordered round uses the same two banks.
macro_rules! exchange {
    ($m:expr,$op:ident {$($fields:tt)*})=>{{
        let m=$m;
        let cards=m.rank.count() as i32;
        links::$op {
            rank:m.rank.index() as i32,cards,stride:m.stride,
            box0:m.peer(0),box1:m.peer(1),
            box2:(cards==4).then(||m.peer(2)),box3:(cards==4).then(||m.peer(3)),
            $($fields)*
        }.into()
    }}
}

#[derive(Clone, Copy)]
struct History {
    slots: i32,
    pages: i32,
    cache: IndexCache,
    table: Spot,
    places: Spot,
    positions: Spot,
}
impl Share {
    fn w(&self, p: &str, s: &str) -> Spot {
        self.weights[&format!("{p}{s}")]
    }

    // The checked Image fixes the order and dimensions of all adjacent planes.
    pub(crate) fn packed(&self, p: &str, first: &str, last: &str) -> Spot {
        let lo = self.w(p, first);
        let hi = self.w(p, last);
        self.plan.weights.part(lo.at, hi.end() - lo.at)
    }

    pub(crate) fn compile(&self, s: &Shape) -> Vec<Step> {
        let long = self.by_rows(s);
        let mut steps = if long.is_some() { vec![] } else { self.layers(s) };
        if s.asks > 0 || self.draft.is_some() {
            if long.is_none() {
                steps.push(
                    state::ReadThree {
                        rows: s.rows,
                        wide: self.wide,
                        read: self.weights["wide_residual_readout.read_logit"],
                        norm: self.weights["norm.weight"],
                        output: self.input,
                    }
                    .into(),
                );
            }
            self.greedy(&mut steps, s);
            for choice in Choice::panels(&s.choices) {
                self.draw_target(&mut steps, choice);
            }
            if let Some(m) = &self.draft {
                self.propose(&mut steps, s, m);
            }
        }
        let mut steps = self.fuse(&steps);
        if let Some(prefix) = s.prefix {
            steps = self.checkpoint(steps, prefix);
        }
        self.read(&mut steps);
        if self.rank.count() == 4 && s.groups == 1 && s.asks == 1 && (9..=PAGE as i32).contains(&s.rows) {
            steps = Self::last_page(steps);
        }
        // Preserve the ordinary projections until after mail and prompt
        // pairing, which need the input and output identities.
        for step in &mut steps {
            let Step::Run(doors::Launch::MultiplyHalfRows(a)) = *step else { continue };
            if (9..=64).contains(&a.rows) && a.width == D && a.columns % 8 == 0 {
                *step = multiply::NanoPanel {
                    rows: a.rows,
                    width: a.width,
                    columns: a.columns,
                    input: a.input,
                    matrix: a.matrix,
                    output: a.output,
                }
                .into();
            }
        }
        long.into_iter().flatten().chain(steps).collect()
    }

    // For the last page of a prompt, use two calls to the four-column
    // expert kernels. Each warp keeps the same dot product and each
    // output keeps its ten choices in order. Drafts have just one row.
    fn last_page(steps: Vec<Step>) -> Vec<Step> {
        let mut out = Vec::with_capacity(steps.len() + 28);
        for step in steps {
            match step {
                Step::Run(Launch::ExpertsLatent(a)) if a.rows > 8 => {
                    out.push(experts::Latent { rows: 8, ..a }.into());
                    out.push(experts::Latent {
                        rows: a.rows - 8,
                        x: a.x.from(8 * 768 * 2),
                        ids: a.ids.from(8 * 10 * 4),
                        gains: a.gains.from(8 * 10 * 4),
                        output: a.output.from(8 * 768 * 2),
                        ..a
                    }.into());
                }
                _ => out.push(step),
            }
        }
        out
    }

    // The pass by rows splits the recurrence inside its expert launch.
    // For separate GDP launches and for the drafter, continue from the
    // saved bank with a second span. All other work sees the full input.
    fn checkpoint(&self, steps: Vec<Step>, prefix: i32) -> Vec<Step> {
        let mut out = Vec::with_capacity(steps.len() + self.tapes.len() + 1);
        let start = prefix as u64;
        let page = self.spans.part(16, 16);
        for step in steps {
            match step {
                Step::Run(Launch::StateGdp(g)) => {
                    out.push(state::Gdp { rows: prefix, ..g }.into());
                    out.push(state::Gdp {
                        rows: g.rows - prefix,
                        banked: page,
                        projected: g.projected.from(start * g.heads as u64 * 772 * 2),
                        output: g.output.from(start * g.heads as u64 * 64 * 2),
                        ..g
                    }.into());
                }
                Step::Run(Launch::DraftPrior(p)) => {
                    out.push(draft::Prior { rows: prefix, ..p }.into());
                    out.push(draft::Prior {
                        rows: p.rows - prefix,
                        banked: page,
                        where_at: p.where_at.from(start * 8),
                        target: p.target.from(start * D as u64 * 2),
                        previous: p.previous.from(start * D as u64 * 2),
                        places: p.places.from(start * 4),
                        ..p
                    }.into());
                }
                _ => out.push(step),
            }
        }
        out
    }

    /// The words and all layers, launch by launch.
    fn layers(&self, s: &Shape) -> Vec<Step> {
        let rows = s.rows;
        let cards = self.rank.count() as i32;
        let chats = self.slots.len() as i32;
        let columns = VOCAB / cards;
        let slots = (self.pages * PAGE) as i32;
        let mut steps = Vec::with_capacity(1024);
        let mut gdp = self.tapes.iter();
        let mut dsa = self.cache.iter();
        let linear = |input, width, matrix, columns, output| {
            multiply::HalfRows {
                rows,
                width,
                columns,
                input,
                matrix,
                output,
            }
            .into()
        };
        let read = |p: &str, part: &str| {
            state::ReadThree {
                rows,
                wide: self.wide,
                read: self.w(p, &format!("{part}_connection.reader.read_logit")),
                norm: self.w(p, &format!("{part}_norm.weight")),
                output: self.input,
            }
            .into()
        };
        let write = |p: &str, part: &str, routed| {
            state::WriteThree {
                rows,
                wide: self.wide,
                write: self.w(p, &format!("{part}_connection.writer.write_logit")),
                retention: self.w(p, &format!("{part}_connection.writer.discount.retention_logit")),
                update: self.update,
                routed,
            }
            .into()
        };
        let sum = |hidden, width| exchange!(self, Sum { rows, width, hidden });
        steps.push(exchange!(
            self,
            Table {
                rows,
                width: D,
                entries: columns,
                words: VOCAB,
                word: self.tokens,
                shard: self.weights["tok_embeddings.weight"],
                output: self.input
            }
        ));
        steps.push(
            state::Triple {
                rows,
                input: self.input,
                wide: self.wide,
            }
            .into(),
        );
        for block in &self.sizes.blocks {
            let p = format!("layers.{}.", block.index);
            let a = format!("{p}attention.");
            if block.feed == Feed::Experts {
                steps.push(
                    state::ReadThree {
                        rows,
                        wide: self.wide,
                        read: self.w(&p, "shortcut_moe_reader.read_logit"),
                        norm: self.w(&p, "shortcut_moe_pre_norm.weight"),
                        output: self.shortcut,
                    }
                    .into(),
                );
            }
            steps.push(read(&p, "attention"));
            let width = match block.mixer {
                Mixer::Gdp => {
                    let tape = gdp.next().expect("GDP tape");
                    let heads = 24 / cards;
                    let matrix = self.packed(&a, "wq.weight", "w_beta.weight");
                    steps.push(linear(self.input, D, matrix, heads * 772, self.projected));
                    steps.push(
                        state::Gdp {
                            rows,
                            heads,
                            slots: chats,
                            groups: s.groups,
                            banked: self.spans,
                            projected: self.projected,
                            taps: self.packed(&a, "q_conv1d.weight", "v_conv1d.weight"),
                            decay: self.w(&a, "decay.A_log"),
                            bias: self.w(&a, "decay.dt_bias"),
                            norm: self.w(&a, "o_norm.weight"),
                            tail: tape.tail,
                            state: tape.state,
                            output: self.mixed,
                            conv: self.conv,
                            gated: self.gated,
                        }
                        .into(),
                    );
                    heads * 64
                }
                Mixer::Dsa => {
                    let cache = *dsa.next().expect("DSA plane");
                    self.indexed(
                        &mut steps,
                        rows,
                        &a,
                        History {
                            slots,
                            pages: s.search.pages(self.columns as i32),
                            cache: IndexCache::Half(cache),
                            table: self.table,
                            places: self.places,
                            positions: self.positions,
                        },
                        true,
                    )
                }
            };
            steps.push(linear(self.mixed, width, self.w(&a, "wo.weight"), D, self.update));
            steps.push(sum(self.update, D));
            steps.push(write(&p, "attention", None));
            let (prefix, ffn, width) = match block.feed {
                Feed::None => continue,
                Feed::Dense(i) => (format!("layers.{i}."), "ffn.ffn", 12288 / cards),
                Feed::Experts => (p, "shared_experts", 4096 / cards),
            };
            steps.push(read(&prefix, "ffn"));
            let routed = self.feed(&mut steps, rows, &prefix, ffn, width, block.feed == Feed::Experts);
            steps.push(write(&prefix, "ffn", routed));
        }
        steps
    }

    fn indexed(&self, steps: &mut Vec<Step>, rows: i32, a: &str, history: History, query: bool) -> i32 {
        let History {
            slots,
            pages,
            cache,
            table,
            places,
            positions,
        } = history;
        let linear = |input, width, matrix, columns, output| {
            multiply::HalfRows {
                rows,
                width,
                columns,
                input,
                matrix,
                output,
            }
            .into()
        };

        let heads = 16 / self.rank.count() as i32;
        let i = format!("{a}indexer.");
        steps.push(linear(self.input, D, self.packed(a, "wk.weight", "wv.weight"), 512, self.kv));
        steps.push(linear(
            self.input,
            D,
            self.packed(&i, "wk.weight", "weights_proj.weight"),
            132,
            self.raw,
        ));
        macro_rules! prepare {
            ($kind:ident::$door:ident, $at:expr) => {
                $kind::$door {
                    rows,
                    slots,
                    places,
                    input: self.input,
                    kv: self.kv,
                    raw: self.raw,
                    qw: self.w(&i, "q_input_norm.weight"),
                    qb: self.w(&i, "q_input_norm.bias"),
                    kw: self.w(&i, "k_norm.weight"),
                    kb: self.w(&i, "k_norm.bias"),
                    normalized: self.conv,
                    cache: $at,
                }
                .into()
            };
        }
        steps.push(match cache {
            IndexCache::Half(at) => prepare!(attention::IndexKeys, at),
            IndexCache::Int8(at) => prepare!(draft::NanoKeys, at),
        });
        if query {
            steps.push(linear(self.input, D, self.w(a, "wq.weight"), heads * 256, self.projected));
            steps.push(linear(self.conv, D, self.w(&i, "wq_b.weight"), 512, self.iq));
            macro_rules! search {
                ($kind:ident::$door:ident, $at:expr) => {
                    $kind::$door {
                        rows,
                        heads,
                        pages,
                        slots,
                        chats: self.slots.len() as i32,
                        where_at: positions,
                        table,
                        q: self.projected,
                        iq: self.iq,
                        raw: self.raw,
                        cache: $at,
                        picked: self.picked,
                        scores: self.scores,
                        output: self.mixed,
                    }
                    .into()
                };
            }
            steps.push(match cache {
                IndexCache::Half(at) => search!(attention::SparseMqa, at),
                IndexCache::Int8(at) => search!(draft::NanoSearch, at),
            });
        }
        heads * 256
    }

    fn feed(&self, steps: &mut Vec<Step>, rows: i32, prefix: &str, ffn: &str, width: i32, experts: bool) -> Option<Spot> {
        let linear = |input, width, matrix, columns, output| {
            multiply::HalfRows {
                rows,
                width,
                columns,
                input,
                matrix,
                output,
            }
            .into()
        };

        let sum = |hidden, width| exchange!(self, Sum { rows, width, hidden });
        let mat = |name: &str| self.w(prefix, name);

        if experts {
            let group = |key: &str| {
                let start = mat(&format!("experts.0.{key}"));
                self.plan.weights.part(start.at, 512 * start.bytes)
            };
            steps.push(
                experts::ChooseTen {
                    rows,
                    shortcut: self.shortcut,
                    gate: mat("gate.weight"),
                    bias: mat("router_biases"),
                    ids: self.ids,
                    gains: self.gains,
                }
                .into(),
            );
            steps.push(linear(
                self.shortcut,
                D,
                mat("routed_expert_down_proj.weight"),
                768,
                self.latent,
            ));
            steps.push(
                experts::Latent {
                    rows,
                    width,
                    x: self.latent,
                    ids: self.ids,
                    gains: self.gains,
                    w1: group("w1.weight"),
                    s1: group("w1.weight_scale"),
                    w2: group("w2.weight"),
                    s2: group("w2.weight_scale"),
                    mid: self.mid,
                    output: self.totals,
                }
                .into(),
            );
            steps.push(sum(self.totals, 768));
            steps.push(
                norm::Rms {
                    rows,
                    width: 768,
                    eps: 1e-5,
                    gemma: false,
                    input: self.totals,
                    weight: mat("routed_expert_norm.weight"),
                    output: self.normed,
                }
                .into(),
            );
            steps.push(linear(self.normed, 768, mat("routed_expert_up_proj.weight"), D, self.routed));
        }
        steps.push(linear(self.input, D, mat(&format!("{ffn}.w1.weight")), width, self.projected));
        steps.push(
            experts::Squared {
                rows,
                width,
                hidden: self.projected,
            }
            .into(),
        );
        steps.push(linear(
            self.projected,
            width,
            mat(&format!("{ffn}.w2.weight")),
            D,
            self.update,
        ));
        steps.push(sum(self.update, D));
        experts.then_some(self.routed)
    }

    // The draws replace the winner at each end of a mixed batch.
    // Keep one contiguous projection between the first and last FP32
    // request, even if a sampled chat falls between them. The drafter
    // still indexes the original arrays in chat order.
    fn greedy(&self, steps: &mut Vec<Step>, s: &Shape) {
        let mut first = 0;
        for c in &s.choices {
            if c.preserve || c.target != first {
                break;
            }
            first += c.rows;
        }
        if first == s.asks {
            return;
        }
        let mut end = s.asks;
        for c in s.choices.iter().rev() {
            if c.preserve || c.target + c.rows != end {
                break;
            }
            end = c.target;
        }
        let n = end - first;
        let span = |spot: Spot| spot.part(first as u64 * 4, n as u64 * 4);
        self.vocab(steps, s.rows, n, span(self.asks), span(self.best));
    }

    fn vocab(&self, steps: &mut Vec<Step>, rows: i32, asks: i32, indices: Spot, winners: Spot) {
        let (rank, matrix) = (self.rank.index() as i32, self.weights["output.weight"]);
        let each = |most: i32| {
            (0..asks).step_by(most as usize).map(move |first| {
                let n = (asks - first).min(most);
                let range = |spot: Spot| spot.part(first as u64 * 4, n as u64 * 4);
                (n, range(indices), range(winners))
            })
        };
        if let Words::Coded(c) = &self.words {
            let post = |card| Spot { on: self.peer(card).on, ..c.post };
            steps.extend(each(Coded::ROWS).map(|(n, ask, best)| -> Step {
                head::NanoSift {
                    rank,
                    rows: n,
                    count: rows,
                    state: self.mailbox.part(0, 256),
                    post0: post(0),
                    post1: post(1),
                    post2: post(2),
                    post3: post(3),
                    ask,
                    input: self.input,
                    codes: c.codes,
                    scales: c.scales,
                    matrix,
                    best,
                }
                .into()
            }));
            return;
        }
        let columns = VOCAB / self.rank.count() as i32;
        for (n, ask, best) in each(128) {
            steps.push(
                head::Shortlist {
                    rows: n,
                    count: rows,
                    columns,
                    first: columns * rank,
                    ask,
                    input: self.input,
                    matrix,
                    offers: self.offers,
                }
                .into(),
            );
            self.finish_vocab(steps, n, columns, best);
        }
    }

    /// The best of all cards' offers. `columns`: so many words of a card they stand for, 64 each.
    fn finish_vocab(&self, steps: &mut Vec<Step>, n: i32, columns: i32, best: Spot) {
        let cards = self.rank.count() as i32;
        steps.push(exchange!(
            self,
            Tiles {
                rows: n,
                columns,
                input: self.offers,
                output: self.joined
            }
        ));
        steps.push(
            head::Winner {
                rows: n,
                cards,
                columns,
                offers: self.joined,
                best,
            }
            .into(),
        );
    }

    // Collect only the asking rows of this chain. The shared draw doors
    // see one logical vocabulary, in rank order, on every card.
    fn draw_target(&self, steps: &mut Vec<Step>, c: Choice) {
        let d = &self.drawing;
        let parts = self.rank.count() as i32;
        let (rows, words, columns) = (c.rows, VOCAB, VOCAB / parts);
        let first = columns * self.rank.index() as i32;
        let target = self.best.part(c.target as u64 * 4, rows as u64 * 4);
        let input = self
            .input
            .part(c.first as u64 * D as u64 * 2, rows as u64 * D as u64 * 2);
        let scores = d.scores;
        steps.push(
            multiply::HalfRows {
                rows,
                width: D,
                columns,
                input,
                matrix: self.weights["output.weight"],
                output: scores,
            }
            .into(),
        );
        if c.changes != 0 {
            steps.push(
                draw::Adjust {
                    rows,
                    columns,
                    words,
                    first,
                    count: c.changes as i32,
                    changes: d.changes.from(c.offset),
                    scores,
                }
                .into(),
            );
        }
        if c.masks != 0 {
            steps.push(
                draw::Mask {
                    rows,
                    columns,
                    words,
                    first,
                    count: c.masks as i32,
                    which: group_at(d.which, c.group, 4),
                    allowed: group_at(d.allowed, c.group, VOCAB as u64 / 8),
                    scores,
                }
                .into(),
            );
        }
        steps.push(exchange!(
            self,
            Scores {
                rows,
                columns,
                input: scores,
                output: d.gathered
            }
        ));
        let (scores, dice, drawn) = (d.gathered, d.dice_at(c.target, rows), d.drawn);
        let ids = drawn.part(0, target.bytes);
        if c.preserve {
            // Asking for logs must not change a greedy FP32 winner.
            steps.push(Step::Copy { to: ids, from: target });
        } else {
            steps.push(
                draw::Pick {
                    rows,
                    columns,
                    words,
                    parts,
                    scores,
                    dice,
                    board: d.board,
                    drawn,
                }
                .into(),
            );
            steps.push(Step::Copy { to: target, from: ids });
        }
        if c.logs {
            steps.push(
                draw::Logprobs {
                    rows,
                    columns,
                    words,
                    parts,
                    count: rows,
                    requests: group_at(d.requests, c.group, 12),
                    scores,
                    dice,
                    drawn,
                    logs: group_at(self.logs, c.group, LOG_BYTES),
                }
                .into(),
            );
        }
    }

    // The same MTP block runs in two ways. Catch up the keys for the
    // confirmed input first. Each proposal then reads one more causal row.
    fn mtp_input(&self, steps: &mut Vec<Step>, m: &Draft, rows: i32, word: Spot) {
        let columns = VOCAB / self.rank.count() as i32;
        steps.push(exchange!(
            self,
            Table {
                rows,
                width: D,
                entries: columns,
                words: VOCAB,
                word,
                shard: self.weights["tok_embeddings.weight"],
                output: self.routed
            }
        ));
        steps.push(self.rms(rows, self.routed, "mtp_norm_e.weight", self.update));
        steps.push(self.rms(rows, m.previous, "mtp_norm_h.weight", self.conv));
        steps.push(
            draft::Pair {
                rows,
                embedding: self.update,
                hidden: self.conv,
                joined: self.wide,
            }
            .into(),
        );
        steps.push(
            multiply::HalfRows {
                rows,
                width: 2 * D,
                columns: D,
                input: self.wide,
                matrix: self.weights["mtp_linear.weight"],
                output: m.residual,
            }
            .into(),
        );
        steps.push(self.rms(rows, m.residual, "mtp_layers.0.attention_norm.weight", self.input));
    }

    fn rms(&self, rows: i32, input: Spot, key: &str, output: Spot) -> Step {
        norm::Rms {
            rows,
            width: D,
            eps: 1e-5,
            gemma: false,
            input,
            weight: self.weights[key],
            output,
        }
        .into()
    }

    fn propose(&self, steps: &mut Vec<Step>, s: &Shape, m: &Draft) {
        let rows = s.rows;
        let groups = s.groups;
        let chats = self.slots.len() as i32;
        let history = History {
            slots: m.pitch * chats,
            pages: s.search.pages(m.pitch / PAGE as i32),
            cache: m.cache,
            table: m.table,
            places: m.places,
            positions: m.positions,
        };
        let bytes = rows as u64 * D as u64 * 2;
        steps.push(Step::Copy {
            to: m.target.part(0, bytes),
            from: self.input.part(0, bytes),
        });
        steps.push(
            draft::Prior {
                rows,
                groups,
                chats,
                pitch: m.pitch,
                banked: self.spans,
                where_at: self.positions,
                target: m.target,
                history: m.history,
                previous: m.previous,
                places: m.places,
            }
            .into(),
        );
        self.mtp_input(steps, m, rows, self.tokens);
        let attn = "mtp_layers.0.attention.";
        self.indexed(steps, rows, attn, history, false);
        if s.asks == 0 {
            return;
        }
        let mut last = None;
        for (level, &prediction) in m.predictions[..s.guesses as usize].iter().enumerate() {
            steps.push(
                draft::Branch {
                    rows,
                    groups,
                    asks: s.asks,
                    level: level as i32,
                    pitch: m.pitch,
                    ranges: m.ranges,
                    ask: self.asks,
                    best: self.best,
                    tokens: self.tokens,
                    where_at: self.positions,
                    target: m.target,
                    last,
                    hidden: last.map(|_| self.input),
                    word: m.word,
                    previous: m.previous,
                    positions: m.positions,
                    places: m.places,
                    order: m.order,
                }
                .into(),
            );
            let rows = groups;
            self.mtp_input(steps, m, rows, m.word);
            steps.push(self.rms(rows, m.residual, "mtp_layers.0.shortcut_moe_pre_norm.weight", self.shortcut));
            let width = self.indexed(steps, rows, attn, history, true);
            steps.push(
                multiply::HalfRows {
                    rows,
                    width,
                    columns: D,
                    input: self.mixed,
                    matrix: self.w(attn, "wo.weight"),
                    output: self.update,
                }
                .into(),
            );
            steps.push(exchange!(
                self,
                Sum {
                    rows,
                    width: D,
                    hidden: self.update
                }
            ));
            steps.push(
                draft::Residual {
                    rows,
                    x: m.residual,
                    update: self.update,
                    routed: None,
                }
                .into(),
            );
            steps.push(self.rms(rows, m.residual, "mtp_layers.0.ffn_norm.weight", self.input));
            let routed = self.feed(
                steps,
                rows,
                "mtp_layers.0.",
                "shared_experts",
                4096 / self.rank.count() as i32,
                true,
            );
            steps.push(
                draft::Residual {
                    rows,
                    x: m.residual,
                    update: self.update,
                    routed,
                }
                .into(),
            );
            steps.push(self.rms(rows, m.residual, "mtp_norm.weight", self.input));
            if let Proposal::Reduced(r) = m.head {
                steps.push(
                    multiply::HalfRows {
                        rows,
                        width: D,
                        columns: 768,
                        input: self.input,
                        matrix: r.projection,
                        output: self.latent,
                    }
                    .into(),
                );
                steps.push(
                    head::Guess {
                        rows,
                        first: self.rank.index() as i32 * (VOCAB / 4),
                        input: self.input,
                        projected: self.latent,
                        codes: r.codes,
                        scales: r.scales,
                        matrix: self.weights["output.weight"],
                        offers: self.offers,
                    }
                    .into(),
                );
                self.finish_vocab(steps, rows, 64 * Reduced::OFFERS, prediction);
            } else {
                self.vocab(steps, rows, rows, m.order, prediction);
            }
            last = Some(prediction);
        }
    }
}
