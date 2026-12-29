// SPDX-License-Identifier: Apache-2.0
//! Each rank owns complete heads and sends only its output contributions.
use crate::memory::{Layer, Memory, Operator, Work};
use crate::panels;
use crate::panels::Product;
use crate::round::{Batch, Shape};
use crate::weights::{Experts, Mix, Projection, Read};
use doors::experts::QwenMoe;
use doors::state::{QwenDelta, QwenMixer, QwenSettle};
use doors::{On, attention, experts, links, state};
use model::{Lay, Spot, Step};
use pack::{Head, Rank};

pub struct Mesh {
    rank: Rank,
    most: i32,
    state: Spot,
    mailbox: Spot,
    quick: Option<Quick>,
}

/// For written rounds over four cards: two launches a layer, each with a mixer at its end, and letters instead of the mailbox. A launch takes
/// up to eight rows; more go one eight after the other, so that a row has the same bits whoever stands beside it.
struct Quick {
    post: Spot,
    parts: Spot,
    counts: Spot,
    scores: Spot,
    jobs: Spot,
    middle: Spot,
    layer: Spot,
}

impl Quick {
    fn sizes() -> [Option<u64>; 7] {
        [
            QwenMoe::post0_bytes(),
            QwenMoe::mix_work_bytes(),
            QwenMoe::work_bytes(),
            QwenMoe::scores_bytes(),
            QwenMoe::jobs_bytes(),
            QwenMoe::middle_bytes(),
            QwenDelta::work_bytes(),
        ]
    }

    fn new(lay: &mut Lay) -> Self {
        let [post, parts, counts, scores, jobs, middle, layer] = Self::sizes().map(|bytes| lay.fit(bytes));
        Self { post, parts, counts, scores, jobs, middle, layer }
    }
}

/// The rows of a round, eight at a time: where each eight begins, and how many it has.
fn eights(rows: usize) -> impl Iterator<Item = (u64, u64)> {
    (0..rows).step_by(8).map(move |first| (first as u64, (rows - first).min(8) as u64))
}

impl Mesh {
    fn most(rank: Rank, pass: u32) -> i32 {
        let columns = 248320 / rank.count() as i32;
        (pass as i32 * 8).max((4 * columns + 255) / 256)
    }

    /// Whether written rounds go by letters: over four cards, with a pack that has the matrices as halves.
    pub fn by_letters(head: &Head) -> bool {
        head.rank.count() == 4 && matches!(panels::profile(head), Ok(None))
    }

    pub fn bytes(head: &Head, pass: u32) -> Option<u64> {
        links::QwenOut::state_bytes()?
            .checked_add(links::QwenOut::mail0_bytes(Self::most(head.rank, pass), head.rank.count() as i32, 1024)?)
    }

    pub fn new(lay: &mut Lay, head: &Head, pass: u32, kept: &mut Vec<Spot>, answer: &mut Spot) -> Option<Self> {
        let rank = head.rank;
        if rank.count() == 1 {
            return None;
        }
        let most = Self::most(rank, pass);
        let state = lay.fit(links::QwenOut::state_bytes());
        let mailbox = lay.fit(links::QwenOut::mail0_bytes(most, rank.count() as i32, 1024));
        // The runner checks the sticky peer status at the end of the answer.
        answer.bytes = state.at - answer.at + 16;
        let quick = Self::by_letters(head).then(|| Quick::new(lay));
        let mesh = Self { rank, most, state, mailbox, quick };
        kept.push(state);
        kept.extend((0..rank.count()).map(|i| mesh.at(i)));
        if let Some(quick) = &mesh.quick {
            kept.extend((0..rank.count()).map(|i| mesh.on(i, quick.post)));
            kept.extend([quick.parts, quick.counts, quick.layer]);
        }
        Some(mesh)
    }

    fn at(&self, i: usize) -> Spot {
        self.on(i, self.mailbox)
    }

    /// The same place on another card.
    fn on(&self, i: usize, spot: Spot) -> Spot {
        let on = if i == self.rank.index() { On::Here } else { On::Peer(i as u8) };
        Spot { on, ..spot }
    }

    /// Whether such a round goes by letters.
    pub fn quick(&self, reading: bool) -> bool {
        self.quick.is_some() && !reading
    }

    /// Before a pass that reads: the rows of the chat's last written round that stayed go into its states.
    pub fn settle(&self, m: &Memory, slot: usize) -> Option<Step> {
        self.quick.as_ref()?;
        let (before, tail) = m.states(slot);
        let layers = (before.bytes / QwenDelta::before_bytes()?) as i32;
        Some(QwenSettle { layers, pending: m.sheets[slot].pending, tapes: m.tapes(slot), before, tail }.into())
    }

    /// A state layer up to its experts, for the rows of one chat.
    fn delta(&self, m: &Memory, layer: &Layer, shape: Shape, first: u64) -> Step {
        let quick = self.quick.as_ref().expect("a round that goes by letters");
        let (&Operator::Delta { conv, decay, bias, norm, tail, matrices, number }, Projection::Rows(matrix), Projection::Rows(last), &Read::Rows(mix_block)) =
            (&layer.mixer, layer.projection, layer.out, &layer.feed.read)
        else {
            unreachable!("letters are for matrices of halves")
        };
        let (rank, rows, w) = (self.rank.index() as u64, shape.rows() as u64, &m.work);
        let of_rows = |spot: Spot, bytes: u64| spot.part(first * bytes, rows * bytes);
        let of_heads = |spot: Spot| spot.part(rank * 16, 16);
        let tape = QwenDelta::tapes_bytes().expect("a small tape");
        QwenDelta {
            rank: rank as i32,
            rows: rows as i32,
            state: self.state,
            post0: self.on(0, quick.post),
            post1: self.on(1, quick.post),
            post2: self.on(2, quick.post),
            post3: self.on(3, quick.post),
            hidden: of_rows(w.hidden, 4096),
            matrix,
            conv,
            decay: of_heads(decay),
            bias: of_heads(bias),
            norm,
            pending: m.sheets[shape.slot].pending,
            before: matrices.at(shape.slot).before,
            tail: tail.at(shape.slot).before,
            tapes: m.tapes(shape.slot).part(number * tape, tape),
            last,
            wide: of_rows(w.wide, 4 * 2048 * 4),
            mix_norm: layer.feed.norm,
            mix_down: layer.feed.down,
            mix_up: layer.feed.up,
            mix_block,
            mixed: None,
            gains: of_rows(w.gains, 4 * 4),
            mix_work: quick.parts,
            work: quick.layer,
        }
        .into()
    }

    /// The last matrix of a layer's heads, then the mixer in front of its experts.
    fn seen(&self, first: u64, rows: u64, w: &Work, matrix: Spot, next: &Mix) -> Step {
        let quick = self.quick.as_ref().expect("a round that goes by letters");
        let Read::Rows(block) = next.read else { unreachable!("letters are for plain mixers") };
        let of_rows = |spot: Spot, bytes: u64| spot.part(first * bytes, rows * bytes);
        QwenMixer {
            rank: self.rank.index() as i32,
            rows: rows as i32,
            incoming: 1,
            seen: Some(of_rows(w.seen, 1024 * 2)),
            matrix: Some(matrix),
            state: self.state,
            post0: self.on(0, quick.post),
            post1: self.on(1, quick.post),
            post2: self.on(2, quick.post),
            post3: self.on(3, quick.post),
            wide: of_rows(w.wide, 4 * 2048 * 4),
            norm: next.norm,
            down: next.down,
            up: next.up,
            block,
            hidden: of_rows(w.hidden, 4096),
            gains: of_rows(w.gains, 4 * 4),
            work: quick.parts,
        }
        .into()
    }

    /// A layer's experts, then the mixer behind them.
    pub fn moe<'a>(&'a self, rows: usize, w: &'a Work, e: &'a Experts, next: &'a Mix) -> impl Iterator<Item = Step> + 'a {
        eights(rows).map(move |(first, rows)| self.eight(first, rows, w, e, next))
    }

    fn eight(&self, first: u64, rows: u64, w: &Work, e: &Experts, next: &Mix) -> Step {
        let quick = self.quick.as_ref().expect("a round that goes by letters");
        let Read::Rows(mix_block) = next.read else { unreachable!("letters are for plain mixers") };
        let size = e.gate.bytes / self.rank.count() as u64;
        let stripe = |s: Spot| s.part(self.rank.index() as u64 * size, size);
        let of_rows = |spot: Spot, bytes: u64| spot.part(first * bytes, rows * bytes);
        QwenMoe {
            rank: self.rank.index() as i32,
            rows: rows as i32,
            state: self.state,
            post0: self.on(0, quick.post),
            post1: self.on(1, quick.post),
            post2: self.on(2, quick.post),
            post3: self.on(3, quick.post),
            hidden: of_rows(w.hidden, 4096),
            router: e.router,
            gate: stripe(e.gate),
            up: stripe(e.up),
            bypass: e.bypass,
            down: e.down,
            w13: e.w13.codes,
            s13: e.w13.scales,
            g13: e.w13.globals,
            w2: e.w2.codes,
            s2: e.w2.scales,
            g2: e.w2.globals,
            scores: quick.scores,
            jobs: quick.jobs,
            middle: quick.middle,
            work: quick.counts,
            wide: of_rows(w.wide, 4 * 2048 * 4),
            gains: of_rows(w.gains, 4 * 4),
            mixed: None,
            mix_norm: next.norm,
            mix_down: next.down,
            mix_up: next.up,
            mix_block,
            mix_work: quick.parts,
        }
        .into()
    }

    pub fn heads(&self, steps: &mut Vec<Step>, m: &Memory, batch: &Batch, layer: &Layer, feed: bool, reading: bool) {
        let rank = self.rank.index() as i32;
        let cards = self.rank.count() as i32;
        let rows = batch.rows() as i32;
        let w = &m.work;
        let quick = self.quick(reading);
        if quick && matches!(layer.mixer, Operator::Delta { .. }) {
            let mut first = 0;
            for &shape in &batch.0 {
                steps.push(self.delta(m, layer, shape, first));
                first += shape.rows() as u64;
            }
            return;
        }
        let (hidden, projected) = (w.hidden, w.projected);
        let width = match layer.mixer {
            Operator::Delta { .. } => 12352 / cards,
            Operator::Indexed { .. } => 8192 / cards + 1152,
        };
        let projection = match layer.projection.for_batch(reading) {
            Projection::Rows(matrix) => match layer.mixer {
                Operator::Delta { .. } => Step::from(state::DeltaProject { rank, cards, rows, hidden, matrix, projected }),
                Operator::Indexed { .. } => Step::from(attention::IndexedProject { rank, cards, rows, hidden, matrix, projected }),
            },
            Projection::Packed { matrix, product: Product::Delta { ba }, .. } => {
                Step::from(links::QwenDelta { rank, cards, rows, hidden, matrix, ba, projected })
            }
            Projection::Packed { matrix, product: Product::Indexed, .. } => {
                Step::from(links::QwenIndexed { rank, cards, rows, hidden, matrix, projected })
            }
            Projection::Packed { product: Product::Dense, .. } => unreachable!("the input has heads"),
        };
        steps.push(projection);
        let mut start = 0;
        for &shape in &batch.0 {
            let s = &m.sheets[shape.slot];
            let rows = shape.rows() as i32;
            let keep = if rows <= 8 { rows } else { 1 };
            let slice = |spot: Spot, n: i32| spot.part(start * n as u64 * 2, rows as u64 * n as u64 * 2);
            let projected = slice(w.projected, width);
            let output = slice(w.seen, 4096 / cards);
            steps.push(match layer.mixer {
                Operator::Delta { conv, decay, bias, norm, tail, matrices, .. } => {
                    let bytes = 64 / cards as u64;
                    let head = |spot: Spot| spot.part(rank as u64 * bytes, bytes);
                    state::DeltaPart {
                        rank,
                        cards,
                        rows,
                        keep,
                        projected,
                        conv,
                        decay: head(decay),
                        bias: head(bias),
                        norm,
                        past: tail.at(shape.slot).before,
                        before: matrices.at(shape.slot).before,
                        history: tail.at(shape.slot).after,
                        matrices: matrices.at(shape.slot).after,
                        output,
                        scratch: w.scratch,
                    }
                    .into()
                }
                Operator::Indexed { qnorm, knorm, iqnorm, iknorm, tail, pages } => attention::IndexedPart {
                    cards,
                    rows,
                    keep,
                    pages: m.slots / 16,
                    slots: m.slots,
                    first: s.first,
                    places: s.places,
                    table: s.table,
                    projected,
                    qnorm,
                    knorm,
                    iqnorm,
                    iknorm,
                    angles: s.angles,
                    past: tail.at(shape.slot).before,
                    history: tail.at(shape.slot).after,
                    keys: pages.keys,
                    values: pages.values,
                    index: pages.index,
                    scores: w.scores,
                    chosen: w.chosen,
                    sums: w.sums,
                    output,
                }
                .into(),
            });
            start += rows as u64;
        }
        if !feed {
            return;
        }
        if let (true, Projection::Rows(matrix)) = (quick, layer.out) {
            steps.extend(eights(batch.rows()).map(|(first, rows)| self.seen(first, rows, w, matrix, &layer.feed)));
            return;
        }
        steps.push(match layer.out.for_batch(reading) {
            Projection::Rows(matrix) => links::QwenOut {
                rank,
                cards,
                most: self.most,
                columns: 1024,
                state: self.state,
                mail0: self.at(0),
                mail1: self.at(1),
                mail2: (cards == 4).then(|| self.at(2)),
                mail3: (cards == 4).then(|| self.at(3)),
                rows,
                input: w.seen,
                matrix,
            }
            .into(),
            Projection::Packed { matrix, .. } => links::QwenPackedOut {
                rank,
                cards,
                most: self.most,
                columns: 1024,
                state: self.state,
                mail0: self.at(0),
                mail1: self.at(1),
                mail2: (cards == 4).then(|| self.at(2)),
                mail3: (cards == 4).then(|| self.at(3)),
                rows,
                input: w.seen,
                matrix,
            }
            .into(),
        });
        steps.push(self.read(rows, w, &layer.feed));
    }

    pub fn read(&self, rows: i32, w: &Work, weights: &Mix) -> Step {
        let cards = self.rank.count() as i32;
        match weights.read {
            Read::Rows(block) => state::QwenMix {
                rank: self.rank.index() as i32,
                cards,
                most: self.most,
                columns: 1024,
                state: self.state,
                mail0: self.at(0),
                mail1: self.at(1),
                mail2: (cards == 4).then(|| self.at(2)),
                mail3: (cards == 4).then(|| self.at(3)),
                rows,
                wide: w.wide,
                norm: weights.norm,
                down: weights.down,
                up: weights.up,
                block,
                hidden: w.hidden,
                gains: w.gains,
                scratch: w.scratch,
            }
            .into(),
            Read::Packed { inject, .. } => state::QwenM8 {
                rank: self.rank.index() as i32,
                cards,
                most: self.most,
                columns: 1024,
                state: self.state,
                mail0: self.at(0),
                mail1: self.at(1),
                mail2: (cards == 4).then(|| self.at(2)),
                mail3: (cards == 4).then(|| self.at(3)),
                rows,
                wide: w.wide,
                norm: weights.norm,
                down: weights.down,
                up: weights.up,
                inject: i32::from(inject),
                hidden: w.hidden,
                gains: w.gains,
                scratch: w.scratch,
            }
            .into(),
        }
    }

    pub fn route(&self, rows: i32, w: &Work, e: &Experts) -> Step {
        let cards = self.rank.count() as i32;
        let size = e.gate.bytes / cards as u64;
        let stripe = |s: Spot| s.part(self.rank.index() as u64 * size, size);
        // The output projection consumed seen. Keep the shared middle and
        // bypass gain there and in result through both routed multiplies.
        experts::QwenRoute {
            rank: self.rank.index() as i32,
            cards,
            rows,
            hidden: w.hidden,
            router: e.router,
            gate: stripe(e.gate),
            up: stripe(e.up),
            bypass: e.bypass,
            middle: w.seen,
            gain: w.result,
            weights: w.probabilities,
            perm: w.perm,
            ids: w.ids,
            offsets: w.offsets,
            scores: w.routed,
        }
        .into()
    }

    pub fn send(&self, rows: i32, w: &Work, e: &Experts) -> Step {
        let cards = self.rank.count() as i32;
        experts::QwenSend {
            rank: self.rank.index() as i32,
            cards,
            most: self.most,
            columns: 1024,
            state: self.state,
            mail0: self.at(0),
            mail1: self.at(1),
            mail2: (cards == 4).then(|| self.at(2)),
            mail3: (cards == 4).then(|| self.at(3)),
            rows,
            routed: w.routed,
            middle: w.seen,
            gain: w.result,
            down: e.down,
        }
        .into()
    }

    pub fn lexical(&self, steps: &mut Vec<Step>, m: &Memory, batch: &Batch, scale: f32) {
        let cards = self.rank.count() as i32;
        let lex = &m.lexical;
        let mut start = 0;
        for &shape in &batch.0 {
            let rows = shape.rows() as i32;
            let slice = |s: Spot, stride: u64| s.part(start as u64 * stride, rows as u64 * stride);
            let tail = m.lexical_tail.at(shape.slot);
            steps.push(
                state::QwenLexical {
                    rank: self.rank.index() as i32,
                    cards,
                    most: self.most,
                    columns: 1024,
                    state: self.state,
                    mail0: self.at(0),
                    mail1: self.at(1),
                    mail2: (cards == 4).then(|| self.at(2)),
                    mail3: (cards == 4).then(|| self.at(3)),
                    rows,
                    start,
                    gains: slice(m.work.gains, 4 * 4),
                    keep: if rows <= 8 { rows } else { 1 },
                    scale,
                    features: m.sheets[shape.slot].features,
                    key: lex.key,
                    value: lex.value,
                    nk: lex.nk,
                    nq: lex.nq,
                    nc: lex.nc,
                    conv: lex.conv,
                    past: tail.before,
                    history: tail.after,
                    wide: slice(m.work.wide, 4 * 2048 * 4),
                    scratch: m.work.scratch,
                }
                .into(),
            );
            start += rows;
        }
    }

    pub fn pick(&self, rows: i32, scores: Spot, local: Spot, best: Spot) -> Step {
        let cards = self.rank.count() as i32;
        links::QwenPick {
            rank: self.rank.index() as i32,
            cards,
            most: self.most,
            columns: 1024,
            state: self.state,
            mail0: self.at(0),
            mail1: self.at(1),
            mail2: (cards == 4).then(|| self.at(2)),
            mail3: (cards == 4).then(|| self.at(3)),
            rows,
            scores,
            local,
            best,
        }
        .into()
    }
    pub fn best(&self, rows: i32, first: i32, width: i32, scores: Spot, local: Spot, best: Spot) -> Step {
        let cards = self.rank.count() as i32;
        links::QwenBest {
            rank: self.rank.index() as i32,
            cards,
            most: self.most,
            columns: 1024,
            state: self.state,
            mail0: self.at(0),
            mail1: self.at(1),
            mail2: (cards == 4).then(|| self.at(2)),
            mail3: (cards == 4).then(|| self.at(3)),
            rows,
            first,
            width,
            scores,
            local,
            best,
        }
        .into()
    }
    pub fn gather(&self, rows: i32, columns: i32, input: Spot, output: Spot) -> Step {
        let cards = self.rank.count() as i32;
        links::QwenScores {
            rank: self.rank.index() as i32,
            cards,
            most: self.most,
            columns: 1024,
            state: self.state,
            mail0: self.at(0),
            mail1: self.at(1),
            mail2: (cards == 4).then(|| self.at(2)),
            mail3: (cards == 4).then(|| self.at(3)),
            rows,
            width: columns,
            input,
            output,
        }
        .into()
    }
}

// The registered pack keeps full weights. State, projected activations and
// cache rows must be local even for unequal groups in nonconsecutive slots.
#[cfg(all(test, feature = "registered"))]
#[test]
fn local_heads() {
    use crate::{Batch, End, Qwen4, Shape};
    use model::{Family, Part, Wishes};
    use pack::Pack;
    use std::path::PathBuf;
    use units::{Pos, Rows};

    let one = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let root = one.parent().unwrap().join("tp4");
    let packs: Vec<_> = (0..4).map(|i| Pack::open(root.join(format!("rank{i}.hpk"))).unwrap()).collect();
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    // ESTIMATE at 16,144 MiB, pass 256. The current whole-weight
    // TP4 pack leaves 6,724,588,288 bytes for 178,048-byte pages.
    let head = packs[0].head();
    let sizes = crate::Sizes::read(&head.sizes).unwrap();
    let full = Memory::new(head, &sizes, 37_768, 256, 40, 1, 0).unwrap();
    assert!(full.plan.here + (384 << 20) <= 16144 << 20);
    let fit =
        family.fit(16144 << 20, &Wishes { chats: Some(8), pass: Some(Rows(256)), longest: Some(Pos(8192)), ..Wishes::default() }).unwrap();
    for part in fit.parts {
        for rows in [1, 2, 4, 8, 9, 16, 31, 32, 33, 63, 64, 129, 256] {
            let batch = if rows <= 64 {
                Batch(
                    (0..rows)
                        .step_by(8)
                        .map(|start| {
                            let mut shape = Shape::new((rows - start).min(8), End::Verify);
                            shape.slot = 7 - start / 8;
                            shape
                        })
                        .collect(),
                )
            } else {
                Batch(vec![Shape::new(rows, End::Prompt { last: true, save: true })])
            };
            let steps = part.steps(&batch);
            part.plan().audit(&steps).unwrap();
            let count = |name| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();
            assert_eq!(count("links_table"), 0, "no projection gather at {rows} rows");
            assert_eq!(count("attention_indexed_part"), 10 * batch.0.len());
            assert_eq!(count("links_qwen_sum"), 0, "no separate expert sum at {rows} rows");
            let (chats, eights, writes) = (batch.0.len(), rows.div_ceil(8), batch.0[0].end == End::Verify);
            for (door, read, written) in [
                ("state_qwen_settle", 1, 0),
                ("state_delta_part", 30, 0),
                ("links_qwen_out", 40, 0),
                ("state_qwen_mix", 79, 0),
                // The first layer's experts go into the n-gram update.
                ("experts_qwen_route", 40, 1),
                ("experts_qwen_send", 40, 1),
                ("state_qwen_delta", 0, 30 * chats),
                ("state_qwen_mixer", 0, 10 * eights),
                ("experts_qwen_moe", 0, 39 * eights),
            ] {
                assert_eq!(count(door), if writes { written } else { read }, "{door} at {rows} rows");
            }
            let m = &part.memory;
            let mut tapes = Vec::new();
            for (step, launch) in steps.iter().filter_map(|s| if let Step::Run(model::Launch::StateQwenDelta(d)) = s { Some(d) } else { None }).enumerate() {
                let (group, number) = (step % chats, step / chats);
                let (first, slot) = ((0..group).map(|g| batch.0[g].rows() as u64).sum::<u64>(), batch.0[group].slot);
                assert_eq!((launch.rank as usize, launch.rows as usize), (m.rank.index(), batch.0[group].rows()));
                assert_eq!((launch.hidden.at, launch.mixed), (m.work.hidden.at + first * 4096, None));
                assert_eq!((launch.wide.at, launch.gains.at), (m.work.wide.at + first * 32768, m.work.gains.at + first * 16));
                assert_eq!((launch.pending, launch.decay.bytes, launch.bias.bytes), (m.sheets[slot].pending, 16, 16));
                let (states, tails) = m.states(slot);
                assert_eq!(launch.before.at, states.at + number as u64 * launch.before.bytes);
                assert_eq!(launch.tail.at, tails.at + number as u64 * launch.tail.bytes);
                tapes.push(launch.tapes);
            }
            tapes.sort_by_key(|t| t.at);
            assert!(tapes.windows(2).all(|w| w[0].end() <= w[1].at), "a tape belongs to one layer of one chat");
            let rank = m.rank.index();
            let mut first = 0;
            let mut local = 0;
            for step in &steps {
                let (input, output, n, width) = match step {
                    Step::Run(model::Launch::StateDeltaPart(d)) => {
                        assert_eq!((d.rank, d.cards, d.decay.bytes, d.bias.bytes), (rank as i32, 4, 16, 16));
                        assert_eq!(d.before.bytes, 8 * 128 * 128 * 4);
                        (d.projected, d.output, d.rows, 3088)
                    }
                    Step::Run(model::Launch::AttentionIndexedPart(d)) => {
                        assert_eq!(d.table, m.sheets[batch.0[local].slot].table);
                        (d.projected, d.output, d.rows, 3200)
                    }
                    Step::Run(model::Launch::ExpertsQwenRoute(d)) => {
                        assert_eq!((d.rank, d.cards, d.rows), (rank as i32, 4, rows as i32));
                        assert_eq!(d.gate.bytes, 128 * 2048 * 2);
                        assert_eq!(d.up.bytes, d.gate.bytes);
                        continue;
                    }
                    _ => continue,
                };
                assert_eq!(n as usize, batch.0[local].rows());
                assert_eq!(input.at, m.work.projected.at + first * width * 2);
                assert_eq!(input.bytes, n as u64 * width * 2);
                assert_eq!(output.at, m.work.seen.at + first * 1024 * 2);
                assert_eq!(output.bytes, n as u64 * 1024 * 2);
                first += n as u64;
                local += 1;
                if local == batch.0.len() {
                    assert_eq!(first, rows as u64);
                    local = 0;
                    first = 0;
                }
            }
            assert_eq!(local, 0);
        }
        assert_eq!(part.memory.tracks.iter().map(|track| track.before.bytes).sum::<u64>(), 16_252_416);
        // 10 indexed layers, one 256-wide KV head, four 128-wide index
        // entries per page, plus the score rows beyond the first eight.
        assert_eq!(crate::memory::local_page_bytes(40, 256, part.memory.rank.count()), 178_048);
        for page in &part.memory.pool.keys {
            assert_eq!(page.bytes, part.memory.slots as u64 * 256 * 2);
        }
    }
}
