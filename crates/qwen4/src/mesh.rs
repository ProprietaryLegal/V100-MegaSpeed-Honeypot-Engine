// SPDX-License-Identifier: Apache-2.0
//! Each rank owns complete heads and sends only its output contributions.
use crate::memory::{Layer, Memory, Operator, Work};
use crate::panels;
use crate::panels::Product;
use crate::round::{Batch, Shape};
use crate::weights::{Experts, Mix, Projection, Read};
use doors::attention::QwenHeads;
use doors::experts::QwenMoe;
use doors::state::{QwenDelta, QwenFeatures, QwenLexed, QwenMixer, QwenSettle};
use doors::{On, attention, experts, links, state};
use model::{Lay, Spot, Step};
use pack::{Head, Rank};

pub struct Mesh {
    rank: Rank,
    most: i32,
    state: Spot,
    mailbox: Spot,
    /// Where the four cards put what they add to this card's rows of a long pass, each in a place of its own.
    pub shares: Option<Spot>,
    quick: Option<Quick>,
}

/// For written rounds over four cards: two launches a layer, each with a mixer at its end, and letters instead of the mailbox. A launch takes
/// up to sixteen rows; more go one launch after the other. A row has the same bits whoever stands beside it.
struct Quick {
    /// Two companies of chats can go through their layers beside each other.
    own: [Places; 2],
    /// What the heads' launch keeps between its own blocks, and where the cards tell each other what a row far in its chat reads. Only one of them runs at a time.
    heads: Spot,
    far: Spot,
}

/// What a company has for itself: its letters, and what goes from block to block.
#[derive(Clone, Copy)]
struct Places {
    post: Spot,
    parts: Spot,
    counts: Spot,
    scores: Spot,
    middle: Spot,
    layer: Spot,
    /// What the cards tell each other for the n-gram update, and this card's stream's keys.
    lexed: Spot,
    keys: Spot,
}

impl Places {
    fn new(lay: &mut Lay) -> Self {
        let [post, parts, counts, scores, middle, layer, lexed, keys] = [
            QwenMoe::post0_bytes(),
            QwenMoe::mix_work_bytes(),
            QwenMoe::work_bytes(),
            QwenMoe::scores_bytes(),
            QwenMoe::middle_bytes(),
            QwenDelta::work_bytes(),
            QwenLexed::mail0_bytes(),
            QwenLexed::keys_bytes(TOGETHER.0 as i32),
        ]
        .map(|bytes| lay.fit(bytes));
        Self { post, parts, counts, scores, middle, layer, lexed, keys }
    }
}

impl Quick {
    fn new(lay: &mut Lay) -> Self {
        let own = std::array::from_fn(|_| Places::new(lay));
        let [heads, far] = [QwenHeads::work_bytes(), QwenHeads::far0_bytes()].map(|bytes| lay.fit(bytes));
        Self { own, heads, far }
    }
}

/// So many rows of so many chats a launch takes.
const TOGETHER: (u64, usize) = (16, 8);

/// Chats that share their launches: whose they are, their first row in the round, and which places they have.
#[derive(Clone, Copy)]
struct Company<'a> {
    chats: &'a [Shape],
    first: u64,
    places: usize,
}

impl Company<'_> {
    fn rows(&self) -> u64 {
        self.chats.iter().map(|chat| chat.rows() as u64).sum()
    }
    /// This company's rows of a place that has them all.
    fn of(&self, spot: Spot, bytes: u64) -> Spot {
        spot.part(self.first * bytes, self.rows() * bytes)
    }
    /// Something of each of its chats, as launches have it.
    fn each(&self, of: fn(&Shape) -> usize) -> [i32; TOGETHER.1] {
        std::array::from_fn(|i| self.chats.get(i).map_or(0, |chat| of(chat) as i32))
    }
}

/// The chats of a round, as many a launch as their rows allow.
fn companies(batch: &Batch) -> Vec<Company<'_>> {
    let (mut all, mut left, mut first): (Vec<Company>, _, _) = (vec![], &batch.0[..], 0);
    while !left.is_empty() {
        let company = |many: usize| Company { chats: &left[..many], first, places: all.len() % 2 };
        let now = (1..=left.len().min(TOGETHER.1)).map(company).take_while(|c| c.rows() <= TOGETHER.0).last().expect("a chat has at most eight rows here");
        (left, first) = (&left[now.chats.len()..], first + now.rows());
        all.push(now);
    }
    all
}

/// The chats that go through a round's layers at the same time: a launch's, or those of two launches beside each other, in two companies that share a walk and are as even as can
/// be, for the larger one is waited for. The chats of a single launch stay together: sixteen rows in one company take less time than twice eight side by side (MEASURED, four
/// V100s, 2026-12-30: a state layer and its experts 144 us and 156).
fn side_by_side(batch: &Batch) -> Vec<Vec<Company<'_>>> {
    let mut left = &batch.0[..];
    let beside = |launches: &[Company<'_>]| {
        let (chats, rest) = left.split_at(launches.iter().map(|launch| launch.chats.len()).sum());
        left = rest;
        let all = Company { chats, first: launches[0].first, places: 0 };
        if launches.len() == 1 {
            return vec![all];
        }
        let cut = |many: usize| {
            let one = Company { chats: &chats[..many], ..all };
            [one, Company { chats: &chats[many..], first: one.first + one.rows(), places: 1 }]
        };
        let may = (1..chats.len()).filter(|many| (*many).max(chats.len() - many) <= TOGETHER.1);
        let fair = may.min_by_key(|&many| cut(many).map(|c| c.rows()).into_iter().max()).expect("two launches are such a cut");
        cut(fair).to_vec()
    };
    companies(batch).chunks(2).map(beside).collect()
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
            .checked_add(links::QwenOut::mail0_bytes(Self::most(head.rank, pass), head.rank.count() as i32, 1024)?)?
            .checked_add(Self::share_bytes(head, pass).unwrap_or(0))
    }

    /// At the larger pass sizes shares have a dedicated allocation.
    fn share_bytes(head: &Head, pass: u32) -> Option<u64> {
        (Self::by_letters(head) && pass >= 512).then(|| links::QwenShareHeads::share0_bytes(4, pass.div_ceil(4) as i32)).flatten()
    }

    pub fn new(lay: &mut Lay, head: &Head, pass: u32, routed: Spot, kept: &mut Vec<Spot>, answer: &mut Spot) -> Option<Self> {
        let rank = head.rank;
        if rank.count() == 1 {
            return None;
        }
        let most = Self::most(rank, pass);
        let state = lay.fit(links::QwenOut::state_bytes());
        let mailbox = lay.fit(links::QwenOut::mail0_bytes(most, rank.count() as i32, 1024));
        // The runner checks the sticky peer status at the end of the answer.
        answer.bytes = state.at - answer.at + 16;
        // In a striped prompt the router still uses the first 256 floats per row.
        // No rank forms a full routed sum. Put short passes' shares behind the scores.
        let shares = if Self::by_letters(head) && (64..512).contains(&pass) {
            let scores = experts::QwenRoute::scores_bytes(pass as i32).expect("router scores");
            let bytes = links::QwenShareHeads::share0_bytes(4, pass.div_ceil(4) as i32).expect("four shares");
            Some(routed.part(scores, bytes))
        } else {
            Self::share_bytes(head, pass).map(|bytes| lay.take(bytes))
        };
        let quick = Self::by_letters(head).then(|| Quick::new(lay));
        let mesh = Self { rank, most, state, mailbox, shares, quick };
        kept.push(state);
        kept.extend((0..rank.count()).flat_map(|i| [Some(mailbox), shares].into_iter().flatten().map(move |spot| (i, spot))).map(|(i, spot)| mesh.on(i, spot)));
        if let Some(quick) = &mesh.quick {
            let [one, two] = quick.own;
            kept.extend((0..rank.count()).flat_map(|i| [one.post, two.post, one.lexed, two.lexed, quick.far].map(|spot| mesh.on(i, spot))));
            kept.extend(quick.own.iter().flat_map(|own| [own.parts, own.counts, own.scores, own.middle, own.layer]));
            kept.push(quick.heads);
        }
        Some(mesh)
    }

    fn at(&self, i: usize) -> Spot {
        self.on(i, self.mailbox)
    }

    /// Where a launch of this card says that it has waited in vain.
    pub fn state(&self) -> Spot {
        self.state
    }

    /// The same place on another card.
    pub fn on(&self, i: usize, spot: Spot) -> Spot {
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
        let [before, tail, tapes] = m.states();
        let slots = m.sheets.len() as i32;
        let layers = (before.bytes / QwenDelta::before_bytes(slots)?) as i32;
        let stride = (tapes.bytes / layers as u64) as i32 / slots;
        Some(QwenSettle { layers, slots, slot: slot as i32, stride, pending: m.of_slots(m.sheets[0].pending), tapes, before, tail }.into())
    }

    /// A state layer up to its experts, for the rows of some chats.
    fn delta(&self, m: &Memory, layer: &Layer, company: &Company) -> Step {
        let own = &self.quick.as_ref().expect("a round that goes by letters").own[company.places];
        let (&Operator::Delta { conv, decay, bias, norm, tail, matrices }, Projection::Rows(matrix), Projection::Rows(last), &Read::Rows(mix_block)) =
            (&layer.mixer, layer.projection, layer.out, &layer.feed.read)
        else {
            unreachable!("letters are for matrices of halves")
        };
        let (rank, w) = (self.rank.index() as u64, &m.work);
        let of_heads = |spot: Spot| spot.part(rank * 16, 16);
        QwenDelta {
            rank: rank as i32,
            rows: company.rows() as i32,
            slots: m.sheets.len() as i32,
            which: company.each(|chat| chat.slot),
            counts: company.each(|chat| chat.rows()),
            stride: matrices.after.bytes as i32,
            state: self.state,
            post0: self.on(0, own.post),
            post1: self.on(1, own.post),
            post2: self.on(2, own.post),
            post3: self.on(3, own.post),
            hidden: company.of(w.hidden, 4096),
            matrix,
            conv,
            decay: of_heads(decay),
            bias: of_heads(bias),
            norm,
            pending: m.of_slots(m.sheets[0].pending),
            before: m.of_slots(matrices.before),
            tail: m.of_slots(tail.before),
            tapes: m.of_slots(matrices.after),
            last,
            wide: company.of(w.wide, 4 * 2048 * 4),
            mix_norm: layer.feed.norm,
            mix_down: layer.feed.down,
            mix_up: layer.feed.up,
            mix_block,
            mixed: None,
            gains: company.of(w.gains, 4 * 4),
            mix_work: own.parts,
            work: own.layer,
        }
        .into()
    }

    /// A layer of heads up to its experts, for the rows of some chats.
    fn indexed(&self, m: &Memory, layer: &Layer, company: &Company) -> Step {
        let quick = self.quick.as_ref().expect("a round that goes by letters");
        let own = &quick.own[company.places];
        let (&Operator::Indexed { qnorm, knorm, iqnorm, iknorm, tail, pages }, Projection::Rows(matrix), Projection::Rows(last), &Read::Rows(mix_block)) =
            (&layer.mixer, layer.projection, layer.out, &layer.feed.read)
        else {
            unreachable!("letters are for matrices of halves")
        };
        let (w, sheet) = (&m.work, &m.sheets[0]);
        let within = |spot: Spot| (spot.at - m.letters.at) as i32;
        QwenHeads {
            rank: self.rank.index() as i32,
            rows: company.rows() as i32,
            slots: m.sheets.len() as i32,
            which: company.each(|chat| chat.slot),
            counts: company.each(|chat| chat.rows()),
            room: m.slots,
            stride: (m.letters.bytes / m.sheets.len() as u64) as i32,
            first: within(sheet.first),
            places: within(sheet.places),
            angles: within(sheet.angles),
            table: within(sheet.table),
            state: self.state,
            post0: self.on(0, own.post),
            post1: self.on(1, own.post),
            post2: self.on(2, own.post),
            post3: self.on(3, own.post),
            far0: self.on(0, quick.far),
            far1: self.on(1, quick.far),
            far2: self.on(2, quick.far),
            far3: self.on(3, quick.far),
            hidden: company.of(w.hidden, 4096),
            matrix,
            qnorm,
            knorm,
            iqnorm,
            iknorm,
            letters: m.letters,
            past: m.of_slots(tail.before),
            history: m.of_slots(tail.after),
            keys: pages.keys,
            values: pages.values,
            index: pages.index,
            last,
            wide: company.of(w.wide, 4 * 2048 * 4),
            mix_norm: layer.feed.norm,
            mix_down: layer.feed.down,
            mix_up: layer.feed.up,
            mix_block,
            mixed: None,
            gains: company.of(w.gains, 4 * 4),
            mix_work: own.parts,
            work: quick.heads,
        }
        .into()
    }

    /// All layers of a written round. What is between two layers of heads goes company by company, so that one walk (kernels/round/qwen_layers.cu) has the
    /// same half layers of both: neither takes much longer beside the other than alone. The sums of the first layer's experts go to the n-gram update, which is a launch of its own.
    pub fn written(&self, steps: &mut Vec<Step>, m: &Memory, batch: &Batch, scale: f32) {
        for companies in side_by_side(batch) {
            steps.extend(companies.iter().map(|company| self.features(m, company, scale)));
            steps.extend(companies.iter().map(|company| self.streams(m, company)));
            let mut ways: Vec<Vec<Step>> = companies.iter().map(|_| vec![]).collect();
            for (i, layer) in m.layers.iter().enumerate() {
                let of_heads = matches!(layer.mixer, Operator::Indexed { .. });
                if i == 1 {
                    steps.extend(ways.iter_mut().flat_map(std::mem::take));
                    steps.extend(companies.iter().map(|company| self.lexed(m, company, &layer.read)));
                }
                for (way, company) in ways.iter_mut().zip(&companies) {
                    if let Some(draft) = &m.draft {
                        draft.tap(way, i, company.first, company.rows() as i32, m.work.hidden);
                    }
                    if !of_heads {
                        way.push(self.delta(m, layer, company));
                    }
                }
                if of_heads {
                    steps.extend(ways.iter_mut().flat_map(std::mem::take));
                    steps.extend(companies.iter().map(|company| self.indexed(m, layer, company)));
                }
                let next = (i > 0).then(|| m.layers.get(i + 1).map_or(&m.last, |next| &next.read));
                for (way, company) in ways.iter_mut().zip(&companies) {
                    way.push(self.chosen(company, &m.work, &layer.experts, next));
                }
            }
            steps.extend(ways.into_iter().flatten());
        }
    }

    /// What the n-grams of the rows stand for: this card's quarter.
    fn features(&self, m: &Memory, company: &Company, scale: f32) -> Step {
        let own = &self.quick.as_ref().expect("a round that goes by letters").own[company.places];
        QwenFeatures {
            rank: self.rank.index() as i32,
            rows: company.rows() as i32,
            slots: m.sheets.len() as i32,
            which: company.each(|chat| chat.slot),
            counts: company.each(|chat| chat.rows()),
            stride: (m.letters.bytes / m.sheets.len() as u64) as i32,
            first: (m.sheets[0].features.at - m.letters.at) as i32,
            scale,
            letters: m.letters,
            key: m.lexical.key,
            value: m.lexical.value,
            keys: own.keys,
            mail0: self.on(0, own.lexed),
            mail1: self.on(1, own.lexed),
            mail2: self.on(2, own.lexed),
            mail3: self.on(3, own.lexed),
        }
        .into()
    }

    /// The first mixer of all, to which nothing comes from a half layer before it.
    fn streams(&self, m: &Memory, company: &Company) -> Step {
        let own = &self.quick.as_ref().expect("a round that goes by letters").own[company.places];
        let (w, mix) = (&m.work, &m.layers[0].read);
        let Read::Rows(block) = mix.read else { unreachable!("letters are for plain mixers") };
        QwenMixer {
            rank: self.rank.index() as i32,
            rows: company.rows() as i32,
            incoming: 0,
            seen: None,
            matrix: None,
            state: self.state,
            post0: self.on(0, own.post),
            post1: self.on(1, own.post),
            post2: self.on(2, own.post),
            post3: self.on(3, own.post),
            wide: company.of(w.wide, 4 * 2048 * 4),
            norm: mix.norm,
            down: mix.down,
            up: mix.up,
            block,
            hidden: company.of(w.hidden, 4096),
            gains: company.of(w.gains, 4 * 4),
            work: own.parts,
        }
        .into()
    }

    /// The n-gram update of the streams, behind the first layer's experts, and the mixer behind it.
    fn lexed(&self, m: &Memory, company: &Company, next: &Mix) -> Step {
        let own = &self.quick.as_ref().expect("a round that goes by letters").own[company.places];
        let (w, lex) = (&m.work, &m.lexical);
        let Read::Rows(mix_block) = next.read else { unreachable!("letters are for plain mixers") };
        QwenLexed {
            rank: self.rank.index() as i32,
            rows: company.rows() as i32,
            slots: m.sheets.len() as i32,
            which: company.each(|chat| chat.slot),
            counts: company.each(|chat| chat.rows()),
            state: self.state,
            post0: self.on(0, own.post),
            post1: self.on(1, own.post),
            post2: self.on(2, own.post),
            post3: self.on(3, own.post),
            mail0: self.on(0, own.lexed),
            mail1: self.on(1, own.lexed),
            mail2: self.on(2, own.lexed),
            mail3: self.on(3, own.lexed),
            hidden: company.of(w.hidden, 4096),
            keys: own.keys,
            nk: lex.nk,
            nq: lex.nq,
            nc: lex.nc,
            conv: lex.conv,
            past: m.of_slots(m.lexical_tail.before),
            history: m.of_slots(m.lexical_tail.after),
            wide: company.of(w.wide, 4 * 2048 * 4),
            mix_norm: next.norm,
            mix_down: next.down,
            mix_up: next.up,
            mix_block,
            gains: company.of(w.gains, 4 * 4),
            mix_work: own.parts,
        }
        .into()
    }

    /// A layer's experts, then the mixer behind them; without one their sums stay with the cards.
    fn chosen(&self, company: &Company, w: &Work, e: &Experts, next: Option<&Mix>) -> Step {
        let own = &self.quick.as_ref().expect("a round that goes by letters").own[company.places];
        let mix_block = next.and_then(|next| if let Read::Rows(block) = next.read { block } else { unreachable!("letters are for plain mixers") });
        let size = e.gate.bytes / self.rank.count() as u64;
        let stripe = |s: Spot| s.part(self.rank.index() as u64 * size, size);
        QwenMoe {
            rank: self.rank.index() as i32,
            rows: company.rows() as i32,
            state: self.state,
            post0: self.on(0, own.post),
            post1: self.on(1, own.post),
            post2: self.on(2, own.post),
            post3: self.on(3, own.post),
            hidden: company.of(w.hidden, 4096),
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
            scores: own.scores,
            middle: own.middle,
            work: own.counts,
            wide: company.of(w.wide, 4 * 2048 * 4),
            gains: company.of(w.gains, 4 * 4),
            mixed: None,
            mix_norm: next.map(|next| next.norm),
            mix_down: next.map(|next| next.down),
            mix_up: next.map(|next| next.up),
            mix_block,
            mix_work: own.parts,
        }
        .into()
    }

    pub fn heads(&self, steps: &mut Vec<Step>, m: &Memory, batch: &Batch, layer: &Layer, feed: bool, reading: bool) {
        let rank = self.rank.index() as i32;
        let cards = self.rank.count() as i32;
        let rows = batch.rows() as i32;
        let w = &m.work;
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
            // Nobody goes back into a pass that reads. The other launches of it know only passes of up to eight rows that leave every row's state.
            let (keep, states) = (if rows <= 8 { rows } else { 1 }, if m.taped || rows > 8 { 1 } else { rows });
            let slice = |spot: Spot, n: i32| spot.part(start * n as u64 * 2, rows as u64 * n as u64 * 2);
            let projected = slice(w.projected, width);
            let output = slice(w.seen, 4096 / cards);
            steps.push(match layer.mixer {
                Operator::Delta { conv, decay, bias, norm, tail, matrices, .. } => {
                    let bytes = 64 / cards as u64;
                    let head = |spot: Spot| spot.part(rank as u64 * bytes, bytes);
                    super::round::advance(state::DeltaPart {
                        rank,
                        cards,
                        rows,
                        keep: states,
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
                    })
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

#[cfg(test)]
#[test]
fn chats_share_a_launch_while_their_rows_fit() {
    use crate::End;
    let of = |rows: &[usize]| {
        let batch = Batch(rows.iter().map(|&n| Shape::new(n, End::Verify)).collect());
        companies(&batch).iter().map(|c| (c.first, c.chats.len(), c.places)).collect::<Vec<_>>()
    };
    assert_eq!(of(&[8]), [(0, 1, 0)]);
    assert_eq!(of(&[8, 8, 1]), [(0, 2, 0), (16, 1, 1)]);
    assert_eq!(of(&[8, 3, 6]), [(0, 2, 0), (11, 1, 1)]);
    assert_eq!(of(&[4; 5]), [(0, 4, 0), (16, 1, 1)]);
    assert_eq!(of(&[1; 8]), [(0, 8, 0)]);
    assert_eq!(of(&[8; 5]), [(0, 2, 0), (16, 2, 1), (32, 1, 0)]);
}

#[cfg(test)]
#[test]
fn companies_share_a_walk_as_evenly_as_can_be() {
    use crate::End;
    // For each walk: its companies, the first row of each, its rows and its places.
    let of = |rows: &[usize]| {
        let batch = Batch(rows.iter().map(|&n| Shape::new(n, End::Verify)).collect());
        side_by_side(&batch).iter().map(|b| b.iter().map(|c| (c.first, c.rows(), c.places)).collect::<Vec<_>>()).collect::<Vec<_>>()
    };
    let one = |rows| vec![vec![(0, rows, 0)]];
    assert_eq!((of(&[8]), of(&[8, 8]), of(&[1, 8, 2]), of(&[4; 4]), of(&[1; 8])), (one(8), one(16), one(11), one(16), one(8)));
    let two = |a, b| vec![(0, a, 0), (a, b, 1)];
    assert_eq!(of(&[4; 5]), [two(8, 12)], "both have a launch of their own, but not one of sixteen and one of four rows");
    assert_eq!(of(&[8, 8, 1]), [two(8, 9)]);
    assert_eq!(of(&[8; 4]), [two(16, 16)]);
    assert_eq!(of(&[1; 16]), [two(8, 8)], "a launch takes eight chats");
    assert_eq!(of(&[8, 8, 8, 8, 8, 4]), [two(16, 16), vec![(32, 12, 0)]]);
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
            assert_eq!(count("links_qwen_sum"), 0, "no separate expert sum at {rows} rows");
            let (sixteens, writes) = (rows.div_ceil(16), batch.0[0].end == End::Verify);
            for (door, read, written) in [
                ("state_qwen_settle", 1, 0),
                ("state_delta_part", if rows < 256 { 30 } else { 0 }, 0),
                ("state_qwen_block_delta", if rows < 256 { 0 } else { 30 }, 0),
                ("attention_indexed_part", 10, 0),
                ("links_qwen_out", 0, 0),
                ("links_qwen_share_heads", 40, 0),
                ("state_qwen_mix", 0, 0),
                ("links_qwen_first_mix", 2, 0),
                ("links_qwen_long_mix", 77, 0),
                ("experts_qwen_route", 0, 0),
                ("experts_route", 40, 0),
                ("experts_qwen_short_gate", 40, 0),
                ("experts_qwen_send", 0, 0),
                ("links_qwen_share_experts", 40, 0),
                ("state_qwen_delta", 0, 30 * sixteens),
                ("attention_qwen_heads", 0, 10 * sixteens),
                ("experts_qwen_moe", 0, 40 * sixteens),
                ("state_qwen_features", 0, sixteens),
                ("state_qwen_mixer", 0, sixteens),
                ("state_qwen_lexed", 0, sixteens),
            ] {
                assert_eq!(count(door), if writes { written } else { read }, "{door} at {rows} rows");
            }
            let m = &part.memory;
            // All chats but the last one have eight rows: two of them make a launch. Two pairs at a time go through all layers, by turns: three state layers of the one, those of
            // the other, the heads of both. Behind the first layer of both comes the n-gram update.
            let pairs: Vec<_> = batch.0.chunks(2).collect();
            let order = |in_four: std::ops::Range<usize>| {
                let mut order = vec![];
                for two in (0..pairs.len()).step_by(2) {
                    let both = two..(two + 2).min(pairs.len());
                    let of = |layers: std::ops::Range<usize>| both.clone().flat_map(move |pair| layers.clone().map(move |layer| (pair, layer)));
                    if in_four.start == 0 {
                        order.extend(of(0..1));
                    }
                    for four in 0..10 {
                        order.extend(of((4 * four + in_four.start).max(1)..4 * four + in_four.end));
                    }
                }
                order
            };
            // Each pair of the two has its own letters, and its own places for what goes from block to block.
            let mut places = std::collections::BTreeSet::new();
            let [states, tails, tapes] = m.states();
            let launches = steps.iter().filter_map(|s| if let Step::Run(model::Launch::StateQwenDelta(d)) = s { Some(d) } else { None });
            for (launch, (pair, layer)) in launches.zip(order(0..3)) {
                let (first, chats, layer) = (16 * pair as u64, pairs[pair], layer - layer / 4);
                places.insert((pair % 2, "states", [launch.post0.at, launch.mix_work.at, launch.work.at]));
                let two = |of: fn(&Shape) -> usize| [of(&chats[0]) as i32, chats.get(1).map_or(0, of) as i32, 0, 0, 0, 0, 0, 0];
                assert_eq!((launch.which, launch.counts), (two(|c| c.slot), two(|c| c.rows())));
                assert_eq!((launch.rank as usize, launch.rows, launch.slots), (m.rank.index(), launch.counts.iter().sum(), 8));
                assert_eq!((launch.hidden.at, launch.mixed), (m.work.hidden.at + first * 4096, None));
                assert_eq!((launch.wide.at, launch.gains.at), (m.work.wide.at + first * 32768, m.work.gains.at + first * 16));
                assert_eq!((launch.pending.at, launch.decay.bytes, launch.bias.bytes), (m.sheets[0].pending.at, 16, 16));
                for (own, all) in [(launch.before, states), (launch.tail, tails), (launch.tapes, tapes)] {
                    assert_eq!((own.at, own.bytes), (all.at + layer as u64 * own.bytes, all.bytes / 30));
                }
                // A chat's tapes lie where a pass puts out only this chat's states.
                let track = m.tracks.iter().find(|t| t.before.at == launch.before.at).unwrap();
                for (slot, sheet) in m.sheets.iter().enumerate() {
                    let (after, tape) = (track.at(slot).after, launch.tapes.at + slot as u64 * launch.stride as u64);
                    assert!(after.at <= tape && tape + 2 * 94464 <= after.end(), "a chat's tapes and another one's states share a place");
                    assert_eq!(sheet.pending.at, launch.pending.at + 16 * slot as u64);
                }
            }
            let heads: Vec<_> = m.layers.iter().filter_map(|l| if let Operator::Indexed { tail, pages, .. } = l.mixer { Some((tail, pages)) } else { None }).collect();
            let launches = steps.iter().filter_map(|s| if let Step::Run(model::Launch::AttentionQwenHeads(d)) = s { Some(d) } else { None });
            for (launch, (pair, layer)) in launches.zip(order(3..4)) {
                let (first, chats, (tail, pages)) = (16 * pair as u64, pairs[pair], heads[layer / 4]);
                places.insert((pair % 2, "heads", [launch.post0.at, launch.mix_work.at, launch.work.at]));
                let two = |of: fn(&Shape) -> usize| [of(&chats[0]) as i32, chats.get(1).map_or(0, of) as i32, 0, 0, 0, 0, 0, 0];
                assert_eq!((launch.which, launch.counts), (two(|c| c.slot), two(|c| c.rows())));
                assert_eq!((launch.rank as usize, launch.rows, launch.slots, launch.room), (m.rank.index(), launch.counts.iter().sum(), 8, m.slots));
                assert_eq!((launch.hidden.at, launch.mixed), (m.work.hidden.at + first * 4096, None));
                assert_eq!((launch.wide.at, launch.gains.at), (m.work.wide.at + first * 32768, m.work.gains.at + first * 16));
                assert_eq!((launch.keys.at, launch.values.at, launch.index.at), (pages.keys.at, pages.values.at, pages.index.at));
                for (slot, sheet) in m.sheets.iter().enumerate() {
                    let own = |at: i32| launch.letters.at + slot as u64 * launch.stride as u64 + at as u64;
                    let named = [launch.first, launch.places, launch.angles, launch.table].map(own);
                    assert_eq!(named, [sheet.first, sheet.places, sheet.angles, sheet.table].map(|s| s.at), "a slot's letters");
                    let track = tail.at(slot);
                    assert_eq!((launch.past.at + slot as u64 * 768, launch.history.at + slot as u64 * 8 * 768), (track.before.at, track.after.at));
                }
            }
            if writes {
                let chosen = steps.iter().filter_map(|s| if let Step::Run(model::Launch::ExpertsQwenMoe(d)) = s { Some(d) } else { None });
                places.extend(chosen.map(|d| (usize::from(d.hidden.at != m.work.hidden.at && (d.hidden.at - m.work.hidden.at) / (16 * 4096) % 2 == 1), "experts", [d.post0.at, d.mix_work.at, d.work.at])));
                let of = |places: &std::collections::BTreeSet<(usize, &'static str, [u64; 3])>, own: usize| places.iter().filter(|p| p.0 == own).map(|p| (p.1, p.2)).collect::<Vec<_>>();
                let (one, two) = (of(&places, 0), of(&places, 1));
                assert_eq!((one.len(), two.len()), (3, if pairs.len() > 1 { 3 } else { 0 }), "a pair has the same places in all layers");
                assert!(one.iter().zip(&two).all(|(a, b)| a.0 == b.0 && a.1[0] != b.1[0] && a.1[1] != b.1[1] && (a.0 == "heads") == (a.1[2] == b.1[2])));
            }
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
                    Step::Run(model::Launch::StateQwenBlockDelta(d)) => {
                        assert_eq!((d.rank, d.cards, d.decay.bytes, d.bias.bytes), (rank as i32, 4, 16, 16));
                        assert_eq!(d.before.bytes, 8 * 128 * 128 * 4);
                        (d.projected, d.output, d.rows, 3088)
                    }
                    Step::Run(model::Launch::AttentionIndexedPart(d)) => {
                        assert_eq!(d.table, m.sheets[batch.0[local].slot].table);
                        (d.projected, d.output, d.rows, 3200)
                    }
                    Step::Run(model::Launch::ExpertsQwenShortGate(d)) => {
                        assert_eq!((d.rows, d.gate.bytes, d.up.bytes), (rows as i32, 128 * 2048 * 2, 128 * 2048 * 2));
                        assert_eq!((d.hidden, d.middle, d.gain), (m.work.hidden, m.work.seen, m.work.result));
                        continue;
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
