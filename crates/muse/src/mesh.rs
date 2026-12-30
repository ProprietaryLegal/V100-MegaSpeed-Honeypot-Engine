// SPDX-License-Identifier: Apache-2.0
//! A rank owns whole query heads, one K/V head, part of the MLP and consecutive words.
//! The prompt residual belongs to its tile owner. A shape and a letter never depend on rank.

use crate::memory::{Need, ROUND};
use crate::{FAMILY, Sizes, draft::pieces as draft_pieces, round::FEW};
use doors::{Launch, On, Spot, draft, draw, head, links, multiply, norm};
use layers::Pieces;
use model::{Lay, Step};
use pack::{Head, Rank};

/// The most rows whose sums the cards push to each other: a round, or the blocks of the drafter.
const PUSHED: i32 = 160;
/// The most rows for which a sandwich multiplies the next matrix too: a chat with its drafts, or a few chats.
const JOINED: i32 = 16;
/// The same for the drafter's programs: the blocks of one chat or of a few, and the rows whose keys and values it keeps.
const DRAFTED: i32 = 16;

pub(crate) fn read(heads: &[&Head]) -> Result<Sizes, String> {
    let cards = heads.len();
    if !matches!(cards, 1 | 2 | 4) {
        return Err(format!("Muse needs 1, 2 or 4 pack files, got {cards}"));
    }
    let first = heads[0];
    for (index, h) in heads.iter().enumerate() {
        if h.family != FAMILY || (h.rank.index(), h.rank.count()) != (index, cards) {
            return Err(format!("expected Muse rank {index} of {cards}, found {} rank {} of {}", h.family, h.rank.index(), h.rank.count()));
        }
        // Every tensor has the same layout, including its scale and offset.
        // The contents and block checksums of a shard belong to it alone.
        if index > 0 && (h.fingerprint != first.fingerprint || h.sizes != first.sizes || h.tensors != first.tensors
            || h.data_bytes != first.data_bytes || h.drafter != first.drafter || h.pictures != first.pictures
            || h.tokenizer != first.tokenizer || h.chat_form != first.chat_form) {
            return Err(format!("Muse rank {index} does not belong with rank 0"));
        }
    }
    let mut sizes = Sizes::read(&json::Value::Object(first.sizes.clone()).at("sizes")).map_err(|e| e.to_string())?;
    if cards > 1 {
        if (sizes.width, sizes.heads, sizes.kv_heads, sizes.mlp, sizes.words, sizes.columns) != (6656, 32, 2, 19968, 202048, 202240) {
            return Err("this split does not have the dimensions of Muse Glimmer".into());
        }
        sizes.heads /= cards as i32;
        sizes.kv_heads = 1;
        sizes.mlp /= cards as i32;
        sizes.columns /= cards as i32;
    }
    Ok(sizes)
}

#[derive(Clone, Debug)]
pub(crate) struct Mesh {
    rank: Rank,
    stride: i32,
    mailbox: Spot,
    /// The sums of [`PUSHED`] rows from every card, twice.
    mail: Spot,
    /// The same for the numbers of the drafter's filter.
    filters: Option<Spot>,
    local: Spot,
    joined: Spot,
    pub best: Spot,
    pub answer: Spot,
}

/// Panels that lie behind each other in the pack, as one matrix.
fn beside(places: &[Spot]) -> Spot {
    for two in places.windows(2) {
        assert_eq!(two[0].at + two[0].bytes, two[1].at, "matrices of one multiply lie behind each other");
    }
    Spot { bytes: places.iter().map(|place| place.bytes).sum(), ..places[0] }
}

/// The same for their bases, if each of them has some.
fn bases_beside(places: &[Option<Spot>]) -> Option<Spot> {
    places.iter().copied().collect::<Option<Vec<_>>>().map(|places| beside(&places))
}

/// O or down, when it is multiplied right behind a program that can ask for its first codes meanwhile.
#[derive(Clone, Copy, Default)]
struct Soon {
    soon_width: i32,
    soon_codes: Option<Spot>,
    soon_scales: Option<Spot>,
}

/// `cards`: among so many the plan of one card still has to be shared out.
fn soon(next: Option<&Step>, cards: i32) -> Soon {
    match next {
        Some(Step::Run(Launch::MultiplyPlain(d))) if d.columns == 6656 => Soon { soon_width: d.width / cards, soon_codes: Some(d.codes), soon_scales: Some(d.scales) },
        _ => Soon::default(),
    }
}

impl Mesh {
    pub fn lay(lay: &mut Lay, sizes: &Sizes, rank: Rank, need: Need, drafts: bool, local: Spot, logs: u64) -> Option<Self> {
        let cards = rank.count() as i32;
        if cards == 1 {
            return None;
        }
        let scores = links::Scores::input_bytes(ROUND as i32, sizes.columns).expect("checked score shape");
        let tiles = links::Tiles::input_bytes(ROUND as i32, sizes.columns).expect("checked tile shape");
        // One 128-row FP32 tile per rank per wave, including the last short wave.
        let waves = need.pass.div_ceil(128 * cards as u32);
        let owned = u64::from(waves) * 128 * sizes.width as u64 * 4;
        let stride = owned.max(tiles).max(scores).next_multiple_of(16) as i32;
        let joined = lay.take(scores.max(tiles) * cards as u64);
        // One host copy. The final 16 bytes of the answer are the beginning
        // of the local box, including the sticky fault and device generation.
        let best = lay.take(local.bytes + logs).part(0, local.bytes);
        let mailbox = lay.fit(links::Sum::box0_bytes(cards, stride));
        let mail = lay.fit(links::Sandwich::mail0_bytes(PUSHED, cards, sizes.width));
        let filters = drafts.then(|| lay.fit(links::Inlet::mail0_bytes(PUSHED, cards, 1664)));
        let answer = Spot { bytes: mailbox.at - best.at + 16, ..best };
        Some(Self { rank, stride, mailbox, mail, filters, local, joined, best, answer })
    }

    fn on(&self, i: usize, spot: Spot) -> Spot {
        let on = if i == self.rank.index() { On::Here } else { On::Peer(i as u8) };
        Spot { on, ..spot }
    }

    fn at(&self, i: usize) -> Spot {
        self.on(i, self.mailbox)
    }

    fn peers(&self, place: Spot) -> (Spot, Option<Spot>, Option<Spot>) {
        let at = |n: usize| Spot { on: On::Peer((n + usize::from(n >= self.rank.index())) as u8), ..place };
        (at(0), (self.rank.count() == 4).then(|| at(1)), (self.rank.count() == 4).then(|| at(2)))
    }

    fn spread(&self, local: Spot, first: i32, rows: i32) -> Step {
        let (rank, cards) = (self.rank.index() as i32, self.rank.count() as i32);
        let (peer0, peer1, peer2) = self.peers(local);
        links::Spread {
            rank, cards, stride: self.stride, box0: self.at(0), box1: self.at(1),
            box2: (cards == 4).then(|| self.at(2)), box3: (cards == 4).then(|| self.at(3)),
            rows, first, local, peer0, peer1, peer2,
        }.into()
    }

    pub fn boxes(&self) -> impl Iterator<Item = Spot> + '_ {
        (0..self.rank.count()).flat_map(|i| [Some(self.at(i)), Some(self.on(i, self.mail)), self.filters.map(|mail| self.on(i, mail))]).flatten()
    }

    /// What the drafter keeps of the rows of one chat: behind its first matrix and the norm stand K, V and their places in the window, layer by layer.
    fn keep(&self, taps: &draft::Features, norm: &norm::Rms, steps: &mut impl Iterator<Item = Step>) -> Step {
        let (rank, cards) = (self.rank.index() as i32, self.rank.count() as i32);
        let mut layers = Vec::with_capacity(5);
        for _ in 0..5 {
            let (Some(Step::Run(Launch::MultiplyPlain(k))), Some(Step::Run(Launch::MultiplyPlain(v))), Some(Step::Run(Launch::DraftRemember(d)))) = (steps.next(), steps.next(), steps.next())
            else { unreachable!("K, V and their places for every layer") };
            assert_eq!((k.input, v.input, d.k, d.v, k.columns, v.columns), (norm.output, norm.output, k.output, v.output, 1024, 1024));
            layers.push((k, v, d));
        }
        let mail = |i: usize| self.on(i, self.mail);
        let last = layers[0].2;
        let codes = |i: usize| beside(&[layers[i].0.codes, layers[i].1.codes]);
        let scales = |i: usize| beside(&[layers[i].0.scales, layers[i].1.scales]);
        links::Keep {
            rank, cards, most: PUSHED, state: self.at(self.rank.index()).part(0, 256), mail0: mail(0), mail1: mail(1), mail2: (cards == 4).then(|| mail(2)), mail3: (cards == 4).then(|| mail(3)),
            rows: taps.rows, width: 5 * 6656 / cards, columns: 6656, factor: taps.scale, codes: taps.codes, scales: taps.scales, input: taps.taps,
            eps: norm.eps, weight: norm.weight, normed: norm.output,
            parts: draft_pieces(1024 / cards, cards), factors: std::array::from_fn(|i| if i % 2 == 0 { layers[i / 2].0.scale } else { layers[i / 2].1.scale }),
            codes0: codes(0), codes1: codes(1), codes2: codes(2), codes3: codes(3), codes4: codes(4),
            scales0: scales(0), scales1: scales(1), scales2: scales(2), scales3: scales(3), scales4: scales(4),
            kv: layers[0].0.output, slots: last.slots, path: last.path, places: last.places, angles: last.angles,
            norm0: layers[0].2.weight, norm1: layers[1].2.weight, norm2: layers[2].2.weight, norm3: layers[3].2.weight, norm4: layers[4].2.weight,
            keys: beside(&layers.iter().map(|(_, _, d)| d.keys).collect::<Vec<_>>()), values: beside(&layers.iter().map(|(_, _, d)| d.values).collect::<Vec<_>>()),
        }.into()
    }

    /// Keep the single-card plan in one place. Only the boundary after an
    /// output or down projection, and the word selection, change on a mesh.
    pub fn join(&self, steps: Vec<Step>, pieces: &Pieces) -> Vec<Step> {
        // Preserve the full model's partition of the keys. All round
        // doors carry these same fields, with the chat and window optional.
        macro_rules! attend {
            ($kind:ident, $d:ident, $soon:expr, $chats:expr, $tables:expr, $starts:expr, $whose:expr, $reach:expr, $positions:expr, $angles:expr) => {{
                let Soon { soon_width, soon_codes, soon_scales } = $soon;
                links::$kind {
                    rows: $d.rows, chats: $chats, tables: $tables, heads: $d.heads, slots: $d.slots, pages: $d.pages,
                    reach: $reach, eps: $d.eps, scale: $d.scale, starts: $starts, length: $d.length, whose: $whose,
                    positions: $positions, places: $d.places, table: $d.table, family: $d.family, angles: $angles,
                    gate: $d.gate, k: $d.k, v: $d.v, q: $d.q, keys: $d.keys, values: $d.values, sums: $d.sums, output: $d.output,
                    soon_width, soon_codes, soon_scales,
                }.into()
            }}
        }
        let (rank, cards, stride) = (self.rank.index() as i32, self.rank.count() as i32, self.stride);
        let (box0, box1) = (self.at(0), self.at(1));
        let (box2, box3) = ((cards == 4).then(|| self.at(2)), (cards == 4).then(|| self.at(3)));
        let mut residual = None;
        let mut prompt_rows = 0;
        let (state, most) = (self.at(self.rank.index()).part(0, 256), PUSHED);
        let (mail0, mail1) = (self.on(0, self.mail), self.on(1, self.mail));
        let (mail2, mail3) = ((cards == 4).then(|| self.on(2, self.mail)), (cards == 4).then(|| self.on(3, self.mail)));
        let filters = |i: usize| self.on(i, self.filters.expect("a drafter's filter"));
        let mut out = Vec::with_capacity(steps.len() + 1);
        let mut drafting = false;
        let mut steps = steps.into_iter().peekable();
        while let Some(step) = steps.next() {
            let step = match step {
                Step::Run(Launch::NormFirst(d)) => norm::First { words: d.words * cards, ..d }.into(),
                Step::Run(Launch::AttentionRoundAll(d)) => attend!(Attend, d, soon(steps.peek(), 1), 1, 1, None, None, 0, None, None),
                Step::Run(Launch::AttentionRoundEight(d)) => attend!(AttendEight, d, soon(steps.peek(), 1), 1, 1, None, None, 0, None, None),
                Step::Run(Launch::AttentionRoundWindow(d)) => attend!(Attend, d, soon(steps.peek(), 1), 1, 1, None, None, d.reach, Some(d.positions), Some(d.angles)),
                Step::Run(Launch::AttentionRoundsAll(d)) => attend!(Attend, d, Soon::default(), d.chats, d.tables, Some(d.starts), Some(d.whose), 0, None, None),
                Step::Run(Launch::AttentionRoundsEight(d)) => attend!(AttendEight, d, Soon::default(), d.chats, d.tables, Some(d.starts), Some(d.whose), 0, None, None),
                Step::Run(Launch::AttentionRoundsWindow(d)) => attend!(Attend, d, Soon::default(), d.chats, d.tables, Some(d.starts), Some(d.whose), d.reach, Some(d.positions), Some(d.angles)),
                Step::Run(Launch::NormSandwich(n)) => {
                    let norm::Sandwich { rows, width, post_eps, next_eps, next_gemma, hidden, past, post, next } = n;
                    match out.pop() {
                        Some(Step::Run(Launch::MultiplyPlain(d))) => {
                            assert_eq!((d.output, d.rows, d.columns), (hidden, rows, width));
                            if let Some(base) = residual.take() {
                                // A pass with one pick switches back to the round path
                                // for the last layer. Everyone needs this one residual.
                                assert_eq!(rows, 1);
                                out.push(self.spread(past, ((past.at - base) / (width as u64 * 2)) as i32, rows));
                            }
                            let alone = links::Sandwich {
                                rank, cards, most, state, mail0, mail1, mail2, mail3, rows, width: d.width, columns: width, factor: d.scale,
                                codes: d.codes, scales: d.scales, bases: d.bases, input: d.input, post_eps, next_eps, next_gemma, hidden, past, post, next,
                                what: 0, next_columns: 0, more_columns: 0, kv_columns: 0, parts: 0, next_scale: [0.; 4], next_codes: None, next_scales: None, next_bases: None,
                                q: None, gate: None, k: None, v: None, soon_width: 0, soon_codes: None, soon_scales: None,
                            };
                            // For few rows the next part's first matrix goes in the same program. A tap of the drafter that stands between reads what goes past,
                            // which stays as it is until the next sandwich.
                            let tap = steps.next_if(|step| rows <= JOINED && matches!(step, Step::Run(Launch::DraftTap(_))));
                            let next = steps.next_if(|step| rows <= JOINED && match step {
                                Step::Run(Launch::MultiplySilu(m)) => m.input == hidden,
                                Step::Run(Launch::MultiplySplit(m)) => m.input == hidden,
                                _ => false,
                            });
                            let Soon { soon_width, soon_codes, soon_scales } = soon(steps.peek(), 1);
                            out.push(match next {
                                Some(Step::Run(Launch::MultiplySilu(m))) => links::Sandwich {
                                    soon_width, soon_codes, soon_scales,
                                    what: 2, next_columns: 2 * m.columns, more_columns: m.columns, parts: Pieces::in_a_block(m.columns / 32),
                                    next_scale: [m.scale[0], m.scale[1], 0., 0.],
                                    next_codes: Some(m.codes), next_scales: Some(m.scales), next_bases: m.bases, q: Some(m.output), ..alone
                                }.into(),
                                Some(Step::Run(Launch::MultiplySplit(m))) => links::Sandwich {
                                    what: 1, next_columns: 2 * (m.columns + m.kv_columns), more_columns: m.columns, kv_columns: m.kv_columns,
                                    parts: Pieces::in_a_block((m.columns + m.kv_columns) / 16), next_scale: m.scale,
                                    next_codes: Some(m.codes), next_scales: Some(m.scales), next_bases: m.bases, q: Some(m.q), gate: Some(m.gate), k: Some(m.k), v: Some(m.v), ..alone
                                }.into(),
                                _ => alone.into(),
                            });
                            let Some(tap) = tap else { continue };
                            tap
                        }
                        Some(Step::Run(Launch::MultiplyTwelveRows(d))) => {
                            assert_eq!((d.output, d.rows, d.columns), (hidden, rows, width));
                            if let Some(base) = residual.take() {
                                assert_eq!(rows, 1);
                                out.push(self.spread(past, ((past.at - base) / (width as u64 * 2)) as i32, rows));
                            }
                            links::Twelve {
                                rank, cards, most, state, mail0, mail1, mail2, mail3, rows, width: d.width, columns: width,
                                factor: d.scale, parts: d.parts, eight: d.eight, codes: d.codes, input: d.input, post_eps, next_eps, next_gemma,
                                hidden, past, post, next,
                            }.into()
                        }
                        Some(Step::Run(product @ (Launch::MultiplyTallPlain(_) | Launch::MultiplyTwelvePlain(_)))) => {
                            prompt_rows = rows;
                            residual = Some(past.at);
                            let factor = match product {
                                Launch::MultiplyTallPlain(d) => {
                                    assert_eq!((d.output, d.rows, d.columns), (hidden, rows, width));
                                    out.push(links::Deal {
                                        rank, cards, stride, box0, box1, box2, box3, rows, width: d.width,
                                        codes: d.codes, scales: d.scales, input: d.input,
                                    }.into());
                                    d.scale
                                }
                                Launch::MultiplyTwelvePlain(d) => {
                                    assert_eq!((d.output, d.rows, d.columns), (hidden, rows, width));
                                    let expanded = d.expanded.part(0, multiply::TwelveDeal::expanded_bytes(d.width).unwrap());
                                    let sums = d.expanded.part(expanded.bytes, multiply::TwelveDeal::sums_bytes(rows).unwrap());
                                    out.push(multiply::TwelveDeal {
                                        rank, cards, stride, box0, box1, box2, box3, rows, width: d.width,
                                        parts: d.parts, eight: d.eight, scale: d.scale, codes: d.codes, input: d.input, expanded, sums,
                                    }.into());
                                    // Own multiplies by NVFP4's Undone. These FP32 partials are already scaled.
                                    1. / 128.
                                }
                                _ => unreachable!(),
                            };
                            let (peer0, peer1, peer2) = self.peers(hidden);
                            let own = links::Own {
                                rank, cards, stride, box0, box1, box2, box3, rows, factor, post_eps, next_eps, next_gemma,
                                past, post, next, hidden, peer0, peer1, peer2,
                                columns: 0, kv_columns: 0, scale: [0.; 4], codes: None, scales: None,
                                q: None, gate: None, k: None, v: None,
                            };
                            // Start with panels that only read this rank's rows. A tap
                            // between two layers still sees its original residual.
                            match steps.peek().copied() {
                                Some(Step::Run(Launch::MultiplyTallSilu(m))) if rows == 4096 && m.rows == rows && m.input == hidden => {
                                    steps.next();
                                    links::Own {
                                        columns: m.columns, scale: [m.scale[0], m.scale[1], 0., 0.],
                                        codes: Some(m.codes), scales: Some(m.scales), q: Some(m.output), ..own
                                    }.into()
                                }
                                Some(Step::Run(Launch::MultiplyTallSplit(m))) if rows == 4096 && m.rows == rows && m.input == hidden => {
                                    steps.next();
                                    links::Own {
                                        columns: m.columns, kv_columns: m.kv_columns, scale: m.scale,
                                        codes: Some(m.codes), scales: Some(m.scales), q: Some(m.q),
                                        gate: Some(m.gate), k: Some(m.k), v: Some(m.v), ..own
                                    }.into()
                                }
                                _ => own.into(),
                            }
                        }
                        _ => unreachable!("a sandwich follows O or down"),
                    }
                }
                // What stands behind a sandwich gives the same bits for any number of rows: so these have as many pieces as if they stood in its program.
                Step::Run(Launch::MultiplySilu(d)) => {
                    let parts = Pieces::in_a_block(d.columns / 32);
                    let (sums, met) = pieces.places(parts);
                    multiply::Silu { parts, sums, met, ..d }.into()
                }
                Step::Run(Launch::MultiplySplit(d)) => {
                    let parts = Pieces::in_a_block((d.columns + d.kv_columns) / 16);
                    let (sums, met) = pieces.places(parts);
                    multiply::Split { parts, sums, met, ..d }.into()
                }
                Step::Run(Launch::HeadCapped(d)) => {
                    let head::Capped { columns, words, scores, best, rows, .. } = d;
                    let local = self.local;
                    out.push(head::Capped { words: columns.min(words - rank * columns), best: local, ..d }.into());
                    if matches!(steps.peek(), Some(Step::Run(Launch::DrawTiles(_) | Launch::DrawPick(_) | Launch::DrawAdjust(_) | Launch::DrawMask(_)))) {
                        continue;
                    }
                    links::Best { rank, cards, stride, box0, box1, box2, box3, rows, columns, words, scores, local, best }.into()
                }
                Step::Run(Launch::DrawAdjust(d)) => draw::Adjust { first: rank * d.columns, ..d }.into(),
                Step::Run(Launch::DrawMask(d)) => draw::Mask { first: rank * d.columns, ..d }.into(),
                Step::Run(Launch::DrawTiles(d)) => draw::Tiles { first: rank * d.columns, ..d }.into(),
                Step::Run(Launch::DrawChoose(d)) => {
                    let (rows, columns, input, output) = (d.rows, d.columns, d.best, self.joined);
                    out.push(links::Tiles { rank, cards, stride, box0, box1, box2, box3, rows, columns, input, output }.into());
                    draw::Choose { parts: cards, best: output, ..d }.into()
                }
                Step::Run(Launch::DrawPick(d)) => {
                    let (rows, columns, input, output) = (d.rows, d.columns, d.scores, self.joined);
                    out.push(links::Scores { rank, cards, stride, box0, box1, box2, box3, rows, columns, input, output }.into());
                    draw::Pick { parts: cards, scores: output, ..d }.into()
                }
                Step::Run(Launch::DrawLogprobs(d)) => {
                    let (rows, columns, input, output) = (d.rows, d.columns, d.scores, self.joined);
                    if !matches!(out.last(), Some(Step::Run(Launch::DrawPick(_)))) {
                        out.push(links::Scores { rank, cards, stride, box0, box1, box2, box3, rows, columns, input, output }.into());
                    }
                    draw::Logprobs { parts: cards, scores: output, ..d }.into()
                }
                Step::Run(Launch::DraftShift(d)) => links::Shift {
                    rows: d.rows, layers: d.layers, slots: d.slots, source: d.source, to: d.to, pool: d.pool,
                }.into(),
                Step::Run(Launch::DraftTap(d)) if d.rows > FEW => links::Tap {
                    rank, cards, rows: d.rows, tap: d.tap, input: d.input, taps: d.taps,
                }.into(),
                Step::Run(Launch::DraftFeatures(d)) => {
                    drafting = true;
                    if prompt_rows > FEW {
                        let first = prompt_rows - d.rows;
                        out.push(links::Features {
                            rank, cards, rows: d.rows, first, scale: d.scale, taps: d.taps,
                            codes: d.codes, scales: d.scales, output: d.output,
                        }.into());
                        self.spread(d.output, first, d.rows)
                    } else {
                        // Its matrix lies whole on every card. For few rows each takes its share of the width, and the norm goes in the same program.
                        let Some(Step::Run(Launch::NormRms(n))) = steps.next() else { unreachable!("the taps are normed") };
                        assert_eq!((n.input, n.gemma), (d.output, false));
                        if d.rows <= DRAFTED {
                            self.keep(&d, &n, &mut steps)
                        } else {
                            links::Finish {
                                rank, cards, most, state, mail0, mail1, mail2, mail3, rows: d.rows, width: 5 * 6656 / cards, columns: 6656, shares: cards, factor: d.scale,
                                codes: d.codes, scales: d.scales, input: d.taps, output: n.output, eps: n.eps, weight: Some(n.weight),
                            }.into()
                        }
                    }
                }
                Step::Run(Launch::DraftProject(d)) if d.columns == 1664 => {
                    let Some(Step::Run(Launch::DraftFilter(f))) = steps.next() else { unreachable!("the filter's matrix stands before its first side") };
                    assert_eq!((f.input, f.delta, f.side), (d.input, d.output, 0));
                    let alone = links::Inlet {
                        rank, cards, most, state, mail0: filters(0), mail1: filters(1), mail2: (cards == 4).then(|| filters(2)), mail3: (cards == 4).then(|| filters(3)),
                        chats: f.chats, block: f.block, columns: d.columns, scale: f.scale, input: d.input, weight: d.weight, base: f.base, delta: d.output, output: f.output,
                        what: 0, next_columns: 0, more_columns: 0, kv_columns: 0, parts: 0, next_scale: [0.; 4], next_codes: None, next_scales: None, next_bases: None,
                        q: None, gate: None, k: None, v: None, soon_width: 0, soon_codes: None, soon_scales: None,
                    };
                    // For one chat the matrices that get the first side go in the same program: Q, K and V, or gate and up.
                    let mut next = || {
                        let Some(Step::Run(Launch::MultiplyPlain(m))) = steps.next() else { unreachable!("a matrix follows the filter's first side") };
                        assert_eq!((m.input, m.rows), (f.output, d.rows));
                        m
                    };
                    if d.rows > DRAFTED {
                        alone.into()
                    } else {
                        let (first, second) = (next(), next());
                        let (columns, parts) = (first.columns / cards, draft_pieces(first.columns / cards, cards));
                        if second.columns == first.columns {
                            let Some(Step::Run(Launch::DraftProduct(end))) = steps.next() else { unreachable!("the product follows gate and up") };
                            assert_eq!((end.gate, end.up), (first.output, second.output));
                            let Soon { soon_width, soon_codes, soon_scales } = soon(steps.peek(), cards);
                            links::Inlet {
                                soon_width, soon_codes, soon_scales,
                                what: 3, next_columns: 2 * columns, more_columns: columns, parts, next_scale: [first.scale, second.scale, 0., 0.],
                                next_codes: Some(beside(&[first.codes, second.codes])), next_scales: Some(beside(&[first.scales, second.scales])),
                                next_bases: bases_beside(&[first.bases, second.bases]), q: Some(end.output), ..alone
                            }.into()
                        } else {
                            let third = next();
                            let kv = second.columns / cards;
                            links::Inlet {
                                what: 1, next_columns: columns + 2 * kv, more_columns: columns, kv_columns: kv, parts, next_scale: [first.scale, 0., second.scale, third.scale],
                                next_codes: Some(beside(&[first.codes, second.codes, third.codes])), next_scales: Some(beside(&[first.scales, second.scales, third.scales])),
                                next_bases: bases_beside(&[first.bases, second.bases, third.bases]), q: Some(first.output), k: Some(second.output), v: Some(third.output), ..alone
                            }.into()
                        }
                    }
                }
                Step::Run(Launch::MultiplyPlain(d)) if drafting && d.columns == 6656 => {
                    let Some(Step::Run(Launch::DraftFilter(f))) = steps.next() else { unreachable!("the filter's second side follows O or down") };
                    let Some(Step::Run(Launch::DraftJoin(end))) = steps.next() else { unreachable!("the residual follows the filter") };
                    assert_eq!((f.input, f.side, end.input), (d.output, 1, f.output));
                    // What down gets is held by 1 / 256, and what the filter gets of it counts 1 / 256: so of the MLP's part no scale is left.
                    links::Outlet {
                        rank, cards, most, state, mail0, mail1, mail2, mail3, chats: f.chats, block: f.block, width: d.width / cards, columns: d.columns, factor: d.scale,
                        codes: d.codes, scales: d.scales, bases: d.bases, input: d.input, delta: f.delta, base: f.base, past: end.past, weight: end.weight, hidden: end.hidden,
                    }.into()
                }
                Step::Run(Launch::MultiplyPlain(d)) if drafting => {
                    let columns = d.columns / cards;
                    let parts = draft_pieces(columns, cards);
                    let (sums, met) = pieces.places(parts);
                    multiply::Plain { columns, parts, sums, met, ..d }.into()
                }
                Step::Run(Launch::MultiplyTallPlain(d)) if drafting => multiply::TallPlain { columns: d.columns / cards, ..d }.into(),
                Step::Run(Launch::MultiplyTwelveRows(d)) if drafting => multiply::TwelveRows { columns: d.columns / cards, ..d }.into(),
                Step::Run(Launch::DraftRemember(d)) => links::Remember {
                    cards, rows: d.rows, slots: d.slots, path: d.path, places: d.places, angles: d.angles, weight: d.weight,
                    k: d.k, v: d.v, keys: d.keys, values: d.values,
                }.into(),
                Step::Run(Launch::DraftTurn(turn)) => {
                    let Some(Step::Run(Launch::DraftLook(d))) = steps.next() else { unreachable!("draft attention follows rotation") };
                    let Some(Step::Run(Launch::DraftCollect(end))) = steps.next() else { unreachable!("draft attention is collected") };
                    assert_eq!((turn.q, turn.k, d.sums), (d.q, d.k, end.sums));
                    let Soon { soon_width, soon_codes, soon_scales } = soon(steps.peek(), cards);
                    links::Look {
                        soon_width, soon_codes, soon_scales,
                        cards, chats: d.chats, block: d.block, slots: d.slots, pages: d.pages, tables: d.tables, requests: d.requests,
                        extra: d.extra, angles: turn.angles, table: d.table, keys: d.keys, values: d.values, q_norm: turn.q_norm, k_norm: turn.k_norm,
                        q: d.q, k: d.k, v: d.v, sums: d.sums, output: end.output,
                    }.into()
                }
                Step::Run(Launch::DraftProduct(d)) => draft::Product { columns: d.columns / cards, restore: None, ..d }.into(),
                Step::Run(Launch::DraftLists(lists)) => {
                    let Some(Step::Run(Launch::DraftRank(d))) = steps.next() else { unreachable!("draft lists are merged") };
                    assert_eq!((lists.logits, lists.partial), (d.logits, d.partial));
                    links::Rank {
                        rank, cards, stride, box0, box1, box2, box3, rows: d.steps,
                        logits: d.logits, partial: d.partial, ids: d.ids, scores: d.scores,
                    }.into()
                }
                Step::Run(Launch::DraftEdges(d)) => {
                    let Some(Step::Run(Launch::DraftPropose(end))) = steps.next() else { unreachable!("draft selection follows edges") };
                    assert_eq!((d.anchor, d.ids, d.edges), (end.anchor, end.ids, end.edges));
                    let (chats, steps, ids, anchor) = (d.chats, d.steps, d.ids, d.anchor);
                    let mut offset = 0;
                    let mut lookup = |rows, word, shard| {
                        let bytes = links::Table::output_bytes(rows, 256).expect("draft codebook rows");
                        let output = self.joined.part(offset, bytes);
                        offset += bytes;
                        out.push(links::Table {
                            rank, cards, stride, box0, box1, box2, box3, rows, width: 256, entries: 202240 / cards,
                            words: 202048, word, shard, output,
                        }.into());
                        output
                    };
                    let roots = lookup(chats, anchor, d.before);
                    let before = lookup(chats * steps * 16, ids, d.before);
                    let after = lookup(chats * steps * 16, ids, d.after);
                    links::Propose {
                        chats, steps, tree: end.tree, sharp: end.sharp, luck: end.luck, tail: end.tail, miss: end.miss, warm: end.warm, deeper: end.deeper,
                        picks: end.picks, requests: end.requests, extra: end.extra, dice: end.dice,
                        anchor, ids, scores: d.scores, projected: d.projected,
                        roots, before, after, edges: d.edges, answer: end.answer,
                    }.into()
                }
                _ => step,
            };
            out.push(step);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Muse;
    use desk::{Ask, Desk, Draw, Question};
    use model::{Family, Letter, Part, Wishes};
    use pack::Pack;
    use units::{Pos, Rows, Time, Word};

    #[test]
    #[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
    fn prompt_boundaries_and_all_startup_shapes() {
        for cards in [1, 2, 4] {
            let packs: Vec<_> = (0..cards)
                .map(|rank| Pack::open(format!("{}/tp{cards}/rank{rank}.hpk", env!("PACKS"))).unwrap())
                .collect();
            let heads = packs.iter().map(Pack::head).collect::<Vec<_>>();
            let family = Muse::read(&heads).unwrap();
            if cards > 1 {
                let sizes = read(&heads).unwrap();
                let mesh = |pass| {
                    let mut lay = Lay::default();
                    let local = lay.take(256);
                    let need = Need { longest: Pos(8192), chats: 8, pass };
                    Mesh::lay(&mut lay, &sizes, heads[0].rank, need, false, local, 0).unwrap()
                };
                // A full pass grows only the boxes. No second set of local partials.
                for rows in [4096, 4097, 8192] {
                    let full = mesh(rows);
                    let packed = (rows as usize).div_ceil(128 * cards) * 128;
                    assert_eq!(full.stride as usize, packed * 6656 * 4);
                    assert_eq!(full.joined.bytes, mesh(8).joined.bytes);
                }
            }
            let offered = family.fit(32 << 30, &Wishes::default()).unwrap();
            assert_eq!(offered.batching.read.last().unwrap().rows, Rows(if cards >= 4 { 8192 } else { 4096 }));
            assert!(family.fit(32 << 30, &Wishes { pass: Some(Rows(8193)), ..Wishes::default() }).is_err());
            for pass in [8, 4096, 8192] {
                let wishes = Wishes { chats: Some(8), longest: Some(Pos(16384)), pass: Some(Rows(pass)), ..Wishes::default() };
                let mut fit = family.fit(32 << 30, &wishes).unwrap();
                for part in &fit.parts {
                    for shape in part.recorded().into_iter().chain(part.others()) {
                        part.plan().audit(&part.steps(&shape)).unwrap_or_else(|e| panic!("{cards} cards, pass {pass}, {shape:?}: {e}"));
                    }
                }
                let mut bytes = vec![0; fit.parts[0].plan().letter as usize];
                let sizes = [1, 8, 9, 64, 65, 80, 81, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 2047, 2048, 4095, 4096, 4097, 6145, 8191, 8192];
                let single = sizes.into_iter().filter(|&n| n <= pass).map(|n| (n, 0));
                for (one, two) in single.chain((pass == 8192).then_some((4096, 4096))) {
                    let n = one + two;
                    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
                    for prompt in [0..one, one..n].into_iter().filter(|p| !p.is_empty()) {
                        let question = Question {
                            prompt: prompt.map(Word).collect(), most: Rows(1), draw: Draw::Greedy, ends: [].into(), more: None,
                        };
                        desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
                    }
                    let order = desk.next(Time(0)).unwrap();
                    let mut first = None;
                    for part in &mut fit.parts {
                        let mut letter = Letter::new(&mut bytes);
                        let shape = part.letter(&order, &mut letter);
                        assert_eq!(shape.rows(), n as i32);
                        let fields = letter.parts().to_vec();
                        let steps = part.steps(&shape);
                        part.plan().audit(&steps).unwrap_or_else(|e| panic!("{cards} cards, {n} rows: {e}"));
                        if two > 0 {
                            // The first chat keeps its last window. The second keeps all its rows.
                            let kept = steps.iter().find_map(|step| match step {
                                Step::Run(Launch::MultiplyTallTaps(d)) => Some(d.rows),
                                Step::Run(Launch::LinksFeatures(d)) => Some(d.rows),
                                _ => None,
                            });
                            assert_eq!(kept, Some(2048 + 4096));
                        }
                        let count = |name| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();
                        let large = cards > 1 && n > 80;
                        // One pick switches to the round path in the last layer. Two picks keep both passes.
                        let layers = if two > 0 { 52 } else { 51 };
                        assert_eq!(count("links_deal"), if large { 2 * layers } else { 0 });
                        let plain_lt = if cards == 1 && n <= 4096 { usize::from(n >= 1024) + usize::from(n >= 2048) } else { 0 };
                        assert_eq!(count("multiply_lt_plain"), plain_lt * layers, "{cards} cards, {n} rows");
                        assert_eq!(count("multiply_lt_silu"), if cards == 1 && n == 4096 { layers } else { 0 });
                        assert_eq!(count("multiply_lt_split"), if cards == 1 && n == 4096 { 52 } else { 0 });
                        assert_eq!(count("links_own"), count("links_deal"));
                        // Few rows: only the first layer's Q, gate, K and V stand alone, every other matrix goes in the program before it.
                        if cards > 1 && n <= JOINED as u32 {
                            assert_eq!((count("multiply_split"), count("multiply_silu"), count("links_sandwich")), (1, 0, 104));
                        }
                        if large && n == 4096 {
                            assert_eq!(count("multiply_tall_silu"), 0);
                            assert!(count("multiply_tall_split") < 10);
                        }
                        let payload: Vec<_> = fields.into_iter().map(|(s, i)| (s, bytes[i..i + s.bytes as usize].to_vec())).collect();
                        let here = (shape, payload);
                        if let Some(prev) = &first {
                            assert!(prev == &here, "rank letters differ for {n} rows");
                        } else {
                            first = Some(here);
                        }
                    }
                }
            }
        }
    }
}
