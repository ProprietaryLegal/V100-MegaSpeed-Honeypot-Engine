// SPDX-License-Identifier: Apache-2.0
//! A card keeps the same residual rows through the whole prompt piece.
//! Only the hidden rows are needed everywhere for the following product.
use doors::{On, attention, experts, links, state};
use model::{Launch, Spot, Step};

/// A chat's state step. Four cards take 256 rows and more through the tensor cores, 32 at a time; two cards walk row by row.
pub(crate) fn advance(d: state::DeltaPart) -> Step {
    macro_rules! wide {
        ($door:ident) => {
            Step::from(state::$door {
                rank: d.rank,
                cards: d.cards,
                rows: d.rows,
                keep: d.keep,
                projected: d.projected,
                conv: d.conv,
                decay: d.decay,
                bias: d.bias,
                norm: d.norm,
                past: d.past,
                before: d.before,
                history: d.history,
                matrices: d.matrices,
                output: d.output,
                scratch: d.scratch,
            })
        };
    }
    match (d.cards, d.rows) {
        (4, 256..) => wide!(QwenBlockDelta),
        (2, 1024..) => wide!(QwenLongDelta),
        (2, 512..) => wide!(QwenTurnDelta),
        _ => d.into(),
    }
}

/// From so many rows of one chat on, four cards hand on what their heads made of a row, and the row's card multiplies it: half the bytes on the links, and one share to add instead of
/// four. With fewer rows a card's own are too few for all its processors.
const OWN: i32 = 2048;

/// Where what the heads made of this card's rows comes together, and what the projection makes of it. Both lie where the experts' four shares lie later in the layer.
#[derive(Clone, Copy)]
struct Own {
    inner: Spot,
    share: Spot,
}

impl Own {
    fn new(shares: Spot, rows: i32) -> Self {
        let inner = shares.part(0, links::QwenOwnHeads::inner_bytes(quarter(rows)).expect("rows of a card"));
        Self { inner, share: shares.part(inner.bytes, links::QwenOwnHeads::share_bytes(quarter(rows)).expect("rows of a card")) }
    }

    /// The doors that leave a row's numbers on the row's card, instead of in a table of this one.
    fn advance(self, d: state::QwenBlockDelta) -> Step {
        let inner = |i| on(d.rank, i, self.inner);
        state::QwenBlockInner {
            rank: d.rank,
            cards: d.cards,
            rows: d.rows,
            stripe: quarter(d.rows),
            keep: d.keep,
            projected: d.projected,
            conv: d.conv,
            decay: d.decay,
            bias: d.bias,
            norm: d.norm,
            past: d.past,
            before: d.before,
            history: d.history,
            matrices: d.matrices,
            inner0: inner(0),
            inner1: inner(1),
            inner2: inner(2),
            inner3: inner(3),
            scratch: d.scratch,
        }
        .into()
    }

    fn read(self, d: attention::QwenLongIndex) -> Step {
        let inner = |i| on(d.rank, i, self.inner);
        let four = "four cards";
        attention::QwenLongInner {
            rank: d.rank,
            cards: d.cards,
            state: d.state,
            mail0: d.mail0,
            mail1: d.mail1,
            mail2: d.mail2.expect(four),
            mail3: d.mail3.expect(four),
            rows: d.rows,
            stripe: d.stripe,
            keep: d.keep,
            pages: d.pages,
            slots: d.slots,
            first: d.first,
            places: d.places,
            table: d.table,
            projected: d.projected,
            qnorm: d.qnorm,
            knorm: d.knorm,
            iqnorm: d.iqnorm,
            iknorm: d.iknorm,
            angles: d.angles,
            past: d.past,
            history: d.history,
            keys: d.keys,
            values: d.values,
            index: d.index,
            scores: d.scores,
            chosen: d.chosen,
            peer0: d.peer0,
            peer1: d.peer1.expect(four),
            peer2: d.peer2.expect(four),
            sums: d.sums,
            inner0: inner(0),
            inner1: inner(1),
            inner2: inner(2),
            inner3: inner(3),
        }
        .into()
    }

    fn multiply(self, d: links::QwenOut) -> Step {
        let stripe = quarter(d.rows);
        let owned = stripe.min(d.rows - stripe * d.rank);
        links::QwenOwnHeads {
            rank: d.rank,
            cards: d.cards,
            rows: d.rows,
            stripe,
            owned,
            state: d.state,
            mail0: header(d.mail0),
            mail1: header(d.mail1),
            mail2: header(d.mail2.expect("four cards")),
            mail3: header(d.mail3.expect("four cards")),
            inner: self.inner,
            matrix: d.matrix,
            share: self.share.part(0, links::QwenOwnHeads::share_bytes(owned).expect("rows of a card")),
        }
        .into()
    }
}

/// `shares`: where a card gets what four cards add to its rows.
pub(super) fn join(steps: Vec<Step>, shares: Option<Spot>) -> Vec<Step> {
    let start = steps
        .iter()
        .position(|s| matches!(s, Step::Run(Launch::StateQwenLexical(_))))
        .expect("Qwen lexical update");
    let mail = steps
        .iter()
        .find_map(|step| match step {
            Step::Run(Launch::LinksQwenOut(d)) => Some(*d),
            _ => None,
        })
        .expect("first sharded Qwen projection");
    // Two cards keep the stamped first layer. They can split the
    // projection of one chat when both own the same number of rows.
    let striped = mail.rows % mail.cards == 0
        && matches!(steps[start],
        Step::Run(Launch::StateQwenLexical(d)) if d.rows == mail.rows);
    let mut plan = Vec::with_capacity(steps.len() + steps.len() / 4);
    let mut chats = Vec::new();
    // The first layer's doors work on the streams in FP32. The first read behind the n-gram step is the last that needs them so.
    let (mut lexical, mut exact) = (false, true);
    // Where a row's eight experts have left what they add to it.
    let mut parts = None;
    // The heads of a pass of several chats begin in the middle of a card's rows; they stay with the table. So does the last step of a piece that nobody reads on: no meeting stands behind
    // it, so it may not write to other cards.
    let one_chat = steps.iter().all(|s| !matches!(s, Step::Run(Launch::StateDeltaPart(_))) && !matches!(s, Step::Run(Launch::StateQwenBlockDelta(d)) if d.rows != mail.rows));
    let own = shares.filter(|_| one_chat && mail.rows >= OWN).map(|shares| Own::new(shares, mail.rows));
    let last_out = steps.iter().rposition(|s| matches!(s, Step::Run(Launch::LinksQwenOut(_)))).expect("a projection of the heads");
    // What the next mixer adds: the one share that is the whole, or four.
    let mut whole = None;
    for (i, step) in steps.into_iter().enumerate() {
        match step {
            Step::Run(Launch::AttentionIndexedPart(d)) if d.rows >= 512 => {
                let read = index(d, &mail);
                plan.push(match own {
                    Some(own) if i < last_out => own.read(read),
                    _ => read.into(),
                });
            }
            Step::Run(Launch::StateQwenBlockDelta(d)) if own.is_some() && i < last_out => plan.push(own.expect("asked above").advance(d)),
            Step::Run(Launch::StateExpand(d)) if shares.is_some() => {
                let first = mail.rank * quarter(d.rows);
                let rows = quarter(d.rows).min(d.rows - first);
                plan.push(state::Expand {
                    rows,
                    words: stripe(d.words, first, rows, 4),
                    table: d.table,
                    wide: stripe(d.wide, first, rows, 8192 * 4),
                }.into());
            }
            Step::Run(Launch::ExpertsSkinny(d)) if shares.is_some() => {
                let halves = d.partial.part(0, experts::QwenRows::parts_bytes(d.rows).expect("rows of a long pass"));
                parts = Some(halves);
                plan.push(
                    experts::QwenRows {
                        rows: d.rows,
                        hidden: d.hidden,
                        weights: d.weights,
                        perm: d.perm,
                        ids: d.ids,
                        offsets: d.offsets,
                        w13: d.w13,
                        s13: d.s13,
                        g13: d.g13,
                        w2: d.w2,
                        s2: d.s2,
                        g2: d.g2,
                        middle: d.middle,
                        parts: halves,
                    }
                    .into(),
                );
            }
            // Above 64 rows the router already chooses and groups separately.
            // Keep that exact choice and give the narrow gate more blocks.
            Step::Run(Launch::ExpertsQwenRoute(d)) if shares.is_some() && (65..512).contains(&d.rows) => {
                plan.push(experts::Route {
                    rows: d.rows,
                    hidden: d.hidden,
                    router: d.router,
                    weights: d.weights,
                    perm: d.perm,
                    ids: d.ids,
                    offsets: d.offsets,
                }.into());
                plan.push(experts::QwenShortGate {
                    rows: d.rows,
                    hidden: d.hidden,
                    gate: d.gate,
                    up: d.up,
                    bypass: d.bypass,
                    middle: d.middle,
                    gain: d.gain,
                }.into());
            }
            Step::Run(Launch::ExpertsQwenRoute(d)) if d.rows >= 1024 => {
                let peer = |i| beside(d.rank, i, d.scores);
                plan.push(
                    experts::QwenLongRoute {
                        rank: d.rank,
                        cards: d.cards,
                        rows: d.rows,
                        hidden: d.hidden,
                        router: d.router,
                        gate: d.gate,
                        up: d.up,
                        bypass: d.bypass,
                        middle: d.middle,
                        gain: d.gain,
                        weights: d.weights,
                        perm: d.perm,
                        ids: d.ids,
                        offsets: d.offsets,
                        scores: d.scores,
                        state: mail.state,
                        mail0: mail.mail0,
                        mail1: mail.mail1,
                        mail2: mail.mail2,
                        mail3: mail.mail3,
                        peer0: peer(0),
                        peer1: (d.cards == 4).then(|| peer(1)),
                        peer2: (d.cards == 4).then(|| peer(2)),
                    }
                    .into(),
                )
            }
            _ if shares.is_none() && i < start => plan.push(step),
            Step::Run(Launch::StateQwenLexical(d)) if shares.is_some() => chats.push(d),
            Step::Run(Launch::StateMix(d)) if shares.is_some() => {
                if !chats.is_empty() {
                    ngram(&mut plan, &chats, mail, d, shares.expect("four cards"));
                    chats.clear();
                    lexical = true;
                }
                local_read(&mut plan, mail, d);
            }
            Step::Run(Launch::StateQwenLexical(d)) if striped => {
                macro_rules! lexical {
                    ($door:ident) => {
                        Step::from(state::$door {
                            rank: d.rank,
                            cards: d.cards,
                            most: d.most,
                            columns: d.columns,
                            state: d.state,
                            mail0: d.mail0,
                            mail1: d.mail1,
                            mail2: d.mail2,
                            mail3: d.mail3,
                            rows: d.rows,
                            start: d.start,
                            gains: d.gains,
                            keep: d.keep,
                            scale: d.scale,
                            features: d.features,
                            key: d.key,
                            value: d.value,
                            nk: d.nk,
                            nq: d.nq,
                            nc: d.nc,
                            conv: d.conv,
                            past: d.past,
                            history: d.history,
                            wide: d.wide,
                            scratch: d.scratch,
                        })
                    };
                }
                plan.push(if d.rows < 1024 { lexical!(QwenTurnLexical) } else { lexical!(QwenLongLexical) });
            }
            Step::Run(Launch::StateMix(d)) if striped => {
                let width = (d.rows + mail.cards - 1) / mail.cards;
                let first = width * mail.rank;
                let rows = width.min(d.rows - first);
                plan.push(
                    state::Mix {
                        rows,
                        wide: stripe(d.wide, first, rows, 4 * 2048 * 4),
                        gains: stripe(d.gains, first, rows, 4 * 4),
                        hidden: stripe(d.hidden, first, rows, 2048 * 2),
                        ..d
                    }
                    .into(),
                );
                plan.push(gather(mail, d.hidden, true));
            }

            Step::Run(Launch::LinksQwenOut(d)) if own.is_some() => {
                let own = own.expect("asked above");
                plan.push(own.multiply(d));
                whole = Some(own.share);
            }
            // Four cards hand their shares to each row's own card as halves, two send them as FP32 into the mailbox.
            Step::Run(Launch::LinksQwenOut(d)) => plan.push(match shares {
                Some(shares) => {
                    let share = |i| on(d.rank, i, shares);
                    links::QwenShareHeads {
                        rank: d.rank,
                        cards: d.cards,
                        rows: d.rows,
                        stripe: quarter(d.rows),
                        state: d.state,
                        share0: share(0),
                        share1: share(1),
                        share2: share(2),
                        share3: share(3),
                        input: d.input,
                        matrix: d.matrix,
                    }
                    .into()
                }
                None => links::QwenLongOut {
                    rank: d.rank,
                    cards: d.cards,
                    most: d.most,
                    columns: d.columns,
                    state: d.state,
                    mail0: d.mail0,
                    mail1: d.mail1,
                    mail2: d.mail2,
                    mail3: d.mail3,
                    rows: d.rows,
                    input: d.input,
                    matrix: d.matrix,
                }
                .into(),
            }),
            Step::Run(Launch::ExpertsQwenSend(d)) => plan.push(match shares {
                Some(shares) => {
                    let share = |i| on(d.rank, i, shares);
                    links::QwenShareExperts {
                        rank: d.rank,
                        cards: d.cards,
                        rows: d.rows,
                        stripe: quarter(d.rows),
                        state: d.state,
                        share0: share(0),
                        share1: share(1),
                        share2: share(2),
                        share3: share(3),
                        parts: parts.take().expect("the experts of this layer"),
                        middle: d.middle,
                        gain: d.gain,
                        down: d.down,
                    }
                    .into()
                }
                None => links::QwenLongSend {
                    rank: d.rank,
                    cards: d.cards,
                    most: d.most,
                    columns: d.columns,
                    state: d.state,
                    mail0: d.mail0,
                    mail1: d.mail1,
                    mail2: d.mail2,
                    mail3: d.mail3,
                    rows: d.rows,
                    routed: d.routed,
                    middle: d.middle,
                    gain: d.gain,
                    down: d.down,
                }
                .into(),
            }),
            Step::Run(Launch::StateQwenMix(d)) => match shares {
                Some(shares) => {
                    let (given, share) = whole.take().map_or((4, shares), |share| (1, share));
                    plan.push(mix_of_four(d, given, share, exact));
                    exact &= !lexical;
                }
                None => mix_of_two(&mut plan, mail, d),
            },
            _ => plan.push(step),
        }
    }
    assert!(chats.is_empty(), "missing mixer after the n-gram step");
    plan
}

/// How many rows a card has when four share them; the last one may have fewer.
fn quarter(rows: i32) -> i32 {
    (rows + 3) / 4
}

/// The same place on card `i`: the pack and the work layout are identical on every rank.
fn on(rank: i32, i: i32, spot: Spot) -> Spot {
    Spot { on: if i == rank { On::Here } else { On::Peer(i as u8) }, ..spot }
}

/// The same place on the `i`th of the other cards.
fn beside(rank: i32, i: i32, spot: Spot) -> Spot {
    on(rank, i + i32::from(i >= rank), spot)
}

/// In the head of a mail the cards meet; its rows are not touched.
fn header(mail: Spot) -> Spot {
    mail.part(0, 768)
}

fn index(d: attention::IndexedPart, m: &links::QwenOut) -> attention::QwenLongIndex {
    // All ranks have the same four index queries, even though each keeps
    // its own attention heads. Only the chosen logical groups travel.
    let peer = |i| beside(m.rank, i, d.chosen);
    attention::QwenLongIndex {
        rank: m.rank,
        cards: d.cards,
        state: m.state,
        mail0: header(m.mail0),
        mail1: header(m.mail1),
        mail2: m.mail2.map(header),
        mail3: m.mail3.map(header),
        rows: d.rows,
        stripe: (d.rows + d.cards - 1) / d.cards,
        keep: d.keep,
        pages: d.pages,
        slots: d.slots,
        first: d.first,
        places: d.places,
        table: d.table,
        projected: d.projected,
        qnorm: d.qnorm,
        knorm: d.knorm,
        iqnorm: d.iqnorm,
        iknorm: d.iknorm,
        angles: d.angles,
        past: d.past,
        history: d.history,
        keys: d.keys,
        values: d.values,
        index: d.index,
        scores: d.scores,
        chosen: d.chosen,
        peer0: peer(0),
        peer1: (d.cards == 4).then(|| peer(1)),
        peer2: (d.cards == 4).then(|| peer(2)),
        sums: d.sums,
        output: d.output,
    }
}

fn stripe(s: Spot, first: i32, rows: i32, width: u64) -> Spot {
    s.part(first as u64 * width, rows as u64 * width)
}

/// The embedding and the result of the n-gram step have no incoming shares.
/// Keep the local mixer's result behind its work until the gather publishes it.
fn local_read(plan: &mut Vec<Step>, m: links::QwenOut, d: state::Mix) {
    let width = quarter(d.rows);
    let first = width * m.rank;
    let owned = width.min(d.rows - first);
    let work = state::Mix::scratch_bytes(owned).expect("positive stripe");
    let local = d.scratch.part(work, owned as u64 * 4096);
    plan.push(state::Mix {
        rows: owned,
        wide: stripe(d.wide, first, owned, 8192 * 4),
        gains: stripe(d.gains, first, owned, 4 * 4),
        hidden: local,
        scratch: d.scratch.part(0, work),
        ..d
    }.into());
    let peer = |i| beside(m.rank, i, stripe(d.hidden, first, owned, 4096));
    plan.push(state::QwenGather {
        rank: m.rank,
        rows: d.rows,
        stripe: width,
        owned,
        state: m.state,
        mail0: header(m.mail0),
        mail1: header(m.mail1),
        mail2: header(m.mail2.expect("four cards")),
        mail3: header(m.mail3.expect("four cards")),
        local,
        hidden: d.hidden,
        peer0: peer(0),
        peer1: peer(1),
        peer2: peer(2),
    }.into());
}

/// Project the local rows together. Only the convolution has chat boundaries.
fn ngram(plan: &mut Vec<Step>, chats: &[state::QwenLexical], m: links::QwenOut, d: state::Mix, shares: Spot) {
    let width = quarter(d.rows);
    let first = width * m.rank;
    let owned = width.min(d.rows - first);
    let wide = stripe(d.wide, first, owned, 8192 * 4);
    let scratch = d.scratch.part(0, state::QwenNgram::scratch_bytes(owned).expect("positive stripe"));
    let gated = d.scratch.part(scratch.bytes, state::QwenNgram::gated_bytes(owned).expect("positive stripe"));
    let lex = &chats[0];
    let features = if chats.len() == 1 {
        stripe(lex.features, first, owned, 2048)
    } else {
        // Each chat has a separate letter. Join just the parts on this card.
        let joined = d.scratch.part(scratch.bytes + gated.bytes, owned as u64 * 2048);
        for chat in chats {
            let begin = first.max(chat.start);
            let end = (first + owned).min(chat.start + chat.rows);
            if begin < end {
                plan.push(Step::Copy {
                    from: stripe(chat.features, begin - chat.start, end - begin, 2048),
                    to: stripe(joined, begin - first, end - begin, 2048),
                });
            }
        }
        joined
    };
    plan.push(state::QwenNgram {
        rank: m.rank,
        rows: d.rows,
        stripe: width,
        owned,
        state: m.state,
        mail0: header(m.mail0),
        mail1: header(m.mail1),
        mail2: header(m.mail2.expect("four cards")),
        mail3: header(m.mail3.expect("four cards")),
        share: shares,
        gains: stripe(d.gains, first, owned, 16),
        scale: lex.scale,
        features,
        key: lex.key,
        value: lex.value,
        nk: lex.nk,
        nq: lex.nq,
        nc: lex.nc,
        wide,
        gated,
        scratch,
    }.into());
    // Every rank saves every chat, even when all its rows lie on another card.
    for chat in chats {
        plan.push(state::QwenConvolve {
            rank: m.rank,
            rows: d.rows,
            stripe: width,
            owned,
            state: m.state,
            start: chat.start,
            count: chat.rows,
            keep: chat.keep,
            share0: on(m.rank, 0, shares),
            share1: on(m.rank, 1, shares),
            share2: on(m.rank, 2, shares),
            share3: on(m.rank, 3, shares),
            conv: chat.conv,
            past: chat.past,
            history: chat.history,
            wide,
            gated,
        }.into());
    }
}

/// The streams of this card's rows as halves. They lie where the next card has its rows, which this one never works on; half of that room is enough.
fn slim(wide: Spot, rank: i32, rows: i32) -> Spot {
    let width = quarter(rows);
    let owned = width.min(rows - width * rank);
    wide.part(((rank + 1) % 4) as u64 * width as u64 * 4 * 2048 * 4, owned as u64 * 4 * 2048 * 2)
}

/// A card adds the four shares, or the one that is the whole, to its own rows, mixes them and hands them to all cards. `exact`: the streams stand there in FP32.
fn mix_of_four(d: state::QwenMix, given: i32, share: Spot, exact: bool) -> Step {
    let width = quarter(d.rows);
    let first = width * d.rank;
    let owned = width.min(d.rows - first);
    let part = |s: Spot, bytes: u64| stripe(s, first, owned, bytes);
    let hidden = part(d.hidden, 2048 * 2);
    let four = "a mailbox of each of four cards";
    macro_rules! read {
        ($door:ident, $block:expr $(, $wide:ident: $at:expr)?) => {
            links::$door {
                rank: d.rank,
                cards: d.cards,
                given,
                rows: d.rows,
                stripe: width,
                owned,
                state: d.state,
                mail0: header(d.mail0),
                mail1: header(d.mail1),
                mail2: header(d.mail2.expect(four)),
                mail3: header(d.mail3.expect(four)),
                share,
                slim: slim(d.wide, d.rank, d.rows),
                norm: d.norm,
                down: d.down,
                up: d.up,
                block: $block,
                $($wide: $at,)?
                gains: part(d.gains, 4 * 4),
                scratch: d.scratch.part(0, links::QwenLongMix::scratch_bytes(owned).expect("positive stripe")),
                hidden,
                peer0: beside(d.rank, 0, hidden),
                peer1: beside(d.rank, 1, hidden),
                peer2: beside(d.rank, 2, hidden),
            }
            .into()
        };
    }
    if exact {
        let block = d.block.expect("only the last read leaves no gains");
        read!(QwenFirstMix, block, wide: part(d.wide, 4 * 2048 * 4))
    } else {
        read!(QwenLongMix, d.block)
    }
}

fn mix_of_two(plan: &mut Vec<Step>, mail: links::QwenOut, d: state::QwenMix) {
    let width = (d.rows + d.cards - 1) / d.cards;
    let first = width * d.rank;
    let rows = width.min(d.rows - first);
    let part = |s: Spot, width: u64| stripe(s, first, rows, width);
    // The stripe is at most half a pass. Its half result follows the
    // mixer's scratch in the same full-pass allocation.
    let work = state::AddMix::scratch_bytes(rows).expect("positive stripe");
    let result = d.scratch.part(work, rows as u64 * 4096);
    plan.push(
        links::QwenLongReduce {
            rank: d.rank,
            cards: d.cards,
            most: d.most,
            columns: d.columns,
            state: d.state,
            mail0: d.mail0,
            mail1: d.mail1,
            mail2: d.mail2,
            mail3: d.mail3,
            rows: d.rows,
            owned: rows,
            result,
        }
        .into(),
    );
    plan.push(
        state::AddMix {
            rows,
            result,
            norm: d.norm,
            down: d.down,
            up: d.up,
            block: d.block,
            scratch: d.scratch.part(0, work),
            wide: part(d.wide, 4 * 2048 * 4),
            gains: part(d.gains, 4 * 4),
            hidden: part(d.hidden, 2048 * 2),
        }
        .into(),
    );
    plan.push(gather(mail, d.hidden, false));
}

/// Every card's rows to all cards. `full`: what was read before came with all rows, not only the card's own.
fn gather(d: links::QwenOut, hidden: Spot, full: bool) -> Step {
    let peer = |i| beside(d.rank, i, hidden);
    macro_rules! share {
        ($door:ident) => {
            Step::from(links::$door {
                rank: d.rank,
                cards: d.cards,
                most: d.most,
                columns: d.columns,
                state: d.state,
                mail0: d.mail0,
                mail1: d.mail1,
                mail2: d.mail2,
                mail3: d.mail3,
                rows: d.rows,
                hidden,
                peer0: peer(0),
                peer1: (d.cards == 4).then(|| peer(1)),
                peer2: (d.cards == 4).then(|| peer(2)),
            })
        };
    }
    if full { share!(QwenLexicalGather) } else { share!(QwenLongGather) }
}

#[cfg(all(test, feature = "registered"))]
#[test]
fn owned_prompt_rows() {
    use crate::{Batch, End, Qwen4, Shape};
    use model::{Family, Launch, Part, Step, Wishes};
    use pack::Pack;
    use std::path::PathBuf;
    use units::Rows;

    let one = PathBuf::from(std::env::var_os("QWEN4_TEST_PACK").unwrap());
    let folder = one.parent().unwrap().join("tp4");
    let files: Vec<_> = (0..4)
        .map(|i| Pack::open(folder.join(format!("rank{i}.hpk"))).unwrap())
        .collect();
    let family = Qwen4::read(&files.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let fit = family
        .fit(
            16_928_210_944,
            &Wishes {
                pass: Some(Rows(4096)),
                chats: Some(2),
                ..Wishes::default()
            },
        )
        .unwrap();
    for (rank, part) in fit.parts.iter().enumerate() {
        // Two separate convolution histories, even when the total divides evenly.
        let end = End::Prompt {
            last: true,
            save: true,
        };
        let first = Shape::new(3072, end);
        let mut second = Shape::new(1024, end);
        second.slot = 1;
        let mixed = part.steps(&Batch(vec![first, second]));
        part.plan().audit(&mixed).unwrap();
        let count = |name: &str| {
            mixed
                .iter()
                .filter(|s| matches!(s, Step::Run(d) if d.name() == name))
                .count()
        };
        assert_eq!(count("state_qwen_lexical"), 0);
        assert_eq!(count("state_qwen_ngram"), 1);
        assert_eq!(count("state_qwen_convolve"), 2);
        assert_eq!(count("links_qwen_share_heads"), 40);
        assert_eq!(count("links_qwen_share_experts"), 40);
        assert_eq!(count("state_qwen_block_delta"), 60);
        assert_eq!(count("state_qwen_long_delta"), 0);
        assert_eq!(count("state_qwen_long_lexical"), 0);
        assert_eq!(count("experts_qwen_long_route"), 40);
        assert_eq!(count("links_qwen_long_reduce"), 0);
        assert_eq!((count("links_qwen_first_mix"), count("links_qwen_long_mix")), (2, 77));
        assert_eq!(count("attention_qwen_long_index"), 20);
        assert_eq!(count("experts_qwen_rows"), 40);
        assert_eq!(count("experts_skinny"), 0);

        // Put slot 1 first. The chat boundary cuts the first or the last
        // stripe, and the eight-row chat must save all eight snapshots.
        for (rows, cut) in [(17_usize, 8), (31, 23), (65, 8), (115, 50), (127, 119), (148, 33), (148, 115), (149, 64), (513, 125), (513, 505)] {
            let mut a = Shape::new(cut, End::Prompt { last: false, save: true });
            a.slot = 1;
            let b = Shape::new(rows - cut, end);
            let steps = part.steps(&Batch(vec![a, b]));
            part.plan().audit(&steps).unwrap();
            if rows < 512 && cut.min(rows - cut) < 64 {
                let old = steps.iter().filter(|s| matches!(s, Step::Run(Launch::StateQwenLexical(_))));
                assert_eq!(old.count(), 2);
                continue;
            }
            let at = steps.iter().position(|s| matches!(s, Step::Run(Launch::StateQwenNgram(_)))).unwrap();
            let Step::Run(Launch::StateQwenNgram(p)) = steps[at] else { unreachable!() };
            let width = rows.div_ceil(4);
            let first = rank * width;
            let last = (first + width).min(rows);
            assert_eq!(p.features.bytes, ((last - first) * 2048) as u64);
            let mut copies = Vec::new();
            for (j, (slot, start, stop)) in [(1, 0, cut), (0, cut, rows)].into_iter().enumerate() {
                let Step::Run(Launch::StateQwenConvolve(c)) = steps[at + j + 1] else { panic!("missing chat") };
                let tail = part.memory.lexical_tail.at(slot);
                assert_eq!((c.past, c.history), (tail.before, tail.after));
                assert_eq!((c.start, c.count), (start as i32, (stop - start) as i32));
                assert_eq!(c.keep, if stop - start == 8 { 8 } else { 1 });
                let lo = first.max(start);
                let hi = last.min(stop);
                if lo < hi {
                    let bytes = ((hi - lo) * 2048) as u64;
                    copies.push(Step::Copy {
                        from: part.memory.sheets[slot].features.part(((lo - start) * 2048) as u64, bytes),
                        to: p.features.part(((lo - first) * 2048) as u64, bytes),
                    });
                }
            }
            assert_eq!(&steps[at - copies.len()..at], copies);
        }
        for n in [
            16, 17, 31, 32, 33, 63, 64, 65, 115, 128, 255, 256, 384, 511, 512, 513, 611, 900, 986, 987, 1000, 1023, 1024, 1025, 2048, 4095, 4096,
        ] {
            for last in [false, true] {
                let steps = part.steps(&Batch(vec![Shape::new(
                    n,
                    End::Prompt { last, save: true },
                )]));
                part.plan().audit(&steps).unwrap();
                let count = |name: &str| {
                    steps
                        .iter()
                        .filter(|s| matches!(s, Step::Run(d) if d.name() == name))
                        .count()
                };
                // One expert send feeds the n-gram step instead of a mixer.
                // A non-final piece ends after the last attention cache write.
                let pairs = if n < 64 {
                    0
                } else if last {
                    40
                } else {
                    39
                };
                let own = n >= OWN as usize;
                assert_eq!((count("links_qwen_share_heads"), count("links_qwen_own_heads")), if own { (0, pairs) } else { (pairs, 0) });
                assert_eq!(count("links_qwen_share_experts"), pairs);
                for two_cards in ["out", "send", "reduce", "gather"] {
                    assert_eq!(count(&format!("links_qwen_long_{two_cards}")), 0);
                }
                let striped = usize::from(n >= 64);
                assert_eq!(count("state_qwen_turn_lexical"), 0);
                assert_eq!(count("state_qwen_ngram"), striped);
                assert_eq!(count("state_qwen_convolve"), striped);
                assert_eq!(count("state_qwen_gather"), 2 * striped);
                assert_eq!(count("links_qwen_lexical_gather"), 0);
                let layers = if last { 40 } else { 39 };
                assert_eq!(count("links_qwen_out"), if n < 64 { layers } else { 0 });
                assert_eq!(count("experts_qwen_send"), count("links_qwen_out"));
                assert_eq!(count("state_qwen_lexical"), usize::from(n < 64));
                let shared = if n >= 512 { 10 } else { 0 };
                // Behind the last reading of a piece that goes on stands no meeting: it stays on its card.
                let inner = if own { shared - usize::from(!last) } else { 0 };
                assert_eq!((count("attention_qwen_long_index"), count("attention_qwen_long_inner")), (shared - inner, inner));
                assert_eq!(count("attention_indexed_part"), 10 - shared);
                assert_eq!(
                    count("experts_qwen_rows"),
                    if n >= 64 { layers } else { 0 }
                );
                let gates = if (65..512).contains(&n) { layers } else { 0 };
                assert_eq!(count("experts_qwen_short_gate"), gates);
                assert_eq!(count("experts_route"), gates);
                assert_eq!(count("experts_skinny"), if n < 64 { layers } else { 0 });
                assert_eq!((count("links_qwen_first_mix"), count("links_qwen_long_mix")), (2 * striped, 2 * pairs - 3 * striped));
                assert_eq!(count("state_qwen_long_delta"), 0);
                assert_eq!((count("state_qwen_block_delta"), count("state_qwen_block_inner")), match n {
                    ..256 => (0, 0),
                    256..2048 => (30, 0),
                    _ => (0, 30),
                });
                assert_eq!(count("state_qwen_turn_delta"), 0);
                assert_eq!(count("state_delta_part"), if n < 256 { 30 } else { 0 });
                assert_eq!(
                    count("experts_qwen_long_route"),
                    if n >= 1024 {
                        if last { 40 } else { 39 }
                    } else {
                        0
                    }
                );
                assert_eq!(count("state_qwen_long_lexical"), 0);
                let first = n.div_ceil(4) * rank;
                let owned = n.div_ceil(4).min(n - first);
                let mut local = 0;
                let work = &part.memory.work;
                let (mut mixed_rows, mut mixes) = (None, 0);
                let shares = part.memory.mesh.as_ref().unwrap().shares.unwrap();
                let card = |i: usize| if i == rank { On::Here } else { On::Peer(i as u8) };
                // A card's rows of 4,096 numbers, and behind them its rows of what they make; both where the experts leave four shares.
                let stripe = n.div_ceil(4) as u64;
                let (table, product) = (shares.part(0, stripe * 8192), shares.part(stripe * 8192, stripe * 4096));
                let mut adds = (4, shares);
                for step in steps {
                    let (rows, hidden, wide, gains) = match step {
                        Step::Run(Launch::LinksQwenShareHeads(links::QwenShareHeads { rows, stripe, share0, share1, share2, share3, .. })
                        | Launch::LinksQwenShareExperts(links::QwenShareExperts { rows, stripe, share0, share1, share2, share3, .. })) => {
                            assert_eq!((rows as usize, stripe as usize), (n, n.div_ceil(4)));
                            for (i, share) in [share0, share1, share2, share3].into_iter().enumerate() {
                                assert_eq!(share, Spot { on: card(i), ..shares });
                            }
                            adds = (4, shares);
                            continue;
                        }
                        Step::Run(Launch::StateQwenBlockInner(state::QwenBlockInner { rows, inner0, inner1, inner2, inner3, .. })
                        | Launch::AttentionQwenLongInner(attention::QwenLongInner { rows, inner0, inner1, inner2, inner3, .. })) => {
                            assert_eq!(rows as usize, n);
                            assert_eq!([inner0, inner1, inner2, inner3], [0, 1, 2, 3].map(|i| Spot { on: card(i), ..table }));
                            continue;
                        }
                        Step::Run(Launch::LinksQwenOwnHeads(d)) => {
                            assert_eq!((d.rows as usize, d.owned as usize, d.inner, d.share), (n, owned, table, product.part(0, owned as u64 * 4096)));
                            adds = (1, product);
                            continue;
                        }
                        Step::Run(Launch::LinksQwenFirstMix(links::QwenFirstMix { rows, given, stripe, share, hidden, peer0, peer1, peer2, owned, slim, gains, .. })
                        | Launch::LinksQwenLongMix(links::QwenLongMix { rows, given, stripe, share, hidden, peer0, peer1, peer2, owned, slim, gains, .. })) => {
                            assert_eq!((rows as usize, stripe as usize, (given, share)), (n, n.div_ceil(4), adds));
                            // The finished rows go to the same place on the three other cards.
                            let others: Vec<_> = (0..4).filter(|&i| i != rank).map(|i| Spot { on: card(i), ..hidden }).collect();
                            assert_eq!([peer0, peer1, peer2], others[..]);
                            // The streams: in FP32 for the first layer's reads and the one behind them, as halves
                            // from the first on, where the next card has its rows.
                            let here = work.wide.part(first as u64 * 32768, owned as u64 * 32768);
                            match step {
                                Step::Run(Launch::LinksQwenFirstMix(d)) => assert_eq!((mixes < 2, d.wide), (true, here)),
                                _ => assert!(mixes >= 2),
                            }
                            let next = (rank + 1) % 4 * n.div_ceil(4);
                            assert_eq!(slim, work.wide.part(next as u64 * 32768, owned as u64 * 16384));
                            assert!(slim.end() <= here.at || here.end() <= slim.at);
                            mixes += 1;
                            (owned, hidden, here, gains)
                        }
                        Step::Run(Launch::StateMix(d)) if n >= 64 => {
                            assert_eq!(d.rows as usize, owned);
                            assert_eq!(d.hidden.at, d.scratch.end());
                            assert_eq!(d.wide.at, work.wide.at + first as u64 * 32768);
                            assert_eq!(d.gains.at, work.gains.at + first as u64 * 16);
                            assert!(mixed_rows.replace(d.hidden).is_none());
                            local += 1;
                            continue;
                        }
                        Step::Run(Launch::StateQwenGather(d)) => {
                            assert_eq!(mixed_rows.take(), Some(d.local));
                            assert_eq!(d.hidden, work.hidden);
                            let piece = work.hidden.part(first as u64 * 4096, owned as u64 * 4096);
                            let peers: Vec<_> = (0..4).filter(|&i| i != rank).map(|i| Spot { on: card(i), ..piece }).collect();
                            assert_eq!([d.peer0, d.peer1, d.peer2], peers[..]);
                            continue;
                        }
                        Step::Run(Launch::StateQwenNgram(d)) => {
                            assert_eq!(d.owned as usize, owned);
                            assert_eq!(d.share, shares);
                            assert_eq!(d.wide.at, work.wide.at + first as u64 * 32768);
                            assert_eq!(d.gains.at, work.gains.at + first as u64 * 16);
                            assert_eq!(d.features.at, part.memory.sheets[0].features.at + first as u64 * 2048);
                            continue;
                        }
                        Step::Run(Launch::StateAddMix(d)) if d.rows != n as i32 => {
                            (d.rows, d.hidden, d.wide, d.gains)
                        }
                        _ => continue,
                    };
                    assert_eq!(rows as usize, owned);
                    assert_eq!(hidden.at, work.hidden.at + first as u64 * 4096);
                    assert_eq!(wide.at, work.wide.at + first as u64 * 32768);
                    assert_eq!(gains.at, work.gains.at + first as u64 * 16);
                    local += 1;
                }
                assert!(mixed_rows.is_none());
                assert_eq!(local, 2 * pairs + striped);
            }
        }
    }
}
