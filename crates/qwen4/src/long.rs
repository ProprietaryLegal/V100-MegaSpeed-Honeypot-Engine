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

/// `shares`: where a card gets what four cards add to its rows.
pub(super) fn join(steps: Vec<Step>, shares: Option<Spot>) -> Vec<Step> {
    // The first expert sends complete contributions for the lexical convolution.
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
    // A single chat can feed the local mixer directly. Each chat in
    // a mixed pass needs its own tail before the common gather.
    let striped = (mail.cards == 4 || mail.rows % mail.cards == 0)
        && matches!(steps[start],
        Step::Run(Launch::StateQwenLexical(d)) if d.rows == mail.rows);
    let mut plan = Vec::with_capacity(steps.len() + steps.len() / 4);
    // Where a row's eight experts have left what they add to it.
    let mut parts = None;
    for (i, step) in steps.into_iter().enumerate() {
        match step {
            Step::Run(Launch::AttentionIndexedPart(d)) if d.rows >= 512 => {
                plan.push(index(d, &mail));
            }
            // The first layer's experts are added up for the lexical step on every card.
            Step::Run(Launch::ExpertsSkinny(d)) if shares.is_some() && i > start => {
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
            _ if i < start => plan.push(step),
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
                        parts: parts.expect("the experts of this layer"),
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
                Some(shares) => plan.push(mix_of_four(d, shares)),
                None => mix_of_two(&mut plan, mail, d),
            },
            _ => plan.push(step),
        }
    }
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

fn index(d: attention::IndexedPart, m: &links::QwenOut) -> Step {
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
    .into()
}

fn stripe(s: Spot, first: i32, rows: i32, width: u64) -> Spot {
    s.part(first as u64 * width, rows as u64 * width)
}

/// A card adds the four shares to its own rows, mixes them and hands them to all cards.
fn mix_of_four(d: state::QwenMix, shares: Spot) -> Step {
    let width = quarter(d.rows);
    let first = width * d.rank;
    let owned = width.min(d.rows - first);
    let part = |s: Spot, bytes: u64| stripe(s, first, owned, bytes);
    let hidden = part(d.hidden, 2048 * 2);
    let four = "a mailbox of each of four cards";
    links::QwenLongMix {
        rank: d.rank,
        cards: d.cards,
        rows: d.rows,
        stripe: width,
        owned,
        state: d.state,
        mail0: header(d.mail0),
        mail1: header(d.mail1),
        mail2: header(d.mail2.expect(four)),
        mail3: header(d.mail3.expect(four)),
        share: shares,
        wide: part(d.wide, 4 * 2048 * 4),
        norm: d.norm,
        down: d.down,
        up: d.up,
        block: d.block,
        gains: part(d.gains, 4 * 4),
        scratch: d.scratch.part(0, links::QwenLongMix::scratch_bytes(owned).expect("positive stripe")),
        hidden,
        peer0: beside(d.rank, 0, hidden),
        peer1: beside(d.rank, 1, hidden),
        peer2: beside(d.rank, 2, hidden),
    }
    .into()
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
        assert_eq!(count("state_qwen_lexical"), 2);
        assert_eq!(count("links_qwen_share_heads"), 39);
        assert_eq!(count("links_qwen_share_experts"), 39);
        assert_eq!(count("state_qwen_block_delta"), 60);
        assert_eq!(count("state_qwen_long_delta"), 0);
        assert_eq!(count("state_qwen_long_lexical"), 0);
        assert_eq!(count("experts_qwen_long_route"), 40);
        assert_eq!(count("links_qwen_long_reduce"), 0);
        assert_eq!(count("links_qwen_long_mix"), 78);
        assert_eq!(count("attention_qwen_long_index"), 20);
        // The first layer's experts are added up at once, for the lexical step.
        assert_eq!(count("experts_qwen_rows"), 39);
        assert_eq!(count("experts_skinny"), 1);
        for n in [
            65, 256, 511, 512, 513, 611, 900, 986, 987, 1000, 1023, 1024, 1025, 2048, 4095, 4096,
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
                // The lexical convolution sees the first whole layer. A
                // non-final piece ends after the last attention cache write.
                let pairs = if n < 512 {
                    0
                } else if last {
                    39
                } else {
                    38
                };
                assert_eq!(count("links_qwen_share_heads"), pairs);
                assert_eq!(count("links_qwen_share_experts"), pairs);
                for two_cards in ["out", "send", "reduce", "gather"] {
                    assert_eq!(count(&format!("links_qwen_long_{two_cards}")), 0);
                }
                let turn_stripes = usize::from((512..1024).contains(&n));
                assert_eq!(count("state_qwen_turn_lexical"), turn_stripes);
                assert_eq!(count("links_qwen_lexical_gather"), usize::from(n >= 512));
                assert_eq!(count("state_qwen_lexical"), usize::from(n < 512));
                let shared = if n >= 512 { 10 } else { 0 };
                assert_eq!(count("attention_qwen_long_index"), shared);
                assert_eq!(count("attention_indexed_part"), 10 - shared);
                let layers = if last { 40 } else { 39 };
                assert_eq!(
                    count("experts_qwen_rows"),
                    if n >= 512 { layers - 1 } else { 0 }
                );
                assert_eq!(count("experts_skinny"), if n < 512 { layers } else { 1 });
                assert_eq!(count("links_qwen_long_mix"), 2 * pairs);
                assert_eq!(count("state_qwen_long_delta"), 0);
                assert_eq!(
                    count("state_qwen_block_delta"),
                    if n >= 256 { 30 } else { 0 }
                );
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
                let stripes = usize::from(n >= 1024);
                assert_eq!(count("state_qwen_long_lexical"), stripes);
                let first = n.div_ceil(4) * rank;
                let owned = n.div_ceil(4).min(n - first);
                let mut local = 0;
                let shares = part.memory.mesh.as_ref().unwrap().shares.unwrap();
                let card = |i: usize| if i == rank { On::Here } else { On::Peer(i as u8) };
                for step in steps {
                    let (rows, hidden, wide, gains) = match step {
                        Step::Run(Launch::LinksQwenShareHeads(links::QwenShareHeads { rows, stripe, share0, share1, share2, share3, .. })
                        | Launch::LinksQwenShareExperts(links::QwenShareExperts { rows, stripe, share0, share1, share2, share3, .. })) => {
                            assert_eq!((rows as usize, stripe as usize), (n, n.div_ceil(4)));
                            for (i, share) in [share0, share1, share2, share3].into_iter().enumerate() {
                                assert_eq!(share, Spot { on: card(i), ..shares });
                            }
                            continue;
                        }
                        Step::Run(Launch::LinksQwenLongMix(d)) => {
                            assert_eq!((d.rows as usize, d.stripe as usize, d.share), (n, n.div_ceil(4), shares));
                            // The finished rows go to the same place on the three other cards.
                            let others: Vec<_> = (0..4).filter(|&i| i != rank).map(|i| Spot { on: card(i), ..d.hidden }).collect();
                            assert_eq!([d.peer0, d.peer1, d.peer2], others[..]);
                            (d.owned, d.hidden, d.wide, d.gains)
                        }
                        Step::Run(Launch::StateMix(d)) if d.rows != n as i32 => {
                            (d.rows, d.hidden, d.wide, d.gains)
                        }
                        Step::Run(Launch::StateAddMix(d)) if d.rows != n as i32 => {
                            (d.rows, d.hidden, d.wide, d.gains)
                        }
                        _ => continue,
                    };
                    let work = &part.memory.work;
                    assert_eq!(rows as usize, owned);
                    assert_eq!(hidden.at, work.hidden.at + first as u64 * 4096);
                    assert_eq!(wide.at, work.wide.at + first as u64 * 32768);
                    assert_eq!(gains.at, work.gains.at + first as u64 * 16);
                    local += 1;
                }
                assert_eq!(local, 2 * pairs + stripes + turn_stripes);
            }
        }
    }
}
