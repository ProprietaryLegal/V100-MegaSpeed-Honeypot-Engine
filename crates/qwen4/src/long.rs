// SPDX-License-Identifier: Apache-2.0
//! A card keeps the same residual rows through the whole prompt piece.
//! Only the hidden rows are needed everywhere for the following product.
use doors::{On, attention, experts, links, state};
use model::{Launch, Spot, Step};

// The public long doors begin at 1024. Shorter turns have their own
// checked size range and use the same kernels and peer layout.
macro_rules! prompt_door {
    ($kind:ident, $rows:expr, $turn:ident, $long:ident, { $($fields:tt)* }) => {
        if $rows < 1024 {
            Step::from($kind::$turn { $($fields)* })
        } else {
            Step::from($kind::$long { $($fields)* })
        }
    };
}

pub(super) fn join(steps: Vec<Step>) -> Vec<Step> {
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
    for (i, step) in steps.into_iter().enumerate() {
        match step {
            Step::Run(Launch::AttentionIndexedPart(d)) if d.rows >= 512 => {
                plan.push(index(d, &mail));
            }
            Step::Run(Launch::ExpertsSkinny(d)) if d.width == 128 => plan.push(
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
                    partial: d.partial,
                    routed: d.routed,
                }
                .into(),
            ),
            Step::Run(Launch::StateDeltaPart(d)) if d.rows >= 512 => {
                macro_rules! advance {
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
                plan.push(match (d.rows, d.cards) {
                    (..1024, _) => advance!(QwenTurnDelta),
                    (_, 4) => advance!(QwenBlockDelta),
                    _ => advance!(QwenLongDelta),
                });
            }
            Step::Run(Launch::ExpertsQwenRoute(d)) if d.rows >= 1024 => {
                let peer = |i: i32| Spot {
                    on: On::Peer((i + i32::from(i >= d.rank)) as u8),
                    ..d.scores
                };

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
                plan.push(
                    prompt_door!(state, d.rows, QwenTurnLexical, QwenLongLexical, {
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
                    }),
                );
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
                gather(&mut plan, mail, d.hidden, Received::Full);
            }

            Step::Run(Launch::LinksQwenOut(d)) => {
                plan.push(prompt_door!(links, d.rows, QwenTurnOut, QwenLongOut, {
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
                }))
            }
            Step::Run(Launch::ExpertsQwenSend(d)) => {
                plan.push(prompt_door!(links, d.rows, QwenTurnSend, QwenLongSend, {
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
                }))
            }
            Step::Run(Launch::StateQwenMix(d)) => mix(&mut plan, mail, d),
            _ => plan.push(step),
        }
    }
    plan
}

fn index(d: attention::IndexedPart, m: &links::QwenOut) -> Step {
    // All ranks have the same four index queries, even though each keeps
    // its own attention heads. Only the chosen logical groups travel.
    let peer = |i: i32| Spot {
        on: On::Peer((i + i32::from(i >= m.rank)) as u8),
        ..d.chosen
    };
    let header = |s: Spot| s.part(0, 768);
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

fn mix(plan: &mut Vec<Step>, mail: links::QwenOut, d: state::QwenMix) {
    let width = (d.rows + d.cards - 1) / d.cards;
    let first = width * d.rank;
    let rows = width.min(d.rows - first);
    let part = |s: Spot, width: u64| stripe(s, first, rows, width);
    // The four-card tile reads the sum while updating all four streams.
    // A pair keeps its separate receiver and wider local matrix.
    if d.cards == 4 {
        let work = links::QwenLongMix::scratch_bytes(rows).expect("positive stripe");
        plan.push(
            links::QwenLongMix {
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
    } else {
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
    }
    gather(plan, mail, d.hidden, Received::Stripe);
}

enum Received {
    Full,
    Stripe,
}

fn gather(plan: &mut Vec<Step>, d: links::QwenOut, hidden: Spot, received: Received) {
    // The pack and the work layout are identical on every rank.
    let peer = |i: i32| Spot {
        on: On::Peer((i + i32::from(i >= d.rank)) as u8),
        ..hidden
    };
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
    plan.push(match received {
        Received::Full => share!(QwenLexicalGather),
        Received::Stripe if d.rows < 1024 => share!(QwenTurnGather),
        Received::Stripe => share!(QwenLongGather),
    });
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
        let count = |name| {
            mixed
                .iter()
                .filter(|s| matches!(s, Step::Run(d) if d.name() == name))
                .count()
        };
        assert_eq!(count("state_qwen_lexical"), 2);
        assert_eq!(count("links_qwen_long_gather"), 78);
        assert_eq!(count("state_qwen_block_delta"), 60);
        assert_eq!(count("state_qwen_long_delta"), 0);
        assert_eq!(count("state_qwen_long_lexical"), 0);
        assert_eq!(count("experts_qwen_long_route"), 40);
        assert_eq!(count("links_qwen_long_reduce"), 0);
        assert_eq!(count("links_qwen_long_mix"), 78);
        assert_eq!(count("attention_qwen_long_index"), 20);
        assert_eq!(count("experts_qwen_rows"), 40);
        for n in [
            65, 256, 511, 512, 513, 611, 900, 986, 987, 1000, 1023, 1024, 1025, 2048, 4095, 4096,
        ] {
            for last in [false, true] {
                let steps = part.steps(&Batch(vec![Shape::new(
                    n,
                    End::Prompt { last, save: true },
                )]));
                part.plan().audit(&steps).unwrap();
                let count = |name| {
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
                let turn = if n < 1024 { pairs } else { 0 };
                assert_eq!(count("links_qwen_long_out"), pairs - turn);
                assert_eq!(count("links_qwen_turn_out"), turn);
                assert_eq!(count("links_qwen_turn_send"), turn);
                let turn_stripes = usize::from((512..1024).contains(&n));
                assert_eq!(count("state_qwen_turn_lexical"), turn_stripes);
                assert_eq!(count("links_qwen_turn_gather"), 2 * turn);
                assert_eq!(count("links_qwen_lexical_gather"), usize::from(n >= 512));
                assert_eq!(count("state_qwen_lexical"), usize::from(n < 512));
                let shared = if n >= 512 { 10 } else { 0 };
                assert_eq!(count("attention_qwen_long_index"), shared);
                assert_eq!(count("attention_indexed_part"), 10 - shared);
                let layers = if last { 40 } else { 39 };
                assert_eq!(
                    count("experts_qwen_rows"),
                    if n >= 512 { layers } else { 0 }
                );
                assert_eq!(count("experts_skinny"), if n < 512 { layers } else { 0 });
                assert_eq!(count("links_qwen_long_mix"), 2 * pairs);
                assert_eq!(count("links_qwen_long_reduce"), 0);
                assert_eq!(count("links_qwen_long_send"), pairs - turn);
                assert_eq!(count("state_qwen_long_delta"), 0);
                assert_eq!(
                    count("state_qwen_block_delta"),
                    if n >= 1024 { 30 } else { 0 }
                );
                assert_eq!(
                    count("state_qwen_turn_delta"),
                    if (512..1024).contains(&n) { 30 } else { 0 }
                );
                assert_eq!(count("state_delta_part"), if n < 512 { 30 } else { 0 });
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
                assert_eq!(count("links_qwen_long_gather"), 2 * (pairs - turn));
                let first = n.div_ceil(4) * rank;
                let owned = n.div_ceil(4).min(n - first);
                let mut local = 0;
                for step in steps {
                    let (rows, hidden, wide, gains) = match step {
                        Step::Run(Launch::LinksQwenLongMix(d)) => {
                            assert_eq!(d.rows as usize, n);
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
