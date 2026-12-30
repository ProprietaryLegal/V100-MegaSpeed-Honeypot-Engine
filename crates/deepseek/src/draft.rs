// SPDX-License-Identifier: Apache-2.0
use crate::family::{Fast, Few, Guesses, Live, Memory};
use crate::round::{Arrays, Pass, bytes, panels};
use crate::share::{Job, Run};
use crate::sight::PICTURE;
use doors::{Spot, draft, state};
use model::Step;
use units::Word;

impl Pass<'_> {
    pub(crate) fn finish(&self, out: &mut Vec<Step>) {
        self.finish_on(out, self.m.fast.as_ref().map(|f| f.score));
    }
    pub(crate) fn finish_on(&self, out: &mut Vec<Step>, score: Option<[Spot; 4]>) {
        let Self { m, r, v } = *self;
        if r.job == Job::Short || (score.is_some() && r.job == Job::Read && r.after >= 256) {
            return;
        }
        let draw = matches!(r.job, Job::Last { .. } | Job::Write);
        let board = score.map(|boxes| vocabulary(m, boxes));
        let planes = board.is_some();
        let weight = |name: &str| weight(m, planes, name);
        if draw {
            let rows = if r.job == Job::Write { r.rows } else { 1 };
            let first = (r.rows - rows) as u64;
            let target = draft::Verify {
                rows,
                meta: m.meta,
                wide: v.wide.from(first * 4 * 5120 * 4),
                pre: v.pre.from(first * 16),
                words: m.ids.from(first * 4),
                norm: weight("norm"),
                head: weight("head"),
                logits: m.temp,
                report: m.plan.answer,
                next: m.next,
                noise: m.noise,
            };
            if planes {
                spark_logits(out, Draw::Target(target), m.dice, m.hidden, board);
            } else {
                out.push(target.into());
            }
        }
        if planes {
            self.spark_context(out, draw);
        } else {
            let [a, b, c] = v.taps;
            let matrix = m.span("context");
            for i in 40..43 {
                let projection = m.span(&format!("{i}.window"));
                out.push(
                    draft::Context {
                        rows: r.rows,
                        span: bytes(matrix),
                        meta: m.meta,
                        next: draw.then_some(m.next),
                        matrix,
                        bytes_kv: bytes(projection),
                        projection,
                        a,
                        b,
                        c,
                        temp: m.temp,
                        ring: m.slots[r.slot].rings[&i],
                    }
                    .into(),
                );
            }
        }
        if !draw {
            return;
        }
        let v = &m.write;
        let fast = m.fast.as_ref().and_then(|f| Some((f, f.guesses.as_ref()?)));
        out.push(
            state::Seed {
                rows: 5,
                ids: m.noise,
                table: m.span("embed"),
                wide: v.wide,
                pre: v.pre,
                mix: fast.map(|_| m.mix),
            }
            .into(),
        );
        let pass = Pass { m, r, v };
        if let Some((f, g)) = fast {
            pass.guesses(f, g, m.next, out);
        } else {
            for i in 40..43 {
                pass.layer(i, out);
            }
        }
        let chain = chain(m, v, planes, m.noise);
        if planes {
            spark_logits(out, Draw::Chain(chain, m.next), m.dice, m.hidden, board);
        } else {
            out.push(chain.into());
        }
    }
}

fn weight(m: &Memory, planes: bool, name: &str) -> Spot {
    if planes { m.span(&format!("six.{name}")) } else { m.span(name) }
}

fn vocabulary(m: &Memory, boxes: [Spot; 4]) -> Vocabulary {
    let rank = m.rank.index() % 4;
    let Few { panel, miss } = m.fast.as_ref().and_then(|f| f.few).expect("board P has its head in five bits");
    Vocabulary { boxes, rank: rank as i32, status: m.boxes[rank].part(0, 4), panel, miss }
}

/// The five guesses behind a word, one after the other, from the last streams of their rows. `words`: that word first.
fn chain(m: &Memory, v: &Live, planes: bool, words: Spot) -> draft::Markov {
    let matrix = weight(m, planes, "markov");
    draft::Markov {
        wide: v.wide,
        pre: v.pre,
        noise: words,
        head: weight(m, planes, "head"),
        span: bytes(matrix),
        matrix,
        logits: m.temp,
        report: m.plan.answer,
        confidence: m.confidence,
    }
}

/// Where an answer to `desk::Order::Guess` has the certainties of its five words.
pub(crate) const SURE: u64 = 3 * 4;

/// Board P's part of `desk::Order::Guess`: five places more behind the five that it guessed last and nobody has checked yet. The keys of those still lie in the
/// rings, where the target's will come. MEASURED, one chat writing code behind 1,000 words: 394 words a second, 370 without. When the five words themselves went
/// through these layers first, the word behind them was right a little more often (61 of 100 for 58), but the time that took left 387.
pub(crate) fn onward(m: &Memory, slot: usize, out: &mut Vec<Step>) {
    let (f, five) = m.fast.as_ref().zip(m.onward).expect("only board P of a pack with planes guesses on");
    let g = f.guesses.as_ref().expect("board P has the drafter");
    let v = &m.write;
    let r = Run { slot, rows: 5, after: 0, layers: 40..43, begin: true, finish: true, job: Job::Write, bank: 0, seen: false, alone: false };
    out.push(state::Seed { rows: 5, ids: five.words, table: m.span("embed"), wide: v.wide, pre: v.pre, mix: Some(m.mix) }.into());
    Pass { m, r: &r, v }.guesses(f, g, five.meta, out);
    spark_logits(out, Draw::Chain(chain(m, v, true, five.words), five.meta), m.dice, m.hidden, Some(vocabulary(m, f.score)));
    out.push(Step::Copy { to: m.plan.answer.part(SURE, 20), from: m.confidence });
}

// Dense8 uses one unsigned exponent per 32 by 32 tile. Unlike the raw
// checkpoint spans, codes are already in lane order, scales immediately follow.
const H: u64 = 5120;
const V: u64 = 129280;
const CONTEXT: u64 = 3 * 512 * 3 * H * 2;
const NORM: u64 = 4 * H;
const RING: u64 = 256 * 512 * 2;

fn stamp(
    out: &mut Vec<Step>,
    rows: i32,
    meta: Spot,
    following: Option<Spot>,
    temp: Spot,
) -> draft::SparkStamp {
    let n = rows as u64;
    let d = draft::SparkStamp {
        rows,
        meta,
        following,
        kept: temp.part(0, 4),
        clear: temp.part(256, 4162 * 4),
        positions: temp.part(17152, n * 8),
        angles: temp.part(50176, n * 256),
    };
    out.push(d.into());
    d
}

fn dense(w: &mut Spot, n: u64, k: u64) -> (Spot, Spot) {
    let len = n * k;
    let p = (w.part(0, len), w.part(len, len / 1024));
    *w = w.from(len + len / 1024);
    p
}

/// Rows with their streams collapsed, as the last norm takes them.
fn flat(temp: Spot) -> Spot {
    temp.part(512, 6 * H * 4)
}

impl Pass<'_> {
    /// The drafter's three layers for five rows that stand where `meta` says, from what the seed left to the collapsed rows.
    fn guesses(&self, f: &Fast, g: &Guesses, meta: Spot, out: &mut Vec<Step>) {
        let Self { m, v, .. } = *self;
        let settle = |part: Option<Spot>, next: Option<String>| {
            let [box0, box1, box2, box3] = g.mail;
            let rank = m.rank.index() % 4;
            Step::from(draft::SparkSettle {
                rank: rank as i32,
                status: m.boxes[rank].part(0, 256),
                box0,
                box1,
                box2,
                box3,
                part,
                routes: part.is_none().then_some(f.routes),
                wide: v.wide,
                mix: m.mix,
                pre: v.pre,
                hidden: next.is_some().then_some(m.hidden),
                flat: next.is_none().then(|| flat(m.temp)),
                sums: next.is_some().then_some(g.sums),
                next: next.map(|name| m.span(&name)),
                told: g.told,
            })
        };
        out.push(settle(Some(f.nothing), Some("40.attn".into())));
        let routes = 15 * 1152 * 2;
        let (perm, ids, off, probs) = (f.perm, f.experts, f.starts, f.weights);
        // The five guesses stand at the same places in all three layers, and nothing before the last exchange writes over them.
        let places = stamp(out, 5, meta, None, m.temp);
        for i in 40..43 {
            let w = |name: &str| m.span(&format!("{i}.{name}"));
            let mut attention = self.spark_attend(i, places);
            self.late(5, g.sums, w("attn"), std::slice::from_mut(&mut attention));
            out.push(attention);
            out.push(settle(Some(m.result), Some(format!("{i}.ffn"))));
            let mut arrays = Arrays(w("six.open"));
            let (codes, scales) = (576 * H, 576 * H / 1024);
            out.push(
                draft::SparkOpen {
                    gate: arrays.take(codes),
                    gate_scale: arrays.take(scales),
                    up: arrays.take(codes),
                    up_scale: arrays.take(scales),
                    input: m.hidden,
                    router: arrays.take(128 * H * 4),
                    bias: arrays.take(128 * 4),
                    both: f.middle.from(routes),
                    logits: g.logits,
                    probs,
                    perm,
                    ids,
                    off,
                    count: g.count,
                    late: 5,
                    sums: Some(g.sums),
                    half: Some(w("ffn")),
                    pre: Some(v.pre),
                    mix: Some(m.mix),
                }
                .into(),
            );
            let (shared, shared_scale) = (arrays.take(codes), arrays.take(scales));
            arrays.end();
            let (codes, scales) = panels(w("up"), 128, 1152 * 2560);
            out.push(draft::SparkUp { input: m.hidden, codes, scales, perm, ids, off, output: f.middle }.into());
            let (codes, scales) = panels(w("down"), 128, 5120 * 288);
            out.push(draft::SparkDown { both: f.middle, probs, perm, ids, off, codes, scales, shared, shared_scale, output: f.routes }.into());
            out.push(settle(None, (i < 42).then(|| format!("{}.attn", i + 1))));
        }
    }

    fn spark_attend(&self, i: usize, places: draft::SparkStamp) -> Step {
        let Self { m, r, .. } = *self;
        let mut w = m.span(&format!("{i}.six.latent"));
        let (qa, qa_scale) = dense(&mut w, 1280, H);
        let (kv, kv_scale) = dense(&mut w, 512, H);
        let (qb, qb_scale) = dense(&mut w, 8192, 1280);
        let (oa0, oa0_scale) = dense(&mut w, 1024, 4096);
        let (oa1, oa1_scale) = dense(&mut w, 1024, 4096);
        let (ob, ob_scale) = dense(&mut w, H, 2048);
        assert_eq!(w.bytes, 1280 * 4 + 512 * 4 + 256);
        let draft::SparkStamp { positions, angles, clear, .. } = places;
        let work = m.temp.from(65536);
        draft::SparkAttend {
            block: 256,
            pages: 1,
            qa,
            qa_scale,
            kv,
            kv_scale,
            qb,
            qb_scale,
            oa0,
            oa0_scale,
            oa1,
            oa1_scale,
            ob,
            ob_scale,
            input: m.hidden,
            qnorm: w.part(0, 5120),
            knorm: w.part(5120, 2048),
            sink: w.part(7168, 64),
            positions,
            slots: positions,
            angles,
            cache: m.slots[r.slot].rings[&i],
            table: clear.part(0, 16384),
            arrived: clear.part(16384, 4),
            low: m.low,
            raw: m.window,
            query: m.q,
            keys: work.part(0, 5120),
            seen: work.part(5120, 81920),
            mid: work.part(87040, 20480),
            turn: work.part(107520, 1280),
            scores: work.part(108800, 204800),
            output: m.result,
            late: 0,
            sums: None,
            half: None,
            pre: None,
            mix: None,
        }
        .into()
    }

    fn spark_context(&self, out: &mut Vec<Step>, draw: bool) {
        let Self { m, r, v } = *self;
        let rows = r.rows;
        let s = stamp(out, rows, m.meta, draw.then_some(m.next), m.temp);
        let [tap0, tap1, tap2] = v.taps;
        let matrix = m.span("six.context");
        assert_eq!(matrix.bytes, CONTEXT + 3 * 512 * 4);
        let rings = &m.slots[r.slot].rings;
        let ring = Spot {
            bytes: 3 * RING,
            ..rings[&40]
        };
        for i in 0..3 {
            assert_eq!(ring.part(i * RING, RING), rings[&(40 + i as usize)]);
        }
        out.push(
            draft::SparkContext {
                rows,
                tap0,
                tap1,
                tap2,
                kept: s.kept,
                positions: s.positions,
                matrix: matrix.part(0, CONTEXT),
                norm: matrix.from(CONTEXT),
                angles: s.angles,
                ring,
                sums: m.temp.from(1114112),
                arrived: s.clear.part(0, 22 * 3 * 4),
            }
            .into(),
        );
    }
}

/// One of four cards' quarter of the vocabulary: the first fault of a round here, the mails, the head in five bits and how far that can miss.
#[derive(Clone, Copy)]
struct Vocabulary {
    rank: i32,
    status: Spot,
    boxes: [Spot; 4],
    panel: Spot,
    miss: Spot,
}
impl Vocabulary {
    /// Where a word stands in this card's quarter, if it is there.
    fn own(&self, word: Word) -> Option<i32> {
        let quarter = (V / 4) as i32;
        let at = word.0 as i32 - self.rank * quarter;
        (0..quarter).contains(&at).then_some(at)
    }
}
enum Draw {
    Target(draft::Verify),
    Chain(draft::Markov, Spot),
}

/// Project a target prefix with the input-major half vocabulary.
pub fn spark_verify(out: &mut Vec<Step>, d: draft::Verify, dice: Spot, normalized: Spot) {
    spark_logits(out, Draw::Target(d), dice, normalized, None);
}

fn spark_logits(out: &mut Vec<Step>, draw: Draw, dice: Spot, normalized: Spot, board: Option<Vocabulary>) {
    let columns = if board.is_some() { V / 4 } else { V };
    let (rows, meta, anchor, norm, head, temp) = match draw {
        Draw::Target(d) => (d.rows, d.meta, None, d.norm, d.head, d.logits),
        Draw::Chain(d, m) => (5, m, Some(d.noise), d.matrix, d.head, d.logits),
    };
    // The guesses' last exchange has left them there.
    let streams = if let Draw::Target(d) = draw { Some((d.wide, d.pre)) } else { None };
    let guess = anchor.is_some();
    let control = temp.part(0, 64);
    let positions = temp.part(256, 48);
    let hidden = flat(temp);
    let trust = temp.part(123392, 40);
    let scratch = temp.part(123648, 3072);
    let tokens = temp.part(126720, 48);
    let kept = temp.part(126976, 4);
    let logits = temp.from(127232);
    let confidence = || norm.from(norm.bytes - (H + 256) * 4);
    out.push(
        draft::SparkFlat {
            trust,
            rows,
            wide: streams.map(|s| s.0),
            pre: streams.map(|s| s.1),
            meta,
            dice,
            anchor,
            hidden: streams.map(|_| hidden),
            positions,
            control,
        }
        .into(),
    );
    out.push(
        draft::SparkHead {
            rows,
            input: hidden,
            norm: norm.part(0, NORM),
            projection: guess.then(|| confidence().part(0, NORM)),
            output: board.is_none().then_some(normalized),
            woven: board.map(|_| normalized),
            trust: guess.then_some(trust),
        }
        .into(),
    );
    out.push(match board {
        // The rows of pictures have a word of their own in the vocabulary, and no text has it.
        Some(b) => draft::SparkScan { rows, barred: b.own(PICTURE).unwrap_or(-1), input: normalized, panel: b.panel, output: logits }.into(),
        None => draft::SparkLogits { rows, columns: columns as i32, input: normalized, matrix: head, output: logits }.into(),
    });
    let key = control.part(8, 8);
    let temperature = control.part(16, 4);
    let arrived = control.part(44, 4);
    if let Draw::Target(d) = draw {
        if let Some(board) = board {
            let [mail0, mail1, mail2, mail3] = board.boxes.map(|b| b.part(0, 1280 + 1040));
            out.push(
                draft::SparkSift {
                    status: board.status,
                    rank: board.rank,
                    rows,
                    mail0,
                    mail1,
                    mail2,
                    mail3,
                    input: normalized,
                    rough: logits,
                    words: head,
                    miss: board.miss,
                    temperature,
                    key,
                    positions,
                    drafts: d.words,
                    counts: control.part(44, 20),
                    room: logits.from(6 * (V / 4) * 2),
                    tokens,
                    kept,
                }
                .into(),
            );
        } else {
            out.push(
                draft::SparkVerify {
                    rows,
                    dead: -1,
                    logits,
                    temperature,
                    key,
                    positions,
                    drafts: d.words,
                    scratch,
                    arrived,
                    tokens,
                    kept,
                }
                .into(),
            );
        }
        out.push(
            draft::SparkConfirm {
                rows,
                meta,
                kept,
                tokens,
                report: d.report,
                following: d.next,
                noise: d.noise,
            }
            .into(),
        );
        return;
    }
    let Draw::Chain(d, _) = draw else {
        unreachable!()
    };
    let mut planes = norm.from(NORM);
    let mut take = |len| {
        let p = planes.part(0, len);
        planes = planes.from(len);
        p
    };
    let board = board.expect("chain needs all four quarters");
    let [box0, box1, box2, box3] = board.boxes.map(|b| b.part(2 * 1280, 1040));
    out.push(
        draft::SparkChainFour {
            rank: board.rank,
            box0,
            box1,
            box2,
            box3,
            dead: -1,
            logits,
            code: take(columns * 128),
            bounds: take(columns * 16),
            markov: take(columns * 512),
            embed: take(V * 512),
            token: take(V * 16),
            error: take(V * 4),
            anchor: control.part(0, 8),
            temperature,
            key,
            positions,
            floor: control.part(24, 20),
            best: scratch,
            arrived,
            flag: control.part(48, 8),
            tokens,
            trust: Some(trust),
            trust_embed: Some(confidence().from(NORM)),
            row_cost: Some(control.part(20, 4)),
        }
        .into(),
    );
    assert_eq!(planes, confidence());
    out.push(
        draft::SparkNote {
            tokens,
            trust,
            report: d.report,
            confidence: d.confidence,
        }
        .into(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_rank_receipt() {
        const QUARTER: u64 = 32320;
        for rank in 0..4 {
            for rows in 1..=6 {
                let mut l = model::Lay::default();
                let boxes = std::array::from_fn(|_| l.take(3 * 1280));
                let (status, panel, miss) = (l.take(4), l.take(1010 * 80 * 1344), l.take(QUARTER * 4));
                let (meta, dice) = (l.take(32), l.take(16));
                let wide = l.take(6 * 4 * 5120 * 4);
                let pre = l.take(6 * 16);
                let words = l.take(24);
                let norm = l.take(5120 * 4);
                let head = l.take(5120 * QUARTER * 2);
                let matrix = l.take(
                    5120 * 4 + QUARTER * (128 + 16 + 512) + 129280 * (512 + 16 + 4) + 5376 * 4,
                );
                let report = l.take(56);
                let logits = l.take(2 << 20);
                let next = l.take(32);
                let noise = l.take(20);
                let hidden = l.take(8 * 5120 * 2);
                let confidence = l.take(20);
                // The guesses' rows are there from their last exchange.
                let mut known = vec![meta, dice, wide, pre, words, norm, head, matrix, flat(logits), status, panel, miss];
                known.extend(boxes);
                let board = Some(Vocabulary { rank, status, boxes, panel, miss });
                let mut out = vec![];
                spark_logits(
                    &mut out,
                    Draw::Target(draft::Verify {
                        rows,
                        meta,
                        wide,
                        pre,
                        words,
                        norm,
                        head,
                        report,
                        logits,
                        next,
                        noise,
                    }),
                    dice,
                    hidden,
                    board,
                );
                spark_logits(
                    &mut out,
                    Draw::Chain(
                        draft::Markov {
                            wide,
                            pre,
                            noise,
                            head,
                            span: bytes(matrix),
                            matrix,
                            logits,
                            report,
                            confidence,
                        },
                        next,
                    ),
                    dice,
                    hidden,
                    board,
                );
                model::audit(&out, &known).unwrap();
                let mut bad = out;
                bad.remove(4);
                assert!(
                    model::audit(&bad, &known).is_err(),
                    "chain read an uncommitted prefix"
                );
            }
        }
    }
}
