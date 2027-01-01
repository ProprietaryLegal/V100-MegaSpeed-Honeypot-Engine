// SPDX-License-Identifier: Apache-2.0
use crate::family::{Fast, Few, Guesses, Live, Memory};
use crate::guessers::Guessers;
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
        let mut ctx_stamp = None;
        if draw {
            let rows = if r.job == Job::Write { r.rows } else { 1 };
            let first = (r.rows - rows) as u64;
            let target = draft::Verify {
                rows,
                meta: m.meta,
                dice: m.dice,
                wide: v.wide.from(first * 4 * 5120 * 4),
                pre: v.pre.from(first * 16),
                words: m.ids.from(first * 4),
                norm: weight("norm"),
                head: weight("head"),
                logits: m.temp,
                report: m.chat_report(0),
                next: m.next,
                noise: m.noise,
            };
            if planes {
                ctx_stamp = spark_logits(
                    out,
                    Draw::Target(target),
                    m.dice,
                    m.hidden,
                    board,
                    r.job == Job::Write,
                );
            } else {
                out.push(target.into());
            }
        }
        if planes {
            self.spark_context(out, draw, ctx_stamp);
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
        let pass = Pass { m, r, v };
        if let Some((f, g)) = fast {
            let places = seed_stamp(m, v, m.noise, m.next, out);
            pass.guesses(f, g, places, out);
        } else {
            out.push(
                state::Seed {
                    rows: 5,
                    ids: m.noise,
                    table: m.span("embed"),
                    wide: v.wide,
                    pre: v.pre,
                    mix: None,
                }
                .into(),
            );
            for i in 40..43 {
                pass.layer(i, out);
            }
        }
        let chain = chain_for(m, v, planes, m.next, m.noise, m.chat_report(0));
        if planes {
            spark_logits(out, Draw::Chain(chain, m.next), m.dice, m.hidden, board, false);
        } else {
            out.push(chain.into());
        }
    }

    /// Multi-chat finish on board P: shared 8-row `SparkHead` + `SparkScan`, per-chat `SparkSift`,
    /// `SparkConfirm`, `SparkContext`, 3-layer drafter, and `SparkChainFour` into each chat's own 56-byte report.
    pub(crate) fn finish_multi(&self, chats: &[(usize, i32)], out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let f = m.fast.as_ref().expect("multi-chat finish needs fast planes");
        let multi = f.multi.as_ref().expect("multi-chat finish needs multi buffers");
        let g = f.guesses.as_ref().expect("board P has the drafter");
        let board = vocabulary(m, f.score);
        let norm = weight(m, true, "norm");
        let head = weight(m, true, "head");
        let rows = r.rows;

        // Disjoint temp regions across chats for verify/sift and pre-stamped context buffers.
        let ctrl = |c: usize| m.temp.part(c as u64 * 64, 64);
        let pos_c = |c: usize, rc: i32| m.temp.part(256 + c as u64 * 64, rc as u64 * 8);
        let ctx_c = |c: usize, rc: i32| {
            let base = 512 + c as u64 * 2304;
            ContextStamp {
                kept: m.temp.part(base, 4),
                positions: m.temp.part(base + 64, rc as u64 * 8),
                angles: m.temp.part(base + 256, rc as u64 * 256),
                arrived: m.temp.part(base + 1792, 22 * 3 * 4),
            }
        };
        let trust = |c: usize| m.temp.part(164352 + c as u64 * 64, 40);
        let tokens = |c: usize| m.temp.part(164608 + c as u64 * 64, 48);
        let kept = |c: usize| m.temp.part(164864 + c as u64 * 64, 4);
        let rough8 = m.temp.part(165376, 8 * (V / 4) * 2);
        let sift_room = m.temp.from(682496);

        let rc_at = |c: usize| chats.get(c).map_or(0, |&(_, rc)| rc);
        let opt = |c: usize| (c < chats.len()).then_some(c);
        // One fused launch collapses all R <= 8 rows in registers, sets up all chats' draw controls, and weaves into multi.woven.
        out.push(
            draft::SparkFlatHeadMulti {
                rows,
                chats: chats.len() as i32,
                rows0: rc_at(0),
                rows1: rc_at(1),
                rows2: rc_at(2),
                rows3: rc_at(3),
                wide: v.wide,
                pre: v.pre,
                norm: norm.part(0, NORM),
                meta0: m.chat_meta(0),
                meta1: m.chat_meta(1),
                meta2: opt(2).map(|c| m.chat_meta(c)),
                meta3: opt(3).map(|c| m.chat_meta(c)),
                dice0: m.chat_dice(0),
                dice1: m.chat_dice(1),
                dice2: opt(2).map(|c| m.chat_dice(c)),
                dice3: opt(3).map(|c| m.chat_dice(c)),
                woven: multi.woven.part(0, 81920),
                positions0: pos_c(0, rc_at(0)),
                positions1: pos_c(1, rc_at(1)),
                positions2: opt(2).map(|c| pos_c(c, rc_at(c))),
                positions3: opt(3).map(|c| pos_c(c, rc_at(c))),
                trust0: trust(0),
                trust1: trust(1),
                trust2: opt(2).map(trust),
                trust3: opt(3).map(trust),
                control0: ctrl(0),
                control1: ctrl(1),
                control2: opt(2).map(ctrl),
                control3: opt(3).map(ctrl),
            }
            .into(),
        );
        out.push(
            draft::SparkScan {
                rows,
                barred: board.own(PICTURE).unwrap_or(-1),
                input: multi.woven.part(0, 81920),
                panel: board.panel,
                output: rough8,
            }
            .into(),
        );
        let [mail0, mail1, mail2, mail3] = board.boxes.map(|b| b.part(0, 1280 + 1040));
        let ctxs: Vec<_> = (0..chats.len()).map(|c| ctx_c(c, rc_at(c))).collect();
        let tok_c = |c: usize| tokens(c).part(0, rc_at(c) as u64 * 8);
        out.push(
            draft::SparkSiftConfirmMany {
                status: board.status,
                rank: board.rank,
                chats: chats.len() as i32,
                rows,
                rows0: rc_at(0),
                rows1: rc_at(1),
                rows2: opt(2).map_or(0, rc_at),
                rows3: opt(3).map_or(0, rc_at),
                mail0,
                mail1,
                mail2,
                mail3,
                input: multi.woven.part(0, 81920),
                rough: rough8.part(0, rows as u64 * (V / 4) * 2),
                words: head,
                miss: board.miss,
                control0: ctrl(0),
                control1: ctrl(1),
                control2: opt(2).map(ctrl),
                control3: opt(3).map(ctrl),
                positions0: pos_c(0, rc_at(0)),
                positions1: pos_c(1, rc_at(1)),
                positions2: opt(2).map(|c| pos_c(c, rc_at(c))),
                positions3: opt(3).map(|c| pos_c(c, rc_at(c))),
                drafts: m.ids.part(0, rows as u64 * 4),
                room: sift_room.part(0, 1_118_400),
                tokens0: tok_c(0),
                tokens1: tok_c(1),
                tokens2: opt(2).map(tok_c),
                tokens3: opt(3).map(tok_c),
                kept0: kept(0),
                kept1: kept(1),
                kept2: opt(2).map(kept),
                kept3: opt(3).map(kept),
                meta0: m.chat_meta(0),
                meta1: m.chat_meta(1),
                meta2: opt(2).map(|c| m.chat_meta(c)),
                meta3: opt(3).map(|c| m.chat_meta(c)),
                report0: m.chat_report(0),
                report1: m.chat_report(1),
                report2: opt(2).map(|c| m.chat_report(c)),
                report3: opt(3).map(|c| m.chat_report(c)),
                following0: m.chat_next(0),
                following1: m.chat_next(1),
                following2: opt(2).map(|c| m.chat_next(c)),
                following3: opt(3).map(|c| m.chat_next(c)),
                noise0: m.chat_noise(0),
                noise1: m.chat_noise(1),
                noise2: opt(2).map(|c| m.chat_noise(c)),
                noise3: opt(3).map(|c| m.chat_noise(c)),
                ctx_kept0: ctxs[0].kept,
                ctx_kept1: ctxs[1].kept,
                ctx_kept2: opt(2).map(|c| ctxs[c].kept),
                ctx_kept3: opt(3).map(|c| ctxs[c].kept),
                ctx_positions0: ctxs[0].positions,
                ctx_positions1: ctxs[1].positions,
                ctx_positions2: opt(2).map(|c| ctxs[c].positions),
                ctx_positions3: opt(3).map(|c| ctxs[c].positions),
                ctx_angles0: ctxs[0].angles,
                ctx_angles1: ctxs[1].angles,
                ctx_angles2: opt(2).map(|c| ctxs[c].angles),
                ctx_angles3: opt(3).map(|c| ctxs[c].angles),
                ctx_arrived: ctxs[0].arrived.part(0, 12),
            }
            .into(),
        );
        // One shared drafter context projection over all chats' target taps (reads the 47.2 MB context matrix once).
        let ctx_matrix = m.span("six.context");
        assert_eq!(ctx_matrix.bytes, CONTEXT + 3 * 512 * 4);
        let ring_of = |c: usize| {
            let rings = &m.slots[chats[c].0].rings;
            let ring = Spot { bytes: 3 * RING, ..rings[&40] };
            for i in 0..3 {
                assert_eq!(ring.part(i * RING, RING), rings[&(40 + i as usize)]);
            }
            ring
        };
        out.push(
            draft::SparkContextMany {
                chats: chats.len() as i32,
                rows,
                rows0: rc_at(0),
                rows1: rc_at(1),
                rows2: opt(2).map_or(0, rc_at),
                rows3: opt(3).map_or(0, rc_at),
                tap0: v.taps[0].part(0, rows as u64 * H * 2),
                tap1: v.taps[1].part(0, rows as u64 * H * 2),
                tap2: v.taps[2].part(0, rows as u64 * H * 2),
                kept0: ctxs[0].kept,
                kept1: ctxs[1].kept,
                kept2: opt(2).map(|c| ctxs[c].kept),
                kept3: opt(3).map(|c| ctxs[c].kept),
                positions0: ctxs[0].positions,
                positions1: ctxs[1].positions,
                positions2: opt(2).map(|c| ctxs[c].positions),
                positions3: opt(3).map(|c| ctxs[c].positions),
                matrix: ctx_matrix.part(0, CONTEXT),
                norm: ctx_matrix.from(CONTEXT),
                angles0: ctxs[0].angles,
                angles1: ctxs[1].angles,
                angles2: opt(2).map(|c| ctxs[c].angles),
                angles3: opt(3).map(|c| ctxs[c].angles),
                ring0: ring_of(0),
                ring1: ring_of(1),
                ring2: opt(2).map(ring_of),
                ring3: opt(3).map(ring_of),
                sums: m.temp.from(1114112).part(0, 3 * 3 * 8 * 512 * 4),
                arrived: ctxs[0].arrived.part(0, 12),
            }
            .into(),
        );
        // One batched seed+stamp across all chats into contiguous 5*C drafter buffers.
        let md = multi.draft.expect("board P has multi-chat drafter buffers");
        let nchats = chats.len();
        let rows_all = (nchats * 5) as u64;
        let places: Vec<_> = (0..nchats)
            .map(|c| {
                let room = md.places[c];
                DraftPlaces {
                    positions: room.part(17152, 5 * 8),
                    angles: room.part(17408, 5 * 256),
                    clear: room.part(256, 4162 * 4),
                }
            })
            .collect();
        out.push(
            state::SeedStampMany {
                chats: nchats as i32,
                table: m.span("embed"),
                ids0: m.chat_noise(0),
                ids1: m.chat_noise(1),
                ids2: opt(2).map(|c| m.chat_noise(c)),
                ids3: opt(3).map(|c| m.chat_noise(c)),
                meta0: m.chat_next(0),
                meta1: m.chat_next(1),
                meta2: opt(2).map(|c| m.chat_next(c)),
                meta3: opt(3).map(|c| m.chat_next(c)),
                wide: md.wide.part(0, rows_all * 4 * H * 4),
                pre: md.pre.part(0, rows_all * 16),
                mix: md.mix.part(0, rows_all * 80),
                kept0: md.places[0].part(0, 4),
                kept1: md.places[1].part(0, 4),
                kept2: opt(2).map(|c| md.places[c].part(0, 4)),
                kept3: opt(3).map(|c| md.places[c].part(0, 4)),
                positions0: places[0].positions,
                positions1: places[1].positions,
                positions2: opt(2).map(|c| places[c].positions),
                positions3: opt(3).map(|c| places[c].positions),
                angles0: places[0].angles,
                angles1: places[1].angles,
                angles2: opt(2).map(|c| places[c].angles),
                angles3: opt(3).map(|c| places[c].angles),
                clear0: places[0].clear,
                clear1: places[1].clear,
                clear2: opt(2).map(|c| places[c].clear),
                clear3: opt(3).map(|c| places[c].clear),
            }
            .into(),
        );
        let settle_many = |part: Option<Spot>, next: Option<String>| {
            let [box0, box1, box2, box3] = md.mail;
            let rank = m.rank.index() % 4;
            Step::from(draft::SparkSettleMany {
                rank: rank as i32,
                rows: rows_all as i32,
                status: m.boxes[rank].part(0, 256),
                box0,
                box1,
                box2,
                box3,
                part,
                routes: part.is_none().then(|| md.routes.part(0, rows_all * 4 * H * 2)),
                wide: md.wide.part(0, rows_all * 4 * H * 4),
                mix: md.mix.part(0, rows_all * 80),
                pre: md.pre.part(0, rows_all * 16),
                hidden: next.is_some().then(|| md.hidden.part(0, rows_all * H * 2)),
                flat: next.is_none().then(|| md.flat.part(0, rows_all * H * 4)),
                sums: next.is_some().then(|| md.sums.part(0, rows_all * 80 * 32 * 4)),
                next: next.map(|name| m.span(&name)),
                told: md.told,
            })
        };
        out.push(settle_many(Some(md.nothing.part(0, rows_all * H * 2)), Some("40.attn".into())));
        for i in 40..43 {
            let w = |name: &str| m.span(&format!("{i}.{name}"));
            let mut lw = w("six.latent");
            let (qa, qa_scale) = dense(&mut lw, 1280, H);
            let (kv, kv_scale) = dense(&mut lw, 512, H);
            let (qb, qb_scale) = dense(&mut lw, 8192, 1280);
            let (oa0, oa0_scale) = dense(&mut lw, 1024, 4096);
            let (oa1, oa1_scale) = dense(&mut lw, 1024, 4096);
            let (ob, ob_scale) = dense(&mut lw, H, 2048);
            assert_eq!(lw.bytes, 1280 * 4 + 512 * 4 + 256);
            let mut work = m.temp.from(65536);
            let mut take_w = |bytes: u64| {
                let p = work.part(0, bytes);
                work = work.from(bytes.next_multiple_of(256));
                p
            };
            let w_low = take_w(rows_all * 1280 * 2);
            let w_raw = take_w(rows_all * 512 * 2);
            let w_keys = take_w(rows_all * 512 * 2);
            let w_query = take_w(rows_all * 8192 * 2);
            let w_seen = take_w(rows_all * 8192 * 2);
            let w_mid = take_w(rows_all * 2048 * 2);
            let w_turn = take_w(rows_all * 64 * 4);
            let w_scores = take_w(rows_all * 16 * 4 * 160 * 4);
            let pos_c = |c: usize| places[c].positions;
            let ang_c = |c: usize| places[c].angles;
            let cache_c = |c: usize| m.slots[chats[c].0].rings[&i];
            let tbl_c = |c: usize| places[c].clear.part(0, 16384);
            out.push(
                draft::SparkAttendMany {
                    chats: nchats as i32,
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
                    input: md.hidden.part(0, rows_all * H * 2),
                    qnorm: lw.part(0, 5120),
                    knorm: lw.part(5120, 2048),
                    positions0: pos_c(0),
                    positions1: pos_c(1),
                    positions2: opt(2).map(pos_c),
                    positions3: opt(3).map(pos_c),
                    slots0: pos_c(0),
                    slots1: pos_c(1),
                    slots2: opt(2).map(pos_c),
                    slots3: opt(3).map(pos_c),
                    angles0: ang_c(0),
                    angles1: ang_c(1),
                    angles2: opt(2).map(ang_c),
                    angles3: opt(3).map(ang_c),
                    cache0: cache_c(0),
                    cache1: cache_c(1),
                    cache2: opt(2).map(cache_c),
                    cache3: opt(3).map(cache_c),
                    table0: tbl_c(0),
                    table1: tbl_c(1),
                    table2: opt(2).map(tbl_c),
                    table3: opt(3).map(tbl_c),
                    sink: lw.part(7168, 64),
                    low: w_low,
                    raw: w_raw,
                    keys: w_keys,
                    query: w_query,
                    seen: w_seen,
                    mid: w_mid,
                    turn: w_turn,
                    scores: w_scores,
                    arrived: places[0].clear.part(16384, 4),
                    output: md.result.part(0, rows_all * H * 2),
                    late: rows_all as i32,
                    sums: Some(md.sums.part(0, rows_all * 80 * 32 * 4)),
                    half: Some(w("attn")),
                    pre: Some(md.pre.part(0, rows_all * 16)),
                    mix: Some(md.mix.part(0, rows_all * 80)),
                }
                .into(),
            );
            out.push(settle_many(Some(md.result.part(0, rows_all * H * 2)), Some(format!("{i}.ffn"))));
            let mut arrays = Arrays(w("six.open"));
            let (codes_len, scales_len) = (576 * H, 576 * H / 1024);
            let (gate, gate_scale) = (arrays.take(codes_len), arrays.take(scales_len));
            let (up_s, up_s_scale) = (arrays.take(codes_len), arrays.take(scales_len));
            let (router, bias) = (arrays.take(128 * H * 4), arrays.take(128 * 4));
            let (shared, shared_scale) = (arrays.take(codes_len), arrays.take(scales_len));
            arrays.end();
            let routes_all = rows_all * 3;
            let routed_bytes = routes_all * 1152 * 2;
            let probs_all = md.probs.part(0, routes_all * 4);
            let perm_all = md.perm.part(0, routes_all * 4);
            let ids_all = md.ids.part(0, routes_all * 4);
            let off_all = md.off.part(0, (routes_all + 1) * 4);
            out.push(
                draft::SparkOpenMany {
                    rows: rows_all as i32,
                    gate,
                    gate_scale,
                    up: up_s,
                    up_scale: up_s_scale,
                    input: md.hidden.part(0, rows_all * H * 2),
                    router,
                    bias,
                    both: md.middle.part(routed_bytes, rows_all * 1152 * 2),
                    logits: md.logits.part(0, rows_all * 128 * 4),
                    probs: probs_all,
                    perm: perm_all,
                    ids: ids_all,
                    off: off_all,
                    count: g.count,
                    late: rows_all as i32,
                    sums: Some(md.sums.part(0, rows_all * 80 * 32 * 4)),
                    half: Some(w("ffn")),
                    pre: Some(md.pre.part(0, rows_all * 16)),
                    mix: Some(md.mix.part(0, rows_all * 80)),
                }
                .into(),
            );
            let count = m.guessers.get(i - 40).map_or(128, Guessers::count);
            let experts = count as i32;
            let (up_codes, up_scales) = panels(w("up"), count, 1152 * 2560);
            out.push(
                draft::SparkUpMany {
                    rows: rows_all as i32,
                    experts,
                    input: md.hidden.part(0, rows_all * H * 2),
                    codes: up_codes,
                    scales: up_scales,
                    perm: perm_all,
                    ids: ids_all,
                    off: off_all,
                    output: md.middle.part(0, routed_bytes),
                }
                .into(),
            );
            let (down_codes, down_scales) = panels(w("down"), count, 5120 * 288);
            out.push(
                draft::SparkDownMany {
                    rows: rows_all as i32,
                    experts,
                    both: md.middle.part(0, rows_all * 4 * 1152 * 2),
                    probs: probs_all,
                    perm: perm_all,
                    ids: ids_all,
                    off: off_all,
                    codes: down_codes,
                    scales: down_scales,
                    shared,
                    shared_scale,
                    output: md.routes.part(0, rows_all * 4 * H * 2),
                }
                .into(),
            );
            out.push(settle_many(None, (i < 42).then(|| format!("{}.attn", i + 1))));
        }
        // One fused head+flat and one 5-bit vocabulary scan over all 5*C draft rows, then per-chat Markov chain.
        let chain_rows = (nchats * 5) as i32;
        let bands = (nchats * 5).div_ceil(8) as u64;
        let woven_all = md.woven.part(0, bands * 81920);
        let markov = weight(m, true, "markov");
        let confidence = markov.from(markov.bytes - (H + 256) * 4);
        let c_ctrl = |c: usize| m.temp.part(c as u64 * 64, 64);
        let c_pos = |c: usize| m.temp.part(256 + c as u64 * 64, 40);
        let c_trust = |c: usize| m.temp.part(512 + c as u64 * 64, 40);
        let c_tok = |c: usize| m.temp.part(768 + c as u64 * 64, 48);
        let c_scratch = m.temp.part(1024, 3072);
        let c_logits = m.temp.part(4096, chain_rows as u64 * (V / 4) * 2);
        out.push(
            draft::SparkChainHeadMulti {
                chats: nchats as i32,
                input: md.flat.part(0, chain_rows as u64 * H * 4),
                norm: markov.part(0, NORM),
                projection: confidence.part(0, NORM),
                meta0: m.chat_next(0),
                meta1: m.chat_next(1),
                meta2: opt(2).map(|c| m.chat_next(c)),
                meta3: opt(3).map(|c| m.chat_next(c)),
                dice0: m.chat_dice(0),
                dice1: m.chat_dice(1),
                dice2: opt(2).map(|c| m.chat_dice(c)),
                dice3: opt(3).map(|c| m.chat_dice(c)),
                anchor0: m.chat_noise(0),
                anchor1: m.chat_noise(1),
                anchor2: opt(2).map(|c| m.chat_noise(c)),
                anchor3: opt(3).map(|c| m.chat_noise(c)),
                woven: woven_all,
                positions0: c_pos(0),
                positions1: c_pos(1),
                positions2: opt(2).map(c_pos),
                positions3: opt(3).map(c_pos),
                trust0: c_trust(0),
                trust1: c_trust(1),
                trust2: opt(2).map(c_trust),
                trust3: opt(3).map(c_trust),
                control0: c_ctrl(0),
                control1: c_ctrl(1),
                control2: opt(2).map(c_ctrl),
                control3: opt(3).map(c_ctrl),
            }
            .into(),
        );
        out.push(
            draft::SparkScanMany {
                rows: chain_rows,
                barred: board.own(PICTURE).unwrap_or(-1),
                input: woven_all,
                panel: board.panel,
                output: c_logits,
            }
            .into(),
        );
        let columns = V / 4;
        let mut planes = markov.from(NORM);
        let mut take = |len| {
            let p = planes.part(0, len);
            planes = planes.from(len);
            p
        };
        let (code, bounds, mk_w, embed, tok_w, err_w) = (
            take(columns * 128),
            take(columns * 16),
            take(columns * 512),
            take(V * 512),
            take(V * 16),
            take(V * 4),
        );
        assert_eq!(planes, confidence);
        let [box0, box1, box2, box3] = board.boxes.map(|b| b.part(2 * 1280, 1040));
        out.push(
            draft::SparkChainFourMany {
                chats: nchats as i32,
                rank: board.rank,
                box0,
                box1,
                box2,
                box3,
                dead: -1,
                logits: c_logits,
                code,
                bounds,
                markov: mk_w,
                embed,
                token: tok_w,
                error: err_w,
                control0: c_ctrl(0),
                control1: c_ctrl(1),
                control2: opt(2).map(c_ctrl),
                control3: opt(3).map(c_ctrl),
                positions0: c_pos(0),
                positions1: c_pos(1),
                positions2: opt(2).map(c_pos),
                positions3: opt(3).map(c_pos),
                best: c_scratch,
                tokens0: c_tok(0),
                tokens1: c_tok(1),
                tokens2: opt(2).map(c_tok),
                tokens3: opt(3).map(c_tok),
                trust0: c_trust(0),
                trust1: c_trust(1),
                trust2: opt(2).map(c_trust),
                trust3: opt(3).map(c_trust),
                trust_embed: confidence.from(NORM),
                report0: Some(m.chat_report(0)),
                report1: Some(m.chat_report(1)),
                report2: opt(2).map(|c| m.chat_report(c)),
                report3: opt(3).map(|c| m.chat_report(c)),
                confidence: Some(m.confidence),
            }
            .into(),
        );
    }

    /// Single-chat 7..=8-row copy finish on board P: shared 8-row `SparkHead` + `SparkScan`,
    /// two causal `SparkSift` slices (6 + tail), one `SparkConfirmWide` that checks the row-5/6 seam
    /// on the card, then ONE `SparkContext` (writing only `0..total` confirmed rows) and ONE 3-layer drafter
    /// plus `SparkChainFour` into `report(0)`. On break-off inside slice 0, slice 1 writes nothing to the
    /// drafter rings and drafts nothing, leaving the rings identical to an ordinary 6-row round.
    pub(crate) fn finish_wide_single(&self, slices: &[(usize, i32)], out: &mut Vec<Step>) {
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0].1, 6);
        let Self { m, r, v } = *self;
        let f = m.fast.as_ref().expect("wide single-chat finish needs fast planes");
        let multi = f.multi.as_ref().expect("wide single-chat finish needs multi buffers");
        let g = f.guesses.as_ref().expect("board P has the drafter");
        let board = vocabulary(m, f.score);
        let norm = weight(m, true, "norm");
        let head = weight(m, true, "head");
        let rows = r.rows;

        let ctrl = |c: usize| m.temp.part(c as u64 * 64, 64);
        let pos = |c: usize| m.temp.part(256 + c as u64 * 64, 48);
        let flat8 = m.temp.part(512, 8 * H * 4);
        let trust = |c: usize| m.temp.part(164352 + c as u64 * 64, 40);
        let tokens = |c: usize| m.temp.part(164608 + c as u64 * 64, 48);
        let kept = |c: usize| m.temp.part(164864 + c as u64 * 64, 4);
        let rough8 = m.temp.part(165376, 8 * (V / 4) * 2);
        let sift_room = m.temp.from(682496);

        let mut off = 0u64;
        for (c, &(_slot, rc)) in slices.iter().enumerate() {
            out.push(
                draft::SparkFlat {
                    trust: trust(c),
                    rows: rc,
                    wide: Some(v.wide.from(off * 4 * H * 4)),
                    pre: Some(v.pre.from(off * 16)),
                    meta: m.chat_meta(1 + c),
                    dice: m.chat_dice(1 + c),
                    anchor: None,
                    hidden: Some(flat8.from(off * H * 4)),
                    positions: pos(c),
                    control: ctrl(c),
                }
                .into(),
            );
            off += rc as u64;
        }
        out.push(
            draft::SparkHead {
                rows,
                input: flat8,
                norm: norm.part(0, NORM),
                projection: None,
                output: None,
                woven: Some(multi.woven.part(0, 81920)),
                trust: None,
            }
            .into(),
        );
        out.push(
            draft::SparkScan {
                rows,
                barred: board.own(PICTURE).unwrap_or(-1),
                input: multi.woven.part(0, 81920),
                panel: board.panel,
                output: rough8,
            }
            .into(),
        );
        let [mail0, mail1, mail2, mail3] = board.boxes.map(|b| b.part(0, 1280 + 1040));
        off = 0;
        for (c, &(_slot, rc)) in slices.iter().enumerate() {
            let control = ctrl(c);
            out.push(
                draft::SparkSift {
                    status: board.status,
                    rank: board.rank,
                    rows: rc,
                    mail0,
                    mail1,
                    mail2,
                    mail3,
                    input: multi.woven.part(off * 16, 81920),
                    rough: rough8.from(off * (V / 4) * 2),
                    words: head,
                    miss: board.miss,
                    temperature: control.part(16, 4),
                    key: control.part(8, 8),
                    positions: pos(c),
                    drafts: m.ids.from(off * 4),
                    counts: control.part(44, 20),
                    room: sift_room,
                    tokens: tokens(c),
                    kept: kept(c),
                }
                .into(),
            );
            off += rc as u64;
        }
        out.push(
            draft::SparkConfirmWide {
                rows,
                meta: m.meta,
                drafts: m.ids.part(0, rows as u64 * 4),
                kept0: kept(0),
                tokens0: tokens(0).part(0, 6 * 8),
                kept1: kept(1),
                tokens1: tokens(1).part(0, (rows - 6) as u64 * 8),
                report: m.plan.answer.part(0, 2 * 56),
                following: m.next,
                noise: m.noise,
            }
            .into(),
        );
        // One context update for only the verified prefix [from .. from + total).
        self.spark_context(out, true, None);
        // One 3-layer drafter + Markov chain anchored at the true last accepted word, writing into report(0).
        let v_write = &m.write;
        let places = seed_stamp(m, v_write, m.noise, m.next, out);
        Pass { m, r, v: v_write }.guesses(f, g, places, out);
        spark_logits(
            out,
            Draw::Chain(chain_for(m, v_write, true, m.next, m.noise, m.chat_report(0)), m.next),
            m.dice,
            m.hidden,
            Some(board),
            false,
        );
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
fn chain_for(m: &Memory, v: &Live, planes: bool, meta: Spot, words: Spot, report: Spot) -> draft::Markov {
    let matrix = weight(m, planes, "markov");
    draft::Markov {
        meta,
        dice: m.dice,
        wide: v.wide,
        pre: v.pre,
        noise: words,
        head: weight(m, planes, "head"),
        span: bytes(matrix),
        matrix,
        logits: m.temp,
        report,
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
    let places = seed_stamp(m, v, five.words, five.meta, out);
    Pass { m, r: &r, v }.guesses(f, g, places, out);
    spark_logits(out, Draw::Chain(chain_for(m, v, true, five.meta, five.words, m.chat_report(0)), five.meta), m.dice, m.hidden, Some(vocabulary(m, f.score)), false);
    out.push(Step::Copy { to: m.chat_report(0).part(SURE, 20), from: m.confidence });
}

// Dense8 uses one unsigned exponent per 32 by 32 tile. Unlike the raw
// checkpoint spans, codes are already in lane order, scales immediately follow.
const H: u64 = 5120;
const V: u64 = 129280;
const CONTEXT: u64 = 3 * 512 * 3 * H * 2;
const NORM: u64 = 4 * H;
const RING: u64 = 256 * 512 * 2;

#[derive(Clone, Copy)]
struct DraftPlaces {
    positions: Spot,
    angles: Spot,
    clear: Spot,
}

fn seed_stamp(m: &Memory, v: &Live, ids: Spot, meta: Spot, out: &mut Vec<Step>) -> DraftPlaces {
    seed_stamp_into(m, (v.wide, v.pre, m.mix), ids, meta, m.temp, out)
}

fn seed_stamp_into(
    m: &Memory,
    (wide, pre, mix): (Spot, Spot, Spot),
    ids: Spot,
    meta: Spot,
    room: Spot,
    out: &mut Vec<Step>,
) -> DraftPlaces {
    let kept = room.part(0, 4);
    let clear = room.part(256, 4162 * 4);
    let positions = room.part(17152, 5 * 8);
    let angles = if room.bytes >= 50176 + 5 * 256 { room.part(50176, 5 * 256) } else { room.part(17408, 5 * 256) };
    out.push(
        state::SeedStamp {
            rows: 5,
            ids,
            table: m.span("embed"),
            meta,
            wide,
            pre,
            mix,
            kept,
            positions,
            angles,
            clear,
        }
        .into(),
    );
    DraftPlaces { positions, angles, clear }
}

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
    /// The drafter's three layers for five rows that stand where `places` says, from what the seed left to the collapsed rows.
    fn guesses(&self, f: &Fast, g: &Guesses, places: DraftPlaces, out: &mut Vec<Step>) {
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
            let count = m.guessers.get(i - 40).map_or(128, Guessers::count);
            let experts = count as i32;
            let (codes, scales) = panels(w("up"), count, 1152 * 2560);
            out.push(draft::SparkUp { experts, input: m.hidden, codes, scales, perm, ids, off, output: f.middle }.into());
            let (codes, scales) = panels(w("down"), count, 5120 * 288);
            out.push(draft::SparkDown { experts, both: f.middle, probs, perm, ids, off, codes, scales, shared, shared_scale, output: f.routes }.into());
            out.push(settle(None, (i < 42).then(|| format!("{}.attn", i + 1))));
        }
    }

    fn spark_attend(&self, i: usize, places: DraftPlaces) -> Step {
        self.spark_attend_at(i, places, self.m.hidden, self.m.result)
    }

    fn spark_attend_at(&self, i: usize, places: DraftPlaces, input: Spot, output: Spot) -> Step {
        let Self { m, r, .. } = *self;
        let mut w = m.span(&format!("{i}.six.latent"));
        let (qa, qa_scale) = dense(&mut w, 1280, H);
        let (kv, kv_scale) = dense(&mut w, 512, H);
        let (qb, qb_scale) = dense(&mut w, 8192, 1280);
        let (oa0, oa0_scale) = dense(&mut w, 1024, 4096);
        let (oa1, oa1_scale) = dense(&mut w, 1024, 4096);
        let (ob, ob_scale) = dense(&mut w, H, 2048);
        assert_eq!(w.bytes, 1280 * 4 + 512 * 4 + 256);
        let DraftPlaces { positions, angles, clear } = places;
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
            input,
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
            output,
            late: 0,
            sums: None,
            half: None,
            pre: None,
            mix: None,
        }
        .into()
    }

    fn spark_context(&self, out: &mut Vec<Step>, draw: bool, pre_stamped: Option<ContextStamp>) {
        let Self { m, r, .. } = *self;
        self.spark_context_for(out, r.slot, r.rows, 0, (m.meta, draw.then_some(m.next)), pre_stamped);
    }

    fn spark_context_for(
        &self,
        out: &mut Vec<Step>,
        slot: usize,
        rows: i32,
        off: u64,
        (meta, next): (Spot, Option<Spot>),
        pre_stamped: Option<ContextStamp>,
    ) {
        let Self { m, v, .. } = *self;
        let (kept, positions, angles, arrived) = match pre_stamped {
            Some(c) => (c.kept, c.positions, c.angles, c.arrived),
            None => {
                let s = stamp(out, rows, meta, next, m.temp);
                (s.kept, s.positions, s.angles, s.clear.part(0, 22 * 3 * 4))
            }
        };
        let [tap0, tap1, tap2] = v.taps.map(|t| t.from(off * H * 2));
        let matrix = m.span("six.context");
        assert_eq!(matrix.bytes, CONTEXT + 3 * 512 * 4);
        let rings = &m.slots[slot].rings;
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
                kept,
                positions,
                matrix: matrix.part(0, CONTEXT),
                norm: matrix.from(CONTEXT),
                angles,
                ring,
                sums: m.temp.from(1114112),
                arrived,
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

#[derive(Clone, Copy)]
struct ContextStamp {
    kept: Spot,
    positions: Spot,
    angles: Spot,
    arrived: Spot,
}

/// Project a target prefix with the input-major half vocabulary.
pub fn spark_verify(out: &mut Vec<Step>, d: draft::Verify, dice: Spot, normalized: Spot) {
    spark_logits(out, Draw::Target(d), dice, normalized, None, false);
}

fn spark_logits(
    out: &mut Vec<Step>,
    draw: Draw,
    dice: Spot,
    normalized: Spot,
    board: Option<Vocabulary>,
    with_ctx_stamp: bool,
) -> Option<ContextStamp> {
    spark_logits_from(out, draw, dice, normalized, board, with_ctx_stamp, None)
}

fn spark_logits_from(
    out: &mut Vec<Step>,
    draw: Draw,
    dice: Spot,
    normalized: Spot,
    board: Option<Vocabulary>,
    with_ctx_stamp: bool,
    flat_override: Option<Spot>,
) -> Option<ContextStamp> {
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
    let hidden = flat_override.unwrap_or_else(|| flat(temp));
    let trust = temp.part(123392, 40);
    let scratch = temp.part(123648, 3072);
    let tokens = temp.part(126720, 48);
    let kept = temp.part(126976, 4);
    let logits = temp.from(127232);
    let confidence = || norm.from(norm.bytes - (H + 256) * 4);
    out.push(
        draft::SparkFlatHead {
            rows,
            wide: streams.map(|s| s.0),
            pre: streams.map(|s| s.1),
            input: streams.is_none().then_some(hidden),
            meta,
            dice,
            anchor,
            norm: norm.part(0, NORM),
            projection: guess.then(|| confidence().part(0, NORM)),
            output: board.is_none().then_some(normalized),
            woven: board.map(|_| normalized),
            positions,
            trust,
            control,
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
            let ctx = with_ctx_stamp.then(|| {
                let n = rows as u64;
                ContextStamp {
                    kept: temp.part(64, 4),
                    positions: temp.part(17152, n * 8),
                    angles: temp.part(50176, n * 256),
                    arrived: temp.part(512, 22 * 3 * 4),
                }
            });
            out.push(
                draft::SparkSiftConfirm {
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
                    meta,
                    report: d.report,
                    following: d.next,
                    noise: d.noise,
                    ctx_kept: ctx.map(|c| c.kept),
                    ctx_positions: ctx.map(|c| c.positions),
                    ctx_angles: ctx.map(|c| c.angles),
                    ctx_arrived: ctx.map(|c| c.arrived),
                }
                .into(),
            );
            return ctx;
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
            return None;
        }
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
    None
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
                        dice,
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
                    false,
                );
                spark_logits(
                    &mut out,
                    Draw::Chain(
                        draft::Markov {
                            meta: next,
                            dice,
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
                    false,
                );
                model::audit(&out, &known).unwrap();
                let mut bad = out;
                bad.remove(2);
                assert!(
                    model::audit(&bad, &known).is_err(),
                    "chain read an uncommitted prefix"
                );
            }
        }
    }

    /// On a pack without served planes (`Arrays::Published`, e.g. 8-card resident `Choices::mia`),
    /// `Share` writes temperature and seed into `m.dice`, and both `draft::Verify` and
    /// `draft::Markov` must read `m.dice` so sampled requests do not fall back to greedy.
    #[test]
    fn finding_2_published_path_ignores_sampling_dice() {
        use model::{Family, Letter, Part, Wishes};
        use units::{ChatNo, PieceNo, Pos, RoundNo, Rows, SlotNo};
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = crate::DeepSeek::with_choices(
            root.at("config").object().unwrap(),
            8,
            &pack::deepseek::Choices::mia(),
        )
        .unwrap();
        let mut fit = family
            .fit(44 << 30, &Wishes { longest: Some(Pos(16_384)), chats: Some(1), ..Wishes::default() })
            .unwrap();
        let part = &mut fit.parts[4];
        assert!(part.m.fast.is_none(), "published resident path has no served planes");
        let draw = desk::Draw::new(1.0, 1.0, 0, 0.0, 42).unwrap();
        let order = desk::Order::Write {
            piece: PieceNo(1),
            rounds: vec![desk::Round {
                words: vec![Word(100), Word(101), Word(102)],
                parents: vec![],
                no: RoundNo(1),
                chat: ChatNo(1),
                slot: SlotNo(0),
                from: Pos(10),
                rows: Rows(3),
                draw,
                scores: vec![],
                pages: Default::default(),
                beside_prompt: false,
                copies_on: false,
            }],
        };
        let mut room = vec![0u8; part.plan().letter as usize];
        let mut letter = Letter::new(&mut room);
        let shape = part.letter(&order, &mut letter);
        let dice = part.m.dice;
        let wrote_dice = letter
            .parts()
            .iter()
            .any(|(spot, _)| spot.on == dice.on && spot.at <= dice.at && spot.end() >= dice.end());
        assert!(wrote_dice, "Share::letter accepted Draw::Sampled and wrote m.dice");
        let steps = part.steps(&shape);
        part.plan().audit(&steps).unwrap();
        let dice_readers: Vec<_> = steps
            .iter()
            .filter_map(|step| {
                let (door, all) = crate::strangers::touches(step);
                let reads = all.into_iter().any(|(how, _, spot)| {
                    matches!(how, doors::Use::In | doors::Use::InOut)
                        && spot.on == dice.on
                        && spot.at < dice.end()
                        && spot.end() > dice.at
                });
                reads.then_some(door)
            })
            .collect();
        assert_eq!(
            dice_readers,
            ["draft_verify", "draft_markov"],
            "both draft_verify and draft_markov on the published path must read m.dice",
        );
    }
}
