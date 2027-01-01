// SPDX-License-Identifier: Apache-2.0
use crate::family::{Fast, Multi, Reading};
use crate::round::{Pass, bytes};
use doors::attention;
use model::{Spot, Step};

#[derive(Clone, Copy)]
pub(crate) struct Board {
    pub split: [Spot; 4],
    /// How far the blocks of `latent_queries` are. Zero between two launches.
    pub asks: Spot,
    pub search: [Spot; 4],
}
impl Pass<'_> {
    pub(crate) fn attend(&self, i: usize, out: &mut Vec<Step>) {
        self.attend_on(i, out, self.m.fast.as_ref().map(|f| f.board));
    }
    pub(crate) fn attend_on(&self, i: usize, out: &mut Vec<Step>, board: Option<Board>) {
        let Self { m, r, v } = *self;
        let draft = i >= 40;
        let rows = if draft { 5 } else { r.rows };
        let meta = if draft { m.next } else { m.meta };
        let slot = &m.slots[r.slot];
        let w = |name| m.span(&format!("{i}.{name}"));
        let owner = match i {
            2..20 => Some(2 + 6 * ((i - 2) / 6)),
            20..40 => Some(20),
            _ => None,
        };
        let indexed = owner.is_some();
        let ratio = if (2..20).contains(&i) { 2 } else { 1 };
        let groups = m.cap.div_ceil(ratio as u32) as i32;
        let board = board.filter(|_| rows <= 6);
        let rank = (m.rank.index() % 4) as i32;
        let status = m.boxes[rank as usize].part(0, 4);
        let matrix = w(if board.is_some() {
            "six.latent"
        } else {
            "latent"
        });
        let latent = attention::Latent {
            rows,
            span: bytes(matrix),
            indexed: i32::from(indexed),
            meta,
            matrix,
            hidden: m.hidden,
            low: m.low,
            query: m.q,
            window: m.window,
        };
        let small = !draft && rows <= 6;
        if let Some(board) = board {
            out.extend(ask(rank, &board, latent, status).into_iter().map(Step::Run));
        } else {
            out.push(if small {
                raw(latent).into()
            } else {
                latent.into()
            });
        }
        if let Some(source) = owner {
            let cache = slot.cache[&source];
            if i == source {
                let matrix = w(if board.is_some() {
                    "six.compress"
                } else {
                    "compress"
                });
                let c = attention::Compress {
                    rows,
                    span: bytes(matrix),
                    ratio,
                    groups,
                    meta,
                    matrix,
                    hidden: m.hidden,
                    temp: m.temp,
                    tails: slot.tails.get(&i).copied(),
                    cache,
                };
                out.extend(compress(c, status).into_iter().map(Step::Run));
            }
            if i == source || (i > 20 && i.is_multiple_of(4)) {
                let matrix = w(if board.is_some() { "six.index" } else { "index" });
                let level = match i.cmp(&20) {
                    std::cmp::Ordering::Less => 0,
                    std::cmp::Ordering::Equal => 1,
                    std::cmp::Ordering::Greater => 2,
                };
                let index = attention::Select {
                    rows,
                    span: bytes(matrix),
                    ratio,
                    groups,
                    level,
                    meta,
                    matrix,
                    hidden: m.hidden,
                    low: m.low,
                    cache,
                    blocks: (i >= 20).then_some(v.blocks),
                    chosen: v.chosen,
                    temp: m.temp,
                };
                let calls = match board {
                    // Layer 20 also needs the whole table of scores on each
                    // rank to retain the same 2048 blocks for later layers.
                    Some(board) => search_four(rank, board.search, m.boxes, index),
                    _ => search(index, status),
                };
                out.extend(calls.into_iter().map(Step::Run));
            }
        }
        let matrix = w(if board.is_some() { "six.out" } else { "out" });
        let read = attention::Attend {
            rows,
            span: bytes(matrix),
            groups,
            draft: i32::from(draft),
            meta,
            matrix,
            query: m.q,
            window: m.window,
            ring: slot.rings[&i],
            cache: owner.map(|k| slot.cache[&k]),
            chosen: indexed.then_some(v.chosen),
            temp: m.temp,
            partial: m.result,
        };
        if let Some(f) = m.fast.as_ref().filter(|_| board.is_some()) {
            out.extend(round_read(read, ratio, latent.matrix, &f.reading, status).into_iter().map(Step::Run));
        } else if small {
            out.extend(quick(read, ratio, status).into_iter().map(Step::Run));
        } else {
            out.push(read.into());
        }
    }

    /// Multi-chat attention for `chats` (`2..=4` chats, total `rows <= 8`): shared 8-row Q/KV & O projections,
    /// per-chat KV compress, index search, and attention read on contiguous row slices.
    pub(crate) fn attend_eight(&self, f: &Fast, multi: &Multi, chats: &[(usize, i32)], head_base: usize, i: usize, out: &mut Vec<Step>) {
        let Self { m, r, v } = *self;
        let rows = r.rows;
        let rank = (m.rank.index() % 4) as i32;
        let status = m.boxes[rank as usize].part(0, 4);
        let w = |name: &str| m.span(&format!("{i}.{name}"));
        let owner = match i {
            2..20 => Some(2 + 6 * ((i - 2) / 6)),
            20..40 => Some(20),
            _ => None,
        };
        let indexed = owner.is_some();
        let ratio = if (2..20).contains(&i) { 2 } else { 1 };
        let groups = m.cap.div_ceil(ratio as u32) as i32;

        // Shared Q/KV projection for all R <= 8 rows.
        let latent_w = w("six.latent");
        assert_eq!(latent_w.bytes, LATENT);
        let (q_codes, q_high, q_scale) = q5(latent_w.from(K_NORM + 2048), 8192, 1280);
        let [box0, box1, box2, box3] = multi.split;
        out.push(
            attention::EightSplit {
                status,
                rows,
                rank,
                hidden: m.hidden,
                qa: latent_w.part(0, QA),
                qa_scale: latent_w.part(QA, QA / 8),
                kv: latent_w.part(KV_AT, KV),
                kv_scale: latent_w.part(KV_AT + KV, KV / 8),
                norm: latent_w.part(Q_NORM, 5120),
                box0,
                box1,
                box2,
                box3,
                low: m.low,
                raw: multi.window.part(0, 8 * 1024),
            }
            .into(),
        );
        out.push(
            attention::EightQuery {
                hidden: m.low,
                codes0: q_codes,
                high0: q_high,
                scale0: q_scale,
                output: multi.q.part(0, 8 * 16384),
            }
            .into(),
        );

        // Per-chat KV compress on compressor owner layers, then single-launch search and attention across all chats.
        let norm = latent_w.part(K_NORM, 2048);
        let same_slot = chats.len() == 2 && chats[0].0 == chats[1].0;
        let out_w = w("six.out");
        let sink = out_w.part(0, 64);
        let mut counts = [0i32; 4];
        let mut metas = [None; 4];
        let mut rings = [None; 4];
        let mut positions = [None; 4];
        let mut valids = [None; 4];
        let mut angles = [None; 4];
        let mut caches = [None; 4];
        let mut tails = [None; 4];
        for (c, &(slot_idx, rc)) in chats.iter().enumerate() {
            let slot = &m.slots[slot_idx];
            let meta = m.chat_meta(head_base + c);
            metas[c] = Some(meta);
            if let Some(source) = owner {
                caches[c] = Some(slot.cache[&source]);
                if i == source {
                    tails[c] = slot.tails.get(&i).copied();
                }
            }
            let [p, val, ang] = multi.clock(c, indexed);
            counts[c] = rc;
            rings[c] = Some(slot.rings[&i]);
            positions[c] = Some(p);
            valids[c] = Some(val);
            angles[c] = Some(ang);
        }
        if owner == Some(i) {
            let matrix = w("six.compress");
            if same_slot {
                let comp = attention::Compress {
                    rows,
                    span: bytes(matrix),
                    ratio,
                    groups,
                    meta: metas[0].expect("wide-single meta"),
                    matrix,
                    hidden: m.hidden.part(0, rows as u64 * 10240),
                    temp: m.temp,
                    tails: tails[0],
                    cache: caches[0].expect("wide-single cache"),
                };
                out.extend(compress(comp, status).into_iter().map(Step::Run));
            } else {
                out.extend(
                    compress_eight(
                        rows,
                        counts,
                        ratio,
                        groups,
                        metas,
                        matrix,
                        m.hidden.part(0, rows as u64 * 10240),
                        m.temp,
                        tails,
                        caches,
                        status,
                    )
                    .into_iter()
                    .map(Step::Run),
                );
            }
        }

        let r_u64 = rows as u64;
        if let Some(source) = owner
            && (i == source || (i > 20 && i.is_multiple_of(4)))
        {
            let level = match i.cmp(&20) {
                std::cmp::Ordering::Less => 0,
                std::cmp::Ordering::Equal => 1,
                std::cmp::Ordering::Greater => 2,
            };
            let narrow = level == 2;
            let search_groups = if narrow { groups.min(16384) } else { groups };
            let pitch = (search_groups as u64).next_multiple_of(512);
            let boxes = f.board.search.map(|b| b.part(0, 16 * pitch));
            let mails = f.board.search.map(|b| b.part(b.bytes - 262400, 262272));
            let [box0, box1, box2, box3] = boxes;
            let [mail0, mail1, mail2, mail3] = mails;
            let tables = m.boxes.map(|s| s.part(256, 4 * pitch));
            let [table0, table1, table2, table3] = tables;
            let s_pos = m.temp.part(0, 64);
            let s_val = m.temp.part(256, 8);
            let s_stats = m.temp.part(512, 32);
            let s_query = m.temp.part(768, 8 * 8 * 128 * 2);
            let s_weights = m.temp.part(17152, 8 * 8 * 2);
            let s_counts = m.temp.part(17408, 16392 * 4);
            let s_sums = m.temp.part(83200, 4 * pitch);
            let index_w = w("six.index");
            let blocks_narrow = narrow.then(|| v.blocks.part(0, r_u64 * 8192));
            let chosen_out = v.chosen.part(0, r_u64 * 2048);

            out.push(
                attention::EightIndexAsk {
                    rows,
                    counts,
                    narrow,
                    meta0: metas[0].expect("first chat meta"),
                    meta1: metas[1],
                    meta2: metas[2],
                    meta3: metas[3],
                    low: m.low.part(0, r_u64 * 2560),
                    matrix: index_w.part(0, 1024 * 1280 * 2),
                    hidden: m.hidden.part(0, r_u64 * 10240),
                    project: index_w.from(1024 * 1280 * 2),
                    positions: s_pos,
                    valid: s_val,
                    stats: s_stats,
                    query: s_query,
                    weights: s_weights,
                }
                .into(),
            );
            out.push(
                attention::EightSeekMixed {
                    status,
                    rank,
                    rows,
                    counts_chat: counts,
                    groups: search_groups,
                    ratio,
                    positions: s_pos,
                    valid: s_val,
                    query: s_query,
                    weights: s_weights,
                    capacity: groups,
                    cache0: caches[0].expect("first chat cache"),
                    cache1: caches[1],
                    cache2: caches[2],
                    cache3: caches[3],
                    blocks: blocks_narrow,
                    box0,
                    box1,
                    box2,
                    box3,
                    stats: s_stats,
                    counts: s_counts,
                }
                .into(),
            );
            out.push(
                attention::EightContend {
                    status,
                    rank,
                    rows,
                    counts_chat: counts,
                    groups: search_groups,
                    ratio,
                    positions: s_pos,
                    valid: s_val,
                    inbox: boxes[rank as usize],
                    counts: s_counts,
                    sums: s_sums,
                    table0: (level == 1).then_some(table0),
                    table1: (level == 1).then_some(table1),
                    table2: (level == 1).then_some(table2),
                    table3: (level == 1).then_some(table3),
                    mail0,
                    mail1,
                    mail2,
                    mail3,
                }
                .into(),
            );
            out.push(if search_groups <= 524800 {
                attention::EightBest {
                    status,
                    rows,
                    groups: search_groups,
                    ratio,
                    positions: s_pos,
                    valid: s_val,
                    blocks: blocks_narrow,
                    mail: mails[rank as usize],
                    chosen: chosen_out,
                }
                .into()
            } else {
                attention::EightWide {
                    status,
                    rows,
                    groups: search_groups,
                    ratio,
                    positions: s_pos,
                    valid: s_val,
                    blocks: blocks_narrow,
                    mail: mails[rank as usize],
                    chosen: chosen_out,
                }
                .into()
            });
            if level == 1 {
                out.push(
                    attention::EightShort {
                        rows,
                        groups: search_groups,
                        positions: s_pos,
                        valid: s_val,
                        fours: tables[rank as usize],
                        blocks: v.blocks.part(0, r_u64 * 8192),
                    }
                    .into(),
                );
            }
        }

        // Wide-single (7..8 rows of one chat split as [6, rows - 6]) shares one ring across both slices,
        // so slice 0 must publish ring[P..P+5] before slice 1 reads it: run LatentMixed/LatentNear per slice.
        // Multi-chat (2..=4 distinct chats) has disjoint rings and runs in one EightMixed/EightNear launch.
        if same_slot {
            if owner.is_some() && rows < 12 {
                let pad = (12 - r_u64) * 2048;
                out.push(Step::Copy {
                    to: v.chosen.part(r_u64 * 2048, pad),
                    from: multi.nothing.part(0, pad),
                });
            }
            let &Reading { scores, taken, made, .. } = &f.reading;
            let mut slice_off = 0u64;
            for (c, &(slot_idx, rc)) in chats.iter().enumerate() {
                let slot = &m.slots[slot_idx];
                let [pos, val, ang] = multi.clock(c, indexed);
                let output = multi.seen.part(slice_off * 16384, 6 * 16384);
                let query = multi.q.part(slice_off * 16384, 6 * 16384);
                let raw = multi.window.part(slice_off * 1024, 6144);
                let ring = slot.rings[&i];
                out.push(if let Some(source) = owner {
                    attention::LatentMixed {
                        status,
                        query,
                        raw,
                        norm,
                        ring,
                        positions: pos,
                        valid: val,
                        sink,
                        angles: ang,
                        groups,
                        ratio,
                        chosen: v.chosen.part(slice_off * 2048, 6 * 2048),
                        cache: slot.cache[&source],
                        scores,
                        taken,
                        made,
                        output,
                        late: 0,
                        sums: None,
                        half: None,
                        pre: None,
                        mix: None,
                    }
                    .into()
                } else {
                    attention::LatentNear {
                        status,
                        query,
                        raw,
                        norm,
                        ring,
                        positions: pos,
                        valid: val,
                        sink,
                        angles: ang,
                        output,
                        late: 0,
                        sums: None,
                        half: None,
                        pre: None,
                        mix: None,
                    }
                    .into()
                });
                slice_off += rc as u64;
            }
        } else {
            let query = multi.q.part(0, r_u64 * 16384);
            let raw = multi.window.part(0, r_u64 * 1024);
            let output = multi.seen.part(0, 8 * 16384);
            out.push(if owner.is_some() {
                attention::EightMixed {
                    status,
                    rows,
                    counts,
                    groups,
                    ratio,
                    query,
                    raw,
                    norm,
                    sink,
                    chosen: v.chosen.part(0, r_u64 * 2048),
                    ring0: rings[0].expect("first chat ring"),
                    ring1: rings[1],
                    ring2: rings[2],
                    ring3: rings[3],
                    positions0: positions[0].expect("first chat positions"),
                    positions1: positions[1],
                    positions2: positions[2],
                    positions3: positions[3],
                    valid0: valids[0].expect("first chat valid"),
                    valid1: valids[1],
                    valid2: valids[2],
                    valid3: valids[3],
                    angles0: angles[0].expect("first chat angles"),
                    angles1: angles[1],
                    angles2: angles[2],
                    angles3: angles[3],
                    cache0: caches[0].expect("first chat cache"),
                    cache1: caches[1],
                    cache2: caches[2],
                    cache3: caches[3],
                    scores: multi.attn_scores,
                    taken: multi.attn_taken,
                    zero: multi.zero,
                    output,
                }
                .into()
            } else {
                attention::EightNear {
                    status,
                    rows,
                    counts,
                    query,
                    raw,
                    norm,
                    sink,
                    ring0: rings[0].expect("first chat ring"),
                    ring1: rings[1],
                    ring2: rings[2],
                    ring3: rings[3],
                    positions0: positions[0].expect("first chat positions"),
                    positions1: positions[1],
                    positions2: positions[2],
                    positions3: positions[3],
                    valid0: valids[0].expect("first chat valid"),
                    valid1: valids[1],
                    valid2: valids[2],
                    valid3: valids[3],
                    angles0: angles[0].expect("first chat angles"),
                    angles1: angles[1],
                    angles2: angles[2],
                    angles3: angles[3],
                    output,
                }
                .into()
            });
        }

        // Shared 8-row O-projection, with hyper-connection coefficients for all R rows riding on block 64
        // (16 of 80 V100 SMs are otherwise idle during the 64-block groups launch; nothing reads pre/mix or
        // writes sums/pre/mix until the settle behind EightBack).
        let [(codes0, high0, scale0), (codes1, high1, scale1), (bc0, bh0, bs0)] = outputs(out_w);
        let mid = m.temp.part(0, 8 * 2048 * 2);
        out.push(
            attention::EightGroups {
                rows,
                hidden: multi.seen.part(0, rows as u64 * 16384),
                codes0,
                high0,
                scale0,
                codes1,
                high1,
                scale1,
                output: mid,
                late: rows,
                sums: Some(multi.sums),
                half: Some(w("attn")),
                pre: Some(v.pre),
                mix: Some(m.mix),
            }
            .into(),
        );
        out.push(
            attention::EightBack {
                hidden: mid,
                codes0: bc0,
                high0: bh0,
                scale0: bs0,
                output: m.result,
            }
            .into(),
        );
    }
}

/// Search a native stripe with all four local eight-head partitions.
/// The final merge writes six rows, including -1 padding after the tail.
pub fn search(d: attention::Select, status: Spot) -> Vec<doors::Launch> {
    assert!((1..=4092).contains(&d.rows));
    (0..d.rows)
        .step_by(6)
        .flat_map(|first| {
            let at = first as u64;
            search_tile(
                first,
                status,
                attention::Select {
                    rows: (d.rows - first).min(6),
                    hidden: d.hidden.from(at * 10240),
                    low: d.low.from(at * 2560),
                    chosen: d.chosen.from(at * 2048),
                    blocks: d.blocks.map(|s| s.from(at * 8192)),
                    ..d
                },
            )
        })
        .collect()
}

fn search_tile(first: i32, status: Spot, d: attention::Select) -> Vec<doors::Launch> {
    use attention::*;
    assert!((1..=6).contains(&d.rows));
    let rows = d.rows;
    let capacity = d.groups;
    let ratio = d.ratio;
    let narrow = d.level == 2;
    let groups = if narrow {
        capacity.min(16384)
    } else {
        capacity
    };
    let stride = (groups + 511) / 512 * 512;
    let pitch = stride as u64;
    let mut used = 0u64;
    let mut take = |bytes: u64| {
        let s = d.temp.part(used, bytes);
        used += bytes.next_multiple_of(256);
        s
    };
    let positions = take(48);
    let valid = take(6);
    let query = take(6 * 4096 * 2);
    let weights = take(6 * 32 * 2);
    let stats = take(32);
    let temp = take(6 * 8192 * 4);
    let parts = take(4 * 6 * pitch * 2);
    let counts = take(4 * 12294 * 4);
    let sums = take(6 * pitch * 2);
    let mail = take(196704);
    let scores = (d.level == 1).then(|| take(6 * pitch * 2));
    let chosen = d.chosen;
    let mut calls = vec![
        LatentFrame {
            rows,
            first,
            span: d.span,
            narrow,
            meta: d.meta,
            matrix: d.matrix,
            hidden: d.hidden,
            low: d.low,
            positions,
            valid,
            query,
            weights,
            temp,
            stats,
        }
        .into(),
        LatentScan {
            status,
            groups,
            ratio,
            capacity,
            positions,
            valid,
            query,
            weights,
            cache: d.cache,
            blocks: if narrow { d.blocks } else { None },
            parts,
            counts,
            stats,
            mail,
        }
        .into(),
        LatentSum {
            groups,
            ratio,
            positions,
            valid,
            parts,
            counts,
            sums,
            scores,
        }
        .into(),
        LatentPost {
            groups,
            ratio,
            positions,
            valid,
            sums,
            counts,
            mail,
        }
        .into(),
        if groups <= 524800 {
            LatentBest {
                status,
                groups,
                ratio,
                positions,
                valid,
                mail,
                chosen,
            }
            .into()
        } else {
            LatentWide {
                status,
                groups,
                ratio,
                positions,
                valid,
                mail,
                chosen,
            }
            .into()
        },
    ];
    if let Some(scores) = scores {
        let blocks = d.blocks.expect("layer 20 blocks");
        let peaks = take(6 * pitch / 8 * 2);
        calls.push(
            LatentBlocks {
                rows,
                groups,
                stride,
                positions,
                valid,
                scores,
                blocks,
                peaks,
            }
            .into(),
        );
    }
    if narrow {
        calls.push(
            LatentRemap {
                rows,
                blocks: d.blocks.expect("retained layer 20 blocks"),
                chosen,
            }
            .into(),
        );
    }
    calls
}

/// Native projection leaves the new window unturned. The final two KiB
/// after the six raw keys hold the expanded BF16 key norm.
pub fn raw(d: attention::Latent) -> attention::LatentRaw {
    attention::LatentRaw {
        rows: d.rows,
        span: d.span,
        matrix: d.matrix,
        hidden: d.hidden,
        low: d.low,
        query: d.query,
        raw: d.window.part(0, 6144),
        norm: d.window.part(6144, 2048),
    }
}

/// Read before the two output projections. The scratch here is reused
/// after the compressor and index, including when another layer made the picks.
pub fn quick(d: attention::Attend, ratio: i32, status: Spot) -> Vec<doors::Launch> {
    read_tile(d, ratio, None, Tile::of(d.temp, d.meta, d.rows, 0, d.cache.is_some()), status)
}

/// Whether a round's query goes through both its projections in one launch, and a layer with an index has both output products in one launch with its reading. On a card
/// that has nothing else to do either is faster than two or three launches. In a round it is not, for there neither the weights nor the program's own text lie in the
/// second cache: behind 12 MB of other weights the query takes 43.9 us in one launch and 36.7 in two, the attention 55.7 in one and 53.2 in three (V100, 877 MHz), and
/// the clock lines of whole rounds say the same.
const TOGETHER: bool = false;

/// The reading of a round: its positions, turns and scoreboard were made where its board began.
fn round_read(d: attention::Attend, ratio: i32, latent: Spot, reading: &Reading, status: Spot) -> Vec<doors::Launch> {
    let [positions, valid, angles] = reading.clock(d.cache.is_some());
    let &Reading { scores, taken, made, seen, mid, laid, .. } = reading;
    let norm = latent.part(K_NORM, 2048);
    let Some(cache) = d.cache.filter(|_| TOGETHER) else {
        let tile = Tile { clock: None, positions, valid, angles, scores, taken, made, output: d.temp.part(255232, 98304) };
        return read_tile(d, ratio, Some(norm), tile, status);
    };
    let [(codes0, high0, scale0), (codes1, high1, scale1), (codes2, high2, scale2)] = outputs(d.matrix);
    let read = attention::LatentAttend {
        status,
        query: d.query,
        raw: d.window.part(0, 6144),
        norm,
        ring: d.ring,
        positions,
        valid,
        sink: d.matrix.part(0, 64),
        angles,
        groups: d.groups,
        ratio,
        chosen: d.chosen.expect("indexed keys"),
        cache,
        scores,
        taken,
        made,
        codes0,
        high0,
        scale0,
        codes1,
        high1,
        scale1,
        codes2,
        high2,
        scale2,
        seen,
        mid,
        laid,
        output: d.partial,
        late: 0,
        sums: None,
        half: None,
        pre: None,
        mix: None,
    };
    vec![read.into()]
}

/// The output planes behind the sink: of the first eight heads, of the other eight, and from both to the hidden width.
fn outputs(matrix: Spot) -> [(Spot, Spot, Spot); 3] {
    assert_eq!(matrix.bytes, OUT);
    const HEADS: u64 = 1024 * 4096 * 3 / 4;
    [q5(matrix.from(256), 1024, 4096), q5(matrix.from(256 + HEADS), 1024, 4096), q5(matrix.from(256 + 2 * HEADS), 5120, 2048)]
}

/// Where the reading of six rows has its positions and its scratch.
struct Tile {
    clock: Option<doors::Launch>,
    positions: Spot,
    valid: Spot,
    angles: Spot,
    scores: Spot,
    taken: Spot,
    made: Spot,
    output: Spot,
}
impl Tile {
    /// All of it in `temp`, and made anew for these rows.
    fn of(temp: Spot, meta: Spot, rows: i32, first: i32, indexed: bool) -> Self {
        let (positions, valid, angles) = (temp.part(0, 48), temp.part(256, 6), temp.part(512, 1536));
        let (scores, taken, made) = (temp.part(2048, 245760), temp.part(247808, 192), temp.part(248064, 7168));
        let [clears, takes, zeros] = [scores, taken, made].map(|s| indexed.then_some(s));
        let clock = attention::LatentClock { first, rows, meta, indexed, positions, valid, angles, scores: clears, taken: takes, made: zeros };
        Self { clock: Some(clock.into()), positions, valid, angles, scores, taken, made, output: temp.part(255232, 98304) }
    }
}

fn read_tile(d: attention::Attend, ratio: i32, k_norm: Option<Spot>, tile: Tile, status: Spot) -> Vec<doors::Launch> {
    use attention::*;
    let rows = d.rows;
    let Tile { clock, positions, valid, angles, scores, taken, made, output } = tile;
    let query = d.query;
    let ring = d.ring;
    let raw = d.window.part(0, 6144);
    let norm = k_norm.unwrap_or_else(|| d.window.part(6144, 2048));
    let sink = d.matrix.part(0, 64);
    let mut calls: Vec<doors::Launch> = clock.into_iter().collect();
    calls.push(
        if let Some(cache) = d.cache {
            LatentMixed {
                status,
                query,
                raw,
                norm,
                ring,
                positions,
                valid,
                sink,
                angles,
                groups: d.groups,
                ratio,
                chosen: d.chosen.expect("indexed keys"),
                cache,
                scores,
                taken,
                made,
                output,
                late: 0,
                sums: None,
                half: None,
                pre: None,
                mix: None,
            }
            .into()
        } else {
            LatentNear {
                status,
                query,
                raw,
                norm,
                ring,
                positions,
                valid,
                sink,
                angles,
                output,
                late: 0,
                sums: None,
                half: None,
                pre: None,
                mix: None,
            }
            .into()
        },
    );
    if k_norm.is_none() {
        calls.push(
            LatentFinish {
                rows,
                span: d.span,
                matrix: d.matrix,
                seen: output,
                temp: d.temp.from(353536),
                partial: d.partial,
            }
            .into(),
        );
    } else {
        let [(codes0, high0, scale0), (codes1, high1, scale1), back] = outputs(d.matrix);
        let mid = d.temp.part(353536, 6 * 2048 * 2);
        calls.push(
            LatentGroups {
                hidden: output,
                codes0,
                high0,
                scale0,
                codes1,
                high1,
                scale1,
                output: mid,
            }
            .into(),
        );
        let (codes0, high0, scale0) = back;
        calls.push(
            LatentBack {
                hidden: mid,
                codes0,
                high0,
                scale0,
                output: d.partial,
            }
            .into(),
        );
    }
    calls
}

// Q8_0 codes followed by two half scales per 32. Q5 planes store low
// nibbles, one bit per weight, then a half step and offset per 32.
const QA: u64 = 1280 * 5120;
const KV: u64 = 512 * 5120;
const KV_AT: u64 = QA + QA / 8;
const Q_NORM: u64 = KV_AT + KV + KV / 8;
const K_NORM: u64 = Q_NORM + 1280 * 4;
pub const LATENT: u64 = K_NORM + 512 * 4 + 8192 * 1280 * 3 / 4;
pub const OUT: u64 = 256 + (2048 * 4096 + 5120 * 2048) * 3 / 4;
fn q5(w: Spot, n: u64, k: u64) -> (Spot, Spot, Spot) {
    let p = n * k / 8;
    (w.part(0, 4 * p), w.part(4 * p, p), w.part(5 * p, p))
}

/// Run a complete Q8 stripe locally. A board split needs initialized peer boxes.
pub fn plane_queries(d: attention::Latent, temp: Spot, status: Spot) -> Vec<doors::Launch> {
    let w = d.matrix;
    assert_eq!(w.bytes, LATENT);
    let (codes0, high0, scale0) = q5(w.from(K_NORM + 2048), 8192, 1280);
    let mut calls = vec![];
    for first in (0..d.rows).step_by(6) {
        let at = first as u64;
        let low = d.low.from(at * 2560);
        calls.push(
            attention::LatentSolo {
                status,
                rows: (d.rows - first).min(6),
                hidden: d.hidden.from(at * 10240),
                qa: w.part(0, QA),
                qa_scale: w.part(QA, QA / 8),
                kv: w.part(KV_AT, KV),
                kv_scale: w.part(KV_AT + KV, KV / 8),
                norm: w.part(Q_NORM, 5120),
                work: temp.part(0, 21504),
                low,
                raw: d.window.from(at * 1024),
            }
            .into(),
        );
        calls.push(
            attention::LatentQuery {
                hidden: low,
                codes0,
                high0,
                scale0,
                output: d.query.from(at * 16384),
            }
            .into(),
        );
    }
    calls
}

/// Publish each tile only after it has read its predecessors. Buffers have
/// space for six rows on write and 4092 on read, both exact tile multiples.
pub fn plane_read(
    d: attention::Attend,
    ratio: i32,
    latent: Spot,
    status: Spot,
) -> Vec<doors::Launch> {
    let mut calls = vec![];
    for first in (0..d.rows).step_by(6) {
        let at = first as u64;
        let rows = (d.rows - first).min(6);
        calls.extend(read_tile(
            attention::Attend {
                rows,
                query: d.query.from(at * 16384),
                window: d.window.from(at * 1024),
                chosen: d.chosen.map(|s| s.from(at * 2048)),
                partial: d.partial.from(at * 10240),
                ..d
            },
            ratio,
            Some(latent.part(K_NORM, 2048)),
            Tile::of(d.temp, d.meta, rows, first, d.cache.is_some()),
            status,
        ));
    }
    calls
}

// The compressor's matrix carries Wkv (and Wgate for pairs), the two norms, then Wk.
const KEY_EXTRA: u64 = (512 + 128 + 128 * 512) * 4;
pub const KEYS: u64 = 2 * KV * 2 + KEY_EXTRA;
#[allow(clippy::too_many_arguments)]
fn compress_eight(
    rows: i32,
    counts: [i32; 4],
    ratio: i32,
    groups: i32,
    metas: [Option<Spot>; 4],
    matrix: Spot,
    hidden: Spot,
    temp: Spot,
    tails: [Option<Spot>; 4],
    caches: [Option<Spot>; 4],
    status: Spot,
) -> Vec<doors::Launch> {
    use attention::*;
    let pair = ratio == 2;
    let split = if pair { 2 * KV * 2 } else { KV * 2 };
    if matrix.bytes != split + KEY_EXTRA {
        let mut out = Vec::new();
        let mut off = 0u64;
        for c in 0..4 {
            let rc = counts[c];
            if rc == 0 {
                continue;
            }
            out.extend(compress(
                Compress {
                    rows: rc,
                    span: bytes(matrix),
                    ratio,
                    groups,
                    meta: metas[c].expect("chat meta"),
                    matrix,
                    hidden: hidden.from(off * 10240),
                    temp,
                    tails: tails[c],
                    cache: caches[c].expect("chat cache"),
                },
                status,
            ));
            off += rc as u64;
        }
        return out;
    }
    let n = rows as u64;
    let mut used = 0u64;
    let mut take = |len: u64| {
        let spot = temp.part(used, len);
        used += len.next_multiple_of(256);
        spot
    };
    let state = take(n.div_ceil(6) * 26144);
    let positions = take(n * 8);
    let valid = take(n);
    let angles = take(4 * 9 * 64 * 4);
    let partial = pair.then(|| take(4 * 2 * 512 * 4));
    let compact = take(n * 1024);
    let turned = take(n * 256);
    let weights = matrix.part(0, split);
    let norm = matrix.part(split, 2048);
    let wk = matrix.part(split + 2048, 128 * 512 * 4);
    let key_norm = matrix.from(split + 2048 + 128 * 512 * 4);
    vec![if pair {
        EightCompressPair {
            status,
            rows,
            counts,
            groups,
            meta0: metas[0].expect("first chat meta"),
            meta1: metas[1],
            meta2: metas[2],
            meta3: metas[3],
            hidden,
            matrix: weights,
            norm,
            key_norm,
            wk,
            tails0: tails[0].expect("first chat tails"),
            tails1: tails[1],
            tails2: tails[2],
            tails3: tails[3],
            cache0: caches[0].expect("first chat cache"),
            cache1: caches[1],
            cache2: caches[2],
            cache3: caches[3],
            state,
            positions,
            valid,
            angles,
            partial: partial.expect("paired partial"),
            compact,
            turned,
        }
        .into()
    } else {
        EightCompressSingle {
            status,
            rows,
            counts,
            groups,
            meta0: metas[0].expect("first chat meta"),
            meta1: metas[1],
            meta2: metas[2],
            meta3: metas[3],
            hidden,
            matrix: weights,
            norm,
            key_norm,
            wk,
            cache0: caches[0].expect("first chat cache"),
            cache1: caches[1],
            cache2: caches[2],
            cache3: caches[3],
            state,
            positions,
            valid,
            angles,
            compact,
            turned,
        }
        .into()
    }]
}

pub fn compress(d: attention::Compress, status: Spot) -> Vec<doors::Launch> {
    use attention::*;
    let pair = d.ratio == 2;
    let split = if pair { 2 * KV * 2 } else { KV * 2 };
    if d.matrix.bytes != split + KEY_EXTRA {
        return vec![d.into()];
    }
    let rows = d.rows;
    let n = rows as u64;
    let mut used = 0;
    let mut take = |bytes: u64| {
        let spot = d.temp.part(used, bytes);
        used += bytes.next_multiple_of(256);
        spot
    };
    let state = take(n.div_ceil(6) * 26144);
    let positions = take(n * 8);
    let valid = take(n);
    let angles = take((n + 1) * 256);
    let partial = pair.then(|| take(4096));
    let tails = d.tails;
    let hidden = d.hidden;
    let matrix = d.matrix.part(0, split);
    let compact = take(n * 1024);
    let turned = take(n * 256);
    if rows <= 8 {
        return vec![if pair {
            LatentCompressPair {
                status,
                rows,
                groups: d.groups,
                meta: d.meta,
                hidden,
                matrix,
                norm: d.matrix.part(split, 2048),
                key_norm: d.matrix.from(split + 2048 + 128 * 512 * 4),
                wk: d.matrix.part(split + 2048, 128 * 512 * 4),
                tails: tails.expect("paired tails"),
                cache: d.cache,
                state,
                positions,
                valid,
                angles,
                partial: partial.expect("paired partial"),
                compact,
                turned,
            }
            .into()
        } else {
            LatentCompressSingle {
                status,
                rows,
                groups: d.groups,
                meta: d.meta,
                hidden,
                matrix,
                norm: d.matrix.part(split, 2048),
                key_norm: d.matrix.from(split + 2048 + 128 * 512 * 4),
                wk: d.matrix.part(split + 2048, 128 * 512 * 4),
                cache: d.cache,
                state,
                positions,
                valid,
                angles,
                compact,
                turned,
            }
            .into()
        }];
    }
    vec![
        LatentReset {
            status,
            rows,
            meta: d.meta,
            state,
            positions,
            valid,
            angles,
            partial,
            tails,
        }
        .into(),
        if pair {
            LatentPair {
                rows,
                hidden,
                matrix,
                state,
            }
            .into()
        } else {
            LatentSingle {
                rows,
                hidden,
                matrix,
                state,
            }
            .into()
        },
        LatentAppend {
            status,
            rows,
            groups: d.groups,
            ratio: d.ratio,
            state,
            positions,
            valid,
            angles,
            norm: d.matrix.part(split, 2048),
            key_norm: d.matrix.from(split + 2048 + 128 * 512 * 4),
            wk: d.matrix.part(split + 2048, 128 * 512 * 4),
            partial,
            tails,
            cache: d.cache,
            compact,
            turned,
        }
        .into(),
    ]
}

/// The two projections of a round's queries, the first one over a board's four cards.
fn ask(rank: i32, board: &Board, d: attention::Latent, status: Spot) -> Vec<doors::Launch> {
    if TOGETHER {
        return vec![queries(rank, board, d, status)];
    }
    let w = d.matrix;
    assert_eq!(w.bytes, LATENT);
    let (codes0, high0, scale0) = q5(w.from(K_NORM + 2048), 8192, 1280);
    let [box0, box1, box2, box3] = board.split;
    vec![
        attention::LatentSplit {
            status,
            rows: d.rows,
            rank,
            hidden: d.hidden,
            qa: w.part(0, QA),
            qa_scale: w.part(QA, QA / 8),
            kv: w.part(KV_AT, KV),
            kv_scale: w.part(KV_AT + KV, KV / 8),
            norm: w.part(Q_NORM, 5120),
            box0,
            box1,
            box2,
            box3,
            low: d.low,
            raw: d.window,
        }
        .into(),
        attention::LatentQuery { hidden: d.low, codes0, high0, scale0, output: d.query }.into(),
    ]
}

/// Both projections in one launch.
fn queries(rank: i32, board: &Board, d: attention::Latent, status: Spot) -> doors::Launch {
    let w = d.matrix;
    assert_eq!(w.bytes, LATENT);
    let (codes0, high0, scale0) = q5(w.from(K_NORM + 2048), 8192, 1280);
    let [box0, box1, box2, box3] = board.split;
    attention::LatentQueries {
        status,
        rows: d.rows,
        rank,
        hidden: d.hidden,
        qa: w.part(0, QA),
        qa_scale: w.part(QA, QA / 8),
        kv: w.part(KV_AT, KV),
        kv_scale: w.part(KV_AT + KV, KV / 8),
        norm: w.part(Q_NORM, 5120),
        codes0,
        high0,
        scale0,
        box0,
        box1,
        box2,
        box3,
        work: board.asks,
        low: d.low,
        raw: d.window,
        output: d.query,
    }
    .into()
}

fn search_four(
    rank: i32,
    banks: [Spot; 4],
    payload: [Spot; 4],
    d: attention::Select,
) -> Vec<doors::Launch> {
    use attention::*;
    let narrow = d.level == 2;
    let rows = d.rows;
    let capacity = d.groups;
    let groups = if narrow {
        capacity.min(16384)
    } else {
        capacity
    };
    let ratio = d.ratio;
    let pitch = (groups as u64).next_multiple_of(512);
    let boxes = banks.map(|b| b.part(0, 12 * pitch));
    let mails = banks.map(|b| b.part(b.bytes - 196864, 196704));
    let [box0, box1, box2, box3] = boxes;
    let [mail0, mail1, mail2, mail3] = mails;
    let mail = mails[rank as usize];
    let positions = d.temp.part(0, 48);
    let valid = d.temp.part(256, 6);
    let stats = d.temp.part(2048, 32);
    let query = d.temp.part(2304, 12288);
    let weights = d.temp.part(14592, 96);
    let counts = d.temp.part(14848, 12294 * 4);
    let sums = d.temp.part(64256, 3 * pitch);
    // Prompt sum uses this payload only on passes wider than six. Across
    // short calls the layer's carry separates readers from the next writers.
    // Leave the epoch and fault header intact.
    let tables = payload.map(|s| s.part(256, 3 * pitch));
    let [table0, table1, table2, table3] = tables;
    let status = payload[rank as usize].part(0, 4);
    let chosen = d.chosen;
    let mut calls = vec![
        LatentRoundAsk {
            rows,
            narrow,
            meta: d.meta,
            low: d.low,
            matrix: d.matrix.part(0, 1024 * 1280 * 2),
            hidden: d.hidden,
            project: d.matrix.from(1024 * 1280 * 2),
            positions,
            valid,
            stats,
            query,
            weights,
        }
        .into(),
        LatentSeekMixed {
            status,
            rank,
            groups,
            ratio,
            positions,
            valid,
            query,
            weights,
            capacity,
            cache: d.cache,
            blocks: if narrow { d.blocks } else { None },
            box0,
            box1,
            box2,
            box3,
            stats,
            counts,
        }
        .into(),
    ];
    if !narrow {
        let share = d.level == 1;
        calls.push(
            LatentContend {
                status,
                rank,
                groups,
                ratio,
                positions,
                valid,
                inbox: boxes[rank as usize],
                counts,
                sums,
                mail0,
                mail1,
                mail2,
                mail3,
                table0: share.then_some(table0),
                table1: share.then_some(table1),
                table2: share.then_some(table2),
                table3: share.then_some(table3),
            }
            .into(),
        );
    } else {
        calls.push(
            LatentOwn {
                status,
                rank,
                groups,
                ratio,
                positions,
                valid,
                inbox: boxes[rank as usize],
                counts,
                sums,
            }
            .into(),
        );
        calls.push(
            LatentSend {
                rank,
                groups,
                ratio,
                told: false,
                positions,
                valid,
                sums,
                counts,
                mail0,
                mail1,
                mail2,
                mail3,
            }
            .into(),
        );
    }
    calls.push(
        if narrow {
            LatentBestRemap {
                status,
                rows,
                groups,
                ratio,
                positions,
                valid,
                mail,
                blocks: d.blocks.expect("layer 20 blocks"),
                chosen,
            }
            .into()
        } else if groups <= 524800 {
            LatentBest {
                status,
                groups,
                ratio,
                positions,
                valid,
                mail,
                chosen,
            }
            .into()
        } else {
            LatentWide {
                status,
                groups,
                ratio,
                positions,
                valid,
                mail,
                chosen,
            }
            .into()
        },
    );
    if d.level == 1 {
        calls.push(
            LatentShort {
                rows,
                groups,
                positions,
                valid,
                fours: tables[rank as usize],
                blocks: d.blocks.expect("layer 20 winners"),
            }
            .into(),
        );
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_rank_search() {
        for rows in 1..=6 {
            for (level, groups, ratio) in [(0, 524288, 2), (1, 1048576, 1), (2, 1048576, 1)] {
                let mut l = model::Lay::default();
                let boxes = std::array::from_fn(|_| l.take(21504));
                let asks = l.take(16);
                let payload = std::array::from_fn(|_| l.take(256 + 6 * 4092 * 10240));
                let banks = std::array::from_fn(|_| l.take(12 * 1048576 + 196864));
                let meta = l.take(32);
                let hidden = l.take(6 * 10240);
                let matrix = l.take(18193408);
                let low = l.take(6 * 2560);
                let query = l.take(6 * 16384);
                let window = l.take(6 * 1024);
                let index = l.take(1024 * 1280 * 2 + 8 * 5120 * 2);
                let blocks = l.take(6 * 8192);
                let cache = l.take(groups as u64 * 356);
                let temp = l.take(160 << 20);
                let chosen = l.take(6 * 2048);
                let out = l.take(14156032);
                let ring = l.take(256 * 1024);
                let partial = l.take(6 * 10240);
                let mut known = vec![
                    matrix,
                    meta,
                    hidden.part(0, rows as u64 * 10240),
                    index,
                    blocks,
                    cache,
                    out,
                    ring,
                    asks,
                ];
                known.extend(boxes);
                known.extend(banks);
                known.extend(payload);
                let proj = attention::Latent {
                    rows,
                    span: bytes(matrix),
                    matrix,
                    indexed: 1,
                    meta,
                    hidden,
                    low,
                    query,
                    window,
                };
                let select = attention::Select {
                    rows,
                    span: bytes(index),
                    matrix: index,
                    groups,
                    ratio,
                    level,
                    meta,
                    hidden,
                    low,
                    cache,
                    blocks: Some(blocks),
                    temp,
                    chosen,
                };
                let read = attention::Attend {
                    rows,
                    span: bytes(out),
                    matrix: out,
                    query,
                    window,
                    meta,
                    groups,
                    draft: 0,
                    cache: Some(cache),
                    ring,
                    chosen: Some(chosen),
                    temp,
                    partial,
                };
                for rank in 0..4 {
                    let ops = ask(rank, &Board { split: boxes, asks, search: banks }, proj, payload[rank as usize].part(0, 4))
                        .into_iter()
                        .chain(search_four(rank, banks, payload, select))
                        .chain(plane_read(
                            read,
                            ratio,
                            matrix,
                            payload[rank as usize].part(0, 4),
                        ))
                        .map(Step::Run)
                        .collect::<Vec<_>>();
                    model::audit(&ops, &known).unwrap();
                }
            }
        }
    }
}
