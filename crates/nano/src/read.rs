// SPDX-License-Identifier: Apache-2.0
//! Substitute prompt kernels after the rank exchanges are joined.
use crate::Share;
use crate::family::ReadWeights;
use doors::{Launch, attention, experts, state};
use model::Step;

// Small page tables use the original selection without a score sheet.
const SMALL_TABLE: i32 = 4096;

/// `by_rows`: the attention of a long pass goes by rows, each card with a sheet for its own.
pub(crate) fn search_bytes(rows: i32, pages: i32, by_rows: bool) -> u64 {
    let own = if by_rows { attention::NanoPass::sheet_bytes((rows + 3) / 4, pages).unwrap() } else { 0 };
    if rows < 512 || pages <= SMALL_TABLE {
        return own;
    }
    own.max(attention::NanoReadLong::scratch_bytes(rows).unwrap() + attention::NanoReadLong::sheet_bytes(rows, pages).unwrap())
}

impl Share {
    pub(crate) fn read(&self, steps: &mut Vec<Step>) {
        if self.rank.count() != 4 {
            return;
        }
        for step in steps.iter_mut() {
            let Step::Run(launch) = *step else { continue };
            *step = match launch {
                Launch::ExpertsLatent(a) if a.rows > 64 => {
                    assert_eq!(a.width, 1024);
                    experts::NanoRead {
                        rows: a.rows,
                        x: a.x,
                        ids: a.ids,
                        gains: a.gains,
                        w1: a.w1,
                        s1: a.s1,
                        w2: a.w2,
                        s2: a.s2,
                        mid: a.mid,
                        output: a.output,
                    }
                    .into()
                }
                Launch::StateGdp(a) if a.rows > 64 && a.groups == 1 => {
                    assert_eq!(a.heads, 6);
                    // Even at 65 rows the expert intermediate has room for five WY tiles.
                    state::NanoRead {
                        rows: a.rows,
                        slots: a.slots,
                        banked: a.banked,
                        projected: a.projected,
                        taps: a.taps,
                        decay: a.decay,
                        bias: a.bias,
                        norm: a.norm,
                        tail: a.tail,
                        state: a.state,
                        output: a.output,
                        conv: a.conv,
                        gated: a.gated,
                        wy: self.mid,
                    }
                    .into()
                }
                Launch::MultiplyHalfRows(a) if a.rows >= 512 && a.columns == 132 => {
                    assert_eq!(a.width, 3072);
                    attention::NanoReadRaw {
                        rank: self.rank.index() as i32,
                        cards: 4,
                        stride: self.stride,
                        box0: self.peer(0),
                        box1: self.peer(1),
                        box2: self.peer(2),
                        box3: self.peer(3),
                        rows: a.rows,
                        input: a.input,
                        matrix: a.matrix,
                        output: a.output,
                    }
                    .into()
                }
                Launch::AttentionSparseMqa(a) if a.rows >= 512 => {
                    assert_eq!(a.heads, 4);
                    attention::NanoReadTp {
                        rank: self.rank.index() as i32,
                        cards: 4,
                        stride: self.stride,
                        box0: self.peer(0),
                        box1: self.peer(1),
                        box2: self.peer(2),
                        box3: self.peer(3),
                        rows: a.rows,
                        pages: a.pages,
                        slots: a.slots,
                        chats: a.chats,
                        where_at: a.where_at,
                        table: a.table,
                        q: a.q,
                        iq: a.iq,
                        raw: a.raw,
                        cache: a.cache,
                        picked: a.picked,
                        scores: a.scores,
                        output: a.output,
                        scratch: self.mid,
                    }
                    .into()
                }
                Launch::AttentionSparseMqa(a) if a.rows > 64 => {
                    assert_eq!(a.heads, 4);
                    attention::NanoRead {
                        rows: a.rows,
                        pages: a.pages,
                        slots: a.slots,
                        chats: a.chats,
                        where_at: a.where_at,
                        table: a.table,
                        q: a.q,
                        iq: a.iq,
                        raw: a.raw,
                        cache: a.cache,
                        picked: a.picked,
                        scores: a.scores,
                        output: a.output,
                        scratch: self.mid,
                    }
                    .into()
                }
                Launch::ExpertsChooseTen(a) if a.rows > 64 => experts::NanoReadRouter {
                    rows: a.rows,
                    shortcut: a.shortcut,
                    gate: a.gate,
                    bias: a.bias,
                    logits: self.mid,
                    ids: a.ids,
                    gains: a.gains,
                }
                .into(),
                Launch::LinksNanoLatent(a) if a.rows % 512 == 0 => {
                    assert_eq!(a.columns, 768);
                    state::NanoReadLatent {
                        rank: a.rank,
                        cards: a.cards,
                        stride: self.stride,
                        box0: self.peer(0),
                        box1: self.peer(1),
                        box2: self.peer(2),
                        box3: self.peer(3),
                        rows: a.rows,
                        input: a.input,
                        norm: a.norm,
                        matrix: a.matrix,
                        mid: a.mid,
                        output: a.output,
                    }
                    .into()
                }
                Launch::LinksNanoWide(a) if a.rows > 64 && a.streams == 3 => {
                    assert_eq!(a.columns, 3072);
                    state::NanoReadWide {
                        rank: a.rank,
                        cards: a.cards,
                        stride: self.stride,
                        box0: self.peer(0),
                        box1: self.peer(1),
                        box2: self.peer(2),
                        box3: self.peer(3),
                        rows: a.rows,
                        width: a.width,
                        streams: a.streams,
                        input: a.input,
                        matrix: a.matrix,
                        partial: self.mid,
                        wide: a.wide,
                        write: a.write.expect("three write gains"),
                        retention: a.retention.expect("three retention gains"),
                        routed: a.routed,
                        read: a.read,
                        norm: a.norm,
                        output: a.output,
                    }
                    .into()
                }
                _ => continue,
            };
        }
        if let Some(rows) = steps.iter().find_map(|step| match step {
            Step::Run(Launch::ExpertsNanoReadRouter(a)) if a.rows >= 512 => Some(a.rows),
            _ => None,
        }) {
            self.quarters(steps);
            if let ReadWeights::Whole(matrices) = &self.read_weights
                && rows >= 1024 && rows % 512 == 0
            {
                if matches!(rows, 1024 | 4096) {
                    self.own_rows(steps, matrices, rows);
                    self.beside(steps);
                } else {
                    self.project_rows(steps, matrices);
                }
            }
        }
        // Wait until the router/down pair and the whole W1 widths are
        // known. Keep the 768-wide latent identical on all chunk sizes.
        for step in steps {
            let Step::Run(Launch::MultiplyHalfRows(a)) = *step else { continue };
            let prompt = match a.columns {
                512 | 1024 | 4632 => a.rows >= 512,
                3072 => a.rows > 1024,
                4096 => a.rows == 1024,
                _ => false,
            };
            if a.width == 3072 && prompt {
                *step = experts::NanoReadLinear {
                    rows: a.rows,
                    columns: a.columns,
                    input: a.input,
                    matrix: a.matrix,
                    output: a.output,
                }
                .into();
            }
        }
    }

    // Each card owns the same contiguous quarter through all three
    // residual streams. Only a mixer or the final read needs every row.
    fn own_rows(&self, steps: &mut Vec<Step>, matrices: &std::collections::HashMap<u64, doors::Spot>, rows: i32) {
        let rank = self.rank.index();
        let bytes = rows as u64 / 4 * 3072 * 2;
        let offset = rank as u64 * bytes;
        let wide = self.wide.part(3 * offset, 3 * bytes);
        let local = self.normed.part(0, bytes);
        let share = state::NanoReadShare {
            rank: rank as i32,
            cards: 4,
            stride: self.stride,
            box0: self.peer(0),
            box1: self.peer(1),
            box2: self.peer(2),
            box3: self.peer(3),
            rows,
            input: local,
            output: self.input,
        };
        let mut out = Vec::with_capacity(steps.len() + 40);
        let mut plan = steps.drain(..).peekable();
        while let Some(step) = plan.next() {
            match step {
                Step::Run(Launch::StateNanoReadLatent(a)) => {
                    assert_eq!((a.rows, a.output), (rows, self.routed));
                    out.push(state::NanoReadUp {
                        rank: a.rank,
                        cards: a.cards,
                        stride: a.stride,
                        box0: a.box0,
                        box1: a.box1,
                        box2: a.box2,
                        box3: a.box3,
                        rows,
                        input: a.input,
                        norm: a.norm,
                        matrix: a.matrix,
                        mid: a.mid,
                        output: self.routed.part(0, bytes),
                    }.into());
                }
                Step::Run(Launch::MultiplyHalfRows(w)) if matrices.contains_key(&w.matrix.at) => {
                    assert_eq!((w.rows, w.width, w.input, w.output), (rows, 3072, self.input, self.projected));
                    assert!(matches!(w.columns, 1024 | 3072));
                    // The square sees the same flat element count.
                    out.push(experts::NanoReadLinear {
                        rows: rows / 4,
                        columns: 4 * w.columns,
                        input: self.input.part(0, bytes),
                        matrix: matrices[&w.matrix.at],
                        output: w.output,
                    }.into());
                }
                Step::Run(Launch::StateNanoReadWide(a)) => {
                    assert_eq!((a.rows, a.wide), (rows, self.wide));
                    let mixer = a.input == self.mixed;
                    assert!(mixer || a.input == self.projected);
                    let before_ffn = match plan.peek() {
                        Some(Step::Run(Launch::ExpertsNanoReadRouter(_))) => true,
                        Some(Step::Run(Launch::MultiplyHalfRows(w))) => matrices.contains_key(&w.matrix.at),
                        _ => false,
                    };
                    let shortcut = a.output == Some(self.shortcut);
                    let output = match a.output {
                        None => None,
                        Some(_) if shortcut => Some(self.shortcut.part(offset, bytes)),
                        Some(p) => {
                            assert_eq!(p, self.input);
                            Some(if before_ffn { p.part(0, bytes) } else { local })
                        }
                    };
                    out.push(state::NanoReadOwn {
                        rank: a.rank,
                        cards: a.cards,
                        stride: a.stride,
                        box0: a.box0,
                        box1: a.box1,
                        box2: a.box2,
                        box3: a.box3,
                        rows,
                        width: a.width,
                        input: a.input,
                        matrix: matrices[&a.matrix.at],
                        heads: mixer.then_some(self.conv),
                        partial: self.update,
                        wide,
                        write: a.write,
                        retention: a.retention,
                        routed: a.routed.map(|p| p.part(0, bytes)),
                        read: a.read,
                        norm: a.norm,
                        output,
                    }.into());
                    if shortcut {
                        // The shortcut belongs to the router. The following
                        // read of the same streams feeds the next mixer.
                        let Some(Step::Run(Launch::StateReadThree(mut read))) = plan.next() else {
                            panic!("missing mixer read after Nano shortcut");
                        };
                        assert_eq!((read.rows, read.wide, read.output), (rows, self.wide, self.input));
                        read.rows /= 4;
                        read.wide = wide;
                        read.output = local;
                        out.push(read.into());
                    }
                    if !before_ffn && output.is_some() {
                        out.push(share.into());
                    }
                }
                _ => out.push(step),
            }
        }
        drop(plan);
        *steps = out;
    }

    // A shortcut reads the streams before the mixer. Its router, down
    // projection and join can therefore precede GDP. The two products
    // use separate scratch until both results have been stored.
    fn beside(&self, steps: &mut Vec<Step>) {
        use Step::Run;
        let mut out = Vec::with_capacity(steps.len());
        let mut plan = steps.as_slice();
        while let [first, rest @ ..] = plan {
            if let [
                Run(Launch::StateNanoRead(g)),
                turn @ Run(Launch::StateNanoReadOwn(a)),
                gate @ Run(Launch::ExpertsNanoReadRouter(r)),
                down @ Run(Launch::ExpertsNanoReadDown(m)),
                join @ Run(Launch::ExpertsNanoReadJoin(j)),
                Run(Launch::ExpertsNanoRead(e)),
                following @ ..
            ] = plan {
                assert_eq!((g.rows, g.output, g.projected), (e.rows, a.input, self.projected));
                assert_eq!((r.shortcut, m.output, j.latent), (m.input, j.local_latent, e.x));
                assert_eq!((j.ids, j.gains), (e.ids, e.gains));
                out.extend([*gate, *down, *join]);
                out.push(experts::NanoReadBeside {
                    rows: g.rows,
                    slots: g.slots,
                    banked: g.banked,
                    projected: g.projected,
                    taps: g.taps,
                    decay: g.decay,
                    bias: g.bias,
                    norm: g.norm,
                    tail: g.tail,
                    state: g.state,
                    mixed: g.output,
                    conv: g.conv,
                    gated: g.gated,
                    wy: self.mixer_work,
                    x: e.x,
                    ids: e.ids,
                    gains: e.gains,
                    w1: e.w1,
                    s1: e.s1,
                    w2: e.w2,
                    s2: e.s2,
                    mid: e.mid,
                    output: e.output,
                }.into());
                out.push(*turn);
                plan = following;
            } else {
                out.push(*first);
                plan = rest;
            }
        }
        *steps = out;
    }

    // Other aligned passes split only the GDP output by rows.
    fn project_rows(&self, steps: &mut [Step], matrices: &std::collections::HashMap<u64, doors::Spot>) {
        for step in steps {
            let Step::Run(Launch::StateNanoReadWide(a)) = *step else { continue };
            if a.width != 384 || a.input != self.mixed {
                continue;
            }
            *step = state::NanoReadRows {
                rank: a.rank,
                cards: a.cards,
                stride: a.stride,
                box0: a.box0,
                box1: a.box1,
                box2: a.box2,
                box3: a.box3,
                rows: a.rows,
                width: a.width,
                input: a.input,
                matrix: matrices[&a.matrix.at],
                heads: Some(self.conv),
                partial: self.update,
                wide: a.wide,
                write: a.write,
                retention: a.retention,
                routed: a.routed,
                read: a.read,
                norm: a.norm,
                output: a.output,
            }.into();
        }
    }

    // The gate and the 3072 -> 768 projection are replicated in TP4.
    // Balance the remainder across the first ranks. The shortcut is not
    // padded, so the base of a quarter depends on all earlier quarters.
    fn quarters(&self, steps: &mut Vec<Step>) {
        let rank = self.rank.index() as i32;
        let mut out = Vec::with_capacity(steps.len() + 28);
        let mut order = steps.drain(..);
        while let Some(step) = order.next() {
            if let Step::Run(Launch::AttentionNanoReadTp(a)) = step
                && a.pages > SMALL_TABLE
            {
                let scratch = attention::NanoReadLong::scratch_bytes(a.rows).unwrap();
                out.push(attention::NanoReadLong {
                    rank,
                    cards: a.cards,
                    stride: a.stride,
                    box0: a.box0,
                    box1: a.box1,
                    box2: a.box2,
                    box3: a.box3,
                    rows: a.rows,
                    pages: a.pages,
                    slots: a.slots,
                    chats: a.chats,
                    where_at: a.where_at,
                    table: a.table,
                    q: a.q,
                    cache: a.cache,
                    iq: a.iq,
                    raw: a.raw,
                    picked: a.picked,
                    scores: a.scores,
                    scratch: self.mid.part(0, scratch),
                    sheet: self.mid.from(scratch),
                    output: a.output,
                }.into());
                continue;
            }
            let Step::Run(Launch::ExpertsNanoReadRouter(mut gate)) = step else {
                out.push(step);
                continue;
            };
            let Some(Step::Run(Launch::MultiplyHalfRows(mut down))) = order.next() else {
                panic!("Nano router must precede its latent projection");
            };
            assert_eq!(
                (down.rows, down.width, down.columns, down.input),
                (gate.rows, 3072, 768, gate.shortcut)
            );
            let rows = gate.rows;
            macro_rules! exchange {
                ($door:ident) => {
                    experts::$door {
                        rows,
                        rank,
                        cards: 4,
                        stride: self.stride,
                        box0: self.peer(0),
                        box1: self.peer(1),
                        box2: self.peer(2),
                        box3: self.peer(3),
                        local_ids: self.picked,
                        local_gains: self.scores,
                        local_latent: self.normed,
                        ids: gate.ids,
                        gains: gate.gains,
                        latent: down.output,
                    }
                    .into()
                };
            }
            let join: Step = if rows % 512 == 0 {
                exchange!(NanoReadJoin)
            } else {
                exchange!(NanoReadTail)
            };
            let first = rank * (rows / 4) + rank.min(rows % 4);
            gate.rows = rows / 4 + i32::from(rank < rows % 4);
            gate.shortcut = gate.shortcut.part(first as u64 * 6144, gate.rows as u64 * 6144);
            gate.ids = self.picked;
            gate.gains = self.scores;
            down.rows = gate.rows;
            down.input = gate.shortcut;
            down.output = self.normed;
            out.push(gate.into());
            if matches!(rows, 1024 | 4096) {
                out.push(experts::NanoReadDown {
                    rows: down.rows,
                    input: down.input,
                    matrix: down.matrix,
                    output: down.output,
                }.into());
            } else {
                out.push(down.into());
            }
            out.push(join);
        }
        drop(order);
        *steps = out;
    }
}

#[cfg(all(test, feature = "registered"))]
mod tests {
    use super::*;
    use crate::{Nano, Shape};
    use model::{Family, Part, Wishes};
    use pack::Pack;
    use std::path::PathBuf;
    use units::Rows;

    #[test]
    fn whole_matrices() -> Result<(), String> {
        let root = PathBuf::from(std::env::var_os("NANO_PACK").expect("set NANO_PACK"));
        let mut heads = (0..4)
            .map(|r| Pack::open(root.join(format!("rank{r}.hpk"))).unwrap().head().clone())
            .collect::<Vec<_>>();
        // Independent of the packer: derive the unsplit dimensions from the
        // printed HPK stripes. Only target matrices participate.
        for h in &mut heads {
            let mut end = h.tensors.last().unwrap().offset + h.tensors.last().unwrap().bytes;
            let mut count = 0;
            for mut t in h.tensors.clone() {
                if !t.name.starts_with("layers.")
                    || ![
                        "attention.wo",
                        "shared_experts.w1",
                        "shared_experts.w2",
                        "ffn.ffn.w1",
                        "ffn.ffn.w2",
                    ]
                    .iter()
                    .any(|tag| t.name.ends_with(&format!(".{tag}.weight")))
                {
                    continue;
                }
                t.shape[usize::from(!t.name.ends_with(".w1.weight"))] *= 4;
                t.name = format!("rows.{}", t.name);
                t.bytes *= 4;
                t.offset = end.next_multiple_of(pack::ALIGN);
                end = t.offset + t.bytes;
                h.tensors.push(t);
                count += 1;
            }
            assert_eq!(count, 40 + 2 * (28 + 4));
            h.data_bytes = end.next_multiple_of(pack::STEP);
            assert_eq!(h.data_bytes, 15_296_626_688 + 4 * 629_145_600);
        }
        let read = |hs: &[pack::Head]| Nano::read(&hs.iter().collect::<Vec<_>>());
        let nano = read(&heads)?;
        heads[2].tensors.last_mut().unwrap().shape.swap(0, 1);
        assert!(read(&heads).is_err());
        let wishes = Wishes {
            pass: Some(Rows(4096)),
            chats: Some(24),
            drafts: Some(Rows(3)),
            ..Default::default()
        };
        let fit = nano.fit(33_775_157_248, &wishes)?;
        assert_eq!(fit.batching.common, 65_496);
        for mut part in fit.parts {
            for rows in [64, 511, 512, 1024, 2048, 4095, 4096] {
                let steps = part.steps(&Shape {
                    rows,
                    groups: 1,
                    asks: 0,
                    prefix: None,
                    guesses: 0,
                    search: crate::slot::Search::Full,
                    choices: vec![],
                });
                part.plan().audit(&steps)?;
                let local = matches!(rows, 1024 | 4096);
                let mixers = if rows == 2048 { 32 } else { 0 };
                let calls = |name| {
                    steps
                        .iter()
                        .filter(|s| matches!(s, Step::Run(d) if d.name() == name))
                        .count()
                };
                // The HPK pattern contains 20 ME blocks. The other eight
                // expert sublayers read an attention shortcut.
                let together = if local { 20 } else { 0 };
                assert_eq!(calls("experts_nano_read_down"), if local { 28 } else { 0 });
                assert_eq!(calls("experts_nano_read_beside"), together);
                assert_eq!(calls("state_nano_read"), if rows > 64 { 32 - together } else { 0 });
                assert_eq!(calls("experts_nano_read"), if rows > 64 { 28 - together } else { 0 });
                assert_eq!(calls("state_nano_read_own"), if local { 72 } else { 0 });
                assert_eq!(calls("state_nano_read_up"), if local { 28 } else { 0 });
                assert_eq!(calls("state_nano_read_share"), if local { 40 } else { 0 });
                assert_eq!(calls("state_nano_read_rows"), mixers);
                assert_eq!(
                    calls("state_nano_read_wide"),
                    if rows > 64 && !local { 72 - mixers } else { 0 }
                );
                for step in &steps {
                    if let Step::Run(Launch::StateNanoReadRows(a)) = step {
                        assert!(matches!((a.width, a.heads.is_some()), (384, true) | (1024, false)));
                    }
                }
                let first = steps
                    .iter()
                    .filter(|s| {
                        matches!(s, Step::Run(Launch::ExpertsNanoReadLinear(m))
                    if m.rows == rows / 4 && matches!(m.columns, 4096 | 12288))
                    })
                    .count();
                assert_eq!(first, if local { 32 } else { 0 });
                assert_eq!(calls("attention_nano_pass"), 0, "the cards' quarters of the queries are not there yet");
            }
            // With the matrices of all four cards a long pass of one chat goes by rows, whatever their number: a launch from mixer to mixer, and one for each recurrence and each layer's experts, of which
            // twenty go together.
            part.bind_heads(&root)?;
            assert_eq!(part.fold_asks().len(), 8);
            for (rows, groups) in [(64, 1), (65, 1), (984, 1), (1024, 1), (3718, 1), (4093, 1), (4096, 1), (4096, 2)] {
                let steps = part.steps(&Shape { rows, groups, asks: 0, prefix: None, guesses: 0, search: crate::slot::Search::Full, choices: vec![] });
                part.plan().audit(&steps)?;
                let calls = |name| steps.iter().filter(|s| matches!(s, Step::Run(d) if d.name() == name)).count();
                let by_rows = rows > 64 && groups == 1;
                let count = |n| if by_rows { n } else { 0 };
                assert_eq!(calls("state_nano_between"), count(41));
                assert_eq!(calls("experts_nano_pass_mix"), count(32 + 28 - 20));
                assert_eq!(calls("attention_nano_pass"), count(8));
                assert_eq!((calls("state_nano_words"), calls("state_nano_final")), (count(1), count(1)));
                for name in ["experts_nano_read", "state_nano_read", "state_nano_read_own", "state_nano_read_share", "links_nano_wide", "attention_nano_read_long"] {
                    assert!(!by_rows || calls(name) == 0, "{name} in a pass by rows");
                }
                let owned = steps.iter().find_map(|s| if let Step::Run(Launch::StateNanoBetween(a)) = s { Some(a.own) } else { None });
                assert_eq!(owned, by_rows.then(|| rows / 4 + i32::from((part.rank.index() as i32) < rows % 4)));
            }
        }
        Ok(())
    }

    #[test]
    fn prompt_boundary() -> Result<(), String> {
        let root = PathBuf::from(std::env::var_os("NANO_PACK").expect("set NANO_PACK"));
        let packs: Vec<_> = (0..4)
            .map(|r| Pack::open(root.join(format!("rank{r}.hpk"))).unwrap())
            .collect();
        let nano = Nano::read(&packs.iter().map(Pack::head).collect::<Vec<_>>())?;
        // The drafter has launches of the same names; those of the model alone are counted here.
        let wishes = Wishes {
            pass: Some(Rows(4096)),
            drafts: Some(Rows(0)),
            ..Default::default()
        };
        for part in nano.fit(32 << 30, &wishes)?.parts {
            for rows in [64, 65, 511, 512, 513, 984, 1024, 3718, 4095, 4096] {
                let shape = Shape {
                    rows,
                    groups: 1,
                    asks: 0,
                    prefix: None,
                    guesses: 0,
                    search: crate::slot::Search::Full,
                    choices: vec![],
                };
                let steps = part.steps(&shape);
                part.plan().audit(&steps)?;
                let count = |name| {
                    steps
                        .iter()
                        .filter(|s| matches!(s, Step::Run(d) if d.name() == name))
                        .count()
                };
                let long = rows > 64;
                assert_eq!(count("experts_nano_read"), if long { 28 } else { 0 });
                assert_eq!(count("experts_latent"), if long { 0 } else { 28 });
                assert_eq!(count("state_nano_read"), if long { 32 } else { 0 });
                assert_eq!(count("state_gdp"), if long { 0 } else { 32 });
                assert_eq!(
                    count("attention_nano_read"),
                    if long && rows < 512 { 8 } else { 0 }
                );
                assert_eq!(
                    count("attention_nano_read_raw"),
                    if rows >= 512 { 8 } else { 0 }
                );
                assert_eq!(count("attention_nano_read_tp"), 0);
                assert_eq!(count("attention_nano_read_long"), if rows >= 512 { 8 } else { 0 });
                for step in &steps {
                    if let Step::Run(Launch::AttentionNanoReadLong(a)) = step {
                        assert_eq!(a.rank, part.rank.index() as i32);
                        assert_eq!(a.cards, 4);
                        assert_eq!(a.rows, rows);
                        assert!(a.stride as u64 >= (rows as u64).div_ceil(4) * 2048 * 4);
                        assert!(a.scratch.end() <= a.sheet.at);
                        assert!(a.sheet.bytes >= (rows as u64).div_ceil(4)
                            * a.pages as u64 * 16 * 2);
                    }
                }
                assert_eq!(count("attention_sparse_mqa"), if long { 0 } else { 8 });
                assert_eq!(
                    count("experts_nano_read_down"),
                    if matches!(rows, 1024 | 4096) { 28 } else { 0 }
                );
                assert_eq!(count("experts_nano_read_router"), if long { 28 } else { 0 });
                assert_eq!(count("experts_choose_ten"), if long { 0 } else { 28 });
                if rows == 4096 {
                    // GDP, three DSA inputs, four dense and 28 shared W1s.
                    assert_eq!(count("experts_nano_read_linear"), 32 + 8 * 3 + 4 + 28);
                }
                assert_eq!(
                    count("experts_nano_read_join"),
                    if rows % 512 == 0 { 28 } else { 0 }
                );
                assert_eq!(
                    count("experts_nano_read_tail"),
                    if rows >= 512 && rows % 512 != 0 { 28 } else { 0 }
                );
                if rows >= 512 {
                    // All rows participate once. Earlier ranks own the
                    // remainder, with no rounded-up row at the end.
                    let r = part.rank.index() as i32;
                    let owned = rows / 4 + i32::from(r < rows % 4);
                    for step in &steps {
                        if let Step::Run(Launch::ExpertsNanoReadRouter(gate)) = step {
                            assert_eq!(gate.rows, owned);
                        }
                    }
                }
                assert_eq!(
                    count("links_nano_latent"),
                    if rows % 512 == 0 { 0 } else { 28 }
                );
                assert_eq!(
                    count("state_nano_read_latent"),
                    if rows % 512 == 0 { 28 } else { 0 }
                );
                assert_eq!(count("state_nano_read_wide"), if long { 72 } else { 0 });
                assert_eq!(count("links_nano_wide"), if long { 0 } else { 72 });
            }
        }
        Ok(())
    }
}
