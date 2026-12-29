// SPDX-License-Identifier: Apache-2.0
//! Inspect the same launch list the runner records, with the real draft packs.
use crate::{Batch, End, Qwen4, Shape};
use model::{Family, Launch, Part, Step, Wishes, numbers};
use pack::Pack;
use std::path::PathBuf;
use units::{Pos, Rows};

fn packs(cards: usize) -> Vec<Pack> {
    let path = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").expect("path to tp1"));
    let folder = path.with_file_name(format!("tp{cards}"));
    (0..cards).map(|i| Pack::open(folder.join(format!("rank{i}.hpk"))).unwrap()).collect()
}

#[test]
fn one_product_builds_the_five_history_pairs() {
    let packs = packs(4);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { pass: Some(Rows(16)), longest: Some(Pos(8192)), chats: Some(4), drafts: Some(Rows(7)), ..Wishes::default() };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    for (part, pack) in fit.parts.iter().zip(&packs) {
        for widths in [&[1][..], &[8], &[1, 8], &[4, 4, 4, 4]] {
            let mut shapes = Vec::new();
            for (slot, &rows) in widths.iter().enumerate() {
                let mut shape = Shape::new(rows, End::Verify);
                shape.slot = slot;
                shapes.push(shape);
            }
            let steps = part.steps(&Batch(shapes));
            part.plan().audit(&steps).unwrap();
            let mut products = steps.iter().filter_map(|step| match step {
                Step::Run(Launch::DraftQwenHistory(p)) => Some(p),
                _ => None,
            });
            let p = products.next().unwrap();
            assert!(products.next().is_none());
            for (i, pair) in [p.layer0, p.layer1, p.layer2, p.layer3, p.layer4].iter().enumerate() {
                let plane = |side| pack.head().weight(&format!("dflash2.layers.{i}.self_attn.{side}_proj.weight")).unwrap();
                let (k, v) = (plane("k"), plane("v"));
                assert_eq!(pair.at, part.plan().weights.at + k.offset as u64);
                assert_eq!(pair.end(), part.plan().weights.at + (v.offset + v.bytes) as u64);
            }
            let keeps = steps
                .iter()
                .filter_map(|step| match step {
                    Step::Run(Launch::DraftDenseKeep(k)) => Some(k),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(keeps.len(), 5 * widths.len());
            let mut at = p.output.at;
            for layer in keeps.chunks_exact(widths.len()) {
                for row in layer {
                    assert_eq!(row.k.at, at);
                    assert_eq!(row.v.at, at + p.rows as u64 * 512);
                    at += row.rows as u64 * 512;
                }
                at += p.rows as u64 * 512;
            }
        }
    }
}

#[test]
fn twelve_masks_read_only_the_codes_and_their_short_list_on_four_ranks() {
    let packs = packs(4);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { pass: Some(Rows(16)), longest: Some(Pos(8192)), chats: Some(4), drafts: Some(Rows(3)), ..Wishes::default() };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    let batch = Batch(
        (0..4)
            .map(|slot| {
                let mut shape = Shape::new(4, End::Verify);
                shape.slot = slot;
                shape
            })
            .collect(),
    );
    for part in &fit.parts {
        let steps = part.steps(&batch);
        part.plan().audit(&steps).unwrap();
        let mut heads = steps.iter().filter_map(|s| match s {
            Step::Run(Launch::DraftQwenScreen(h)) => Some(h),
            _ => None,
        });
        let head = heads.next().unwrap();
        assert!(heads.next().is_none());
        assert_eq!(head.matrix, part.memory.head);
        assert_eq!((head.rows, head.rank as usize), (12, part.memory.rank.index()));
        assert_eq!(head.codes.bytes, 62080 * 1024);
        assert_eq!(head.scales.bytes, 62080 * 4);
        assert!(head.selected.bytes >= 12 * 640 * 4);
        assert!(!steps.iter().any(|s| matches!(s, Step::Run(Launch::DraftQwenHead(_)))));
        assert!(!steps.iter().any(|s| matches!(s, Step::Run(Launch::MultiplyHalfRows(p)) if p.matrix == head.matrix)));
        assert_eq!(head.output, part.memory.work.logits);
        let direct = steps.iter().filter(|s| matches!(s, Step::Run(Launch::LinksQwenProject(_)))).count();
        assert_eq!(direct, 4 * 5);
    }
}

#[test]
fn writers_share_the_five_layers_but_keep_their_own_history_and_draw() {
    for cards in [1, 2, 4] {
        let packs = packs(cards);
        let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
        for guesses in 1..=7 {
            let wishes = Wishes {
                pass: Some(Rows(8)),
                longest: Some(Pos(8192)),
                chats: Some(8),
                drafts: Some(Rows(guesses)),
                ..Wishes::default()
            };
            let fit = family.fit(32 << 30, &wishes).unwrap();
            for part in &fit.parts {
                for count in [2, 3, 4, 5, 8] {
                    let batch = Batch(
                        (0..count)
                            .map(|i| {
                                let mut shape = Shape::new([8, 1, 2, 4, 7, 5, 3, 6][i], End::Verify);
                                shape.slot = [6, 0, 4, 2, 7, 3, 1, 5][i];
                                if i % 2 == 0 {
                                    shape.route = layers::dice::Route::Full;
                                }
                                shape
                            })
                            .collect(),
                    );
                    let steps = part.steps(&batch);
                    part.plan().audit(&steps).unwrap();
                    let rings = steps
                        .iter()
                        .filter(|step| matches!(step, Step::Run(Launch::DraftCausal(_) | Launch::DraftQwenRings(_))))
                        .count();
                    assert_eq!(rings, 5 * count.div_ceil(4));
                    let block = guesses as i32 + 1;
                    let mut filters = 0;
                    let mut products = 0;
                    let mut attentions = 0;
                    let mut heads = Vec::new();
                    let mut features = Vec::new();
                    let mut ranks = 0;
                    let mut qkv = 0;
                    let mut direct = 0usize;
                    let rows = block * count as i32;
                    let check_order = |pieces, entries: i32, word| {
                        assert_eq!(pieces, rows * 10);
                        let (_, ids) = part.plan().fixed.iter().find(|(s, _)| *s == word).unwrap();
                        let local = 8 / cards as i32;
                        for (i, id) in numbers(ids).enumerate() {
                            let i = i as i32;
                            let rank = id / entries;
                            let row = (id % entries) / (local + 2);
                            let stripe = id % (local + 2);
                            if i < rows * 8 {
                                assert_eq!(row, i / 8);
                                assert!(stripe >= 2);
                                assert_eq!(rank * local + stripe - 2, i % 8);
                            } else {
                                assert_eq!((row, stripe), (i % rows, i / rows - 8));
                            }
                        }
                    };
                    let mut joins = 0;
                    let mut joined = 0;
                    let mut tail = false;
                    let mut narrow = 0;
                    let mut answers = Vec::new();
                    let m = &part.memory;
                    let draft = m.draft.as_ref().unwrap();
                    for step in &steps {
                        let Step::Run(op) = step else { continue };
                        match op {
                            Launch::DraftDenseSeed(_) => tail = true,
                            Launch::MultiplyHalfRows(h)
                                if tail && cards == 4 && count == 4 && block == 4 && h.width == 2048 && h.columns <= 1024 =>
                            {
                                assert!((1..=8).contains(&h.rows));
                                narrow += 1;
                            }
                            Launch::MultiplyHalfRows(h) if tail && h.matrix == m.head => {
                                assert_ne!(cards, 4);
                                heads.push(h.rows);
                            }
                            Launch::DraftQwenScreen(h) => {
                                assert!(tail);
                                assert_eq!(cards, 4);
                                assert_eq!(h.rank as usize, m.rank.index());
                                assert_eq!(h.matrix, m.head);
                                assert_eq!(h.output, m.work.logits);
                                assert!(h.selected.bytes >= h.rows as u64 * 640 * 4);
                                heads.push(h.rows);
                            }
                            Launch::DraftQwenHead(h) => {
                                assert_ne!(cards, 4);
                                assert_eq!(h.matrix, m.head);
                                assert!((9..=16).contains(&h.rows));
                                heads.push(h.rows);
                            }
                            Launch::DraftHalfFeatures(f) => features.push(f.rows),
                            Launch::LinksQwenRank(r) => {
                                assert_eq!(r.rows, count as i32 * guesses as i32);
                                ranks += 1;
                            }
                            Launch::DraftDenseJoin(_) => panic!("separate residual update"),
                            Launch::DraftQwenJoin(j) => {
                                assert_eq!(j.block, block);
                                assert!((2..=32).contains(&j.rows));
                                assert_eq!(j.rows % block, 0);
                                let first = joined % rows;
                                let mlp = (joined / rows) % 2 == 1;
                                assert_eq!(j.restore.is_some(), mlp);
                                let w = &m.work;
                                let (src, dst) = if mlp { (w.result, w.hidden) } else { (w.hidden, w.result) };
                                let part = |s: model::Spot| s.part(first as u64 * 4096, j.rows as u64 * 4096);
                                assert_eq!((j.input, j.output), (part(src), part(dst)));
                                assert!(first + j.rows <= rows);
                                joined += j.rows;
                                joins += 1;
                            }
                            Launch::LinksTable(t) if t.width == 256 && t.output == m.work.wide => {
                                check_order(t.rows, t.entries, t.word);
                                qkv += 1;
                            }
                            Launch::LinksQwenProject(t) => {
                                let n = cards as i32;
                                assert_eq!((t.cards, t.rows), (n, rows));
                                let expected = [
                                    (2048, 512 + 2048 / n, 256, rows * 10),
                                    (2048, 2048 / n, 2048 / n, rows * n),
                                    (2048, 12288 / n, 6144 / n, 2 * rows * n),
                                    (6144, 2048 / n, 2048 / n, rows * n),
                                ];
                                assert_eq!((t.width, t.columns, t.stripe, t.pieces), expected[direct % 4]);
                                if direct % 4 == 0 {
                                    assert_eq!(t.output, m.work.wide);
                                    check_order(t.pieces, rows * t.columns / t.stripe, t.order);
                                    qkv += 1;
                                }
                                direct += 1;
                            }
                            Launch::DraftSizedFilter(f) => {
                                assert_eq!(f.side, 0, "the second filter belongs to the residual update");
                                assert_eq!((f.chats, f.block), (count as i32, block));
                                filters += 1;
                            }
                            Launch::DraftProduct(p) => {
                                assert_eq!(p.rows, count as i32 * block);
                                products += 1;
                            }
                            Launch::DraftQwenRings(a) => {
                                assert_eq!(a.chats as usize, (count - attentions % count).min(4));
                                assert_eq!(a.rows, block);
                                let inputs = [
                                    (Some(a.first0), a.extra0, Some(a.angles0), Some(a.ring0)),
                                    (Some(a.first1), a.extra1, Some(a.angles1), Some(a.ring1)),
                                    (a.first2, a.extra2, a.angles2, a.ring2),
                                    (a.first3, a.extra3, a.angles3, a.ring3),
                                ];
                                for (index, input) in inputs.into_iter().enumerate() {
                                    if index >= a.chats as usize {
                                        assert_eq!(input, (None, None, None, None));
                                        continue;
                                    }
                                    let shape = batch.0[attentions % count];
                                    let s = &draft.sheets[shape.slot];
                                    let layer = super::RING / 5;
                                    let ring = s.ring.part((attentions / count) as u64 * layer, layer);
                                    assert_eq!(
                                        input,
                                        (Some(s.root), (shape.rows() > 1).then_some(s.extra), Some(s.turns), Some(ring))
                                    );
                                    attentions += 1;
                                }
                            }
                            Launch::DraftCausal(a) => {
                                let shape = batch.0[attentions % count];
                                let sheet = &draft.sheets[shape.slot];
                                assert_eq!(a.rows, block);
                                assert_eq!(a.first, sheet.root);
                                assert_eq!(a.extra.is_some(), shape.rows() > 1);
                                assert_eq!(a.keys.at, sheet.ring.at + (attentions / count) as u64 * super::RING / 5);
                                attentions += 1;
                            }
                            Launch::DraftPropose(p) => answers.push((p.requests, p.dice, p.picks, p.answer)),
                            Launch::LinksPropose(p) => answers.push((p.requests, p.dice, p.picks, p.answer)),
                            _ => (),
                        }
                    }
                    assert_eq!((filters, products, attentions), (10, 5, 5 * count));
                    assert_eq!(heads, [count as i32 * guesses as i32]);
                    assert_eq!(joined, 10 * rows);
                    assert_eq!(joins, 10 * count.div_ceil(32 / block as usize));
                    assert_eq!(direct, if cards > 1 && rows <= 16 { 4 * 5 } else { 0 });
                    if cards == 4 && count == 4 && block == 4 {
                        // K,V,Q and O now send directly. Both convolutions and the selector still use two groups.
                        assert_eq!(narrow, (2 * 5 + 1) * 2);
                    }
                    if cards > 1 {
                        assert_eq!(features, [batch.rows() as i32]);
                        assert_eq!(ranks, 1);
                        assert_eq!(qkv, 5);
                    }
                    assert_eq!(answers.len(), count);
                    for (shape, (requests, dice, picks, answer)) in batch.0.iter().zip(answers) {
                        assert_eq!(requests, draft.sheets[shape.slot].request);
                        assert_eq!(dice, m.sheets[shape.slot].dice);
                        assert_eq!(picks, shape.rows() as i32);
                        assert_eq!(answer.at, m.reply(shape.slot).at + super::OFFSET);
                    }
                }
            }
        }
    }
}

#[test]
fn gate_and_up_cross_the_board_once_per_layer() {
    for cards in [2, 4] {
        let packs = packs(cards);
        let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
        for guesses in [1, 3, 7] {
            let wishes = Wishes { pass: Some(Rows(8)), longest: Some(Pos(8192)), drafts: Some(Rows(guesses)), ..Wishes::default() };
            let fit = family.fit(32 << 30, &wishes).unwrap();
            let rows = guesses as i32 + 1;
            for (part, pack) in fit.parts.iter().zip(&packs) {
                let steps = part.steps(&Batch(vec![Shape::new(8, End::Verify)]));
                part.plan().audit(&steps).unwrap();
                let mut layers = 0;
                for pair in steps.windows(2) {
                    let [Step::Run(Launch::LinksQwenProject(t)), Step::Run(Launch::DraftProduct(p))] = pair else {
                        continue;
                    };
                    let plane = |which| pack.head().weight(&format!("dflash2.layers.{layers}.mlp.{which}_proj.weight")).unwrap();
                    let (gate, up) = (plane("gate"), plane("up"));
                    assert_eq!(t.matrix.at, part.plan().weights.at + gate.offset as u64);
                    assert_eq!(t.matrix.end(), part.plan().weights.at + (up.offset + up.bytes) as u64);
                    assert_eq!((t.rows, t.columns, t.width), (rows, 12288 / cards as i32, 2048));
                    assert!(t.local.bytes >= (rows * t.columns * 2) as u64);
                    assert_eq!(
                        (t.rows * t.columns / t.stripe, t.stripe, t.pieces),
                        (2 * rows, 6144 / cards as i32, 2 * rows * cards as i32)
                    );
                    assert_eq!(p.gate.at, t.output.at);
                    assert_eq!(p.up.at, p.gate.at + rows as u64 * 6144 * 2);
                    let (_, order) = part.plan().fixed.iter().find(|(spot, _)| *spot == t.order).unwrap();
                    // The checkpoint has [rank, row, gate/up]. Product reads [gate/up, row, rank].
                    for (i, id) in numbers(order).enumerate() {
                        let i = i as i32;
                        let rank = i % t.cards;
                        let row = (i / t.cards) % rows;
                        let side = i / (rows * t.cards);
                        assert_eq!(id, (rank * rows + row) * 2 + side);
                    }
                    layers += 1;
                }
                assert_eq!(layers, 5);
            }
        }
    }
}

// Word numbers, bit positions and the signed nibble value come from the
// layout, independent of the loader's loops through strips and steps.
#[test]
fn code_layout_on_the_real_quarters() {
    use std::os::unix::fs::FileExt;
    let root = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").unwrap()).with_file_name("tp4");
    let output = std::env::var_os("QWEN4_SCREEN_OUT").map(PathBuf::from);
    let packs = packs(4);
    let family = Qwen4::read(&packs.iter().map(Pack::head).collect::<Vec<_>>()).unwrap();
    let wishes = Wishes { longest: Some(Pos(8192)), pass: Some(Rows(16)), chats: Some(4), drafts: Some(Rows(3)), ..Wishes::default() };
    let mut fit = family.fit(32 << 30, &wishes).unwrap();
    for (rank, part) in fit.parts.iter_mut().enumerate() {
        let m = &mut part.memory;
        super::bind(m, &root).unwrap();
        let screen = m.draft.as_ref().unwrap().screen.unwrap();
        let (_, transfer) = m.plan.fixed.iter().find(|(place, _)| place.at == screen.codes.at).unwrap();
        let (codes, scales) = transfer.split_at(62080 * 1024);
        assert_eq!(scales.len(), 62080 * 4);
        let file = std::fs::File::open(root.join(format!("rank{rank}.hpk"))).unwrap();
        let pack = &packs[rank];
        let head = pack.data_offset() + pack.head().weight("lm_head.weight").unwrap().offset;
        for id in [0, 1, 79, 80, 159, 160, 2048, 61836, 62079] {
            let mut bytes = [0; 4096];
            file.read_exact_at(&mut bytes, (head + 4096 * id) as u64).unwrap();
            let place = (id % 80 * 2 + id % 160 / 80) * 388 + id / 160;
            let step = f32::from_le_bytes(scales[place * 4..][..4].try_into().unwrap());
            assert!(step.is_finite() && step > 0.);
            for (j, &pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let bits = u16::from_le_bytes(pair);
                let exponent = (bits >> 10) & 31;
                let fraction = f32::from(bits & 1023) + if exponent == 0 { 0. } else { 1024. };
                let value = fraction * 2_f32.powi(i32::from(exponent.max(1)) - 25) * if bits >= 32768 { -1. } else { 1. };
                let expected = (value * step.recip()).round_ties_even().clamp(-7., 7.) as i32;
                let tile = place / 8 * 8192 + j % 512 / 32 * 512 + j / 512 * 128 + place % 8 * 16;
                let byte = codes[tile + j % 32 / 8 * 4 + j % 2 * 2 + j % 8 / 4];
                assert_eq!(i32::from((byte >> (j % 4 / 2 * 4)) & 15) - 8, expected, "card {rank} word {id} input {j}");
            }
        }
        if let Some(dir) = &output {
            std::fs::write(dir.join(format!("r{rank}.codes")), codes).unwrap();
            std::fs::write(dir.join(format!("r{rank}.scales")), scales).unwrap();
        }
    }
}
