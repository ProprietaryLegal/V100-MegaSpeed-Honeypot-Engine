// SPDX-License-Identifier: Apache-2.0
use super::head;
use model::Family;
use muse::Muse;

#[test]
fn one_rotation_setting_per_layer() {
    for n in [51, 53] {
        let mut bad = head();
        let theta: Vec<_> = (0..n).map(|i| if i % 4 == 3 { 0 } else { 500000 }).collect();
        bad.sizes.set("layer_rope_theta", theta);
        let why = Muse::read(&[&bad]).err().expect("incomplete or excess rotation settings were accepted");
        assert!(why.contains("layer_rope_theta"));
    }
}

use layers::dice::Route;
use model::{Launch, Part, Step};
use muse::{Asks, Need, Pages, Shape};
use units::Pos;

// From Muse Glimmer 1.5 text_config and modeling_muse_glimmer.py, Transformers 5.27.1.
#[test]
fn text_layers_follow_meta() {
    let header = head();
    let scale = |name| header.weight(name).unwrap().layout.global_scale().unwrap();
    let model = Muse::read(&[&header]).unwrap();
    let s = &model.sizes;
    assert_eq!((s.width, s.mlp, s.heads, s.kv_heads, s.words, s.columns), (6656, 19968, 32, 2, 202048, 202240));
    assert_eq!((s.longest, s.theta), (Pos(1048576), 500000.0));
    let part = model.share(super::COUNTS, Need { longest: Pos(64), chats: 2, pass: 4096 }).unwrap();
    let steps = part.steps(&Shape::Alone { rows: 1, asks: Asks::All, route: Route::Greedy, drafts: muse::Proposal::None });
    let m = part.memory();
    let Step::Run(Launch::NormFirst(first)) = steps[0] else { panic!("missing embedding norm") };
    assert_eq!((first.eps, first.next, first.scale), (1e-5, m.layers[0].before_attention, scale("embed_tokens.weight")));
    let mut layers = 0;
    let mut norms = 0;
    for step in &steps {
        let (window, eps, scale) = match step {
            Step::Run(Launch::AttentionRoundWindow(a)) => (true, a.eps, a.scale),
            Step::Run(Launch::AttentionRoundAll(a)) => (false, a.eps, a.scale),
            Step::Run(Launch::NormSandwich(n)) => {
                assert_eq!((n.post_eps, n.next_eps, n.next_gemma), (1e-8, 1e-5, norms != 103));
                let layer = &m.layers[norms / 2];
                let (post, next) = if norms % 2 == 0 {
                    (layer.after_attention, layer.before_mlp)
                } else {
                    (layer.after_mlp, m.layers.get(norms / 2 + 1).map_or(m.last_norm, |l| l.before_attention))
                };
                assert_eq!((n.post, n.next), (post, next));
                norms += 1;
                continue;
            }
            _ => continue,
        };
        assert_eq!((window, eps, scale), (layers % 4 != 3, 1e-5, (3.87 / 128_f64.sqrt()) as f32));
        layers += 1;
    }
    assert_eq!((layers, norms), (52, 104));
    let [.., Step::Run(Launch::MultiplyPlain(score)), Step::Run(Launch::HeadCapped(cap))] = &steps[..] else { panic!("missing head") };
    assert_eq!(score.scale, scale("lm_head.weight") * (1.0 / 26_f32.sqrt()));
    assert_eq!((cap.words, cap.columns, cap.cap), (202048, 202240, 20.0));
}

#[test]
fn a_million_places() {
    let angles = layers::Angles::new(500000., Pos(1_000_001));
    let row = angles.row(Pos(1_000_000));
    let read = |i: usize| f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
    // Python math.cos and math.sin of 1000000 / 500000**(i/64), rounded once.
    for (i, c, s) in [(1, -0.634981354845815_f64, 0.7725274616466221_f64), (63, -0.7734996770203242, 0.6337966942557007)] {
        assert_eq!((read(i), read(i + 64)), (c as f32, s as f32));
    }
}

// O and down expand one matrix. Gate and up need one third of both matrices
// and their FP32 results. Scores and attention can lend their idle storage.
fn products(rows: u64) -> (u64, u64) {
    let need: u64 = match rows {
        0..1024 => 0,
        1024..2048 => 4096 * 6656 * 2,
        2048..4096 => 19968 * 6656 * 2,
        _ => 2 * (19968 / 3) * (6656 * 2 + 4096 * 4),
    };
    let idle = 64 * (202240 * 2 + 85760 * 4) + rows * (3 * 4096 + 2 * 256) * 2;
    (need, need.saturating_sub(idle))
}

// Add the arrays in bytes, with 256-byte alignment between allocations.
fn workspace(rows: u64, lines: u64) -> u64 {
    let half = |width| rows * width * 2;
    let sheet = |n: u64, g: u64| {
        let integers = 3 * n + n.min(64) + (g + 1).next_multiple_of(4) + 2 * g.next_multiple_of(4);
        4 * integers + 32 * n.min(64) + 512 * n
    };
    let table = lines * 65536 * 4;
    [
        half(6656),
        half(6656),
        half(4096),
        half(4096),
        half(256),
        half(256),
        64 * 85760 * 4,
        half(4096),
        products(rows).1,
        half(19968),
        64 * 6656 * 2,
        64 * 202240 * 2,
        80 * 6656 * 6 * 4, // six pieces of O and down, 80 rows
        10 * 136 * 4,      // for each eight of them and each 64 columns of Q, gate, K and V
        160 * 8,
        64 * 50 * 64 * 8,
        rows * 4,
        sheet(8, 1),
        sheet(rows, 64),
        64 * 4,
        64 * 168,
        64 * 12,
        1_048_576 * 20,
        64 * 4,
        64 * 25256,
        table,
        table,
    ]
    .into_iter()
    .map(|n| n.next_multiple_of(256))
    .sum()
}

#[test]
fn last_byte_and_disjoint_allocations() {
    let pack = head();
    let muse = Muse::read(&[&pack]).unwrap();
    for chats in [1, 64] {
        for pass in [8, 1023, 1024, 2047, 2048, 4095, 4096, 8192] {
            let need = Need { longest: Pos(1 << 20), chats, pass };
            let count = Pages { common: 128, window: 130 * chats as u32 + pass.div_ceil(16) };
            let total =
                pack.data_bytes as u64 + workspace(u64::from(pass.max(64)), u64::from(chats) + 1) + 128 * 212992 + u64::from(count.window) * 638976;
            let minimum = total + (512 << 20) + (2 << 20);
            assert!(muse.pages(minimum - 1, chats.into(), need).is_err());
            assert_eq!(muse.pages(minimum, chats.into(), need).unwrap(), count);
            let m = muse::Memory::new(&muse.sizes, &pack, count, need).unwrap();
            let w = &m.work;
            let mut blocks = vec![
                m.plan.weights,
                m.counting,
                m.note.all,
                m.sheet.all,
                m.common_tables.all,
                m.window_tables.all,
                w.past,
                w.hidden,
                w.q,
                w.gate,
                w.k,
                w.v,
                m.pieces.places(2).0.unwrap(),
                m.pieces.met,
                w.sums,
                w.seen,
                w.mlp,
                w.asking,
                w.scores,
                w.found,
                w.tiles,
                m.best,
                m.extra.logs,
                m.extra.requests,
                m.extra.changes,
                m.extra.which,
                m.extra.allowed,
            ];
            let (bytes, extra) = products(pass.into());
            assert!(extra <= 19968 * 6656 * 2);
            assert_eq!(w.lt.map(|s| (s.at, s.bytes)), (pass >= 1024).then_some((w.scores.at, bytes)));
            if let Some(lt) = w.lt {
                assert!(lt.at + 4096 * 6656 * 2 <= w.seen.at);
                assert!(!lt.meets(w.mlp) && !lt.meets(w.hidden));
                if extra > 0 {
                    let tail = lt.from(w.seen.end() - lt.at);
                    assert_eq!(tail.bytes, extra);
                    blocks.push(tail);
                }
            }
            assert_eq!(w.lt_split.is_some(), pass >= 4096);
            if let Some(split) = w.lt_split {
                assert_eq!(split.bytes, 8704 * (6656 * 2 + 4096 * 4));
                assert!(split.at >= w.v.end() && split.end() <= w.mlp.end());
            }
            for pool in [&m.common, &m.window] {
                blocks.extend(pool.keys.iter().chain(&pool.values).copied());
            }
            blocks.sort();
            let mut end: u64 = 0;
            for block in blocks {
                assert_eq!(block.at, end.next_multiple_of(256));
                assert!(block.bytes > 0);
                end = block.end();
            }
            assert_eq!((end, m.plan.here), (total, total));
            assert!(end.next_multiple_of(2 << 20) + (512 << 20) <= minimum);
        }
    }
}
