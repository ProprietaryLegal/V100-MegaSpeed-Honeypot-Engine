// SPDX-License-Identifier: Apache-2.0
use doors::{Launch, Spot};
use inkling::Tables;
use model::Lay;
use pack::{Pack, safetensors::Shard};
use std::{env, path::PathBuf};

/// V-12 engine/kernels.py, Attend.prepare and Settle.prepare. Each layer
/// prepares two mixes. Each outgoing stage prepares one further mix.
#[test]
#[ignore = "needs twelve Inkling HPKs and V-12 calibrated files"]
fn load_public_tables() {
    let folder = PathBuf::from(env::var_os("INKLING_TABLES").expect("set INKLING_TABLES"));
    let calibration =
        PathBuf::from(env::var_os("INKLING_CALIBRATED").expect("set INKLING_CALIBRATED"));
    let mut count = 0;
    let mut copied = 0;
    for k in 0..12 {
        let rank = Pack::open(folder.join(format!("rank{k}.hpk"))).unwrap();
        let head = rank.head();
        let layers = [0..17, 17..33, 33..48][k / 4].clone();
        let mut layout = Lay::default();
        let image = layout.take(head.data_bytes as u64);
        let tables = Tables::place(head, image, &mut layout).unwrap();
        let bound = tables.bind(&folder).unwrap();
        let mut fields = vec![];
        if k < 8 {
            let before = layers.end;
            let bytes =
                std::fs::read(calibration.join(format!("L{before:02}r{}.dense", k % 4))).unwrap();
            let file = Shard::parse(&bytes).unwrap();
            for name in [
                "attn_query",
                "attn_norm",
                "attn_taps",
                "mlp_query",
                "mlp_norm",
            ] {
                let expected = file.get(name).unwrap().1;
                let owners: Vec<_> = bound.iter().filter(|(_, data)| data == expected).collect();
                assert_eq!(owners.len(), 1, "rank {k}, {name}");
                let spot = owners[0].0;
                assert_eq!(spot.bytes as usize, expected.len());
                copied += expected.len();
                fields.push((name, spot));
            }
            let mut invalid = head.clone();
            let mut digits = invalid.fingerprint.into_bytes();
            digits.rotate_left(1);
            invalid.fingerprint = String::from_utf8(digits).unwrap();
            assert!(
                Tables::place(&invalid, image, &mut layout.clone())
                    .unwrap()
                    .bind(&folder)
                    .is_err()
            );
        }
        assert_eq!(bound.len(), fields.len());
        let local = |name: &str| {
            let w = head.weight(name).unwrap();
            image.part(w.offset as u64, w.bytes as u64)
        };
        let field = |layer: usize, name: &str| {
            if layer == 48 {
                local(match name {
                    "attn_query" => "head.output_query",
                    "attn_norm" => "head.norm",
                    _ => panic!("invalid head field"),
                })
            } else if layer == layers.end {
                fields.iter().find(|(n, _)| *n == name).unwrap().1
            } else {
                local(&format!("layers.{layer}.{name}"))
            }
        };
        let launches = tables.load();
        let mut outputs: Vec<Spot> = bound.iter().map(|(s, _)| *s).collect();
        for launch in &launches {
            launch.check().unwrap();
            let table = match launch {
                Launch::AttentionInkTable(x) => x.table,
                Launch::LinksInkMix(x) => x.table,
                _ => panic!("not a table"),
            };
            assert!(table.at >= image.end() && table.end() <= layout.used());
            assert!(outputs.iter().all(|s| !s.meets(table)));
            outputs.push(table);
            count += 1;
        }
        let mut steps = launches.into_iter();
        for layer in layers.clone() {
            let t = tables.layer(layer).unwrap();
            let Some(Launch::AttentionInkTable(a)) = steps.next() else {
                panic!("missing bias")
            };
            assert_eq!(a.table, t.attention);
            assert_eq!(
                (a.q_scale, a.r_scale, a.rel_proj, a.k_taps, a.v_taps),
                (
                    field(layer, "q_scale"),
                    field(layer, "r_scale"),
                    field(layer, "rel_proj"),
                    field(layer, "k_taps"),
                    field(layer, "v_taps")
                )
            );
            let Some(Launch::LinksInkMix(e)) = steps.next() else {
                panic!("missing experts mix")
            };
            assert_eq!(
                (e.table, e.asks, e.taps, e.query, e.gain),
                (
                    t.experts,
                    1,
                    field(layer, "attn_taps"),
                    field(layer, "mlp_query"),
                    field(layer, "mlp_norm")
                )
            );
            let Some(Launch::LinksInkMix(n)) = steps.next() else {
                panic!("missing next mix")
            };
            let asks = if [5, 11, 17, 23, 29, 35, 41, 47].contains(&(layer + 1)) {
                3
            } else {
                1
            };
            assert_eq!(
                (n.table, n.asks, n.taps, n.query, n.gain),
                (
                    t.next,
                    asks,
                    field(layer, "mlp_taps"),
                    field(layer + 1, "attn_query"),
                    field(layer + 1, "attn_norm")
                )
            );
        }
        if k < 8 {
            let l = layers.end;
            let Some(Launch::LinksInkMix(e)) = steps.next() else {
                panic!("missing boundary mix")
            };
            assert_eq!(
                (Some(e.table), e.asks, e.taps, e.query, e.gain),
                (
                    tables.outgoing(),
                    1,
                    field(l, "attn_taps"),
                    field(l, "mlp_query"),
                    field(l, "mlp_norm")
                )
            );
        } else {
            assert_eq!(tables.outgoing(), None);
        }
        assert!(steps.next().is_none());
        assert!(tables.layer(layers.end).is_err());
        let mut wrong = head.clone();
        wrong
            .tensors
            .iter_mut()
            .find(|t| t.name.ends_with(".q_scale"))
            .unwrap()
            .shape
            .swap(0, 1);
        assert!(Tables::place(&wrong, image, &mut layout).is_err());
    }
    assert_eq!(count, 48 * 4 * 3 + 8);
    assert_eq!(copied, 4 * (12 + 8) * 4608 * 4);
    eprintln!("{count} table launches, {copied} cross-stage bytes");
}
