// SPDX-License-Identifier: Apache-2.0
use doors::{Launch, Spot};
use inkling::{Product, Projections, Stage};
use model::Lay;
use pack::safetensors::Shard;
use std::path::PathBuf;

// From V-12 memory/budget.py: round each group to 32 outputs separately.
// A half matrix has two bytes per element and one FP32 scale per row.
fn verify(stage: Stage, projections: &Projections, scratch: u64, head: Spot) {
    let mut fixed = Vec::new();
    for run in projections.load() {
        run.check().unwrap();
        let field = match run {
            Launch::MultiplyInkOpenGlobal(d) => {
                assert!(d.head.is_none());
                d.opened
            }
            Launch::MultiplyInkOpenLocal(d) => {
                assert!(d.head.is_none());
                d.opened
            }
            Launch::MultiplyInkOpenOut(d) => {
                assert!(d.head.is_none());
                d.opened
            }
            _ => panic!("unexpected launch"),
        };
        assert!(fixed.iter().all(|s: &Spot| !s.meets(field)));
        fixed.push(field);
    }
    let mut transient = Vec::new();
    for layer in stage.layers() {
        for side in [Product::Wide, Product::Out] {
            let (launch, field) = projections.read(layer, side, head).unwrap();
            let expected = match side {
                Product::Out => 14_174_208,
                Product::Wide if layer % 6 == 5 => 35_699_840,
                Product::Wide => 35_109_760,
            };
            assert_eq!(field.bytes, expected);
            if stage == Stage::Middle {
                assert_eq!(launch, None);
                assert_eq!(
                    field,
                    fixed[2 * (layer - 17) + usize::from(side == Product::Out)]
                );
            } else {
                let open = launch.unwrap();
                open.check().unwrap();
                match open {
                    Launch::MultiplyInkOpenGlobal(d) => {
                        assert_eq!(layer % 6, 5);
                        assert_eq!((side, d.head, d.opened), (Product::Wide, Some(head), field));
                    }
                    Launch::MultiplyInkOpenLocal(d) => {
                        assert_ne!(layer % 6, 5);
                        assert_eq!((side, d.head, d.opened), (Product::Wide, Some(head), field));
                    }
                    Launch::MultiplyInkOpenOut(d) => {
                        assert_eq!((side, d.head, d.opened), (Product::Out, Some(head), field))
                    }
                    _ => panic!("unexpected launch"),
                }
                transient.push(field.at);
            }
        }
    }
    assert!(
        projections
            .read(stage.layers().end, Product::Wide, head)
            .is_err()
    );
    if stage == Stage::Middle {
        assert_eq!(fixed.len(), 32);
        assert_eq!(
            fixed.iter().map(|x| x.bytes).sum::<u64>(),
            13 * 35_109_760 + 3 * 35_699_840 + 16 * 14_174_208
        );
    } else {
        assert!(fixed.is_empty());
        assert!(transient.iter().all(|at| *at == transient[0]));
        assert_eq!(scratch, 35_699_840);
    }
}

#[test]
#[ignore = "needs V-12 calibrated dense files"]
fn published_layers() {
    let root =
        PathBuf::from(std::env::var_os("INKLING_CALIBRATED").expect("set INKLING_CALIBRATED"));
    for rank in 0..12 {
        let stage = Stage::ALL[rank / 4];
        let mut memory = Lay::default();
        let mut matrices = Vec::new();
        for layer in stage.layers() {
            let bytes =
                std::fs::read(root.join(format!("L{layer:02}r{}.dense", rank % 4))).unwrap();
            let shard = Shard::parse(&bytes).unwrap();
            matrices.push(
                ["wide.8", "out.9"]
                    .map(|name| memory.take(shard.get(name).unwrap().1.len() as u64)),
            );
        }
        let head = memory.take(64);
        let start = memory.used().next_multiple_of(256);
        let plan = Projections::place(stage, &matrices, &mut memory).unwrap();
        verify(stage, &plan, memory.used() - start, head);
        if stage == Stage::Middle {
            let [xq, xk, xv] = std::array::from_fn(|_| memory.take(8 * 4608 * 2));
            let wide = memory.take(8 * 3872 * 2);
            let door = plan.first_wide(head, [xq, xk, xv], wide).unwrap();
            assert_eq!(door.matrix, matrices[0][0]);
            door.check().unwrap();
        }
        matrices[0].swap(0, 1);
        assert!(Projections::place(stage, &matrices, &mut memory).is_err());
    }
}

#[test]
#[ignore = "needs all twelve HPK files"]
fn packed_layers() {
    let root = PathBuf::from(std::env::var_os("INKLING_HPK").expect("set INKLING_HPK"));
    for rank in 0..12 {
        let pack = pack::Pack::open(root.join(format!("rank{rank}.hpk"))).unwrap();
        let mut memory = Lay::default();
        let weights = memory.take(pack.head().data_bytes as u64);
        let head = memory.take(64);
        let start = memory.used().next_multiple_of(256);
        let plan = Projections::from_pack(pack.head(), weights, &mut memory).unwrap();
        verify(Stage::ALL[rank / 4], &plan, memory.used() - start, head);
    }
}
