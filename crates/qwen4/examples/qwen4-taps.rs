// SPDX-License-Identifier: Apache-2.0
//! Check the actual five-layer feature span of each simultaneous request.
//! QWEN4_DRAFT_PACK=DIR ./build.sh OUT run --release -p qwen4 --example qwen4-taps
use desk::{Pos, Rows};
use model::{Family, Launch, Part, Step, Wishes};
use pack::Pack;
use qwen4::{Batch, End, Qwen4, Shape};
use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var_os("QWEN4_DRAFT_PACK").expect("set QWEN4_DRAFT_PACK to a one-card draft pack"));
    let pack = Pack::open(root.join("rank0.hpk")).unwrap();
    assert!(pack.head().drafter.is_some());
    let family = Qwen4::read(&[pack.head()]).unwrap();
    let wishes = Wishes {
        chats: Some(4), pass: Some(Rows(4096)), longest: Some(Pos(32768)), drafts: Some(Rows(7)), ..Default::default()
    };
    let fit = family.fit(32 << 30, &wishes).unwrap();
    let part = &fit.parts[0];
    const BYTES: u64 = 5 * 2048 * 2;
    for widths in [&[4, 8][..], &[8, 1, 2, 4], &[3071, 1025], &[2048, 2048], &[1, 4095], &[4096]] {
        let total: usize = widths.iter().sum();
        let end = if total <= 32 { End::Verify } else { End::Prompt { save: true, last: true } };
        let batch = Batch(widths.iter().enumerate().map(|(i, &n)| {
            let mut shape = Shape::new(n, end);
            shape.slot = 3 - i;
            shape
        }).collect());
        let steps = part.steps(&batch);
        part.plan().audit(&steps).unwrap();
        let taps: Vec<_> = steps.iter().filter_map(|s| match s {
            Step::Run(Launch::DraftSizedTap(t)) => Some(t),
            _ => None,
        }).collect();
        assert_eq!(taps.len(), 5);
        let area = taps[0].taps;
        let mut projected = vec![];
        for step in &steps {
            let Step::Run(launch) = step else { continue };
            if !matches!(launch.name(), "draft_half_features" | "multiply_qpn8") { continue }
            for (_, name, spot) in launch.touches() {
                if matches!(name, "taps" | "input") && spot.at >= area.at && spot.at < area.end() {
                    projected.push((spot.at - area.at, spot.bytes));
                }
            }
        }
        let mut start = 0;
        let mut expected = vec![];
        for &width in widths {
            let kept = width.min(2048);
            expected.push(((start + width - kept) as u64 * BYTES, kept as u64 * BYTES));
            start += width;
        }
        assert_eq!(projected, expected, "input widths {widths:?}");
    }
    println!("Each writer and prompt projects its own five taps.");
}
