// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
//! V-4 v41ram/lane_check.cpp's captured cases. Check every requested row
//! separately, including those next to a row that asks for no experts.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use deepseek::processor::{self, Pick, Quarter, Request};
use pack::deepseek::QUARTER;
use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    input.split_off(..N).unwrap().try_into().unwrap()
}

fn half(bits: u16) -> f64 {
    let sign = if bits >> 15 == 0 { 1.0 } else { -1.0 };
    let e = (bits >> 10) & 31;
    assert_ne!(e, 31, "nonfinite result");
    let m = f64::from(bits & 1023);
    sign * if e == 0 {
        m * 2f64.powi(-24)
    } else {
        (1024.0 + m) * 2f64.powi(i32::from(e) - 25)
    }
}

#[test]
#[ignore = "set HONEYPOT_EXPERT_CASES to the V-4 official mini store"]
fn captured_rows() {
    let root = PathBuf::from(std::env::var_os("HONEYPOT_EXPERT_CASES").unwrap());
    let index = fs::read(root.join("index.bin")).unwrap();
    let mut records = fs::read(root.join("records.bin")).unwrap();
    let cases = fs::read(root.join("cases.bin")).unwrap();
    assert_eq!(index.len(), 64 * 40);
    assert_eq!(records.len(), 64 * 4 * QUARTER);
    let (mut keys, mut factors) = index.split_at(64 * 8);
    // V-4 stores a factor outside each matrix. The engine keeps the original
    // exponent, so put back that exact power of two before opening each view.
    for quarter in records.chunks_exact_mut(QUARTER) {
        let (up, down) = quarter.split_at_mut(1152 * 2720);
        for scales in [&mut up[1152 * 2560..], &mut down[5120 * 288..]] {
            assert_eq!(f32::from_le_bytes(take(&mut factors)), 2.);
            for s in scales {
                *s = s.checked_add(1).unwrap();
            }
        }
    }
    let mut experts = BTreeMap::new();
    for record in records.chunks_exact(4 * QUARTER) {
        let key = (
            u32::from_le_bytes(take(&mut keys)),
            u32::from_le_bytes(take(&mut keys)),
        );
        let four = std::array::from_fn(|q| {
            Quarter::record(&record[q * QUARTER..(q + 1) * QUARTER]).unwrap()
        });
        assert!(experts.insert(key, four).is_none());
    }
    let timing = std::env::var_os("HONEYPOT_EXPERT_TIMING").is_some();
    let cores = processor::cores(if timing { 12 } else { 8 }).unwrap();
    processor::with_workers(&cores, 64, |team| {
        let mut real = BTreeMap::<_, Vec<_>>::new();
        let mut input = cases.as_slice();
        let (mut turns, mut rows, mut asked, mut jobs) = (0, 0, 0, 0);
        let mut worst = [0f64; 2];
        let mut time = std::time::Duration::ZERO;
        while !input.is_empty() {
            let layer = u32::from_le_bytes(take(&mut input));
            let n = u32::from_le_bytes(take(&mut input)) as usize;
            let mask = u64::from_le_bytes(take(&mut input));
            assert!((1..=6).contains(&n) && mask >> (6*n) == 0);
            let ids: [_; 36] = std::array::from_fn(|_| u16::from_le_bytes(take(&mut input)));
            let weights: [_; 36] = std::array::from_fn(|_| f32::from_le_bytes(take(&mut input)));
            let mut picks = BTreeMap::<_,Vec<Pick>>::new();
            for i in 0..n*6 {
                if mask >> i & 1 != 0 {
                    picks.entry(u32::from(ids[i])).or_default().push(Pick { row: i/6, weight: weights[i] });
                }
            }
            let requests = picks.iter().map(|(&id,picks)| Request::new(experts[&(layer,id)], picks).unwrap()).collect::<Vec<_>>();
            let x = (0..n).map(|_| std::array::from_fn(|_| u16::from_le_bytes(take(&mut input)))).collect::<Vec<_>>();
            if timing {
                for (&id, routes) in &picks {
                    let rows = real.entry((layer, id)).or_default();
                    rows.extend(routes.iter().map(|p| (x[p.row], p.weight)));
                }
            }
            let mut y = vec![[u16::MAX;5120];n];
            let start = Instant::now();
            team.compute(&x,&requests,&mut y).unwrap();
            time += start.elapsed();
            jobs += requests.len();
            let mut expected = input.split_off(..n*5120*8).unwrap();
            let mut card = input.split_off(..n*5120*8).unwrap();
            for (r,row) in y.iter().enumerate() {
                let mut norm = 0.;
                let mut off = [0.;2];
                for &bits in row {
                    let exact = f64::from_le_bytes(take(&mut expected));
                    let gpu = f64::from_le_bytes(take(&mut card));
                    norm += exact*exact;
                    off[0] += (half(bits)-exact).powi(2);
                    off[1] += (gpu-exact).powi(2);
                }
                if mask >> (6*r) & 63 == 0 {
                    assert!(row.iter().all(|v| v & 0x7fff == 0));
                } else {
                    let errors = off.map(|e| (e/norm).sqrt());
                    assert!(errors[0] <= 1e-3 && errors[0] <= errors[1] && errors[1].is_finite(),
                        "turn {turns} layer {layer} row {r}, relative L2 CPU and card {errors:?}");
                    for i in 0..2 { worst[i] = worst[i].max(errors[i]); }
                    asked += 1;
                }
                rows += 1;
            }
            turns += 1;
        }
        assert_eq!((turns, rows), (522, 1720));
        assert!(asked > 0);
        println!("{turns} turns, {asked}/{rows} requested rows, worst CPU and card {worst:?}, {jobs} experts in {time:?} on {cores:?}");
        if timing {
            // Rotate through all captured experts. Extend short groups only
            // with that expert's own recorded rows and their original gains.
            // index.bin has layer 6 expert 344, unused even in unmasked
            // positions of the 522 cases. It has no captured row to time.
            assert_eq!(experts.len(), 64);
            assert_eq!(experts.keys().filter(|k| !real.contains_key(*k)).copied().collect::<Vec<_>>(), [(6, 344)]);
            for count in [1, 4, 16, 64] {
                let mut samples = Vec::new();
                let mut out = vec![[0; 5120]; count];
                for _ in 0..5 {
                    for (key, rows) in &real {
                        let mut input = Vec::with_capacity(count);
                        let mut picks = Vec::with_capacity(count);
                        for (row, &(x, weight)) in rows.iter().cycle().take(count).enumerate() {
                            input.push(x);
                            picks.push(Pick {row, weight});
                        }
                        let blocks = picks.chunks(9).map(|p| Request::new(experts[key], p).unwrap()).collect::<Vec<_>>();
                        let start = Instant::now();
                        team.compute(&input, &blocks, &mut out).unwrap();
                        samples.push(start.elapsed().as_micros());
                        assert!(out.iter().all(|r| r.iter().any(|w| w & 32767 != 0)));
                    }
                }
                samples.sort();
                let n = samples.len();
                println!("{count} rows, {n} turns, microseconds p10/median/p90 {}/{}/{}", samples[n/10], samples[n/2], samples[9*n/10]);
            }
        }
    }).unwrap();
}
