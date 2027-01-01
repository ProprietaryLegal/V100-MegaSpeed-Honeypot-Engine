// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
//! V-4 v41ram/lane_check.cpp's captured cases. Check every requested row
//! separately, including those next to a row that asks for no experts.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use deepseek::processor::{self, Pick, Quarter, Request};
use pack::deepseek::{QUARTER as BYTES, words::{self, QUARTER}};
use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    input.split_off(..N).unwrap().try_into().unwrap()
}

/// The captures keep the original scales, one byte per block. Convert just the input.
fn quarters(bytes: &[u8]) -> Vec<u8> {
    assert!(bytes.len().is_multiple_of(BYTES));
    let mut packed = vec![0; bytes.len() / BYTES * QUARTER];
    for (mut src, mut dst) in bytes.chunks_exact(BYTES).zip(packed.chunks_exact_mut(QUARTER)) {
        for (half, [codes, scales]) in [[1152 * 2560, 1152 * 8 * 8], [5120 * 288, 5120 * 8]].into_iter().enumerate() {
            dst.split_off_mut(..codes).unwrap().copy_from_slice(src.split_off(..codes).unwrap());
            words::pack(half, src.split_off(..codes / 16).unwrap(), dst.split_off_mut(..scales).unwrap()).unwrap();
        }
        assert!(src.is_empty() && dst.is_empty());
    }
    packed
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

// Relative L2 of the processor and card against the recorded direct product.
fn differences(row: &processor::Row, mut expected: &[u8], mut card: &[u8]) -> [f64; 2] {
    let mut norm = 0.;
    let mut off = [0.; 2];
    for &bits in row {
        let exact = f64::from_le_bytes(take(&mut expected));
        let gpu = f64::from_le_bytes(take(&mut card));
        norm += exact * exact;
        off[0] += (half(bits) - exact).powi(2);
        off[1] += (gpu - exact).powi(2);
    }
    off.map(|e| (e / norm).sqrt())
}

#[test]
#[ignore = "set HONEYPOT_EXPERT_CASES to the V-4 official mini store"]
fn captured_rows() {
    let root = PathBuf::from(std::env::var_os("HONEYPOT_EXPERT_CASES").unwrap());
    let index = fs::read(root.join("index.bin")).unwrap();
    let mut records = fs::read(root.join("records.bin")).unwrap();
    let cases = fs::read(root.join("cases.bin")).unwrap();
    assert_eq!(index.len(), 64 * 40);
    assert_eq!(records.len(), 64 * 4 * BYTES);
    let (mut keys, mut factors) = index.split_at(64 * 8);
    // V-4 stores a factor outside each matrix. The engine keeps the original
    // exponent, so put back that exact power of two before opening each view.
    for quarter in records.chunks_exact_mut(BYTES) {
        let (up, down) = quarter.split_at_mut(1152 * 2720);
        for scales in [&mut up[1152 * 2560..], &mut down[5120 * 288..]] {
            assert_eq!(f32::from_le_bytes(take(&mut factors)), 2.);
            for s in scales {
                *s = s.checked_add(1).unwrap();
            }
        }
    }
    let packed = quarters(&records);
    drop(records);
    let mut experts = BTreeMap::new();
    for record in packed.chunks_exact(4 * QUARTER) {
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
        let mut singles = Vec::new();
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
                let exact = expected.split_off(..5120 * 8).unwrap();
                let gpu = card.split_off(..5120 * 8).unwrap();
                let selected = mask >> (6*r) & 63;
                if selected == 0 {
                    assert!(row.iter().all(|v| v & 0x7fff == 0));
                } else {
                    let at = 6 * r + selected.trailing_zeros() as usize;
                    if selected.count_ones() == 1 && (layer, ids[at]) == (20, 345) {
                        singles.push((x[r], weights[at], exact, gpu));
                    }
                    let errors = differences(row, exact, gpu);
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
        // Only expert 345 was requested in these rows, so the recorded
        // products still apply when a prompt puts them in one long part.
        assert_eq!(singles.len(), 49);
        for count in [7, 10, 16, 18, 19, 36, 37, 60, 64] {
            let mut input = Vec::with_capacity(count);
            let mut picks = Vec::with_capacity(count);
            for (row, &(x, weight, _, _)) in singles.iter().cycle().take(count).enumerate() {
                input.push(x);
                picks.push(Pick { row, weight });
            }
            let jobs: Vec<_> = picks.chunks(60).map(|p| Request::new(experts[&(20, 345)], p).unwrap()).collect();
            if count == 64 {
                assert!(Request::new(experts[&(20, 345)], &picks[..61]).is_err());
            }
            let mut answer = vec![[0; 5120]; count];
            team.compute(&input, &jobs, &mut answer).unwrap();
            for (r, (row, &(_, _, exact, gpu))) in answer.iter().zip(singles.iter().cycle()).enumerate() {
                let [cpu, card] = differences(row, exact, gpu);
                assert!(cpu <= 1e-3 && cpu <= card && card.is_finite(),
                    "layer 20 expert 345 row {r} of {count}, relative L2 CPU {cpu} and card {card}");
            }
        }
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
                        let blocks = picks.chunks(processor::LIMIT).map(|p| Request::new(experts[key], p).unwrap()).collect::<Vec<_>>();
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

/// The next of a fixed row of numbers (xorshift).
fn draw(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn what_the_cards_leave_of_an_expert_and_what_they_take_make_the_whole() {
    const BLOCKS: usize = 18;
    let mut state = 0x9e37_79b9_7f4a_7c15;
    // Two experts of random codes. A scale is 2^(byte - 127).
    let mut bytes = vec![0u8; 8 * BYTES];
    for word in bytes.as_chunks_mut::<8>().0 {
        *word = draw(&mut state).to_le_bytes();
    }
    let scales = |quarter: usize| [quarter * BYTES + 1152 * 2560..quarter * BYTES + 1152 * 2720, quarter * BYTES + 1152 * 2720 + 5120 * 288..(quarter + 1) * BYTES];
    for area in (0..8).flat_map(scales) {
        for scale in &mut bytes[area] {
            *scale = 118 + *scale % 3;
        }
    }
    // Rows of numbers between 1/4 and 1, either sign.
    let x: Vec<processor::Row> = (0..3)
        .map(|_| std::array::from_fn(|_| (draw(&mut state) & 0x83ff) as u16 | (13 + (draw(&mut state) & 1) as u16) << 10))
        .collect();
    let expert = |bytes: &'static [u8], k: usize| std::array::from_fn(|q| Quarter::record(&bytes[(4 * k + q) * QUARTER..][..QUARTER]).unwrap());
    let picks = [Pick { row: 0, weight: 0.5 }, Pick { row: 2, weight: 1.25 }];
    let whole: &'static [u8] = quarters(&bytes).leak();
    let only_first = |done: usize| -> &'static [u8] {
        let mut bytes = whole.to_vec();
        for quarter in bytes.chunks_exact_mut(QUARTER).skip(4) {
            // Zero the codes of each omitted block. The scales elsewhere in its word stay intact.
            let down = &mut quarter[1152 * (2560 + 8 * 8)..][..5120 * 288];
            for row in down.chunks_exact_mut(BLOCKS * 512) {
                row[done * 512..].fill(0);
            }
        }
        bytes.leak()
    };
    let cores = processor::cores(4).unwrap();
    processor::with_workers(&cores, x.len(), |team| {
        let mut sum = |jobs: &[Request<'static>]| {
            let mut y = vec![[0; 5120]; x.len()];
            team.compute(&x, jobs, &mut y).unwrap();
            y.concat().into_iter().map(half).collect::<Vec<_>>()
        };
        let norm = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
        let other = Request::new(expert(whole, 0), &picks[..1]).unwrap();
        let alone = sum(&[other]);
        let all = sum(&[other, Request::new(expert(whole, 1), &picks).unwrap()]);
        for done in [1, 5, 10, 15, 17] {
            let left = sum(&[other, Request::new(expert(whole, 1), &picks).unwrap().after(done).unwrap()]);
            let taken = sum(&[Request::new(expert(only_first(done), 1), &picks).unwrap()]);
            let off: Vec<f64> = (0..all.len()).map(|i| left[i] + taken[i] - all[i]).collect();
            assert!(norm(&off) < 2e-3 * norm(&all), "{done} blocks: {} of {}", norm(&off), norm(&all));
            let rest: Vec<f64> = left.iter().zip(&alone).map(|(left, alone)| left - alone).collect();
            assert!(norm(&taken) > 0.1 * norm(&all) && norm(&rest) > 0.1 * norm(&all), "{done} blocks: {} and {} of {}", norm(&taken), norm(&rest), norm(&all));
        }
        assert!(Request::new(expert(whole, 1), &picks).unwrap().after(BLOCKS).is_err());
        let part = Request::new(expert(whole, 1), &picks).unwrap().after(5).unwrap();
        assert!(team.compute(&x, &[part, other], &mut vec![[0; 5120]; x.len()]).is_err(), "a part that is not the last");
    })
    .unwrap();
}
