// SPDX-License-Identifier: Apache-2.0
//! How long this machine's processor takes for the experts of one layer, each read from memory: expert-pace [ROUNDS] [CORES].
//! For 1, 2, 3, 4 and 6 experts of one row each, then for one expert of 4, 16 and 64 rows: microseconds an expert in the middle of all rounds, the fastest tenth's, the fastest.
//! The weights are drawn, not a model's: the arithmetic takes as long for any. The first two quarters of an expert lie beside the first half of the cores, the others beside
//! the second half, as the server lays them.
use deepseek::processor::{self, LIMIT, Pick, Quarter, Request, Row};
use pack::deepseek::{QUARTER as BYTES, words::{self, PLANES, QUARTER}};
use std::time::Instant;

const EXPERTS: usize = 48;

unsafe extern "C" {
    fn sched_setaffinity(pid: i32, bytes: usize, mask: *const [u64; 16]) -> i32;
}

/// Codes of any kind, and scales near 2^-9.
fn draw(quarter: &mut [u8], state: &mut u64) {
    for word in quarter.as_chunks_mut::<8>().0 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *word = state.to_le_bytes();
    }
    let (up, down) = quarter.split_at_mut(1152 * 2720);
    for scale in up[1152 * 2560..].iter_mut().chain(&mut down[5120 * 288..]) {
        *scale = 117 + *scale % 4;
    }
}

/// `EXPERTS` pairs of quarters, written by a thread on this core: their pages come from the memory beside it.
fn half(core: usize, seed: u64) -> &'static [u8] {
    std::thread::spawn(move || {
        let mut mask = [0; 16];
        mask[core / 64] = 1 << (core % 64);
        // SAFETY: a complete mask, for this thread only.
        assert_eq!(unsafe { sched_setaffinity(0, size_of_val(&mask), &raw const mask) }, 0, "no thread on core {core}");
        let mut state = seed;
        let mut original = vec![0u8; BYTES];
        let mut bytes = vec![0u8; EXPERTS * 2 * QUARTER];
        for quarter in bytes.chunks_exact_mut(QUARTER) {
            draw(&mut original, &mut state);
            let mut from = original.as_slice();
            let mut to = quarter;
            for (half, &[codes, scales]) in PLANES.as_chunks::<2>().0.iter().enumerate() {
                to.split_off_mut(..codes).unwrap().copy_from_slice(from.split_off(..codes).unwrap());
                words::pack(half, from.split_off(..codes / 16).unwrap(), to.split_off_mut(..scales).unwrap()).unwrap();
            }
        }
        &*bytes.leak()
    })
    .join()
    .expect("memory for the experts")
}

fn main() -> std::io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let number = |k: usize, or: usize| args.get(k).map_or(or, |n| n.parse().expect("a number"));
    let (rounds, count) = (number(0, 25), number(1, 12));
    let cores = processor::cores(count)?;
    let halves = [half(cores[0], 0x9e37_79b9_7f4a_7c15), half(cores[count / 2], 0x2545_f491_4f6c_dd1d)];
    let expert = |k: usize| std::array::from_fn(|q| Quarter::record(&halves[q / 2][(2 * k + q % 2) * QUARTER..][..QUARTER]).expect("a quarter"));
    let x: Vec<Row> = (0..64).map(|row| std::array::from_fn(|i| ((i * 37 + row * 101) % 0x8400) as u16 & 0x83ff | 13 << 10)).collect();
    processor::with_workers(&cores, x.len(), |team| {
        let mut next = 0;
        for (experts, rows) in [(1, 1), (2, 1), (3, 1), (4, 1), (6, 1), (1, 4), (1, 16), (1, 64)] {
            let picks: Vec<_> = (0..rows).map(|row| Pick { row, weight: 0.25 }).collect();
            let mut out = vec![[0; 5120]; rows];
            let mut times: Vec<_> = (0..rounds)
                .map(|_| {
                    let mut jobs = vec![];
                    for _ in 0..experts {
                        jobs.extend(picks.chunks(LIMIT).map(|picks| Request::new(expert(next % EXPERTS), picks).expect("a request")));
                        next += 1;
                    }
                    let start = Instant::now();
                    team.compute(&x[..rows], &jobs, &mut out).expect("an answer");
                    let us = start.elapsed().as_secs_f64() * 1e6 / experts as f64;
                    assert!(out.iter().all(|row| row.iter().any(|&v| v & 0x7fff != 0)));
                    us
                })
                .collect();
            times.sort_by(f64::total_cmp);
            println!("{experts} experts, {rows:2} rows: {:7.1} {:7.1} {:7.1} us an expert", times[rounds / 2], times[rounds / 10], times[0]);
        }
    })
}
