// SPDX-License-Identifier: Apache-2.0
//! Replay a real HONEYPOT_TRACE_STAGED short.log with all twelve cards.
//! HONEYPOT_SHORT_TRACE=... ./build.sh OUT test -p desk --test deepseek_cuts -- --ignored --nocapture

use desk::{DeepSeekV41, Model, Pos, Reading, Rows};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};

#[derive(Default)]
struct Piece {
    shape: Option<(u32, u32)>,
    seen: [bool; 12],
    links: [bool; 12],
    us: [f64; 12],
}

/// Effective layers and rows, per read.rs::last_rows. Past layer 20 the
/// unfinished side of attention still has to make the compressed keys.
/// Estimate that part at 35% of a layer. P does no compression.
fn work(rows: u32, after: u32, board: usize) -> [f64; 2] {
    if board == 0 {
        return [1., rows as f64];
    }
    let (mut layers, mut live) = (0., 0.);
    for i in if board == 1 { 14..28 } else { 28..40 } {
        if i > 20 && after >= 256 + 127 * (39 - i) {
            break;
        }
        let keep = if i < 20 {
            rows
        } else {
            let need: u32 = if i == 39 { 1 } else { 256 + 127 * (38 - i) };
            let n = need.saturating_sub(after).min(rows);
            let end = u32::from(rows % 64 == 1);
            if n == 0 {
                0
            } else {
                rows.min((n - end).div_ceil(64).max(2) * 64 + end)
            }
        };
        layers += if keep == 0 { 0.35 } else { 1. };
        live += if board == 1 {
            0.35 * rows as f64 + 0.65 * keep as f64
        } else {
            keep as f64
        };
    }
    [layers, live]
}

fn traces() -> BTreeMap<u64, Piece> {
    let file = std::env::var_os("HONEYPOT_SHORT_TRACE").expect("provide the short-prompt trace");
    let mut bill: BTreeMap<u64, Piece> = BTreeMap::new();
    for line in BufReader::new(std::fs::File::open(file).unwrap()).lines() {
        let line = line.unwrap();
        let mut fields = line.split_ascii_whitespace();
        let Some(kind @ ("stage-steps" | "stage-door")) = fields.next() else {
            continue;
        };
        let piece = bill
            .entry(fields.next().unwrap().parse().unwrap())
            .or_default();
        let rank: usize = fields.next().unwrap().parse().unwrap();
        if kind == "stage-steps" {
            let number = |label| {
                line.split_once(label)
                    .unwrap()
                    .1
                    .split(',')
                    .next()
                    .unwrap()
                    .parse::<u32>()
                    .unwrap()
            };
            let shape = (number("rows: "), number("after: "));
            assert!(
                (1..=4092).contains(&shape.0),
                "INCONCLUSIVE: invalid row count"
            );
            assert!(
                !piece.seen[rank] && piece.shape.is_none_or(|s| s == shape),
                "INCONCLUSIVE: inconsistent shapes"
            );
            piece.seen[rank] = true;
            piece.shape = Some(shape);
        } else {
            let door = fields.next().unwrap();
            assert!(fields.next().unwrap().parse::<usize>().unwrap() > 0);
            let us: f64 = fields.next().unwrap().parse().unwrap();
            assert!(us.is_finite() && us >= 0. && fields.next().is_none());
            if door == "links_stage" {
                assert!(!piece.links[rank], "INCONCLUSIVE: duplicate stage time");
                piece.links[rank] = true;
            }
            // X only packs an outbound stage, so include its measured
            // launch. On Y and P the same door also waits for input.
            if door != "links_receipt" && (rank < 4 || door != "links_stage") {
                piece.us[rank] += us;
            }
        }
    }
    for p in bill.values() {
        assert!(p.seen.iter().all(|&s| s), "INCONCLUSIVE: missing rank");
        assert!(
            p.links.iter().all(|&s| s),
            "INCONCLUSIVE: missing stage time"
        );
    }
    bill
}

/// Least squares for time = setup * layers + slope * live rows.
fn fit(bill: &BTreeMap<u64, Piece>, board: usize) -> [f64; 2] {
    let (mut xx, mut xy, mut yy, mut xt, mut yt) = (0., 0., 0., 0., 0.);
    for p in bill.values() {
        let (n, after) = p.shape.unwrap();
        let [x, y] = work(n, after, board);
        let us = &p.us[4 * board..4 * board + 4];
        assert!(
            x == 0. || us.iter().all(|&t| t > 0.),
            "INCONCLUSIVE: missing steps"
        );
        let t = us.iter().sum::<f64>() / 4.;
        xx += x * x;
        xy += x * y;
        yy += y * y;
        xt += x * t;
        yt += y * t;
    }
    let det = xx * yy - xy * xy;
    assert!(
        det > 0.,
        "INCONCLUSIVE: insufficient widths on board {board}"
    );
    let terms = [(xt * yy - yt * xy) / det, (yt * xx - xt * xy) / det];
    let unit = if board == 0 { "piece" } else { "layer" };
    println!("ESTIMATE board {board}, us per {unit} and per live row {terms:?}");
    assert!(
        terms.iter().all(|x| *x > 0.),
        "INCONCLUSIVE: nonpositive cost on board {board}"
    );
    terms
}

#[derive(Clone, Copy, Default)]
struct Line {
    end: [f64; 3],
    host: f64,
    upload: f64,
    // All three stages must return before the oldest bank can rotate.
    returns: [f64; 3],
}

impl Line {
    fn issue(&mut self, prices: &[[f64; 2]; 3], n: u32, after: u32, outbound: f64) {
        let cost = |b: usize| {
            let [l, r] = work(n, after, b);
            l * prices[b][0] + r * prices[b][1]
        };
        let rows = n as f64;
        self.host = self.host.max(self.returns[0]) + 13000. * rows / 4092.;
        self.upload = self.host.max(self.upload) + 10000. * rows / 4092.;
        self.end[0] = self.end[0].max(self.upload) + cost(0);
        let xy = (64. + rows * 20484.) / 5673.;
        self.end[1] = self.end[1].max(self.end[0] + xy) + cost(1);
        let bytes = 64. + rows * if after >= 1653 { 89. } else { 22621. };
        let yp = bytes * (1. / outbound + 1. / 5216.);
        self.end[2] = self.end[2].max(self.end[1] + yp) + cost(2);
        self.returns.rotate_left(1);
        self.returns[2] = self.end[2];
    }
}

fn chosen(n: u32) -> Vec<u32> {
    let model = DeepSeekV41::three_stages();
    let mut r = Reading {
        began: Pos::ZERO,
        at: Pos::ZERO,
        end: Pos(n),
        every_row: false,
        from_edge: true,
    };
    let mut cuts = vec![];
    while r.at < r.end {
        let c = model.next_chunk(&r);
        assert!(c.rows > Rows(0) && c.rows <= Rows(4092));
        r.at = r.at.plus(c.rows);
        cuts.push(c.rows.0);
    }
    assert_eq!(r.at, r.end);
    cuts
}

// Search only the suffix. The full 4092-row prefix and the five-age
// assisted drain are shared, so quote savings rather than charging a
// measured assisted tick as if it were one ordinary cut.
#[test]
#[ignore = "needs all three boards of the short read trace"]
fn compare() {
    let bill = traces();
    let prices = std::array::from_fn(|b| fit(&bill, b));
    // Host measurements, 6 and 7, 29 Dec. Two senders sharing the
    // switch and one sender alone. Sample the bands between targets too.
    let targets = [
        1024u32, 2048, 4096, 6695, 8192, 16384, 30000, 32768, 65536, 128000, 131072, 256000,
        262144, 500000,
    ];
    for outbound in [2352., 5590.] {
        let mut worst = (0., 0);
        let bands = (512..7164).step_by(128).filter(|n| !targets.contains(n));
        for n in targets.into_iter().chain(bands) {
            let prefix = n.saturating_sub(3072) / 4092;
            let rem = n - prefix * 4092;
            let mut line = Line::default();
            // At most three prior returns can affect this choice.
            for _ in 0..prefix.min(3) {
                line.issue(&prices, 4092, 3072, outbound);
            }
            let time = |cuts: &[u32]| {
                let mut a = rem;
                let mut path = line;
                for &rows in cuts {
                    a -= rows;
                    path.issue(&prices, rows, a, outbound);
                }
                assert_eq!(a, 0);
                (path.end[2] - line.end[0]) / 1000.
            };
            // Prior rule. Below 2048 one piece, otherwise three
            // rounded thirds and any head long enough to stand alone.
            let old = if n < 2048 {
                vec![rem]
            } else if rem >= 3072 + 64 {
                vec![rem - 3072, 1024, 1024, 1024]
            } else {
                let side = rem.min(3072).div_ceil(192) * 64;
                vec![rem - 2 * side, side, side]
            };
            let mut best = old.clone();
            let mut ms = time(&old);
            let mut try_end = |tail: &[u32]| {
                let Some(head @ 64..=4092) = rem.checked_sub(tail.iter().sum()) else {
                    return;
                };
                let cuts = [std::slice::from_ref(&head), tail].concat();
                let candidate = time(&cuts);
                if candidate < ms {
                    best = cuts;
                    ms = candidate;
                }
            };
            let actual = chosen(n);
            let suffix = &actual[prefix as usize..];
            if prefix >= 6 {
                // The assisted prefix has a fixed cost. Keep exactly 40
                // stripes for the final ring, in one to four pieces.
                // A second full prefix would change the assisted count.
                assert!((64..4092).contains(&(rem - 2560)));
                try_end(&[2560]);
                for last in (256..=2304).step_by(64) {
                    try_end(&[2560 - last, last]);
                    for middle in (256..=2304 - last).step_by(64) {
                        let first = 2560 - last - middle;
                        try_end(&[first, middle, last]);
                        for split in (256..=first - 256).step_by(64) {
                            try_end(&[first - split, split, middle, last]);
                        }
                    }
                }
                let thirds = time(&[rem - 2560, 768, 896, 896]);
                println!(
                    "ESTIMATE assisted {n} at {outbound} MB/s, 2560 rounded thirds {thirds:.2} ms, chosen saves {:.2} ms over thirds, {:.2} ms over original",
                    thirds - time(suffix),
                    time(&old) - time(suffix)
                );
            } else {
                try_end(&[]);
                for last in (256..=3072.min(rem)).step_by(64) {
                    try_end(&[last]);
                    for second in (256..=3072 - last).step_by(64) {
                        try_end(&[second, last]);
                        for tail in (2560..=3072).step_by(128) {
                            if tail >= last + second + 256 {
                                try_end(&[tail - last - second, second, last]);
                            }
                        }
                    }
                }
            }
            if prefix < 6 && time(suffix) - ms > worst.0 {
                worst = (time(suffix) - ms, n);
            }
            if targets.contains(&n) {
                // Ordinary prompts include the full prefix. Assisted
                // totals need the measured long read plus this delta.
                let (scope, add) = if prefix < 6 {
                    ("first", line.end[0] / 1000.0)
                } else {
                    ("suffix", 0.)
                };
                println!(
                    "ESTIMATE {n} at {outbound} MB/s, {scope} ms before {:.1}, best {:.1} {best:?}, chosen {:.1} {suffix:?}",
                    time(&old) + add,
                    ms + add,
                    time(suffix) + add
                );
            }
        }
        println!(
            "ESTIMATE largest sampled ordinary gap to grid at {outbound} MB/s {:.2} ms at {} rows",
            worst.0, worst.1
        );
    }
}

/// The grid at both outbound rates, grouping into 64-row stripes.
/// For the 4096 band use the same ending after a full prefix as without
/// it. E.g. after 4092 rows of 8192, 4100 - 1280 - 576 = 2244.
/// The last 2816 rows of 6695 cover 18 * 127 + 256 with 274 spare.
#[test]
fn three_boards_follow_the_short_read_trace() {
    use desk::Depth;
    assert_eq!(chosen(1024), [576, 448]);
    // With unequal quarters keep the one complete pass in stages::planes.
    assert_eq!(chosen(1026), [1026]);
    assert_eq!(chosen(2048), [896, 768, 384]);
    assert_eq!(chosen(4096), [2240, 1280, 576]);
    assert_eq!(chosen(6695), [3879, 1408, 960, 448]);
    assert_eq!(chosen(8192), [4092, 2244, 1280, 576]);
    assert_eq!(chosen(16384), [4092, 4092, 4092, 2252, 1280, 576]);
    let model = DeepSeekV41::three_stages();
    let mut read = Reading {
        began: Pos(16),
        at: Pos(16),
        end: Pos(16 + 6695),
        every_row: false,
        from_edge: false,
    };
    for (rows, depth) in [
        (3879, Depth::First { layers: 21 }),
        (1408, Depth::All),
        (960, Depth::All),
        (448, Depth::All),
    ] {
        let cut = model.next_chunk(&read);
        assert_eq!((cut.rows, cut.depth), (Rows(rows), depth));
        read.at = read.at.plus(cut.rows);
    }
    assert_eq!(read.at, read.end);
    read.at = read.began;
    read.every_row = true;
    assert_eq!(model.next_chunk(&read).depth, Depth::All);
}

/// Full cuts before an ordinary ending leave 3072 rows. A skipped
/// head always leaves at least 18 * 127 + 256 = 2542 valid rows. Check
/// every boundary and every possible residue of the 64-row alignment.
#[test]
fn every_suffix_keeps_the_final_window() {
    use desk::Depth;
    let model = DeepSeekV41::three_stages();
    for n in 1..=7 * 4092 + 3072 {
        let mut r = Reading {
            began: Pos::ZERO,
            at: Pos::ZERO,
            end: Pos(n),
            every_row: false,
            from_edge: true,
        };
        while r.at < r.end {
            let cut = model.next_chunk(&r);
            assert!((n.min(64)..=4092).contains(&cut.rows.0));
            r.at = r.at.plus(cut.rows);
            assert!(r.at <= r.end);
            if let Depth::First { layers } = cut.depth {
                assert_eq!(layers, 21);
                let min = if n >= 27624 {
                    2560
                } else if cut.rows == Rows(4092) {
                    3072
                } else {
                    2542
                };
                assert!(n - r.at.0 >= min);
            }
        }
    }
}

/// Check the whole cold schedule either side of every full pass, both
/// before and after reserving the new and old tails. A residual 1..63
/// rows borrows a stripe from the previous pass to stand alone.
#[test]
fn assisted_boundaries() {
    for k in 6..=256 {
        for extra in [0, 2560, 3072] {
            for delta in [-65, -64, -63, -1, 0, 1, 63, 64, 65] {
                let n = (k * 4092 + extra + delta) as u32;
                if !(27624..=1_048_576).contains(&n) {
                    continue;
                }
                let head = n - 2560;
                let mut expected = vec![4092; (head / 4092) as usize];
                match head % 4092 {
                    0 => (),
                    rest @ 1..=63 => {
                        expected.pop();
                        expected.extend([4028, 64 + rest]);
                    }
                    rest => expected.push(rest),
                }
                expected.extend([1216, 896, 448]);
                assert_eq!(chosen(n), expected, "at {n}");
            }
        }
    }
}

/// Check every supported assisted length. End all the reads at the same
/// position so the prompt can be shared. Jump over identical full passes
/// to the last one that could lend a stripe. As at 1536 + 18 * 127 = 3822,
/// a skipped head makes the ring unusable through both intermediate cuts.
#[test]
fn every_assisted_length_keeps_its_ring() {
    use desk::{Depth, Word};
    use std::sync::Arc;

    const END: u32 = 1_048_576;
    let prompt: Arc<[Word]> = [Word(2581), Word(270), Word(9637)]
        .into_iter()
        .cycle()
        .take(END as usize)
        .collect();
    let model = DeepSeekV41::three_stages();
    for n in 27624..=END {
        let began = END - n;
        let before = ((n - 2560) / 4092 - 1) * 4092;
        let mut r = Reading {
            began: Pos(began),
            at: Pos(began + before),
            end: Pos(END),
            every_row: false,
            from_edge: false,
        };
        let mut mem = model.unused();
        model.ordered(&mut mem, r.at, &prompt);
        while r.at.0 < END - 2560 {
            let cut = model.next_chunk(&r);
            assert_eq!(cut.depth, Depth::First { layers: 21 }, "at {n}");
            assert!((64..=4092).contains(&cut.rows.0));
            r.at = r.at.plus(cut.rows);
            model.ordered(&mut mem, r.at, &prompt);
            assert_eq!(mem.ring.from, Pos(r.at.0 + 18 * 127), "at {n}");
        }
        assert_eq!(r.at, Pos(END - 2560), "at {n}");
        // 2560 - 2286 = 274. Only the final 448 rows can complete
        // the exact window and evict the extra 18 rows.
        for (rows, oldest) in [(1216, END - 274), (896, END - 274), (448, END - 256)] {
            let cut = model.next_chunk(&r);
            assert_eq!((cut.rows, cut.depth), (Rows(rows), Depth::All), "at {n}");
            r.at = r.at.plus(cut.rows);
            model.ordered(&mut mem, r.at, &prompt);
            assert_eq!(mem.ring.from, Pos(oldest), "at {n}");
            assert_eq!(mem.ring.end, r.at);
        }
        assert_eq!(r.at, r.end);
    }
}

/// A shorter issue limit in Desk::read_rows may interrupt a full cut.
/// 8192 - 1200 leaves 6992 rows. End at 4092 before the 4100-row suffix.
#[test]
fn cut_short_by_an_issue_limit() {
    let model = DeepSeekV41::three_stages();
    let r = Reading {
        began: Pos::ZERO,
        at: Pos(1200),
        end: Pos(8192),
        every_row: false,
        from_edge: true,
    };
    assert_eq!(model.next_chunk(&r).rows, Rows(4092 - 1200));
}

/// Eighteen layers reach back 127 positions each. If we have just cut at
/// 1536, the earliest exact row again is 1536 + 2286 = 3822. Until then a
/// cancelled read cannot supply another question. At 4096 the whole ring
/// 3840..4096 is exact, with 18 rows to spare.
#[test]
fn shortened_head_does_not_lend_an_unfinished_ring() {
    use desk::Word;
    use std::sync::Arc;

    let prompt: Arc<[Word]> = [Word(2581), Word(270), Word(9637)]
        .into_iter()
        .cycle()
        .take(4096)
        .collect();
    let model = DeepSeekV41::three_stages();
    let mut mem = model.unused();
    model.ordered(&mut mem, Pos(1536), &prompt);
    assert_eq!(mem.ring.from, Pos(3822));
    model.ordered(&mut mem, Pos(3200), &prompt);
    assert_eq!(mem.ring.from, Pos(3822));
    model.ordered(&mut mem, Pos(4096), &prompt);
    assert_eq!(mem.ring.from, Pos(3840));
}

/// A prompt whose end is read by itself: until that end is ordered nobody can go on, and behind it from every place that has 127 rows
/// of the ring before it. The layers behind the last source have no row before the end's first one.
#[test]
fn an_end_by_itself_fills_the_rings_alone() {
    use desk::{Depth, Ending, Start, Word};
    use std::sync::Arc;

    let model = DeepSeekV41 { ending: Ending::Alone, ..DeepSeekV41::three_stages() };
    for (began, end) in [(0, 768), (0, 984), (0, 6695), (4080, 4080 + 9001)] {
        let prompt: Arc<[Word]> = (0..end).map(|i| Word(i % 1009)).collect();
        let longer: Vec<_> = prompt.iter().copied().chain([Word(2581); 100]).collect();
        let mut read = Reading { began: Pos(began), at: Pos(began), end: Pos(end), every_row: false, from_edge: began == 0 };
        let mut memory = model.unused();
        let mut last = Depth::All;
        while read.at < read.end {
            assert_eq!(model.pick_up(&memory, None, &longer), None, "{began}..{end} at {}", read.at.0);
            let cut = model.next_chunk(&read);
            read.at = read.at.plus(cut.rows);
            last = cut.depth;
            model.ordered(&mut memory, read.at, &prompt);
        }
        assert_eq!(last, Depth::Alone { from: 20 });
        assert_eq!((memory.ring.from, memory.ring.end), (Pos(end - 256), Pos(end)));
        // The same words and more: from the last multiple of 16 that is 16 before the end.
        let at = end / 16 * 16 - 16;
        assert_eq!(model.pick_up(&memory, None, &longer), Some(Start::Slot { at: Pos(at), from_copy: false }));
    }
}
