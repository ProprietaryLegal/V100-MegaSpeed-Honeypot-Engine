// SPDX-License-Identifier: Apache-2.0
//! Run each door twice, with one input spoiled on the second pass.
//! Expected results use exact binary16 values or elementary arithmetic.
use doors::{Spot, attention, head, multiply, norm};
use model::{Lay, Plan, Step};
use paper::Card;

fn card(lay: &Lay, answer: Spot) -> Card {
    Card::empty(&Plan {
        here: lay.used(),
        weights: answer.part(0, 0),
        fixed: vec![],
        kept: vec![],
        letter: lay.used() + 1024,
        answer,
    })
    .unwrap()
}
fn put(c: &mut Card, s: Spot, v: u16) {
    c.letter(|l| l.put(s).as_chunks_mut::<2>().0.fill(v.to_le_bytes())).unwrap()
}
fn at(c: &Card, s: Spot, i: usize) -> u16 {
    u16::from_le_bytes(c.read(s.part(2 * i as u64, 2)).unwrap().try_into().unwrap())
}
const ONE: u16 = 0x3c00;
const TWO: u16 = 0x4000;
const NEG: u16 = 0xbc00;

#[test]
fn first() {
    let mut l = Lay::default();
    let d = norm::First {
        rows: 2,
        width: 128,
        words: 1,
        eps: 0.,
        scale: 1.,
        word: l.take(8),
        codes: l.take(64),
        scales: l.take(8),
        next: l.take(256),
        past: l.take(512),
        hidden: l.take(512),
    };
    let mut c = card(&l, d.hidden);
    c.letter(|a| {
        a.numbers(d.word, [0, -1]);
        a.put(d.codes).fill(0xa2);
        a.put(d.scales).fill(56)
    })
    .unwrap();
    put(&mut c, d.next, ONE);
    for (code, expected) in [(0xa2, TWO), (0xaa, TWO | 0x8000)] {
        c.letter(|a| a.put(d.codes.part(0, 1))[0] = code).unwrap();
        c.run(&[d.into()]).unwrap();
        assert_eq!((at(&c, d.past, 1), at(&c, d.hidden, 0), at(&c, d.hidden, 128)), (NEG, expected, 0));
    }
}

#[test]
fn rms_and_copies() {
    let mut l = Lay::default();
    let x = l.take(256);
    let d = norm::Rms {
        rows: 1,
        width: 128,
        eps: 0.,
        gemma: false,
        input: x,
        weight: l.take(256),
        output: x,
    };
    let to = l.take(256);
    let mut c = card(&l, to);
    put(&mut c, d.weight, TWO);
    for (v, w) in [(ONE, TWO), (NEG, TWO | 0x8000)] {
        c.letter(|a| {
            a.put(to).as_chunks_mut::<2>().0.fill(v.to_le_bytes());
            a.copy(x, to)
        })
        .unwrap();
        let out = c.run(&[d.into(), Step::Copy { from: x, to }]).unwrap();
        assert_eq!(out, w.to_le_bytes().repeat(128));
    }
    let err = c
        .run(&[norm::Rms {
            weight: Spot {
                at: u64::MAX - 15,
                ..d.weight
            },
            ..d
        }
        .into()])
        .unwrap_err();
    assert!(err.contains("norm_rms") && err.contains("weight"));
}

#[test]
fn sandwich() {
    let mut l = Lay::default();
    let d = norm::Sandwich {
        rows: 1,
        width: 6656,
        post_eps: 0.,
        next_eps: 0.,
        next_gemma: true,
        hidden: l.take(13312),
        past: l.take(13312),
        post: l.take(13312),
        next: l.take(13312),
    };
    let mut c = card(&l, d.hidden);
    put(&mut c, d.post, ONE);
    put(&mut c, d.next, TWO);
    for (v, p, h) in [(TWO, 0x4200, 0x4200), (NEG, NEG, 0xc200)] {
        put(&mut c, d.hidden, v);
        put(&mut c, d.past, ONE);
        c.run(&[d.into()]).unwrap();
        assert_eq!((at(&c, d.past, 0), at(&c, d.hidden, 6655)), (p, h));
    }
}

#[test]
fn capped() {
    let mut l = Lay::default();
    let d = head::Capped {
        rows: 1,
        columns: 32,
        words: 5,
        cap: 1.,
        scores: l.take(64),
        found: l.take(1280),
        best: l.take(4),
    };
    let mut c = card(&l, d.best);
    for (v, w) in [(ONE, 1i32), (0x7e00, -1)] {
        put(&mut c, d.scores, 0);
        for (i, x) in [(1, v), (2, ONE), (5, TWO)] {
            put(&mut c, d.scores.part(2 * i, 2), x)
        }
        assert_eq!(c.run(&[d.into()]).unwrap(), w.to_le_bytes());
        assert_eq!((at(&c, d.scores, 2), at(&c, d.scores, 5)), (0x3a18, 0xfc00));
    }
}

fn panels(rows: i32) -> (Card, multiply::Plain, multiply::Split, multiply::Silu) {
    let mut l = Lay::default();
    let d = multiply::Split {
        rows,
        width: 128,
        columns: 32,
        kv_columns: 32,
        parts: 1,
        sums: None,
        met: None,
        scale: [1., 2., 3., 4.],
        codes: l.take(8192),
        scales: l.take(1024),
        bases: None,
        input: l.take(rows as u64 * 256),
        q: l.take(rows as u64 * 64),
        gate: l.take(rows as u64 * 64),
        k: l.take(rows as u64 * 64),
        v: l.take(rows as u64 * 64),
    };
    let mut c = card(&l, d.q);
    c.letter(|a| {
        a.put(d.codes).fill(0x22);
        a.put(d.scales).fill(56)
    })
    .unwrap();
    put(&mut c, d.input, ONE);
    let p = multiply::Plain {
        rows,
        width: 128,
        columns: 32,
        parts: 1,
        sums: None,
        met: None,
        scale: 1.,
        codes: d.codes,
        scales: d.scales,
        bases: None,
        input: d.input,
        output: d.q,
    };
    let s = multiply::Silu {
        rows,
        width: 128,
        columns: 32,
        parts: 1,
        sums: None,
        met: None,
        scale: [1., 1.],
        codes: d.codes,
        scales: d.scales,
        bases: None,
        input: d.input,
        output: d.q,
    };
    (c, p, d, s)
}

#[test]
fn plain() {
    let (mut c, p, _, _) = panels(1);
    // Lane 16 is output 4. Doubling the first scale adds 16 to 128.
    for (scale, y) in [(56, 0x5800), (64, 0x5880)] {
        c.letter(|a| a.put(p.scales.part(16, 1))[0] = scale).unwrap();
        c.run(&[p.into()]).unwrap();
        assert_eq!(at(&c, p.output, 4), y);
    }
    // The independent panel order in pack's layout test puts logical
    // nibbles 0..15 in this word. Read one at a time with a unit vector.
    c.letter(|a| a.put(p.codes.part(0, 8)).copy_from_slice(&0xfdb9_eca8_7531_6420u64.to_le_bytes()))
        .unwrap();
    for (i, y) in [
        0, 0x3800, ONE, 0x3e00, TWO, 0x4200, 0x4400, 0x4600, 0, 0xb800, NEG, 0xbe00, 0xc000, 0xc200, 0xc400, 0xc600,
    ]
    .into_iter()
    .enumerate()
    {
        put(&mut c, p.input, 0);
        put(&mut c, p.input.part(i as u64 * 2, 2), ONE);
        c.run(&[p.into()]).unwrap();
        assert_eq!(at(&c, p.output, 0), y, "nibble {i}");
    }
}

#[test]
fn split() {
    let (mut c, _, d, _) = panels(1);
    for (scale, y) in [(56, 0x5800), (64, 0x5880)] {
        c.letter(|a| a.put(d.scales.part(16, 1))[0] = scale).unwrap();
        c.run(&[d.into()]).unwrap();
        assert_eq!([d.q, d.gate, d.k, d.v].map(|spot| at(&c, spot, 4)), [y, 0x5c00, 0x5e00, 0x6000]);
    }
}

#[test]
fn silu() {
    let (mut c, _, _, mut s) = panels(1);
    // NumPy float16(2*x/(1+exp(-x))) at +/-1.
    for (sign, y) in [(1., 0x3dd9), (-1., 0xb84e)] {
        s.scale = [sign / 128., 2. / 128.];
        c.run(&[s.into()]).unwrap();
        assert_eq!(at(&c, s.output, 4), y);
    }
    s.scale = [1., 1.];
    for (scale, y) in [(56, 0x7400), (64, 0x7480)] {
        c.letter(|a| a.put(s.scales.part(16, 1))[0] = scale).unwrap();
        c.run(&[s.into()]).unwrap();
        assert_eq!(at(&c, s.output, 4), y);
    }
}

#[test]
fn branch() {
    let mut l = Lay::default();
    let d = attention::RoundAll {
        rows: 3,
        heads: 8,
        kv_heads: 1,
        slots: 16,
        pages: 1,
        eps: 0.,
        scale: 1.,
        length: l.take(4),
        places: l.take(12),
        table: l.take(4),
        family: l.take(12),
        gate: l.take(6144),
        k: l.take(768),
        v: l.take(768),
        q: l.take(6144),
        keys: l.take(4096),
        values: l.take(4096),
        sums: l.take(3 * 85760 * 4),
        output: l.take(6144),
    };
    let mut c = card(&l, d.output);
    c.letter(|a| {
        a.numbers(d.length, [3]);
        a.numbers(d.places, [1, -1, 0]);
        a.numbers(d.family, [1, 259, 261]);
    })
    .unwrap();
    put(&mut c, d.k, TWO);
    put(&mut c, d.q, TWO);
    put(&mut c, d.v.part(256, 256), 0x4800);
    for (last, result) in [(0x4400, ONE), (0xc400, NEG)] {
        put(&mut c, d.v.part(512, 256), last);
        c.run(&[d.into()]).unwrap();
        assert_eq!([0, 1024, 3071].map(|i| at(&c, d.output, i)), [0, TWO, result]);
        assert_eq!((at(&c, d.values, 0), at(&c, d.q, 0), at(&c, d.keys, 128)), (last, ONE, ONE));
    }
}

#[test]
fn window() {
    let mut l = Lay::default();
    let d = attention::RoundWindow {
        rows: 1,
        heads: 8,
        kv_heads: 1,
        slots: 2064,
        pages: 129,
        reach: 1,
        eps: 0.,
        scale: 1.,
        length: l.take(4),
        positions: l.take(4),
        places: l.take(4),
        table: l.take(129 * 4),
        family: l.take(4),
        angles: l.take(512),
        gate: l.take(2048),
        k: l.take(256),
        v: l.take(256),
        q: l.take(2048),
        keys: l.take(2064 * 256),
        values: l.take(2064 * 256),
        sums: l.take(85760 * 4),
        output: l.take(2048),
    };
    let keep = attention::KeepWindow {
        rows: d.rows,
        kv_heads: d.kv_heads,
        slots: d.slots,
        reach: d.reach,
        eps: d.eps,
        positions: d.positions,
        places: d.places,
        angles: d.angles,
        k: d.k,
        v: d.v,
        keys: d.keys,
        values: d.values,
    };
    let prompt = attention::PromptWindow {
        expected: 2049,
        sums: l.take(320 * 16640 * 4),
        rows: d.rows,
        heads: d.heads,
        kv_heads: d.kv_heads,
        slots: d.slots,
        pages: d.pages,
        reach: d.reach,
        eps: d.eps,
        scale: d.scale,
        length: d.length,
        positions: d.positions,
        table: d.table,
        angles: d.angles,
        q: d.q,
        gate: d.gate,
        keys: d.keys,
        values: d.values,
        output: d.output,
    };
    let rounds = attention::RoundsWindow {
        chats: 1,
        tables: 1,
        starts: l.take(8),
        whose: l.take(4),
        rows: d.rows,
        heads: d.heads,
        kv_heads: d.kv_heads,
        slots: d.slots,
        pages: d.pages,
        reach: d.reach,
        eps: d.eps,
        scale: d.scale,
        length: d.length,
        positions: d.positions,
        places: d.places,
        table: d.table,
        family: d.family,
        angles: d.angles,
        gate: d.gate,
        k: d.k,
        v: d.v,
        q: d.q,
        keys: d.keys,
        values: d.values,
        sums: d.sums,
        output: d.output,
    };
    let mut c = card(&l, d.output);
    c.letter(|a| {
        a.numbers(d.length, [2049]);
        a.numbers(rounds.starts, [0, 1]);
        a.numbers(d.places, [0]);
        a.numbers(d.family, [1]);
        a.numbers(d.table, (0..129).rev());
        a.numbers(d.angles.part(256, 256), [1f32.to_bits() as i32; 64]);
    })
    .unwrap();
    put(&mut c, d.k, TWO);
    // Rotate (1,1) by pi/2 to (-1,1), also the value of every old key.
    for i in 0..2064 {
        put(&mut c, d.keys.part(i * 256, 128), NEG);
        put(&mut c, d.keys.part(i * 256 + 128, 128), ONE);
    }
    for (pos, y) in [(2048, 0), (2049, ONE)] {
        put(&mut c, d.q, TWO);
        put(&mut c, d.values, 0);
        put(&mut c, d.values.part(pos * 256, 256), 0x6c00);
        // The same 2,048-row boundary in every shape. A single V of
        // 4096 contributes 1 after the gate if and only if it is visible.
        put(&mut c, d.keys.part(0, 256), 0);
        c.run(&[keep.into(), prompt.into()]).unwrap();
        assert_eq!((at(&c, d.keys, 0), at(&c, d.q, 0), at(&c, d.output, 1023)), (NEG, TWO, y));
        c.run(&[rounds.into()]).unwrap();
        assert_eq!((at(&c, d.q, 0), at(&c, d.output, 1023)), (NEG, y));
        put(&mut c, d.q, TWO);
        c.run(&[d.into()]).unwrap();
        assert_eq!((at(&c, d.q, 0), at(&c, d.keys, 64), at(&c, d.output, 1023)), (NEG, ONE, y));
    }
}

#[test]
fn causal_pass() {
    let mut l = Lay::default();
    let d = attention::KeepAll {
        rows: 2,
        kv_heads: 1,
        slots: 16,
        eps: 0.,
        places: l.take(8),
        k: l.take(512),
        v: l.take(512),
        keys: l.take(4096),
        values: l.take(4096),
    };
    let a = attention::PromptAll {
        expected: 2,
        sums: l.take(320 * 16640 * 4),
        rows: 2,
        heads: 8,
        kv_heads: 1,
        slots: 16,
        pages: 1,
        eps: 0.,
        scale: 1.,
        length: l.take(4),
        table: l.take(4),
        q: l.take(4096),
        gate: l.take(4096),
        keys: d.keys,
        values: d.values,
        output: l.take(4096),
    };
    let mut c = card(&l, a.output);
    c.letter(|x| {
        x.numbers(d.places, [0, 1]);
        x.numbers(a.length, [2]);
    })
    .unwrap();
    put(&mut c, d.k, TWO);
    put(&mut c, a.q, TWO);
    put(&mut c, d.v.part(0, 256), TWO);
    for (next, mean) in [(TWO, ONE), (0xc000, 0)] {
        put(&mut c, d.v.part(256, 256), next);
        c.run(&[d.into(), a.into()]).unwrap();
        // Equal scores. The second V must never affect the first output.
        assert_eq!((at(&c, a.output, 0), at(&c, a.output, 1024)), (ONE, mean));
        assert_eq!(at(&c, a.q, 0), TWO);
    }
    // The prompt's query is input only. Its first coordinate normalizes
    // to sqrt(128). With scores [-sqrt(128)/2, 0] and values [2, 0],
    // the gate gives 1/(1+exp(sqrt(128)/2)), half 0x1b21. Rounding the
    // normalized query too early gives 0x1b22.
    put(&mut c, a.q.part(2048, 256), 0);
    put(&mut c, a.q.part(2048, 2), ONE);
    put(&mut c, a.keys, 0);
    put(&mut c, a.keys.part(0, 2), 0xb800);
    put(&mut c, a.values.part(256, 256), 0);
    c.run(&[a.into()]).unwrap();
    assert_eq!(at(&c, a.output, 1024), 0x1b21);
}

#[test]
fn table_lines_and_empty_entry() {
    let mut l = Lay::default();
    let d = attention::RoundsAll {
        rows: 2,
        chats: 3,
        tables: 2,
        heads: 8,
        kv_heads: 1,
        slots: 32,
        pages: 1,
        eps: 0.,
        scale: 1.,
        starts: l.take(16),
        length: l.take(12),
        whose: l.take(12),
        places: l.take(8),
        table: l.take(8),
        family: l.take(8),
        gate: l.take(4096),
        k: l.take(512),
        v: l.take(512),
        q: l.take(4096),
        keys: l.take(8192),
        values: l.take(8192),
        sums: l.take(2 * 85760 * 4),
        output: l.take(4096),
    };
    let mut c = card(&l, d.output);
    c.letter(|a| {
        a.numbers(d.starts, [0, 1, 1, 2]);
        a.numbers(d.length, [2, 0, 2]);
        a.numbers(d.whose, [1, -1, 0]);
        a.numbers(d.places, [-1, -1]);
        a.numbers(d.table, [0, 1]);
        a.numbers(d.family, [1, 1]);
    })
    .unwrap();
    put(&mut c, d.keys, ONE);
    put(&mut c, d.k, ONE);
    put(&mut c, d.q, ONE);
    put(&mut c, d.values.part(0, 256), 0x4400);
    put(&mut c, d.values.part(4096, 256), 0xc400);
    c.run(&[d.into()]).unwrap();
    assert_eq!((at(&c, d.output, 0), at(&c, d.output, 1024)), (NEG, ONE));
    c.letter(|a| a.numbers(d.whose, [0, -1, 0])).unwrap();
    c.run(&[d.into()]).unwrap();
    assert_eq!((at(&c, d.output, 0), at(&c, d.output, 1024)), (ONE, ONE));
}

#[test]
fn tall_projection_tails() {
    // One active coordinate in the final row. Only the last 3-row
    // tile is short. A spoiled scale in column 4 must stay in Q/gate.
    let rows = 16384;
    let (mut c, p, d, s) = panels(rows);
    let plain = multiply::TallPlain {
        rows,
        width: p.width,
        columns: p.columns,
        scale: p.scale,
        codes: p.codes,
        scales: p.scales,
        input: p.input,
        output: p.output,
    };
    let split = multiply::TallSplit {
        rows,
        width: d.width,
        columns: d.columns,
        kv_columns: d.kv_columns,
        scale: d.scale,
        codes: d.codes,
        scales: d.scales,
        input: d.input,
        q: d.q,
        gate: d.gate,
        k: d.k,
        v: d.v,
    };
    let silu = multiply::TallSilu {
        rows,
        width: s.width,
        columns: s.columns,
        scale: [1., 2.],
        codes: s.codes,
        scales: s.scales,
        input: s.input,
        output: s.output,
    };
    put(&mut c, d.input, 0);
    put(&mut c, d.input.part((rows - 1) as u64 * 256, 2), ONE);
    let last = (rows - 1) as usize * 32 + 4;
    // Half(2 * SiLU(1)) and half(2 * SiLU(2)).
    for (scale, y, z) in [(56, ONE, 0x3dd9), (64, TWO, 0x430c)] {
        c.letter(|a| a.put(p.scales.part(16, 1))[0] = scale).unwrap();
        c.run(&[plain.into()]).unwrap();
        assert_eq!([last - 32, last, last + 1].map(|i| at(&c, d.q, i)), [0, y, ONE]);
        c.run(&[split.into()]).unwrap();
        assert_eq!([d.q, d.gate, d.k, d.v].map(|s| at(&c, s, last)), [y, TWO, 0x4200, 0x4400]);
        c.run(&[silu.into()]).unwrap();
        assert_eq!(at(&c, d.q, last), z);
    }
}

#[test]
fn sampled_words() {
    use doors::draw;
    // reference.witness()[0] with NaNs in padding, Dice() at predicted
    // places 70, 182, 1939. reference.draw gives IDs 0, 2 and 4.
    let mut l = Lay::default();
    let (rows, columns, words) = (3, 8, 5);
    let scores = l.take(48);
    let dice = l.take(96);
    let best = l.take(3 * 512);
    let board = l.take(8 * (3 * 768 + 480));
    let drawn = l.take(12);
    let changes = l.take(20);
    let which = l.take(4);
    let allowed = l.take(8);
    let requests = l.take(12);
    let logs = l.take(21 * 8);
    let mut c = card(&l, drawn);
    c.letter(|a| {
        for row in a.put(scores).as_chunks_mut::<16>().0 {
            let bits: [u16; 8] = [0, 46208, 47376, 48232, 49096, 0x7e00, 0x7e00, 0x7e00];
            for (dst, v) in row.as_chunks_mut::<2>().0.iter_mut().zip(bits) {
                *dst = v.to_le_bytes()
            }
        }
        let bits = |x: f32| x.to_bits() as i32;
        a.numbers(
            dice,
            [70, 182, 1939].into_iter().flat_map(|p| [bits(1.), bits(0.95), 0, 64, 7, 0, p, 0]),
        );
        a.numbers(changes, [0, 1, bits(-1.), bits(2.), bits(0.5)]);
        a.numbers(which, [0]);
        a.numbers(allowed, [0b10010, 0]);
        a.numbers(requests, [0, 2, 0]);
    })
    .unwrap();
    let pick = draw::Pick {
        rows,
        columns,
        words,
        parts: 1,
        scores,
        dice,
        board,
        drawn,
    };
    let tiles = draw::Tiles {
        rows,
        columns,
        words,
        first: 0,
        scores,
        best,
    };
    let choose = draw::Choose {
        rows,
        columns,
        words,
        parts: 1,
        best,
        dice,
        drawn,
    };
    let want = [0i32, 2, 4].map(i32::to_le_bytes).concat();
    assert_eq!(c.run(&[pick.into()]).unwrap(), want);
    c.letter(|a| a.numbers(drawn, [-1; 3])).unwrap();
    assert_eq!(c.run(&[tiles.into(), choose.into()]).unwrap(), want);
    let adjust = draw::Adjust {
        rows,
        columns,
        words,
        first: 0,
        scores,
        count: 1,
        changes,
    };
    let mask = draw::Mask {
        rows,
        columns,
        words,
        first: 0,
        scores,
        count: 1,
        which,
        allowed,
    };
    let log = draw::Logprobs {
        rows,
        columns,
        words,
        parts: 1,
        count: 1,
        requests,
        scores,
        dice,
        drawn,
        logs,
    };
    c.run(&[adjust.into(), mask.into(), pick.into(), log.into()]).unwrap();
    // Row zero now has only IDs 1 and 4. Score 1 is (-.28125 - 1)*2 - .5.
    assert_eq!([0, 1, 2, 3, 4].map(|i| at(&c, scores, i)), [64512, 49696, 64512, 64512, 49096]);
    let pairs = c.read(logs).unwrap().as_chunks::<8>().0;
    // reference.distribution for the two remaining scores.
    for (pair, (word, value)) in pairs.iter().zip([(4, -0.28307052), (4, -0.28307052), (1, -1.40025802)]) {
        assert_eq!(i32::from_le_bytes(pair[..4].try_into().unwrap()), word);
        assert!((f32::from_le_bytes(pair[4..].try_into().unwrap()) as f64 - value).abs() < 1e-7);
    }
    assert!(pairs[3..].iter().all(|s| s == &[255, 255, 255, 255, 0, 0, 128, 255]));
}
