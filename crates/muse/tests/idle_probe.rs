// SPDX-License-Identifier: Apache-2.0
//! Check that Muse's blank round (with -1 word and place sentinels) and the runner's idle probe leave every kept chat alone across 1, 2 and 4 cards.

use desk::{Ask, Desk, Draw, Order, Question, Said};
use doors::{Launch, On, Spot, Use};
use json::Value;
use model::{Family, Letter, Part, Step, Wishes, numbers};
use muse::{FAMILY, Muse};
use pack::{Head, Layout, Rank, Weight};
use std::collections::BTreeMap;
use units::{Pos, Rows, Time, Word};

fn sizes() -> json::Object {
    let every_fourth = |all: &str, window: &str| (0..52).map(|k| if k % 4 == 3 { all } else { window }).collect::<Vec<_>>().join(",");
    let text = format!(
        r#"{{"head_dim": 128, "hidden_size": 6656, "intermediate_size": 19968, "num_attention_heads": 32, "num_key_value_heads": 2, "num_hidden_layers": 52,
        "vocab_size": 202048, "padded_vocab_size": 202240, "max_position_embeddings": 1048576, "sliding_window": 2048, "rms_norm_eps": 1e-05, "post_norm_eps": 1e-08,
        "qk_scale_factor": 3.87, "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0, "rope_parameters": {{"rope_theta": 500000.0, "rope_type": "default"}},
        "layer_types": [{}], "layer_rope_theta": [{}]}}"#,
        every_fourth("\"full_attention\"", "\"sliding_attention\""),
        every_fourth("0", "500000.0"),
    );
    let Value::Object(sizes) = json::parse(text.as_bytes()).unwrap() else { panic!("not an object") };
    sizes
}

fn head_for(rank: usize, cards: usize) -> Head {
    let mut tensors: Vec<Weight> = vec![];
    let mut end = 0usize;
    let mut add = |name: String, layout: Layout, shape: Vec<usize>, bytes: usize| {
        let offset = end.next_multiple_of(256);
        tensors.push(Weight { name, layout, shape, offset, bytes });
        end = offset + bytes;
    };
    let mut scale = 0.0;
    let mut matrices = |names: &[(String, usize, usize)], rows: bool| {
        for (name, n, k) in names {
            scale += 0.001;
            let layout = if rows { Layout::Nvfp4Rows { global_scale: scale } } else { Layout::Qpn2 { global_scale: scale } };
            add(name.clone(), layout, vec![*n, *k], n * k / 2);
        }
        for (name, n, k) in names {
            add(format!("{name}_scale"), if rows { Layout::Nvfp4RowsScales } else { Layout::Qpn2Scales }, vec![*n, k / 16], n * k / 16);
        }
    };
    let q = 4096 / cards;
    let kv = if cards == 1 { 256 } else { 128 };
    let mlp = 19_968 / cards;
    let vocab = 202_240 / cards;
    matrices(&[("embed_tokens.weight".into(), 202_240, 6656)], true);
    for k in 0..52 {
        let name = |part: &str, n, w| (format!("layers.{k}.{part}.weight"), n, w);
        matrices(&[name("self_attn.q_proj", q, 6656), name("self_attn.gate_proj", q, 6656), name("self_attn.k_proj", kv, 6656), name("self_attn.v_proj", kv, 6656)], false);
        matrices(&[name("self_attn.o_proj", 6656, q)], false);
        matrices(&[name("mlp.gate_proj", mlp, 6656), name("mlp.up_proj", mlp, 6656)], false);
        matrices(&[name("mlp.down_proj", 6656, mlp)], false);
    }
    matrices(&[("lm_head.weight".into(), vocab, 6656)], false);
    let norms = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"];
    for name in (0..52).flat_map(|k| norms.map(|norm| format!("layers.{k}.{norm}.weight"))).chain(["norm.weight".into()]) {
        add(name, Layout::Fp16, vec![6656], 13_312);
    }
    Head {
        family: FAMILY.into(),
        sizes: sizes(),
        rank: Rank::new(rank, cards).unwrap(),
        drafter: None,
        pictures: false,
        tokenizer: "tokenizer.json".into(),
        chat_form: "chat_template.jinja".into(),
        fingerprint: "0".repeat(64),
        data_bytes: end.next_multiple_of(2 << 20),
        tensors,
        crc32c: vec![],
    }
}

#[derive(Default)]
struct Marks(BTreeMap<u64, (u64, String)>);

impl Marks {
    fn mark(&mut self, at: u64, end: u64, by: String) {
        if at >= end {
            return;
        }
        self.clear(at, end);
        self.0.insert(at, (end, by));
    }

    fn clear(&mut self, at: u64, end: u64) {
        if at >= end {
            return;
        }
        let cut: Vec<_> = self.0.range(..end).rev().take_while(|(_, (e, _))| *e > at).map(|(&a, (e, w))| (a, *e, w.clone())).collect();
        for (a, e, w) in cut {
            self.0.remove(&a);
            if a < at {
                self.0.insert(a, (at, w.clone()));
            }
            if e > end {
                self.0.insert(end, (e, w));
            }
        }
    }

    fn hits(&self, at: u64, end: u64) -> Vec<(u64, u64, &str)> {
        if at >= end {
            return vec![];
        }
        self.0.range(..end).rev().take_while(|(_, (e, _))| *e > at).map(|(&a, (e, w))| (a.max(at), (*e).min(end), w.as_str())).collect()
    }
}

fn place(rank: usize, spot: Spot) -> (usize, bool) {
    match spot.on {
        On::Here => (rank, true),
        On::Peer(p) => (p as usize, true),
        On::Host => (0, false),
    }
}

fn step_touches(step: &Step) -> (&'static str, Vec<(Use, &'static str, Spot)>) {
    match step {
        Step::Run(launch) => (launch.name(), launch.touches()),
        Step::Copy { to, from } => ("copy", vec![(Use::In, "from", *from), (Use::Out, "to", *to)]),
    }
}

fn read_i32s(room: &[u8], parts: &[(Spot, usize)], spot: Spot) -> Option<Vec<i32>> {
    let (area, begin) = parts.iter().find(|(s, _)| s.on == spot.on && s.at <= spot.at && spot.end() <= s.end())?;
    let at = begin + (spot.at - area.at) as usize;
    Some(numbers(&room[at..at + spot.bytes as usize]).collect())
}

fn run_chat(desk: &mut Desk<desk::Batching>, parts: &mut [muse::Share], now: &mut Time, turn: &mut u32) -> (Vec<Order>, Vec<Word>) {
    let mut orders = vec![];
    let mut words = vec![];
    while let Some(order) = desk.next(*now) {
        for part in parts.iter_mut() {
            let mut room = vec![0u8; part.plan().letter as usize];
            let shape = part.letter(&order, &mut Letter::new(&mut room));
            let _ = part.steps(&shape);
        }
        *now = Time(now.0 + 10_000);
        let answers = order.answers().iter().map(|_| {
            *turn += 1;
            Said { words: vec![Word(1000 + *turn)], drafts: Default::default(), logs: None }
        }).collect();
        for got in desk.done(order.piece(), answers) {
            words.extend(got.words);
        }
        orders.push(order);
    }
    assert!(desk.is_idle());
    (orders, words)
}

fn setup_and_followups(cards: usize) -> (Vec<muse::Share>, Vec<Order>) {
    let heads: Vec<_> = (0..cards).map(|r| head_for(r, cards)).collect();
    let refs: Vec<_> = heads.iter().collect();
    let family = Muse::read(&refs).unwrap();
    let wishes = Wishes { chats: Some(2), longest: Some(Pos(4096)), pass: Some(Rows(512)), ..Wishes::default() };
    let mut fit = family.fit(32 << 30, &wishes).unwrap();
    let mut desk = Desk::new(fit.batching.clone(), fit.settings);
    let make = |words: Vec<Word>, most: u32| Ask {
        question: Question { prompt: words.into(), most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
        alone: false,
        every_row: false,
    };
    let mut now = Time(0);
    let mut turn = 0u32;

    let prompt0: Vec<Word> = (0..64).map(|i| Word(100 + i)).collect();
    desk.arrive(make(prompt0.clone(), 4), now).unwrap();
    let (_, ans0) = run_chat(&mut desk, &mut fit.parts, &mut now, &mut turn);

    let prompt1: Vec<Word> = (0..64).map(|i| Word(500 + i)).collect();
    desk.arrive(make(prompt1.clone(), 4), now).unwrap();
    let (_, ans1) = run_chat(&mut desk, &mut fit.parts, &mut now, &mut turn);

    // Follow-up turns reuse kept pages of both slots after an idle pause.
    now = Time(now.0 + 31_000_000);
    let mut next0 = prompt0;
    next0.extend(ans0);
    next0.extend((0..8).map(|i| Word(2000 + i)));
    desk.arrive(make(next0, 4), now).unwrap();
    let mut next1 = prompt1;
    next1.extend(ans1);
    next1.extend((0..8).map(|i| Word(3000 + i)));
    desk.arrive(make(next1, 4), now).unwrap();

    let mut follow_ups = vec![];
    while let Some(order) = desk.next(now) {
        now = Time(now.0 + 10_000);
        let answers = order.answers().iter().map(|_| {
            turn += 1;
            Said { words: vec![Word(4000 + turn)], drafts: Default::default(), logs: None }
        }).collect();
        desk.done(order.piece(), answers);
        follow_ups.push(order);
    }
    assert!(desk.is_idle());
    (fit.parts, follow_ups)
}

fn replay_follow_ups(parts: &mut [muse::Share], orders: &[Order], marks: &mut BTreeMap<(usize, bool), Marks>) -> (BTreeMap<String, String>, bool) {
    let mut violations = BTreeMap::new();
    let mut saw_kv = false;
    for order in orders {
        for (rank, part) in parts.iter_mut().enumerate() {
            let mut room = vec![0u8; part.plan().letter as usize];
            let mut letter = Letter::new(&mut room);
            let shape = part.letter(order, &mut letter);
            let letter_parts = letter.parts().to_vec();
            let letter_copies = letter.copies().to_vec();
            for (to, _) in letter_parts {
                if let Some(m) = marks.get_mut(&place(rank, to)) {
                    m.clear(to.at, to.end());
                }
            }
            for (to, from) in letter_copies {
                if let Some(m) = marks.get(&place(rank, from)) {
                    for (a, e, by) in m.hits(from.at, from.end()) {
                        violations.entry(format!("rank {rank} letter.copy <- {by}")).or_insert_with(|| format!("piece {}: bytes {}..{}", order.piece().0, a - from.at, e - from.at));
                    }
                }
                if let Some(m) = marks.get_mut(&place(rank, to)) {
                    m.clear(to.at, to.end());
                }
            }
            for step in &part.steps(&shape) {
                let (door, fields) = step_touches(step);
                for (how, field, spot) in &fields {
                    if spot.bytes == 0 || !matches!(how, Use::In | Use::InOut) {
                        continue;
                    }
                    if matches!(*field, "keys" | "values" | "table") {
                        saw_kv = true;
                    }
                    if let Some(m) = marks.get(&place(rank, *spot)) {
                        for (a, e, by) in m.hits(spot.at, spot.end()) {
                            violations.entry(format!("rank {rank} {door}.{field} <- {by}")).or_insert_with(|| format!("piece {}: bytes {}..{} of {}", order.piece().0, a - spot.at, e - spot.at, spot.bytes));
                        }
                    }
                }
                for (how, _, spot) in &fields {
                    if matches!(how, Use::Out) && spot.bytes > 0
                        && let Some(m) = marks.get_mut(&place(rank, *spot))
                    {
                        m.clear(spot.at, spot.end());
                    }
                }
            }
        }
    }
    (violations, saw_kv)
}

#[test]
fn blank_round_sentinels_touch_no_chat() {
    for cards in [1usize, 2, 4] {
        let (mut parts, follow_ups) = setup_and_followups(cards);
        let mut marks: BTreeMap<(usize, bool), Marks> = BTreeMap::new();
        for (rank, part) in parts.iter().enumerate() {
            let shape = part.recorded().swap_remove(0);
            let mut room = vec![0u8; part.plan().letter as usize];
            let mut letter = Letter::new(&mut room);
            part.blank(&shape, &mut letter);
            assert!(letter.copies().is_empty(), "{cards} cards: blank issued copies");
            let lparts = letter.parts().to_vec();
            let m = part.memory();
            assert_eq!(read_i32s(&room, &lparts, m.note.word.part(0, 4)), Some(vec![-1]));
            assert_eq!(read_i32s(&room, &lparts, m.note.common.part(0, 4)), Some(vec![-1]));
            assert_eq!(read_i32s(&room, &lparts, m.note.window.part(0, 4)), Some(vec![-1]));
            for &(spot, _) in &lparts {
                assert!(!spot.meets(m.common_tables.all) && !spot.meets(m.window_tables.all), "{cards} cards: blank wrote a page table");
                marks.entry(place(rank, spot)).or_default().mark(spot.at, spot.end(), format!("rank {rank} blank.letter"));
            }
            for step in &part.steps(&shape) {
                let places = match step {
                    Step::Run(Launch::AttentionRoundAll(d)) => Some(d.places),
                    Step::Run(Launch::AttentionRoundWindow(d)) => Some(d.places),
                    Step::Run(Launch::LinksAttend(d)) => Some(d.places),
                    Step::Run(Launch::DraftRemember(d)) => Some(d.places),
                    _ => None,
                };
                let guarded = places.is_some_and(|p| read_i32s(&room, &lparts, p).is_some_and(|v| !v.is_empty() && v.iter().all(|&x| x < 0)));
                let (door, fields) = step_touches(step);
                for (how, field, spot) in fields {
                    if matches!(how, Use::In) || spot.bytes == 0 {
                        continue;
                    }
                    // Kernels return early on place < 0 before writing KV caches (kernels/attention/round.cuh, kernels/draft/window.cuh).
                    if guarded && matches!(field, "keys" | "values") {
                        continue;
                    }
                    // Inter-card exchange boxes and split-K barrier counters reset themselves after each launch.
                    if field.starts_with("box") || field.starts_with("mail") || matches!(field, "state" | "met") {
                        continue;
                    }
                    marks.entry(place(rank, spot)).or_default().mark(spot.at, spot.end(), format!("rank {rank} blank.{door}.{field}"));
                }
            }
        }
        let (violations, saw_kv) = replay_follow_ups(&mut parts, &follow_ups, &mut marks);
        assert!(saw_kv, "{cards} cards: follow-ups did not read KV pages");
        assert!(violations.is_empty(), "{cards} cards: Muse blank round touched chat memory: {violations:?}");
    }
}

#[test]
fn idle_probe_leaves_every_chat_untouched() {
    let mut failed = Vec::new();
    for cards in [1usize, 2, 4] {
        let (mut parts, follow_ups) = setup_and_followups(cards);
        let mut marks: BTreeMap<(usize, bool), Marks> = BTreeMap::new();
        for rank in 0..parts.len() {
            let sent = runner::probe::sent(&parts, rank).unwrap();
            for &(spot, _) in &sent.parts {
                marks.entry(place(rank, spot)).or_default().mark(spot.at, spot.end(), format!("rank {rank} probe.letter"));
            }
            for &(to, _) in &sent.copies {
                marks.entry(place(rank, to)).or_default().mark(to.at, to.end(), format!("rank {rank} probe.copy"));
            }
            for step in &sent.steps {
                let (door, fields) = step_touches(step);
                for (how, field, spot) in fields {
                    if !matches!(how, Use::In) && spot.bytes > 0 {
                        marks.entry(place(rank, spot)).or_default().mark(spot.at, spot.end(), format!("rank {rank} probe.{door}.{field}"));
                    }
                }
            }
        }
        let (violations, saw_kv) = replay_follow_ups(&mut parts, &follow_ups, &mut marks);
        assert!(saw_kv, "{cards} cards: follow-ups did not read KV pages");
        if !violations.is_empty() {
            failed.push(format!("{cards} cards: {} sites (first: {:?})", violations.len(), violations.iter().next()));
        }
    }
    assert!(failed.is_empty(), "idle probe touched bytes read by later Muse orders:\n{}", failed.join("\n"));
}
