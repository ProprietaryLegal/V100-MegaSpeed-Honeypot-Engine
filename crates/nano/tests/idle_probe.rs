// SPDX-License-Identifier: Apache-2.0
//! Check that Nano's blank round (with -1 tokens/slot and -2 places) and the runner's idle probe leave every kept chat alone on 2 and 4 cards, with and without the MTP drafter.

use desk::{Ask, Desk, Draw, Order, Question, Said, Start};
use doors::{Launch, On, Spot, Use};
use json::{Object, Value};
use model::{Family, Letter, Part, Step, Wishes, numbers};
use nano::{FAMILY, Nano, Policy, Share};
use pack::{Head, Layout, Rank, Weight, nano::{Image, Sizes, Storage}};
use std::collections::BTreeMap;
use units::{Pos, Rows, SlotNo, Time, Word};

const ORDER: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

fn params() -> Object {
    let sharing = ORDER.as_bytes().iter().map(|&c| if c == b'*' { "full" } else { "off" }).collect::<Vec<_>>().join(",");
    let raw = format!(
        r#"{{
            "dim": 3072,
            "n_layers": 72,
            "n_heads": 16,
            "head_dim": 256,
            "n_kv_heads": 1,
            "vocab_size": 262144,
            "hidden_dim": 12288,
            "max_position_embeddings": 1048576,
            "norm_eps": 1e-5,
            "squared_relu_tanh_clamp_scale": 16.0,
            "nope": "nope",
            "ffn_type": "squared_relu",
            "hybrid_layer_pattern": "{ORDER}",
            "layer_naming_convention": "megatron",
            "tied_embeddings": false,
            "unemb_logits_in_fp32": true,
            "ssmax_scaling": false,
            "gdp": {{
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "num_householder": 3,
                "output_gate": "mamba2",
                "decay": {{"activation": "softplus"}}
            }},
            "dsa": {{
                "topk": 2048,
                "head_dim": 128,
                "n_heads": 4,
                "rope_head_dim": 0,
                "norm_eps": 1e-6,
                "ssmax_scaling": false,
                "sharing": "{sharing}"
            }},
            "moe": {{
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "expert_latent_dim": 768,
                "expert_hidden_dim": 4096,
                "num_expert_groups": 1,
                "num_shared_experts": 1,
                "routed_scale": 3.16,
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "router_bias_space": "score",
                "experts_fake_quant": "mxfp4",
                "expert_latent_rms_norm": true,
                "use_load_balancing_bias": true,
                "shortcut_moe_pos1": true
            }},
            "mtp": {{
                "n_layers": 1,
                "depth": 3,
                "nope": "nope",
                "norm_strategy": "megatron",
                "target_activation_layers": "-1",
                "is_moe": true,
                "shortcut_moe": true,
                "dsa": {{
                    "topk": 2048,
                    "head_dim": 128,
                    "n_heads": 4,
                    "rope_head_dim": 0,
                    "norm_eps": 1e-6,
                    "ssmax_scaling": false
                }}
            }},
            "residual": {{
                "wide_residual": {{
                    "num_residuals": 3.0,
                    "wide_embedding": false,
                    "retention": {{"max_forget": 0.1}}
                }}
            }},
            "quantization": {{
                "block_size_in": 32,
                "block_size_out": 1,
                "qformat_weight": "fp8_e4m3",
                "use_ue8m0_for_qscales": true
            }},
            "converted": {{"PackMxfp4RoutedExperts": true}}
        }}"#
    );
    let Value::Object(obj) = json::parse(raw.as_bytes()).unwrap() else { panic!("expected object") };
    obj
}

fn heads_for(cards: usize) -> Vec<Head> {
    let params = params();
    let sizes = Sizes::read(&params).unwrap();
    let draft = Value::Object(params.clone()).at("params").field("mtp").unwrap().object().unwrap().clone();
    let image = Image::new(&sizes, Rank::new(0, cards).unwrap()).unwrap();
    let tensors: Vec<Weight> = image
        .planes
        .iter()
        .map(|p| Weight {
            name: p.name.clone(),
            layout: match p.storage {
                Storage::Half => Layout::Fp16,
                Storage::Float => Layout::Fp32,
                Storage::Codes => Layout::Mxfp4Rows,
                Storage::Scales => Layout::Mxfp4Scales,
            },
            shape: p.shape.clone(),
            offset: p.offset,
            bytes: p.bytes,
        })
        .collect();
    (0..cards)
        .map(|r| Head {
            family: FAMILY.into(),
            sizes: params.clone(),
            rank: Rank::new(r, cards).unwrap(),
            drafter: Some(draft.clone()),
            pictures: false,
            tokenizer: "tekken.json".into(),
            chat_form: "tekken.json".into(),
            fingerprint: "0".repeat(64),
            data_bytes: image.bytes,
            tensors: tensors.clone(),
            crc32c: vec![],
        })
        .collect()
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

fn run_chat(desk: &mut Desk<Policy>, parts: &mut [Share], now: &mut Time, turn: &mut u32) -> (Vec<Order>, Vec<Word>) {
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

fn setup_and_followups(cards: usize, drafts: u32) -> (Vec<Share>, Vec<Order>) {
    let heads = heads_for(cards);
    let refs: Vec<_> = heads.iter().collect();
    let family = Nano::read(&refs).unwrap();
    let wishes = Wishes {
        chats: Some(2),
        longest: Some(Pos(4096)),
        pass: Some(Rows(512)),
        drafts: Some(Rows(drafts)),
        ..Wishes::default()
    };
    let mut fit = family.fit(32 << 30, &wishes).unwrap();
    let mut desk = Desk::new(Nano::policy(fit.batching.clone()), fit.settings);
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
    let _ = run_chat(&mut desk, &mut fit.parts, &mut now, &mut turn);

    now = Time(now.0 + 31_000_000);
    // Slot 0 live continuation, slot 1 saved-prompt resume.
    let mut next0 = prompt0;
    next0.extend(ans0);
    next0.extend((0..8).map(|i| Word(2000 + i)));
    desk.arrive(make(next0, 4), now).unwrap();
    let mut next1 = prompt1;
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
    let mut saw_live0 = false;
    let mut saw_saved1 = false;
    for order in &follow_ups {
        if let Order::Read { chunks, .. } = order {
            for chunk in chunks {
                if let desk::Chunk::Read(p) = chunk {
                    if p.slot == SlotNo(0) && matches!(p.start, Some(Start::Slot { from_copy: false, .. })) {
                        saw_live0 = true;
                    }
                    if p.slot == SlotNo(1) && matches!(p.start, Some(Start::Slot { from_copy: true, .. })) {
                        saw_saved1 = true;
                    }
                }
            }
        }
    }
    assert!(saw_live0 && saw_saved1, "{cards} cards, drafts={drafts}: live0={saw_live0} saved1={saw_saved1}");
    (fit.parts, follow_ups)
}

fn replay_follow_ups(parts: &mut [Share], orders: &[Order], marks: &mut BTreeMap<(usize, bool), Marks>) -> (BTreeMap<String, String>, bool, bool) {
    let mut violations = BTreeMap::new();
    let mut saw_state = false;
    let mut saw_cache = false;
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
                saw_state = true;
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
                    if matches!(*field, "tail" | "state" | "history") {
                        saw_state = true;
                    }
                    if *field == "cache" || *field == "table" {
                        saw_cache = true;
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
    (violations, saw_state, saw_cache)
}

#[test]
fn blank_round_sentinels_touch_no_chat() {
    for cards in [2usize, 4] {
        for drafts in [0u32, 3] {
            let (mut parts, follow_ups) = setup_and_followups(cards, drafts);
            let mut marks: BTreeMap<(usize, bool), Marks> = BTreeMap::new();
            for (rank, part) in parts.iter().enumerate() {
                let shape = part.recorded().swap_remove(0);
                let mut room = vec![0u8; part.plan().letter as usize];
                let mut letter = Letter::new(&mut room);
                part.blank(&shape, &mut letter);
                assert!(letter.copies().is_empty(), "{cards} cards, drafts={drafts}: blank issued copies");
                let lparts = letter.parts().to_vec();
                let steps = part.steps(&shape);

                // Inspect the sentinels written into the letter via the actual doors' input spots.
                let mut saw_sentinels = [false; 4];
                let mut draft_places = None;
                for step in &steps {
                    match step {
                        Step::Run(Launch::LinksTable(d)) if !saw_sentinels[0] => {
                            assert_eq!(read_i32s(&room, &lparts, d.word.part(0, 4)), Some(vec![-1]));
                            saw_sentinels[0] = true;
                        }
                        Step::Run(Launch::StateGdp(d)) if !saw_sentinels[1] => {
                            let span = read_i32s(&room, &lparts, d.banked.part(0, 16)).expect("blank writes spans");
                            assert_eq!(span[2], -1, "blank span must name slot -1");
                            saw_sentinels[1] = true;
                        }
                        Step::Run(Launch::AttentionIndexKeys(d)) if !saw_sentinels[2] => {
                            assert_eq!(read_i32s(&room, &lparts, d.places.part(0, 4)), Some(vec![-2]));
                            saw_sentinels[2] = true;
                        }
                        Step::Run(Launch::DraftPrior(d)) => {
                            draft_places = Some(d.places);
                        }
                        Step::Run(Launch::DraftBranch(d)) if !saw_sentinels[3] => {
                            assert_eq!(read_i32s(&room, &lparts, d.ranges.part(0, 8)), Some(vec![0, 0]));
                            saw_sentinels[3] = true;
                        }
                        _ => (),
                    }
                }
                assert!(saw_sentinels[0] && saw_sentinels[1] && saw_sentinels[2]);
                if drafts > 0 {
                    assert!(saw_sentinels[3]);
                }

                for &(spot, _) in &lparts {
                    marks.entry(place(rank, spot)).or_default().mark(spot.at, spot.end(), format!("rank {rank} blank.letter"));
                }
                for step in &steps {
                    let span_guarded = match step {
                        Step::Run(Launch::StateGdp(d)) => read_i32s(&room, &lparts, d.banked.part(0, 16)).is_some_and(|v| v.chunks_exact(4).all(|s| s[2] < 0)),
                        Step::Run(Launch::DraftPrior(d)) => read_i32s(&room, &lparts, d.banked.part(0, 16)).is_some_and(|v| v.chunks_exact(4).all(|s| s[2] < 0)),
                        _ => false,
                    };
                    let place_guarded = match step {
                        Step::Run(Launch::AttentionIndexKeys(d)) => {
                            read_i32s(&room, &lparts, d.places.part(0, 4)).is_some_and(|v| !v.is_empty() && v.iter().all(|&x| x < 0))
                                || Some(d.places) == draft_places
                        }
                        Step::Run(Launch::DraftNanoKeys(d)) => Some(d.places) == draft_places,
                        _ => false,
                    };
                    let (door, fields) = step_touches(step);
                    for (how, field, spot) in fields {
                        if matches!(how, Use::In) || spot.bytes == 0 {
                            continue;
                        }
                        // Kernels return early on span.slot < 0 or place < 0 (kernels/state/nano.cu, kernels/attention/nano_rows.cuh, kernels/draft/nano.cu).
                        if span_guarded && matches!(field, "tail" | "state" | "history") {
                            continue;
                        }
                        if place_guarded && field == "cache" {
                            continue;
                        }
                        if field.starts_with("box") || field.starts_with("mail") || field.starts_with("post") || field == "state" {
                            continue;
                        }
                        marks.entry(place(rank, spot)).or_default().mark(spot.at, spot.end(), format!("rank {rank} blank.{door}.{field}"));
                    }
                }
            }
            let (violations, saw_state, saw_cache) = replay_follow_ups(&mut parts, &follow_ups, &mut marks);
            assert!(saw_state && saw_cache, "{cards} cards, drafts={drafts}: state={saw_state} cache={saw_cache}");
            assert!(violations.is_empty(), "{cards} cards, drafts={drafts}: Nano blank round touched chat memory: {violations:?}");
        }
    }
}

#[test]
fn idle_probe_leaves_every_chat_untouched() {
    let mut failed = Vec::new();
    for cards in [2usize, 4] {
        for drafts in [0u32, 3] {
            let (mut parts, follow_ups) = setup_and_followups(cards, drafts);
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
            let (violations, saw_state, saw_cache) = replay_follow_ups(&mut parts, &follow_ups, &mut marks);
            assert!(saw_state && saw_cache, "{cards} cards, drafts={drafts}: state={saw_state} cache={saw_cache}");
            if !violations.is_empty() {
                failed.push(format!(
                    "{cards} cards, drafts={drafts}: {} sites (first: {:?})",
                    violations.len(),
                    violations.iter().next()
                ));
            }
        }
    }
    assert!(failed.is_empty(), "idle probe touched bytes read by later Nano orders:\n{}", failed.join("\n"));
}

#[test]
fn nano_fit_covers_runner_block_bytes() {
    let heads = heads_for(4);
    let refs: Vec<_> = heads.iter().collect();
    let family = Nano::read(&refs).unwrap();
    let wishes = Wishes {
        chats: Some(1),
        longest: Some(Pos(4096)),
        pass: Some(Rows(512)),
        ..Wishes::default()
    };
    let wide = family.fit(32 << 30, &wishes).unwrap();
    let max_here = wide.parts.iter().map(|p| p.plan().here).max().unwrap();
    let max_block = wide
        .parts
        .iter()
        .enumerate()
        .map(|(r, p)| runner::probe::block_bytes(p, r, 4).unwrap())
        .max()
        .unwrap();
    assert!(max_block > max_here, "expected probe tail + 2 MiB rounding to exceed plan.here");
    assert!(family.fit(max_here, &wishes).is_err(), "Nano::fit must refuse room smaller than block_bytes");
    let exact = family.fit(max_block, &wishes).unwrap();
    assert_eq!(exact.batching.common, wide.batching.common);

    // With unspecified longest, a tight room just above fixed must still keep block_bytes <= room.
    let flex = Wishes { longest: None, ..wishes };
    let flex_wide = family.fit(32 << 30, &flex).unwrap();
    let flex_here = flex_wide.parts.iter().map(|p| p.plan().here).max().unwrap();
    let tight = family.fit(flex_here, &flex).unwrap();
    for (r, p) in tight.parts.iter().enumerate() {
        assert!(runner::probe::block_bytes(p, r, 4).unwrap() <= flex_here);
    }
}
