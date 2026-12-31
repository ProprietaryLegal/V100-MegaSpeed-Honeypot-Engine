// SPDX-License-Identifier: Apache-2.0
//! Check Qwen4's blank-round sentinels and verify that what the idle server sends leaves every kept chat's pages, state tracks and drafter rings alone.

use crate::slot::Lexicon;
use crate::{FAMILY, Policy, Qwen4, Share};
use desk::{Ask, Desk, Draw, Order, Question, Said, Start};
use doors::{Launch, On, Spot, Use};
use json::{Object, Value};
use model::{Family, Letter, Part, Step, Wishes, numbers};
use pack::{Head, Layout, Rank, Weight, qwen4::draft};
use std::collections::BTreeMap;
use std::sync::Arc;
use units::{Pos, Rows, SlotNo, Time, Word};

fn sizes() -> Object {
    let types = (0..40).map(|i| if i % 4 == 3 { "\"full_attention\"" } else { "\"linear_attention\"" }).collect::<Vec<_>>().join(",");
    let offsets = (0..16).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    let moduli = vec!["1"; 16].join(",");
    let checksums = vec!["0"; 128].join(",");
    let raw = format!(
        r#"{{
            "model_type": "qwen4_moe_text",
            "mamba_ssm_dtype": "float32",
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "split_ngram_parts": 128,
            "max_position_embeddings": 1048576,
            "eos_token_id": 248044,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "attention_bias": false,
            "tie_word_embeddings": false,
            "norm_topk_prob": true,
            "ple_layer_ids": [2],
            "ple_scale": 0.005126953125,
            "rope_parameters": {{"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "rope_type": "default"}},
            "layer_types": [{types}],
            "ngram_heads_offsets": [{offsets}],
            "ngram_heads_vocab_sizes": [{moduli}],
            "layer_multipliers": [1, 2, 3],
            "ple_crc32c": [{checksums}]
        }}"#
    );
    let Value::Object(obj) = json::parse(raw.as_bytes()).unwrap() else { panic!("expected object") };
    obj
}

fn draft_config() -> Object {
    let raw = r#"{
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "head_dim": 128,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "vocab_size": 248320,
        "draft_vocab_size": 248320,
        "sliding_window": 2048,
        "block_size": 8,
        "rope_theta": 10000000,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
        "is_causal": true,
        "use_sliding_window": true,
        "use_gemma_norm": false,
        "attention_bias": false,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_is_neox_style": true,
        "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 1.0, "rope_theta": 10000000.0},
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "attention_mode": "gqa",
            "output_multiplier": 1.0
        }
    }"#;
    let Value::Object(obj) = json::parse(raw.as_bytes()).unwrap() else { panic!("expected object") };
    obj
}

struct WeightsBuilder {
    tensors: Vec<Weight>,
    end: usize,
}

impl WeightsBuilder {
    fn new() -> Self {
        Self { tensors: Vec::new(), end: 0 }
    }

    fn add(&mut self, name: String, layout: Layout, shape: Vec<usize>, bytes: usize) {
        let offset = self.end.next_multiple_of(256);
        self.tensors.push(Weight { name, layout, shape, offset, bytes });
        self.end = offset + bytes;
    }

    fn half(&mut self, name: String, shape: &[usize]) {
        let bytes = 2 * shape.iter().product::<usize>();
        self.add(name, Layout::Fp16, shape.to_vec(), bytes);
    }

    fn mix(&mut self, name: &str, inject: bool) {
        self.half(format!("{name}.hc_norm.weight"), &[8192]);
        self.half(format!("{name}.input_mix_weight_down.weight"), &[256, 8192]);
        self.half(format!("{name}.input_mix_weight_up.weight"), &[8192, 256]);
        if inject {
            self.half(format!("{name}.block_inject_weight.weight"), &[4, 8192]);
        }
    }
}

fn head_for(rank: usize, cards: usize, with_drafter: bool) -> Head {
    let mut b = WeightsBuilder::new();
    b.half("embed_tokens.weight".into(), &[248320, 2048]);
    let width = 512 / cards;
    for i in 0..40 {
        let p = format!("layers.{i}");
        if i == 1 {
            b.half(format!("{p}.ple.key_proj.weight"), &[8192, 2048]);
            b.half(format!("{p}.ple.value_proj.weight"), &[2048, 2048]);
            for k in ["key", "query", "conv"] {
                b.half(format!("{p}.ple.norm_{k}.weight"), &[8192]);
            }
            b.half(format!("{p}.ple.conv1d.weight"), &[8192, 1, 4]);
        }
        b.mix(&format!("{p}.attn_hyper_connection"), true);
        if i % 4 != 3 {
            for (k, rows) in [("in_proj_qkv", 8192), ("in_proj_z", 4096), ("in_proj_b", 32), ("in_proj_a", 32)] {
                b.half(format!("{p}.linear_attn.{k}.weight"), &[rows, 2048]);
            }
            b.half(format!("{p}.linear_attn.conv1d.weight"), &[8192, 1, 4]);
            b.half(format!("{p}.linear_attn.A_log"), &[32]);
            b.half(format!("{p}.linear_attn.dt_bias"), &[32]);
            b.half(format!("{p}.linear_attn.norm.weight"), &[128]);
            b.half(format!("{p}.linear_attn.out_proj.weight"), &[2048, 4096]);
        } else {
            for (k, rows) in [("q_proj", 8192), ("k_proj", 512), ("v_proj", 512), ("indexer.index_qk_proj", 640)] {
                b.half(format!("{p}.self_attn.{k}.weight"), &[rows, 2048]);
            }
            b.half(format!("{p}.self_attn.q_norm.weight"), &[256]);
            b.half(format!("{p}.self_attn.indexer.q_layernorm.weight"), &[128]);
            b.half(format!("{p}.self_attn.k_norm.weight"), &[256]);
            b.half(format!("{p}.self_attn.indexer.k_layernorm.weight"), &[128]);
            b.half(format!("{p}.self_attn.o_proj.weight"), &[2048, 4096]);
        }
        b.mix(&format!("{p}.mlp_hyper_connection"), true);
        b.half(format!("{p}.mlp.gate.weight"), &[256, 2048]);
        b.half(format!("{p}.mlp.shared_expert_gate.weight"), &[1, 2048]);
        b.half(format!("{p}.mlp.shared_expert.gate_proj.weight"), &[512, 2048]);
        b.half(format!("{p}.mlp.shared_expert.up_proj.weight"), &[512, 2048]);
        b.half(format!("{p}.mlp.shared_expert.down_proj.weight"), &[2048, 512]);
        for e in 0..256 {
            for side in ["gate", "up"] {
                b.add(format!("{p}.mlp.experts.{e}.{side}_proj.weight"), Layout::Qpn2 { global_scale: 1.0 }, vec![width, 2048], width * 1024);
            }
        }
        for e in 0..256 {
            for side in ["gate", "up"] {
                b.add(format!("{p}.mlp.experts.{e}.{side}_proj.weight_scale"), Layout::Qpn2Scales, vec![width, 128], width * 128);
            }
        }
        for e in 0..256 {
            b.add(format!("{p}.mlp.experts.{e}.down_proj.weight"), Layout::Qpn2 { global_scale: 1.0 }, vec![2048, width], 1024 * width);
        }
        for e in 0..256 {
            b.add(format!("{p}.mlp.experts.{e}.down_proj.weight_scale"), Layout::Qpn2Scales, vec![2048, width / 16], 128 * width);
        }
    }
    b.mix("hyper_connection_mixer", false);
    b.half("lm_head.weight".into(), &[248320 / cards, 2048]);
    if with_drafter {
        draft::planes(|name, shape, split| {
            let mut local = shape.to_vec();
            if split {
                local[0] /= cards;
            }
            b.half(format!("dflash2.{name}"), &local);
            Ok::<_, ()>(())
        }).unwrap();
    }
    Head {
        family: FAMILY.into(),
        sizes: sizes(),
        rank: Rank::new(rank, cards).unwrap(),
        drafter: with_drafter.then(draft_config),
        pictures: false,
        tokenizer: "tokenizer.json".into(),
        chat_form: "chat_template.jinja".into(),
        fingerprint: "0".repeat(64),
        data_bytes: b.end.next_multiple_of(2 << 20),
        tensors: b.tensors,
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

fn fit_qwen4(cards: usize, with_drafter: bool) -> (Vec<Share>, Policy, desk::Settings) {
    let heads: Vec<_> = (0..cards).map(|r| head_for(r, cards, with_drafter)).collect();
    let refs: Vec<_> = heads.iter().collect();
    let family = Qwen4::read(&refs).unwrap();
    let wishes = Wishes {
        chats: Some(2),
        longest: Some(Pos(4096)),
        pass: Some(Rows(64)),
        drafts: Some(Rows(if with_drafter { 3 } else { 0 })),
        ..Wishes::default()
    };
    let mut fit = family.fit(32 << 30, &wishes).unwrap();
    let lex = Arc::new(Lexicon::zero(16));
    for part in &mut fit.parts {
        part.lexicon = Some(lex.clone());
    }
    (fit.parts, Policy(fit.batching), fit.settings)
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

#[test]
fn blank_round_sentinels_guard_kv_pages_and_saved_snapshots() {
    for cards in [1usize, 2, 4] {
        for with_drafter in [false, true] {
            let (parts, _, _) = fit_qwen4(cards, with_drafter);
            for part in &parts {
                let shape = part.recorded().swap_remove(0);
                let mut room = vec![0u8; part.plan().letter as usize];
                let mut letter = Letter::new(&mut room);
                part.blank(&shape, &mut letter);
                assert!(letter.copies().is_empty());
                let lparts = letter.parts().to_vec();
                let s = &part.memory.sheets[0];
                assert_eq!(read_i32s(&room, &lparts, part.memory.work.words.part(0, 4)), Some(vec![-1]));
                assert_eq!(read_i32s(&room, &lparts, s.words.part(0, 4)), Some(vec![-1]));
                assert_eq!(read_i32s(&room, &lparts, s.places.part(0, 4)), Some(vec![-2]));
                for &(spot, _) in &lparts {
                    assert!(!spot.meets(s.table), "blank wrote slot 0 page table");
                }
                // Saved prompt snapshots are never targeted by recorded()[0] (End::Prompt { last: false, save: false }).
                for step in &part.steps(&shape) {
                    assert!(!matches!(step, Step::Copy { .. }), "blank round copied saved state");
                }
            }
        }
    }
}

/// On 1, 2 and 4 cards, with and without the IncoAI drafter, an idle probe must leave every kept slot's KV pages, live state tracks (`after`),
/// saved snapshots (`saved`) and drafter rings untouched.
#[test]
fn idle_probe_leaves_kept_chats_untouched() {
    let mut failed = Vec::new();
    for cards in [1usize, 2, 4] {
        for with_drafter in [false, true] {
            let (mut parts, policy, settings) = fit_qwen4(cards, with_drafter);
            let mut desk = Desk::new(policy, settings);
            let make = |words: Vec<Word>, most: u32| Ask {
                question: Question { prompt: words.into(), most: Rows(most), ends: [].into(), draw: Draw::Greedy, more: None },
                alone: false,
                every_row: false,
            };
            let mut now = Time(0);
            let mut turn = 0u32;

            // Slot 0 finishes after a 1-row committed write so Turn 2 resumes from after[0] (Start::Slot { from_copy: false }).
            let prompt0: Vec<Word> = (0..64).map(|i| Word(100 + i)).collect();
            desk.arrive(make(prompt0.clone(), 2), now).unwrap();
            let (_, ans0) = run_chat(&mut desk, &mut parts, &mut now, &mut turn);

            // Slot 1 finishes so Turn 2 branches from its saved prompt snapshot (Start::Slot { from_copy: true }).
            let prompt1: Vec<Word> = (0..64).map(|i| Word(500 + i)).collect();
            desk.arrive(make(prompt1.clone(), 2), now).unwrap();
            let _ = run_chat(&mut desk, &mut parts, &mut now, &mut turn);

            // Record every byte written by what the idle server sends, honoring -2 KV page guards on blank rounds so any failure is a genuine overwrite.
            now = Time(now.0 + 31_000_000);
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
                    let places = match step {
                        Step::Run(Launch::AttentionIndexed(d)) => Some(d.places),
                        Step::Run(Launch::AttentionIndexedPart(d)) => Some(d.places),
                        _ => None,
                    };
                    let kv_guarded = places.is_some_and(|p| read_i32s(&sent.letter, &sent.parts, p.part(0, 4)).is_some_and(|v| !v.is_empty() && v.iter().all(|&x| x < 0)));
                    let (door, fields) = step_touches(step);
                    for (how, field, spot) in fields {
                        if matches!(how, Use::In) || spot.bytes == 0 {
                            continue;
                        }
                        if kv_guarded && matches!(field, "keys" | "values" | "index") {
                            continue;
                        }
                        marks.entry(place(rank, spot)).or_default().mark(spot.at, spot.end(), format!("rank {rank} probe.{door}.{field}"));
                    }
                }
            }

            // Follow-up 1: live continuation on slot 0 (reads after[0] tracks, KV pages, and drafter ring).
            let mut next0 = prompt0;
            next0.extend(ans0);
            next0.extend((0..8).map(|i| Word(2000 + i)));
            desk.arrive(make(next0, 3), now).unwrap();

            // Follow-up 2: saved-prompt resume on slot 1 (reads saved tracks, KV pages, and saved drafter ring).
            let mut next1 = prompt1;
            next1.extend((0..8).map(|i| Word(3000 + i)));
            desk.arrive(make(next1, 3), now).unwrap();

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

            // Confirm the desk really issued live slot-0 and saved slot-1 resumes.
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
            assert!(saw_live0 && saw_saved1, "{cards} cards, drafter={with_drafter}: live0={saw_live0} saved1={saw_saved1}");

            let mut violations = BTreeMap::<String, String>::new();
            let mut saw_track_copy = false;
            let mut saw_draft_ring = false;
            for order in &follow_ups {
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
                        saw_track_copy = true;
                        if let Some(m) = marks.get(&place(rank, from)) {
                            for (a, e, by) in m.hits(from.at, from.end()) {
                                violations.entry(format!("rank {rank} letter.copy <- {by}")).or_insert_with(|| {
                                    format!("piece {}: bytes {}..{} of {}", order.piece().0, a - from.at, e - from.at, from.bytes)
                                });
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
                            if door.starts_with("draft_") && matches!(*field, "keys" | "values" | "ring0" | "sheets") {
                                saw_draft_ring = true;
                            }
                            if let Some(m) = marks.get(&place(rank, *spot)) {
                                for (a, e, by) in m.hits(spot.at, spot.end()) {
                                    violations.entry(format!("rank {rank} {door}.{field} <- {by}")).or_insert_with(|| {
                                        format!("piece {}: bytes {}..{} of {}", order.piece().0, a - spot.at, e - spot.at, spot.bytes)
                                    });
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
            assert!(saw_track_copy, "{cards} cards, drafter={with_drafter}: no track restore copies observed");
            if with_drafter {
                assert!(saw_draft_ring, "{cards} cards: follow-ups did not read drafter ring");
            }
            if !violations.is_empty() {
                failed.push(format!(
                    "{cards} cards, drafter={with_drafter}: {} sites ({:?})",
                    violations.len(),
                    violations.keys().collect::<Vec<_>>()
                ));
            }
        }
    }
    assert!(failed.is_empty(), "idle probe corrupted kept Qwen4 chats:\n{}", failed.join("\n"));
}
