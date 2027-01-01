// SPDX-License-Identifier: Apache-2.0
//! Check Qwen4's blank-round sentinels and verify that what the idle server sends leaves every kept chat's pages, state tracks and drafter rings alone.

use crate::round::{Batch, Shape};
use crate::slot::Lexicon;
use crate::{End, FAMILY, Policy, Qwen4, Share};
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

fn is_layer_step(step: &Step) -> bool {
    let Step::Run(launch) = step else { return false };
    let name = launch.name();
    name.starts_with("state_")
        || name.starts_with("attention_")
        || name.starts_with("experts_")
        || name.starts_with("draft_sized_tap")
        || name.starts_with("draft_qwen_past")
        || matches!(name, "draft_half_features" | "draft_qwen_history" | "draft_dense_keep")
}

#[test]
fn identical_prompt_replay_runs_no_layer_steps_on_one_and_four_cards() {
    for (cards, with_drafter) in [(1usize, false), (1, true), (4, false), (4, true)] {
        let heads: Vec<Head> = (0..cards).map(|rank| head_for(rank, cards, with_drafter)).collect();
        let refs: Vec<&Head> = heads.iter().collect();
        let family = Qwen4::read(&refs).unwrap();
        let room = if cards == 1 { 32u64 << 30 } else { 16_144u64 << 20 };
        let wishes = Wishes {
            chats: Some(2),
            pass: Some(Rows(1024)),
            longest: Some(Pos(4096)),
            drafts: Some(Rows(if with_drafter { 7 } else { 0 })),
            ..Wishes::default()
        };
        let mut fit = family.fit(room, &wishes).unwrap();
        let lexicon = Arc::new(Lexicon::zero(16));
        for part in &mut fit.parts {
            part.lexicon = Some(lexicon.clone());
        }
        let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
        let prompt: Arc<[Word]> = (0..100).map(|i| Word(1000 + i)).collect();
        let ask = |draw: Draw, top: Option<u8>| Ask {
            question: Question {
                prompt: prompt.clone(),
                most: Rows(4),
                ends: Arc::from([]),
                draw,
                more: desk::More::new([0., 0., 1.], vec![], crate::WORDS, None, top).unwrap(),
            },
            alone: false,
            every_row: false,
        };
        let mut letter_bufs: Vec<Vec<u8>> = fit.parts.iter().map(|p| vec![0u8; p.plan().letter as usize]).collect();
        let mut run_order = |parts: &mut [Share], order: &Order| -> Vec<Vec<Step>> {
            parts
                .iter_mut()
                .zip(&mut letter_bufs)
                .map(|(part, buf)| {
                    let shape = part.letter(order, &mut Letter::new(buf));
                    let steps = part.steps(&shape);
                    part.plan().audit(&steps).unwrap();
                    steps
                })
                .collect()
        };

        // 1. Fresh 100-word prompt: 1 read pass (runs layers) + 3 write rounds.
        desk.arrive(ask(Draw::Greedy, None), Time(0)).unwrap();
        let fresh_read = desk.next(Time(0)).unwrap();
        let fresh_steps = run_order(&mut fit.parts, &fresh_read);
        assert!(fresh_steps[0].iter().any(is_layer_step), "{cards}c fresh prompt must run layers");
        desk.done(fresh_read.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Default::default() }]);
        while let Some(order) = desk.next(Time(0)) {
            let piece = order.piece();
            let _ = run_order(&mut fit.parts, &order);
            desk.done(piece, vec![Said { words: vec![Word(43)], logs: None, drafts: Default::default() }]);
            desk.tidy();
        }

        // 2. Identical prompt after full answer (greedy), then twice in a row (T=1 + logprobs):
        //    ZERO layer steps on every card, head + drafter run, and follow-up write round audits cleanly!
        let draws = [
            (Draw::Greedy, None),
            (Draw::new(1.0, 0.95, 64, 0.0, 42).unwrap(), Some(5)),
        ];
        for (draw, top) in draws {
            desk.arrive(ask(draw, top), Time(1)).unwrap();
            let replay = desk.next(Time(1)).unwrap();
            let replay_steps = run_order(&mut fit.parts, &replay);
            for (rank, steps) in replay_steps.iter().enumerate() {
                let layer_steps: Vec<_> = steps.iter().filter(|s| is_layer_step(s)).collect();
                assert!(
                    layer_steps.is_empty(),
                    "{cards}c rank {rank} drafter={with_drafter} draw={draw:?}: replay ran {} layer steps (first {:?})",
                    layer_steps.len(),
                    layer_steps.first()
                );
                let has_head = steps.iter().any(|s| matches!(s, Step::Run(l) if l.name().starts_with("head_") || l.name() == "multiply_half_rows"));
                assert!(has_head, "{cards}c rank {rank}: replay missing head step");
                if with_drafter {
                    let has_draft = steps.iter().any(|s| matches!(s, Step::Run(l) if l.name().starts_with("draft_qwen_block")));
                    assert!(has_draft, "{cards}c rank {rank}: replay missing drafter block step");
                }
                if top.is_some() {
                    let has_logs = steps.iter().any(|s| matches!(s, Step::Run(l) if l.name().contains("logprobs")));
                    assert!(has_logs, "{cards}c rank {rank}: replay missing logprobs step");
                }
            }
            let make_logs = |w: Word| top.map(|_| vec![desk::Logs { drawn: desk::Log::new(w, -0.5).unwrap(), top: vec![] }]);
            desk.done(replay.piece(), vec![Said { words: vec![Word(42)], logs: make_logs(Word(42)), drafts: Default::default() }]);
            while let Some(order) = desk.next(Time(1)) {
                let piece = order.piece();
                let _ = run_order(&mut fit.parts, &order);
                desk.done(piece, vec![Said { words: vec![Word(43)], logs: make_logs(Word(43)), drafts: Default::default() }]);
                desk.tidy();
            }
        }

        // 3. Live fork of identical prompt while chat 1 is still writing: ALSO runs ZERO layer steps!
        desk.arrive(ask(Draw::Greedy, None), Time(2)).unwrap();
        let r1 = desk.next(Time(2)).unwrap();
        let _ = run_order(&mut fit.parts, &r1);
        desk.done(r1.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Default::default() }]);
        desk.arrive(ask(Draw::Greedy, None), Time(2)).unwrap();
        let mut saw_fork_replay = false;
        while !saw_fork_replay {
            let order = desk.next(Time(2)).unwrap();
            let piece = order.piece();
            let steps = run_order(&mut fit.parts, &order);
            match &order {
                Order::Read { .. } => {
                    for (rank, st) in steps.iter().enumerate() {
                        assert!(!st.iter().any(is_layer_step), "{cards}c rank {rank}: forked replay ran layer steps");
                    }
                    saw_fork_replay = true;
                    desk.done(piece, vec![Said { words: vec![Word(42)], logs: None, drafts: Default::default() }]);
                }
                Order::Write { rounds, .. } => {
                    desk.done(piece, vec![Said { words: vec![Word(43)], logs: None, drafts: Default::default() }; rounds.len()]);
                }
                _ => panic!("unexpected"),
            }
        }
        // Verify subsequent multi-chat write rounds after forked replay audit cleanly, then drain.
        while let Some(order) = desk.next(Time(2)) {
            let piece = order.piece();
            let _ = run_order(&mut fit.parts, &order);
            let n = match &order {
                Order::Write { rounds, .. } => rounds.len(),
                Order::Read { chunks, .. } => chunks.len(),
                _ => 0,
            };
            desk.done(piece, vec![Said { words: vec![Word(43)], logs: None, drafts: Default::default() }; n]);
            desk.tidy();
        }

        // 4. Mixed read batch (fresh prompt + identical repeat packed together) audits cleanly on every card.
        let other: Arc<[Word]> = (0..100).map(|i| Word(9000 + i)).collect();
        let ask_words = |p: Arc<[Word]>| Ask {
            question: Question { prompt: p, most: Rows(2), ends: Arc::from([]), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };
        desk.arrive(ask_words(other.clone()), Time(3)).unwrap();
        desk.arrive(ask_words(prompt.clone()), Time(3)).unwrap();
        let mixed = desk.next(Time(3)).unwrap();
        let Order::Read { chunks, .. } = &mixed else { panic!("expected packed mixed read") };
        assert_eq!(chunks.len(), 2, "{cards}c expected fresh + replay packed in one Order::Read");
        let mixed_steps = run_order(&mut fit.parts, &mixed);
        assert!(mixed_steps[0].iter().any(is_layer_step), "{cards}c mixed read must still run layers for fresh prompt");
        desk.done(mixed.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Default::default() }; 2]);
        while let Some(order) = desk.next(Time(3)) {
            let piece = order.piece();
            let _ = run_order(&mut fit.parts, &order);
            let n = match &order { Order::Write { rounds, .. } => rounds.len(), _ => 1 };
            desk.done(piece, vec![Said { words: vec![Word(43)], logs: None, drafts: Default::default() }; n]);
            desk.tidy();
        }

        // 5. One word longer resumes at `end` (1 row, WITH layers); one word shorter starts fresh (WITH layers).
        let mut longer_v = prompt.to_vec();
        longer_v.push(Word(7777));
        let longer: Arc<[Word]> = longer_v.into();
        let shorter: Arc<[Word]> = prompt[..99].into();
        for (label, p, want_rows) in [("longer", longer, 1u32), ("shorter", shorter, 99u32)] {
            desk.arrive(ask_words(p), Time(4)).unwrap();
            let r = desk.next(Time(4)).unwrap();
            let Order::Read { chunks, .. } = &r else { panic!("expected read for {label}") };
            let desk::Chunk::Read(pr) = &chunks[0] else { panic!("expected text read") };
            assert_eq!(pr.rows, Rows(want_rows), "{cards}c {label} prompt rows");
            let st = run_order(&mut fit.parts, &r);
            assert!(st[0].iter().any(is_layer_step), "{cards}c {label} prompt must run layers");
            desk.done(r.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Default::default() }]);
            while let Some(order) = desk.next(Time(4)) {
                let piece = order.piece();
                let _ = run_order(&mut fit.parts, &order);
                desk.done(piece, vec![Said { words: vec![Word(43)], logs: None, drafts: Default::default() }]);
                desk.tidy();
            }
        }
    }
}

#[test]
fn waypoint_memory_under_three_percent_and_all_shapes_audit() {
    // 1. Verify waypoint room cost stays strictly under 3% of available page room for 1, 4, and 8 chats
    //    on 1 card (32 GiB) and 4 cards (32 GiB/card), with and without drafter.
    for (cards, with_drafter) in [(1usize, false), (1, true), (4, false), (4, true)] {
        let heads: Vec<Head> = (0..cards).map(|rank| head_for(rank, cards, with_drafter)).collect();
        let refs: Vec<&Head> = heads.iter().collect();
        let family = Qwen4::read(&refs).unwrap();
        let room = 32u64 << 30;
        for chats in [1u8, 4, 8] {
            let wishes = Wishes {
                chats: Some(chats),
                pass: Some(Rows(4096)),
                drafts: Some(Rows(if with_drafter { 7 } else { 0 })),
                ..Wishes::default()
            };
            let fit = family.fit(room, &wishes).unwrap();
            let part = &fit.parts[0];
            assert_eq!(part.memory.waypoints, crate::memory::waypoint_banks(chats));
            // Audit long 1024-row and 4096-row End::Waypoint shapes on both 1 and 4 cards, with and without drafter.
            if chats == 4 {
                for rows in [1024usize, 4096] {
                    let batch = crate::Batch(vec![crate::Shape::new(rows, crate::End::Waypoint { bank: 0 })]);
                    let steps = part.steps(&batch);
                    part.plan().audit(&steps).unwrap();
                }
            }
            let state_bytes: u64 = part.memory.tracks.iter().map(|t| t.before.bytes).sum();
            let ring_bytes = part.memory.draft.as_ref().map_or(0, |d| d.shape.ring_bytes(2048 + 8));
            let wp_bytes = u64::from(part.memory.waypoints) * (state_bytes + ring_bytes);
            let page_bytes = crate::memory::local_page_bytes(40, 4096, cards);
            let spare_before = u64::from(fit.batching.common) * page_bytes + wp_bytes;
            let pct = wp_bytes as f64 / spare_before as f64 * 100.0;
            assert!(
                pct < 3.0,
                "{cards}c drafter={with_drafter} chats={chats}: waypoints take {pct:.2}% >= 3% ({wp_bytes} / {spare_before})"
            );
        }
    }

    // 2. Audit End::Waypoint (short <=8, medium 64, long 1024) + Start::Waypoint + 4097 exact-vs-diff
    //    on 1 card and 4 cards, with and without drafter, and verify idle probe never touches waypoints!
    for (cards, with_drafter) in [(1usize, false), (1, true), (4, false), (4, true)] {
        let heads: Vec<Head> = (0..cards).map(|rank| head_for(rank, cards, with_drafter)).collect();
        let refs: Vec<&Head> = heads.iter().collect();
        let family = Qwen4::read(&refs).unwrap();
        let room = if cards == 1 { 32u64 << 30 } else { 16_144u64 << 20 };
        let wishes = Wishes {
            chats: Some(2),
            pass: Some(Rows(64)),
            longest: Some(Pos(4096)),
            drafts: Some(Rows(if with_drafter { 3 } else { 0 })),
            ..Wishes::default()
        };
        let mut fit = family.fit(room, &wishes).unwrap();
        let lexicon = Arc::new(Lexicon::zero(16));
        for part in &mut fit.parts {
            part.lexicon = Some(lexicon.clone());
        }
        // Audit short (8-row) and full (64-row) waypoint shapes directly.
        for rows in [8usize, 64] {
            let batch = crate::Batch(vec![crate::Shape::new(rows, crate::End::Waypoint { bank: 0 })]);
            for part in &fit.parts {
                let steps = part.steps(&batch);
                part.plan().audit(&steps).unwrap();
            }
        }
        let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
        let prefix: Vec<Word> = (0..64).map(|i| Word(1000 + i)).collect();
        let mut p_a = prefix.clone();
        p_a.push(Word(44_444));
        let mut p_b = prefix;
        p_b.push(Word(55_555));
        let ask_of = |p: Vec<Word>| Ask {
            question: Question { prompt: p.into(), most: Rows(2), ends: Arc::from([]), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };
        let mut bufs: Vec<Vec<u8>> = fit.parts.iter().map(|p| vec![0u8; p.plan().letter as usize]).collect();
        let mut run_all = |parts: &mut [Share], desk: &mut Desk<Policy>| -> Vec<(Order, Vec<Vec<Step>>)> {
            let mut out = Vec::new();
            while let Some(order) = desk.next(Time(0)) {
                let steps: Vec<Vec<Step>> = parts
                    .iter_mut()
                    .zip(&mut bufs)
                    .map(|(part, buf)| {
                        let shape = part.letter(&order, &mut Letter::new(buf));
                        let st = part.steps(&shape);
                        part.plan().audit(&st).unwrap();
                        st
                    })
                    .collect();
                let n = order.answers().len();
                desk.done(order.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Default::default() }; n]);
                desk.tidy();
                out.push((order, steps));
            }
            out
        };

        // Run Prompt A (65 words, pass=64): pass 1 saves Waypoint(0) at 64, pass 2 saves Prompt at 65.
        desk.arrive(ask_of(p_a.clone()), Time(0)).unwrap();
        let _ = run_all(&mut fit.parts, &mut desk);

        // Run idle probe right after waypoint save; verify it never touches waypoint tracks or rings!
        let mut marks: BTreeMap<(usize, bool), Marks> = BTreeMap::new();
        for rank in 0..fit.parts.len() {
            let sent = runner::probe::sent(&fit.parts, rank).unwrap();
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
        for (rank, part) in fit.parts.iter().enumerate() {
            for track in &part.memory.tracks {
                let wp = track.waypoint(0);
                if let Some(m) = marks.get(&place(rank, wp)) {
                    assert!(m.hits(wp.at, wp.end()).is_empty(), "idle probe touched waypoint track on rank {rank}");
                }
            }
            if let Some(draft) = &part.memory.draft {
                let wp_ring = draft.waypoint_ring(0);
                if let Some(m) = marks.get(&place(rank, wp_ring)) {
                    assert!(m.hits(wp_ring.at, wp_ring.end()).is_empty(), "idle probe touched waypoint drafter ring on rank {rank}");
                }
            }
        }

        // Exact repeat of 65-word Prompt A -> End::Replay (ZERO layer steps!).
        desk.arrive(ask_of(p_a), Time(1)).unwrap();
        let rep = run_all(&mut fit.parts, &mut desk);
        let Order::Read { .. } = &rep[0].0 else { panic!("expected replay read") };
        assert!(!rep[0].1[0].iter().any(is_layer_step), "{cards}c exact 65-word repeat must run zero layer steps");

        // 65-word Prompt B (differs only at token 64!) -> Start::Waypoint { bank: 0, at: 64 } (RUNS layers!).
        desk.arrive(ask_of(p_b), Time(2)).unwrap();
        let wp_run = run_all(&mut fit.parts, &mut desk);
        let Order::Read { chunks, .. } = &wp_run[0].0 else { panic!("expected waypoint read") };
        let desk::Chunk::Read(pr) = &chunks[0] else { panic!() };
        assert_eq!(pr.start, Some(Start::Waypoint { bank: 0, at: Pos(64) }));
        assert!(wp_run[0].1[0].iter().any(is_layer_step), "{cards}c 65-word last-token diff must run layers from waypoint");
    }
}

/// Rounds of many rows on one card go through programs of their own, and the next round of few rows through the narrow ones: none may have its work where another
/// keeps something (MEASURED 2027-01-01, one V100: the wide heads worked in the memory of the narrow ones, whose first number says which page is next; the narrow
/// round behind them read from nowhere, and the card stopped with "Out Of Range Address").
#[test]
fn written_rounds_of_every_size_leave_what_the_next_one_needs() {
    for (cards, with_drafter) in [(1usize, false), (1, true), (4, false), (4, true)] {
        let heads: Vec<Head> = (0..cards).map(|rank| head_for(rank, cards, with_drafter)).collect();
        let refs: Vec<&Head> = heads.iter().collect();
        let wishes = Wishes { chats: Some(8), pass: Some(Rows(64)), longest: Some(Pos(4096)), drafts: Some(Rows(if with_drafter { 7 } else { 0 })), ..Wishes::default() };
        let fit = Qwen4::read(&refs).unwrap().fit(if cards == 1 { 32 << 30 } else { 16_144 << 20 }, &wishes).unwrap();
        for (rank, part) in fit.parts.iter().enumerate() {
            for chats in 1..=8usize {
                for rows in 1..=8usize {
                    let mut shapes = vec![Shape::new(rows, End::Verify); chats];
                    shapes.iter_mut().enumerate().for_each(|(slot, shape)| shape.slot = slot);
                    let batch = Batch(shapes);
                    part.plan().audit(&part.steps(&batch)).unwrap_or_else(|why| panic!("{cards} cards, card {rank}, {chats} chats of {rows} rows: {why}"));
                }
            }
        }
    }
}

#[test]
fn saved_short_prompt_replay_preserves_incoming_state_through_desk() {
    for cards in [1usize, 4] {
        let heads: Vec<_> = (0..cards).map(|r| head_for(r, cards, false)).collect();
        let refs: Vec<_> = heads.iter().collect();
        let family = Qwen4::read(&refs).unwrap();
        let mut fit = family
            .fit(32 << 30, &Wishes { chats: Some(1), pass: Some(Rows(64)), longest: Some(Pos(4096)), drafts: Some(Rows(0)), ..Default::default() })
            .unwrap();
        for part in &mut fit.parts {
            part.lexicon = Some(Arc::new(Lexicon::zero(16)));
        }
        let mut desk = Desk::new(Policy(fit.batching), fit.settings);
        let prompt: Vec<Word> = (10..78).map(Word).collect();
        let ask = |words: Vec<Word>| Ask {
            question: Question { more: None, prompt: words.into(), most: Rows(1), ends: vec![Word(248046)].into(), draw: Draw::Greedy },
            alone: false,
            every_row: false,
        };
        let done_one = |desk: &mut Desk<Policy>, order: &Order| {
            let said = if order.answers().is_empty() {
                vec![]
            } else {
                vec![Said { words: vec![Word(99)], logs: None, drafts: Default::default() }]
            };
            desk.done(order.piece(), said);
        };

        // 1. First ask (68 words): 64-row long pass, then 4-row saved short prompt (quick=true).
        desk.arrive(ask(prompt.clone()), Time(0)).unwrap();
        let o1 = desk.next(Time(0)).unwrap();
        let mut buf = vec![0u8; fit.parts[0].plan().letter as usize];
        let s1 = fit.parts[0].letter(&o1, &mut Letter::new(&mut buf));
        fit.parts[0].plan().audit(&fit.parts[0].steps(&s1)).unwrap();
        done_one(&mut desk, &o1);

        let o2 = desk.next(Time(1)).unwrap();
        let desk::Order::Read { chunks, .. } = &o2 else { panic!("expected second prompt chunk") };
        let desk::Chunk::Read(p2) = &chunks[0] else { unreachable!() };
        assert_eq!((p2.from, p2.rows, p2.save.is_some()), (Pos(64), Rows(4), true));
        let s2 = fit.parts[0].letter(&o2, &mut Letter::new(&mut buf));
        let steps2 = fit.parts[0].steps(&s2);
        fit.parts[0].plan().audit(&steps2).unwrap();

        // Check whether Order 2 mutated Delta `before` states via settle (which holds Pos(64))
        // and verify settle targeted `saved` instead.
        let [before_states, _, _] = fit.parts[0].memory.states();
        let [saved_states, _, _] = fit.parts[0].memory.saved_states();
        let settle_wrote_before = steps2.iter().any(|step| match step {
            Step::Run(Launch::StateQwenSettle(d)) => d.before.meets(before_states),
            Step::Run(Launch::StateQwenSettleOne(d)) => d.before.meets(before_states),
            _ => false,
        });
        let settle_wrote_saved = steps2.iter().any(|step| match step {
            Step::Run(Launch::StateQwenSettle(d)) => d.before == saved_states,
            Step::Run(Launch::StateQwenSettleOne(d)) => d.before == saved_states,
            _ => false,
        });
        assert!(settle_wrote_saved, "{cards}c: saved short prompt must settle into saved_states");
        done_one(&mut desk, &o2);

        // 2. The same prompt again goes out from the saved place, and nothing has touched the state at Pos(64) that a repeated or cancelled order goes back to.
        assert!(!settle_wrote_before, "{cards}c: order 2 settled Pos(68) into `before`, which is the state at Pos(64)");
        desk.arrive(ask(prompt.clone()), Time(2)).unwrap();
        let o3 = desk.next(Time(2)).unwrap();
        let desk::Order::Read { chunks, .. } = &o3 else { panic!("expected replay read") };
        let desk::Chunk::Read(p3) = &chunks[0] else { unreachable!() };
        assert_eq!(p3.start, Some(Start::Slot { at: Pos(67), from_copy: true }), "{cards}c: the saved place is the prompt's end");
        let mut l3 = Letter::new(&mut buf);
        let s3 = fit.parts[0].letter(&o3, &mut l3);
        assert!(l3.copies().iter().any(|(to, from)| to.meets(before_states) && from.meets(saved_states)), "{cards}c: the same prompt again takes the saved states");
        fit.parts[0].plan().audit(&fit.parts[0].steps(&s3)).unwrap();
        done_one(&mut desk, &o3);

        // 3. Extension of the 68-word prompt resumes from the saved Pos(68) snapshot.
        let mut extended = prompt.clone();
        extended.push(Word(123));
        desk.arrive(ask(extended), Time(3)).unwrap();
        let o4 = desk.next(Time(3)).unwrap();
        let desk::Order::Read { chunks, .. } = &o4 else { panic!("expected extension read") };
        let desk::Chunk::Read(p4) = &chunks[0] else { unreachable!() };
        assert_eq!(p4.start, Some(Start::Slot { at: Pos(68), from_copy: true }), "{cards}c: extension must resume from saved Pos(68)");
        let mut l4 = Letter::new(&mut buf);
        let s4 = fit.parts[0].letter(&o4, &mut l4);
        let copied_saved = l4.copies().iter().any(|(to, _)| to.meets(before_states));
        assert!(copied_saved, "{cards}c: extension from saved snapshot must restore Delta `before` from `saved`");
        fit.parts[0].plan().audit(&fit.parts[0].steps(&s4)).unwrap();
    }
}
