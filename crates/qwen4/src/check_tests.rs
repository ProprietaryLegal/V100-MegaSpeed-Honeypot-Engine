// SPDX-License-Identifier: Apache-2.0
//! Independent audit tests for the joined Qwen4 tree:
//! 1. Memory sizes and Plan::audit across largest shapes (1/2/4 cards, 12-bit/FP16/panels, no/IncoAI/Prexon drafters).
//! 2. Four-card step sequences on 1x8, 4x8, 300, and 3840 rows.
//! 3. Twelve-bit vs FP16 (`HONEYPOT_QWEN_TWELVE=0`), panels packs, older/newer drafters, two-card packs.
//! 4. Randomized Desk + Policy + Batching + Share + hardware slot model (thousands of runs).

use crate::memory::Memory;
use crate::round::{Batch, Drafter, End, Shape};
use crate::slot::Lexicon;
use crate::{FAMILY, Policy, Qwen4, Sizes};
use desk::{Ask, Chunk, Desk, Drafts, Draw, Order, Question, Said};
use doors::{Launch, Spot};
use json::{Object, Value};
use layers::dice::Route;
use model::{Family, Letter, Part, Step, Wishes};
use pack::qwen4::draft::{self, INCOAI, PREXON, Shape as DraftShape, WINDOW};
use pack::{Head, Layout, Rank, Weight};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use units::{ChatNo, Pos, Rows, Time, Word};

static TWELVE_ENV_LOCK: Mutex<()> = Mutex::new(());

fn base_sizes(panels: Option<u32>) -> Object {
    let types = (0..40).map(|i| if i % 4 == 3 { "\"full_attention\"" } else { "\"linear_attention\"" }).collect::<Vec<_>>().join(",");
    let offsets = (0..16).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    let moduli = vec!["1"; 16].join(",");
    let checksums = vec!["0"; 128].join(",");
    let extra = panels.map_or_else(String::new, |p| format!(r#","qwen_panels": {p}"#));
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
            {extra}
        }}"#
    );
    let Value::Object(obj) = json::parse(raw.as_bytes()).unwrap() else { panic!("expected object") };
    obj
}

fn draft_config(shape: DraftShape) -> Object {
    let kind = if shape.sliding { "sliding_attention" } else { "full_attention" };
    let taps = shape.taps.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
    let raw = format!(
        r#"{{
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "head_dim": 128,
        "num_attention_heads": 16,
        "num_key_value_heads": {},
        "vocab_size": 248320,
        "draft_vocab_size": 248320,
        "sliding_window": 2048,
        "block_size": {},
        "rope_theta": 10000000,
        "layer_types": ["{kind}", "{kind}", "{kind}", "{kind}", "{kind}"],
        "is_causal": true,
        "use_sliding_window": {},
        "use_gemma_norm": false,
        "attention_bias": false,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_is_neox_style": true,
        "rope_parameters": {{"rope_type": "default", "partial_rotary_factor": 1.0, "rope_theta": 10000000.0}},
        "dflash_config": {{
            "block_size": {},
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [{taps}],
            "attention_mode": "gqa",
            "output_multiplier": 1.0
        }}
    }}"#,
        shape.kv_heads, shape.block, shape.sliding, shape.block
    );
    let Value::Object(obj) = json::parse(raw.as_bytes()).unwrap() else { panic!("expected object") };
    obj
}

struct Builder {
    tensors: Vec<Weight>,
    end: usize,
}

impl Builder {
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
    fn native(&mut self, name: String, bytes: usize) {
        self.add(name, Layout::Native, vec![bytes], bytes);
    }
    fn eight(&mut self, key: &str, columns: usize, width: usize) {
        self.native(format!("{key}.qpn8"), columns * width * 65 / 64);
    }
    fn mix(&mut self, name: &str, inject: bool, panels: Option<u32>) {
        self.half(format!("{name}.hc_norm.weight"), &[8192]);
        if panels.is_some() {
            self.native(format!("{name}.down.m8"), (32 + usize::from(inject)) * 131072);
            self.native(format!("{name}.up.m8"), 8192 * 256 * 2);
        } else {
            self.half(format!("{name}.input_mix_weight_down.weight"), &[256, 8192]);
            self.half(format!("{name}.input_mix_weight_up.weight"), &[8192, 256]);
            if inject {
                self.half(format!("{name}.block_inject_weight.weight"), &[4, 8192]);
            }
        }
    }
}

fn synth_head(rank: usize, cards: usize, drafter: Option<DraftShape>, panels: Option<u32>) -> Head {
    let mut b = Builder::new();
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
        b.mix(&format!("{p}.attn_hyper_connection"), true, panels);
        if i % 4 != 3 {
            if let Some(pm) = panels {
                b.eight(&format!("{p}.linear_attn.in_proj"), 12288, 2048);
                if pm == 2 {
                    for (k, rows) in [("in_proj_qkv", 8192), ("in_proj_z", 4096), ("in_proj_b", 32), ("in_proj_a", 32)] {
                        b.half(format!("{p}.linear_attn.{k}.weight"), &[rows, 2048]);
                    }
                } else {
                    for (k, rows) in [("in_proj_b", 32), ("in_proj_a", 32)] {
                        b.half(format!("{p}.linear_attn.{k}.weight"), &[rows, 2048]);
                    }
                }
            } else {
                for (k, rows) in [("in_proj_qkv", 8192), ("in_proj_z", 4096), ("in_proj_b", 32), ("in_proj_a", 32)] {
                    b.half(format!("{p}.linear_attn.{k}.weight"), &[rows, 2048]);
                }
            }
            b.half(format!("{p}.linear_attn.conv1d.weight"), &[8192, 1, 4]);
            b.half(format!("{p}.linear_attn.A_log"), &[32]);
            b.half(format!("{p}.linear_attn.dt_bias"), &[32]);
            b.half(format!("{p}.linear_attn.norm.weight"), &[128]);
            if let Some(pm) = panels {
                b.eight(&format!("{p}.linear_attn.out_proj"), 2048, 4096);
                if pm == 2 {
                    b.half(format!("{p}.linear_attn.out_proj.weight"), &[2048, 4096]);
                }
            } else {
                b.half(format!("{p}.linear_attn.out_proj.weight"), &[2048, 4096]);
            }
        } else {
            if let Some(pm) = panels {
                b.eight(&format!("{p}.self_attn.in_proj"), 9856, 2048);
                if pm == 2 {
                    for (k, rows) in [("q_proj", 8192), ("k_proj", 512), ("v_proj", 512), ("indexer.index_qk_proj", 640)] {
                        b.half(format!("{p}.self_attn.{k}.weight"), &[rows, 2048]);
                    }
                }
            } else {
                for (k, rows) in [("q_proj", 8192), ("k_proj", 512), ("v_proj", 512), ("indexer.index_qk_proj", 640)] {
                    b.half(format!("{p}.self_attn.{k}.weight"), &[rows, 2048]);
                }
            }
            b.half(format!("{p}.self_attn.q_norm.weight"), &[256]);
            b.half(format!("{p}.self_attn.indexer.q_layernorm.weight"), &[128]);
            b.half(format!("{p}.self_attn.k_norm.weight"), &[256]);
            b.half(format!("{p}.self_attn.indexer.k_layernorm.weight"), &[128]);
            if let Some(pm) = panels {
                b.eight(&format!("{p}.self_attn.o_proj"), 2048, 4096);
                if pm == 2 {
                    b.half(format!("{p}.self_attn.o_proj.weight"), &[2048, 4096]);
                }
            } else {
                b.half(format!("{p}.self_attn.o_proj.weight"), &[2048, 4096]);
            }
        }
        b.mix(&format!("{p}.mlp_hyper_connection"), true, panels);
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
    b.mix("hyper_connection_mixer", false, panels);
    if panels.is_some() {
        b.native("lm_head.qpn4".into(), 248320 / cards * 2048 * 17 / 32);
    }
    b.half("lm_head.weight".into(), &[248320 / cards, 2048]);
    if let Some(shape) = drafter {
        draft::planes_of(shape, |name, dims, split| {
            let mut local = dims.to_vec();
            if split {
                local[0] /= cards;
            }
            if panels.is_some() && local.len() == 2 && !name.starts_with("candidate_selector.") {
                let key = name.strip_suffix(".weight").unwrap();
                b.eight(&format!("dflash2.{key}"), local[0], local[1]);
            } else {
                b.half(format!("dflash2.{name}"), &local);
            }
            Ok::<_, ()>(())
        })
        .unwrap();
    }
    Head {
        family: FAMILY.into(),
        sizes: base_sizes(panels),
        rank: Rank::new(rank, cards).unwrap(),
        drafter: drafter.map(draft_config),
        pictures: false,
        tokenizer: "tokenizer.json".into(),
        chat_form: "chat_template.jinja".into(),
        fingerprint: "0".repeat(64),
        data_bytes: b.end.next_multiple_of(2 << 20),
        tensors: b.tensors,
        crc32c: vec![],
    }
}

fn audit_all_shapes(m: &Memory, label: &str) {
    let mut batches: Vec<(&str, Batch)> = Vec::new();
    // Single-chat verify shapes 1..=8
    for r in [1usize, 4, 8] {
        batches.push(("1x_verify", Batch(vec![Shape::new(r, End::Verify)])));
    }
    // Multi-chat verify shapes up to 64 rows: 2x8, 4x8, 6x6, 6x8, 8x1, 8x2, 8x5, 8x8, mixed
    let make_verify = |rows: &[usize], route: Route, guesses: u8, drafter: Drafter, logs: i32| {
        Batch(
            rows.iter()
                .enumerate()
                .map(|(slot, &r)| {
                    let mut s = Shape::new(r, End::Verify);
                    s.slot = slot;
                    s.route = route;
                    s.guesses = guesses;
                    s.drafter = drafter;
                    s.logs = logs;
                    s.changes = if route != Route::Greedy { 1 } else { 0 };
                    s.masks = if route != Route::Greedy { 1 } else { 0 };
                    s
                })
                .collect(),
        )
    };
    let max_chats = m.sheets.len();
    if max_chats >= 2 {
        batches.push(("2x8_greedy", make_verify(&[8, 8], Route::Greedy, 0, Drafter::Guesses, 0)));
    }
    if max_chats >= 4 {
        batches.push(("4x8_greedy", make_verify(&[8, 8, 8, 8], Route::Greedy, 0, Drafter::Guesses, 0)));
        batches.push(("4x8_bounded", make_verify(&[8, 8, 8, 8], Route::Bounded, 3, Drafter::Guesses, 1)));
    }
    if max_chats >= 6 {
        batches.push(("6x6_greedy", make_verify(&[6; 6], Route::Greedy, 2, Drafter::Guesses, 0)));
        batches.push(("6x8_greedy", make_verify(&[8; 6], Route::Greedy, 0, Drafter::Guesses, 0)));
        batches.push(("6x8_full", make_verify(&[8; 6], Route::Full, 1, Drafter::Guesses, 1)));
    }
    if max_chats >= 8 {
        batches.push(("8x1_greedy", make_verify(&[1; 8], Route::Greedy, 0, Drafter::Guesses, 0)));
        batches.push(("8x2_greedy", make_verify(&[2; 8], Route::Greedy, 1, Drafter::Guesses, 0)));
        batches.push(("8x5_greedy", make_verify(&[5; 8], Route::Greedy, 4, Drafter::Guesses, 0)));
        batches.push(("8x8_greedy", make_verify(&[8; 8], Route::Greedy, 0, Drafter::Guesses, 0)));
        batches.push(("8x8_keeps", make_verify(&[8; 8], Route::Greedy, 0, Drafter::Keeps, 0)));
        batches.push(("8x8_bounded", make_verify(&[8; 8], Route::Bounded, 0, Drafter::Guesses, 1)));
        batches.push(("8x8_full", make_verify(&[8; 8], Route::Full, 0, Drafter::Guesses, 1)));
        batches.push(("8_mixed", make_verify(&[8, 1, 7, 2, 6, 3, 5, 4], Route::Greedy, 0, Drafter::Guesses, 0)));
    }
    // Single-chat prompt passes
    for rows in [1usize, 4, 8, 9, 32, 63, 64, 128, 256, 300, 1024, 3840, 4096] {
        if rows > m.pass as usize {
            continue;
        }
        for (last, save) in [(false, false), (false, true), (true, false), (true, true)] {
            batches.push(("prompt", Batch(vec![Shape::new(rows, End::Prompt { last, save })])));
        }
    }
    // Multi-prompt passes
    if max_chats >= 2 && m.pass >= 4096 {
        let mut a = Shape::new(1000, End::Prompt { last: false, save: false });
        a.drafter = Drafter::Rests;
        let mut b = Shape::new(4, End::Prompt { last: true, save: true });
        b.slot = 1;
        batches.push(("1000+4", Batch(vec![a, b])));
        let mut c = Shape::new(2048, End::Prompt { last: false, save: true });
        c.slot = 0;
        let mut d = Shape::new(2048, End::Prompt { last: true, save: false });
        d.slot = 1;
        batches.push(("2048+2048", Batch(vec![c, d])));
    }
    if max_chats >= 4 && m.pass >= 4096 {
        let four: Vec<_> = (0..4)
            .map(|slot| {
                let mut s = Shape::new(999, End::Prompt { last: false, save: true });
                s.slot = slot;
                s
            })
            .collect();
        batches.push(("4x999", Batch(four)));
    }
    if max_chats >= 8 {
        let eight_short: Vec<_> = (0..8)
            .map(|slot| {
                let mut s = Shape::new(8, End::Prompt { last: slot % 2 == 0, save: slot % 3 == 0 });
                s.slot = slot;
                s
            })
            .collect();
        batches.push(("8x8_prompt", Batch(eight_short)));
    }

    for (tag, batch) in batches {
        let steps = crate::round::steps(m, &batch, 0.005126953125);
        m.plan.audit(&steps).unwrap_or_else(|e| panic!("{label} {tag} {:?}: audit failed: {e}", batch));
    }
}

#[test]
fn audit_memory_and_all_largest_shapes_across_configs() {
    // 1 card: 12-bit ON and OFF, no drafter / IncoAI / Prexon v15, 8 chats, pass=4096.
    for drafter in [None, Some(INCOAI), Some(PREXON)] {
        let head = synth_head(0, 1, drafter, None);
        let sizes = Sizes::read(&head.sizes).unwrap();
        for use_twelve in [true, false] {
            let m = Memory::new(&head, &sizes, 1024, 4096, 40, 8, 7, None, use_twelve)
                .unwrap_or_else(|e| panic!("1c drafter={drafter:?} twelve={use_twelve}: {e}"));
            audit_all_shapes(&m, &format!("1c drafter={drafter:?} twelve={use_twelve}"));
        }
    }
    // 4 cards: no drafter / IncoAI / Prexon v15, 8 chats, pass=4096.
    for drafter in [None, Some(INCOAI), Some(PREXON)] {
        let head = synth_head(0, 4, drafter, None);
        let sizes = Sizes::read(&head.sizes).unwrap();
        let m = Memory::new(&head, &sizes, 1024, 4096, 40, 8, 7, None, false)
            .unwrap_or_else(|e| panic!("4c drafter={drafter:?}: {e}"));
        audit_all_shapes(&m, &format!("4c drafter={drafter:?}"));
    }
    // 2 cards: no drafter / IncoAI, 8 chats, pass=4096; Prexon v15 must refuse cleanly.
    for drafter in [None, Some(INCOAI)] {
        let head = synth_head(0, 2, drafter, None);
        let sizes = Sizes::read(&head.sizes).unwrap();
        let m = Memory::new(&head, &sizes, 1024, 4096, 40, 8, 7, None, false)
            .unwrap_or_else(|e| panic!("2c drafter={drafter:?}: {e}"));
        audit_all_shapes(&m, &format!("2c drafter={drafter:?}"));
    }
    let head2_prexon = synth_head(0, 2, Some(PREXON), None);
    let sizes2 = Sizes::read(&head2_prexon.sizes).unwrap();
    let err = Memory::new(&head2_prexon, &sizes2, 512, 4096, 40, 4, 4, None, false).err().expect("2c Prexon must refuse");
    assert!(err.contains("ten-tap four-KV drafter requires one or four FP16 cards"), "unexpected 2c Prexon error: {err}");

    // 1-card and 4-card panels packs (without FP16 dense weights, so no twelve-bit).
    for cards in [1usize, 4] {
        for pm in [1u32, 2] {
            let head = synth_head(0, cards, Some(INCOAI), Some(pm));
            let sizes = Sizes::read(&head.sizes).unwrap();
            let m = Memory::new(&head, &sizes, 512, 4096, 40, 4, 7, None, true)
                .unwrap_or_else(|e| panic!("{cards}c panels={pm} IncoAI: {e}"));
            assert!(m.twelve.is_none(), "panels pack must not enable twelve-bit");
            audit_all_shapes(&m, &format!("{cards}c panels={pm} IncoAI"));
        }
    }
}

#[test]
fn print_four_card_step_counts_for_51_comparison() {
    let head = synth_head(0, 4, Some(INCOAI), None);
    let sizes = Sizes::read(&head.sizes).unwrap();
    let m = Memory::new(&head, &sizes, 1024, 4096, 40, 8, 7, None, false).unwrap();
    let cases = [
        ("1x8", Batch(vec![Shape::new(8, End::Verify)])),
        (
            "4x8",
            Batch(
                (0..4)
                    .map(|slot| {
                        let mut s = Shape::new(8, End::Verify);
                        s.slot = slot;
                        s
                    })
                    .collect(),
            ),
        ),
        ("300", Batch(vec![Shape::new(300, End::Prompt { last: true, save: true })])),
        ("3840", Batch(vec![Shape::new(3840, End::Prompt { last: true, save: true })])),
        ("4_short_prompt", Batch(vec![Shape::new(4, End::Prompt { last: true, save: true })])),
    ];
    for (name, batch) in cases {
        let steps = crate::round::steps(&m, &batch, 0.005126953125);
        m.plan.audit(&steps).unwrap();
        let mut counts = BTreeMap::<String, usize>::new();
        for s in &steps {
            let key = match s {
                Step::Run(d) => d.name().to_string(),
                Step::Copy { .. } => "Copy".to_string(),
            };
            *counts.entry(key).or_default() += 1;
        }
        eprintln!("4c {name} ({} steps): {:?}", steps.len(), counts);
    }
}

/// Hardware state model for one slot's DeltaNet (taped) + untaped tracks + drafter ring.
#[derive(Clone, Debug, Default)]
struct HwSlot {
    delta_before: Vec<Word>,
    delta_after: Vec<Vec<Word>>,
    delta_saved: Vec<Word>,
    delta_tapes: [Option<(Vec<Word>, Vec<Word>)>; 2], // (base_state, appended_rows)
    untaped_before: Vec<Word>,
    untaped_after: Vec<Vec<Word>>,
    untaped_saved: Vec<Word>,
    saved_hidden: Option<Vec<Word>>,
    pending: [i32; 2],
    draft_ring: BTreeMap<u32, Word>, // ring_idx (pos % 2056) -> Word
    draft_saved: BTreeMap<u32, Word>,
}

impl HwSlot {
    fn new(taped: bool) -> Self {
        Self {
            delta_after: vec![vec![]; if taped { 1 } else { 8 }],
            untaped_after: vec![vec![]; 8],
            ..Self::default()
        }
    }
}

fn run_random_desk_and_slot_model(cards: usize, slots: u8, pass: u32, drafter: Option<DraftShape>, runs: u64) {
    let heads: Vec<_> = (0..cards).map(|r| synth_head(r, cards, drafter, None)).collect();
    let refs: Vec<_> = heads.iter().collect();
    let family = Qwen4::read(&refs).unwrap();
    let mut fit = family
        .fit(
            32 << 30,
            &Wishes {
                chats: Some(slots),
                pass: Some(Rows(pass)),
                longest: Some(Pos(4096)),
                drafts: Some(Rows(if drafter.is_some() { 4 } else { 0 })),
                ..Default::default()
            },
        )
        .unwrap();
    for p in &mut fit.parts {
        p.lexicon = Some(Arc::new(Lexicon::zero(16)));
    }
    let m = &fit.parts[0].memory;
    let delta0 = m
        .layers
        .iter()
        .find_map(|l| match l.mixer {
            crate::memory::Operator::Delta { matrices, .. } => Some(matrices),
            _ => None,
        })
        .unwrap();
    let untaped0 = m.lexical_tail;
    let max_wait = fit.batching.max_wait.0;
    let mut part = fit.parts.remove(0);
    let mut buf = vec![0u8; part.plan().letter as usize];

    let rng_next = |s: &mut u64| -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 16
    };

    for seed in 0..runs {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (cards as u64 * 17) ^ (u64::from(slots) * 31);
        let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
        part.slots = (0..slots).map(|_| Default::default()).collect();
        // Behind the slots stand the shared places inside long texts (waypoint banks): what one holds lies in its `*_saved`.
        let mut hw: Vec<HwSlot> = (0..slots + part.memory.waypoints).map(|_| HwSlot::new(part.memory.taped)).collect();

        // Pool of base prompts to trigger repeats, shared prefixes, forks, multi-turn continuations,
        // and pass-boundary saved short tails (pass + 1..=8).
        let mut base_prompts: Vec<Vec<Word>> = Vec::new();
        for p in 0..3u32 {
            let len = match p {
                0 => pass + 4, // pass + 4 tail (e.g. 68 for pass=64, 1028 for pass=1024)!
                1 => 260,      // >= 256 (saves at end - 1 = 259!)
                _ => 6,        // short prompt <= 8 (saved short prompt!)
            };
            base_prompts.push((0..len).map(|i| Word(100 + p * 5000 + i)).collect());
        }

        type ChatLog = (Vec<Word>, Vec<Word>, u64, Option<u64>);
        let mut chats: BTreeMap<ChatNo, ChatLog> = BTreeMap::new();
        let mut finished_histories: Vec<Vec<Word>> = Vec::new();
        let mut now = 0u64;
        let total_arrivals = 4 + (rng_next(&mut rng) % 8) as usize;
        let mut arrived = 0usize;
        let mut ticks = 0usize;

        while arrived < total_arrivals || !chats.is_empty() {
            ticks += 1;
            assert!(ticks < 2000, "seed={seed} {cards}c/{slots}s: possible starvation / infinite loop!");

            // Random arrivals
            while arrived < total_arrivals && (chats.is_empty() || rng_next(&mut rng) % 3 == 0) {
                let kind = rng_next(&mut rng) % 4;
                let prompt: Vec<Word> = match kind {
                    0 => base_prompts[(rng_next(&mut rng) as usize) % base_prompts.len()].clone(), // exact repeat
                    1 if !finished_histories.is_empty() => {
                        // multi-turn continuation
                        let mut h = finished_histories[(rng_next(&mut rng) as usize) % finished_histories.len()].clone();
                        let extra = 1 + (rng_next(&mut rng) % 20) as u32;
                        for k in 0..extra {
                            h.push(Word(40_000 + (arrived as u32) * 100 + k));
                        }
                        if h.len() > 1500 {
                            h.truncate(1500);
                        }
                        h
                    }
                    2 => {
                        // shared prefix + suffix
                        let mut p = base_prompts[(rng_next(&mut rng) as usize) % base_prompts.len()].clone();
                        let extra = 1 + (rng_next(&mut rng) % 40) as u32;
                        for k in 0..extra {
                            p.push(Word(60_000 + (arrived as u32) * 100 + k));
                        }
                        p
                    }
                    _ => {
                        let lens = [1, 4, 8, 9, 64, 68, 72, 255, 256, 260, 300, 1025];
                        let len = lens[(rng_next(&mut rng) as usize) % lens.len()];
                        (0..len).map(|i| Word(1000 + (arrived as u32) * 2000 + i as u32)).collect()
                    }
                };
                let most = if rng_next(&mut rng) % 3 == 0 { 1 } else { 1 + (rng_next(&mut rng) % 12) as u32 };
                let draw = match rng_next(&mut rng) % 6 {
                    0 => Draw::new(0.8, 0.9, 40, 0.0, seed + arrived as u64).unwrap(),
                    1 => Draw::new(1.0, 1.0, 0, 0.0, seed + arrived as u64).unwrap(),
                    _ => Draw::Greedy,
                };
                let ask = Ask {
                    question: Question {
                        prompt: Arc::from(prompt.as_slice()),
                        most: Rows(most),
                        ends: Arc::from([]),
                        draw,
                        more: None,
                    },
                    alone: false,
                    every_row: false,
                };
                if let Ok(no) = desk.arrive(ask, Time(now)) {
                    chats.insert(no, (prompt, Vec::new(), now, None));
                    arrived += 1;
                } else {
                    break;
                }
            }

            // Random hang-ups (leave)
            if !chats.is_empty() && rng_next(&mut rng) % 12 == 0 {
                let victims: Vec<_> = chats.keys().copied().collect();
                let victim = victims[(rng_next(&mut rng) as usize) % victims.len()];
                if desk.leave(victim) {
                    chats.remove(&victim);
                }
            }

            let Some(order) = desk.next(Time(now)) else {
                break;
            };
            let piece = order.piece();

            // Check no two active chats in this order share a slot, and no fork reads a slot whose saved snapshot is being overwritten in the same order!
            let mut used_slots = BTreeSet::new();
            let mut saving_slots = BTreeSet::new();
            match &order {
                Order::Read { chunks, .. } => {
                    for ch in chunks {
                        let Chunk::Read(p) = ch else { panic!("unexpected write in Read") };
                        assert!(used_slots.insert(p.slot), "seed={seed}: duplicate slot {:?} in Read", p.slot);
                        if p.save.is_some() {
                            saving_slots.insert(p.slot);
                        }
                    }
                    for ch in chunks {
                        let Chunk::Read(p) = ch else { unreachable!() };
                        if let Some(desk::Start::Waypoint { bank, at }) = p.start {
                            let bank = &hw[usize::from(slots) + usize::from(bank)];
                            assert_eq!(bank.delta_saved, p.words[..at.0 as usize], "seed={seed}: the waypoint's delta state is not that of its text at {at:?}");
                            assert_eq!(bank.untaped_saved, p.words[..at.0 as usize], "seed={seed}: the waypoint's lexical state is not that of its text at {at:?}");
                        }
                        if let Some(desk::Start::Fork { from, at }) = p.start {
                            assert!(
                                !saving_slots.contains(&from),
                                "seed={seed}: fork reads slot {:?} while that slot saves in the same order!",
                                from
                            );
                            let s = usize::from(from.0);
                            let expect_len = if at.0 as usize + 1 == p.words.len() { p.words.len() } else { at.0 as usize };
                            assert_eq!(
                                hw[s].delta_saved,
                                p.words[..expect_len],
                                "seed={seed}: fork delta_saved mismatch on slot {s} at {:?} (prompt len {})",
                                at,
                                p.words.len()
                            );
                            assert_eq!(
                                hw[s].untaped_saved,
                                p.words[..expect_len],
                                "seed={seed}: fork untaped_saved mismatch on slot {s} at {:?} (prompt len {})",
                                at,
                                p.words.len()
                            );
                            if at.0 as usize + 1 == p.words.len() {
                                assert_eq!(
                                    hw[s].saved_hidden.as_deref(),
                                    Some(&*p.words),
                                    "seed={seed}: fork replay saved_hidden mismatch on slot {s}"
                                );
                            }
                        }
                    }
                }
                Order::Write { rounds, .. } => {
                    for r in rounds {
                        assert!(used_slots.insert(r.slot), "seed={seed}: duplicate slot {:?} in Write", r.slot);
                    }
                }
                _ => panic!("unexpected order"),
            }

            // Run real Share::letter and Share::steps + Plan::audit!
            let mut letter = Letter::new(&mut buf);
            let batch = part.letter(&order, &mut letter);
            let steps = part.steps(&batch);
            part.plan().audit(&steps).unwrap_or_else(|e| panic!("seed={seed}: audit failed: {e}"));

            // Apply letter copies & pending updates to hardware model!
            let m = &part.memory;
            // Read pending numbers written into letter for each slot in batch
            let parts = letter.parts().to_vec();
            let letter_copies = letter.copies().to_vec();
            drop(letter);
            let pending_writes: Vec<(usize, [i32; 2])> = {
                let mut res = Vec::new();
                let slots_in_order: Vec<usize> = match &order {
                    Order::Read { chunks, .. } => chunks
                        .iter()
                        .map(|c| {
                            let Chunk::Read(p) = c else { unreachable!() };
                            usize::from(p.slot.0)
                        })
                        .collect(),
                    Order::Write { rounds, .. } => rounds.iter().map(|r| usize::from(r.slot.0)).collect(),
                    _ => vec![],
                };
                for slot in slots_in_order {
                    let pspot = m.sheets[slot].pending.part(0, 8);
                    let mut vals = hw[slot].pending;
                    for &(spot, off) in &parts {
                        if spot == pspot {
                            vals[0] = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                            vals[1] = i32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap());
                        }
                    }
                    res.push((slot, vals));
                }
                res
            };
            for (slot, vals) in pending_writes {
                hw[slot].pending = vals;
            }

            let track_saved = |t: crate::slot::Track| match t.save(1) {
                Step::Copy { to, .. } => to,
                _ => unreachable!(),
            };
            let sheet_saved = |ring: Spot| Spot { at: ring.end().next_multiple_of(256), ..ring };

            // Snapshot source states before applying letter copies (handles forks cleanly).
            let hw_before = hw.clone();
            let apply_copy = |hw: &mut [HwSlot], src_hw: &[HwSlot], to: Spot, from: Spot| {
                for (bank, slot) in (0..usize::from(m.waypoints)).flat_map(|bank| (0..usize::from(slots)).map(move |slot| (bank, slot))) {
                    let (kept, dt, ut) = (usize::from(slots) + bank, delta0.at(slot), untaped0.at(slot));
                    let row = |t: crate::slot::Track| (from.at >= t.after.at && from.end() <= t.after.end()).then(|| ((from.at - t.after.at) / t.before.bytes) as usize);
                    if to == delta0.waypoint(bank) {
                        if from == track_saved(dt) {
                            hw[kept].delta_saved = src_hw[slot].delta_saved.clone();
                        } else if let Some(row) = row(dt) {
                            hw[kept].delta_saved = src_hw[slot].delta_after[row].clone();
                        }
                    } else if to == dt.before && from == delta0.waypoint(bank) {
                        hw[slot].delta_before = src_hw[kept].delta_saved.clone();
                    }
                    if to == untaped0.waypoint(bank) {
                        if from == track_saved(ut) {
                            hw[kept].untaped_saved = src_hw[slot].untaped_saved.clone();
                        } else if let Some(row) = row(ut) {
                            hw[kept].untaped_saved = src_hw[slot].untaped_after[row].clone();
                        }
                    } else if to == ut.before && from == untaped0.waypoint(bank) {
                        hw[slot].untaped_before = src_hw[kept].untaped_saved.clone();
                    }
                    if let Some(d) = &m.draft {
                        if to == d.waypoint_ring(bank) && from == d.sheets[slot].ring {
                            hw[kept].draft_saved = src_hw[slot].draft_ring.clone();
                        } else if to == d.sheets[slot].ring && from == d.waypoint_ring(bank) {
                            hw[slot].draft_ring = src_hw[kept].draft_saved.clone();
                        }
                    }
                }
                // Check Delta track 0
                for dst_s in 0..usize::from(slots) {
                    let dt = delta0.at(dst_s);
                    let dt_saved = track_saved(dt);
                    if to == dt.before {
                        if from == m.zero.part(0, dt.before.bytes) {
                            hw[dst_s].delta_before.clear();
                        } else {
                            for (src_s, src) in src_hw.iter().enumerate().take(usize::from(slots)) {
                                let st = delta0.at(src_s);
                                if from == track_saved(st) {
                                    hw[dst_s].delta_before = src.delta_saved.clone();
                                } else if from == st.before {
                                    hw[dst_s].delta_before = src.delta_before.clone();
                                } else if from.at >= st.after.at && from.end() <= st.after.end() {
                                    let idx = ((from.at - st.after.at) / st.before.bytes) as usize;
                                    hw[dst_s].delta_before = src.delta_after[idx].clone();
                                }
                            }
                        }
                    } else if to == dt_saved {
                        if from == dt.before {
                            hw[dst_s].delta_saved = src_hw[dst_s].delta_before.clone();
                        } else if from.at >= dt.after.at && from.end() <= dt.after.end() {
                            let idx = ((from.at - dt.after.at) / dt.before.bytes) as usize;
                            hw[dst_s].delta_saved = src_hw[dst_s].delta_after[idx].clone();
                        }
                    }
                    let ut = untaped0.at(dst_s);
                    let ut_saved = track_saved(ut);
                    if to == ut.before {
                        if from == m.zero.part(0, ut.before.bytes) {
                            hw[dst_s].untaped_before.clear();
                        } else {
                            for (src_s, src) in src_hw.iter().enumerate().take(usize::from(slots)) {
                                let st = untaped0.at(src_s);
                                if from == track_saved(st) {
                                    hw[dst_s].untaped_before = src.untaped_saved.clone();
                                } else if from == st.before {
                                    hw[dst_s].untaped_before = src.untaped_before.clone();
                                } else if from.at >= st.after.at && from.end() <= st.after.end() {
                                    let idx = ((from.at - st.after.at) / st.before.bytes) as usize;
                                    hw[dst_s].untaped_before = src.untaped_after[idx].clone();
                                }
                            }
                        }
                    } else if to == ut_saved {
                        if from == ut.before {
                            hw[dst_s].untaped_saved = src_hw[dst_s].untaped_before.clone();
                        } else if from.at >= ut.after.at && from.end() <= ut.after.end() {
                            let idx = ((from.at - ut.after.at) / ut.before.bytes) as usize;
                            hw[dst_s].untaped_saved = src_hw[dst_s].untaped_after[idx].clone();
                        }
                    }
                    if let Some(d) = &m.draft {
                        let ds = &d.sheets[dst_s];
                        let ds_saved = sheet_saved(ds.ring);
                        if to == ds.ring {
                            for src_s in 0..usize::from(slots) {
                                if from == sheet_saved(d.sheets[src_s].ring) {
                                    hw[dst_s].draft_ring = src_hw[src_s].draft_saved.clone();
                                }
                            }
                        } else if to == ds_saved && from == ds.ring {
                            hw[dst_s].draft_saved = src_hw[dst_s].draft_ring.clone();
                        }
                    }
                    // Pending copy: pending[0..4] <- pending[4..8]
                    let pspot = m.sheets[dst_s].pending;
                    if to == pspot.part(0, 4) && from == pspot.part(4, 4) {
                        hw[dst_s].pending[0] = src_hw[dst_s].pending[1];
                    }
                    // Saved final head-input row (4 KB) copy between slots (fork-replay)
                    if to == m.saved_hidden(dst_s) {
                        for (src_s, src) in src_hw.iter().enumerate().take(usize::from(slots)) {
                            if from == m.saved_hidden(src_s) {
                                hw[dst_s].saved_hidden = src.saved_hidden.clone();
                            }
                        }
                    }
                }
            };
            for &(to, from) in &letter_copies {
                apply_copy(&mut hw, &hw_before, to, from);
            }

            // Build per-slot input tokens for this order and verify incoming state!
            struct EntryInfo {
                slot: usize,
                from: usize,
                expected_prefix: Vec<Word>,
                words: Vec<Word>,
                is_write: bool,
                is_replay: bool,
                replay_save: bool,
                drafter_rests: bool,
            }
            let infos: Vec<EntryInfo> = match &order {
                Order::Read { chunks, .. } => chunks
                    .iter()
                    .zip(&batch.0)
                    .map(|(c, sh)| {
                        let Chunk::Read(p) = c else { unreachable!() };
                        let from = p.from.0 as usize;
                        let rows = p.rows.0 as usize;
                        let (is_replay, replay_save) = match sh.end {
                            End::Replay { save } => (true, save),
                            _ => (false, false),
                        };
                        EntryInfo {
                            slot: usize::from(p.slot.0),
                            from,
                            expected_prefix: p.words[..from].to_vec(),
                            words: p.words[from..from + rows].to_vec(),
                            is_write: false,
                            is_replay,
                            replay_save,
                            drafter_rests: p.words.len() - from - rows >= WINDOW as usize,
                        }
                    })
                    .collect(),
                Order::Write { rounds, .. } => rounds
                    .iter()
                    .map(|r| {
                        let (prompt, ans, _, _) = &chats[&r.chat];
                        let full: Vec<Word> = prompt.iter().chain(ans).copied().collect();
                        let from = r.from.0 as usize;
                        EntryInfo {
                            slot: usize::from(r.slot.0),
                            from,
                            expected_prefix: full[..from].to_vec(),
                            words: r.words.clone(),
                            is_write: true,
                            is_replay: false,
                            replay_save: false,
                            drafter_rests: false,
                        }
                    })
                    .collect(),
                _ => unreachable!(),
            };

            // Precompute fresh hidden rows (what layers produce in m.work.hidden for non-replay shapes).
            let mut fresh_hidden: Vec<Vec<Word>> = Vec::new();
            for info in infos.iter().filter(|i| !i.is_replay) {
                let mut cur = info.expected_prefix.clone();
                for &w in &info.words {
                    cur.push(w);
                    fresh_hidden.push(cur.clone());
                }
            }
            let mut w_hidden: Vec<Option<Vec<Word>>> = fresh_hidden.into_iter().map(Some).collect();

            // Execute steps on our hardware model! (Only track layer 0 for Delta and layer 1 for Lexical, plus Settle, Copies, saved_hidden and Draft.)
            let delta0_before_all = m.of_slots(delta0.before);
            let mut ran_delta0 = BTreeSet::<usize>::new();
            let mut ran_untaped = BTreeSet::<usize>::new();
            let mut ran_draft_keep = BTreeSet::<usize>::new();
            let mut replay_loaded_hidden = BTreeSet::<usize>::new();
            let mut ran_head = false;
            let settle_delta = |h: &mut HwSlot, into_saved: bool| {
                let p = h.pending[0];
                let fresh = (p & 32) != 0;
                if fresh {
                    return;
                }
                let rows = (p & 15) as usize;
                let tape_id = ((p >> 4) & 1) as usize;
                if rows > 0 {
                    let (base, appended) = h.delta_tapes[tape_id].as_ref().expect("settle reading missing tape");
                    let target = if into_saved { &mut h.delta_saved } else { &mut h.delta_before };
                    assert_eq!(target, base, "settle base mismatch! target len={}, tape base len={}", target.len(), base.len());
                    target.extend_from_slice(&appended[..rows]);
                }
            };

            for step in &steps {
                match step {
                    Step::Copy { to, from } => {
                        let snap = hw.clone();
                        apply_copy(&mut hw, &snap, *to, *from);
                        // Track save_head (m.work.hidden[row] -> m.saved_hidden(slot))
                        if from.at >= m.work.hidden.at && from.end() <= m.work.hidden.end() && from.bytes == 4096 {
                            let row = ((from.at - m.work.hidden.at) / 4096) as usize;
                            for (dst_s, slot_hw) in hw.iter_mut().enumerate().take(usize::from(slots)) {
                                if *to == m.saved_hidden(dst_s) {
                                    slot_hw.saved_hidden = w_hidden.get(row).and_then(|v| v.clone());
                                }
                            }
                        }
                        // Track replay_steps (m.saved_hidden(slot) -> m.work.hidden[row])
                        if to.at >= m.work.hidden.at && to.end() <= m.work.hidden.end() && to.bytes == 4096 {
                            let row = ((to.at - m.work.hidden.at) / 4096) as usize;
                            for (src_s, src_hw) in snap.iter().enumerate().take(usize::from(slots)) {
                                if *from == m.saved_hidden(src_s) {
                                    if w_hidden.len() <= row {
                                        w_hidden.resize(row + 1, None);
                                    }
                                    w_hidden[row] = src_hw.saved_hidden.clone();
                                    replay_loaded_hidden.insert(src_s);
                                }
                            }
                        }
                    }
                    Step::Run(
                        Launch::HeadQwenSift(_)
                        | Launch::HeadQwenSiftOne(_)
                        | Launch::HeadQwenSiftWideOne(_)
                        | Launch::HeadGreedyHalf(_)
                        | Launch::HeadScan(_)
                        | Launch::DrawChoose(_)
                        | Launch::DrawPick(_),
                    ) => {
                        ran_head = true;
                    }
                    Step::Run(Launch::StateQwenSettle(d)) => {
                        let into_saved = d.before.at != m.states()[0].at;
                        settle_delta(&mut hw[d.slot as usize], into_saved);
                    }
                    Step::Run(Launch::StateQwenSettleOne(d)) => {
                        let into_saved = d.before.at != m.states()[0].at;
                        settle_delta(&mut hw[d.slot as usize], into_saved);
                    }
                    Step::Run(Launch::StateQwenDelta(d)) if d.before == delta0_before_all => {
                        for i in 0..8 {
                            if d.counts[i] == 0 {
                                break;
                            }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_delta0.insert(slot) {
                                settle_delta(&mut hw[slot], false);
                                assert_eq!(
                                    hw[slot].delta_before, info.expected_prefix,
                                    "seed={seed} {cards}c/{slots}s slot={slot}: Delta before state MISMATCH at from={} (is_write={})! hw has len={}, expected len={}",
                                    info.from, info.is_write, hw[slot].delta_before.len(), info.expected_prefix.len()
                                );
                                let own_tape = ((hw[slot].pending[1] >> 4) & 1) as usize;
                                hw[slot].delta_tapes[own_tape] = Some((hw[slot].delta_before.clone(), info.words.clone()));
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenDeltaOne(d)) if d.before == delta0_before_all => {
                        for i in 0..8 {
                            if d.counts[i] == 0 {
                                break;
                            }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_delta0.insert(slot) {
                                settle_delta(&mut hw[slot], false);
                                assert_eq!(
                                    hw[slot].delta_before, info.expected_prefix,
                                    "seed={seed} {cards}c/{slots}s slot={slot}: DeltaOne before state MISMATCH at from={} (is_write={})! hw has len={}, expected len={}",
                                    info.from, info.is_write, hw[slot].delta_before.len(), info.expected_prefix.len()
                                );
                                let own_tape = ((hw[slot].pending[1] >> 4) & 1) as usize;
                                hw[slot].delta_tapes[own_tape] = Some((hw[slot].delta_before.clone(), info.words.clone()));
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenDeltaTwelveOne(d)) if d.before == delta0_before_all => {
                        for i in 0..8 {
                            if d.counts[i] == 0 {
                                break;
                            }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_delta0.insert(slot) {
                                settle_delta(&mut hw[slot], false);
                                assert_eq!(
                                    hw[slot].delta_before, info.expected_prefix,
                                    "seed={seed} {cards}c/{slots}s slot={slot}: DeltaTwelveOne before state MISMATCH at from={} (is_write={})! hw has len={}, expected len={}",
                                    info.from, info.is_write, hw[slot].delta_before.len(), info.expected_prefix.len()
                                );
                                let own_tape = ((hw[slot].pending[1] >> 4) & 1) as usize;
                                hw[slot].delta_tapes[own_tape] = Some((hw[slot].delta_before.clone(), info.words.clone()));
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenDeltaWideTwelveOne(d)) if d.before == delta0_before_all => {
                        for i in 0..8 {
                            if d.counts[i] == 0 {
                                break;
                            }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_delta0.insert(slot) {
                                settle_delta(&mut hw[slot], false);
                                assert_eq!(
                                    hw[slot].delta_before, info.expected_prefix,
                                    "seed={seed} {cards}c/{slots}s slot={slot}: DeltaWideTwelveOne before state MISMATCH at from={} (is_write={})! hw has len={}, expected len={}",
                                    info.from, info.is_write, hw[slot].delta_before.len(), info.expected_prefix.len()
                                );
                                let own_tape = ((hw[slot].pending[1] >> 4) & 1) as usize;
                                hw[slot].delta_tapes[own_tape] = Some((hw[slot].delta_before.clone(), info.words.clone()));
                            }
                        }
                    }
                    Step::Run(Launch::StateDelta(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_delta0.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.expected_prefix, "seed={seed} StateDelta before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 {
                                    hw[slot].delta_after[snap as usize] = cur.clone();
                                }
                            }
                        }
                    }
                    Step::Run(Launch::StateDeltaPart(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_delta0.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.expected_prefix, "seed={seed} StateDeltaPart before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 {
                                    hw[slot].delta_after[snap as usize] = cur.clone();
                                }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenBlockDelta(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_delta0.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.expected_prefix, "seed={seed} QwenBlockDelta before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            cur.extend_from_slice(&info.words);
                            hw[slot].delta_after[0] = cur;
                        }
                    }
                    Step::Run(Launch::StateQwenBlockDeltaOne(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_delta0.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.expected_prefix, "seed={seed} QwenBlockDeltaOne before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            cur.extend_from_slice(&info.words);
                            hw[slot].delta_after[0] = cur;
                        }
                    }
                    Step::Run(Launch::StateQwenLexed(d)) => {
                        for i in 0..8 {
                            if d.counts[i] == 0 { break; }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_untaped.insert(slot) {
                                assert_eq!(hw[slot].untaped_before, info.expected_prefix, "seed={seed} Lexed before mismatch");
                                let mut cur = hw[slot].untaped_before.clone();
                                for (r, &w) in info.words.iter().enumerate() {
                                    cur.push(w);
                                    hw[slot].untaped_after[r] = cur.clone();
                                }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenLexedOne(d)) => {
                        for i in 0..8 {
                            if d.counts[i] == 0 { break; }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_untaped.insert(slot) {
                                assert_eq!(hw[slot].untaped_before, info.expected_prefix, "seed={seed} LexedOne before mismatch");
                                let mut cur = hw[slot].untaped_before.clone();
                                for (r, &w) in info.words.iter().enumerate() {
                                    cur.push(w);
                                    hw[slot].untaped_after[r] = cur.clone();
                                }
                            }
                        }
                    }
                    Step::Run(Launch::StateLexical(d)) => {
                        let slot = ((d.past.at - untaped0.before.at) / untaped0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_untaped.insert(slot) {
                            assert_eq!(hw[slot].untaped_before, info.expected_prefix, "seed={seed} Lexical before mismatch");
                            let mut cur = hw[slot].untaped_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 {
                                    hw[slot].untaped_after[snap as usize] = cur.clone();
                                }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenLexical(d)) => {
                        let slot = ((d.past.at - untaped0.before.at) / untaped0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_untaped.insert(slot) {
                            assert_eq!(hw[slot].untaped_before, info.expected_prefix, "seed={seed} QwenLexical before mismatch");
                            let mut cur = hw[slot].untaped_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 {
                                    hw[slot].untaped_after[snap as usize] = cur.clone();
                                }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenConvolve(d)) => {
                        let slot = ((d.past.at - untaped0.before.at) / untaped0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_untaped.insert(slot) {
                            assert_eq!(hw[slot].untaped_before, info.expected_prefix, "seed={seed} QwenConvolve before mismatch");
                            let mut cur = hw[slot].untaped_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.count - d.keep);
                                if snap >= 0 {
                                    hw[slot].untaped_after[snap as usize] = cur.clone();
                                }
                            }
                        }
                    }
                    Step::Run(Launch::DraftQwenPast(d)) => {
                        for i in 0..d.rows as usize {
                            let slot = d.which[i] as usize;
                            let nth = d.nth[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            let pos = (info.from + nth) as u32;
                            hw[slot].draft_ring.insert(pos % (WINDOW + 8), info.words[nth]);
                            ran_draft_keep.insert(slot);
                        }
                    }
                    Step::Run(Launch::DraftQwenPastOne(d)) => {
                        for i in 0..d.rows as usize {
                            let slot = d.which[i] as usize;
                            let nth = d.nth[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            let pos = (info.from + nth) as u32;
                            hw[slot].draft_ring.insert(pos % (WINDOW + 8), info.words[nth]);
                            ran_draft_keep.insert(slot);
                        }
                    }
                    Step::Run(Launch::DraftQwenPastTen(d)) => {
                        for i in 0..d.rows as usize {
                            let slot = d.which[i] as usize;
                            let nth = d.nth[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            let pos = (info.from + nth) as u32;
                            hw[slot].draft_ring.insert(pos % (WINDOW + 8), info.words[nth]);
                            ran_draft_keep.insert(slot);
                        }
                    }
                    Step::Run(Launch::DraftQwenPastTenOne(d)) => {
                        for i in 0..d.rows as usize {
                            let slot = d.which[i] as usize;
                            let nth = d.nth[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            let pos = (info.from + nth) as u32;
                            hw[slot].draft_ring.insert(pos % (WINDOW + 8), info.words[nth]);
                            ran_draft_keep.insert(slot);
                        }
                    }
                    Step::Run(Launch::DraftDenseKeep(d)) => {
                        if let Some(dr) = &m.draft
                            && let Some(slot) = dr.sheets.iter().position(|s| d.first == s.first)
                        {
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            let n = info.words.len();
                            let skip = n.saturating_sub(WINDOW as usize);
                            for (k, &w) in info.words[skip..].iter().enumerate() {
                                let pos = (info.from + skip + k) as u32;
                                hw[slot].draft_ring.insert(pos % (WINDOW + 8), w);
                            }
                            ran_draft_keep.insert(slot);
                        }
                    }
                    Step::Run(Launch::DraftDenseKeepFour(d)) => {
                        if let Some(dr) = &m.draft
                            && let Some(slot) = dr.sheets.iter().position(|s| d.first == s.first)
                        {
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            let n = info.words.len();
                            let skip = n.saturating_sub(WINDOW as usize);
                            for (k, &w) in info.words[skip..].iter().enumerate() {
                                let pos = (info.from + skip + k) as u32;
                                hw[slot].draft_ring.insert(pos % (WINDOW + 8), w);
                            }
                            ran_draft_keep.insert(slot);
                        }
                    }
                    _ => {}
                }
            }
            for info in &infos {
                if info.is_replay {
                    let mut full = info.expected_prefix.clone();
                    full.extend_from_slice(&info.words);
                    assert!(!ran_delta0.contains(&info.slot), "seed={seed}: End::Replay must not run delta0 for slot {}", info.slot);
                    assert!(!ran_untaped.contains(&info.slot), "seed={seed}: End::Replay must not run untaped for slot {}", info.slot);
                    assert!(replay_loaded_hidden.contains(&info.slot), "seed={seed}: End::Replay did not copy saved_hidden for slot {}", info.slot);
                    assert!(ran_head, "seed={seed}: End::Replay did not run head");
                    assert_eq!(hw[info.slot].delta_before, full, "seed={seed}: End::Replay delta_before mismatch on slot {}", info.slot);
                    assert_eq!(hw[info.slot].untaped_before, full, "seed={seed}: End::Replay untaped_before mismatch on slot {}", info.slot);
                    assert_eq!(hw[info.slot].saved_hidden.as_deref(), Some(full.as_slice()), "seed={seed}: End::Replay saved_hidden mismatch on slot {}", info.slot);
                    if info.replay_save {
                        assert_eq!(hw[info.slot].delta_saved, full, "seed={seed}: End::Replay(save=true) delta_saved mismatch on slot {}", info.slot);
                        assert_eq!(hw[info.slot].untaped_saved, full, "seed={seed}: End::Replay(save=true) untaped_saved mismatch on slot {}", info.slot);
                    }
                } else {
                    assert!(ran_delta0.contains(&info.slot), "seed={seed}: delta0 did not run for slot {}", info.slot);
                    assert!(
                        ran_untaped.contains(&info.slot),
                        "seed={seed} {cards}c/{slots}s: untaped did not run for slot {} (order={:?}, steps={:?})",
                        info.slot,
                        infos.iter().map(|i| (i.slot, i.from, i.words.len(), i.is_write)).collect::<Vec<_>>(),
                        steps.iter().take(20).map(|s| match s { Step::Run(l) => l.name(), Step::Copy { .. } => "Copy" }).collect::<Vec<_>>()
                    );
                    if drafter.is_some() && !info.drafter_rests {
                        assert!(ran_draft_keep.contains(&info.slot), "seed={seed}: drafter keep did not run for slot {}", info.slot);
                    }
                }
            }

            // What a pass has left in a bank is the text up to there, and the drafter's whole window before it.
            if let Order::Read { chunks, .. } = &order {
                for c in chunks {
                    let Chunk::Read(p) = c else { unreachable!() };
                    let Some(desk::Save::Waypoint(bank)) = p.save else { continue };
                    let (to, kept) = (p.from.0 + p.rows.0, &hw[usize::from(slots) + usize::from(bank)]);
                    assert_eq!(kept.delta_saved, p.words[..to as usize], "seed={seed}: delta state left in waypoint bank {bank}");
                    assert_eq!(kept.untaped_saved, p.words[..to as usize], "seed={seed}: lexical state left in waypoint bank {bank}");
                    for pos in (to.saturating_sub(WINDOW)..to).filter(|_| drafter.is_some()) {
                        let held = kept.draft_saved.get(&(pos % (WINDOW + 8))).copied();
                        assert_eq!(held, Some(p.words[pos as usize]), "seed={seed}: the drafter's ring left in waypoint bank {bank} at pos={pos} (end={to})");
                    }
                }
            }

            // Advance simulated time using batching's own pass costs and verify max_wait!
            let cost = match &order {
                Order::Read { chunks, .. } => {
                    let total: u32 = chunks.iter().map(|c| match c { Chunk::Read(p) => p.rows.0, _ => 0 }).sum();
                    fit.batching.read.iter().find(|p| p.rows.0 >= total).unwrap_or(fit.batching.read.last().unwrap()).cost.0
                }
                Order::Write { rounds, .. } => {
                    let total: u32 = rounds.iter().map(|r| r.rows.0).sum();
                    fit.batching.round_time(rounds.len(), Rows(total)).0
                }
                _ => 0,
            };
            now += cost;

            // Produce replies and verify writer wait <= max_wait and draft ring integrity!
            let said: Vec<Said> = match &order {
                Order::Read { chunks, .. } => {
                    let mut out = Vec::new();
                    for ch in chunks {
                        let Chunk::Read(p) = ch else { unreachable!() };
                        if p.last.is_some() {
                            if drafter.is_some() {
                                // Verify every word in the drafter's visible window is intact in hw[slot].draft_ring!
                                let end = p.from.0 + p.rows.0;
                                let win_start = end.saturating_sub(WINDOW);
                                let slot = usize::from(p.slot.0);
                                for pos in win_start..end {
                                    assert_eq!(
                                        hw[slot].draft_ring.get(&(pos % (WINDOW + 8))).copied(),
                                        Some(p.words[pos as usize]),
                                        "seed={seed} {cards}c/{slots}s slot={slot}: draft ring mismatch at pos={pos} (end={end})"
                                    );
                                }
                            }
                            if let Some((_, _, _, lw)) = chats.get_mut(&p.chat) {
                                *lw = Some(now);
                            }
                            let first = Word(80_000 + (p.chat.0 as u32) * 100);
                            let drafts = if drafter.is_some() {
                                Drafts {
                                    words: vec![Word(first.0 + 1), Word(first.0 + 2), Word(first.0 + 3)],
                                    parents: vec![],
                                    chances: vec![desk::Chance::of(0.6).unwrap(), desk::Chance::of(0.36).unwrap(), desk::Chance::of(0.2).unwrap()],
                                }
                            } else {
                                Drafts::default()
                            };
                            out.push(Said { words: vec![first], logs: None, drafts });
                        }
                    }
                    out
                }
                Order::Write { rounds, .. } => rounds
                    .iter()
                    .map(|r| {
                        let accept = (rng_next(&mut rng) as usize) % r.words.len();
                        let mut words: Vec<Word> = r.words[1..=accept].to_vec();
                        words.push(Word(80_000 + (r.chat.0 as u32) * 100 + r.from.0 + accept as u32 + 1));
                        if let Some((_, _, _, lw)) = chats.get_mut(&r.chat) {
                            if let Some(prev) = *lw {
                                let gap = now - prev;
                                assert!(
                                    gap <= max_wait,
                                    "seed={seed} {cards}c/{slots}s chat={:?}: writer stood still {gap} us > max_wait {max_wait} us",
                                    r.chat
                                );
                            }
                            *lw = Some(now);
                        }
                        let drafts = if drafter.is_some() {
                            let base = words.last().unwrap().0;
                            Drafts {
                                words: vec![Word(base + 1), Word(base + 2)],
                                parents: vec![],
                                chances: vec![desk::Chance::of(0.5).unwrap(), desk::Chance::of(0.25).unwrap()],
                            }
                        } else {
                            Drafts::default()
                        };
                        Said { words, logs: None, drafts }
                    })
                    .collect(),
                _ => unreachable!(),
            };

            // Mid-flight hang-ups: cancel a chat while this order is in flight (before desk.done)!
            if !chats.is_empty() && rng_next(&mut rng) % 10 == 0 {
                let victims: Vec<_> = chats.keys().copied().collect();
                let victim = victims[(rng_next(&mut rng) as usize) % victims.len()];
                if desk.leave(victim) {
                    chats.remove(&victim);
                }
            }

            for got in desk.done(piece, said) {
                if let Some((prompt, ans, _, _)) = chats.get_mut(&got.chat) {
                    ans.extend(got.words);
                    if got.finish.is_some() {
                        let mut hist = prompt.clone();
                        hist.extend_from_slice(ans);
                        finished_histories.push(hist);
                        chats.remove(&got.chat);
                    }
                }
            }
            desk.tidy();
        }
    }
}

#[test]
fn saved_short_prompt_replay_preserves_before_state() {
    for cards in [1usize, 4] {
        let heads: Vec<_> = (0..cards).map(|r| synth_head(r, cards, None, None)).collect();
        let refs: Vec<_> = heads.iter().collect();
        let fam = Qwen4::read(&refs).unwrap();
        let mut fit = fam
            .fit(32 << 30, &Wishes { chats: Some(1), pass: Some(Rows(64)), longest: Some(Pos(4096)), drafts: Some(Rows(0)), ..Default::default() })
            .unwrap();
        fit.parts[0].lexicon = Some(Arc::new(Lexicon::zero(16)));
        let part = &mut fit.parts[0];
        let mut buf = vec![0u8; part.plan().letter as usize];
        let mut desk = Desk::new(Policy(fit.batching), fit.settings);
        let prompt: Arc<[Word]> = (10..78).map(Word).collect(); // 68 words: 64 long + 4 saved short tail
        let ask = || Ask {
            question: Question { prompt: prompt.clone(), most: Rows(1), ends: Arc::from([]), draw: Draw::Greedy, more: None },
            alone: false,
            every_row: false,
        };
        let [before_states, _, _] = part.memory.states();

        // 1. First chat reads 0..64 (long) then 64..68 (short, save=true) and finishes (most=1).
        desk.arrive(ask(), Time(0)).unwrap();
        let o1 = desk.next(Time(0)).unwrap();
        let b1 = part.letter(&o1, &mut Letter::new(&mut buf));
        part.plan().audit(&part.steps(&b1)).unwrap();
        desk.done(o1.piece(), vec![]);

        let o2 = desk.next(Time(1)).unwrap();
        let b2 = part.letter(&o2, &mut Letter::new(&mut buf));
        let steps2 = part.steps(&b2);
        part.plan().audit(&steps2).unwrap();
        let settle_wrote_before = steps2.iter().any(|step| match step {
            Step::Run(Launch::StateQwenSettle(d)) => d.before.meets(before_states),
            Step::Run(Launch::StateQwenSettleOne(d)) => d.before.meets(before_states),
            _ => false,
        });
        desk.done(o2.piece(), vec![Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() }]);
        desk.tidy();

        // 2. Under qwen-caps, an immediate repeat of the exact same 68-word prompt resumes from the
        //    kept prompt snapshot at Pos(67) (`from_copy: true`) via layer-free `End::Replay`, copying
        //    `saved_hidden` and restoring `before` from `saved`.
        desk.arrive(ask(), Time(2)).unwrap();
        let o3 = desk.next(Time(2)).unwrap();
        let Order::Read { chunks, .. } = &o3 else { panic!("expected replay read") };
        let Chunk::Read(p3) = &chunks[0] else { unreachable!() };
        assert_eq!(p3.start, Some(desk::Start::Slot { at: Pos(67), from_copy: true }));
        let mut l3 = Letter::new(&mut buf);
        let b3 = part.letter(&o3, &mut l3);
        assert_eq!(b3.0[0].end, End::Replay { save: false });
        let steps3 = part.steps(&b3);
        part.plan().audit(&steps3).unwrap();
        assert!(l3.copies().iter().any(|(to, _)| to.meets(before_states)), "{cards}c: Replay did not restore before from saved");
        assert!(
            steps3.iter().any(|s| matches!(s, Step::Copy { to, from } if *from == part.memory.saved_hidden(0) && *to == part.memory.work.hidden.part(0, 4096))),
            "{cards}c: Replay did not load saved_hidden"
        );
        desk.done(o3.piece(), vec![Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() }]);
        desk.tidy();

        // 3. Direct Fault-1 regression check: settling a saved short prompt chunk (`from=64, rows=4, save=true`)
        //    must write `saved_states` and leave `before_states` untouched at Pos(64), so any non-copy resume
        //    at Pos(64) (e.g. after a cancelled order) does not read Pos(68) from `before`.
        let [saved_states, _, _] = part.memory.saved_states();
        let settle_wrote_saved = steps2.iter().any(|step| match step {
            Step::Run(Launch::StateQwenSettle(d)) => d.before.meets(saved_states),
            Step::Run(Launch::StateQwenSettleOne(d)) => d.before.meets(saved_states),
            _ => false,
        });
        assert!(
            !settle_wrote_before && settle_wrote_saved,
            "{cards}c: saved short prompt must settle into saved_states (not before_states)! wrote_before={settle_wrote_before}, wrote_saved={settle_wrote_saved}"
        );
    }
}

#[test]
fn random_desk_policy_and_hardware_slot_model() {
    run_random_desk_and_slot_model(1, 1, 64, None, 200);
    run_random_desk_and_slot_model(1, 4, 1024, Some(INCOAI), 200);
    run_random_desk_and_slot_model(1, 8, 1024, Some(PREXON), 200);
    run_random_desk_and_slot_model(4, 4, 1024, Some(INCOAI), 200);
    run_random_desk_and_slot_model(4, 8, 1024, Some(PREXON), 200);
}

#[test]
fn check_twelve_vs_fp16_and_two_card_and_panels() {
    let _guard = TWELVE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. HONEYPOT_QWEN_TWELVE=0 on 1 card: verify FP16 fallback loads and audits cleanly for None, IncoAI, Prexon
    //    and report VRAM headroom on 32 GiB.
    // SAFETY: guarded by TWELVE_ENV_LOCK across tests in this module.
    unsafe { std::env::set_var("HONEYPOT_QWEN_TWELVE", "0"); }
    for (label, drafter) in [("1c-fp16-none", None), ("1c-fp16-incoai", Some(INCOAI)), ("1c-fp16-prexon", Some(PREXON))] {
        let head = synth_head(0, 1, drafter, None);
        let fam = Qwen4::read(&[&head]).unwrap();
        for chats in [1u8, 4, 8] {
            let res = fam.fit(
                32 << 30,
                &Wishes {
                    chats: Some(chats),
                    pass: Some(Rows(4096)),
                    drafts: Some(Rows(if drafter.is_some() { 7 } else { 0 })),
                    ..Default::default()
                },
            );
            match res {
                Ok(mut fit) => {
                    assert!(fit.parts[0].memory.twelve.is_none(), "{label} chats={chats}: HONEYPOT_QWEN_TWELVE=0 must disable twelve-bit");
                    eprintln!("FP16 {label} chats={chats}: OK, longest={} tokens", fit.settings.longest.0);
                    fit.parts[0].lexicon = Some(Arc::new(Lexicon::zero(16)));
                    // Audit 1x8, chats x 8, and 4096 prompt
                    let mut batch = Batch(vec![Shape::new(8, End::Verify)]);
                    batch.0[0].slot = 0;
                    fit.parts[0].plan().audit(&fit.parts[0].steps(&batch)).unwrap();
                    let full_write = Batch(
                        (0..chats)
                            .map(|s| {
                                let mut sh = Shape::new(8, End::Verify);
                                sh.slot = usize::from(s);
                                sh
                            })
                            .collect(),
                    );
                    fit.parts[0].plan().audit(&fit.parts[0].steps(&full_write)).unwrap();
                    let p4096 = Batch(vec![Shape::new(4096, End::Prompt { last: true, save: false })]);
                    fit.parts[0].plan().audit(&fit.parts[0].steps(&p4096)).unwrap();
                }
                Err(e) => {
                    eprintln!("FP16 {label} chats={chats}: REFUSED: {e}");
                }
            }
        }
    }
    // SAFETY: restoring env var inside single-threaded dedicated check test.
    unsafe { std::env::remove_var("HONEYPOT_QWEN_TWELVE"); }

    // 2. Two-card packs: None & IncoAI must load and answer (audit); Prexon must refuse cleanly with a sentence.
    for (label, drafter, expect_ok) in [("2c-none", None, true), ("2c-incoai", Some(INCOAI), true), ("2c-prexon", Some(PREXON), false)] {
        let heads: Vec<_> = (0..2).map(|r| synth_head(r, 2, drafter, None)).collect();
        let refs: Vec<_> = heads.iter().collect();
        let fam = Qwen4::read(&refs).unwrap();
        let res = fam.fit(
            32 << 30,
            &Wishes { chats: Some(4), pass: Some(Rows(4096)), drafts: Some(Rows(if drafter.is_some() { 7 } else { 0 })), ..Default::default() },
        );
        if expect_ok {
            let mut fit = res.unwrap_or_else(|e| panic!("{label} unexpectedly refused: {e}"));
            for p in &mut fit.parts {
                assert!(p.memory.twelve.is_none());
                assert!(p.memory.one.is_none());
                let w4x8 = Batch((0..4).map(|s| { let mut sh = Shape::new(8, End::Verify); sh.slot = s; sh }).collect());
                p.plan().audit(&p.steps(&w4x8)).unwrap();
                let p300 = Batch(vec![Shape::new(300, End::Prompt { last: true, save: false })]);
                p.plan().audit(&p.steps(&p300)).unwrap();
                let p4096 = Batch(vec![Shape::new(4096, End::Prompt { last: true, save: false })]);
                p.plan().audit(&p.steps(&p4096)).unwrap();
            }
        } else {
            let err = res.err().expect("2c-prexon must be refused");
            assert!(err.contains("requires one or four FP16 cards"), "unexpected refusal for {label}: {err}");
            eprintln!("{label}: cleanly refused with: {err}");
        }
    }

    // 3. Panels packs (qwen_panels = 1, 2) on 1c and 4c: None & IncoAI load cleanly without twelve-bit; Prexon refuses cleanly.
    for cards in [1usize, 4] {
        for level in [1u32, 2] {
            for (drafter, expect_ok) in [(None, true), (Some(INCOAI), true), (Some(PREXON), false)] {
                let heads: Vec<_> = (0..cards).map(|r| synth_head(r, cards, drafter, Some(level))).collect();
                let refs: Vec<_> = heads.iter().collect();
                let fam = Qwen4::read(&refs).unwrap();
                let res = fam.fit(
                    32 << 30,
                    &Wishes { chats: Some(4), pass: Some(Rows(1024)), drafts: Some(Rows(if drafter.is_some() { 4 } else { 0 })), ..Default::default() },
                );
                if expect_ok {
                    let fit = res.unwrap_or_else(|e| panic!("{cards}c panels={level} unexpectedly refused: {e}"));
                    assert!(fit.parts[0].memory.twelve.is_none());
                    let b = Batch(vec![Shape::new(8, End::Verify)]);
                    fit.parts[0].plan().audit(&fit.parts[0].steps(&b)).unwrap();
                } else {
                    let err = res.err().expect("panels + Prexon must be refused");
                    assert!(err.contains("requires one or four FP16 cards"), "unexpected refusal: {err}");
                }
            }
        }
    }
}

#[test]
fn adversarial_starvation_and_max_wait() {
    for cards in [1usize, 4] {
        let heads: Vec<_> = (0..cards).map(|r| synth_head(r, cards, Some(INCOAI), None)).collect();
        let refs: Vec<_> = heads.iter().collect();
        let fam = Qwen4::read(&refs).unwrap();
        let fit = fam
            .fit(32 << 30, &Wishes { chats: Some(8), pass: Some(Rows(4096)), longest: Some(Pos(16_384)), drafts: Some(Rows(7)), ..Default::default() })
            .unwrap();
        let max_wait = fit.batching.max_wait.0;
        let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);

        // Long 8,000-word prompt arrives at t=0, followed by a continuous stream of 60 short 32-word prompts
        // while 2 long writers are active!
        let long_p: Arc<[Word]> = (0..8000).map(|i| Word(10_000 + i)).collect();
        let long_chat = desk
            .arrive(
                Ask { question: Question { prompt: long_p, most: Rows(4), ends: Arc::from([]), draw: Draw::Greedy, more: None }, alone: false, every_row: false },
                Time(0),
            )
            .unwrap();

        let mut now = 0u64;
        let mut short_sent = 0u32;
        let mut long_done = false;
        let mut last_write = BTreeMap::<ChatNo, u64>::new();
        let mut max_gap = 0u64;

        for _step in 0..5000 {
            if short_sent < 60 {
                let p: Arc<[Word]> = (0..32).map(|i| Word(50_000 + short_sent * 100 + i)).collect();
                if desk
                    .arrive(
                        Ask { question: Question { prompt: p, most: Rows(4), ends: Arc::from([]), draw: Draw::Greedy, more: None }, alone: false, every_row: false },
                        Time(now),
                    )
                    .is_ok()
                {
                    short_sent += 1;
                }
            }
            let Some(order) = desk.next(Time(now)) else { break };
            let piece = order.piece();
            let cost = match &order {
                Order::Read { chunks, .. } => {
                    let total: u32 = chunks.iter().map(|c| match c { Chunk::Read(p) => p.rows.0, _ => 0 }).sum();
                    fit.batching.read.iter().find(|p| p.rows.0 >= total).unwrap_or(fit.batching.read.last().unwrap()).cost.0
                }
                Order::Write { rounds, .. } => {
                    let total: u32 = rounds.iter().map(|r| r.rows.0).sum();
                    fit.batching.round_time(rounds.len(), Rows(total)).0
                }
                _ => 0,
            };
            now += cost;
            let said: Vec<Said> = match &order {
                Order::Read { chunks, .. } => {
                    let mut out = Vec::new();
                    for ch in chunks {
                        if let Chunk::Read(p) = ch && p.last.is_some() {
                            last_write.insert(p.chat, now);
                            out.push(Said { words: vec![Word(777)], logs: None, drafts: Drafts::default() });
                        }
                    }
                    out
                }
                Order::Write { rounds, .. } => rounds
                    .iter()
                    .map(|r| {
                        if let Some(&prev) = last_write.get(&r.chat) {
                            let gap = now - prev;
                            max_gap = max_gap.max(gap);
                            assert!(gap <= max_wait, "{cards}c: writer {:?} waited {gap} us > max_wait {max_wait} us", r.chat);
                        }
                        last_write.insert(r.chat, now);
                        Said { words: vec![Word(778)], logs: None, drafts: Drafts::default() }
                    })
                    .collect(),
                _ => vec![],
            };
            for got in desk.done(piece, said) {
                if got.finish.is_some() {
                    last_write.remove(&got.chat);
                    if got.chat == long_chat {
                        long_done = true;
                    }
                }
            }
            desk.tidy();
        }
        assert!(long_done, "{cards}c: 8,000-word prompt starved under continuous short-prompt arrivals!");
        eprintln!("{cards}c starvation/max_wait check: OK (long prompt finished, max writer gap {max_gap} us <= {max_wait} us)");
    }
}

#[test]
fn fork_across_see_does_not_overwrite_parent_slot() {
    use desk::pictures::{Id, Named, Picture};
    // Test both p3_len=50 (panics in Share::letter with "wrong Qwen4 snapshot") and p3_len=300
    // (silently overwrites slot 0's saved snapshot at Pos(299) with Chat 3's prompt before Chat 2 forks it!).
    for p3_len in [50u32, 300u32] {
        let heads: Vec<_> = (0..4).map(|r| synth_head(r, 4, None, None)).collect();
        let refs: Vec<_> = heads.iter().collect();
        let family = Qwen4::read(&refs).unwrap();
        let mut fit = family
            .fit(32 << 30, &Wishes { chats: Some(2), pass: Some(Rows(1024)), longest: Some(Pos(4096)), drafts: Some(Rows(0)), ..Default::default() })
            .unwrap();
        fit.parts[0].lexicon = Some(Arc::new(Lexicon::zero(16)));
        let part = &mut fit.parts[0];
        let mut buf = vec![0u8; part.plan().letter as usize];
        let mut desk = Desk::new(Policy(fit.batching), fit.settings);

        let base: Vec<Word> = (0..300).map(|i| Word(500 + i)).collect();
        let c1 = desk
            .arrive(
                Ask {
                    question: Question { prompt: Arc::from(base.as_slice()), most: Rows(2), ends: Arc::from([]), draw: Draw::Greedy, more: None },
                    alone: false,
                    every_row: false,
                },
                Time(0),
            )
            .unwrap();
        // Under qwen-caps, a 300-word prompt reads whole in 1 Order::Read pass (emitting word 1 of 2),
        // leaving Chat 1 actively writing in slot 0 with its prompt snapshot saved at Pos(300).
        let o1 = desk.next(Time(0)).unwrap();
        assert!(matches!(o1, Order::Read { .. }), "expected single Read pass for 300-word prompt");
        let b1 = part.letter(&o1, &mut Letter::new(&mut buf));
        part.plan().audit(&part.steps(&b1)).unwrap();
        assert_eq!(o1.answers().len(), 1, "expected first word from single 300-word Read pass");
        desk.done(o1.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);

        // Chat 2 extends Chat 1's 300-word prompt with an unseen picture after pos 299.
        let (h, w) = (8usize, 8usize);
        let width = (w * 3072).div_ceil(588);
        let blocks = vec![[0u8; 588]; h * width];
        let named = Named::new(Picture::with_rows(Id([7u8; 32]), h, width, h * w, &blocks).unwrap()).unwrap();
        let mut p2 = base.clone();
        p2.push(Word(248053));
        p2.extend(named.words());
        p2.push(Word(248054));
        p2.push(Word(999));
        let c2 = desk
            .arrive(
                Ask {
                    question: Question {
                        prompt: Arc::from(p2.as_slice()),
                        most: Rows(1),
                        ends: Arc::from([]),
                        draw: Draw::Greedy,
                        more: desk::More::with_pictures(None, vec![named]),
                    },
                    alone: false,
                    every_row: false,
                },
                Time(2),
            )
            .unwrap();

        // Chat 3 has an unrelated prompt.
        let p3: Vec<Word> = (0..p3_len).map(|i| Word(90_000 + i)).collect();
        let c3 = desk
            .arrive(
                Ask {
                    question: Question { prompt: Arc::from(p3.as_slice()), most: Rows(1), ends: Arc::from([]), draw: Draw::Greedy, more: None },
                    alone: false,
                    every_row: false,
                },
                Time(2),
            )
            .unwrap();

        let o_see = desk.next(Time(2)).unwrap();
        assert!(matches!(o_see, Order::See { .. }), "expected Order::See for Chat 2");
        assert!(desk.leave(c1));
        desk.done(o_see.piece(), vec![]);
        desk.tidy();

        let mut c2_forked = false;
        let mut c3_touched_slot0_before_c2_fork = false;
        for tick in 3..20 {
            let Some(order) = desk.next(Time(tick)) else { break };
            if let Order::Read { chunks, .. } = &order {
                for ch in chunks {
                    if let Chunk::Read(p) = ch {
                        if p.chat == c3 && p.slot.0 == 0 && !c2_forked {
                            c3_touched_slot0_before_c2_fork = true;
                        }
                        if p.chat == c2 && matches!(p.start, Some(desk::Start::Fork { from, .. }) if from.0 == 0) {
                            assert!(
                                !c3_touched_slot0_before_c2_fork,
                                "p3_len={p3_len}: Chat 3 reused slot 0 before Chat 2 executed Start::Fork from slot 0!"
                            );
                            c2_forked = true;
                        }
                    }
                }
            }
            if !matches!(order, Order::See { .. }) {
                let b = part.letter(&order, &mut Letter::new(&mut buf));
                part.plan().audit(&part.steps(&b)).unwrap();
            }
            let said = order
                .answers()
                .iter()
                .map(|_| Said { words: vec![Word(77)], logs: None, drafts: Drafts::default() })
                .collect();
            desk.done(order.piece(), said);
            desk.tidy();
        }
        assert!(c2_forked, "p3_len={p3_len}: Chat 2 never ran its fork");
    }
}

#[test]
fn one_card_fit_caps_room_to_door_limit() {
    let _guard = TWELVE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // On a >34 GiB single card (e.g. 48 GiB or 80 GiB), Qwen4's max_position_embeddings is 1,048,576,
    // while one-card attention doors (`attention_qwen_heads*_one`, `attention_qwen_heads_wide*_one`)
    // accept at most room <= 524,288 (32,768 pages, after a292bc73). Qwen4::fit must cap pages so
    // every written round passes Plan::audit instead of failing at runtime.
    let head = synth_head(0, 1, Some(INCOAI), None);
    let fam = Qwen4::read(&[&head]).unwrap();
    for room in [48u64 << 30, 80u64 << 30] {
        let fit = fam
            .fit(
                room,
                &Wishes {
                    chats: Some(4),
                    pass: Some(Rows(4096)),
                    drafts: Some(Rows(7)),
                    ..Default::default()
                },
            )
            .unwrap();
        let part = &fit.parts[0];
        assert!(
            part.memory.slots <= 524_288,
            "room={} GiB: one-card slots={} exceeds attention door limit 524,288",
            room >> 30,
            part.memory.slots
        );
        for rows in [1usize, 8, 17, 32] {
            let batch = Batch(
                (0..rows.div_ceil(8))
                    .map(|s| {
                        let mut sh = Shape::new((rows - s * 8).min(8), End::Verify);
                        sh.slot = s;
                        sh
                    })
                    .collect(),
            );
            part.plan()
                .audit(&part.steps(&batch))
                .unwrap_or_else(|e| panic!("room={} GiB rows={rows}: audit failed: {e}", room >> 30));
        }
    }
}

#[test]
fn round2_memory_audit_kept_scores_wide_narrow_and_draws() {
    let _guard = TWELVE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. 4-card 16 GiB (15,833 MiB) and 1-card 32 GiB (32,210 MiB) room fits with a292bc73 + One::wide_bytes,
    //    across 1..=8 chats, pass = 8/64/3840/4096, None/IncoAI/Prexon, Greedy/Bounded/Full/Logs/Changes/Masks,
    //    End::Replay, and mixed Fresh + Replay batches.
    for (label, cards, room, chats, pass, drafter) in [
        ("4c-16G-4ch-3840-incoai", 4usize, 15_833u64 << 20, 4u8, 3840u32, Some(INCOAI)),
        ("4c-16G-8ch-4096-prexon", 4, 15_833 << 20, 8, 4096, Some(PREXON)),
        ("1c-32G-4ch-3840-incoai", 1, 32_210 << 20, 4, 3840, Some(INCOAI)),
        ("1c-32G-8ch-4096-prexon", 1, 32_210 << 20, 8, 4096, Some(PREXON)),
        ("1c-32G-1ch-8-none", 1, 32_210 << 20, 1, 8, None),
        ("1c-32G-8ch-64-incoai", 1, 32_210 << 20, 8, 64, Some(INCOAI)),
    ] {
        let heads: Vec<_> = (0..cards).map(|r| synth_head(r, cards, drafter, None)).collect();
        let refs: Vec<_> = heads.iter().collect();
        let fam = Qwen4::read(&refs).unwrap();
        let fit = fam
            .fit(
                room,
                &Wishes {
                    chats: Some(chats),
                    pass: Some(Rows(pass)),
                    drafts: Some(Rows(if drafter.is_some() { 7 } else { 0 })),
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{label}: fit failed: {e}"));
        let part = &fit.parts[0];
        // Audit: full chats x 8 with Greedy, Bounded, Full, Logs+Changes+Masks, and mixed draw routes!
        let routes = [
            (Route::Greedy, 0, 0, 0),
            (Route::Bounded, 1, 1, 0),
            (Route::Full, 0, 0, 8),
            (Route::Greedy, 0, 0, 8),
        ];
        for (ri, &(route, changes, masks, logs)) in routes.iter().enumerate() {
            let batch = Batch(
                (0..chats)
                    .map(|s| {
                        let mut sh = Shape::new(8, End::Verify);
                        sh.slot = usize::from(s);
                        sh.route = route;
                        sh.changes = changes;
                        sh.masks = masks;
                        sh.logs = logs;
                        sh
                    })
                    .collect(),
            );
            part.plan()
                .audit(&part.steps(&batch))
                .unwrap_or_else(|e| panic!("{label} route#{ri} {chats}x8: audit failed: {e}"));
        }
        // Mixed Greedy + Bounded + Full + Logs in one batch
        if chats >= 4 {
            let batch = Batch(
                (0..chats)
                    .map(|s| {
                        let mut sh = Shape::new(8, End::Verify);
                        sh.slot = usize::from(s);
                        match s % 4 {
                            0 => sh.route = Route::Greedy,
                            1 => {
                                sh.route = Route::Bounded;
                                sh.changes = 1;
                                sh.masks = 1;
                            }
                            2 => {
                                sh.route = Route::Full;
                                sh.logs = 8;
                            }
                            _ => {
                                sh.route = Route::Greedy;
                                sh.logs = 4;
                            }
                        }
                        sh
                    })
                    .collect(),
            );
            part.plan().audit(&part.steps(&batch)).unwrap_or_else(|e| panic!("{label} mixed draws: audit failed: {e}"));
        }
        // Audit End::Replay (save=false and save=true) and mixed Fresh + Replay with Greedy/Bounded/Full/Logs
        for save in [false, true] {
            let replay = Batch(
                (0..chats)
                    .map(|s| {
                        let mut sh = Shape::new(1, End::Replay { save });
                        sh.slot = usize::from(s);
                        sh.route = if s % 3 == 0 { Route::Greedy } else if s % 3 == 1 { Route::Bounded } else { Route::Full };
                        sh.logs = if s % 2 == 0 { 1 } else { 0 };
                        sh
                    })
                    .collect(),
            );
            part.plan()
                .audit(&part.steps(&replay))
                .unwrap_or_else(|e| panic!("{label} replay(save={save}): audit failed: {e}"));
        }
        if chats >= 2 {
            let mut fresh = Shape::new((pass as usize).min(64), End::Prompt { last: true, save: true });
            fresh.slot = 0;
            fresh.route = Route::Bounded;
            fresh.logs = 1;
            let mut rep = Shape::new(1, End::Replay { save: true });
            rep.slot = 1;
            rep.route = Route::Full;
            rep.logs = 1;
            let mixed = Batch(vec![fresh, rep]);
            part.plan().audit(&part.steps(&mixed)).unwrap_or_else(|e| panic!("{label} mixed fresh+replay: audit failed: {e}"));
        }
    }

    // 2. 17 to 64 rows alternating narrow and wide heads + sift in ONE memory on 1 card (both 12-bit and FP16),
    //    at room = 262,144 / 393,216 / 456,304 / 524,288 where `scored = (slots/16)*rows <= 1,572,864` flips!
    for force_fp16 in [false, true] {
        if force_fp16 {
            // SAFETY: guarded by TWELVE_ENV_LOCK across tests in this module.
            unsafe { std::env::set_var("HONEYPOT_QWEN_TWELVE", "0"); }
        }
        let head = synth_head(0, 1, Some(INCOAI), None);
        let fam = Qwen4::read(&[&head]).unwrap();
        for target_tokens in [262_144u32, 393_216, 456_304, 524_288] {
            let fit = fam
                .fit(
                    64 << 30,
                    &Wishes {
                        chats: Some(8),
                        pass: Some(Rows(4096)),
                        longest: Some(Pos(target_tokens)),
                        drafts: Some(Rows(7)),
                        ..Default::default()
                    },
                )
                .unwrap();
            let part = &fit.parts[0];
            assert_eq!(part.memory.twelve.is_none(), force_fp16);
            let mut saw_wide_heads = false;
            let mut saw_narrow_heads = false;
            let mut saw_wide_sift = false;
            let mut saw_narrow_sift = false;
            // Run narrow and wide row counts by turns in one Memory: 8 -> 17 -> 16 -> 32 -> 33 -> 48 -> 64 -> 17 -> 8!
            for &rows in &[8usize, 17, 16, 24, 32, 33, 48, 64, 17, 8] {
                let batch = Batch(
                    (0..rows.div_ceil(8))
                        .map(|s| {
                            let mut sh = Shape::new((rows - s * 8).min(8), End::Verify);
                            sh.slot = s;
                            sh
                        })
                        .collect(),
                );
                let steps = part.steps(&batch);
                part.plan()
                    .audit(&steps)
                    .unwrap_or_else(|e| panic!("fp16={force_fp16} tokens={target_tokens} rows={rows}: audit failed: {e}"));
                let has_wh = steps.iter().any(|st| matches!(st, Step::Run(Launch::AttentionQwenHeadsWideOne(_) | Launch::AttentionQwenHeadsWideTwelveOne(_))));
                let has_nh = steps.iter().any(|st| matches!(st, Step::Run(Launch::AttentionQwenHeadsOne(_) | Launch::AttentionQwenHeadsTwelveOne(_))));
                let has_ws = steps.iter().any(|st| matches!(st, Step::Run(Launch::HeadQwenSiftWideOne(_))));
                let has_ns = steps.iter().any(|st| matches!(st, Step::Run(Launch::HeadQwenSiftOne(_))));
                saw_wide_heads |= has_wh;
                saw_narrow_heads |= has_nh;
                saw_wide_sift |= has_ws;
                saw_narrow_sift |= has_ns;
                let expect_wide_heads = rows >= 17 && (u64::from(part.memory.slots as u32 / 16) * rows as u64 <= (1u64 << 20));
                assert_eq!(has_wh, expect_wide_heads, "fp16={force_fp16} slots={} rows={rows}: wide_heads mismatch", part.memory.slots);
                assert_eq!(has_ws, rows >= 17, "fp16={force_fp16} slots={} rows={rows}: wide_sift mismatch", part.memory.slots);
            }
            assert!(saw_wide_heads && saw_narrow_heads && saw_wide_sift && saw_narrow_sift);
        }
        if force_fp16 {
            // SAFETY: guarded by TWELVE_ENV_LOCK across tests in this module.
            unsafe { std::env::remove_var("HONEYPOT_QWEN_TWELVE"); }
        }
    }
}

#[test]
fn round2_repeat_from_forked_slot_and_replay_hangups() {
    // Test BOTH:
    //   A. A repeat whose kept place was written by another chat's fork (for prompt lengths 64, 67, 68, 1000;
    //      most2 = 1 and 4; with and without drafter; on 1 card and 4 cards), including fork-of-a-fork!
    //   B. Hang-ups around Replay:
    //      B1. Hang-up right after Replay desk.done (before the chat's first Order::Write).
    //      B2. Hang-up right after Fork-Replay desk.done (before the chat's first Order::Write).
    //      B3. Hang-up IN FLIGHT during Replay (before desk.done), both Slot and Fork.
    //      B4. Hang-up IN FLIGHT during the chat's first Order::Write after Replay.
    for cards in [1usize, 4] {
        for drafter in [None, Some(INCOAI), Some(PREXON)] {
            let heads: Vec<_> = (0..cards).map(|r| synth_head(r, cards, drafter, None)).collect();
            let refs: Vec<_> = heads.iter().collect();
            let fam = Qwen4::read(&refs).unwrap();
            let mut fit = fam
                .fit(
                    32 << 30,
                    &Wishes {
                        chats: Some(3),
                        pass: Some(Rows(1024)),
                        longest: Some(Pos(4096)),
                        drafts: Some(Rows(if drafter.is_some() { 4 } else { 0 })),
                        ..Default::default()
                    },
                )
                .unwrap();
            fit.parts[0].lexicon = Some(Arc::new(Lexicon::zero(16)));
            let part = &mut fit.parts[0];
            let mut buf = vec![0u8; part.plan().letter as usize];
            let run_order = |part: &mut crate::Share, buf: &mut [u8], order: &Order| -> Batch {
                let mut letter = Letter::new(buf);
                let b = part.letter(order, &mut letter);
                let steps = part.steps(&b);
                part.plan().audit(&steps).unwrap();
                b
            };

            // --- A: Repeat whose kept place was written by another chat's fork ---
            for &len in &[64usize, 67, 68, 1000] {
                for &most2 in &[1u32, 4] {
                    part.slots = (0..3).map(|_| Default::default()).collect();
                    let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
                    let p: Arc<[Word]> = (0..len).map(|i| Word(1000 + i as u32)).collect();
                    let mk = |prompt: Arc<[Word]>, most: u32, draw: Draw| Ask {
                        question: Question { prompt, most: Rows(most), ends: Arc::from([]), draw, more: None },
                        alone: false,
                        every_row: false,
                    };

                    // 1. Chat 1 reads P in slot 0 and starts writing (most=8).
                    let c1 = desk.arrive(mk(p.clone(), 8, Draw::Greedy), Time(0)).unwrap();
                    let o1 = desk.next(Time(0)).unwrap();
                    let b1 = run_order(part, &mut buf, &o1);
                    assert!(matches!(b1.0[0].end, End::Prompt { last: true, save: true }));
                    desk.done(o1.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);

                    // 2. Chat 2 arrives with identical P while Chat 1 is writing -> forks Chat 1 into slot 1!
                    let c2 = desk.arrive(mk(p.clone(), most2, Draw::new(0.8, 0.9, 32, 0.0, 1).unwrap()), Time(1)).unwrap();
                    let mut c2_slot = None;
                    for tick in 2..10 {
                        let o = desk.next(Time(tick)).unwrap();
                        let b = run_order(part, &mut buf, &o);
                        if let Order::Read { chunks, .. } = &o {
                            for (ch, sh) in chunks.iter().zip(&b.0) {
                                if let Chunk::Read(pr) = ch && pr.chat == c2 {
                                    assert_eq!(pr.start, Some(desk::Start::Fork { from: units::SlotNo(0), at: Pos(len as u32 - 1) }));
                                    assert_eq!(sh.end, End::Replay { save: true });
                                    c2_slot = Some(pr.slot);
                                }
                            }
                        }
                        let said = o.answers().iter().map(|_| Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }).collect();
                        desk.done(o.piece(), said);
                        desk.tidy();
                        if c2_slot.is_some() {
                            break;
                        }
                    }
                    let c2_slot = c2_slot.expect("Chat 2 must fork-replay Chat 1");
                    assert_ne!(c2_slot.0, 0);

                    // 3. Make sure Chat 3 MUST pick up Chat 2's forked slot (c2_slot), never slot 0:
                    //    - If most2 == 1, Chat 2 already finished and released c2_slot as Kept; leave Chat 1 STILL
                    //      writing in slot 0 (or overwrite slot 0 if Chat 1 left first), so slot 0 is busy and
                    //      Chat 3 picks up free Kept c2_slot!
                    //    - If most2 > 1, end Chat 1 FIRST (older since), then Chat 2 (newer since), then overwrite
                    //      free slot 2 and older Kept slot 0 with unrelated Q prompts so ONLY c2_slot holds P!
                    if most2 > 1 {
                        assert!(desk.leave(c1));
                        desk.tidy();
                        assert!(desk.leave(c2));
                        desk.tidy();
                        let mut overwrote_slot0 = false;
                        for qi in 0..2u32 {
                            let q_prompt: Arc<[Word]> = (0..80).map(|i| Word(50_000 + qi * 500 + i)).collect();
                            let cq = desk.arrive(mk(q_prompt, 1, Draw::Greedy), Time(20 + u64::from(qi))).unwrap();
                            let oq = desk.next(Time(20 + u64::from(qi))).unwrap();
                            let _ = run_order(part, &mut buf, &oq);
                            if let Order::Read { chunks, .. } = &oq {
                                let Chunk::Read(pq) = &chunks[0] else { unreachable!() };
                                assert_eq!(pq.chat, cq);
                                if pq.slot.0 == 0 {
                                    overwrote_slot0 = true;
                                }
                            }
                            desk.done(oq.piece(), vec![Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() }]);
                            desk.tidy();
                        }
                        assert!(overwrote_slot0, "unrelated Q prompts must overwrite slot 0 before Chat 3 arrives");
                    }

                    // 4. Now Chat 3 arrives with P -> MUST pick up Chat 2's slot (c2_slot) via Replay!
                    let c3 = desk.arrive(mk(p.clone(), 10, Draw::new(1.0, 1.0, 0, 0.0, 2).unwrap()), Time(30)).unwrap();
                    let mut o3 = desk.next(Time(30)).unwrap();
                    while matches!(o3, Order::Write { .. }) {
                        let _ = run_order(part, &mut buf, &o3);
                        let said = o3.answers().iter().map(|_| Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }).collect();
                        desk.done(o3.piece(), said);
                        o3 = desk.next(Time(31)).unwrap();
                    }
                    let b3 = run_order(part, &mut buf, &o3);
                    let Order::Read { chunks, .. } = &o3 else { panic!("expected replay read for Chat 3") };
                    let Chunk::Read(p3) = &chunks[0] else { unreachable!() };
                    assert_eq!(p3.chat, c3);
                    assert_eq!(p3.slot, c2_slot, "Chat 3 must pick up Chat 2's forked slot");
                    assert_eq!(p3.start, Some(desk::Start::Slot { at: Pos(len as u32 - 1), from_copy: true }));
                    assert_eq!(b3.0[0].end, End::Replay { save: false });
                    desk.done(o3.piece(), vec![Said { words: vec![Word(44)], logs: None, drafts: Drafts::default() }]);
                    // Run one write round for Chat 3 to confirm slot 1's state transitions cleanly into Verify!
                    let o3w = desk.next(Time(31)).unwrap();
                    assert!(matches!(o3w, Order::Write { .. }));
                    let _ = run_order(part, &mut buf, &o3w);
                    let said3w = o3w.answers().iter().map(|_| Said { words: vec![Word(45)], logs: None, drafts: Drafts::default() }).collect();
                    desk.done(o3w.piece(), said3w);
                    // For most2 == 1, now free and overwrite slot 0 so ONLY Chat 3 in c2_slot holds P!
                    if most2 == 1 {
                        assert!(desk.leave(c1));
                        desk.tidy();
                        for qi in 0..2u32 {
                            let q_prompt: Arc<[Word]> = (0..80).map(|i| Word(60_000 + qi * 500 + i)).collect();
                            let _ = desk.arrive(mk(q_prompt, 1, Draw::Greedy), Time(31 + u64::from(qi))).unwrap();
                            let mut oq = desk.next(Time(31 + u64::from(qi))).unwrap();
                            while matches!(oq, Order::Write { .. }) {
                                let _ = run_order(part, &mut buf, &oq);
                                let said = oq.answers().iter().map(|_| Said { words: vec![Word(45)], logs: None, drafts: Drafts::default() }).collect();
                                desk.done(oq.piece(), said);
                                oq = desk.next(Time(31 + u64::from(qi))).unwrap();
                            }
                            let _ = run_order(part, &mut buf, &oq);
                            desk.done(oq.piece(), vec![Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() }]);
                            desk.tidy();
                        }
                    }
                    // Also test fork-of-a-fork: Chat 4 arrives with P + [X] while Chat 3 is writing in c2_slot!
                    let mut px = p.to_vec();
                    px.push(Word(7777));
                    let c4 = desk.arrive(mk(Arc::from(px.as_slice()), 2, Draw::Greedy), Time(35)).unwrap();
                    let mut c4_forked = false;
                    for tick in 36..44 {
                        let Some(o) = desk.next(Time(tick)) else { break };
                        let _ = run_order(part, &mut buf, &o);
                        if let Order::Read { chunks, .. } = &o {
                            for ch in chunks {
                                if let Chunk::Read(pr) = ch && pr.chat == c4 {
                                    assert_eq!(pr.start, Some(desk::Start::Fork { from: c2_slot, at: Pos(len as u32) }));
                                    c4_forked = true;
                                }
                            }
                        }
                        let said = o.answers().iter().map(|_| Said { words: vec![Word(46)], logs: None, drafts: Drafts::default() }).collect();
                        desk.done(o.piece(), said);
                        desk.tidy();
                        if c4_forked {
                            break;
                        }
                    }
                    assert!(c4_forked, "{cards}c len={len} most2={most2}: Chat 4 failed to fork Chat 3's replayed slot");
                }
            }

            // --- B: Hang-ups between Replay and its letter / in-flight Replay / first Write after Replay ---
            for subcase in 0..4 {
                part.slots = (0..3).map(|_| Default::default()).collect();
                let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
                let p: Arc<[Word]> = (0..68).map(|i| Word(2000 + i)).collect();
                let mk = |prompt: Arc<[Word]>, most: u32| Ask {
                    question: Question { prompt, most: Rows(most), ends: Arc::from([]), draw: Draw::Greedy, more: None },
                    alone: false,
                    every_row: false,
                };
                // Seed slot 0 with P.
                let c1 = desk.arrive(mk(p.clone(), if subcase == 1 { 8 } else { 1 }), Time(0)).unwrap();
                let o1 = desk.next(Time(0)).unwrap();
                let _ = run_order(part, &mut buf, &o1);
                desk.done(o1.piece(), vec![Said { words: vec![Word(50)], logs: None, drafts: Drafts::default() }]);
                desk.tidy();

                // Chat 2 replays P (Slot if subcase != 1, Fork if subcase == 1).
                let c2 = desk.arrive(mk(p.clone(), 4), Time(1)).unwrap();
                let mut o2 = desk.next(Time(1)).unwrap();
                while matches!(o2, Order::Write { .. }) {
                    let _ = run_order(part, &mut buf, &o2);
                    let said = o2.answers().iter().map(|_| Said { words: vec![Word(51)], logs: None, drafts: Drafts::default() }).collect();
                    desk.done(o2.piece(), said);
                    o2 = desk.next(Time(2)).unwrap();
                }
                let b2 = run_order(part, &mut buf, &o2);
                assert!(matches!(b2.0[0].end, End::Replay { .. }));

                match subcase {
                    0 | 1 => {
                        // B1/B2: Complete Replay desk.done, then hang up BEFORE Chat 2's first Order::Write!
                        desk.done(o2.piece(), vec![Said { words: vec![Word(52)], logs: None, drafts: Drafts::default() }]);
                        assert!(desk.leave(c2));
                        if subcase == 1 {
                            assert!(desk.leave(c1));
                        }
                        desk.tidy();
                    }
                    2 => {
                        // B3: Hang up IN FLIGHT during Replay (before desk.done)!
                        assert!(desk.leave(c2));
                        desk.done(o2.piece(), vec![Said { words: vec![Word(52)], logs: None, drafts: Drafts::default() }]);
                        desk.tidy();
                    }
                    _ => {
                        // B4: Complete Replay, start first Order::Write (letter), hang up IN FLIGHT before desk.done!
                        desk.done(o2.piece(), vec![Said { words: vec![Word(52)], logs: None, drafts: Drafts::default() }]);
                        let o2w = desk.next(Time(3)).unwrap();
                        assert!(matches!(o2w, Order::Write { .. }));
                        let _ = run_order(part, &mut buf, &o2w);
                        assert!(desk.leave(c2));
                        desk.done(o2w.piece(), vec![Said { words: vec![Word(53)], logs: None, drafts: Drafts::default() }]);
                        desk.tidy();
                    }
                }

                // Now Chat 3 arrives with P and Chat 4 with P + [52, 999]: both must run cleanly to completion!
                let mut p_ext = p.to_vec();
                p_ext.extend([Word(52), Word(999)]);
                for prompt in [p.clone(), Arc::from(p_ext.as_slice())] {
                    let _ = desk.arrive(mk(prompt, 3), Time(10)).unwrap();
                    while let Some(o) = desk.next(Time(11)) {
                        let _ = run_order(part, &mut buf, &o);
                        let said = o.answers().iter().map(|_| Said { words: vec![Word(54)], logs: None, drafts: Drafts::default() }).collect();
                        desk.done(o.piece(), said);
                        desk.tidy();
                    }
                }
            }
        }
    }
}

#[test]
fn round2_writer_time_share_beside_two_readers() {
    // Check writer_share_after with 1, 2, 3 writers beside 2 readers (short reads <1s, long reads >1s,
    // and writers leaving mid-credit), on both 1 card and 4 cards.
    for cards in [1usize, 4] {
        let heads: Vec<_> = (0..cards).map(|r| synth_head(r, cards, Some(INCOAI), None)).collect();
        let refs: Vec<_> = heads.iter().collect();
        let fam = Qwen4::read(&refs).unwrap();
        let fit = fam
            .fit(
                32 << 30,
                &Wishes {
                    chats: Some(8),
                    pass: Some(Rows(4096)),
                    longest: Some(Pos(65_536)),
                    drafts: Some(Rows(7)),
                    ..Default::default()
                },
            )
            .unwrap();
        let max_wait = fit.batching.max_wait.0;

        for n_writers in [1usize, 2, 3] {
            for long_readers in [false, true] {
                let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
                let mk = |base: u32, len: usize, most: u32| Ask {
                    question: Question {
                        prompt: (0..len).map(|i| Word(base + i as u32)).collect(),
                        most: Rows(most),
                        ends: Arc::from([]),
                        draw: Draw::Greedy,
                        more: None,
                    },
                    alone: false,
                    every_row: false,
                };
                // Admit n_writers short prompts so all become active writers first.
                let mut writer_ids = Vec::new();
                for w in 0..n_writers {
                    writer_ids.push(desk.arrive(mk(1000 + w as u32 * 100, 32, 60), Time(0)).unwrap());
                }
                let mut now = 0u64;
                let mut last_write = BTreeMap::<ChatNo, u64>::new();
                let mut ready_writers = 0usize;
                while ready_writers < n_writers {
                    let o = desk.next(Time(now)).unwrap();
                    let said: Vec<Said> = o
                        .answers()
                        .iter()
                        .map(|&c| {
                            last_write.insert(c, now);
                            if writer_ids.contains(&c) {
                                ready_writers += 1;
                            }
                            Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }
                        })
                        .collect();
                    desk.done(o.piece(), said);
                }

                // Now arrive TWO readers!
                // Short (<1s left): 4K on 1c, 16K on 4c. Long (>1s left): 16K on 1c, 45K on 4c.
                let r_len = match (cards, long_readers) {
                    (1, false) => 4_000,
                    (1, true) => 16_000,
                    (4, false) => 16_000,
                    _ => 45_000,
                };
                let r1 = desk.arrive(mk(10_000, r_len, 2), Time(now)).unwrap();
                let r2 = desk.arrive(mk(80_000, r_len, 2), Time(now)).unwrap();

                let mut r1_done = false;
                let mut r2_done = false;
                let mut max_consec_writes = 0usize;
                let mut consec_writes = 0usize;
                let mut read_time_us = 0u64;
                let mut write_time_us = 0u64;
                let mut max_gap = 0u64;
                let mut steps = 0usize;

                while (!r1_done || !r2_done) && steps < 4000 {
                    steps += 1;
                    let Some(o) = desk.next(Time(now)) else { break };
                    let piece = o.piece();
                    match &o {
                        Order::Read { chunks, .. } => {
                            consec_writes = 0;
                            let total: u32 = chunks.iter().map(|c| match c { Chunk::Read(p) => p.rows.0, _ => 0 }).sum();
                            let cost = fit.batching.read.iter().find(|p| p.rows.0 >= total).unwrap_or(fit.batching.read.last().unwrap()).cost.0;
                            now += cost;
                            read_time_us += cost;
                            let said = o.answers().iter().map(|&c| {
                                last_write.insert(c, now);
                                Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }
                            }).collect();
                            for got in desk.done(piece, said) {
                                if got.chat == r1 { r1_done = true; }
                                if got.chat == r2 { r2_done = true; }
                            }
                        }
                        Order::Write { rounds, .. } => {
                            consec_writes += 1;
                            max_consec_writes = max_consec_writes.max(consec_writes);
                            let total: u32 = rounds.iter().map(|r| r.rows.0).sum();
                            let cost = fit.batching.round_time(rounds.len(), Rows(total)).0;
                            now += cost;
                            write_time_us += cost;
                            let said = rounds
                                .iter()
                                .map(|r| {
                                    if let Some(&prev) = last_write.get(&r.chat) {
                                        let gap = now - prev;
                                        max_gap = max_gap.max(gap);
                                        assert!(
                                            gap <= max_wait,
                                            "{cards}c {n_writers}w long={long_readers}: writer {:?} gap {gap} us > max_wait {max_wait} us",
                                            r.chat
                                        );
                                    }
                                    last_write.insert(r.chat, now);
                                    Said { words: vec![Word(44)], logs: None, drafts: Drafts::default() }
                                })
                                .collect();
                            for got in desk.done(piece, said) {
                                if got.finish.is_some() {
                                    last_write.remove(&got.chat);
                                }
                            }
                        }
                        _ => panic!("unexpected order"),
                    }
                    desk.tidy();
                }
                assert!(r1_done && r2_done, "{cards}c {n_writers}w long={long_readers}: readers starved!");
                if !long_readers {
                    assert_eq!(max_consec_writes, 1, "{cards}c {n_writers}w short readers must stay 1:1");
                } else {
                    assert!(max_consec_writes >= 2, "{cards}c {n_writers}w long readers must give writers extra share (got {max_consec_writes})");
                }
                eprintln!(
                    "writer-share {cards}c {n_writers}w+2r long={long_readers}: max_consec={max_consec_writes}, read={}ms, write={}ms, max_gap={}us/{}us",
                    read_time_us / 1000,
                    write_time_us / 1000,
                    max_gap,
                    max_wait
                );
            }
        }

        // Mid-credit writer hang-up: all writers leave right after a long read grants writer_credit -> readers must resume immediately!
        let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
        let mk = |base: u32, len: usize, most: u32| Ask {
            question: Question {
                prompt: (0..len).map(|i| Word(base + i as u32)).collect(),
                most: Rows(most),
                ends: Arc::from([]),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        let w1 = desk.arrive(mk(1000, 32, 60), Time(0)).unwrap();
        let o0 = desk.next(Time(0)).unwrap();
        desk.done(o0.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }]);
        let r_len = if cards == 1 { 16_000 } else { 45_000 };
        let r1 = desk.arrive(mk(10_000, r_len, 1), Time(1)).unwrap();
        let r2 = desk.arrive(mk(80_000, r_len, 1), Time(1)).unwrap();
        // Run until the first long read pass (grants writer_credit), then 1 write, then kill w1 mid-credit!
        let mut saw_read = false;
        let mut killed = false;
        let mut finished = 0usize;
        for tick in 2..2000 {
            let Some(o) = desk.next(Time(tick)) else { break };
            let piece = o.piece();
            let is_read = matches!(o, Order::Read { .. });
            let said = o.answers().iter().map(|_| Said { words: vec![Word(43)], logs: None, drafts: Drafts::default() }).collect();
            for got in desk.done(piece, said) {
                if got.finish.is_some() && (got.chat == r1 || got.chat == r2) {
                    finished += 1;
                }
            }
            if is_read && !saw_read {
                saw_read = true;
            } else if saw_read && !killed {
                assert!(desk.leave(w1));
                killed = true;
            }
            desk.tidy();
        }
        assert!(killed && finished == 2, "{cards}c mid-credit writer hang-up: both readers must finish");
    }
}

/// Fault: a waypoint saved when the drafter rested during the prior 2,048 rows copies stale/other-chat
/// entries from `draft.sheets[slot].ring` into `draft.waypoint_ring(bank)`.
#[test]
fn waypoint_save_must_not_copy_stale_drafter_ring() {
    let head = synth_head(0, 1, Some(PREXON), None);
    let fam = Qwen4::read(&[&head]).unwrap();
    let mut fit = fam
        .fit(
            32 << 30,
            &Wishes { chats: Some(4), pass: Some(Rows(4096)), longest: Some(Pos(16_384)), drafts: Some(Rows(4)), ..Default::default() },
        )
        .unwrap();
    let part = &mut fit.parts[0];
    part.lexicon = Some(Arc::new(Lexicon::zero(16)));
    let mut buf = vec![0u8; part.plan().letter as usize];
    let mut desk = Desk::new(Policy(fit.batching), fit.settings);
    let ask = |words: Vec<Word>, most: u32| Ask {
        question: Question { prompt: words.into(), most: Rows(most), ends: Arc::from([]), draw: Draw::Greedy, more: None },
        alone: false,
        every_row: false,
    };

    // Track Slot 0..4 and Waypoint Bank 0..2 drafter rings directly from emitted steps.
    let m_draft = part.memory.draft.as_ref().expect("drafter present");
    let slots = 4usize;
    let wp_banks = usize::from(part.memory.waypoints);
    let mut rings: Vec<BTreeMap<u32, Word>> = vec![BTreeMap::new(); slots + wp_banks];
    let ring_spots: Vec<Spot> = (0..slots).map(|s| m_draft.sheets[s].ring).collect();
    let wp_spots: Vec<Spot> = (0..wp_banks).map(|b| m_draft.waypoint_ring(b)).collect();
    let first_spots: Vec<Spot> = (0..slots).map(|s| m_draft.sheets[s].first).collect();

    let run_order = |desk: &mut Desk<Policy>, part: &mut crate::Share, buf: &mut [u8], rings: &mut [BTreeMap<u32, Word>], order: &Order| {
        let mut letter = Letter::new(buf);
        let batch = part.letter(order, &mut letter);
        let copies = letter.copies().to_vec();
        let steps = part.steps(&batch);
        part.plan().audit(&steps).unwrap();
        let snap = rings.to_vec();
        for (to, from) in copies {
            for b in 0..wp_banks {
                for s in 0..slots {
                    if to == ring_spots[s] && from == wp_spots[b] {
                        rings[s] = snap[slots + b].clone();
                    }
                }
            }
        }
        let Order::Read { chunks, .. } = order else { panic!("expected read") };
        for step in &steps {
            match step {
                Step::Run(Launch::DraftDenseKeep(d)) => {
                    if let Some(s) = first_spots.iter().position(|&f| f == d.first) {
                        let Chunk::Read(p) = chunks.iter().find(|c| matches!(c, Chunk::Read(p) if usize::from(p.slot.0) == s)).unwrap() else { unreachable!() };
                        let from = p.from.0 as usize;
                        let n = p.rows.0 as usize;
                        let skip = n.saturating_sub(WINDOW as usize);
                        for (k, &w) in p.words[from + skip..from + n].iter().enumerate() {
                            rings[s].insert(((from + skip + k) as u32) % (WINDOW + 8), w);
                        }
                    }
                }
                Step::Run(Launch::DraftDenseKeepFour(d)) => {
                    if let Some(s) = first_spots.iter().position(|&f| f == d.first) {
                        let Chunk::Read(p) = chunks.iter().find(|c| matches!(c, Chunk::Read(p) if usize::from(p.slot.0) == s)).unwrap() else { unreachable!() };
                        let from = p.from.0 as usize;
                        let n = p.rows.0 as usize;
                        let skip = n.saturating_sub(WINDOW as usize);
                        for (k, &w) in p.words[from + skip..from + n].iter().enumerate() {
                            rings[s].insert(((from + skip + k) as u32) % (WINDOW + 8), w);
                        }
                    }
                }
                Step::Copy { to, from } => {
                    for b in 0..wp_banks {
                        for s in 0..slots {
                            if *to == wp_spots[b] && *from == ring_spots[s] {
                                rings[slots + b] = rings[s].clone();
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        for c in chunks {
            let Chunk::Read(p) = c else { unreachable!() };
            if let Some(desk::Save::Waypoint(bank)) = p.save {
                let to = p.from.0 + p.rows.0;
                for pos in to.saturating_sub(WINDOW)..to {
                    assert_eq!(
                        rings[slots + usize::from(bank)].get(&(pos % (WINDOW + 8))).copied(),
                        Some(p.words[pos as usize]),
                        "waypoint bank {bank} holds stale/missing drafter ring entry at pos={pos} (from={:?}, to={to})",
                        p.from
                    );
                }
            }
        }
        let n = order.answers().len();
        desk.done(order.piece(), vec![Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() }; n]);
        desk.tidy();
    };

    // 1. Poison Slot 0's drafter ring with Chat 0 (4,096 words), then finish it.
    let p0: Vec<Word> = (0..4096).map(|i| Word(50_000 + i)).collect();
    desk.arrive(ask(p0, 1), Time(0)).unwrap();
    while let Some(o) = desk.next(Time(0)) {
        run_order(&mut desk, part, &mut buf, &mut rings, &o);
    }

    // 2. Chat 1 (12,000 words) reads Pass 1 (0..4096) alone -> Drafter::Rests leaves Chat 0's ring in Slot 0.
    let p1: Vec<Word> = (0..12_000).map(|i| Word(10_000 + i)).collect();
    desk.arrive(ask(p1.clone(), 1), Time(1)).unwrap();
    let o1 = desk.next(Time(1)).unwrap();
    run_order(&mut desk, part, &mut buf, &mut rings, &o1);

    // 3. Chat 2 arrives late sharing 0..4600 (div=4592, only 496 rows past 4096 -> < WINDOW=2048!).
    //    Pass 2 must NOT save a half-stale waypoint bank at 4592!
    let mut p2 = p1[..4600].to_vec();
    p2.extend((0..100).map(|i| Word(80_000 + i)));
    desk.arrive(ask(p2, 1), Time(2)).unwrap();
    while let Some(o) = desk.next(Time(2)) {
        run_order(&mut desk, part, &mut buf, &mut rings, &o);
    }
}

/// Fault: after a last-word-diff sibling splits a partial final page in `books.tree`, `hit.common` is `len - 1`
/// (omitting the last prompt token from the forked KV page), yet `batching.rs` still admitted
/// `Start::Slot { at: len - 1, from_copy: true }` and `Share::is_replay` skipped all layers without writing
/// the last prompt token into KV!
#[test]
fn replay_must_not_leave_last_prompt_token_missing_from_kv() {
    let head = synth_head(0, 1, None, None);
    let fam = Qwen4::read(&[&head]).unwrap();
    let mut fit = fam
        .fit(
            32 << 30,
            &Wishes { chats: Some(4), pass: Some(Rows(64)), longest: Some(Pos(512)), drafts: Some(Rows(0)), ..Default::default() },
        )
        .unwrap();
    let part = &mut fit.parts[0];
    part.lexicon = Some(Arc::new(Lexicon::zero(16)));
    let mut buf = vec![0u8; part.plan().letter as usize];
    let mut desk = Desk::new(Policy(fit.batching), fit.settings);
    let ask = |words: Vec<Word>, most: u32| Ask {
        question: Question { prompt: words.into(), most: Rows(most), ends: Arc::from([]), draw: Draw::Greedy, more: None },
        alone: false,
        every_row: false,
    };

    // Track physical KV pages directly from letter copies, tables, and places.
    let m = &part.memory;
    let pool_k0 = m.pool.keys[0];
    let page_bytes = pool_k0.bytes / u64::from(m.pool.pages);
    let row_bytes = page_bytes / 16;
    let mut phys_pages: BTreeMap<u32, [Option<Word>; 16]> = BTreeMap::new();
    let mut slot_tables: Vec<Vec<Option<u32>>> = vec![vec![None; 64]; 4];

    let mut drain = |desk: &mut Desk<Policy>, part: &mut crate::Share, buf: &mut [u8], expect_prompt: &[Word]| {
        while let Some(order) = desk.next(Time(0)) {
            let mut letter = Letter::new(buf);
            let batch = part.letter(&order, &mut letter);
            let parts_l = letter.parts().to_vec();
            let copies_l = letter.copies().to_vec();
            drop(letter);
            let steps = part.steps(&batch);
            part.plan().audit(&steps).unwrap();
            let m = &part.memory;
            for &(to, from) in &copies_l {
                if to.at >= pool_k0.at && to.end() <= pool_k0.end() && from.at >= pool_k0.at && from.end() <= pool_k0.end() {
                    let dst_page = ((to.at - pool_k0.at) / page_bytes) as u32;
                    let src_page = ((from.at - pool_k0.at) / page_bytes) as u32;
                    let rows_copied = (to.bytes / row_bytes) as usize;
                    let src_vals = phys_pages.get(&src_page).copied().unwrap_or([None; 16]);
                    let dst_vals = phys_pages.entry(dst_page).or_insert([None; 16]);
                    dst_vals[..rows_copied].copy_from_slice(&src_vals[..rows_copied]);
                }
            }
            for (s_idx, sheet) in m.sheets.iter().enumerate() {
                let tbl = sheet.table;
                for &(sp, off) in &parts_l {
                    if sp.on != tbl.on || sp.end() <= tbl.at || sp.at >= tbl.end() {
                        continue;
                    }
                    let lo = sp.at.max(tbl.at);
                    let hi = sp.end().min(tbl.end());
                    let first_page = ((lo - tbl.at) / 4) as usize;
                    let count = ((hi - lo) / 4) as usize;
                    let base = off + (lo - sp.at) as usize;
                    for j in 0..count {
                        let pno = i32::from_le_bytes(buf[base + j * 4..base + j * 4 + 4].try_into().unwrap());
                        slot_tables[s_idx][first_page + j] = Some(pno as u32);
                    }
                }
            }
            let read_spot = |target: Spot, buf: &[u8]| -> Vec<u8> {
                let mut out = vec![0u8; target.bytes as usize];
                for &(sp, off) in &parts_l {
                    if sp.on != target.on || sp.end() <= target.at || sp.at >= target.end() {
                        continue;
                    }
                    let lo = sp.at.max(target.at);
                    let hi = sp.end().min(target.end());
                    let len = (hi - lo) as usize;
                    out[(lo - target.at) as usize..(lo - target.at) as usize + len]
                        .copy_from_slice(&buf[off + (lo - sp.at) as usize..off + (lo - sp.at) as usize + len]);
                }
                out
            };
            match &order {
                Order::Read { chunks, .. } => {
                    for (c, sh) in chunks.iter().zip(&batch.0) {
                        let Chunk::Read(p) = c else { unreachable!() };
                        let s = usize::from(p.slot.0);
                        if !matches!(sh.end, End::Replay { .. }) {
                            let bytes = read_spot(m.sheets[s].places.part(0, u64::from(p.rows.0) * 4), buf);
                            for i in 0..p.rows.0 as usize {
                                let pos = p.from.0 as usize + i;
                                let place = i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                                if pos >= p.pages.common.read_only.0 as usize {
                                    phys_pages.entry((place / 16) as u32).or_insert([None; 16])[(place % 16) as usize] = Some(p.words[pos]);
                                }
                            }
                        }
                    }
                }
                Order::Write { rounds, .. } => {
                    for r in rounds {
                        let s = usize::from(r.slot.0);
                        for (pos, &want) in expect_prompt.iter().enumerate() {
                            let pno = slot_tables[s][pos / 16].expect("missing KV page");
                            let got = phys_pages.get(&pno).and_then(|arr| arr[pos % 16]);
                            assert_eq!(got, Some(want), "KV cache missing/wrong at pos={pos} during write on slot {s}");
                        }
                    }
                }
                _ => panic!("unexpected order"),
            }
            let n = order.answers().len();
            desk.done(order.piece(), vec![Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() }; n]);
            desk.tidy();
        }
    };

    // 1. Chat 1: 70-word prompt P_B differing at word 69 -> books.tree caches partial page [64..69, 9999].
    let p_a: Vec<Word> = (0..70).map(|i| Word(1000 + i)).collect();
    let mut p_b = p_a.clone();
    p_b[69] = Word(9999);
    desk.arrive(ask(p_b.clone(), 1), Time(0)).unwrap();
    drain(&mut desk, part, &mut buf, &p_b);

    // 2. Chat 2: 70-word prompt P_A (most=2) finishes its prompt (Slot keeps saved snapshot at 70),
    //    issues its first Order::Write, and hangs up mid-flight so its partial page [64..70] is NOT
    //    published to books.tree (only [0..69] from P_B is in books.tree!).
    let c2 = desk.arrive(ask(p_a.clone(), 2), Time(1)).unwrap();
    while let Some(order) = desk.next(Time(1)) {
        let mut letter = Letter::new(&mut buf);
        let batch = part.letter(&order, &mut letter);
        drop(letter);
        part.plan().audit(&part.steps(&batch)).unwrap();
        let is_write = matches!(order, Order::Write { .. });
        let n = order.answers().len();
        if is_write {
            assert!(desk.leave(c2));
        }
        desk.done(order.piece(), vec![Said { words: vec![Word(99)], logs: None, drafts: Drafts::default() }; n]);
        desk.tidy();
    }

    // 3. Chat 3: exact repeat of P_A (most=2) -> hit.common is 69 (omitting pos 69!).
    //    Must NOT run layer-free End::Replay leaving pos 69 uninitialized in KV!
    desk.arrive(ask(p_a.clone(), 2), Time(2)).unwrap();
    drain(&mut desk, part, &mut buf, &p_a);
}

/// Widened randomized hardware model for shared waypoints:
/// covers long prompts (> WINDOW=2048), chains of 3+ chats, random common prefix lengths,
/// page borders / <PAGE / ==pass / ==longest-1, `--chats 1`, 1/2/4 cards (checking every card),
/// greedy + drawn + `logs` + `every_row`, mid-flight hang-ups, and an independent physical KV page model.
fn run_widened_waypoint_model(
    cards: usize,
    slots: u8,
    pass: u32,
    longest: u32,
    drafter: Option<DraftShape>,
    runs: u64,
    with_logs_and_every_row: bool,
) {
    let heads: Vec<_> = (0..cards).map(|r| synth_head(r, cards, drafter, None)).collect();
    let refs: Vec<_> = heads.iter().collect();
    let family = Qwen4::read(&refs).unwrap();
    let mut fit = family
        .fit(
            32 << 30,
            &Wishes {
                chats: Some(slots),
                pass: Some(Rows(pass)),
                longest: Some(Pos(longest)),
                drafts: Some(Rows(if drafter.is_some() { 4 } else { 0 })),
                ..Default::default()
            },
        )
        .unwrap();
    for p in &mut fit.parts {
        p.lexicon = Some(Arc::new(Lexicon::zero(16)));
    }
    let m0 = &fit.parts[0].memory;
    let delta0 = m0
        .layers
        .iter()
        .find_map(|l| match l.mixer {
            crate::memory::Operator::Delta { matrices, .. } => Some(matrices),
            _ => None,
        })
        .unwrap();
    let untaped0 = m0.lexical_tail;
    let pool_k0 = m0.pool.keys[0];
    let page_bytes = pool_k0.bytes / u64::from(m0.pool.pages);
    let row_bytes = page_bytes / 16;
    let mut bufs: Vec<Vec<u8>> = fit.parts.iter().map(|p| vec![0u8; p.plan().letter as usize]).collect();

    let rng_next = |s: &mut u64| -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 16
    };

    let mut total_wp_saves = 0usize;
    let mut total_wp_starts = 0usize;
    let mut audited: Vec<std::collections::HashSet<Batch>> = (0..cards).map(|_| std::collections::HashSet::new()).collect();
    let mut cached_steps: std::collections::HashMap<Batch, Vec<Step>> = std::collections::HashMap::new();

    for seed in 0..runs {
        let mut rng = 0xd1b5_4a32_d192_ed03u64
            ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (cards as u64 * 131)
            ^ (u64::from(slots) * 17)
            ^ (u64::from(pass) * 7);
        let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
        for part in &mut fit.parts {
            part.slots = (0..slots).map(|_| Default::default()).collect();
            part.waypoints = vec![None; usize::from(part.memory.waypoints)];
        }
        let waypoints = fit.parts[0].memory.waypoints;
        let mut hw: Vec<HwSlot> = (0..slots + waypoints).map(|_| HwSlot::new(fit.parts[0].memory.taped)).collect();
        let mut phys_pages: BTreeMap<u32, [Option<Word>; 16]> = BTreeMap::new();
        let mut slot_tables: Vec<Vec<Option<u32>>> = vec![vec![None; (longest as usize).div_ceil(16)]; usize::from(slots)];

        // 3-level chain of long documents + edge-length prompts.
        let doc_a_len = (longest - 1).min(pass.saturating_mul(2).max(2600) + 700);
        let doc_a: Vec<Word> = (0..doc_a_len).map(|i| Word(10_000 + (seed as u32 % 17) * 1000 + i)).collect();
        let cut_ab = (1 + (rng_next(&mut rng) as u32 % (doc_a_len - 2).max(1))) as usize;
        let doc_b_tail = 1 + (rng_next(&mut rng) as u32 % (longest - cut_ab as u32 - 1).clamp(1, 2400));
        let mut doc_b = doc_a[..cut_ab].to_vec();
        doc_b.extend((0..doc_b_tail).map(|i| Word(40_000 + i)));
        let cut_bc = (cut_ab + (rng_next(&mut rng) as usize % doc_b_tail as usize).max(1)).min(doc_b.len() - 1);
        let doc_c_tail = 1 + (rng_next(&mut rng) as u32 % (longest - cut_bc as u32 - 1).clamp(1, 1200));
        let mut doc_c = doc_b[..cut_bc].to_vec();
        doc_c.extend((0..doc_c_tail).map(|i| Word(70_000 + i)));

        type ChatLog = (Vec<Word>, Vec<Word>, bool);
        let mut chats: BTreeMap<ChatNo, ChatLog> = BTreeMap::new();
        let mut finished: Vec<Vec<Word>> = Vec::new();
        let total_arrivals = 5 + (rng_next(&mut rng) % 7) as usize;
        let mut arrived = 0usize;
        let mut now = 0u64;
        let mut ticks = 0usize;

        while arrived < total_arrivals || !chats.is_empty() {
            ticks += 1;
            assert!(ticks < 4000, "seed={seed} {cards}c/{slots}s pass={pass}: possible deadlock/starvation!");

            while arrived < total_arrivals && (chats.is_empty() || rng_next(&mut rng) % 3 == 0) {
                let prompt: Vec<Word> = match arrived {
                    0 => doc_a.clone(),
                    1 => doc_b.clone(),
                    2 => doc_c.clone(),
                    _ => match rng_next(&mut rng) % 9 {
                        0 => {
                            let pref = (rng_next(&mut rng) as usize) % doc_a.len();
                            let tail = 1 + (rng_next(&mut rng) as usize % 64);
                            let mut p = doc_a[..pref].to_vec();
                            for k in 0..tail {
                                if p.len() + 1 >= longest as usize { break; }
                                p.push(Word(90_000 + arrived as u32 * 200 + k as u32));
                            }
                            if p.is_empty() { p.push(Word(90_000)); }
                            p
                        }
                        1 => {
                            let pref = (rng_next(&mut rng) as usize) % doc_b.len();
                            let tail = 1 + (rng_next(&mut rng) as usize % 64);
                            let mut p = doc_b[..pref].to_vec();
                            for k in 0..tail {
                                if p.len() + 1 >= longest as usize { break; }
                                p.push(Word(110_000 + arrived as u32 * 200 + k as u32));
                            }
                            if p.is_empty() { p.push(Word(110_000)); }
                            p
                        }
                        2 => doc_a.clone(),
                        3 => {
                            let mut p = doc_a.clone();
                            *p.last_mut().unwrap() = Word(130_000 + arrived as u32);
                            p
                        }
                        4 => (0..(longest - 1)).map(|i| Word(140_000 + (i % 5000))).collect(),
                        5 => {
                            let edge = [1u32, 7, 15, 16, 17, pass.min(longest - 1), (pass + 1).min(longest - 1)];
                            let len = edge[(rng_next(&mut rng) as usize) % edge.len()];
                            doc_a[..(len as usize).min(doc_a.len())].to_vec()
                        }
                        6 if !finished.is_empty() => {
                            let mut h = finished[(rng_next(&mut rng) as usize) % finished.len()].clone();
                            let extra = 1 + (rng_next(&mut rng) % 24) as u32;
                            for k in 0..extra {
                                if h.len() + 1 >= longest as usize { break; }
                                h.push(Word(160_000 + arrived as u32 * 100 + k));
                            }
                            h
                        }
                        _ => {
                            let len = 1 + (rng_next(&mut rng) as usize % (longest as usize - 1).min(3200));
                            (0..len).map(|i| Word(180_000 + arrived as u32 * 4000 + i as u32)).collect()
                        }
                    },
                };
                let max_most = (longest as usize - prompt.len()).max(1) as u32;
                let most = (1 + (rng_next(&mut rng) % 6) as u32).min(max_most);
                let draw = match rng_next(&mut rng) % 4 {
                    0 => Draw::new(0.7, 0.9, 40, 0.0, seed * 100 + arrived as u64).unwrap(),
                    1 => Draw::new(1.0, 1.0, 0, 0.0, seed * 100 + arrived as u64).unwrap(),
                    _ => Draw::Greedy,
                };
                let want_logs = with_logs_and_every_row && rng_next(&mut rng) % 4 == 0;
                let every_row = with_logs_and_every_row && !want_logs && rng_next(&mut rng) % 6 == 0;
                let more = if want_logs {
                    desk::More::new([0., 0., 1.], vec![], crate::WORDS, None, Some(2)).unwrap()
                } else {
                    None
                };
                let ask = Ask {
                    question: Question {
                        prompt: Arc::from(prompt.as_slice()),
                        most: Rows(most),
                        ends: Arc::from([]),
                        draw,
                        more,
                    },
                    alone: false,
                    every_row,
                };
                if let Ok(no) = desk.arrive(ask, Time(now)) {
                    chats.insert(no, (prompt, Vec::new(), want_logs));
                    arrived += 1;
                } else {
                    break;
                }
            }

            if chats.len() > 1 && rng_next(&mut rng) % 12 == 0 {
                let victims: Vec<_> = chats.keys().copied().collect();
                let victim = victims[(rng_next(&mut rng) as usize) % victims.len()];
                if desk.leave(victim) {
                    chats.remove(&victim);
                }
            }

            let Some(order) = desk.next(Time(now)) else {
                break;
            };
            let piece = order.piece();

            let mut batches = Vec::with_capacity(cards);
            let mut rank0_parts = Vec::new();
            let mut rank0_copies = Vec::new();
            for (rank, (part, buf)) in fit.parts.iter_mut().zip(&mut bufs).enumerate() {
                let mut letter = Letter::new(buf);
                let batch = part.letter(&order, &mut letter);
                if audited[rank].insert(batch.clone()) {
                    let steps = part.steps(&batch);
                    part.plan().audit(&steps).unwrap_or_else(|e| panic!("seed={seed} rank={rank}: audit failed: {e}"));
                    if rank == 0 {
                        cached_steps.insert(batch.clone(), steps);
                    }
                }
                if rank == 0 {
                    rank0_parts = letter.parts().to_vec();
                    rank0_copies = letter.copies().to_vec();
                } else {
                    assert_eq!(batch, batches[0], "seed={seed} rank={rank}: batch diverged from rank 0");
                }
                batches.push(batch);
            }
            let batch = &batches[0];
            let rank0_steps = cached_steps.get(batch).expect("rank 0 steps cached");
            let m = &fit.parts[0].memory;

            let read_letter = |target: Spot| -> Option<Vec<u8>> {
                let mut out = vec![0u8; target.bytes as usize];
                let mut covered = 0u64;
                for &(sp, off) in &rank0_parts {
                    if sp.on != target.on || sp.end() <= target.at || sp.at >= target.end() {
                        continue;
                    }
                    let lo = sp.at.max(target.at);
                    let hi = sp.end().min(target.end());
                    let len = (hi - lo) as usize;
                    out[(lo - target.at) as usize..(lo - target.at) as usize + len]
                        .copy_from_slice(&bufs[0][off + (lo - sp.at) as usize..off + (lo - sp.at) as usize + len]);
                    covered += hi - lo;
                }
                (covered == target.bytes).then_some(out)
            };

            for &(to, from) in &rank0_copies {
                if to.at >= pool_k0.at && to.end() <= pool_k0.end() && from.at >= pool_k0.at && from.end() <= pool_k0.end() {
                    let dst_page = ((to.at - pool_k0.at) / page_bytes) as u32;
                    let src_page = ((from.at - pool_k0.at) / page_bytes) as u32;
                    let rows_copied = (to.bytes / row_bytes) as usize;
                    let src_vals = phys_pages.get(&src_page).copied().unwrap_or([None; 16]);
                    let dst_vals = phys_pages.entry(dst_page).or_insert([None; 16]);
                    dst_vals[..rows_copied].copy_from_slice(&src_vals[..rows_copied]);
                }
            }
            for (s_idx, sheet) in m.sheets.iter().enumerate() {
                let tbl = sheet.table;
                for &(spot, off) in &rank0_parts {
                    if spot.on != tbl.on || spot.end() <= tbl.at || spot.at >= tbl.end() {
                        continue;
                    }
                    let lo = spot.at.max(tbl.at);
                    let hi = spot.end().min(tbl.end());
                    let first_page = ((lo - tbl.at) / 4) as usize;
                    let count = ((hi - lo) / 4) as usize;
                    let base = off + (lo - spot.at) as usize;
                    for j in 0..count {
                        let pno = i32::from_le_bytes(bufs[0][base + j * 4..base + j * 4 + 4].try_into().unwrap());
                        slot_tables[s_idx][first_page + j] = Some(pno as u32);
                    }
                }
            }

            match &order {
                Order::Read { chunks, .. } => {
                    for (ch, sh) in chunks.iter().zip(&batch.0) {
                        let Chunk::Read(p) = ch else { unreachable!() };
                        if matches!(p.save, Some(desk::Save::Waypoint(_))) {
                            total_wp_saves += 1;
                        }
                        if let Some(desk::Start::Waypoint { bank, at }) = p.start {
                            total_wp_starts += 1;
                            let b = &hw[usize::from(slots) + usize::from(bank)];
                            assert_eq!(b.delta_saved, p.words[..at.0 as usize], "seed={seed}: waypoint {bank} delta mismatch at {at:?}");
                            assert_eq!(b.untaped_saved, p.words[..at.0 as usize], "seed={seed}: waypoint {bank} lexical mismatch at {at:?}");
                        }
                        let s = usize::from(p.slot.0);
                        for pos in 0..p.from.0 as usize {
                            let pno = slot_tables[s][pos / 16].unwrap_or_else(|| panic!("seed={seed}: missing KV page for slot {s} pos {pos}"));
                            let got = phys_pages.get(&pno).and_then(|arr| arr[pos % 16]);
                            assert_eq!(got, Some(p.words[pos]), "seed={seed}: KV page mismatch slot={s} pos={pos}");
                        }
                        if !matches!(sh.end, End::Replay { .. }) {
                            let bytes = read_letter(m.sheets[s].places.part(0, u64::from(p.rows.0) * 4)).expect("places written");
                            for i in 0..p.rows.0 as usize {
                                let pos = p.from.0 as usize + i;
                                let place = i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                                if pos < p.pages.common.read_only.0 as usize {
                                    assert_eq!(place, -1, "seed={seed}: wrote into read-only KV pos {pos}");
                                } else {
                                    let pno = (place / 16) as u32;
                                    let lane = (place % 16) as usize;
                                    assert_eq!(slot_tables[s][pos / 16], Some(pno));
                                    phys_pages.entry(pno).or_insert([None; 16])[lane] = Some(p.words[pos]);
                                }
                            }
                        }
                    }
                }
                Order::Write { rounds, .. } => {
                    for r in rounds {
                        let s = usize::from(r.slot.0);
                        let (prompt, ans, _) = &chats[&r.chat];
                        let full: Vec<Word> = prompt.iter().chain(ans).copied().collect();
                        for pos in 0..r.from.0 as usize {
                            let pno = slot_tables[s][pos / 16].unwrap_or_else(|| panic!("seed={seed}: write missing KV page pos {pos}"));
                            let got = phys_pages.get(&pno).and_then(|arr| arr[pos % 16]);
                            assert_eq!(got, Some(full[pos]), "seed={seed}: write KV mismatch slot={s} pos={pos}");
                        }
                        let bytes = read_letter(m.sheets[s].places.part(0, u64::from(r.rows.0) * 4)).expect("write places");
                        for i in 0..r.rows.0 as usize {
                            let pos = r.from.0 as usize + i;
                            let place = i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                            let pno = (place / 16) as u32;
                            let lane = (place % 16) as usize;
                            assert_eq!(slot_tables[s][pos / 16], Some(pno));
                            phys_pages.entry(pno).or_insert([None; 16])[lane] = Some(r.words[i]);
                        }
                    }
                }
                _ => panic!("unexpected order"),
            }

            let slots_in_order: Vec<usize> = match &order {
                Order::Read { chunks, .. } => chunks.iter().map(|c| { let Chunk::Read(p) = c else { unreachable!() }; usize::from(p.slot.0) }).collect(),
                Order::Write { rounds, .. } => rounds.iter().map(|r| usize::from(r.slot.0)).collect(),
                _ => vec![],
            };
            for slot in slots_in_order {
                if let Some(bytes) = read_letter(m.sheets[slot].pending.part(0, 8)) {
                    hw[slot].pending[0] = i32::from_le_bytes(bytes[0..4].try_into().unwrap());
                    hw[slot].pending[1] = i32::from_le_bytes(bytes[4..8].try_into().unwrap());
                }
            }
            let track_saved = |t: crate::slot::Track| match t.save(1) { Step::Copy { to, .. } => to, _ => unreachable!() };
            let sheet_saved = |ring: Spot| Spot { at: ring.end().next_multiple_of(256), ..ring };
            let apply_copy = |hw: &mut [HwSlot], src_hw: &[HwSlot], to: Spot, from: Spot| {
                for (bank, slot) in (0..usize::from(m.waypoints)).flat_map(|b| (0..usize::from(slots)).map(move |s| (b, s))) {
                    let (kept, dt, ut) = (usize::from(slots) + bank, delta0.at(slot), untaped0.at(slot));
                    let row = |t: crate::slot::Track| (from.at >= t.after.at && from.end() <= t.after.end()).then(|| ((from.at - t.after.at) / t.before.bytes) as usize);
                    if to == delta0.waypoint(bank) {
                        if from == track_saved(dt) { hw[kept].delta_saved = src_hw[slot].delta_saved.clone(); }
                        else if let Some(row) = row(dt) { hw[kept].delta_saved = src_hw[slot].delta_after[row].clone(); }
                    } else if to == dt.before && from == delta0.waypoint(bank) {
                        hw[slot].delta_before = src_hw[kept].delta_saved.clone();
                    }
                    if to == untaped0.waypoint(bank) {
                        if from == track_saved(ut) { hw[kept].untaped_saved = src_hw[slot].untaped_saved.clone(); }
                        else if let Some(row) = row(ut) { hw[kept].untaped_saved = src_hw[slot].untaped_after[row].clone(); }
                    } else if to == ut.before && from == untaped0.waypoint(bank) {
                        hw[slot].untaped_before = src_hw[kept].untaped_saved.clone();
                    }
                    if let Some(d) = &m.draft {
                        if to == d.waypoint_ring(bank) && from == d.sheets[slot].ring {
                            hw[kept].draft_saved = src_hw[slot].draft_ring.clone();
                        } else if to == d.sheets[slot].ring && from == d.waypoint_ring(bank) {
                            hw[slot].draft_ring = src_hw[kept].draft_saved.clone();
                        }
                    }
                }
                for dst_s in 0..usize::from(slots) {
                    let dt = delta0.at(dst_s);
                    let dt_saved = track_saved(dt);
                    if to == dt.before {
                        if from == m.zero.part(0, dt.before.bytes) { hw[dst_s].delta_before.clear(); }
                        else {
                            for (src_s, src) in src_hw.iter().enumerate().take(usize::from(slots)) {
                                let st = delta0.at(src_s);
                                if from == track_saved(st) { hw[dst_s].delta_before = src.delta_saved.clone(); }
                                else if from == st.before { hw[dst_s].delta_before = src.delta_before.clone(); }
                                else if from.at >= st.after.at && from.end() <= st.after.end() {
                                    hw[dst_s].delta_before = src.delta_after[((from.at - st.after.at) / st.before.bytes) as usize].clone();
                                }
                            }
                        }
                    } else if to == dt_saved {
                        if from == dt.before { hw[dst_s].delta_saved = src_hw[dst_s].delta_before.clone(); }
                        else if from.at >= dt.after.at && from.end() <= dt.after.end() {
                            hw[dst_s].delta_saved = src_hw[dst_s].delta_after[((from.at - dt.after.at) / dt.before.bytes) as usize].clone();
                        }
                    }
                    let ut = untaped0.at(dst_s);
                    let ut_saved = track_saved(ut);
                    if to == ut.before {
                        if from == m.zero.part(0, ut.before.bytes) { hw[dst_s].untaped_before.clear(); }
                        else {
                            for (src_s, src) in src_hw.iter().enumerate().take(usize::from(slots)) {
                                let st = untaped0.at(src_s);
                                if from == track_saved(st) { hw[dst_s].untaped_before = src.untaped_saved.clone(); }
                                else if from == st.before { hw[dst_s].untaped_before = src.untaped_before.clone(); }
                                else if from.at >= st.after.at && from.end() <= st.after.end() {
                                    hw[dst_s].untaped_before = src.untaped_after[((from.at - st.after.at) / st.before.bytes) as usize].clone();
                                }
                            }
                        }
                    } else if to == ut_saved {
                        if from == ut.before { hw[dst_s].untaped_saved = src_hw[dst_s].untaped_before.clone(); }
                        else if from.at >= ut.after.at && from.end() <= ut.after.end() {
                            hw[dst_s].untaped_saved = src_hw[dst_s].untaped_after[((from.at - ut.after.at) / ut.before.bytes) as usize].clone();
                        }
                    }
                    if let Some(d) = &m.draft {
                        let ds = &d.sheets[dst_s];
                        let ds_saved = sheet_saved(ds.ring);
                        if to == ds.ring {
                            for src_s in 0..usize::from(slots) {
                                if from == sheet_saved(d.sheets[src_s].ring) {
                                    hw[dst_s].draft_ring = src_hw[src_s].draft_saved.clone();
                                }
                            }
                        } else if to == ds_saved && from == ds.ring {
                            hw[dst_s].draft_saved = src_hw[dst_s].draft_ring.clone();
                        }
                    }
                    let pspot = m.sheets[dst_s].pending;
                    if to == pspot.part(0, 4) && from == pspot.part(4, 4) {
                        hw[dst_s].pending[0] = src_hw[dst_s].pending[1];
                    }
                    if to == m.saved_hidden(dst_s) {
                        for (src_s, src) in src_hw.iter().enumerate().take(usize::from(slots)) {
                            if from == m.saved_hidden(src_s) { hw[dst_s].saved_hidden = src.saved_hidden.clone(); }
                        }
                    }
                }
            };
            let hw_before = hw.clone();
            for &(to, from) in &rank0_copies {
                apply_copy(&mut hw, &hw_before, to, from);
            }

            struct Info { slot: usize, from: usize, prefix: Vec<Word>, words: Vec<Word>, is_replay: bool }
            let infos: Vec<Info> = match &order {
                Order::Read { chunks, .. } => chunks.iter().zip(&batch.0).map(|(c, sh)| {
                    let Chunk::Read(p) = c else { unreachable!() };
                    let from = p.from.0 as usize;
                    let rows = p.rows.0 as usize;
                    Info { slot: usize::from(p.slot.0), from, prefix: p.words[..from].to_vec(), words: p.words[from..from + rows].to_vec(), is_replay: matches!(sh.end, End::Replay { .. }) }
                }).collect(),
                Order::Write { rounds, .. } => rounds.iter().map(|r| {
                    let (prompt, ans, _) = &chats[&r.chat];
                    let full: Vec<Word> = prompt.iter().chain(ans).copied().collect();
                    let from = r.from.0 as usize;
                    Info { slot: usize::from(r.slot.0), from, prefix: full[..from].to_vec(), words: r.words.clone(), is_replay: false }
                }).collect(),
                _ => unreachable!(),
            };
            let mut fresh_hidden: Vec<Option<Vec<Word>>> = Vec::new();
            for info in infos.iter().filter(|i| !i.is_replay) {
                let mut cur = info.prefix.clone();
                for &w in &info.words { cur.push(w); fresh_hidden.push(Some(cur.clone())); }
            }
            let delta0_before_all = m.of_slots(delta0.before);
            let mut ran_d = BTreeSet::new();
            let mut ran_u = BTreeSet::new();
            let settle_delta = |h: &mut HwSlot, into_saved: bool| {
                let p = h.pending[0];
                if (p & 32) != 0 { return; }
                let rows = (p & 15) as usize;
                let tape_id = ((p >> 4) & 1) as usize;
                if rows > 0 {
                    let (base, appended) = h.delta_tapes[tape_id].as_ref().expect("settle missing tape");
                    let target = if into_saved { &mut h.delta_saved } else { &mut h.delta_before };
                    assert_eq!(target, base, "seed={seed}: settle base mismatch");
                    target.extend_from_slice(&appended[..rows]);
                }
            };
            for step in rank0_steps {
                match step {
                    Step::Copy { to, from } => {
                        let touches_tracked = to.at >= delta0.before.at && to.end() <= delta0.waypoint(usize::from(m.waypoints) - 1).end()
                            || to.at >= untaped0.before.at && to.end() <= untaped0.waypoint(usize::from(m.waypoints) - 1).end()
                            || m.draft.as_ref().is_some_and(|d| {
                                (to.at >= d.sheets[0].ring.at && to.end() <= d.sheets[usize::from(slots) - 1].ring.end() + d.shape.ring_bytes(WINDOW + 8) + 256)
                                    || (to.at >= d.waypoint_ring(0).at && to.end() <= d.waypoint_ring(usize::from(m.waypoints) - 1).end())
                            })
                            || (0..usize::from(slots)).any(|s| *to == m.sheets[s].pending.part(0, 4) || *to == m.saved_hidden(s));
                        if touches_tracked {
                            let snap = hw.clone();
                            apply_copy(&mut hw, &snap, *to, *from);
                        }
                        if from.at >= m.work.hidden.at && from.end() <= m.work.hidden.end() && from.bytes == 4096 {
                            let row = ((from.at - m.work.hidden.at) / 4096) as usize;
                            for (dst_s, slot_hw) in hw.iter_mut().enumerate().take(usize::from(slots)) {
                                if *to == m.saved_hidden(dst_s) { slot_hw.saved_hidden = fresh_hidden.get(row).and_then(|v| v.clone()); }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenSettle(d)) => settle_delta(&mut hw[d.slot as usize], d.before.at != m.states()[0].at),
                    Step::Run(Launch::StateQwenSettleOne(d)) => settle_delta(&mut hw[d.slot as usize], d.before.at != m.states()[0].at),
                    Step::Run(Launch::StateQwenDelta(d)) if d.before == delta0_before_all => {
                        for i in 0..8 {
                            if d.counts[i] == 0 { break; }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_d.insert(slot) {
                                settle_delta(&mut hw[slot], false);
                                assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: Delta before mismatch slot={slot}");
                                let own_tape = ((hw[slot].pending[1] >> 4) & 1) as usize;
                                let base = hw[slot].delta_before.clone();
                                hw[slot].delta_tapes[own_tape] = Some((base, info.words.clone()));
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenDeltaOne(d)) if d.before == delta0_before_all => {
                        for i in 0..8 {
                            if d.counts[i] == 0 { break; }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_d.insert(slot) {
                                settle_delta(&mut hw[slot], false);
                                assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: DeltaOne before mismatch slot={slot}");
                                let own_tape = ((hw[slot].pending[1] >> 4) & 1) as usize;
                                let base = hw[slot].delta_before.clone();
                                hw[slot].delta_tapes[own_tape] = Some((base, info.words.clone()));
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenDeltaTwelveOne(d)) if d.before == delta0_before_all => {
                        for i in 0..8 {
                            if d.counts[i] == 0 { break; }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_d.insert(slot) {
                                settle_delta(&mut hw[slot], false);
                                assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: DeltaTwelveOne before mismatch slot={slot}");
                                let own_tape = ((hw[slot].pending[1] >> 4) & 1) as usize;
                                let base = hw[slot].delta_before.clone();
                                hw[slot].delta_tapes[own_tape] = Some((base, info.words.clone()));
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenDeltaWideTwelveOne(d)) if d.before == delta0_before_all => {
                        for i in 0..8 {
                            if d.counts[i] == 0 { break; }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_d.insert(slot) {
                                settle_delta(&mut hw[slot], false);
                                assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: DeltaWideTwelveOne before mismatch slot={slot}");
                                let own_tape = ((hw[slot].pending[1] >> 4) & 1) as usize;
                                let base = hw[slot].delta_before.clone();
                                hw[slot].delta_tapes[own_tape] = Some((base, info.words.clone()));
                            }
                        }
                    }
                    Step::Run(Launch::StateDelta(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_d.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: StateDelta before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 { hw[slot].delta_after[snap as usize] = cur.clone(); }
                            }
                        }
                    }
                    Step::Run(Launch::StateDeltaPart(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_d.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: StateDeltaPart before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 { hw[slot].delta_after[snap as usize] = cur.clone(); }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenBlockDelta(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_d.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: QwenBlockDelta before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            cur.extend_from_slice(&info.words);
                            hw[slot].delta_after[0] = cur;
                        }
                    }
                    Step::Run(Launch::StateQwenBlockInner(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_d.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: QwenBlockInner before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            cur.extend_from_slice(&info.words);
                            hw[slot].delta_after[0] = cur;
                        }
                    }
                    Step::Run(Launch::StateQwenLongDelta(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_d.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: QwenLongDelta before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            cur.extend_from_slice(&info.words);
                            hw[slot].delta_after[0] = cur;
                        }
                    }
                    Step::Run(Launch::StateQwenTurnDelta(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_d.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: QwenTurnDelta before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            cur.extend_from_slice(&info.words);
                            hw[slot].delta_after[0] = cur;
                        }
                    }
                    Step::Run(Launch::StateQwenBlockDeltaOne(d)) if d.before.at >= delta0.before.at && d.before.end() <= delta0_before_all.end() => {
                        let slot = ((d.before.at - delta0.before.at) / delta0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_d.insert(slot) {
                            assert_eq!(hw[slot].delta_before, info.prefix, "seed={seed}: QwenBlockDeltaOne before mismatch");
                            let mut cur = hw[slot].delta_before.clone();
                            cur.extend_from_slice(&info.words);
                            hw[slot].delta_after[0] = cur;
                        }
                    }
                    Step::Run(Launch::StateQwenLexed(d)) => {
                        for i in 0..8 {
                            if d.counts[i] == 0 { break; }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_u.insert(slot) {
                                assert_eq!(hw[slot].untaped_before, info.prefix, "seed={seed}: Lexed before mismatch");
                                let mut cur = hw[slot].untaped_before.clone();
                                for (r, &w) in info.words.iter().enumerate() { cur.push(w); hw[slot].untaped_after[r] = cur.clone(); }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenLexedOne(d)) => {
                        for i in 0..8 {
                            if d.counts[i] == 0 { break; }
                            let slot = d.which[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            if ran_u.insert(slot) {
                                assert_eq!(hw[slot].untaped_before, info.prefix, "seed={seed}: LexedOne before mismatch");
                                let mut cur = hw[slot].untaped_before.clone();
                                for (r, &w) in info.words.iter().enumerate() { cur.push(w); hw[slot].untaped_after[r] = cur.clone(); }
                            }
                        }
                    }
                    Step::Run(Launch::StateLexical(d)) => {
                        let slot = ((d.past.at - untaped0.before.at) / untaped0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_u.insert(slot) {
                            assert_eq!(hw[slot].untaped_before, info.prefix, "seed={seed}: Lexical before mismatch");
                            let mut cur = hw[slot].untaped_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 { hw[slot].untaped_after[snap as usize] = cur.clone(); }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenLexical(d)) => {
                        let slot = ((d.past.at - untaped0.before.at) / untaped0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_u.insert(slot) {
                            assert_eq!(hw[slot].untaped_before, info.prefix, "seed={seed}: QwenLexical before mismatch");
                            let mut cur = hw[slot].untaped_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 { hw[slot].untaped_after[snap as usize] = cur.clone(); }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenLongLexical(d)) => {
                        let slot = ((d.past.at - untaped0.before.at) / untaped0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_u.insert(slot) {
                            assert_eq!(hw[slot].untaped_before, info.prefix, "seed={seed}: QwenLongLexical before mismatch");
                            let mut cur = hw[slot].untaped_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 { hw[slot].untaped_after[snap as usize] = cur.clone(); }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenTurnLexical(d)) => {
                        let slot = ((d.past.at - untaped0.before.at) / untaped0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_u.insert(slot) {
                            assert_eq!(hw[slot].untaped_before, info.prefix, "seed={seed}: QwenTurnLexical before mismatch");
                            let mut cur = hw[slot].untaped_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.rows - d.keep);
                                if snap >= 0 { hw[slot].untaped_after[snap as usize] = cur.clone(); }
                            }
                        }
                    }
                    Step::Run(Launch::StateQwenConvolve(d)) => {
                        let slot = ((d.past.at - untaped0.before.at) / untaped0.before.bytes) as usize;
                        let info = infos.iter().find(|x| x.slot == slot).unwrap();
                        if ran_u.insert(slot) {
                            assert_eq!(hw[slot].untaped_before, info.prefix, "seed={seed}: QwenConvolve before mismatch");
                            let mut cur = hw[slot].untaped_before.clone();
                            for (r, &w) in info.words.iter().enumerate() {
                                cur.push(w);
                                let snap = r as i32 - (d.count - d.keep);
                                if snap >= 0 { hw[slot].untaped_after[snap as usize] = cur.clone(); }
                            }
                        }
                    }
                    Step::Run(Launch::DraftQwenPast(d)) => {
                        for i in 0..d.rows as usize {
                            let slot = d.which[i] as usize;
                            let nth = d.nth[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            hw[slot].draft_ring.insert(((info.from + nth) as u32) % (WINDOW + 8), info.words[nth]);
                        }
                    }
                    Step::Run(Launch::DraftQwenPastOne(d)) => {
                        for i in 0..d.rows as usize {
                            let slot = d.which[i] as usize;
                            let nth = d.nth[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            hw[slot].draft_ring.insert(((info.from + nth) as u32) % (WINDOW + 8), info.words[nth]);
                        }
                    }
                    Step::Run(Launch::DraftQwenPastTen(d)) => {
                        for i in 0..d.rows as usize {
                            let slot = d.which[i] as usize;
                            let nth = d.nth[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            hw[slot].draft_ring.insert(((info.from + nth) as u32) % (WINDOW + 8), info.words[nth]);
                        }
                    }
                    Step::Run(Launch::DraftQwenPastTenOne(d)) => {
                        for i in 0..d.rows as usize {
                            let slot = d.which[i] as usize;
                            let nth = d.nth[i] as usize;
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            hw[slot].draft_ring.insert(((info.from + nth) as u32) % (WINDOW + 8), info.words[nth]);
                        }
                    }
                    Step::Run(Launch::DraftDenseKeep(d)) => {
                        if let Some(dr) = &m.draft && let Some(slot) = dr.sheets.iter().position(|s| d.first == s.first) {
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            let skip = info.words.len().saturating_sub(WINDOW as usize);
                            for (k, &w) in info.words[skip..].iter().enumerate() {
                                hw[slot].draft_ring.insert(((info.from + skip + k) as u32) % (WINDOW + 8), w);
                            }
                        }
                    }
                    Step::Run(Launch::DraftDenseKeepFour(d)) => {
                        if let Some(dr) = &m.draft && let Some(slot) = dr.sheets.iter().position(|s| d.first == s.first) {
                            let info = infos.iter().find(|x| x.slot == slot).unwrap();
                            let skip = info.words.len().saturating_sub(WINDOW as usize);
                            for (k, &w) in info.words[skip..].iter().enumerate() {
                                hw[slot].draft_ring.insert(((info.from + skip + k) as u32) % (WINDOW + 8), w);
                            }
                        }
                    }
                    _ => {}
                }
            }

            if let Order::Read { chunks, .. } = &order {
                for c in chunks {
                    let Chunk::Read(p) = c else { unreachable!() };
                    if let Some(desk::Save::Waypoint(bank)) = p.save {
                        let (to, kept) = (p.from.0 + p.rows.0, &hw[usize::from(slots) + usize::from(bank)]);
                        assert_eq!(kept.delta_saved, p.words[..to as usize], "seed={seed}: waypoint {bank} delta after pass");
                        assert_eq!(kept.untaped_saved, p.words[..to as usize], "seed={seed}: waypoint {bank} lexical after pass");
                        for pos in (to.saturating_sub(WINDOW)..to).filter(|_| drafter.is_some()) {
                            let held = kept.draft_saved.get(&(pos % (WINDOW + 8))).copied();
                            assert_eq!(held, Some(p.words[pos as usize]), "seed={seed}: waypoint {bank} drafter ring stale at pos={pos}");
                        }
                    }
                }
            }

            now += 100;
            let mk_logs = |w: Word| desk::Logs {
                drawn: desk::Log::new(w, -0.5).unwrap(),
                top: vec![desk::Log::new(w, -0.5).unwrap(), desk::Log::new(Word(1), -1.2).unwrap()],
            };
            let said: Vec<Said> = match &order {
                Order::Read { chunks, .. } => {
                    let mut out = Vec::new();
                    for ch in chunks {
                        let Chunk::Read(p) = ch else { unreachable!() };
                        if p.last.is_some() {
                            if drafter.is_some() {
                                let end = p.from.0 + p.rows.0;
                                let slot = usize::from(p.slot.0);
                                for pos in end.saturating_sub(WINDOW)..end {
                                    assert_eq!(
                                        hw[slot].draft_ring.get(&(pos % (WINDOW + 8))).copied(),
                                        Some(p.words[pos as usize]),
                                        "seed={seed} slot={slot}: draft ring mismatch at pos={pos} (end={end})"
                                    );
                                }
                            }
                            let first = Word(80_000 + (p.chat.0 as u32) * 100);
                            let want_logs = chats.get(&p.chat).is_some_and(|c| c.2);
                            let drafts = if drafter.is_some() {
                                Drafts {
                                    words: vec![Word(first.0 + 1), Word(first.0 + 2)],
                                    parents: vec![],
                                    chances: vec![desk::Chance::of(0.5).unwrap(), desk::Chance::of(0.25).unwrap()],
                                }
                            } else {
                                Drafts::default()
                            };
                            out.push(Said { words: vec![first], logs: want_logs.then(|| vec![mk_logs(first)]), drafts });
                        }
                    }
                    out
                }
                Order::Write { rounds, .. } => rounds
                    .iter()
                    .map(|r| {
                        let accept = (rng_next(&mut rng) as usize) % r.words.len();
                        let mut words: Vec<Word> = r.words[1..=accept].to_vec();
                        words.push(Word(80_000 + (r.chat.0 as u32) * 100 + r.from.0 + accept as u32 + 1));
                        let want_logs = chats.get(&r.chat).is_some_and(|c| c.2);
                        let logs = want_logs.then(|| words.iter().copied().map(mk_logs).collect());
                        let drafts = if drafter.is_some() {
                            let base = words.last().unwrap().0;
                            Drafts {
                                words: vec![Word(base + 1), Word(base + 2)],
                                parents: vec![],
                                chances: vec![desk::Chance::of(0.5).unwrap(), desk::Chance::of(0.25).unwrap()],
                            }
                        } else {
                            Drafts::default()
                        };
                        Said { words, logs, drafts }
                    })
                    .collect(),
                _ => unreachable!(),
            };

            if !chats.is_empty() && rng_next(&mut rng) % 10 == 0 {
                let victims: Vec<_> = chats.keys().copied().collect();
                let victim = victims[(rng_next(&mut rng) as usize) % victims.len()];
                if desk.leave(victim) {
                    chats.remove(&victim);
                }
            }

            for got in desk.done(piece, said) {
                if let Some((prompt, ans, _)) = chats.get_mut(&got.chat) {
                    ans.extend(got.words);
                    if got.finish.is_some() {
                        let mut hist = prompt.clone();
                        hist.extend_from_slice(ans);
                        finished.push(hist);
                        chats.remove(&got.chat);
                    }
                }
            }
            desk.tidy();
        }
    }
    assert!(total_wp_saves > 0 && total_wp_starts > 0, "{cards}c/{slots}s pass={pass}: saves={total_wp_saves} starts={total_wp_starts}");
}

#[test]
fn widened_random_waypoint_model_across_cards_chains_and_drafter() {
    run_widened_waypoint_model(1, 1, 1024, 6144, Some(INCOAI), 150, true);
    run_widened_waypoint_model(1, 4, 1024, 6144, Some(INCOAI), 200, true);
    run_widened_waypoint_model(1, 4, 4096, 10240, Some(PREXON), 200, true);
    run_widened_waypoint_model(2, 4, 1024, 6144, Some(INCOAI), 150, true);
    run_widened_waypoint_model(4, 4, 4096, 10240, Some(PREXON), 150, true);
    run_widened_waypoint_model(4, 8, 256, 4096, Some(INCOAI), 150, true);
}

#[test]
fn waypoint_waiter_wakes_on_hangup_and_earlier_divergence_and_edge_lengths() {
    let head = synth_head(0, 1, None, None);
    let fam = Qwen4::read(&[&head]).unwrap();
    let fit = fam
        .fit(
            32 << 30,
            &Wishes { chats: Some(4), pass: Some(Rows(64)), longest: Some(Pos(512)), drafts: Some(Rows(0)), ..Default::default() },
        )
        .unwrap();
    let ask = |words: Vec<Word>, most: u32, draw: Draw, logs: bool| Ask {
        question: Question {
            prompt: words.into(),
            most: Rows(most),
            ends: Arc::from([]),
            draw,
            more: if logs { desk::More::new([0., 0., 1.], vec![], crate::WORDS, None, Some(2)).unwrap() } else { None },
        },
        alone: false,
        every_row: false,
    };

    // 1. Producer reads a 200-word prompt; waiter shares 160 words and waits on `outstanding`.
    //    Producer hangs up mid-flight after pass 1 (64 words) -> waiter must wake immediately and finish!
    let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
    let p1: Vec<Word> = (0..200).map(|i| Word(1000 + i)).collect();
    let mut p2 = p1[..160].to_vec();
    p2.extend((0..20).map(|i| Word(5000 + i)));
    let c1 = desk.arrive(ask(p1.clone(), 1, Draw::Greedy, false), Time(0)).unwrap();
    let c2 = desk.arrive(ask(p2.clone(), 1, Draw::new(0.8, 0.9, 40, 0.0, 7).unwrap(), true), Time(0)).unwrap();
    let o1 = desk.next(Time(0)).unwrap();
    assert!(desk.leave(c1));
    desk.done(o1.piece(), vec![]);
    desk.tidy();
    let mut c2_finished = false;
    while let Some(o) = desk.next(Time(1)) {
        let answers = o.answers();
        let said = answers
            .iter()
            .map(|_| {
                let w = Word(77);
                let l = desk::Logs { drawn: desk::Log::new(w, -0.2).unwrap(), top: vec![desk::Log::new(w, -0.2).unwrap()] };
                Said { words: vec![w], logs: Some(vec![l]), drafts: Drafts::default() }
            })
            .collect();
        for got in desk.done(o.piece(), said) {
            if got.chat == c2 && got.finish.is_some() {
                c2_finished = true;
                assert!(got.logs.is_some());
            }
        }
        desk.tidy();
    }
    assert!(c2_finished, "waiting reader must wake and finish after producer hang-up");

    // 2. Edge lengths: < PAGE (1, 15), == PAGE (16), == pass (64), == pass+1 (65), == longest-1 (511).
    for len in [1usize, 15, 16, 64, 65, 511] {
        let mut desk = Desk::new(Policy(fit.batching.clone()), fit.settings);
        let p: Vec<Word> = (0..len).map(|i| Word(2000 + i as u32)).collect();
        let c = desk.arrive(ask(p, 1, Draw::Greedy, false), Time(0)).unwrap();
        let mut done = false;
        while let Some(o) = desk.next(Time(0)) {
            let n = o.answers().len();
            for got in desk.done(o.piece(), vec![Said { words: vec![Word(42)], logs: None, drafts: Drafts::default() }; n]) {
                if got.chat == c && got.finish.is_some() { done = true; }
            }
            desk.tidy();
        }
        assert!(done, "edge length {len} failed to complete");
    }
}
