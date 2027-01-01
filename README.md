# V100 Megaspeed Honeypot engine

![V100 Megaspeed Honeypot engine: one program in Rust serves every model on Tesla V100 cards from 2018](docs/img/banner.png)

**One serving engine for all our models on Tesla V100 cards from 2018, written in Rust and CUDA** · Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

One program, `honeypot`. A model is a file for each card; the program looks into it and knows what to do. It answers over the OpenAI and the Anthropic protocol, and no Python runs while it serves. Most of its kernels are our own. It is young: begun on December 28, 2026.

<picture>
  <source media="(max-width: 600px)" srcset="docs/img/then-now-narrow.png">
  <img alt="Then and now, the same V100s before our engine and on it. On December 28, 2026, the day of our last Reddit post, and now, in tokens a second. Reading a long prompt: DeepSeek on 12 cards 10,652 and 16,474, Qwen4 on 4 cards 16,660 and 19,389, Muse on 4 cards 4,602 and 4,612. Writing code in one chat: 356 and 467, 541 and 663, 380 and 399. Four chats together: 604 and 1,083, 1,099 and 1,409, 671 and 982" src="docs/img/then-now.png" width="100%">
</picture>

## How fast

| Model | Cards | Reads a long prompt | Writes code, one chat | Chats together | Next turn |
|---|---:|---:|---:|---:|---:|
| [DeepSeek V4.1 Flash](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4) | 12 | 16,474 | 467 | 1,340 in 8 | 0.33 s |
| [DeepSeek V4.1 Flash](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4) with memory | 8 | 8,854 | 360 | 600 in 2 | 0.41 s |
| [Qwen4 35B](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB) | 4 | 19,389 | 663 | 1,409 in 4 | 0.09 s |
| | 1 | 6,536 | 288 | 579 in 4 | 0.19 s |
| [Muse Glimmer 1.5 30B](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB) | 4 | 4,612 | 399 | 982 in 4 | 0.26 s |
| | 1 | 1,273 | 123 | 320 in 4 | 0.93 s |

Tokens a second, 185 to 200 W a card, December 30, 2026 to January 1, 2027. A long prompt is 128K tokens for DeepSeek, 120K for Qwen4, 30K for Muse. [Every figure, and how it was measured](docs/details.md#how-fast). Mistral 5 Nano answers right here and is still slow; the other models follow one by one.

## Run it

You need Linux on x86-64, V100s with 32 GB (16 GB are enough for Qwen4 on four cards), NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13 and Rust with `rustup`. [Memory and disk for each model](docs/details.md#run-it).

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine.git honeypot
cd honeypot
scripts/muse.sh 0                # Muse on one card; or 0 1, or 0 1 2 3, linked by NVLink
scripts/qwen4.sh 0               # or Qwen4 on one card; or 0 1 2 3, linked by NVLink
scripts/deepseek.sh 0 1 2 3 4 5 6 7 8 9 10 11   # or DeepSeek on twelve, eight or four, four per NVLink board
```

Choose one; the numbers are those of `nvidia-smi`. The script downloads the weights (19 GB for Muse, 49 for Qwen4, 510 for DeepSeek), checks each file, builds the engine, packs the model and serves on 127.0.0.1:8000. In another window, ask it:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Why is the sky blue? One sentence."}]}'
```

## Good to know

- **If you run an earlier version, please update.** Until version 5.0.1 a DeepSeek or Qwen4 chat that rested for 30 seconds on a quiet server could be damaged. [What happened](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.0.1).
- Two or four cards that share one model need NVLink between them.
- We have not tried 16 GB cards themselves, or anybody else's machine.
- No login unless you set `HONEYPOT_API_KEY`, and no TLS. [All limits](docs/details.md#limits).

## Read on

[Details](docs/details.md) · [How it is built](docs/DESIGN.md) · [Using it over HTTP](docs/http.md) · [The V100 for programmers](docs/v100/README.md) · [Versions](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases) · [AGENTS.md](AGENTS.md), the rules for whoever works on it · [our builds](https://github.com/ProprietaryLegal), each with its own page

## Credits

- **[1Cat](https://github.com/1CatAI).** 1Cat-vLLM and 1CatRT showed that a V100 can serve today's models, and wrote many of the first kernels for it. 29 of our kernel files go back to theirs in parts, as they stood in commit `651a55f5cd` of December 20, 2026: Copyright (c) 2025-2026 1CatAI and contributors, [Apache License 2.0](LICENSE). PLI Labs changed every one of them. The figures of the [V100 overclocking handbook](https://1catai.com/results/v100-overclock/) in [docs/v100/memory-clock.md](docs/v100/memory-clock.md) are theirs too.

  <details><summary>The files</summary>

  | Ours, in `kernels/` | Theirs, in `csrc/sm70/kernels/` | What was changed |
  |---|---|---|
  | `common/warp.cuh`, `common/tensor.cuh`, `common/nvfp4.cuh` | `common/sm70_common.cuh`, `attention/paged_attn_common.cuh` | what our kernels use of it; two types of tile made one |
  | `multiply/panels.cuh`, `multiply/eighth.cuh` | `gemm/nvfp4_qpn2_sota.cu`, `nvfp4_qpn2_sota.cuh`, `nvfp4_direct_push.cu` | one size of tile, nothing that sends to other cards, a scale for each part |
  | `attention/tiles.cuh` | `attention/paged_attn_common.cuh` | heads of 128 only |
  | `norm/eights.cuh`, `norm/rms.cu` | `norm_quant/rmsnorm.cu` | one barrier a sum instead of three |
  | `test/present.py` | the headers in `csrc/sm70/` | the arguments of the programs the test calls, as Python |
  | `links/features.cu` | `gemm/nvfp4_qpn2_sota.cuh` | panel arithmetic via our draft/context.cu, assigned taps and projected tiles by rank |
  | `draft/context.cu`, `draft/block.cu`, `draft/silu.cuh` | `gemm/nvfp4_qpn2_sota.cuh` and `norm_quant/hc_dflash2.cu` | five adjacent taps, raw packed lookup, per-chat blocks, fixed Muse widths and separate gate and up |
  | `links/sandwich.cu`, `links/take.cuh`, `links/own.cu` | `norm_quant/rmsnorm.cu` via our `norm/eights.cuh` | apply the two norms and the residual to the words of all cards as they come |
  | `links/round.cuh` | `gemm/nvfp4_qpn2_sota.cuh` via our `multiply/eighth.cuh` | multiply a card's share, then send its sums as halves to all cards |
  | `links/filter.cuh`, `links/draft.cu` | `norm_quant/hc_dflash2.cu` via our `draft/block.cu` | the two sides of the filter behind and before the exchange between the cards |
  | `state/delta.cu` | `ssm/gdn_verify.cu` | single-step recurrence on key-major FP32 state, no global counters, a complete snapshot per candidate |
  | `state/nano_read_wy.cuh` | `ssm/gdp_chunk_prefill.cuh` | WY preparation for one contiguous prompt, six heads and the Nano projection stride |
  | `head/scan.cu` | `gemm/fp8_lm_head.cu` and `fp8_gemm_common.cuh` | QPN4 shortlist and FP16 rescore for one or sixteen words, with padding excluded and scratch per call |
  | `state/m8.cu` | `norm_quant/hc_pack.cu`, `hc_common.cuh` and `common/sm70_common.cuh` | M8 mixer with per-call scratch, prompt tiles and FP32 residual streams |
  | `multiply/qpn8.cu` | `gemm/fp8_gemm_common.cuh`, `fp8_qpn8_gemm.cu` and `fp8_qpn8_splitk.cu` | QPN8 and FP16 gates write a single row in the order of the Qwen4 state and attention doors |
  | `attention/indexed.cu` | `attention/qsa_topk.cu` | four-pass exact group ranking with stable ties, causal tails, and logical-to-physical translation |
  | `experts/route.cu` | `moe/skinny_moe_dispatch.cu` and `skinny_moe_nvfp4_prefill.cu` | warp prefix scan, stable slot order and a compact prefix of the chosen experts |
  | `experts/skinny.cu` | `moe/skinny_moe_nvfp4.cu`, `skinny_moe_nvfp4_w2.cu` and `gemm/nvfp4_qpn2_sota.cu` via `multiply/eighth.cuh` | grouped W13 and W2 with the shared QPN2 tile and fixed reduction in slot order |
  | `attention/latent_blocks.cu` | `attention/qsa_topk.cu` via `indexed.cu` | two-byte threshold and scan for layer 20 and restricted selection |
  | `attention/latent_dmv.cuh`, its helpers | `csrc/sm70_turbomind/ops/gguf_dense_segments_sm70.cuh` of `3e69bbc155`, before the other files' commit | read and decoded for our own products |
  | `attention/ink_attend.cu`, `attention/ink_volta.cuh`, `links/ink_exit_ops.cuh` | `sm70/ops/decode_attention2.py` and `conv_mix2.py` of version 1.6.1 | the idea only, no lines |

  </details>
- **[vLLM](https://github.com/vllm-project/vllm)**, the server most others grew out of.
- **[Basalt](https://github.com/jesdga95/basalt) and Lapilli**, for ideas about kernels and about one engine for all models.
- **v100-skinny**, for the grouped expert kernels ([NOTICE](NOTICE)).

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [CREDITS.md](CREDITS.md) for third-party work. Each model has its own terms. For Muse, see [Meta's usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) and [PLI Labs' changes to Meta's model](CREDITS.md#muse-glimmer-15-30b).
