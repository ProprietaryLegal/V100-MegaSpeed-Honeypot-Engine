# V100 Megaspeed Honeypot engine

![V100 Megaspeed Honeypot engine: one program in Rust serves every model on Tesla V100 cards from 2018](docs/img/banner.png)

**One serving engine for all our models on Tesla V100 cards from 2018, written in Rust and CUDA** · Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

One program, `honeypot`. A model is a file for each card; the program looks into it and knows what to do. It answers over the OpenAI and the Anthropic protocol. The card programs are CUDA kernels for the V100, most of them our own; [CREDITS.md](CREDITS.md) names what comes from others. Serving on cards needs the NVIDIA driver, the built kernels and NVIDIA's cuBLASLt from the CUDA 12.8 toolkit (`libcublasLt.so.12`). It uses no Python, PyTorch or third-party Rust crates.

**It is young: begun on December 28, 2026.** DeepSeek, Muse Glimmer and Qwen4 run well today. The other models follow one by one.

**If you run an earlier version, please update.** Until version 5.0.1 a DeepSeek or Qwen4 chat that rested for 30 seconds on a quiet server could be damaged. [What happened](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.0.1).

| Model | Cards | Today |
|---|---|---|
| [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 4, 8, 12 | Text, tools, reasoning and DeepSeek's own drafter. On twelve cards pictures too, with `PICTURES=1`. Experts and word tables as published, attention and shared experts rounded to 8 and 5 bits. On eight cards the computer's memory holds what the cards cannot ([V-8 FP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4)). Four cards work the same way and are still being made faster |
| [Muse Glimmer 1.5 30B](crates/muse/README.md) | 1, 2, 4 | [PLI Labs NVFP4](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4) by default; on two or four cards also [BF16-INT8](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-BF16-INT8), the closest to Meta's original. Meta's drafter. Text, pictures, tools and structured output |
| [Qwen4-35B-A3B](docs/qwen4-run.md) | 4 | On four cards with 16 or 32 GB and NVLink. [RadixArk's NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) by default, or [PLI Labs' NVFP4](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4). Inco AI's drafter. Text, tools and reasoning, and pictures with `PICTURES=1` |
| [Mistral 5 Nano (NemoChonk 95B)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 4 | Answers right. Still slow |

[Version 5.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.1) · January 1, 2027 · Before it: [Version 5.0.2](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.0.2) · [Version 5.0.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.0.1) · [Version 5](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5) · [Version 4.1.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v4.1.1) · [Version 4.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v4.1) · [Version 4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/commit/9cdbe89b6404a3c82061090f5bd7124bf577c502) · [Run it](#run-it) · [Measurements](#how-fast)

## How fast

The figures for DeepSeek are from January 1, 2027, with version 5.1, those for Muse from December 30 and those for Qwen4 from December 31. With version 5.1 Muse runs as fast as before on one, two and four cards, and Qwen4 on four: we measured both beside version 5.0.2 on the same cards. We built version 5.1 from a fresh clone and started it with DeepSeek on twelve and on eight cards.

**DeepSeek reads pictures if you ask for it**, on twelve cards: `PICTURES=1` before `scripts/deepseek.sh`. On December 30, 2026, one experimental run on twelve 32 GB V100s (eight at 185 W, four at 200 W) got 42 of 45 picture questions and all nine follow-ups right. Median time to first text was 330 ms. Scans fell short at four of six against five required, so pictures are not on by themselves. [What it sees, and how](docs/deepseek-pictures.md).

**DeepSeek V4.1 Flash 1214 on twelve cards**, one chat, tokens a second:

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 3,886 | 445 | 208 | 0.26 s |
| 8K | 9,062 | 467 | 226 | 0.90 s |
| 32K | 13,950 | 421 | 227 | 2.35 s |
| 64K | 15,653 | 433 | 216 | 4.19 s |
| 128K | 16,474 | 373 | 222 | 7.96 s |
| 256K | 16,336 | 399 | 215 | 16.0 s |

Several chats of 32,768 tokens at once:

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 793 | 459 | 13,788 | 4.75 s |
| 3 | 1,081 | 616 | 13,711 | 7.17 s |
| 4 | 1,083 | 617 | 13,677 | 9.58 s |
| 8 | 1,340 | 995 | 13,604 | 19.3 s |

January 1, 2027, version 5.1, over HTTP: greedy, thinking off, prompts the server has never seen, 185 to 200 W a card; memory at 1,053 MHz on eight of the cards ([how](https://github.com/ProprietaryLegal/v100-memory-clock)), at the stock 877 MHz on four. [Every figure](docs/deepseek-bench.md).

**DeepSeek V4.1 Flash 1214 on eight cards**, every routed expert at DeepSeek's own 4 bits, one chat, tokens a second:

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 2,078 | 360 | 201 | 0.49 s |
| 8K | 5,885 | 360 | 213 | 1.39 s |
| 32K | 8,734 | 350 | 207 | 3.75 s |
| 64K | 8,929 | 354 | 194 | 7.34 s |
| 128K | 8,854 | 327 | 202 | 14.8 s |
| 256K | 8,565 | 338 | 196 | 30.6 s |

January 1, 2027, version 5.1, 185 W a card, memory at 1,053 MHz on four of the cards and at 877 MHz on four; the experts and the n-gram tables in the computer's memory, asked in the same way. How to run it, several chats, and how its answers were checked: [V-8 FP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4).

**Its answers, on public test sets:** HumanEval 98.2 %, HumanEval+ 93.3 %, MBPP 97.6 %, MBPP+ 83.3 %, GSM8K 96.2 %, MATH-500 97.0 %. Twelve cards, thinking on, temperature 0, eight questions at a time, December 29, 2026. [How it was tested](docs/deepseek-bench.md#public-test-sets).

**Muse Glimmer 1.5 30B with [PLI Labs NVFP4](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4)**

| Cards | Read 1K | 8K | 30K | Code | Prose | Legal text | Four chats | Next turn | Room |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,442 | 1,342 | 1,273 | 123 | 96 | 117 | 320 | 0.93 s | 558,912 |
| 2 | 2,650 | 2,480 | 2,349 | 238 | 184 | 224 | 579 | 0.51 s | 2,398,016 |
| 4 | 5,063 | 4,874 | 4,612 | 399 | 310 | 374 | 982 | 0.26 s | 2,807,680 |

Rates are tokens per second. Prompt lengths are approximate and include 151 cached tokens. The next turn adds about 900 tokens to a 30K chat. Room counts tokens across all chats with pictures enabled. Each rate and time is the median of two HTTP runs on December 30, 2026, with a 185 W limit per card. Memory ran at 877 MHz on one card and 1,053 MHz on two and four. [Test details and Meta's figures](crates/muse/README.md#http-measurements).

On [judge-final](crates/muse/README.md#how-close-to-the-original), mean next-token KL divergence from Meta's 16-bit original was 0.02121 nats with PLI Labs NVFP4 and 0.03360 with Meta's NVFP4. Set `WEIGHTS=maker` to use Meta's weights.

**Closer still, on two or four cards:** [PLI Labs BF16-INT8](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-BF16-INT8) keeps Meta's 16 bits everywhere but in the MLP layers, which have 8. Its divergence is 0.00024 nats (0.00028 with chats in 8 bits, as the script starts it), and it picks the original's next token 99.5 times in 100. Of 4,750 public test questions it answers 92.1 % right, the original 92.3 %. Two cards write code at 152 tokens a second and hold 3.6 million tokens of chats; four, each held to 16 GB, 259 and 1.0 million. `WEIGHTS=exact scripts/muse.sh 0 1`. [Figures](crates/muse/README.md#closest-to-the-original).

**[Qwen4-35B-A3B](docs/qwen4-run.md)** on four cards with NVLink, 16 GB used of each

| NVFP4 weights | Read 8K | 32K | 120K | Code | Prose | Legal text | Four chats | Four of code | Next turn | Room |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RadixArk | 19,598 | 20,226 | 19,389 | 663 | 539 | 589 | 1,409 | 1,227 | 0.09 s | 300,464 |
| PLI Labs | 19,636 | 20,217 | 19,396 | 657 | 539 | 557 | 1,429 | 1,146 | 0.09 s | 300,464 |

Tokens per second, the mean of two HTTP runs on December 31, 2026, for code in one chat of four. Four 32 GB V100s, each held to 16,144 MiB, 185 W a card, memory at 1,053 MHz. Writing starts in a chat of about 1,000 tokens at temperature 0. Four chats have about 8,000 tokens each and write prose, legal text, code and reasoning, or all of them code. The next turn adds about 900 tokens to a chat of 61,000. Room counts the tokens of all chats together; without the hold, 32 GB cards have room for 1,048,576. One chat can have 262,144.

## Run it

You need Linux on x86-64 with SSE4.2, Tesla V100 cards with 32 GB (16 GB are enough for Qwen4), NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13 and Rust with `rustup`. Muse wants 24 GB of free memory. Allow 45 GB of disk for one text pack on one or two cards, 50 GB for four cards and 60 GB with pictures. [Disk space per pack](crates/muse/README.md#files). Qwen4 wants 115 GB of disk and 28 GB of memory. DeepSeek needs Python 3.9 or later and 1.1 TB of disk to build its twelve-card pack. Allow another 45 GB to make a smaller cut.

## How much memory it needs

DeepSeek on four, eight or twelve cards can keep its n-gram tables in 203.07 GB of locked RAM or read from NVMe with 6.42 GB of table data and buffers. The answers are the same either way. From a drive they come more slowly: with one NVMe, eight cards read 128,000 tokens at 1,214 a second and twelve at 1,313, and a slow drive only makes the wait longer. Run `honeypot check PACK --engram auto` for the host totals, including experts and staging. See [measurements and settings](docs/deepseek-engram.md).

On four and eight cards the processor helps to read and to write. Small rounding differences can change an answer even at temperature zero. Use `OPTIONS="--processor off"` to keep expert calculations on the cards. See [how groups of tokens are read](crates/deepseek/README.md#four-and-eight-cards-read-a-long-prompt-in-groups).

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine.git honeypot
cd honeypot
scripts/muse.sh 0                # PLI Labs NVFP4 on one card
scripts/muse.sh 0 1              # two linked by NVLink
WEIGHTS=maker scripts/muse.sh 0  # Meta's NVFP4 on the same card
scripts/muse.sh 0 1 2 3          # four linked by NVLink
PICTURES=1 scripts/muse.sh 0     # include the picture encoder
WEIGHTS=exact scripts/muse.sh 0 1  # Muse as near to Meta's original as two cards hold
scripts/qwen4.sh 0 1 2 3         # Qwen4 on four cards with 16 or 32 GB, linked by NVLink
read -r -a cards -p "Enter four, eight or twelve space-separated nvidia-smi indices, four per NVLink board > "
scripts/deepseek.sh "${cards[@]}"   # Add PICTURES=1 for pictures on twelve cards
```

Choose one launch command. The script downloads the weights (about 19 GB for Muse, 41 GB with `WEIGHTS=exact`, 49 GB for Qwen4, 510 GB for DeepSeek), checks each file, builds the engine, packs the model and starts the server. Muse keeps the two sets of weights and their packs separate. Both use Meta's drafter. See [the Muse guide](crates/muse/README.md) for the files, licence and tests.

In another window, ask the server a question.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Why is the sky blue? One sentence."}]}'
```

**On a busy machine**, where other programs keep every processor at work, let the server's threads go first: type `sudo prlimit --pid $$ --rtprio=1:1` in the shell before you start it, or put `LimitRTPRIO=1` into the unit of a service. Beside 16 busy programs on 8 processors, four chats of Muse on four V100s together wrote 1,150 tokens a second with it and 520 without.

To pack Muse by hand, set `MODEL` and `DRAFTER` to the two [download folders](crates/muse/README.md#files).

```bash
./build.sh out                                                # the program and the packer, in out/release
kernels/build.sh out/release/kernels                          # the kernels; CUDA=... names the toolkit
mkdir -p packs
out/release/pack build "$MODEL" packs/muse 1 "$(nproc)" "$DRAFTER"  # one file per card
out/release/honeypot check packs/muse                         # does it fit, are its rounds in order? Needs no card
out/release/honeypot serve packs/muse --card 0000:1A:00.0     # the card as nvidia-smi --query-gpu=pci.bus_id names it, once for each card
```

How the other models are packed stands with each: [DeepSeek](crates/deepseek/README.md), [Qwen4](crates/qwen4/README.md), [Mistral 5 Nano](crates/nano/README.md).

`honeypot` alone lists what else it can do. It says *words* where others say tokens. No V100 at hand? `--card paper` runs a one-card Muse text pack slowly on the CPU with drafts off. [Using it over HTTP](docs/http.md).

## How it works

- **One engine, all models.** A model is a *pack* (one file a card) and a *family* (the part that says which layers come in which order). Everything else exists once: the web door, the scheduler, the store of chats, the drafts, the drawing of words, the links between cards.
- **A chat does not feel its neighbours.** In a round of up to 64 rows a Muse word and its chain of guesses give the same bits alone or beside other chats. Last digits change where a prompt is cut another way, guesses branch, or other cards share the model; the words change only where two of them score almost alike.
- **A round checks the surest guesses of all chats, not so many of each.** The drafter knows the dice with which the model will draw, so its guesses hit more often at a temperature, and the drawn words still follow the model's own law exactly.
- **Chats share what they have in common.** A repeated beginning is read once. With `--host-room`, a finished chat can rest in the computer's memory and come back in a moment; not yet for DeepSeek.
- **The cards exchange results directly.** A single card program can multiply the weights and send the result to its neighbours. On four and eight cards DeepSeek also fetches expert weights from host memory.
- **It says what went wrong.** The first fault ends the program with the card, the place and the reason. There are no silent retries.

## Limits

- For the V100 only. The kernels run on an RTX 3090 too, for tests, but not fast.
- Two or four cards that share one model need NVLink between them. Without it each card holds the whole of Muse, and one server spreads the chats over them (`CARDS_EACH=1 scripts/muse.sh 0 1`). DeepSeek's boards talk over PCIe.
- `scripts/deepseek.sh` asks once on first use and saves the choice beside the pack. Override with `ENGRAM=memory`, `ENGRAM=drive` or `ENGRAM=auto`. Without a saved choice or terminal, it uses auto.
- Four or eight cards keep 288.78 GB of experts in host RAM and use links into the twelve-card pack. Keep it in place.
- The launcher defaults to eight chats on twelve cards, three on eight cards and one on four cards.
- Muse in 4 bits and DeepSeek need cards with 32 GB. Qwen4 and Muse BF16-INT8 were run on 32 GB cards held to 16 GB. We have not tried 16 GB cards themselves, a V100S, or anybody else's machine.
- By default it listens on loopback. `--host` changes the bind address. No login unless you set `HONEYPOT_API_KEY` or pass `--api-key KEY`. No TLS.
- The public test scores above cover DeepSeek. We check the first eight layers of Muse with Meta’s weights against Meta’s decoder, DeepSeek's packed weights against its makers' code through all forty layers on a short prompt, and compare sample continuations with recorded runs.

## Read on

| Page | For |
|---|---|
| [How it is built](docs/DESIGN.md) | the parts and the seams between them |
| [Using it over HTTP](docs/http.md) | every route and option, and what is refused |
| [The V100 for programmers](docs/v100/README.md) | what we know about the chip, its memory, NVLink and PCIe, with sources |
| [The pack file](docs/formats.md), [drafts](docs/drafts.md), [drawing words](docs/draw.md), [links between cards](docs/links.md), [pictures](docs/images.md), [structured output](docs/grammar.md) | the parts one by one |
| [AGENTS.md](AGENTS.md) | the rules for whoever works on it, person or model |

The V100 builds we serve today, each with its own page, are on [our GitHub page](https://github.com/ProprietaryLegal).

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
