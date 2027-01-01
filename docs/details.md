# The engine in detail

[Back to the front page](../README.md) · [Models](#models) · [Then and now](#then-and-now) · [How fast](#how-fast) · [Run it](#run-it) · [How much memory it needs](#how-much-memory-it-needs) · [By hand](#by-hand) · [How it works](#how-it-works) · [Limits](#limits) · [Read on](#read-on)

One program, `honeypot`. A model is a file for each card; the program looks into it and knows what to do. It answers over the OpenAI and the Anthropic protocol. The card programs are CUDA kernels for the V100, most of them our own; [the credits](../README.md#credits) name what comes from others. Serving on cards needs the NVIDIA driver, the built kernels and NVIDIA's cuBLASLt from the CUDA 12.8 toolkit (`libcublasLt.so.12`). It uses no Python, PyTorch or third-party Rust crates.

## Models

**It is young: begun on December 28, 2026.** DeepSeek, Muse Glimmer and Qwen4 run well today. The other models follow one by one.

| Model | Cards | Today |
|---|---|---|
| [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 4, 8, 12 | Text, tools, reasoning and DeepSeek's own drafter. On twelve cards pictures too, with `PICTURES=1`. Experts and word tables as published, attention and shared experts rounded to 8 and 5 bits. On eight cards the computer's memory holds what the cards cannot ([V-8 FP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4)). Four cards work the same way and are still being made faster |
| [Muse Glimmer 1.5 30B](../crates/muse/README.md) | 1, 2, 4 | [PLI Labs NVFP4](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4) by default; on two or four cards also [BF16-INT8](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-BF16-INT8), the closest to Meta's original. Meta's drafter. Text, pictures, tools and structured output |
| [Qwen4-35B-A3B](qwen4-run.md) | 1, 4 | On one card with 32 GB, or on four with 16 or 32 GB and NVLink. [RadixArk's NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) by default, or [PLI Labs' NVFP4](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4). Inco AI's drafter. Text, tools and reasoning; on four cards pictures too, with `PICTURES=1` |
| [Mistral 5 Nano (NemoChonk 95B)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 4 | Answers right. Still slow |

[Version 5.2](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.2) · January 1, 2027 · Before it: [Version 5.1.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.1.1), the same program as [Version 5.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.1) · [Version 5.0.2](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.0.2) · [Version 5.0.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.0.1) · [Version 5](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5) · [Version 4.1.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v4.1.1) · [Version 4.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v4.1) · [Version 4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/commit/9cdbe89b6404a3c82061090f5bd7124bf577c502)

## Then and now

Then is what each model's page said on December 28, 2026, at the hour of our last Reddit post; none of them ran on this engine yet. Now is this engine. The same cards and the same kind of questions; tokens a second.

| | DeepSeek, 12 cards | Qwen4, 4 cards | Muse, 4 cards |
|---|---:|---:|---:|
| Reads a long prompt | 10,652 → 16,474 | 16,660 → 19,389 | 4,602 → 4,612 |
| Writes code, one chat | 356 → 467 | 541 → 663 | 380 → 399 |
| Four chats together | 604 → 1,083 | 1,099 → 1,409 | 671 → 982 |
| First word of a next turn | 0.45 → 0.33 s | 0.15 → 0.09 s | 0.31 → 0.26 s |
| Measured | December 27 → January 1 | December 27 → 31 | December 28 → 30 |
| Power a card | 185 W on eight, 200 W on four, both times | 185 W both times | 200 → 185 W |
| All of it | [V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/main/docs/details.md#then-and-now) | [V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/main/docs/details.md#then-and-now) | [V-1 to V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-1-to-V-4-Muse-Glimmer-1.5-30B-NVFP4-1-to-4x32GB/blob/main/docs/details.md#then-and-now) |

## How fast

The figures for DeepSeek are from January 1, 2027, with version 5.1, those for Muse from December 30, and those for Qwen4 from December 31 on four cards and from January 1, with version 5.2, on one. With version 5.1 Muse runs as fast as before on one, two and four cards: we measured it beside version 5.0.2 on the same cards. We built version 5.2 from a fresh clone and started it with Qwen4 on one and on four cards.

**DeepSeek reads pictures if you ask for it**, on twelve cards: `PICTURES=1` before `scripts/deepseek.sh`. On December 30, 2026, one experimental run on twelve 32 GB V100s (eight at 185 W, four at 200 W) got 42 of 45 picture questions and all nine follow-ups right. Median time to first text was 330 ms. Scans fell short at four of six against five required, so pictures are not on by themselves. [What it sees, and how](deepseek-pictures.md).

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

January 1, 2027, version 5.1, over HTTP: greedy, thinking off, prompts the server has never seen, 185 to 200 W a card; memory at 1,053 MHz on eight of the cards ([how](https://github.com/ProprietaryLegal/v100-memory-clock)), at the stock 877 MHz on four. [Every figure](deepseek-bench.md).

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

**Its answers, on public test sets:** HumanEval 98.2 %, HumanEval+ 93.3 %, MBPP 97.6 %, MBPP+ 83.3 %, GSM8K 96.2 %, MATH-500 97.0 %. Twelve cards, thinking on, temperature 0, eight questions at a time, December 29, 2026. [How it was tested](deepseek-bench.md#public-test-sets).

**Muse Glimmer 1.5 30B with [PLI Labs NVFP4](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4)**

| Cards | Read 1K | 8K | 30K | Code | Prose | Legal text | Four chats | Next turn | Room |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,442 | 1,342 | 1,273 | 123 | 96 | 117 | 320 | 0.93 s | 558,912 |
| 2 | 2,650 | 2,480 | 2,349 | 238 | 184 | 224 | 579 | 0.51 s | 2,398,016 |
| 4 | 5,063 | 4,874 | 4,612 | 399 | 310 | 374 | 982 | 0.26 s | 2,807,680 |

Rates are tokens per second. Prompt lengths are approximate and include 151 cached tokens. The next turn adds about 900 tokens to a 30K chat. Room counts tokens across all chats with pictures enabled. Each rate and time is the median of two HTTP runs on December 30, 2026, with a 185 W limit per card. Memory ran at 877 MHz on one card and 1,053 MHz on two and four. [Test details and Meta's figures](../crates/muse/README.md#http-measurements).

On [judge-final](../crates/muse/README.md#how-close-to-the-original), mean next-token KL divergence from Meta's 16-bit original was 0.02121 nats with PLI Labs NVFP4 and 0.03360 with Meta's NVFP4. Set `WEIGHTS=maker` to use Meta's weights.

**Closer still, on two or four cards:** [PLI Labs BF16-INT8](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-BF16-INT8) keeps Meta's 16 bits everywhere but in the MLP layers, which have 8. Its divergence is 0.00024 nats (0.00028 with chats in 8 bits, as the script starts it), and it picks the original's next token 99.5 times in 100. Of 4,750 public test questions it answers 92.1 % right, the original 92.3 %. Two cards write code at 152 tokens a second and hold 3.6 million tokens of chats; four, each held to 16 GB, 259 and 1.0 million. `WEIGHTS=exact scripts/muse.sh 0 1`. [Figures](../crates/muse/README.md#closest-to-the-original).

**[Qwen4-35B-A3B](qwen4-run.md)** on four cards with NVLink, 16 GB used of each, and on one card with 32 GB

| NVFP4 weights | Cards | Read 8K | 32K | 120K | Code | Prose | Legal text | Four chats | Four of code | Next turn | Room |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RadixArk | 4 | 19,598 | 20,226 | 19,389 | 663 | 539 | 589 | 1,409 | 1,227 | 0.09 s | 296,816 |
| PLI Labs | 4 | 19,636 | 20,217 | 19,396 | 657 | 539 | 557 | 1,429 | 1,146 | 0.09 s | 296,816 |
| RadixArk | 1 | 6,851 | 6,803 | 6,536 | 288 | 230 | 246 | 579 | 480 | 0.19 s | 268,640 |

Tokens per second. Four cards: the mean of two HTTP runs on December 31, 2026 (of four for code in one chat); 32 GB V100s, each held to 16,144 MiB, 185 W a card, memory at 1,053 MHz. One card: the mean of two HTTP runs on January 1, 2027, 200 W, memory at 1,053 MHz. Writing starts in a chat of about 1,000 tokens at temperature 0. Four chats have about 8,000 tokens each and write prose, legal text, code and reasoning, or all of them code. The next turn adds about 1,000 tokens to a chat of 61,000. Room counts the tokens of all chats together; without the hold, four 32 GB cards have room for 1,048,576. One chat can have 262,144.

On one card the attention, the shared experts and the small mixing layers, which the NVFP4 weights leave in 16 bits, are kept in 12. That makes room for those 262,144 tokens. HumanEval with thinking off: 93.3 %, HumanEval+ 89.6 %; with all 16 bits 93.9 and 89.6 %. `HONEYPOT_QWEN_TWELVE=0 OPTIONS='--longest 230000' scripts/qwen4.sh 0` keeps all 16 bits, with room for about 233,400 tokens.

## Run it

You need Linux on x86-64 with SSE4.2, Tesla V100 cards with 32 GB (16 GB are enough for Qwen4 on four cards), NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13 and Rust with `rustup`. Muse wants 24 GB of free memory. Allow 45 GB of disk for one text pack on one or two cards, 50 GB for four cards and 60 GB with pictures. [Disk space per pack](../crates/muse/README.md#files). Qwen4 wants 115 GB of disk (100 GB for one card) and 28 GB of memory. DeepSeek needs Python 3.9 or later and 1.1 TB of disk to build its twelve-card pack. Allow another 45 GB to make a smaller cut.

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine.git honeypot
cd honeypot
scripts/muse.sh 0                # PLI Labs NVFP4 on one card
scripts/muse.sh 0 1              # two linked by NVLink
WEIGHTS=maker scripts/muse.sh 0  # Meta's NVFP4 on the same card
scripts/muse.sh 0 1 2 3          # four linked by NVLink
PICTURES=1 scripts/muse.sh 0     # include the picture encoder
WEIGHTS=exact scripts/muse.sh 0 1  # Muse as near to Meta's original as two cards hold
scripts/qwen4.sh 0               # Qwen4 on one card with 32 GB
scripts/qwen4.sh 0 1 2 3         # Qwen4 on four cards with 16 or 32 GB, linked by NVLink
read -r -a cards -p "Enter four, eight or twelve space-separated nvidia-smi indices, four per NVLink board > "
scripts/deepseek.sh "${cards[@]}"   # Add PICTURES=1 for pictures on twelve cards
```

Choose one launch command. The script downloads the weights (about 19 GB for Muse, 41 GB with `WEIGHTS=exact`, 49 GB for Qwen4, 510 GB for DeepSeek), checks each file, builds the engine, packs the model and starts the server. Muse keeps the two sets of weights and their packs separate. Both use Meta's drafter. See [the Muse guide](../crates/muse/README.md) for the files, licence and tests.

In another window, ask the server a question.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Why is the sky blue? One sentence."}]}'
```

**On a busy machine**, where other programs keep every processor at work, let the server's threads go first: type `sudo prlimit --pid $$ --rtprio=1:1` in the shell before you start it, or put `LimitRTPRIO=1` into the unit of a service. Beside 16 busy programs on 8 processors, four chats of Muse on four V100s together wrote 1,150 tokens a second with it and 520 without.

## How much memory it needs

DeepSeek on four, eight or twelve cards can keep its n-gram tables in 203.07 GB of locked RAM or read from NVMe with 6.42 GB of table data and buffers. The answers are the same either way. From a drive they come more slowly: with one NVMe, eight cards read 128,000 tokens at 1,214 a second and twelve at 1,313, and a slow drive only makes the wait longer. Run `honeypot check PACK --engram auto` for the host totals, including experts and staging. See [measurements and settings](deepseek-engram.md).

On four and eight cards the processor helps to read and to write. Small rounding differences can change an answer even at temperature zero. Use `OPTIONS="--processor off"` to keep expert calculations on the cards. See [how groups of tokens are read](../crates/deepseek/README.md#four-and-eight-cards-read-a-long-prompt-in-groups).

## By hand

To pack Muse by hand, set `MODEL` and `DRAFTER` to the two [download folders](../crates/muse/README.md#files).

```bash
./build.sh out                                                # the program and the packer, in out/release
kernels/build.sh out/release/kernels                          # the kernels; CUDA=... names the toolkit
mkdir -p packs
out/release/pack build "$MODEL" packs/muse 1 "$(nproc)" "$DRAFTER"  # one file per card
out/release/honeypot check packs/muse                         # does it fit, are its rounds in order? Needs no card
out/release/honeypot serve packs/muse --card 0000:1A:00.0     # the card as nvidia-smi --query-gpu=pci.bus_id names it, once for each card
```

How the other models are packed stands with each: [DeepSeek](../crates/deepseek/README.md), [Qwen4](../crates/qwen4/README.md), [Mistral 5 Nano](../crates/nano/README.md).

`honeypot` alone lists what else it can do. It says *words* where others say tokens. No V100 at hand? `--card paper` runs a one-card Muse text pack slowly on the CPU with drafts off. [Using it over HTTP](http.md).

## How it works

- **One engine, all models.** A model is a *pack* (one file a card) and a *family* (the part that says which layers come in which order). Everything else exists once: the web door, the scheduler, the store of chats, the drafts, the drawing of words, the links between cards.
- **A chat does not feel its neighbours.** In a round of up to 64 rows a Muse word and its chain of guesses give the same bits alone or beside other chats. Last digits change where a prompt is cut another way, guesses branch, or other cards share the model; the words change only where two of them score almost alike.
- **A round checks the surest guesses of all chats, not so many of each.** The drafter knows the dice with which the model will draw, so its guesses hit more often at a temperature, and the drawn words still follow the model's own law exactly.
- **Chats share what they have in common.** A repeated beginning is read once; with Qwen4 also when many people ask about one long text at the same time. With `--host-room`, a finished chat can rest in the computer's memory and come back in a moment; not yet for DeepSeek.
- **The cards exchange results directly.** A single card program can multiply the weights and send the result to its neighbours. On four and eight cards DeepSeek also fetches expert weights from host memory.
- **It says what went wrong.** The first fault ends the program with the card, the place and the reason. There are no silent retries.

## Limits

- For the V100 only. The kernels run on an RTX 3090 too, for tests, but not fast.
- Two or four cards that share one model need NVLink between them. Without it each card holds the whole of Muse, and one server spreads the chats over them (`CARDS_EACH=1 scripts/muse.sh 0 1`). DeepSeek's boards talk over PCIe.
- `scripts/deepseek.sh` asks once on first use and saves the choice beside the pack. Override with `ENGRAM=memory`, `ENGRAM=drive` or `ENGRAM=auto`. Without a saved choice or terminal, it uses auto.
- Four or eight cards keep 288.78 GB of experts in host RAM and use links into the twelve-card pack. Keep it in place.
- The launcher defaults to eight chats on twelve cards, three on eight cards and one on four cards.
- Muse in 4 bits, DeepSeek, and Qwen4 on one card need cards with 32 GB. Qwen4 on four cards and Muse BF16-INT8 were run on 32 GB cards held to 16 GB. We have not tried 16 GB cards themselves, a V100S, or anybody else's machine.
- By default it listens on loopback. `--host` changes the bind address. No login unless you set `HONEYPOT_API_KEY` or pass `--api-key KEY`. No TLS.
- The public test scores above cover DeepSeek. We check the first eight layers of Muse with Meta’s weights against Meta’s decoder, DeepSeek's packed weights against its makers' code through all forty layers on a short prompt, and compare sample continuations with recorded runs.

## Read on

| Page | For |
|---|---|
| [How it is built](DESIGN.md) | the parts and the seams between them |
| [Using it over HTTP](http.md) | every route and option, and what is refused |
| [The V100 for programmers](v100/README.md) | what we know about the chip, its memory, NVLink and PCIe, with sources |
| [The pack file](formats.md), [drafts](drafts.md), [drawing words](draw.md), [links between cards](links.md), [pictures](images.md), [structured output](grammar.md) | the parts one by one |
| [AGENTS.md](../AGENTS.md) | the rules for whoever works on it, person or model |

The V100 builds we serve today, each with its own page, are on [our GitHub page](https://github.com/ProprietaryLegal).
