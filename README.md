# V100 Megaspeed Honeypot engine

![V100 Megaspeed Honeypot engine: one program in Rust serves every model on Tesla V100 cards from 2018](docs/img/banner.png)

**One serving engine for all our models on Tesla V100 cards from 2018, written in Rust and CUDA** · Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

One program, `honeypot`. A model is a file for each card; the program looks into it and knows what to do. It answers over the OpenAI and the Anthropic protocol. The card programs are CUDA kernels for the V100, most of them our own; [CREDITS.md](CREDITS.md) names what comes from others. Serving on cards needs the NVIDIA driver, the built kernels and NVIDIA's cuBLASLt from the CUDA 12.8 toolkit (`libcublasLt.so.12`). It uses no Python, PyTorch or third-party Rust crates.

**It is young: begun on December 28, 2026.** DeepSeek and Muse Glimmer run well today. The other models follow one by one.

| Model | Cards | Today |
|---|---|---|
| [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 4, 8, 12 | Text, tools, reasoning and DeepSeek's own drafter. Experts and word tables as published, attention and shared experts rounded to 8 and 5 bits. Four and eight cards use host memory and are still in work |
| [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | 1, 2, 4 | Runs: text, pictures, tools, structured output, Meta's drafter |
| [Qwen4-35B-A3B](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 1, 4 | Answers right, with a drafter too. Its kernels are still being made faster |
| [Mistral 5 Nano (NemoChonk 95B)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 4 | Answers right. Still slow |

Version 4 · [Version 3](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/commit/1ea1fb4e15f24a80070bd6e2146b3f5c2cf81250) · December 30, 2026 · [Run it](#run-it) · [Measurements](#how-fast)

## How fast

These measurements are from December 29, before version 4. The December 30 checks from a fresh clone cover Muse on one, two and four cards, Qwen4 and Nano on four, and DeepSeek text on four, eight and twelve. They exclude one-card Qwen4.

**DeepSeek pictures are out of this release.** In one run on December 30 on twelve 32 GB V100s at 185 to 200 W, DeepSeek answered 42 of 45 picture questions correctly. It read four of six scanned pages correctly. We required five.

**DeepSeek V4.1 Flash 1214 on twelve cards**, one chat, tokens a second:

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 3,704 | 428 | 198 | 0.28 s |
| 8K | 8,649 | 446 | 216 | 0.95 s |
| 32K | 12,963 | 405 | 217 | 2.53 s |
| 64K | 14,502 | 418 | 207 | 4.52 s |
| 128K | 15,239 | 360 | 213 | 8.60 s |
| 256K | 15,227 | 387 | 208 | 17.2 s |

Several chats of 32,768 tokens at once:

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 763 | 439 | 12,859 | 5.09 s |
| 3 | 999 | 566 | 12,837 | 7.65 s |
| 4 | 998 | 566 | 12,807 | 10.2 s |
| 8 | 999 | 567 | 12,737 | 20.6 s |

Greedy, thinking off, prompts the server has never seen, over HTTP, 185 to 200 W a card; memory at 1,053 MHz on eight of the cards ([how](https://github.com/ProprietaryLegal/v100-memory-clock)), at the stock 877 MHz on four. [Every figure](docs/deepseek-bench.md).

**Its answers, on public test sets:** HumanEval 98.2 %, HumanEval+ 93.3 %, MBPP 97.6 %, MBPP+ 83.3 %, GSM8K 96.2 %, MATH-500 97.0 %. Twelve cards, thinking on, temperature 0, eight questions at a time, December 29, 2026. [How it was tested](docs/deepseek-bench.md#public-test-sets).

**Muse Glimmer 1.5 30B**, tokens a second:

| Cards | Reads 1,000 | 8,000 | 30,000 | Writes code | Writes prose | Several chats | Next turn of 900 | Room for chats |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,384 | 1,265 | 1,196 | 115 | 84 | 293 (4 chats) | 0.98 s | 792,336 |
| 2 | 2,607 | 2,462 | 2,339 | 250 | 164 | 943 (16 chats) | 0.52 s | 2,740,272 |
| 4 | 5,029 | 4,865 | 4,600 | 403 | 281 | 1,505 (16 chats) | 0.27 s | 3,155,184 |

Writing: one chat of about 1,000 tokens, temperature 0. Several chats: 4,000 tokens in each, prose, law, code and reasoning by turns, all together. Over HTTP, 185 W a card, memory at the stock 877 MHz on one card and at 1,053 MHz on two and four, December 29, 2026; the middle of two runs, on four cards one run. [`tools/bench`](tools/bench/README.md) repeats it.

## Run it

You need Linux on x86-64 with SSE4.2, Tesla V100 cards with 32 GB, NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13 and Rust with `rustup`. Muse wants 24 GB of free memory and 45 GB of disk. DeepSeek on twelve cards wants 256 GB of memory, leave to lock it (`ulimit -l unlimited`), 1.1 TB of disk and Python 3.9 or later.

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine.git honeypot
cd honeypot
scripts/muse.sh 0              # one card: number 0 of nvidia-smi
scripts/muse.sh 0 1 2 3        # or four, or two, linked by NVLink
PICTURES=1 scripts/muse.sh 0   # with the part that reads pictures: it is left out unless you ask for it
read -r -a cards -p "Enter twelve space-separated nvidia-smi indices, four per NVLink board > "
scripts/deepseek.sh "${cards[@]}"
```

A script builds the engine, fetches the makers' weights (19 GB for Muse, 510 GB for DeepSeek), checks every file, packs them for the cards and starts the server. Then, in another window:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Why is the sky blue? One sentence."}]}'
```

**On a busy machine**, where other programs keep every processor at work, let the server's threads go first: type `sudo prlimit --pid $$ --rtprio=1:1` in the shell before you start it, or put `LimitRTPRIO=1` into the unit of a service. Beside 16 busy programs on 8 processors, four chats of Muse on four V100s together wrote 1,150 tokens a second with it and 520 without.

The same step by step, for Muse:

```bash
./build.sh out                                                # the program and the packer, in out/release
kernels/build.sh out/release/kernels                          # the kernels; CUDA=... names the toolkit
mkdir -p packs
out/release/pack build WEIGHTS packs/muse 1 "$(nproc)" DRAFTER  # Meta's weights and drafter become one file a card (here for one card)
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
- `scripts/deepseek.sh` makes the twelve-card text pack. The server locks 203 GB of word tables in host memory.
- For four or eight cards, follow the packing steps in `crates/deepseek/README.md` and keep the twelve-card pack in place. The server also keeps the experts in host memory. Allow an estimated 491.54 GB for the weights alone, plus room for the server and operating system.
- `scripts/deepseek.sh` starts with eight chats of up to 524,288 tokens. One of 478,156 tokens was read in 33.3 s.
- Muse and DeepSeek need cards with 32 GB. We have not tried 16 GB cards, a V100S, or anybody else's machine.
- By default it listens on loopback. `--host` changes the bind address. No login unless you set `HONEYPOT_API_KEY` or pass `--api-key KEY`. No TLS.
- Only DeepSeek has been through public test sets on this engine, not yet the other models. We check Muse against Meta's decoder on the first eight layers, DeepSeek's packed weights against its makers' code through all forty layers on a short prompt, and compare sample continuations with recorded runs.

## Read on

| Page | For |
|---|---|
| [How it is built](docs/DESIGN.md) | the parts and the seams between them |
| [Using it over HTTP](docs/http.md) | every route and option, and what is refused |
| [The V100 for programmers](docs/v100/README.md) | what we know about the chip, its memory, NVLink and PCIe, with sources |
| [The pack file](docs/formats.md), [drafts](docs/drafts.md), [drawing words](docs/draw.md), [links between cards](docs/links.md), [pictures](docs/images.md), [structured output](docs/grammar.md) | the parts one by one |
| [AGENTS.md](AGENTS.md) | the rules for whoever works on it, person or model |

The V100 builds we serve today, each with its own page, are on [our GitHub page](https://github.com/ProprietaryLegal).

## With thanks to

- **[1Cat](https://github.com/1CatAI).** 1Cat-vLLM and 1CatRT showed that a V100 can serve today's models, and wrote many of the first kernels for it. We studied their Rust and CUDA code and took over parts of it as of December 20, 2026, its last day under Apache-2.0. [CREDITS.md](CREDITS.md) names every file.
- **[vLLM](https://github.com/vllm-project/vllm)**, the server most others grew out of.
- **[Basalt](https://github.com/jesdga95/basalt) and Lapilli**, for ideas about kernels and about one engine for all models.
- **v100-skinny**, for the grouped expert kernels ([NOTICE](NOTICE)).

## License

[Apache License 2.0](LICENSE). Parts from others keep their notices: [NOTICE](NOTICE), [CREDITS.md](CREDITS.md). The models are their makers', each under its own licence.
