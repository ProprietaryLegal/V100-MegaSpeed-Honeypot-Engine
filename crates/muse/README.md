# Muse Glimmer 1.5 30B on V100

[PLI Labs NVFP4](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4) is the default. PLI Labs rounded the language weights from [Meta's 16-bit original](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) so the V100 can recover scales for supported matrices from the four-bit values and [one extra byte per row](../../docs/formats.md). The picture encoder and [drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) come from Meta.

## Run it

From the [repository root](../../README.md#run-it), choose one command. Use 32 GB cards with NVLink when they share the model.

```bash
scripts/muse.sh 0
scripts/muse.sh 0 1
scripts/muse.sh 0 1 2 3
WEIGHTS=maker scripts/muse.sh 0    # Meta's NVFP4
PICTURES=1 scripts/muse.sh 0       # include the picture encoder
WEIGHTS=exact scripts/muse.sh 0 1  # Meta's 16 bits but for the MLP layers
```

The server listens on `127.0.0.1:8000`. [Send a request](../../docs/http.md). Stop the server with Ctrl+C before switching weights on the same cards. `WEIGHTS=pli` selects the default explicitly. Set `CARDS_EACH=1` to serve independent copies on unlinked cards.

## Closest to the original

[PLI Labs BF16-INT8](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-BF16-INT8) keeps Meta's 16 bits in attention, word table, output head and picture encoder and has 8 bits in the MLP layers. It wants two cards with 32 GB or four that share it, and picks the original's next token 99.5 times in 100. `WEIGHTS=exact` selects it and keeps chats in 8 bits as well (`--cache 8`). The word table and the picture encoder lie once in the computer's memory, 6.5 GB. `OPTIONS="--host-room 115000000000"` lets finished chats rest there too.

| Cards | Read 1K | 8K | 30K | Code | Prose | Four chats | Room | One chat |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2,128 | 2,181 | 2,064 | 152 | 101 | 366 | 3,604,848 | 1,048,576 |
| 4 | 3,217 | 3,618 | 3,475 | 259 | 178 | 597 | 984,256 | 984,256 |

Measured over HTTP on December 30, 2026, 200 W a card, memory at 1,053 MHz, as [below](#http-measurements); code and prose are the middle of 14 and 8 runs. On four cards each was held to 16,056,000,000 bytes (`--room`), about what a card with 16 GB has free. We have not tried cards with 16 GB themselves.

## Files

The launcher pins the downloads and checks the SHA-256 sums before packing. It prints the repository and revision even on a warm start. Both choices share `weights/muse-drafter`. The paths below are relative to `HONEYPOT_HOME`, which defaults to `out`. Allow about 20 GB for a model and drafter together. Add the space below for each pack you keep. These estimates include room for the headers and file rounding.

| Cards per copy | Text | With pictures |
|---:|---:|---:|
| 1 | 20 GB | 22 GB |
| 2 | 20 GB | 26 GB |
| 4 | 23 GB | 34 GB |

`WEIGHTS=exact` takes 42 GB for the model and the drafter, and 38 GB for a text pack on two cards or 44 GB on four (46 and 60 GB with pictures).

Each card holds its own picture encoder when enabled. Unset `PICTURES` for text alone. Any nonempty value, even `0`, includes the encoder. Independent copies with the same number of cards can share a pack.

| Choice | Model folder | Pack for two cards | Checksums |
|---|---|---|---|
| PLI Labs | `weights/muse-pli` | `packs/muse-pli-2` | [PLI Labs](../../config/muse-pli.sha256) |
| [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | `weights/muse` | `packs/muse-2` | [Meta](../../config/muse.sha256) |
| [PLI Labs BF16-INT8](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-BF16-INT8) | `weights/muse-exact` | `packs/muse-exact-2` | [PLI Labs](../../config/muse-exact.sha256) |

The final number is the number of cards per copy. Packs with pictures add `-pictures`. Switching weights leaves existing packs in place. For manual packing use the model folder as `MODEL` and the shared [drafter](../../config/muse-drafter.sha256) folder as `DRAFTER`.

## How close to the original

In [PLI Labs' judge-final test](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4#how-close-it-is), both sets of weights saw the same text. The test compared their next-token probabilities with Meta's BF16 original on 139 sequences of 2,048 tokens held out from fitting. They included 72 passages and 67 rows of model answers. The judge scored 239,152 positions, counting only the model's side of conversations. The judge ran on an RTX 3090 with FP16 inputs and FP32 accumulation. Neither set used four-bit activations.

| NVFP4 weights | Mean KL divergence in nats ↓ | Same top next-token prediction as the original |
|---|---:|---:|
| PLI Labs | 0.02121 | 95.48% |
| Meta | 0.03360 | 94.35% |

PLI Labs NVFP4 reduced mean KL divergence by 36.9% relative to Meta's NVFP4. This measures how closely the model follows the original's next-token probabilities.

Answer accuracy is a separate test. On [4,750 public questions](https://huggingface.co/ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4#how-it-does-on-public-tests), PLI Labs NVFP4 answered 4,343 correctly (91.4%) and Meta's NVFP4 answered 4,359 correctly (91.8%). Both ran on [engine 1ea1fb4e](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/commit/1ea1fb4e15f24a80070bd6e2146b3f5c2cf81250) on four V100s at temperature 0 with `xhigh` reasoning effort and a limit of 32,768 tokens per answer.

## HTTP measurements

| Cards | NVFP4 | Read 1K | 8K | 30K | Code | Prose | Legal text | Four chats | Next turn | Room |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | PLI Labs | 1,442 | 1,342 | 1,273 | 123 | 96 | 117 | 320 | 0.93 s | 558,912 |
| 1 | Meta | 1,438 | 1,339 | 1,271 | 126 | 85 | 108 | 313 | 0.93 s | 559,216 |
| 2 | PLI Labs | 2,650 | 2,480 | 2,349 | 238 | 184 | 224 | 579 | 0.51 s | 2,398,016 |
| 2 | Meta | 2,665 | 2,484 | 2,352 | 241 | 168 | 203 | 569 | 0.51 s | 2,398,336 |
| 4 | PLI Labs | 5,063 | 4,874 | 4,612 | 399 | 310 | 374 | 982 | 0.26 s | 2,807,680 |
| 4 | Meta | 5,042 | 4,869 | 4,614 | 425 | 287 | 351 | 929 | 0.26 s | 2,807,680 |

We ran both sets of weights on the same engine and cards on December 30, 2026. Each run started a fresh server with Meta's drafter and the picture encoder loaded. We sent text over HTTP. Meta went first in the first pair and PLI Labs went first in the second. The second pair reversed the order of the tests, too. Each rate and time is the median of two complete runs per setting. We excluded a partial one-card PLI run after the hardware monitor timed out following its first read. Room is the smaller token capacity reported at startup.

Each V100 SXM2 had 32 GB and a 185 W power limit. Memory ran at 877 MHz on one card and 1,053 MHz on two and four.

- **Reading** is prompt tokens divided by seconds to the first streamed token. The 1K, 8K and 30K prompts counted 1,159–1,164, 8,106–8,147 and 29,992–30,163 tokens respectively. Counts include the chat template and the 151 cached tokens shared by every read.
- **Code, prose and legal text** are tokens per second from the first token to the last. One chat starts with about 1,000 tokens and writes 500 at temperature 0 with low reasoning effort. We asked for an interval tree in Python, a lighthouse story and an explanation of contract formation.
- **Four chats** adds the four writing rates. Each chat starts with about 4,000 tokens already in the cache and writes 500 at temperature 1. Each prompt ends in one of the labels `prose`, `law`, `code` or `reasoning`.
- **Next turn** is time to the first token after adding about 900 tokens to a cached chat of 30,000.

The [benchmark](../../tools/bench/README.md) takes its text from the Python standard library. We used the same [prompts](../../tools/bench/prompts.py) and passages for both servers in each pair, with new passages for the second pair.

## Licence

Meta released Muse Glimmer under the [Apache License, Version 2.0](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE). [Meta's usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) applies. PLI Labs changed the language weights and the quantization configuration files on December 30, 2026. [Credits and changes](../../CREDITS.md#muse-glimmer-15-30b).
