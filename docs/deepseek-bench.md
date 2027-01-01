# DeepSeek V4.1 Flash 1214 on twelve V100s: every figure

Measured 2027-01-01 over HTTP with version 5.1: twelve Tesla V100-SXM2-32GB on three boards of four, 185 to 200 W a card, memory at 1,053 MHz on two of the boards and at the stock 877 MHz on the third. Greedy, thinking off, 1,024 tokens of answer, prompts the server has never seen; 1K is 1,024 tokens. Each figure is the median of its laps. Reading is all prompt tokens over the time to the last first token. Several chats start together, all with the same text; each is read in full.

## One chat, tokens a second

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 3,886 | 445 | 208 | 0.26 s |
| 8K | 9,062 | 467 | 226 | 0.90 s |
| 32K | 13,950 | 421 | 227 | 2.35 s |
| 64K | 15,653 | 433 | 216 | 4.19 s |
| 128K | 16,474 | 373 | 222 | 7.96 s |
| 256K | 16,336 | 399 | 215 | 16.0 s |

## Several chats of 1,024 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 803 | 418 | 3,949 | 0.52 s |
| 3 | 1,055 | 565 | 3,955 | 0.78 s |
| 4 | 1,044 | 562 | 3,942 | 1.04 s |
| 8 | 1,234 | 900 | 3,846 | 2.13 s |

## Several chats of 8,192 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 832 | 456 | 10,072 | 1.63 s |
| 3 | 1,119 | 621 | 10,444 | 2.35 s |
| 4 | 1,119 | 621 | 10,654 | 3.07 s |
| 8 | 1,351 | 1,020 | 10,895 | 6.01 s |

## Several chats of 32,768 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 793 | 459 | 13,788 | 4.75 s |
| 3 | 1,081 | 616 | 13,711 | 7.17 s |
| 4 | 1,083 | 617 | 13,677 | 9.58 s |
| 8 | 1,340 | 995 | 13,604 | 19.3 s |

## Several chats of 65,536 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 794 | 439 | 15,588 | 8.41 s |
| 3 | 1,080 | 598 | 15,539 | 12.6 s |
| 4 | 1,079 | 599 | 15,533 | 16.9 s |

## Several chats of 131,072 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 719 | 448 | 16,415 | 16.0 s |
| 3 | 967 | 608 | 16,412 | 24.0 s |
| 4 | 967 | 609 | 16,387 | 32.0 s |

## The next turn of a chat

| New tokens | First word after |
|---|---:|
| 1,024 behind 131,072 | 0.33 s |
| 4,096 behind 131,072 | 0.70 s |
| 131,072, the first turn | 7.97 s |

## Writing while another chat reads 128,000 tokens

| Writers | The read takes | They write, together | Longest pause |
|---|---:|---:|---:|
| 1 | 10.0 s | 113 | 46 ms |
| 2 | 11.9 s | 301 | 56 ms |
| 3 | 13.0 s | 351 | 52 ms |

## One very long chat

December 29, 2026, started with `CHATS=8 LONGEST=524288 scripts/deepseek.sh ...`, one run, thinking off: 478,156 tokens of Python's standard library with five lines hidden in it were read in 33.3 s, 14,361 tokens a second. It named all five. The next turn, 85 tokens more, began after 0.13 s.

## Public test sets

December 29, 2026, the twelve cards above, this repository at `ae1e1894`, thinking on, temperature 0, eight questions at a time:

| Set | Questions | Right |
|---|---:|---:|
| HumanEval | 164 | 98.2 % |
| HumanEval+ | 164 | 93.3 % |
| MBPP | 378 | 97.6 % |
| MBPP+ | 378 | 83.3 % |
| GSM8K, 8-shot, strict match | 1,319 | 96.2 % |
| MATH-500 | 500 | 97.0 % |

The first four with EvalPlus 0.3.1, GSM8K with lm-evaluation-harness 0.4.13 (`gsm8k_cot_llama`), MATH-500 with math-verify 0.9.0. These programs were written for models that do not think first, so a small relay between them and the server took out their stop words and let an answer have 32,768 tokens. It changed nothing else in a question.

On twelve cards version 5.1 was not put through the test sets again: all 406 answers of a fixed length in the speed runs were, word for word, those of the version of December 29.

## Measuring it again

The program behind the speed tables is not in this repository. It asks over `/v1/completions` with token IDs, `temperature` 0 and `ignore_eos`, streamed:

- **Code and prose:** the vLLM documentation or two novels from Project Gutenberg, cut to the length, then a request to write. Two laps.
- **The next turn:** two chats on title 28 of the United States Code, 131,072 tokens and then four turns, two of 1,024 and two of 4,096. Two laps.
- **Beside a read:** one to three writers with 1,024 tokens each; two seconds later another chat comes with 128,000 tokens of the same title. The longest pause is the longest wait between two pieces of any writer.
- Before each cold prompt eight short ones push the kept chats out, and the server's own count must say that nothing came from its store.

[`tools/bench/several.py`](../tools/bench/README.md) measures several chats on any server with the usual chat API. It takes its text from Python's standard library and lets the model think, so its figures are not those above. We have not run it on DeepSeek yet.
