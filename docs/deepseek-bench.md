# DeepSeek V4.1 Flash 1214 on twelve V100s: every figure

Measured 2026-12-29 over HTTP: twelve Tesla V100-SXM2-32GB on three boards of four, 185 to 200 W a card. Greedy, thinking off, 1,024 tokens of answer, prompts the server has never seen; 1K is 1,024 tokens. Each figure is the median of its laps. Reading is all prompt tokens over the time to the last first token. Several chats start together.

## One chat, tokens a second

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 3,704 | 428 | 198 | 0.28 s |
| 8K | 8,649 | 446 | 216 | 0.95 s |
| 32K | 12,963 | 405 | 217 | 2.53 s |
| 64K | 14,502 | 418 | 207 | 4.52 s |
| 128K | 15,239 | 360 | 213 | 8.60 s |
| 256K | 15,227 | 387 | 208 | 17.2 s |

## Several chats of 1,024 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 780 | 399 | 3,766 | 0.54 s |
| 3 | 1,000 | 507 | 3,763 | 0.82 s |
| 4 | 985 | 503 | 3,762 | 1.09 s |
| 8 | 953 | 496 | 3,690 | 2.22 s |

## Several chats of 8,192 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 801 | 436 | 9,620 | 1.70 s |
| 3 | 1,045 | 561 | 9,999 | 2.46 s |
| 4 | 1,044 | 561 | 10,170 | 3.22 s |
| 8 | 1,043 | 561 | 10,357 | 6.33 s |

## Several chats of 32,768 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 763 | 439 | 12,859 | 5.09 s |
| 3 | 999 | 566 | 12,837 | 7.65 s |
| 4 | 998 | 566 | 12,807 | 10.2 s |
| 8 | 999 | 567 | 12,737 | 20.6 s |

## Several chats of 65,536 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 764 | 419 | 14,426 | 9.08 s |
| 3 | 1,004 | 542 | 14,396 | 13.6 s |
| 4 | 1,003 | 542 | 14,389 | 18.2 s |

## Several chats of 131,072 tokens at once

| Chats | Code, together | Prose, together | Reads | Last first word |
|---|---:|---:|---:|---:|
| 2 | 692 | 429 | 15,196 | 17.2 s |
| 3 | 916 | 561 | 15,214 | 25.8 s |
| 4 | 914 | 561 | 15,201 | 34.5 s |

## The next turn of a chat

| New tokens | First word after |
|---|---:|
| 1,024 behind 131,072 | 0.35 s |
| 4,096 behind 131,072 | 0.72 s |
| 131,072, the first turn | 8.61 s |

## Writing while another chat reads 128,000 tokens

| Writers | The read takes | They write, together | Longest pause |
|---|---:|---:|---:|
| 1 | 11.4 s | 98 | 47 ms |
| 2 | 13.7 s | 270 | 54 ms |
| 3 | 16.7 s | 295 | 61 ms |
