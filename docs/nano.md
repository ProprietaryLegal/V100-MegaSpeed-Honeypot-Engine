<!-- SPDX-License-Identifier: Apache-2.0 -->
# Mistral 5 Nano · NemoChonk 95B A7B

The text model runs on four V100s. Its programs are still being made faster.

## One token

UPSTREAM [Mistral preview 001e8a39](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18), `params.json` and the four shard headers.

Read these 72 positions from zero. **M** runs recurrent state, **\*** runs indexed attention, **-** runs a dense layer and **E** runs experts. An E takes its weights from the preceding mixer. The eight attention positions are 5, 12, 21, 30, 39, 48, 57 and 64.

```text
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

**Residual.** Copy the 3,072-wide embedding into three streams. Read with RMS(Σ sigmoid(readᵢ) xᵢ), where RMS(x) = wx / √(mean(x²) + 1e−5). Write xᵢ ← (1 − 0.1 sigmoid(−retentionᵢ)) xᵢ + 2 sigmoid(writeᵢ) y. The shortcut reads before its mixer and the shared expert after it.

**State.** Each of 24 heads projects q₁₂₈, three (k₁₂₈,v₆₄) pairs, z₆₄, a and three b. Convolve raw q, k and v at lags 3, 2, 1 and 0, then apply SiLU. Divide q and each k by √(sum of squares + 1e−6). Multiply S by exp(−exp(A_log) softplus(a + dt_bias)) once. For j = 0, 1, 2 in order, apply S ← S + kⱼ ⊗ [sigmoid(bⱼ)(vⱼ − kⱼᵀ S)]. Project RMS₆₄((qᵀ S / √128) ⊙ SiLU(z)).

**Attention.** Project 16 queries, one key and one value of width 256. The separate index uses four queries and one key of width 128. Apply affine LayerNorm to the query input and projected key with population variance + 1e−6. Four signed weights come from the original input. For each causal position t, including self, compute Σ wₕ max(0, qₕ·kₜ) / √512. Keep the best 2,048 positions, earlier first on ties. Visit them in time order for softmax(QKᵀ / 16)V. There are no rotations.

**Experts.** F(x) = W₂ max(0,16 tanh(W₁x / 16))². Dense width is 12,288. Each expert has width 4,096. For shortcut u, rank 512 experts by sigmoid(gate u) + FP32 bias, breaking ties by lower ID. Sum the ten selected F(down u) in rank order, weighted by 3.16 times each unbiased sigmoid divided by their sum. Apply RMS₇₆₈, project to 3,072 and add the shared expert.

## Writing and verifying

For up to 32 rows on four cards, the [Nano walk](../kernels/round/nano_list.cu) goes through all layers in one launch: one program for up to eight rows, another for nine to 32, with the same bits for a row in both. Two chains of blocks run beside each other, one block of each on every processor. The main chain mixes, multiplies the shared expert and keeps the streams. The side chain routes and multiplies the ten experts. The state updates, the projections and the exchanges give the bits of the single launches. The router, the experts and the attention add up in an order of their own, no further from FP64 than the single launches ([test](../kernels/test/walk_nano.py)). All blocks of the main chain search the texts longer than 2,048 positions together, each group of up to four rows of a chat with as many blocks as its text is long. They tell each other how many scores they have in each class and then the few in the class of the last good one. A row takes its keys thirty-two at a time with their values, and joins what these come to in a tree that is always the same. The walk stops before an attention layer whose table could hold more than 604,160 positions, and at an unsupported step. A router can borrow the expert intermediate only when the following projection and product agree on the same buffers. In rounds that are no walk, each half product for 9 to 16 rows shares weights between two groups of eight. Through 24 rows, each gate projects four shortcuts at a time. Writes of 9 to 64 rows group expert slots by ID and return each result to its original row and choice before summing. The [prompt programs](../crates/nano/src/read.rs) take over after 64 rows.

The server records recurring verification rounds, including sampled requests. Each replay gets fresh tokens, page locations and random draws. Adjacent plain draws share the output matrix and one score exchange for 16 to 64 rows; they are cut at every eighth row, wherever a chat ends, and a penalty's list of changed words grows in doublings, so that a round finds its recording again whatever each chat has in it. Requests with score edits, masks or log probabilities keep their own row numbers. [Check the scores](../kernels/multiply/nano_panel_test.py) with `--sampled PACK ROUNDS` against recorded hidden states and the ordinary projection.

Save raw tails and FP32 state at the incoming boundary and after each candidate. The next starting position selects the state after the accepted prefix. A repeated prompt also needs its matching snapshot. Copy partial pages including the index when branching. A repeated 8,000-token prompt can restore 7,984 positions and recompute 16.

The drafter guesses without being asked; `--drafts` takes 0 through 3 as the most. How many words it offers is settled at the start for each number of chats, from the times of the rounds themselves and from how its guesses fared in eight kinds of text (`FARED` in `crates/nano/src/family.rs`). It does not say how sure it is, so the desk goes by the chat's own last rounds: a chat whose guesses come true gets more of a round's rows than one whose guesses do not. On four cards a round has at most 32 rows, those of one walk. With the drafter a chat's text is at most its even share of the 1,048,576 positions, less a page: 65,520 words with sixteen chats. A longer `--longest` turns it off.

The drafter joins the separately normalized next embedding and previous hidden, projects 6,144 → 3,072 and runs a single-stream attention and expert block. It keeps private pages and ten hidden boundaries per chat. Each target draw uses its absolute position. Keep equal proposals through the first disagreement, emit the target word there and discard later guesses and scores.

On four cards and with the reduced basis (`m768`, below), all guesses of a round for up to 32 rows are one launch, the [drafter's walk](../kernels/round/nano_draft_list.cu). The round's rows and the rows that guess go through the first level together. Each card then sends the best word of its quarter with its score and its embedding, so one exchange finds the winner and carries the row it needs next. The guesses are those of the single launches ([test](../kernels/test/walk_nano_draft.py)), except where two experts score so nearly alike that the other one is chosen.

**From round to round nothing is copied.** A chat has ten [banks](../kernels/state/banks.cuh) of its mixers' states. A round begins in one of the first nine and leaves the state behind each of its rows in the ones that follow, going round, so the next round begins wherever this one was right. The tenth keeps the end of the prompt ([test](../crates/nano/tests/banks.py)).

For a proposal table longer than 2,048 positions, store the 128 index components in two groups of 64 signed bytes, each with its own FP32 scale. Together with 512 half values that takes 1,160 bytes per slot. Target pages always keep the 1,280-byte half layout. Compare [compact lookup](../kernels/draft/nano_index_test.py) against the expanded codes at 120,000 positions. The target alone determines which tokens count.

**The head by codes.** On four cards the best of 262,144 words is found without reading each word in full. When the server starts, a card's quarter of the head is written down a second time in codes of six bits, with one scale a word and the length of what the codes get wrong (`crates/layers/src/codes.rs`). `head_nano_sift` is one launch over the four cards. Each block multiplies the rows with the codes of its words, takes the exact score of what looks best there and tells it to the blocks of all cards as the bar. Only the words that could still reach the highest bar are multiplied in full: for half of the rows three or fewer on the card that has most of them. No other word can win, so the word and its score are those of the full search to the last bit (`kernels/head/test/nano_sift.py`). It reads 151 MB a card, for up to sixteen rows at once. MEASURED 29 December 2026, one V100 at 185 W and 877 MHz memory, median of 15: 1 row 217 µs, 4 rows 221, 8 rows 223, 16 rows 261.

A four-rank pack may include `m768/rank0.bin` through `rank3.bin`, a basis of 768 directions for the drafter. Each MHD1 shard must match its rank, dimensions and first vocabulary row. The table is kept in codes of four bits (25 MB): `head_guess` looks at all words by these and multiplies in full the two that look best in each of 160 parts. Of 960 recorded rows 8 get another word than from the full search. MEASURED as above: 1 row 52 µs, 4 rows 56, 8 rows 62. Without this directory the drafter asks as the target does. A malformed shard stops startup.

## Storage

Split embedding and output rows, head groups and feed-forward interiors by rank. Replicate KV, index, router, latent projections, stream weights and draft join. Routed W₁ and W₂ each store 512 code planes followed by their scales. Each byte contains two E2M1 values, even column low. One UE8M0 scale covers 32 values. See the [HPK format](formats.md).

MEASURED against four rank files for TP4. TP2 is an ESTIMATE from the same dimensions with half of each split axis.

| T | FP16 | FP32 | MXFP4 codes | UE8M0 | Padded bytes/rank |
|---:|---:|---:|---:|---:|---:|
| 4 | 2,889,138,366 | 59,392 | 11,676,942,336 | 729,808,896 | 15,296,626,688 |
| 2 | 5,310,882,750 | 59,392 | 23,353,884,672 | 1,459,617,792 | 30,125,588,480 |

Each cached position uses 1,280 bytes per attention layer for FP16 K, V and index. The prompt and writing kernels share this layout. ESTIMATE for projected proposals is 2 × 768 × (3,072 + 65,536) = 105,381,888 additional bytes per rank.

## Evidence

MEASURED 29 December 2026 on four V100-SXM2-32GB cards at 185 W with 877 MHz memory: one round of `honeypot time`, greedy, the drafter's three guesses with the reduced basis (`m768`) and the head by codes included.

| Chats × rows | ms behind 1,000 words | ms behind 8,000 words |
|---:|---:|---:|
| 1 × 1 | 5.44 | 6.08 |
| 1 × 4 | 6.17 | 6.71 |
| 2 × 4 | 7.16 | 8.06 |
| 4 × 4 | 9.84 | 11.34 |
| 8 × 4 | 13.96 | 16.37 |
| 16 × 1 | 12.39 | 14.87 |
| 24 × 1 | 12.89 | 16.19 |

[Check the pack](../crates/nano/README.md) with and without the optional tables. The [chat test](../crates/nano/tests/chat.rs) checks the template and the tokenizer. [Sampling checks](../crates/nano/tests/sample.py) compare draws and log probabilities. For the public workloads use [board.py](../crates/nano/tests/board.py) with 800-token answers and compare neighbouring turns on the same board.
