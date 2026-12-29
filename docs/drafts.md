<!-- SPDX-License-Identifier: Apache-2.0 -->
# Muse Glimmer 1.5 · DFlash-2

Only the target writes words. Draw once per row from the target scores, greedily or by seed and position. Starting at the waiting word, take the child equal to the draw until none matches. The last draw becomes the new waiting word. Siblings share a position. Store by row number, then gather the chosen branch once per target pool before overwriting any sources.

## Honeypot

Muse detects the assistant in the pack. `--drafts N` caps proposals and zero disables the assistant. Every chat gets a tree (`--chain` forces a chain). The team chooses how many guesses to make at startup. Each stage runs once over all chats. Copying belongs to the desk.

All three shapes save context, even without a draw. Taps [rows,5,6656] take 260 MiB for 4,096 rows, 130 MiB for 2,048. Keep 4,096 for throughput. Return the target words, then count, anchor, IDs and parents per requesting chat, then requested log probabilities. [Draft checks](../kernels/draft/test/README.md).

## Which guesses a round checks

The team [times writes](../crates/engine/src/times.rs) after warm-up. A pair of rounds with the same target and different proposals gives the cost of a draft block. Each chat needs a row for its waiting word too. The blocks together must fit in 64 rows. For eight chats and more a few of these rounds are enough, 29 for sixteen chats: with the times that were measured by hand on one, two and four cards they choose as well as the 48 of the full list, and the start is a third of that time shorter.

For each chat count the team tries every legal proposal length, including zero. It [replays](../crates/desk/src/surest.rs) a sample of the predicted chances from 7,708 offers of the drafter. The desk picks guesses by predicted chance. The observed fraction taken scores those picks. The proposal length with the most words per second wins.

A drafter that runs once more for each guess and gives no chances (Nano's) is timed in pairs too: all its guesses against none, at each number of chats, say what a run costs. What it brings comes from measured kinds of text, for each how many rounds in a hundred had the first guess right, the first two, all three.

While serving, each guess carries its chance of being taken together with all its ancestors. The desk sorts the guesses of all chats together, surest first. For sampling, copies, chains and groups it checks the prefix with the most expected words per second, using `Batching::round_time` for that many chats and total rows. One chat can get seven checks while its neighbour gets none. Where the drafter does not say how sure it is, the chance comes from the chat's last rounds: right guesses and rounds that broke off, each round a sixteenth lighter than the one after it.

**A solo greedy tree needs a stable order.** A side branch can change the order of the attention sum and tip a close draw. The clock still sets how many guesses the drafter makes. For this one case the desk scores the offered prefixes with fixed weights. Each Muse split has five weights, fitted to the choices at `b428228` on the same 7,708 offers. Each winning prefix bounds the weight of every shorter prefix it beat. The first two guesses keep full weight. The fit uses no words or witness answers.

**The drafter knows the dice.** The target draws the word with the largest log weight plus noise, and the noise hangs only on seed, place and word (`kernels/draw/dice.cuh`). So the noise of all sixteen candidates of a place is known before the target has scored them. With e the scores of the candidates behind the guess before, T the temperature, d the depth:

- value of candidate j = sharp × (e[j] − max e) + luck × T × noise[j]
- value of "none of them" = (1 − tail) × log Σ exp(sharp × (e − max e)) + tail × sharp × (min e − max e) + miss + warm × T + deeper × d
- chance = exp(value) over the sum of all seventeen, times the chance of the guess it hangs on

The six numbers are fitted to 7,700 recorded rounds of 48 answers (one half fitted, the other judged): a guess said to be taken at .45, .65 and .96 was taken at .52, .64 to .76 and .97. The drawn words never hang on the guesses; `kernels/draft/test/guesses.py` works the rule out again in FP64 with the generator's published answers.

MEASURED on four V100s, 185 W, temperature 1, chats behind 1,000 words, sum of the chats' own speeds in words a second, our program before both steps, with the first, with both: one chat 236.9, 243.4, 259.5; four 674.0, 749.2, 778.9; eight 943.9, 1,013.3, 1,051.8; sixteen 1,230.6, 1,241.3, 1,238.9 (no guesses there).

Ideas from M. Daliri, C. Musco, A. T. Suresh, "Coupling without Communication and Drafter-Invariant Speculative Decoding" ([arXiv 2408.07978](https://arxiv.org/abs/2408.07978)); J. Rowan, B. Phan, A. Khisti, "List-Level Distribution Coupling with Applications to Speculative Decoding and Lossy Compression" ([arXiv 2506.05632](https://arxiv.org/abs/2506.05632)); "Gumbo" (NeurIPS 2026, poster 150279). No code of theirs is used.

## From taps to a proposal

UPSTREAM [DFlash 1a3834c](https://github.com/z-lab/dflash/blob/1a3834c/dflash/model.py) with Meta’s assistant config. CPU replay on 28 December 2026 checked the tap indices, lookup, filters, attention mask and selector. H = 6,656. Draft RMS uses w directly, float mean square and ε = 10⁻⁵. Linear maps have no bias. NVFP4 is signed E2M1 × E4M3 per 16 × matrix scale. The pack holds norms, filters and selector in FP16.

1. Concatenate residuals **after** zero-based target layers 1, 13, 25, 37, 49 (hidden states 2, 14, 26, 38, 50). Apply fc [H,33280] and hidden_norm. Each of five layers independently projects that same context to K,V [8,128] per row. Retain only confirmed rows including the root. Noise rows expire. Cost is 5 × 2 × 8 × 128 × 2 = 20,480 bytes/position, 327,680 extra per 16-row page beside the target’s 638,976. A 2,048-row window adds 40 MiB before slack.
2. Take raw target embeddings [B,H] of the waiting word and B−1 masks (201818). B ≤ 16, normally 8. In each layer run attention then MLP. Each normalizes the residual and projects to [B,2,2,416]. Side 0 filters normalized input, side 1 filters output before residual addition. Sum x[i−t,c] × (base[side,t,c] + projection[i,side,t,⌊c/16⌋]) for t = 0,1 with a zero left edge.
3. Project Q [32,128], K,V [8,128] per row. Normalize Q,K per head including context K. Rotate pairs (j,j+64) by position × 500000^(−j/64). Four queries share a KV head. Softmax(QKᵀ/√128)V sees context and the whole block within absolute distance < 2,048. With 2,048 prior rows, first visible indices were 1 through 8 on CPU. Project 4,096 → H. MLP is down(SiLU(gate) × up), width 19,968. Divide gate/up inputs by 32, restore before SiLU, divide products by the least power of two ≥ max(1,peak/32752), restore after down, carry updates at 1/256 until addition and round residuals to BF16.
4. Final RMS, discard row zero. For each mask keep 16 largest raw head logits among 202,048 words. For edge a → b add dot(predecessor[a] × projection(hidden), successor[b]) at rank 256. Each padded book is [202240,256]. The published draft has no cap or multiplier. Scaling both terms by 1/√26 preserves rank. Target verification uses 20 tanh(score/20) after scaling.
