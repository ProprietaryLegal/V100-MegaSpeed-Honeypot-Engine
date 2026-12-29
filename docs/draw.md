<!-- SPDX-License-Identifier: Apache-2.0 -->
# One draw per place

Use the **predicted word’s zero-based position**. This is prompt length on the first draw, then `from + depth + 1`. Siblings share a position. Follow `taken` through matching children and keep the next draw. Resume with the same seed and absolute positions.

## Which words count

1. After `head_capped`, add bias. For words seen in prompt or output, divide positives by repetition and multiply negatives. Subtract `frequency × c + presence × (c > 0)` for c output occurrences along this branch through the current input. Round once from FP32 to half. Clear grammar bits and −∞ exclude words. Any NaN, +∞ or empty row returns **−1**. Masking preserves faults.
2. Sort by decreasing score then increasing global ID (±0 tie). Temperature zero or k = 1 picks first. Otherwise set `w = exp((score − max) / temperature)`. Keep top_k (0 unlimited), require `w ≥ min_p`, then keep the shortest prefix covering top_p of that mass, extending through ties. At p = 1 keep all survivors. A sole survivor wins.
3. [OpenAI Chat](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) defines penalties and nucleus mass. [Anthropic Messages](https://github.com/anthropics/anthropic-sdk-python/blob/v0.105.2/src/anthropic/types/message_create_params.py) describes top_k and top_p. Neither sets a joint order. vLLM V1 (45183f0, `sample/sampler.py`) applies temperature, min_p, k, p. The middle two commute as prefix cuts. We follow the Muse reference sampler (`rejection_sampler.cu` 607–650). Report natural logs for the draw and up to 20 leaders, either after cuts (greedy gives 0) or before cuts as in Muse (greedy uses temperature 1).

## Same draw on every split

For 1 ≤ k ≤ 64, gather each card’s `tiles` for `choose`. Omitted words already trail 64 others in their 4,096-column tile. For wider draws (`pick`) and `logprobs`, gather equal-stride half rows in card order, padding only at the end. Skip optional doors unless requested. Unadjusted, unmasked greedy needs only `capped`.

**ESTIMATE.** For 202,048 FP32 terms the addition bound `nu/(1−nu)`, u = 2⁻²⁴, is 1.22% serially or 1.08×10⁻⁶ over 18 tree levels. Either can move the last group. For top_p only, sum FP64 weights rounded to integer units of 2⁻⁴⁴. At most 2¹⁹ terms fit in 2⁶³ units. Absolute rounding error ≤ 202,048 × 2⁻⁴⁵ ≈ 5.75×10⁻⁹ per sum. FP64 comparisons near the edge can move identically on every split.

Philox4x32-10 uses seed halves low first and counter (place low, place high, global ID, 0). U is the 52-bit bin midpoint from output one and the high 20 bits of output two. Maximize `log w − log(−log U)`, ties by lower ID. This minimizes independent exponential clocks of rates w, giving probability w/Σw in continuous arithmetic. The maximum of shard maxima is the global maximum.

**ESTIMATE.** Muse’s two launches normally move 3 × (404,096 score bytes + 50 × 512 candidate bytes) + 25,600 bytes written = 1.315 MB per row. Assuming 0.76 GB/ms, 1–8 rows cost 1.7–13.8 µs of traffic (0.17–1.38% of the head). Splitting a tie adds up to three ID passes. Cache, selection, launches and links need V100 measurement.
