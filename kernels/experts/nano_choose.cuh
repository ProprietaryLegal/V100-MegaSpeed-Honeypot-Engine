// SPDX-License-Identifier: Apache-2.0
// The ten experts of a row, for the routers of long prompts.
#pragma once
#include <math_constants.h>
#include "../state/rows.cuh"

namespace honeypot::nano_choose {
using namespace honeypot::rows;

// One warp owns a row. A lane visits its 16 columns in ascending order.
// A tie between lanes goes to the lower id. Only the choice uses the bias.
__device__ __forceinline__ void ten(const float* logits, const float* bias, int* ids, float* gains) {
  float score[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int id = i * 32 + lane();
    score[i] = sigmoid(logits[id]) + bias[id];
  }
  int chosen = 0;
#pragma unroll 1
  for (int j = 0; j < 10; ++j) {
    float best = -CUDART_INF_F;
    int id = 512;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (score[i] > best) id = i * 32 + lane();
      best = fmaxf(best, score[i]);
    }
    int winner = best == warp_max(best) ? id : 512;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1)
      winner = min(winner, __shfl_xor_sync(~0u, winner, mask));
    if (lane() == j) chosen = winner;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if (winner == i * 32 + lane()) score[i] = -CUDART_INF_F;
  }
  const float s = lane() < 10 ? sigmoid(logits[chosen]) : 0.f;
  const float sum = warp_sum(s);
  if (lane() < 10) {
    ids[lane()] = chosen;
    gains[lane()] = sum > 0.f ? (s / sum) * 3.16f : 0.f;
  }
}
}  // namespace honeypot::nano_choose
