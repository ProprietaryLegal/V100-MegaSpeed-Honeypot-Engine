// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../state/rows.cuh"
#include <math_constants.h>
#include "../include/head_doors.h"

namespace honeypot::qwen {
using namespace honeypot::rows;

template <int Mask>
__device__ __forceinline__ void fold(float (&values)[32]) {
  const bool upper = lane() & Mask;
#pragma unroll
  for (int i = 0; i < Mask; ++i) {
    const float x = values[i], y = values[i + Mask];
    const float other = __shfl_xor_sync(~0u, upper ? x : y, Mask);
    values[i] = (upper ? y : x) + other;
  }
  if constexpr (Mask > 1) fold<Mask / 2>(values);
}

// Keep the original 64 FMAs per lane and the five-level shuffle tree.
// It reuses the converted activations over several vocabulary columns.
template <int Rows, int Columns, bool Walk = false>
__device__ __forceinline__ void scores(head_greedy_half_t a, int col) {
  float sums[Columns][Rows]{};
#pragma unroll (Walk ? 8 : 2)
  for (int i = lane(); i < 2048; i += 32) {
    float w[Columns];
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      const int c = col + j < a.columns ? col + j : col;
      w[j] = float(h(a.matrix)[c * 2048 + i]);
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const float x = float(h(a.input)[(r < a.rows ? r : 0) * 2048 + i]);
#pragma unroll
      for (int j = 0; j < Columns; ++j) sums[j][r] = fmaf(x, w[j], sums[j][r]);
    }
  }
  if constexpr (Walk && Rows * Columns == 32) {
    // Send the score assigned to the other half of the warp. This
    // retains the XOR reduction tree but halves the number of live
    // scores each round. Each lane ends with one word of the tile.
    float values[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) values[i] = sums[i % Columns][i / Columns];
    fold<16>(values);
    const int r = lane() / Columns, c = col + lane() % Columns;
    if (r < a.rows && c < a.columns) f(a.scores)[r * a.columns + c] = values[0];
  } else {
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const float value = warp_sum(sums[j][r]);
        if (!lane() && r < a.rows && col + j < a.columns) f(a.scores)[r * a.columns + col + j] = value;
      }
    }
  }
}

__device__ __forceinline__ void choose_word(head_greedy_half_t a, int row, float* scores, int* words) {
  const int t = threadIdx.x;
  float best = -CUDART_INF_F;
  int id = a.columns;
  bool bad = false;
  for (int i = t; i < a.columns; i += 256) {
    const float s = f(a.scores)[row * a.columns + i];
    bad |= !isfinite(s);
    if (s > best) {
      id = i;
      best = s;
    }
  }
  scores[t] = best;
  words[t] = id;
  const int invalid = __syncthreads_or(bad);
  for (int n = 128; n; n >>= 1) {
    if (t < n && (scores[t + n] > scores[t] || (scores[t + n] == scores[t] && words[t + n] < words[t]))) {
      scores[t] = scores[t + n];
      words[t] = words[t + n];
    }
    __syncthreads();
  }
  if (!t) ints(a.best)[row] = invalid ? -1 : a.first + words[0];
}
}  // namespace honeypot::qwen
