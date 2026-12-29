// SPDX-License-Identifier: Apache-2.0
// Eight rows share a weight. Four columns share an unpacked feature.
// The 32 lane sums and their reduction match the short projection.
#pragma once

__global__ void read_lexical(state_lexical_t a) {
  // Neighbouring blocks use the same weight rows across 128 inputs.
  const int first = blockIdx.z * 128 + blockIdx.x * 8;
  if (first >= a.rows) return;
  const int column = blockIdx.y * 32 + (threadIdx.x / 32) * 4;
  const half* matrix = column < 8192 ? h(a.key) + column * 2048 : h(a.value) + (column - 8192) * 2048;
  float* row[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) row[i] = f(a.scratch) + min(first + i, a.rows - 1) * stride;
  float dots[8][4]{};
#pragma unroll 1
  for (int k = lane(); k < 2048; k += 32) {
    float input[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) input[i] = __ldg(row[i] + k);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float w = float(matrix[j * 2048 + k]);
#pragma unroll
      for (int i = 0; i < 8; ++i) dots[i][j] = fmaf(input[i], w, dots[i][j]);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sum = honeypot::warp_sum(dots[i][j]);
      if (!lane() && first + i < a.rows) row[i][2048 + column + j] = sum;
    }
}
