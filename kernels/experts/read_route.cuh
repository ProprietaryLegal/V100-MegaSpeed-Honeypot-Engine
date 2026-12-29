// SPDX-License-Identifier: Apache-2.0
// One router load feeds four rows. Each dot keeps the original 32 lanes,
// including the reduction order that can decide which expert comes eighth.
#pragma once

constexpr int Batch = 4;

__global__ __launch_bounds__(1024) void read_route(experts_route_t a) {
  __shared__ float scores[Batch][256];
  const int first = blockIdx.x * Batch, expert = (threadIdx.x / 32) * 8;
  const half* w = h(a.router) + expert * 2048;
  const half* x[Batch];
#pragma unroll
  for (int r = 0; r < Batch; ++r)
    x[r] = h(a.hidden) + min(first + r, a.rows - 1) * 2048;
  float dot[Batch][8]{};
#pragma unroll 1
  for (int i = lane(); i < 2048; i += 32) {
    float v[Batch];
#pragma unroll
    for (int r = 0; r < Batch; ++r) v[r] = float(x[r][i]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float weight = float(w[j * 2048 + i]);
#pragma unroll
      for (int r = 0; r < Batch; ++r) dot[r][j] = fmaf(v[r], weight, dot[r][j]);
    }
  }
#pragma unroll
  for (int r = 0; r < Batch; ++r)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float score = honeypot::warp_sum(dot[r][j]);
      if (!lane()) scores[r][expert + j] = score;
    }
  __syncthreads();
  const int row = threadIdx.x / 32;
  if (row < Batch && first + row < a.rows) winners(a, first + row, lane(), scores[row]);
}
