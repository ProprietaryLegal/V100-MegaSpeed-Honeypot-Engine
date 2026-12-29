// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../round/qwen_route.cuh"
#include "../links/qwen_mail.cuh"

namespace honeypot::qwen {
using rows::h;

// Even and odd columns are the gate and up of one local unit.
template <int Cards>
struct SharedGate : experts_qwen_route_t {
  static constexpr int width = 2048, units = 512 / Cards, columns = 2 * units;
  __device__ uint4 left(int r, int k) const { return fetch8(h(hidden) + r * width + k); }
  __device__ uint4 right(int c, int k) const {
    return fetch8(h(c & 1 ? up : gate) + c / 2 * width + k);
  }
  __device__ void store(int r, int c, float x, float y) const {
    h(middle)[r * units + c / 2] = __float2half_rn(rows::silu(x) * y);
  }
};

// Each row needs 256 router dots and the shared gate's gain.
// Keep each lane's 64 products in the same order as the batched path.
__device__ __forceinline__ void solo_score(const experts_qwen_route_t& a, int expert, int r = 0) {
  const half* x = h(a.hidden) + r * 2048;
  const half* w = expert == 256 ? h(a.bypass) : h(a.router) + expert * 2048;
  float sum = 0.f;
#pragma unroll 16
  for (int k = rows::lane(); k < 2048; k += 32) sum = fmaf(float(x[k]), float(w[k]), sum);
  sum = warp_sum(sum);
  if (!rows::lane()) {
    if (expert == 256) f(a.gain)[r] = rows::sigmoid(sum);
    else f(a.scores)[r * 256 + expert] = sum;
  }
}

// Two or four rows per warp. Unroll independent loads without changing the
// 32-lane FMA chains used to decide which expert ranks eighth.
template <int Tile>
__device__ __forceinline__ void route_scores(const experts_qwen_route_t& a, int expert, int first) {
  const half* w = h(a.router) + expert * 2048;
  const half* x[Tile];
  float sums[Tile]{};
#pragma unroll
  for (int j = 0; j < Tile; ++j) x[j] = h(a.hidden) + min(first + j, a.rows - 1) * 2048;
#pragma unroll 8
  for (int k = rows::lane(); k < 2048; k += 32) {
    const float weight = float(w[k]);
#pragma unroll
    for (int j = 0; j < Tile; ++j) sums[j] = fmaf(float(x[j][k]), weight, sums[j]);
  }
#pragma unroll
  for (int j = 0; j < Tile; ++j) {
    const float score = warp_sum(sums[j]);
    if (!rows::lane() && first + j < a.rows) f(a.scores)[(first + j) * 256 + expert] = score;
  }
}

// For several chats reuse the router row for eight scores per warp.
__device__ __forceinline__ void group_scores(const experts_qwen_route_t& a, int expert, int first) {
  float sums[8];
  rows::dots(sums, h(a.hidden) + first * 2048, 2048, h(a.router) + expert * 2048, 2048, a.rows - first);
  if (rows::lane() == 0) {
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (first + r < a.rows) f(a.scores)[(first + r) * 256 + expert] = sums[r];
  }
}

__device__ __forceinline__ void gain(const experts_qwen_route_t& a, int r) {
  const float dot = rows::dot(h(a.hidden) + r * 2048, h(a.bypass), 2048);
  if (!rows::lane()) f(a.gain)[r] = rows::sigmoid(dot);
}

template <int Cards>
struct SharedDown {
  static constexpr int width = 512 / Cards, columns = 2048;
  int rows;
  Mail mail;
  const half *middle, *down;
  const float *gain, *routed;

  __device__ uint4 left(int r, int k) const { return fetch8(middle + r * width + k); }
  __device__ uint4 right(int c, int k) const { return fetch8(down + c * 512 + mail.rank * width + k); }
  __device__ void store(int r, int c, float x, float y) const {
    const int i = r * columns + c;
    post_pair<Cards>(mail, i, routed[i] + gain[r] * x, routed[i + 1] + gain[r] * y);
  }
};
}  // namespace honeypot::qwen
