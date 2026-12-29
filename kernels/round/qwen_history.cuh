// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace honeypot::qwen {
// With room for 2048 selected scores per head, split the key work by
// position and the value work by column. The old group scores are dead
// after select. The last, incomplete group fits above the local queries.
template <int Cards>
__device__ __forceinline__ void history(Here& here, indexed::A a, indexed::Scratch<1>& work) {
  static_assert(Cards == 2 || Cards == 4);
  constexpr int cols = 256 / Cards, items = 8 / Cards;
  const int t = threadIdx.x, lane = t % 32, w = t / 32;
  const int b = here.block(), row = b / 16, head = b % 16 / Cards, part = b % Cards;
  const int end = *ints(a.first) + row + 1, groups = end / 4;
  const int length = ints(a.places)[row] == -2 ? 0 : min(groups, 512) * 4 + end % 4;
  const int col = part * cols;
  auto* scores = f(a.scores) + row * (a.slots / 4) + head * 2048;
  auto* query = f(a.sums) + row * indexed::stride;
  auto* tail = query + 2048 + 4 * head;
  auto* out = h(a.output) + row * (4096 / Cards) + head * 256 + col;
  for (int i = t; i < length; i += 256) {
    const int p = groups <= 512 ? i : i < 2048 ? 4 * ints(a.chosen)[row * 512 + i / 4] + i % 4 : groups * 4 + i - 2048;
    work.offsets[i] = (ints(a.table)[p / 16] * 16 + p % 16) * 256;
  }
  float q[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) q[i] = query[head * 256 + lane + i * 32];
  __syncthreads();
#pragma unroll 2
  for (int i = 8 * part + w; i < length; i += 8 * Cards) {
    const auto* key = h(a.keys) + work.offsets[i] + lane;
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dot = fmaf(q[j], float(key[j * 32]), dot);
    const float v = warp_sum(dot) / 16;
    if (!lane) {
      if (i < 2048) scores[i] = v;
      else tail[i - 2048] = v;
    }
  }
  here.block_tells();
  here.wait_for_own(here.step().blocks);
  if (!length) {
    if (t < cols) out[t] = __float2half(0.f);
    return;
  }

  // Every block uses the same 256-lane softmax in the same order.
  auto* weights = work.data[0];
  float peak = -CUDART_INF_F;
#pragma unroll
  for (int i = t; i < 2051; i += 256) {
    if (i < length) {
      const float v = i < 2048 ? scores[i] : tail[i - 2048];
      weights[i] = v;
      peak = fmaxf(peak, v);
    }
  }
  peak = warp_max(peak);
  if (!lane) work.maxima[0][w] = peak;
  __syncthreads();
  const float top = warp_max(work.maxima[0][lane % 8]);
  float mass = 0.f;
  for (int i = t; i < length; i += 256) {
    const float e = expf(weights[i] - top);
    weights[i] = e;
    mass += e;
  }
  const float inv = 1.f / rows::sum(mass);
  float accum[items] = {};
#pragma unroll 8
  for (int i = w; i < length; i += 8) {
    const auto* value = h(a.values) + work.offsets[i] + col + lane * items;
#pragma unroll
    for (int j = 0; j < items / 2; ++j) {
      const auto pair = as_floats(reinterpret_cast<const unsigned*>(value)[j]);
      accum[j * 2] += weights[i] * pair.x;
      accum[j * 2 + 1] += weights[i] * pair.y;
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < items; ++i) weights[t * items + i] = accum[i];
  __syncthreads();
  if (t < cols) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v += weights[i * cols + t];
    const float gate = float(h(a.projected)[row * indexed::Layout<Cards>::columns + head * 512 + 256 + col + t]);
    out[t] = indexed::gated_value(v, inv, gate);
  }
}
}  // namespace honeypot::qwen
