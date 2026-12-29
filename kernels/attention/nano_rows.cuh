// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <math_constants.h>
#include "../state/rows.cuh"
#include "../include/attention_doors.h"

namespace honeypot::nano::attention {
using namespace rows;
constexpr int K = 2048;

template <int N>
__device__ __forceinline__ void normalize(const half* x, const half* w, const half* b, half* y) {
  float t = 0;
  for (int j = threadIdx.x; j < N; j += 256) t += float(x[j]);
  float mean = sum(t) / N;
  t = 0;
  for (int j = threadIdx.x; j < N; j += 256) {
    float d = float(x[j]) - mean;
    t += d * d;
  }
  float gain = rsqrtf(sum(t) / N + 1.e-6f);
  for (int j = threadIdx.x; j < N; j += 256)
    y[j] = (float(x[j]) - mean) * gain * float(w[j]) + float(b[j]);
}

__device__ __forceinline__ void prepare_row(attention_index_keys_t a, int row) {
  int place = ints(a.places)[row];
  normalize<3072>(h(a.input) + row * 3072, h(a.qw), h(a.qb), h(a.normalized) + row * 3072);
  if (place < 0) return;
  half* cache = h(a.cache) + place * 640;
  for (int i = threadIdx.x; i < 512; i += 256) cache[i] = h(a.kv)[row * 512 + i];
  normalize<128>(h(a.raw) + row * 132, h(a.kw), h(a.kb), cache + 512);
}

template <bool Compact = false>
__device__ __forceinline__ const half* lookup(attention_sparse_mqa_t a, int slot, int t) {
  int physical = ints(a.table)[slot * a.pages + t / 16] * 16 + t % 16;
  return h(a.cache) + physical * (Compact ? 580 : 640);
}

// Eight disjoint subsequences per head. A warp accumulates the numerator
// and denominator at its own maximum, then the block changes scales once.
template <int Heads, bool Compact = false>
__device__ __forceinline__ void attend_row(attention_sparse_mqa_t a, int block, float* scratch) {
  const int first = block * Heads, r = first / a.heads, slot = ints(a.where_at)[r * 2];
  const int count = slot < 0 ? 0 : min(K, ints(a.where_at)[r * 2 + 1] + 1);
  const int part = threadIdx.x / 32, base = first * 256;
  if (!count) {
    for (int v = 0; v < Heads; ++v) h(a.output)[base + 256 * v + threadIdx.x] = 0.f;
    return;
  }
  float query[Heads][8], acc[Heads][8] = {};
  float high[Heads], total[Heads] = {};
#pragma unroll
  for (int v = 0; v < Heads; ++v) {
    high[v] = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < 8; ++i) query[v][i] = float(h(a.q)[base + v * 256 + i * 32 + lane()]);
  }
  // Paired heads share the page lookup and both vectors. Keep each
  // subsequence and each floating point reduction in its original order.
  // Keep page walks for several independent keys in flight. Only the
  // online maximum and weighted sum depend on the previous score.
#pragma unroll (Heads == 1 ? 4 : 1)
  for (int j = part; j < count; j += 8) {
    const half* kv = lookup<Compact>(a, slot, ints(a.picked)[r * K + j]);
    float x[Heads] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float k = float(kv[i * 32 + lane()]);
#pragma unroll
      for (int v = 0; v < Heads; ++v) x[v] = fmaf(query[v][i], k, x[v]);
    }
    float rescale[Heads], weight[Heads];
#pragma unroll
    for (int v = 0; v < Heads; ++v) {
      float score = honeypot::warp_sum(x[v]) / 16.f;
      float top = fmaxf(high[v], score);
      rescale[v] = expf(high[v] - top);
      weight[v] = expf(score - top);
      total[v] = total[v] * rescale[v] + weight[v];
      high[v] = top;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float value = float(kv[256 + i * 32 + lane()]);
#pragma unroll
      for (int v = 0; v < Heads; ++v) acc[v][i] = acc[v][i] * rescale[v] + weight[v] * value;
    }
  }
  auto* maxima = reinterpret_cast<float (*)[8]>(scratch);
  auto* totals = maxima + Heads;
  auto* values = reinterpret_cast<float (*)[8][256]>(totals + Heads);
#pragma unroll
  for (int v = 0; v < Heads; ++v) {
    if (!lane()) {
      maxima[v][part] = high[v];
      totals[v][part] = total[v];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) values[v][part][i * 32 + lane()] = acc[v][i];
  }
  __syncthreads();
#pragma unroll
  for (int v = 0; v < Heads; ++v) {
    float top = honeypot::warp_max(lane() < 8 ? maxima[v][lane()] : -CUDART_INF_F);
    float out = 0, denom = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float gain = expf(maxima[v][i] - top);
      denom += gain * totals[v][i];
      out += gain * values[v][i][threadIdx.x];
    }
    h(a.output)[base + v * 256 + threadIdx.x] = out / denom;
  }
}
}  // namespace honeypot::nano::attention
