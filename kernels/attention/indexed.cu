// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/attention/qsa_topk.cu (radix selection and histogram scan).
// Rank complete groups of four. The causal tail is never ranked. A logical
// group is mapped through the page table both for scoring and for reading.
#include "../state/rows.cuh"
#include "../state/qwen_project.cuh"
#include "../include/attention_doors.h"
#include <math_constants.h>

namespace honeypot::indexed {
using namespace honeypot::rows;
using A = attention_indexed_t;
constexpr int stride = 4096 + 512;

template <int Cards>
struct Layout {
  static constexpr int queries = 16 / Cards;
  static constexpr int key = queries * 512;
  static constexpr int kv = Cards == 1 ? 512 : 256;
  static constexpr int index = key + 2 * kv;
  static constexpr int columns = index + 640;
};

template <int N, class Input, class Output>
__device__ inline void rotate(Input read, const half* w, const float* angles, Output write) {
  const int t = lane();
  float sq = 0, x[N / 32];
#pragma unroll
  for (int j = 0; j < N / 32; ++j) {
    x[j] = read(j * 32 + t);
    sq += x[j] * x[j];
  }
  const float inv = rsqrtf(honeypot::warp_sum(sq) / N + 1e-6f);
#pragma unroll
  for (int j = 0; j < N / 32; ++j) x[j] = x[j] * inv * (1.f + float(w[j * 32 + t]));
  float c = angles[t], s = angles[t + 32], x0 = x[0];
  x[0] = c * x0 - s * x[1];
  x[1] = c * x[1] + s * x0;
#pragma unroll
  for (int j = 0; j < N / 32; ++j) write(j * 32 + t, x[j]);
}

// Negative rows are the raw index keys left over at the start of this group.
template <int Cards>
__device__ inline half raw(A a, int row, int i) {
  if (row >= 0) return h(a.projected)[row * Layout<Cards>::columns + Layout<Cards>::index + 512 + i];
  return h(a.past)[((*ints(a.first) & 3) + row) * 128 + i];
}

template <int Cards = 1>
__device__ __forceinline__ void cache_row(A a, int head, int r) {
  using H = Layout<Cards>;
  constexpr int keys = H::queries + 4, last = keys + H::kv / 256;
  const int at = ints(a.places)[r];
  int snapshot = r - (a.rows - a.keep);
  half* tail = snapshot < 0 ? nullptr : h(a.history) + snapshot * 384;
  if (at == -2) {
    if (!head && tail) for (int i = lane(); i < 384; i += 32) tail[i] = __float2half(0.f);
    return;
  }
  float* q = f(a.sums) + stride * r;
  const float* angles = f(a.angles) + 128 * r;
  const half* x = h(a.projected) + r * H::columns;
  if (head < H::queries) {
    rotate<256>([&](int i) { return float(x[head * 512 + i]); }, h(a.qnorm), angles,
                [&](int i, float v) { q[head * 256 + i] = v; });
  } else if (head < keys) {
    rotate<128>([&](int i) { return float(x[H::index + (head - H::queries) * 128 + i]); }, h(a.iqnorm), angles,
                [&](int i, float v) { q[4096 + (head - H::queries) * 128 + i] = v; });
  } else if (head < last && at >= 0) {
    const int k = (head - keys) * 256;
    rotate<256>([&](int i) { return float(x[H::key + k + i]); }, h(a.knorm), angles, [&](int i, float v) {
      h(a.keys)[at * H::kv + k + i] = __float2half_rn(v);
      h(a.values)[at * H::kv + k + i] = x[H::key + H::kv + k + i];
    });
  } else if (head == last) {
    const int count = (*ints(a.first) + r + 1) & 3;
    if (tail) for (int i = lane(); i < 384; i += 32)
      tail[i] = i / 128 < count ? raw<Cards>(a, r + 1 - count + i / 128, i % 128) : __float2half(0.f);
    if (!count && at >= 0) {
      rotate<128>([&](int i) {
        float m = 0;
#pragma unroll
        for (int j = -3; j <= 0; ++j) m += float(raw<Cards>(a, r + j, i));
        return m * .25f;
      }, h(a.iknorm), angles + 64, [&](int i, float v) { h(a.index)[at / 4 * 128 + i] = __float2half_rn(v); });
    }
  }
}

__device__ __forceinline__ void score_row(A a, int first, int step, int r) {
  const int n = (*ints(a.first) + r + 1) / 4;
  if (ints(a.places)[r] == -2 || n <= 512) return;
  const float* iq = f(a.sums) + stride * r + 4096;
  for (int g = first; g < n; g += step) {
    const int physical = ints(a.table)[g / 4] * 4 + g % 4;
    const half* ik = h(a.index) + physical * 128;
    float total = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) total += fmaxf(0.f, dot(iq + j * 128, ik, 128));
    if (!lane()) f(a.scores)[r * (a.slots / 4) + g] = total * rsqrtf(128.f);
  }
}

__device__ __forceinline__ void qsa_find_256bin_bucket(
    uint32_t* __restrict__ s_hist, uint32_t* __restrict__ s_warp_tot,
    volatile uint32_t* s_chosen, volatile uint32_t* s_remaining,
    volatile uint32_t* s_chosen_cnt, int32_t tid, int32_t warp, int32_t lane) {
  const uint32_t r_cur = *s_remaining, my_cnt = (tid < 256) ? s_hist[255 - tid] : 0u;
  if (tid < 256) s_hist[255 - tid] = 0u;
  uint32_t w_sum = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t pv = __shfl_up_sync(0xffffffffu, w_sum, off);
    if (lane >= off) w_sum += pv;
  }
  if (tid < 256 && lane == 31) s_warp_tot[warp] = w_sum;
  __syncthreads();
  if (tid < 256) {
    uint32_t warp_base = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) warp_base += s_warp_tot[w];
    const uint32_t cur_inc = warp_base + w_sum, cur_exc = cur_inc - my_cnt;
    if (my_cnt > 0u && cur_exc < r_cur && cur_inc >= r_cur) {
      *s_chosen = static_cast<uint32_t>(255 - tid); *s_remaining = r_cur - cur_exc; *s_chosen_cnt = my_cnt;
    } else if (tid == 255 && cur_inc < r_cur) {
      *s_chosen = 0u; *s_remaining = 0u; *s_chosen_cnt = 0u;
    }
  }
  __syncthreads();
}

// Exclusive prefix count over 256 threads, in increasing group order.
__device__ int rank_of(bool selected, int& total) {
  __shared__ int counts[8];
  int w = threadIdx.x / 32;
  unsigned mask = __ballot_sync(~0u, selected);
  if (!lane()) counts[w] = __popc(mask);
  __syncthreads();
  int rank = __popc(mask & ((1u << lane()) - 1));
  total = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    total += counts[i];
    if (i < w) rank += counts[i];
  }
  __syncthreads();
  return rank;
}

__device__ __forceinline__ void select_row(A a, int r) {
  const int t = threadIdx.x, n = (*ints(a.first) + r + 1) / 4;
  if (ints(a.places)[r] == -2 || n <= 512) return;
  const float* scores = f(a.scores) + r * (a.slots / 4);
  __shared__ uint32_t hist[256], totals[8], remaining, bucket, count;
  hist[t] = 0;
  if (!t) remaining = 512;
  __syncthreads();
  uint32_t prefix = 0;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    const uint32_t mask = pass == 0 ? 0u : (~0u << (shift + 8u));
    for (int g = t; g < n; g += 256) {
      uint32_t key = __float_as_uint(scores[g]);
      if ((key & mask) == prefix) atomicAdd(hist + ((key >> shift) & 255), 1u);
    }
    __syncthreads();
    qsa_find_256bin_bucket(hist, totals, &bucket, &remaining, &count, t, t / 32, lane());
    prefix |= bucket << shift;
  }
  int tied = 0, seen = 0;
  for (int base = 0; base < n && seen < 512; base += 256) {
    int g = base + t, size;
    uint32_t key = g < n ? __float_as_uint(scores[g]) : 0;
    int order = rank_of(g < n && key == prefix, size);
    bool take = g < n && (key > prefix || (key == prefix && tied + order < int(remaining)));
    tied += size;
    int at = rank_of(take, size);
    if (take) ints(a.chosen)[512 * r + seen + at] = g;
    seen += size;
  }
}

__device__ inline half gated_value(float v, float scale, float gate) {
  return __float2half_rn(v * scale * sigmoid(gate));
}

#ifndef HONEYPOT_QWEN_WALK
#include "read_indexed.cuh"
#endif

template <int Heads, int Warps = 8>
struct Scratch {
  int offsets[2051];
  float data[Heads][2051], maxima[Heads][Warps];
};

// A short round gives each query a block to keep more processors busy.
template <int Cards = 1, int Heads, int Warps>
__device__ __forceinline__ void attend_row(A a, int head, int r, Scratch<Heads, Warps>& work) {
  static_assert(Warps == 8 || Warps == 32);
  constexpr int items = 64 / Warps;
  const int t = threadIdx.x, w = t / 32;
  half* output = h(a.output) + r * (4096 / Cards) + head * 256;
  if (ints(a.places)[r] == -2) {
#pragma unroll
    for (int j = 0; j < Heads; ++j) if (t < 256) output[j * 256 + t] = __float2half(0.f);
    return;
  }
  const int end = *ints(a.first) + r + 1, groups = end / 4;
  const int length = min(groups, 512) * 4 + end % 4;
  auto& offsets = work.offsets;
  auto& data = work.data;
  auto& maxima = work.maxima;
  for (int i = t; i < length; i += Warps * 32) {
    const int p = groups <= 512 ? i : i < 2048 ? 4 * ints(a.chosen)[r * 512 + i / 4] + i % 4 : groups * 4 + i - 2048;
    offsets[i] = (ints(a.table)[p / 16] * 16 + p % 16) * Layout<Cards>::kv + head / 8 * 256;
  }
  float q[Heads][8], peak[Heads];
#pragma unroll
  for (int j = 0; j < Heads; ++j) {
    peak[j] = -CUDART_INF_F;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      q[j][k] = f(a.sums)[r * stride + (head + j) * 256 + lane() + k * 32];
  }
  __syncthreads();
  for (int i = w; i < length; i += Warps) {
    const half* key = h(a.keys) + offsets[i] + lane();
    float dot[Heads] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float v = float(key[k * 32]);
#pragma unroll
      for (int j = 0; j < Heads; ++j) dot[j] = fmaf(q[j][k], v, dot[j]);
    }
#pragma unroll
    for (int j = 0; j < Heads; ++j) {
      const float s = honeypot::warp_sum(dot[j]) / 16;
      if (!lane()) data[j][i] = s;
      peak[j] = fmaxf(peak[j], s);
    }
  }
#pragma unroll
  for (int j = 0; j < Heads; ++j)
    if (!lane()) maxima[j][w] = peak[j];
  __syncthreads();
  float inverse[Heads];
#pragma unroll
  for (int j = 0; j < Heads; ++j) {
    const float top = honeypot::warp_max(maxima[j][t % Warps]);
    float denom = 0;
    if (t < 256) {
      for (int i = t; i < length; i += 256) {
        const float e = expf(data[j][i] - top);
        data[j][i] = e;
        denom += e;
      }
    }
    if constexpr (Warps == 8) {
      inverse[j] = 1.f / sum(denom);
    } else {
      // Keep the 256-lane softmax tree even with more score warps.
      __shared__ float mass[8];
      const float part = honeypot::warp_sum(denom);
      if (!lane() && w < 8) mass[w] = part;
      __syncthreads();
      inverse[j] = 1.f / honeypot::warp_sum(lane() < 8 ? mass[lane()] : 0.f);
      __syncthreads();
    }
  }

  // A sharded head gives each eighth of the sequence several warps.
  // They divide the columns, keeping every value dot in the original order.
  float accum[Heads][items] = {};
  const int col = (t % (Warps * 4)) * items;
  const int eighth = t / (Warps * 4);
  for (int i = eighth; i < length; i += 8) {
    const half* ptr = h(a.values) + offsets[i] + col;
    float2 values[items / 2];
    if constexpr (items == 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(ptr);
      values[0] = honeypot::as_floats(v.x);
      values[1] = honeypot::as_floats(v.y);
      values[2] = honeypot::as_floats(v.z);
      values[3] = honeypot::as_floats(v.w);
    } else {
#pragma unroll
      for (int k = 0; k < items / 2; ++k)
        values[k] = honeypot::as_floats(reinterpret_cast<const unsigned*>(ptr)[k]);
    }
#pragma unroll
    for (int j = 0; j < Heads; ++j) {
      const float weight = data[j][i];
#pragma unroll
      for (int k = 0; k < items / 2; ++k) {
        accum[j][2 * k] += weight * values[k].x;
        accum[j][2 * k + 1] += weight * values[k].y;
      }
    }
  }
  // All warps have finished with the probabilities before the space
  // becomes the partial values. No other block needs them.
  __syncthreads();
#pragma unroll
  for (int j = 0; j < Heads; ++j)
#pragma unroll
    for (int k = 0; k < items; ++k) data[j][t * items + k] = accum[j][k];
  __syncthreads();
  if (t >= 256) return;
#pragma unroll
  for (int j = 0; j < Heads; ++j) {
    float v = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) v += data[j][i * 256 + t];
    const float gate = float(h(a.projected)[r * Layout<Cards>::columns + (head + j) * 512 + 256 + t]);
    output[j * 256 + t] = gated_value(v, inverse[j], gate);
  }
}

}  // namespace honeypot::indexed

#ifndef HONEYPOT_QWEN_WALK
namespace {
using namespace honeypot::indexed;
template <int Cards>
__global__ void cache(A a) { cache_row<Cards>(a, warp(), blockIdx.y); }
__global__ void score(A a) { score_row(a, warp(), gridDim.x * 8, blockIdx.y); }
#include "qwen_attend.cuh"
__global__ void select_groups(A a) { select_row(a, blockIdx.x); }

template <int Heads, int Cards>
__global__ __launch_bounds__(Cards == 1 ? 256 : 1024) void attend(A a) {
  __shared__ Scratch<Heads, Cards == 1 ? 8 : 32> work;
  attend_row<Cards>(a, blockIdx.x * Heads, blockIdx.y, work);
}

template <int Cards>
int indexed(const char* name, A a, void* queue) {
  if (a.keep != (a.rows > 8 ? 1 : a.rows)) return honeypot::refuse(name, "wrong number of snapshots");
  if (a.slots % 16 || a.pages > a.slots / 16) return honeypot::refuse(name, "bad page count");
  constexpr int blocks = (Layout<Cards>::queries + 4 + Layout<Cards>::kv / 256 + 1 + 7) / 8;
  if (int e = honeypot::launch(name, cache<Cards>, dim3(blocks, a.rows), 256, a, queue)) return e;
  const bool few = a.rows <= 8;
  if (int e = honeypot::launch(name, few && Cards != 1 ? score : read_score, dim3(few ? 64 : 16, a.rows), 256, a, queue)) return e;
  if (int e = honeypot::launch(name, select_groups, a.rows, 256, a, queue)) return e;
  if (few && Cards == 1) return honeypot::launch(name, attend_round, dim3(16, a.rows), 256, a, queue);
  return honeypot::launch(name, few ? attend<1, Cards> : read_indexed<Cards>, dim3((few ? 16 : 4) / Cards, a.rows),
                          few && Cards != 1 ? 1024 : 256, a, queue);
}

honeypot::Kernels brought(cache<1>, cache<2>, cache<4>, score, read_score, select_groups, attend_round, attend<1, 1>, attend<1, 2>, attend<1, 4>,
                           read_indexed<1>, read_indexed<2>, read_indexed<4>);
using namespace honeypot::qwen;
const auto pair_project = projections<Projection<attention_indexed_project_t, 2, true>>();
const auto board_project = projections<Projection<attention_indexed_project_t, 4, true>>();
}

int32_t attention_indexed(const attention_indexed_t* d, void* queue) {
  return indexed<1>("attention_indexed", *d, queue);
}

int32_t attention_indexed_project(const attention_indexed_project_t* d, void* queue) {
  return honeypot::qwen::project_rank<true>("attention_indexed_project", *d, queue);
}

int32_t attention_indexed_part(const attention_indexed_part_t* d, void* queue) {
  constexpr auto name = "attention_indexed_part";
  if (d->cards != 2 && d->cards != 4) return honeypot::refuse(name, "expected two or four cards");
  const A a{d->rows, d->keep, d->pages, d->slots, d->first, d->places, d->table, d->projected,
            d->qnorm, d->knorm, d->iqnorm, d->iknorm, d->angles, d->past, d->history, d->keys, d->values,
            d->index, d->scores, d->chosen, d->sums, d->output};
  return d->cards == 2 ? indexed<2>(name, a, queue) : indexed<4>(name, a, queue);
}
#endif
