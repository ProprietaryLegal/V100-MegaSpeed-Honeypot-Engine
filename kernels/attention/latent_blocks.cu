// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/attention/qsa_topk.cu (radix selection and histogram scan).
// DeepSeek layer 20 uses maxima of eight. The last block always survives.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>

namespace {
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
  if (!(threadIdx.x & 31)) counts[w] = __popc(mask);
  __syncthreads();
  int rank = __popc(mask & ((1u << (threadIdx.x & 31)) - 1));
  total = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    total += counts[i];
    if (i < w) rank += counts[i];
  }
  __syncthreads();
  return rank;
}

template<int K, class Key, class Index>
__device__ void top(int n, int* out, Key key_at, Index id) {
  const int t = threadIdx.x;
  if (n <= K) {
    for (int j = t; j < K; j += 256) out[j] = j < n ? id(j) : -1;
    return;
  }
  __shared__ uint32_t hist[256], totals[8], remaining, bucket, count;
  hist[t] = 0;
  if (!t) remaining = K;
  __syncthreads();
  uint32_t prefix = 0;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(8 - pass * 8);
    const uint32_t mask = pass == 0 ? 0u : (~0u << (shift + 8u));
    for (int g = t; g < n; g += 256) {
      uint32_t key = key_at(g);
      if ((key & mask) == prefix) atomicAdd(hist + ((key >> shift) & 255), 1u);
    }
    __syncthreads();
    qsa_find_256bin_bucket(hist, totals, &bucket, &remaining, &count, t, t / 32, (threadIdx.x & 31));
    prefix |= bucket << shift;
  }
  int tied = 0, seen = 0;
  for (int base = 0; base < n && seen < K; base += 256) {
    int g = base + t, size;
    uint32_t key = g < n ? key_at(g) : 0;
    int order = rank_of(g < n && key == prefix, size);
    bool take = g < n && (key > prefix || (key == prefix && tied + order < int(remaining)));
    tied += size;
    int at = rank_of(take, size);
    if (take) out[seen + at] = id(g);
    seen += size;
  }
}

// Numeric order on finite half scores, with one key for both zeroes.
__device__ uint16_t ordered(half x) {
  uint16_t u = __half_as_ushort(x);
  if (!(u & 32767)) u = 0;
  return (u & 32768) ? 65535 - u : u | 32768;
}

template<class T>
__device__ int visible(T a, int row) {
  if (!static_cast<const uint8_t*>(a.valid)[row]) return 0;
  const uint64_t pos = static_cast<const uint64_t*>(a.positions)[row];
  return pos >= uint64_t(a.groups) ? a.groups : int(pos) + 1;
}

__global__ void shortlist(attention_latent_blocks_t a) {
  const int row = blockIdx.x, n = visible(a, row), size = (n + 7) / 8;
  const half* scores = static_cast<const half*>(a.scores) + size_t(row) * a.stride;
  uint16_t* peaks = static_cast<uint16_t*>(a.peaks) + row * ((a.groups + 7) / 8);
  if (size > 2048) {
    for (int g = threadIdx.x; g < size; g += 256) {
      int best = 65535;
      if (g + 1 < size) {
        best = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) best = max(best, int(ordered(scores[8*g + i])));
      }
      peaks[g] = best;
    }
    __syncthreads();
  }
  top<2048>(size, static_cast<int*>(a.blocks) + row * 2048,
            [&](int g) { return peaks[g]; }, [](int g) { return g; });
}

// The same from what `latent_share` or `eight_share` has written: the largest of each four neighbours, as `ordered` has them.
template <class T>
__global__ void quick(T a) {
  const int row = blockIdx.x, size = (visible(a, row) + 7) / 8;
  const uint32_t* fours = static_cast<const uint32_t*>(a.fours) + size_t(row) * ((a.groups + 511) / 512 * 64);
  auto peak = [&](int g) { return g + 1 < size ? max(fours[g] & 65535u, fours[g] >> 16) : 65535u; };
  top<2048>(size, static_cast<int*>(a.blocks) + row * 2048, peak, [](int g) { return g; });
}

__global__ void refine(attention_latent_refine_t a) {
  const int row = blockIdx.x, n = visible(a, row);
  const int size = min((n + 7) / 8, 2048) * 8 - ((8 - n % 8) % 8);
  const int* blocks = static_cast<const int*>(a.blocks) + row * 2048;
  const half* scores = static_cast<const half*>(a.scores) + size_t(row) * a.stride;
  // Check before multiplying. A damaged block can wrap back into range.
  // Use this same checked mapping when publishing the final row numbers.
  auto id = [&](int g) {
    unsigned block = blocks[g >> 3];
    if (block >= unsigned((n + 7) / 8) || block * 8 + (g & 7) >= unsigned(n)) {
      atomicCAS(static_cast<unsigned*>(a.status), 0u, 12u);
      return 0;
    }
    return int(block * 8 + (g & 7));
  };
  __shared__ uint16_t keys[16384];
  for (int g = threadIdx.x; g < size; g += 256) {
    const int at = id(g);
    keys[g] = ordered(scores[at]);
  }
  __syncthreads();
  top<512>(size, static_cast<int*>(a.chosen) + row * 512,
           [&](int g) { return keys[g]; }, id);
}

static honeypot::Kernels ready(shortlist, quick<attention_latent_short_t>, quick<attention_eight_short_t>, refine);
}  // namespace

int32_t attention_latent_blocks(const attention_latent_blocks_t* d, void* queue) {
  if (d->groups > d->stride) return honeypot::refuse(__func__, "short score row");
  return honeypot::launch(__func__, shortlist, d->rows, 256, *d, queue);
}

int32_t attention_latent_short(const attention_latent_short_t* d, void* queue) {
  return honeypot::launch(__func__, quick<attention_latent_short_t>, d->rows, 256, *d, queue);
}

int32_t attention_eight_short(const attention_eight_short_t* d, void* queue) {
  return honeypot::launch(__func__, quick<attention_eight_short_t>, d->rows, 256, *d, queue);
}

int32_t attention_latent_refine(const attention_latent_refine_t* d, void* queue) {
  if (d->groups > d->stride) return honeypot::refuse(__func__, "short score row");
  return honeypot::launch(__func__, refine, d->rows, 256, *d, queue);
}
