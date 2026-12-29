// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "nano_rows.cuh"
#include <algorithm>
#include <cooperative_groups.h>

namespace honeypot::nano::search {
using namespace rows;
using namespace attention;

// The low keys come first, including lower positions at a tie. Signed
// zeros compare equal. Relative order of surviving positions never changes.
__device__ unsigned ordered(float x) {
  unsigned bits = __float_as_uint(x == 0.f ? 0.f : x);
  return bits & 0x80000000u ? bits : bits ^ 0x7fffffffu;
}

__device__ float score_of(unsigned key) {
  return __uint_as_float(key & 0x80000000u ? key : key ^ 0x7fffffffu);
}

constexpr int Threads = 512;
constexpr int Run = 8192 / Threads;

// Exclusive prefix over the block. The two counts used for compaction
// fit side by side, since neither can exceed 8192.
template <int Block = Threads>
__device__ unsigned before(unsigned n) {
  __shared__ unsigned totals[Block / 32];
  unsigned sum = n;
  int w = threadIdx.x / 32;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    unsigned x = __shfl_up_sync(~0u, sum, d);
    if (lane() >= d) sum += x;
  }
  if (lane() == 31) totals[w] = sum;
  __syncthreads();
  if (w == 0) {
    unsigned block = lane() < Block / 32 ? totals[lane()] : 0;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      unsigned x = __shfl_up_sync(~0u, block, d);
      if (lane() >= d) block += x;
    }
    if (lane() < Block / 32) totals[lane()] = block;
  }
  __syncthreads();
  if (w) sum += totals[w - 1];
  __syncthreads();
  return sum - n;
}

struct Pool {
  // Padding after each 32 keys spreads consecutive runs over all banks.
  unsigned keys[256][33];
  unsigned hist[256], bound, left;
  int prior[K];

  __device__ unsigned& at(int i) { return keys[i / 32][i % 32]; }

  __device__ void cut(int n) {
    const int t = threadIdx.x;
    unsigned prefix = 0, mask = 0, want = K;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (t < 256) hist[t] = 0;
      __syncthreads();
      for (int i = t; i < n; i += Threads) {
        unsigned key = at(i);
        if ((key & mask) == prefix) atomicAdd(hist + ((key >> shift) & 255), 1u);
      }
      __syncthreads();
      const unsigned start = before(t < 256 ? hist[t] : 0);
      if (t < 256 && start < want && want <= start + hist[t]) {
        bound = prefix | (unsigned(t) << shift);
        left = want - start;
      }
      __syncthreads();
      prefix = bound;
      want = left;
      mask |= 255u << shift;
      __syncthreads();
    }
  }

  template <int Block = Threads>
  __device__ void keep(int n, int kept, int start, int* positions, float* scores) {
    constexpr int Each = Threads * Run / Block;
    static_assert(Each <= 32 && Each * Block == Threads * Run);
    int t = threadIdx.x;
    unsigned ahead = 0, ties = 0;
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      if (t * Each + i >= n) continue;
      unsigned key = at(t * Each + i);
      if (key < bound) ahead |= 1u << i;
      if (key == bound) ties |= 1u << i;
    }
    unsigned counts = before<Block>(__popc(ahead) + (unsigned(__popc(ties)) << 16));
    unsigned equal = min(left, counts >> 16);
    unsigned out = (counts & 65535) + equal;
    for (unsigned bits = ahead | ties; bits; bits &= bits - 1) {
      int i = __ffs(bits) - 1;
      if ((ties & (1u << i)) && equal++ >= left) continue;
      int j = t * Each + i;
      positions[out] = j < kept ? prior[j] : start + j - kept;
      scores[out++] = score_of(at(j));
    }
    __syncthreads();
  }
};

// Each lane needs the same four columns for every index key.
struct Index {
  float q[4][4], weight[4];

  __device__ Index(attention_sparse_mqa_t a, int r) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      weight[k] = float(h(a.raw)[r * 132 + 128 + k]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        q[k][i] = float(h(a.iq)[r * 512 + k * 128 + i * 32 + lane()]);
    }
  }

  template <bool Compact = false>
  __device__ unsigned key(const half* index) const {
    float dots[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float x;
      if constexpr (Compact) {
        const int8_t* code = reinterpret_cast<const int8_t*>(index);
        const float* scale = reinterpret_cast<const float*>(code + 128);
        x = float(__float2half_rn(float(code[i * 32 + lane()]) * scale[i / 2]));
      } else {
        x = float(index[i * 32 + lane()]);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) dots[k] = fmaf(q[k][i], x, dots[k]);
    }
    float score = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      score += weight[k] * fmaxf(honeypot::warp_sum(dots[k]), 0.f);
    return ordered(score * rsqrtf(512.f));
  }
};

#include "nano_regions.cuh"

}  // namespace honeypot::nano::search
