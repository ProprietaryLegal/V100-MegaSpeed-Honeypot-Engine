// SPDX-License-Identifier: Apache-2.0
// PLI Labs, Nano's exact radix selection. Keep full FP32 index scores,
// including the order of accumulation and stable ties across prefix cuts.
#pragma once
#include "../state/rows.cuh"
#include "../include/attention_doors.h"

namespace honeypot::nano_attention {
using namespace honeypot::rows;
using Desc = attention_nano_read_t;
constexpr int K = 2048;

__device__ const half* lookup(Desc a, int slot, int t) {
  int physical = ints(a.table)[slot * a.pages + t / 16] * 16 + t % 16;
  return h(a.cache) + physical * 640;
}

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
__device__ unsigned before(unsigned n) {
  __shared__ unsigned totals[Threads / 32];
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
    unsigned block = lane() < Threads / 32 ? totals[lane()] : 0;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      unsigned x = __shfl_up_sync(~0u, block, d);
      if (lane() >= d) block += x;
    }
    if (lane() < Threads / 32) totals[lane()] = block;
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
      for (int base = 0; base < n; base += Threads) {
        const int i = base + t;
        const unsigned key = i < n ? at(i) : 0;
        const bool live = i < n && (key & mask) == prefix;
        const unsigned voters = __ballot_sync(~0u, live);
        if (live) {
          // Most first bytes are alike. Send one count per distinct byte.
          const unsigned bin = (key >> shift) & 255;
          const unsigned peers = __match_any_sync(voters, bin);
          if (lane() == __ffs(peers) - 1) atomicAdd(hist + bin, unsigned(__popc(peers)));
        }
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

  __device__ void keep(int n, int kept, int start, int* positions, float* scores, const int* candidates) {
    int t = threadIdx.x;
    unsigned ahead = 0, ties = 0;
#pragma unroll
    for (int i = 0; i < Run; ++i) {
      if (t * Run + i >= n) continue;
      unsigned key = at(t * Run + i);
      if (key < bound) ahead |= 1u << i;
      if (key == bound) ties |= 1u << i;
    }
    unsigned counts = before(__popc(ahead) + (unsigned(__popc(ties)) << 16));
    unsigned equal = min(left, counts >> 16);
    unsigned out = (counts & 65535) + equal;
    for (unsigned bits = ahead | ties; bits; bits &= bits - 1) {
      int i = __ffs(bits) - 1;
      if ((ties & (1u << i)) && equal++ >= left) continue;
      int j = t * Run + i;
      positions[out] = j < kept ? prior[j] : candidates ? candidates[j - kept] : start + j - kept;
      scores[out++] = score_of(at(j));
    }
    __syncthreads();
  }
};

__device__ __forceinline__ void reduce(Desc a, Pool& pool, int r, int slot, int start, int kept,
                                       int n, int* dest, float* saved, const int* candidates) {
  for (int i = threadIdx.x; i < kept; i += Threads) {
    pool.prior[i] = dest[i];
    pool.at(i) = ordered(saved[i]);
  }
  // A half warp scores one key. Keep both columns sixteen apart
  // together and add them before the four shorter butterfly steps.
  const int col = lane() & 15;
  const unsigned mask = 0xffffu << (lane() & 16);
  float q[4][2][4], weight[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    weight[k] = float(h(a.raw)[r * 132 + 128 + k]);
    const half* in = h(a.iq) + r * 512 + k * 128;
#pragma unroll
    for (int side = 0; side < 2; ++side)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        q[k][side][i] = float(in[i * 32 + side * 16 + col]);
  }
  for (int j = kept + threadIdx.x / 16; j < n; j += Threads / 16) {
    const half* index = lookup(a, slot, candidates ? candidates[j - kept] : start + j - kept) + 512;
    float sums[4][2] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float x = float(index[i * 32 + side * 16 + col]);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          sums[k][side] = fmaf(q[k][side][i], x, sums[k][side]);
      }
    }
    float score = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float v = sums[k][0] + sums[k][1];
#pragma unroll
      for (int off = 8; off; off >>= 1)
        v += __shfl_xor_sync(mask, v, off, 16);
      score = fmaf(weight[k], fmaxf(v, 0.f), score);
    }
    if (!col) pool.at(j) = ordered(score * rsqrtf(512.f));
  }
  __syncthreads();
  pool.cut(n);
  pool.keep(n, kept, start, dest, saved, candidates);
}

__device__ __forceinline__ void select_row(Desc a, int r) {
  __shared__ Pool pool;
  int slot = ints(a.where_at)[r * 2], count = ints(a.where_at)[r * 2 + 1] + 1;
  int* dest = ints(a.picked) + r * K;
  if (slot < 0) return;
  if (count <= K) {
    for (int j = threadIdx.x; j < K; j += Threads) dest[j] = j < count ? j : -1;
    return;
  }
  float* saved = f(a.scores) + r * K;
  // Any position discarded by a prefix already has K better predecessors.
  for (int start = 0; start < count;) {
    int kept = start ? K : 0;
    int n = min(8192, count - start + kept);
    reduce(a, pool, r, slot, start, kept, n, dest, saved, nullptr);
    start += n - kept;
  }
}

__global__ void __launch_bounds__(Threads) select_keys(Desc a) {
  select_row(a, blockIdx.x);
}

}  // namespace honeypot::nano_attention
