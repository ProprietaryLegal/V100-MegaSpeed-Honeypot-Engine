// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/attention/paged_attn_common.cuh.
//
// Tiles of 32 keys against up to 64 queries, heads of 128: scores Q K^T and sums P V on the tensor cores.
#pragma once

#include "../common/tensor.cuh"
#include "../common/warp.cuh"

namespace honeypot {

constexpr int Head = 128;

__device__ __forceinline__ float exp2_fast(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Where four neighbouring halves of a row lie in shared memory. The rows are staggered, so that the threads of a warp,
// which read different rows at once, find their values in different banks.
__device__ __forceinline__ int staggered(int row, int quad) {
  return quad ^ ((row & 1) | (row & 2) << 2 | (row & 8) >> 2 | (row & 16) >> 2);
}

// Over the eight threads that hold one row of a tile.
__device__ __forceinline__ float row_max(float value) {
  value = fmaxf(value, __shfl_xor_sync(~0u, value, 2));
  value = fmaxf(value, __shfl_xor_sync(~0u, value, 4));
  return fmaxf(value, __shfl_xor_sync(~0u, value, 8));
}
__device__ __forceinline__ float row_sum(float value) {
  value += __shfl_xor_sync(~0u, value, 2);
  value += __shfl_xor_sync(~0u, value, 4);
  value += __shfl_xor_sync(~0u, value, 8);
  return value;
}

// Scores of 8 queries and 32 keys, both staggered in shared memory.
__device__ __forceinline__ void add_scores(Tile& scores, const half* queries, const half* keys, int query, int key) {
  const uint2* q = reinterpret_cast<const uint2*>(queries + query * Head);
  const uint2* k = reinterpret_cast<const uint2*>(keys + key * Head);
  const int q_at = staggered(query, 0), k_at = staggered(key, 0);
#pragma unroll 4
  for (int quad = 0; quad < Head / 4; ++quad) scores.add_row_column(q[quad ^ q_at], k[quad ^ k_at]);
}

// The 128 numbers a head makes of its values: four tiles beside each other.
struct Wide {
  Tile t0, t1, t2, t3;
  __device__ __forceinline__ void clear() {
    t0.clear();
    t1.clear();
    t2.clear();
    t3.clear();
  }
  __device__ __forceinline__ void scale(float upper, float lower) {
    t0.scale(upper, lower);
    t1.scale(upper, lower);
    t2.scale(upper, lower);
    t3.scale(upper, lower);
  }
};

// Adds weights times values of 32 keys. `weights`: the thread's row of them; the values lie staggered.
__device__ __forceinline__ void add_values(Wide& out, const half* weights, const half* values, const Seat& seat, int line) {
  const int quad = seat.group * 2 + (line >> 2);
#pragma unroll
  for (int key = 0; key < 32; key += 4) {
    const uint2 p = *reinterpret_cast<const uint2*>(weights + key);
    const int row = key + (line & 3);
    const uint2* v = reinterpret_cast<const uint2*>(values + row * Head);
    const int at = staggered(row, 0);
    const uint2 v0 = v[quad ^ at], v1 = v[(quad + 8) ^ at], v2 = v[(quad + 16) ^ at], v3 = v[(quad + 24) ^ at];
    out.t0.add_row_row(p, v0);
    out.t1.add_row_row(p, v1);
    out.t2.add_row_row(p, v2);
    out.t3.add_row_row(p, v3);
  }
}

}  // namespace honeypot
