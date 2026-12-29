// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// A tile of a product, six rows and 32 columns, that several warps make together, in the order of PLI Labs' twelve-card build
// e1bc3acc3a2a355b (v41lean6/lean6.cu): each warp has a chain of the tile's inputs, and the chains are added from the first to the last.
#pragma once
#include "../common/five.cuh"
#include "../common/tensor.cuh"
#include <cuda_fp16.h>

#include <cstdint>

namespace honeypot::latent {
constexpr int Rows = 6, Panel = 32;

// Which line of a tile's left side a lane feeds; two of the eight are no rows and take the last one's.
__device__ __forceinline__ int line_of(int lane) { return min((lane & 3) + (lane >> 4) * 4, Rows - 1); }

// A warp's sums of a tile, [8 lanes' pairs]: what one warp hands to the next, and what the end adds up.
struct Sums {
  float2 of[4][32];
  __device__ __forceinline__ void put(const Tile& t) {
    const int lane = threadIdx.x & 31;
    of[0][lane] = {t.v0, t.v1}, of[1][lane] = {t.v2, t.v3}, of[2][lane] = {t.v4, t.v5}, of[3][lane] = {t.v6, t.v7};
  }
  __device__ __forceinline__ Tile get() const {
    const int lane = threadIdx.x & 31;
    const float2 a = of[0][lane], b = of[1][lane], c = of[2][lane], d = of[3][lane];
    return {a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
  }
  // Columns 2 pair and 2 pair + 1 of a row.
  __device__ __forceinline__ float2 at(int row, int pair) const {
    return of[(pair >> 1 & 1) * 2 + (row >> 1 & 1)][(row >> 2) * 16 + (pair >> 2) * 4 + (pair & 1) * 2 + (row & 1)];
  }
};
// The chains' sums of two columns of a row, not yet rounded.
template <int Chains>
__device__ __forceinline__ float2 chained(const Sums* chain, int row, int pair) {
  float2 sum{};
#pragma unroll
  for (int c = 0; c < Chains; ++c) {
    const float2 part = chain[c].at(row, pair);
    sum.x += part.x, sum.y += part.y;
  }
  return sum;
}
__device__ __forceinline__ half2 rounded(float2 v) { return __floats2half2_rn(v.x, v.y); }

// 32 inputs of the lane's line, `Apart` places from eight to eight, times 32 weights of its column.
template <int Apart = 1>
__device__ __forceinline__ void thirty_two(Tile& sum, const uint4* in, const uint32_t (&w)[16]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint4 v = in[j * Apart];
    sum.add_row_column(make_uint2(v.x, v.y), make_uint2(w[4 * j], w[4 * j + 1]));
    sum.add_row_column(make_uint2(v.z, v.w), make_uint2(w[4 * j + 2], w[4 * j + 3]));
  }
}
// 128 inputs times a group of five-bit weights.
template <int Apart = 1>
__device__ __forceinline__ void multiply(Tile& sum, const uint4* in, const five::Group& g) {
  const uint32_t high[4] = {g.high.x, g.high.y, g.high.z, g.high.w}, scale[4] = {g.scale.x, g.scale.y, g.scale.z, g.scale.w};
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    uint32_t w[16];
    five::unpack(g.code[step], high[step], scale[step], w);
    thirty_two<Apart>(sum, in + step * 4 * Apart, w);
  }
}
}  // namespace honeypot::latent
