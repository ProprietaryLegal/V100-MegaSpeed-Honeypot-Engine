// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/tensor.cuh"
#include <cuda_fp16.h>

namespace honeypot::qwen {

// Each warp transposes four 64-half strips in its own room. Once it
// finishes the product it leaves four of the sixteen sums there instead.
union PairWarp {
  uint4 weight[4][8][8];
  float2 sum[4][16][4];
};

template<int Width, class D>
__device__ __forceinline__ void pair(const D& d, PairWarp* room) {
  constexpr int Span = Width / 16;
  static_assert(Span % 64 == 0);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int col = blockIdx.x * 8;
  const Seat seat(lane);
  const int piece = 4 * warp + seat.group;
  PairWarp& w = room[warp];
  Tile part[2]{};
#pragma unroll 1
  for (int k = 0; k < Span; k += 64) {
    const int at = (warp * 4 + lane / 8) * Span + k + lane % 8 * 8;
    uint4 load[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const auto* p = static_cast<const half*>(d.matrix) + (col + i) * Width + at;
      load[i] = __ldcs(reinterpret_cast<const uint4*>(p));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) w.weight[lane / 8][i][(lane % 8) ^ i] = load[i];
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 b = w.weight[seat.group][seat.line][i ^ seat.line];
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
        const int row = tile * 8 + seat.line;
        const int offset = (row < d.rows ? row : 0) * Width + piece * Span + k + i * 8;
        const uint4 a = static_cast<const uint4*>(d.input)[offset / 8];
        part[tile].add_row_column(make_uint2(a.x, a.y), make_uint2(b.x, b.y));
        part[tile].add_row_column(make_uint2(a.z, a.w), make_uint2(b.z, b.w));
      }
    }
    __syncwarp();
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = 8 * i + seat.row, c = (seat.column & 7) / 2;
    auto& s = w.sum[seat.group];
    s[r][c] = make_float2(part[i].v0, part[i].v1);
    s[r][c + 2] = make_float2(part[i].v4, part[i].v5);
    s[r + 2][c] = make_float2(part[i].v2, part[i].v3);
    s[r + 2][c + 2] = make_float2(part[i].v6, part[i].v7);
  }
  __syncthreads();
  const int row = threadIdx.x / 4, c = lane % 4;
  if (row < d.rows) {
    float2 total{};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float2 v = room[i / 4].sum[i % 4][row][c];
      total.x += v.x;
      total.y += v.y;
    }
    d.store(row, col + 2 * c, total.x, total.y);
  }
}
}
