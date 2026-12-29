// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/gemm/nvfp4_qpn2_sota.cuh.
//
// One of eight eighths of the width: links/push.cu sends each card's eighths to its neighbours, experts/skinny.cu adds them in a block.
#pragma once

#include "panels.cuh"

namespace honeypot {

constexpr int Eighths = 8;

// One warp: an eighth of the width times a panel, for `Tiles` times eight rows. The rows lie as far apart as the columns. `row`: which rows this thread reads. `Sums`: one from the first
// value to the last, the bits of the round's multiplies with eight parts (crew.cuh), or two by turns.
template <int Sums, int Tiles>
__device__ __forceinline__ void multiply_eighth(const Matrix& m, const half* input, const int (&row)[Tiles], int panel, int eighth,
                                                Tile (&sum)[Tiles]) {
  const int lane = threadIdx.x & 31;
  const int mine = (m.width >> 4) / Eighths, first = eighth * mine;
  const size_t start = (size_t(panel) * (m.stride >> 4) + first) * 32 + lane;
  const uint2* codes = m.codes + start;
  const uint8_t* scales = m.scales + start;
  const half* a[Tiles];
#pragma unroll
  for (int i = 0; i < Tiles; ++i) a[i] = input + size_t(row[i]) * m.stride + size_t(first) * 16;

  static_assert(Sums == 1 || Sums == 2);
  Tile other[Tiles];
#pragma unroll
  for (int i = 0; i < Tiles; ++i) sum[i].clear(), other[i].clear();
  const auto eight = [&](uint32_t code, half2 by, int at) {
    half2 v01, v23, v45, v67;
    uint4 x[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; ++i) x[i] = __ldg(reinterpret_cast<const uint4*>(a[i] + at));
    values_of_panel(code, by, v01, v23, v45, v67);
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      sum[i].add_row_column(make_uint2(x[i].x, x[i].y), make_uint2(as_bits(v01), as_bits(v23)));
      (Sums == 2 ? other : sum)[i].add_row_column(make_uint2(x[i].z, x[i].w), make_uint2(as_bits(v45), as_bits(v67)));
    }
  };
  const auto group = [&](uint2 code, uint8_t scale) {
    const half2 by = scale_pair(scale);
    eight(code.x, by, 0);
    eight(code.y, by, 8);
#pragma unroll
    for (int i = 0; i < Tiles; ++i) a[i] += 16;
  };
  // The next group's codes are on their way while this one is multiplied. What a round reads once is read so that the
  // card's cache lets go of it first: the programs themselves lie there too.
  uint2 code = __ldcs(codes);
  uint8_t scale = __ldcs(scales);
#pragma unroll 2
  for (int i = 1; i < mine; ++i) {
    codes += 32;
    scales += 32;
    const uint2 next_code = __ldcs(codes);
    const uint8_t next_scale = __ldcs(scales);
    group(code, scale);
    code = next_code;
    scale = next_scale;
  }
  group(code, scale);
  if constexpr (Sums == 2)
#pragma unroll
    for (int i = 0; i < Tiles; ++i) sum[i].add(other[i]);
}

}  // namespace honeypot
