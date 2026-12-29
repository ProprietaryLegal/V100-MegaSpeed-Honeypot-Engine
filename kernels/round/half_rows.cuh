// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common/tensor.cuh"
#include "../include/multiply_doors.h"
#include <cuda_fp16.h>

namespace honeypot::project {

union WarpStrip {
  uint4 weights[4][8][8];
  float2 sums[4][8][4];
};

template <bool Solo>
struct Strip {
  WarpStrip part[4];
  __device__ float2& at(int piece, int row, int pair) {
    return part[piece / 4].sums[piece % 4][row][pair];
  }
};

// The first row fits in a contiguous array across the four warps.
template <>
struct Strip<true> {
  WarpStrip part[4];
  float2 first[16][4];
  __device__ float2& at(int piece, int, int pair) { return first[piece][pair]; }
};

// Four warps take eight columns. A 256-thread walk block takes two
// such sets, including the wait in both even on a partial last set.
template <bool Solo, bool Paired = false, class Product>
__device__ __forceinline__ void multiply(const Product& a, int panel, int warp, int lane, Strip<Solo>& strip) {
  const Seat seat(lane);
  const int col = panel * 8;
  const int piece = 4 * warp + seat.group, span = a.width / 16;
  const int row = Solo || seat.line >= a.rows ? 0 : seat.line;
  Tile s{};
  const bool live = !Paired || col < a.columns;
  if (live) {
    // Read each 128-byte strip in order, then turn it inside the warp.
#pragma unroll 1
    for (int k = 0; k < span; k += 64) {
      const int at = (4 * warp + lane / 8) * span + k + (lane % 8) * 8;
      uint4 vectors[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const auto* p = static_cast<const half*>(a.matrix) + size_t(col + i) * a.width + at;
        vectors[i] = __ldcs(reinterpret_cast<const uint4*>(p));
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) strip.part[warp].weights[lane / 8][i][(lane % 8) ^ i] = vectors[i];
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint4 left = a.left(row, piece * span + k + i * 8);
        const uint4 right = strip.part[warp].weights[seat.group][seat.line][i ^ seat.line];
        s.add_row_column(make_uint2(left.x, left.y), make_uint2(right.x, right.y));
        s.add_row_column(make_uint2(left.z, left.w), make_uint2(right.z, right.w));
      }
      __syncwarp();
    }
    // Use only this warp's quarter of the strip before the block meets.
    if (!Solo || !seat.row) {
      const int c = (seat.column & 7) / 2;
      strip.at(piece, seat.row, c) = make_float2(s.v0, s.v1);
      strip.at(piece, seat.row, c + 2) = make_float2(s.v4, s.v5);
      if constexpr (!Solo) {
        strip.at(piece, seat.row + 2, c) = make_float2(s.v2, s.v3);
        strip.at(piece, seat.row + 2, c + 2) = make_float2(s.v6, s.v7);
      }
    }
  }
  __syncthreads();
  if (live && !warp && lane / 4 < (Solo ? 1 : a.rows)) {
    float2 total{};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float2 v = strip.at(i, lane / 4, lane % 4);
      total.x += v.x;
      total.y += v.y;
    }
    a.store(lane / 4, col + 2 * (lane % 4), total.x, total.y);
  }
}

// The list supplies the raw half_rows door. The builder gives this step
// whole eight-column panels, a width divisible by 1024 and 1..8 rows.
// A participating block reports once, after both of its strips finish.
struct WalkProduct : multiply_half_rows_t {
  __device__ uint4 left(int r, int k) const {
    return *reinterpret_cast<const uint4*>(static_cast<const half*>(input) + r * width + k);
  }
  __device__ void store(int r, int c, float x, float y) const {
    auto* p = static_cast<half*>(output) + size_t(r) * columns + c;
    *reinterpret_cast<half2*>(p) = __floats2half2_rn(x, y);
  }
};

template <bool Solo, class Here>
__device__ __forceinline__ void paired(Here& here, const WalkProduct& a) {
  static_assert(2 * sizeof(Strip<Solo>) <= 9472 * sizeof(float));
  auto* strips = reinterpret_cast<Strip<Solo>*>(here.room());
  const int warp = threadIdx.x / 32, side = warp / 4;
  const int stride = 2 * here.step().blocks;
  // One lane per aligned 128-byte strip of the first pair. The input
  // still belongs to the previous step, the matrix is immutable.
  const int lane = threadIdx.x % 32;
  const int col = (here.block() * 2 + side) * 8 + lane % 8;
  if (col < a.columns) {
    const int offset = (4 * (warp % 4) + lane / 8) * (a.width / 16);
    const auto* p = static_cast<const half*>(a.matrix) + size_t(col) * a.width + offset;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
  }
  here.wait();
  for (int base = here.block() * 2; base < a.columns / 8; base += stride) {
    multiply<Solo, true>(a, base + side, warp % 4, threadIdx.x % 32, strips[side]);
    // The last warp to store a pair must finish before its strip is reused.
    if (base + stride < a.columns / 8) __syncthreads();
  }
  here.block_tells();
}

template <class Here>
__device__ __forceinline__ void step(Here& here) {
  const WalkProduct a{here.step().template as<multiply_half_rows_t>()};
  if (a.rows == 1) paired<true>(here, a);
  else paired<false>(here, a);
}

}  // namespace honeypot::project
