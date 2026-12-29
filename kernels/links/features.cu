// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// Panel arithmetic from 1CatRT 651a55f5cd (Apache-2.0), csrc/sm70/kernels/gemm/nvfp4_qpn2_sota.cuh.
// Adapted from kernels/draft/context.cu. Preserve the five-tap reduction
// order, selecting only the rank’s tiles in the retained window.
#include "../draft/shared.cuh"
#include "rows.cuh"
#include "../common/nvfp4.cuh"
#include "../common/tensor.cuh"

namespace honeypot::drafting {
namespace {

__global__ void tap(links_tap_t d) {
  constexpr int Row = H / 8;
  const int row = (blockIdx.x / 128 * d.cards + d.rank) * 128 + blockIdx.x % 128;
  if (row >= d.rows) return;
  for (int col = threadIdx.x; col < Row; col += blockDim.x)
    write<uint4>(d.taps)[(row * 5 + d.tap) * Row + col] = read<uint4>(d.input)[row * Row + col];
}

// Decode once for a 64 by 128 block. Retain the original split into
// eighths of K, with separate even and odd accumulators in each eighth.
// A warp holds 32 by 32 output values, so all three sums fit in registers.
constexpr int Lines = 64, Cols = 128, Steps = 5 * H / 32;
static_assert(Steps % 8 == 0 && H % Cols == 0);

struct Stage {
  uint4 x[Lines][4];
  uint4 w[Cols][4];
};

__device__ __forceinline__ int skew(int i) { return (i >> 1 & 1) | (i >> 3 & 1) << 1; }

struct Load {
  const uint4* x;
  const uint2* bits;
  const uint8_t* scale;
  uint4 row;
  uint2 codes;
  uint8_t s;

  __device__ __forceinline__ void fetch(int n) {
    row = __ldcs(x + n * 4);
    codes = __ldcs(bits + n * 64);
    s = __ldcs(scale + n * 64);
  }

  __device__ __forceinline__ void place(Stage& into, const Seat& seat) const {
    const int t = threadIdx.x, r = t >> 2;
    into.x[r][(t & 3) ^ skew(r)] = row;
    const int col = (t >> 6) * 32 + seat.group * 8 + seat.line;
    const int at = ((t >> 5 & 1) * 2) ^ skew(col);
    const half2 by = scale_pair(s);
    const auto unpack = [by](uint32_t v) {
      half2 a, b, c, d;
      values_of_panel(v, by, a, b, c, d);
      return make_uint4(as_bits(a), as_bits(b), as_bits(c), as_bits(d));
    };
    into.w[col][at] = unpack(codes.x);
    into.w[col][at ^ 1] = unpack(codes.y);
  }
};

__global__ __launch_bounds__(256, 1) void features(links_features_t d) {
  const int t = threadIdx.x, warp = t / 32;
  const Seat seat(t % 32);
  const int tile = (d.first / 128 / d.cards + blockIdx.y / 2) * d.cards + d.rank;
  const int begin = max(d.first, tile * 128);
  const int end = min(d.first + d.rows, tile * 128 + 128);
  const int at_row = begin + blockIdx.y % 2 * Lines;
  if (at_row >= end) return;
  const int first = at_row - d.first;
  const int at = (blockIdx.x * 4 + (t >> 6)) * Steps * 64 + (t & 63);
  const int row = first + (at_row + (t >> 2) < end ? t >> 2 : 0);
  Load load{read<uint4>(d.taps) + row * Steps * 4 + (t & 3),
            read<uint2>(d.codes) + at, read<uint8_t>(d.scales) + at, {}, {}, 0};
  __shared__ Stage buffer[2];
  load.fetch(0);
  load.place(buffer[0], seat);
  load.fetch(1);
  const int y = (warp >> 2) * 32 + (seat.group >> 1) * 8;
  const int x = (warp & 3) * 32 + (seat.group & 1) * 8;
  const int r = y + seat.line, c = x + seat.line;
  Tile total[2][2]{};
  __syncthreads();
#pragma unroll 1
  for (int piece = 0; piece < 8; ++piece) {
    Tile even[2][2]{}, odd[2][2]{};
#pragma unroll 1
    for (int i = 0; i < Steps / 8; ++i) {
      const int n = piece * (Steps / 8) + i;
      const Stage& now = buffer[n & 1];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint4 a[] = {now.x[r][k ^ skew(r)], now.x[r+16][k ^ skew(r)]};
        const uint4 b[] = {now.w[c][k ^ skew(c)], now.w[c+16][k ^ skew(c)]};
        if (k == 0) {
          load.place(buffer[(n + 1) & 1], seat);
          if (n + 2 < Steps) load.fetch(n + 2);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            even[j][p].add_row_column(make_uint2(a[j].x, a[j].y), make_uint2(b[p].x, b[p].y));
            odd[j][p].add_row_column(make_uint2(a[j].z, a[j].w), make_uint2(b[p].z, b[p].w));
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        even[j][p].add(odd[j][p]);
        total[j][p].add(even[j][p]);
      }
    }
  }
  const float scale = d.scale * Undone;
  const auto put = [&](int line, int col, float a, float b, float c, float e) {
    if (at_row + line >= end) return;
    half* out = write<half>(d.output) + (first + line) * H + blockIdx.x * Cols + col;
    *reinterpret_cast<half2*>(out) = __floats2half2_rn(a * scale, b * scale);
    *reinterpret_cast<half2*>(out + 4) = __floats2half2_rn(c * scale, e * scale);
  };
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int line = y + seat.row + j * 16, col = x + (seat.column & 7) + p * 16;
      const auto& v = total[j][p];
      put(line, col, v.v0, v.v1, v.v4, v.v5);
      put(line + 2, col, v.v2, v.v3, v.v6, v.v7);
    }
  }
}

const Kernels kernels(tap, features);

bool valid(int rank, int cards, int rows) {
  return (cards == 2 || cards == 4) && rank >= 0 && rank < cards && pass_rows(rows);
}

} // namespace
} // namespace honeypot::drafting

using namespace honeypot;
using namespace honeypot::drafting;

int32_t links_tap(const links_tap_t* d, void* queue) {
  if (!valid(d->rank, d->cards, d->rows) || d->rows <= 80 || d->tap < 0 || d->tap >= 5)
    return refuse("links_tap", "bad rank, rows or tap");
  const int wave = 128 * d->cards;
  return launch("links_tap", tap, (d->rows + wave - 1) / wave * 128, 256, *d, queue);
}

int32_t links_features(const links_features_t* d, void* queue) {
  if (!valid(d->rank, d->cards, d->rows) || d->first < 0 || d->first > 8192 - d->rows)
    return refuse("links_features", "bad rank or retained window");
  const int wave = 128 * d->cards;
  const int waves = (d->first % wave + d->rows + wave - 1) / wave;
  return launch("links_features", features, dim3(H / Cols, waves * (128 / Lines)), 256, *d, queue);
}
