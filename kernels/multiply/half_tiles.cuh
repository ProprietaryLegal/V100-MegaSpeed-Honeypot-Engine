// SPDX-License-Identifier: Apache-2.0
// FP16 rows against FP16 rows. The width is a multiple of 32 times the number of pieces, the
// column count a multiple of eight. Both shapes add the same
// partial products in order, with one rounding at the destination.
#pragma once
#include "../common/door.hpp"
#include "../common/tensor.cuh"
#include "../common/warp.cuh"

namespace honeypot::dense {

__device__ __forceinline__ uint4 eight(const half* p) {
  return *reinterpret_cast<const uint4*>(p);
}

// One block owns eight rows by eight columns. Each warp
// computes four independent pieces of the dot products.
template <class Product, int Pieces>
__device__ __forceinline__ void few_tile(Product a, int first, int col) {
  const int t = threadIdx.x;
  const Seat seat(t & 31);
  const int piece = 4 * (t >> 5) + seat.group;
  const int row = first + seat.line < a.rows ? first + seat.line : first;
  const int span = a.width / Pieces;
  Tile part;
  part.clear();
#pragma unroll 2
  for (int k = 0; k < span; k += 32) {
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
      const int at = piece * span + k + j;
      const uint4 x = a.left(row, at), w = a.right(col + seat.line, at);
      part.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
      part.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
    }
  }
  __shared__ float2 sums[Pieces][8][4];
  const int c = (seat.column & 7) >> 1;
  sums[piece][seat.row][c] = make_float2(part.v0, part.v1);
  sums[piece][seat.row + 2][c] = make_float2(part.v2, part.v3);
  sums[piece][seat.row][c + 2] = make_float2(part.v4, part.v5);
  sums[piece][seat.row + 2][c + 2] = make_float2(part.v6, part.v7);
  __syncthreads();
  if (t < 32 && first + t / 4 < a.rows) {
    float2 total{};
#pragma unroll
    for (int i = 0; i < Pieces; ++i) {
      const float2 v = sums[i][t / 4][t % 4];
      total.x += v.x;
      total.y += v.y;
    }
    a.store(first + t / 4, col + 2 * (t % 4), total.x, total.y);
  }
}

template <class Product, int Pieces>
__global__ void few(Product a) {
  if constexpr (requires { a.side(); }) {
    if (blockIdx.x * 8 >= a.columns) {
      a.side();
      return;
    }
  }
  few_tile<Product, Pieces>(a, 8 * blockIdx.y, 8 * blockIdx.x);
}

// Each stage holds 32 values of 128 inputs and 128 columns. Stagger
// the four vectors of a row across banks, as for the panels in tall.cu.
struct Stage {
  uint4 x[128][4], w[128][4];

  __device__ static __forceinline__ int slot(int r, int k) {
    return k ^ ((r >> 1) & 1) ^ ((r >> 2) & 2);
  }
};

template <class Product, int Pieces>
__device__ __forceinline__ void many_tile(Product a, int first, int col) {
  __shared__ Stage stage[2];
  const int t = threadIdx.x, warp = t / 32;
  const Seat seat(t % 32);
  const int y = (warp / 2) * 32, x = (warp % 2) * 64;
  uint4 left[2], right[2];
  const auto fetch = [&](int step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = t / 4 + i * 64, k = step * 32 + (t % 4) * 8;
      left[i] = first + r < a.rows ? a.left(first + r, k) : uint4{};
      right[i] = col + r < a.columns ? a.right(col + r, k) : uint4{};
    }
  };
  const auto put = [&](Stage& s) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = t / 4 + i * 64, k = Stage::slot(r, t % 4);
      s.x[r][k] = left[i];
      s.w[r][k] = right[i];
    }
  };
  fetch(0);
  put(stage[0]);
  const int steps = a.width / 32, span = steps / Pieces;
  Tile total[4][2]{}, part[4][2]{};
  __syncthreads();
  int end = span;
#pragma unroll 1
  for (int step = 0; step < steps; ++step) {
    if (step + 1 < steps) fetch(step + 1);
    const Stage& now = stage[step & 1];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint4 b[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = x + j * 32 + seat.group * 8 + seat.line;
        b[j] = now.w[c][Stage::slot(c, k)];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = y + i * 8 + seat.line;
        const uint4 v = now.x[r][Stage::slot(r, k)];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          part[i][j].add_row_column(make_uint2(v.x, v.y), make_uint2(b[j].x, b[j].y));
          part[i][j].add_row_column(make_uint2(v.z, v.w), make_uint2(b[j].z, b[j].w));
        }
      }
    }
    if (step + 1 == end) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          total[i][j].add(part[i][j]);
          part[i][j].clear();
        }
      }
      end += span;
    }
    if (step + 1 < steps) put(stage[(step + 1) & 1]);
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = col + x + j * 32 + seat.column;
    if (c >= a.columns) continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = first + y + i * 8 + seat.row;
      const Tile& v = total[i][j];
      if (r < a.rows) {
        a.store(r, c, v.v0, v.v1);
        a.store(r, c + 4, v.v4, v.v5);
      }
      if (r + 2 < a.rows) {
        a.store(r + 2, c, v.v2, v.v3);
        a.store(r + 2, c + 4, v.v6, v.v7);
      }
    }
  }
}

template <class Product, int Pieces>
__global__ __launch_bounds__(256, 1) void many(Product a) {
  many_tile<Product, Pieces>(a, 128 * blockIdx.y, 128 * blockIdx.x);
}

template <int Pieces, class Product>
int32_t run(const char* door, const Product& a, void* queue) {
  if (a.rows <= 32)
    return launch(door, few<Product, Pieces>, dim3(a.columns / 8, (a.rows + 7) / 8), 8 * Pieces, a, queue);
  return launch(door, many<Product, Pieces>, dim3((a.columns + 127) / 128, (a.rows + 127) / 128), 256, a, queue);
}

}  // namespace honeypot::dense
