// SPDX-License-Identifier: Apache-2.0
// Products of a round's eight rows with a matrix of halves that lies in rows, on the tensor cores.
#pragma once
#include "../common/tensor.cuh"

namespace honeypot::qwen {

// The thread's own number, read again: in a program of many parts what hangs on it is then worked out where it is used, and not kept in
// registers through all of them.
__device__ __forceinline__ int self() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

// Which line of a tile's left side, or of a group's right side, a lane feeds.
__device__ __forceinline__ int line_of(int lane) { return (lane & 3) + (lane >> 4) * 4; }

// Eight places for eight rows and eight columns: a group of eight lanes.
__device__ __forceinline__ void eight(Tile& sum, uint4 x, uint4 w) {
  sum.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
  sum.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
}

// A group's 8 x 8 results, two columns in a number, as part `piece`.
using Piece = float2[8][4];
__device__ __forceinline__ void put_group(Piece* sums, int piece, const Tile& t) {
  const Seat seat(self() & 31);
  const int c = (seat.column & 7) / 2;
  sums[piece][seat.row][c] = make_float2(t.v0, t.v1);
  sums[piece][seat.row + 2][c] = make_float2(t.v2, t.v3);
  sums[piece][seat.row][c + 2] = make_float2(t.v4, t.v5);
  sums[piece][seat.row + 2][c + 2] = make_float2(t.v6, t.v7);
}
template <int Pieces>
__device__ __forceinline__ float2 all_of(const Piece* sums, int first, int row, int pair) {
  float2 v = sums[first][row][pair];
#pragma unroll
  for (int i = 1; i < Pieces; ++i) {
    const float2 p = sums[first + i][row][pair];
    v.x += p.x, v.y += p.y;
  }
  return v;
}

}  // namespace honeypot::qwen
