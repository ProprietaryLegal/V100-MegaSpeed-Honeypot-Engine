// SPDX-License-Identifier: Apache-2.0
// Products of a launch's rows, eight in a tile, with a matrix of halves that lies in rows, on the tensor cores.
#pragma once
#include "../common/tensor.cuh"
#include "qwen_letters.cuh"

namespace honeypot::qwen {

// The thread's own number, read again: in a program of many parts what hangs on it is then worked out where it is used, and not kept in
// registers through all of them.
__device__ __forceinline__ int self() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

// A block has one side of 256 threads, or two that do the same with other columns and share the rows: with sixteen rows these take 64 KB, so that
// a processor has room for them only once.
__device__ __forceinline__ int side() { return self() >> 8; }
__device__ __forceinline__ int in_side() { return self() & 255; }

// What goes before a wait of many warps: one thread of a side asks for one word of what is wanted, and rests between two looks.
//
// Hundreds of warps that ask for everything again and again until it is there keep the second cache busy with their questions, and so stand in
// the way of the answer: what comes over the links has one door there and waits behind all of them. With eight rows the narrow side of a mixer
// took 5 to 18 us from card to card that way, where a word alone takes half a microsecond. After a thousandth of a second it is left to the
// wait behind it to say that nothing comes.
__device__ __forceinline__ void first_sign(const void* word) {
  if (!in_side()) {
#pragma unroll 1
    for (int looks = 0; looks < 2000 && !there(look(word)); ++looks) __nanosleep(50);
  }
  __syncthreads();
}

// Which line of a tile's left side, or of a group's right side, a lane feeds.
__device__ __forceinline__ int line_of(int lane) { return (lane & 3) + (lane >> 4) * 4; }

// Eight places for eight rows and eight columns: a group of eight lanes.
__device__ __forceinline__ void eight(Tile& sum, uint4 x, uint4 w) {
  sum.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
  sum.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
}

// The four groups' results of a warp in one: every group has the sum.
__device__ __forceinline__ void add_groups(Tile& t) {
  const auto all = [](float& v) { v += __shfl_xor_sync(~0u, v, 4), v += __shfl_xor_sync(~0u, v, 8); };
  all(t.v0), all(t.v1), all(t.v2), all(t.v3), all(t.v4), all(t.v5), all(t.v6), all(t.v7);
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
