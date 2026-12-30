// SPDX-License-Identifier: Apache-2.0
// PLI Labs. The best tile of common/tiles.cuh for Nano's long prompts, with what it adds up left in the threads' hands: 128 rows by 128 columns, 128 threads, two blocks a processor. What a
// program does with the sums (streams, squares, a row's own norm, other cards) comes behind the loop and is its own affair.
#pragma once
#include "../common/tiles.cuh"

namespace honeypot::nano_tiles {
using namespace honeypot::tiles;

// Adds the products of 128 rows from `first` and 128 columns from `start` to `sum`. A Product has rows, columns, row(r) and column(c), as in tiles::multiply; `steps`: how often 32 numbers of a
// row, two or more.
template <class Product>
__device__ __forceinline__ void add_up(Sixteen& sum, const Product& a, int first, int start, int steps, uint4* room) {
  const int y = threadIdx.x / 32 * 32;
  const Seat seat(threadIdx.x % 32);
  Lanes<Product> lanes(a, first, start);
#pragma unroll
  for (int i = 0; i < 8; ++i) lanes.fetch(i, 0);
#pragma unroll
  for (int i = 0; i < 8; ++i) lanes.lay(room, i);
#pragma unroll
  for (int i = 0; i < 8; ++i) lanes.fetch(i, 1);
  lanes.on();
  int rows = place(y + seat.line, 0), columns = 2 * Side + place(seat.group * 8 + seat.line, 0);
  const auto step = [&](auto lays, auto asks) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (decltype(lays)::value) lanes.lay(room, k);
      if (decltype(asks)::value) lanes.fetch(k, 1);
      sum.add(reinterpret_cast<const uint2*>(room), rows ^ k, columns ^ k);
    }
    __syncthreads();
    lanes.on();
    rows ^= 2 * Turn;
    columns ^= 2 * Turn;
  };
  __syncthreads();
#pragma unroll 1
  for (int more = steps - 2; more; --more) step(std::true_type{}, std::true_type{});
  step(std::true_type{}, std::false_type{});
  step(std::false_type{}, std::false_type{});
}

// Which numbers of the tile a thread holds: of(i, j) for i below 8 and j below 2 are eight columns beside each other, from column(j) on, of row(i).
struct Hold {
  const Sixteen& sum;
  int row0, column0;
  __device__ __forceinline__ explicit Hold(const Sixteen& s) : sum(s) {
    const Seat seat(threadIdx.x % 32);
    row0 = threadIdx.x / 32 * 32 + seat.row;
    column0 = column_of(seat);
  }
  __device__ __forceinline__ int row(int i) const { return row0 + i / 2 * 8 + i % 2 * 2; }
  __device__ __forceinline__ int column(int j) const { return column0 + 64 * j; }
  __device__ __forceinline__ Eight of(int i, int j) const {
    const Tile &l = sum.of[i / 2][2 * j], &m = sum.of[i / 2][2 * j + 1];
    return i % 2 ? lower(l, m) : upper(l, m);
  }
};
// Over the eight threads that hold one row's 128 columns.
__device__ __forceinline__ float across(float v) {
#pragma unroll
  for (int k = 2; k < 16; k *= 2) v += __shfl_xor_sync(~0u, v, k);
  return v;
}

// The sums in the block's memory, 64 rows at a time (all that `room` holds), so that what is done with them is a short loop over whole lines of the card's memory and not 5,000 instructions:
// laid(q, e) are the eight numbers of the q-th of these rows from column 8 e on; it is row(q, half) of the tile.
__device__ __forceinline__ void lay_sums(Sixteen& sum, uint4* room) {
  const Hold hold(sum);
  const int first = threadIdx.x / 32 * 16 + hold.row0 % 32;
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) put(reinterpret_cast<float*>(room) + (first + i / 2 * 8 + i % 2 * 2) * 128 + hold.column(j), hold.of(i, j));
#pragma unroll
  for (int i = 0; i < 8; ++i) sum.of[i / 4][i % 4] = sum.of[2 + i / 4][i % 4];
}
__device__ __forceinline__ Eight laid(const uint4* room, int q, int e) { return take(reinterpret_cast<const float*>(room) + q * 128 + 8 * e); }
__device__ __forceinline__ int row_of(int q, int half) { return q / 16 * 32 + half * 16 + q % 16; }

}  // namespace honeypot::nano_tiles
