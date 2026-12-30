// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Products of long prompts on the tensor cores: many rows of halves by many columns.
//
// The tensor cores of a warp take 256 bytes of the rows and 256 of the columns in eight clocks, and a block's memory hands out 128 bytes a clock to the four schedulers
// of a processor. So each number that a warp loads has to go into four products: it has four tiles of rows by four of columns, sixteen sums of 8 x 8 a group. That is
// 128 registers a thread for the sums alone, and a sum waits for fifteen others before its turn comes again: longer than a product takes. Four warps are a block, two blocks
// fill a processor.
//
// A step is 32 numbers of 128 rows and of 128 columns. While one is multiplied the next comes into the block's memory and the one after that is on its way from the card's. In that
// loop stands no question: a thread that may leave a product out has to wait for its warp in front of it. So a tile whose rows are not all there is multiplied like
// any other and leaves out what nobody asked for at the end. A turn of the loop is one step, 11 KB of text: a scheduler keeps 12 KB of a
// program at hand, and with two steps a turn a warp waited for its instructions a seventh of its time (MEASURED: a tenth of the product's time).
#pragma once
#include "lines.cuh"

namespace honeypot::tiles {
using namespace honeypot::lines;

// A line is 32 halves of a row or a column. Where the k-th eight bytes of a line lie, so that the sixteen threads of two groups read from sixteen banks at once.
__device__ __forceinline__ int place(int line, int k) { return 8 * line + (k ^ (line & 2) ^ ((line >> 1) & 4) ^ ((line >> 4) & 1)); }
// The two halves of sixteen bytes in the order that place() wants; they lie in spot().
__device__ __forceinline__ uint4 as_laid(int line, uint4 v) { return line & 16 ? make_uint4(v.z, v.w, v.x, v.y) : v; }

constexpr int Lines = 128, Side = 4 * Lines, Turn = 2 * Side, Room = 2 * Turn;  // sixteen bytes each: a step's rows, its columns, then the same of the next step

// What a warp has under way.
struct Sixteen {
  Tile of[4][4];
  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int i = 0; i < 16; ++i) of[i / 4][i % 4].clear();
  }
  // Four numbers of each: `rows` and `columns` are the places of the first tile's.
  __device__ __forceinline__ void add(const uint2* room, int rows, int columns) {
    uint2 u[4], v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      u[i] = room[((rows ^ (i & 1) << 2) ^ i >> 1) + i * 64];
      v[i] = room[columns + i % 2 * 256 + i / 2 * 512];
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) of[i % 4][i / 4].add_row_column(u[i % 4], v[i / 4]);
  }
};

// The numbers of a thread: eight of each of four rows and of four columns.
template <class Product>
struct Lanes {
  const uint4* line[8];
  uint4 coming[8];
  int to;

  __device__ __forceinline__ Lanes(const Product& a, int first, int start) : to(spot(threadIdx.x / 4, threadIdx.x % 4)) {
    const int own = threadIdx.x / 4, eighth = threadIdx.x % 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // Lines beyond the last one bring the last one's numbers, which nobody stores.
      line[i] = reinterpret_cast<const uint4*>(a.row(min(first + own + 32 * i, a.rows - 1))) + eighth;
      line[4 + i] = reinterpret_cast<const uint4*>(a.column(min(start + column_of(own + 32 * i), a.columns - 1))) + eighth;
    }
  }
  __device__ __forceinline__ void fetch(int i, int step) { coming[i] = i < 4 ? line[i][4 * step] : __ldg(line[i] + 4 * step); }
  __device__ __forceinline__ void lay(uint4* room, int i) const { room[to + i * Lines] = as_laid(threadIdx.x / 4, coming[i]); }
  // To the next step, which lies in the other half of the block's memory.
  __device__ __forceinline__ void on() {
    to ^= Turn;
#pragma unroll
    for (int i = 0; i < 8; ++i) line[i] += 4;
  }
};

// 128 rows from `first` by 128 columns from `start`. A Product has width (a multiple of 32, two or more), rows, columns, row(r) and column(c), each `width` halves side by side at a
// multiple of sixteen bytes, and store(r, c, eight numbers of row r from column c on).
template <class Product>
__device__ __forceinline__ void multiply(const Product& a, int first, int start) {
  static_assert(Product::width % 32 == 0 && Product::width >= 64);
  constexpr int steps = Product::width / 32;
  __shared__ uint4 room[Room];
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
  Sixteen sum;
  sum.clear();
  int rows = place(y + seat.line, 0), columns = 2 * Side + place(seat.group * 8 + seat.line, 0);
  // Multiplies a step, lays the one behind it into the other half of the block's memory and asks for the one behind that. The last two have less to do.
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
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = first + y + i * 8 + seat.row;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const int c = start + 32 * j + column_of(seat);
      if (c >= a.columns) continue;
      if (r < a.rows) a.store(r, c, upper(sum.of[i][j], sum.of[i][j + 1]));
      if (r + 2 < a.rows) a.store(r + 2, c, lower(sum.of[i][j], sum.of[i][j + 1]));
    }
  }
}

}  // namespace honeypot::tiles
