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

// Single-warp (32-thread) BM x 64 tile (BM = 16 or 32) for short prompts (64..1024 rows).
// Uses the exact same K=32 HMMA.884 accumulation order and Eight store interface as multiply(),
// giving 4x..8x more blocks on 80 SMs with bitwise-identical results.
template <int BM, class Product>
__device__ __forceinline__ void multiply_warp(const Product& a, int first, int start) {
  static_assert((BM == 16 || BM == 32) && Product::width % 32 == 0 && Product::width >= 64);
  constexpr int MR = BM / 8, Steps = Product::width / 32;
  constexpr int RowSide = 4 * BM, ColSide = 256, TurnW = RowSide + ColSide, RoomW = 2 * TurnW;
  __shared__ uint4 room[RoomW];
  const int own = threadIdx.x / 4, eighth = threadIdx.x % 4;
  const Seat seat(threadIdx.x);

  const uint4* r_line[MR];
  const uint4* c_line[8];
  uint4 r_coming[MR], c_coming[8];
#pragma unroll
  for (int i = 0; i < MR; ++i)
    r_line[i] = reinterpret_cast<const uint4*>(a.row(min(first + own + 8 * i, a.rows - 1))) + eighth;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    c_line[j] = reinterpret_cast<const uint4*>(a.column(min(start + column_of(own + 8 * j), a.columns - 1))) + eighth;

  const auto fetch_r = [&](int i, int step) { r_coming[i] = r_line[i][4 * step]; };
  const auto fetch_c = [&](int j, int step) { c_coming[j] = __ldg(c_line[j] + 4 * step); };
  int wbase = 0;
  const auto lay_r = [&](int i) {
    const int ln = own + 8 * i;
    room[wbase + spot(ln, eighth)] = as_laid(ln, r_coming[i]);
  };
  const auto lay_c = [&](int j) {
    const int ln = own + 8 * j;
    room[wbase + RowSide + spot(ln, eighth)] = as_laid(ln, c_coming[j]);
  };
  const auto on = [&]() {
    wbase = wbase ? 0 : TurnW;
#pragma unroll
    for (int i = 0; i < MR; ++i) r_line[i] += 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) c_line[j] += 4;
  };

#pragma unroll
  for (int i = 0; i < MR; ++i) fetch_r(i, 0);
#pragma unroll
  for (int j = 0; j < 8; ++j) fetch_c(j, 0);
#pragma unroll
  for (int i = 0; i < MR; ++i) lay_r(i);
#pragma unroll
  for (int j = 0; j < 8; ++j) lay_c(j);
#pragma unroll
  for (int i = 0; i < MR; ++i) fetch_r(i, 1);
#pragma unroll
  for (int j = 0; j < 8; ++j) fetch_c(j, 1);
  on();

  Tile of[MR][2];
#pragma unroll
  for (int i = 0; i < MR; ++i) {
    of[i][0].clear();
    of[i][1].clear();
  }
  int rows = place(seat.line, 0);
  int columns = 2 * RowSide + place(seat.group * 8 + seat.line, 0);
  int stage = 0;

  const auto step = [&](auto lays, auto asks) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if constexpr (decltype(lays)::value) {
        if (k < MR) lay_r(k);
        lay_c(k);
      }
      if constexpr (decltype(asks)::value) {
        if (k < MR) fetch_r(k, 1);
        fetch_c(k, 1);
      }
      const uint2* sm = reinterpret_cast<const uint2*>(room);
      uint2 u[MR], v[2];
#pragma unroll
      for (int i = 0; i < MR; ++i)
        u[i] = sm[(((rows ^ k) ^ ((i & 1) << 2)) ^ (i >> 1)) + i * 64];
      v[0] = sm[columns ^ k];
      v[1] = sm[(columns ^ k) + 256];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < MR; ++i) of[i][j].add_row_column(u[i], v[j]);
    }
    __syncthreads();
    on();
    const int delta = stage ? -2 * TurnW : 2 * TurnW;
    rows += delta;
    columns += delta;
    stage ^= 1;
  };

  __syncthreads();
#pragma unroll 1
  for (int more = Steps - 2; more; --more) step(std::true_type{}, std::true_type{});
  step(std::true_type{}, std::false_type{});
  step(std::false_type{}, std::false_type{});

  const int c = start + column_of(seat);
  if (c < a.columns) {
#pragma unroll
    for (int i = 0; i < MR; ++i) {
      const int r = first + i * 8 + seat.row;
      if (r < a.rows) a.store(r, c, upper(of[i][0], of[i][1]));
      if (r + 2 < a.rows) a.store(r + 2, c, lower(of[i][0], of[i][1]));
    }
  }
}

// Single-warp (32-thread) BM x 32 tile (BM = 8 or 16) for narrow short-pass products (e.g., mixer Down at 33..512 rows).
// Uses unpermuted 32-column layout and store_pair(r, c, x, y), keeping exact K=32 HMMA.884 accumulation order.
template <int BM, class Product>
__device__ __forceinline__ void multiply_warp32(const Product& a, int first, int start) {
  static_assert((BM == 8 || BM == 16) && Product::width % 32 == 0 && Product::width >= 64);
  constexpr int MR = BM / 8, Steps = Product::width / 32;
  constexpr int RowSide = 4 * BM, ColSide = 128, TurnW = RowSide + ColSide, RoomW = 2 * TurnW;
  __shared__ uint4 room[RoomW];
  const int own = threadIdx.x / 4, eighth = threadIdx.x % 4;
  const Seat seat(threadIdx.x);

  const uint4* r_line[MR];
  const uint4* c_line[4];
  uint4 r_coming[MR], c_coming[4];
#pragma unroll
  for (int i = 0; i < MR; ++i)
    r_line[i] = reinterpret_cast<const uint4*>(a.row(min(first + own + 8 * i, a.rows - 1))) + eighth;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    c_line[j] = reinterpret_cast<const uint4*>(a.column(min(start + own + 8 * j, a.columns - 1))) + eighth;

  const auto fetch_r = [&](int i, int step) { r_coming[i] = r_line[i][4 * step]; };
  const auto fetch_c = [&](int j, int step) { c_coming[j] = __ldg(c_line[j] + 4 * step); };
  int wbase = 0;
  const auto lay_r = [&](int i) {
    const int ln = own + 8 * i;
    room[wbase + spot(ln, eighth)] = as_laid(ln, r_coming[i]);
  };
  const auto lay_c = [&](int j) {
    const int ln = own + 8 * j;
    room[wbase + RowSide + spot(ln, eighth)] = as_laid(ln, c_coming[j]);
  };
  const auto on = [&]() {
    wbase = wbase ? 0 : TurnW;
#pragma unroll
    for (int i = 0; i < MR; ++i) r_line[i] += 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) c_line[j] += 4;
  };

#pragma unroll
  for (int i = 0; i < MR; ++i) fetch_r(i, 0);
#pragma unroll
  for (int j = 0; j < 4; ++j) fetch_c(j, 0);
#pragma unroll
  for (int i = 0; i < MR; ++i) lay_r(i);
#pragma unroll
  for (int j = 0; j < 4; ++j) lay_c(j);
#pragma unroll
  for (int i = 0; i < MR; ++i) fetch_r(i, 1);
#pragma unroll
  for (int j = 0; j < 4; ++j) fetch_c(j, 1);
  on();

  Tile of[MR];
#pragma unroll
  for (int i = 0; i < MR; ++i) of[i].clear();
  int rows = place(seat.line, 0);
  int columns = 2 * RowSide + place(seat.group * 8 + seat.line, 0);
  int stage = 0;

  const auto step = [&](auto lays, auto asks) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if constexpr (decltype(lays)::value) {
        if (k < MR) lay_r(k);
        if (k < 4) lay_c(k);
      }
      if constexpr (decltype(asks)::value) {
        if (k < MR) fetch_r(k, 1);
        if (k < 4) fetch_c(k, 1);
      }
      const uint2* sm = reinterpret_cast<const uint2*>(room);
      const uint2 v = sm[columns ^ k];
#pragma unroll
      for (int i = 0; i < MR; ++i) {
        const uint2 u = sm[(((rows ^ k) ^ ((i & 1) << 2)) ^ (i >> 1)) + i * 64];
        of[i].add_row_column(u, v);
      }
    }
    __syncthreads();
    on();
    const int delta = stage ? -2 * TurnW : 2 * TurnW;
    rows += delta;
    columns += delta;
    stage ^= 1;
  };

  __syncthreads();
#pragma unroll 1
  for (int more = Steps - 2; more; --more) step(std::true_type{}, std::true_type{});
  step(std::true_type{}, std::false_type{});
  step(std::false_type{}, std::false_type{});

  const int c = start + seat.column;
  if (c < a.columns) {
#pragma unroll
    for (int i = 0; i < MR; ++i) {
      const int r = first + i * 8 + seat.row;
      if (r < a.rows) {
        a.store_pair(r, c, of[i].v0, of[i].v1);
        a.store_pair(r, c + 4, of[i].v4, of[i].v5);
      }
      if (r + 2 < a.rows) {
        a.store_pair(r + 2, c, of[i].v2, of[i].v3);
        a.store_pair(r + 2, c + 4, of[i].v6, of[i].v7);
      }
    }
  }
}

// Two-warp (64-thread) 64 x 64 tile (16 KiB SMEM, 6 blocks/SM = 12 warps/SM, 8 tiles/warp).
// Halves column reads and boosts warp occupancy 1.5x over multiply_warp<32> while keeping
// the exact same K=32 HMMA.884 accumulation order and Eight store interface as multiply().
template <class Product>
__device__ __forceinline__ void multiply_64x64(const Product& a, int first, int start) {
  static_assert(Product::width % 32 == 0 && Product::width >= 64);
  constexpr int Steps = Product::width / 32;
  constexpr int Side64 = 256, Turn64 = 2 * Side64, Room64 = 2 * Turn64;  // 16 KiB double-buffered
  __shared__ uint4 room[Room64];
  const int warp = threadIdx.x / 32, y = warp * 32;
  const int own = threadIdx.x / 4, eighth = threadIdx.x % 4;  // own in 0..15
  const Seat seat(threadIdx.x % 32);

  const uint4* line[8];
  uint4 coming[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    line[i] = reinterpret_cast<const uint4*>(a.row(min(first + own + 16 * i, a.rows - 1))) + eighth;
    line[4 + i] = reinterpret_cast<const uint4*>(a.column(min(start + column_of(own + 16 * i), a.columns - 1))) + eighth;
  }
  int to = spot(own, eighth);
  const auto fetch = [&](int i, int step) { coming[i] = i < 4 ? line[i][4 * step] : __ldg(line[i] + 4 * step); };
  const auto lay = [&](int i) {
    const uint4 v = (i & 1) ? make_uint4(coming[i].z, coming[i].w, coming[i].x, coming[i].y) : coming[i];
    room[to + i * 64] = v;
  };
  const auto on = [&]() {
    to ^= Turn64;
#pragma unroll
    for (int i = 0; i < 8; ++i) line[i] += 4;
  };

#pragma unroll
  for (int i = 0; i < 8; ++i) fetch(i, 0);
#pragma unroll
  for (int i = 0; i < 8; ++i) lay(i);
#pragma unroll
  for (int i = 0; i < 8; ++i) fetch(i, 1);
  on();

  Tile of[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    of[i][0].clear();
    of[i][1].clear();
  }
  int rows = place(y + seat.line, 0);
  int columns = 2 * Side64 + place(seat.group * 8 + seat.line, 0);

  const auto step = [&](auto lays, auto asks) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if constexpr (decltype(lays)::value) lay(k);
      if constexpr (decltype(asks)::value) fetch(k, 1);
      const uint2* sm = reinterpret_cast<const uint2*>(room);
      uint2 u[4], v[2];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        u[i] = sm[(((rows ^ k) ^ ((i & 1) << 2)) ^ (i >> 1)) + i * 64];
      v[0] = sm[columns ^ k];
      v[1] = sm[(columns ^ k) + 256];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) of[i][j].add_row_column(u[i], v[j]);
    }
    __syncthreads();
    on();
    rows ^= 2 * Turn64;
    columns ^= 2 * Turn64;
  };

  __syncthreads();
#pragma unroll 1
  for (int more = Steps - 2; more; --more) step(std::true_type{}, std::true_type{});
  step(std::true_type{}, std::false_type{});
  step(std::false_type{}, std::false_type{});

  const int c = start + column_of(seat);
  if (c < a.columns) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = first + y + i * 8 + seat.row;
      if (r < a.rows) a.store(r, c, upper(of[i][0], of[i][1]));
      if (r + 2 < a.rows) a.store(r + 2, c, lower(of[i][0], of[i][1]));
    }
  }
}

// Four-warp (128-thread) 128 x 64 tile (24 KiB SMEM, 4 blocks/SM = 16 warps/SM, 8 tiles/warp).
// Keeps 128 rows/block (zero extra HBM weight reads on 17..51 MB matrices) while doubling block
// count and warp occupancy for short passes (128..512 rows). Exact same K=32 HMMA.884 order.
template <class Product>
__device__ __forceinline__ void multiply_128x64(const Product& a, int first, int start) {
  static_assert(Product::width % 32 == 0 && Product::width >= 64);
  constexpr int Steps = Product::width / 32;
  constexpr int RowSide = 512, ColSide = 256, TurnN = RowSide + ColSide, RoomN = 2 * TurnN;  // 24 KiB
  __shared__ uint4 room[RoomN];
  const int y = (threadIdx.x / 32) * 32;
  const int own = threadIdx.x / 4, eighth = threadIdx.x % 4;  // own in 0..31
  const Seat seat(threadIdx.x % 32);

  const uint4* line[6];
  uint4 coming[6];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    line[i] = reinterpret_cast<const uint4*>(a.row(min(first + own + 32 * i, a.rows - 1))) + eighth;
#pragma unroll
  for (int j = 0; j < 2; ++j)
    line[4 + j] = reinterpret_cast<const uint4*>(a.column(min(start + column_of(own + 32 * j), a.columns - 1))) + eighth;

  int r_to = spot(own, eighth);
  int c_to = RowSide + spot(own, eighth);
  const auto fetch = [&](int i, int step) { coming[i] = i < 4 ? line[i][4 * step] : __ldg(line[i] + 4 * step); };
  const auto lay = [&](int i) {
    if (i < 4) room[r_to + i * 128] = as_laid(own, coming[i]);
    else room[c_to + (i - 4) * 128] = as_laid(own, coming[i]);
  };
  const auto on = [&]() {
    r_to += (r_to < TurnN) ? TurnN : -TurnN;
    c_to += (c_to < TurnN) ? TurnN : -TurnN;
#pragma unroll
    for (int i = 0; i < 6; ++i) line[i] += 4;
  };

#pragma unroll
  for (int i = 0; i < 6; ++i) fetch(i, 0);
#pragma unroll
  for (int i = 0; i < 6; ++i) lay(i);
#pragma unroll
  for (int i = 0; i < 6; ++i) fetch(i, 1);
  on();

  Tile of[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    of[i][0].clear();
    of[i][1].clear();
  }
  int rows = place(y + seat.line, 0);
  int columns = 2 * RowSide + place(seat.group * 8 + seat.line, 0);
  int stage = 0;

  const auto step = [&](auto lays, auto asks) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if constexpr (decltype(lays)::value) if (k < 6) lay(k);
      if constexpr (decltype(asks)::value) if (k < 6) fetch(k, 1);
      const uint2* sm = reinterpret_cast<const uint2*>(room);
      uint2 u[4], v[2];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        u[i] = sm[(((rows ^ k) ^ ((i & 1) << 2)) ^ (i >> 1)) + i * 64];
      v[0] = sm[columns ^ k];
      v[1] = sm[(columns ^ k) + 256];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) of[i][j].add_row_column(u[i], v[j]);
    }
    __syncthreads();
    on();
    const int delta = stage ? -2 * TurnN : 2 * TurnN;
    rows += delta;
    columns += delta;
    stage ^= 1;
  };

  __syncthreads();
#pragma unroll 1
  for (int more = Steps - 2; more; --more) step(std::true_type{}, std::true_type{});
  step(std::true_type{}, std::false_type{});
  step(std::false_type{}, std::false_type{});

  const int c = start + column_of(seat);
  if (c < a.columns) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = first + y + i * 8 + seat.row;
      if (r < a.rows) a.store(r, c, upper(of[i][0], of[i][1]));
      if (r + 2 < a.rows) a.store(r + 2, c, lower(of[i][0], of[i][1]));
    }
  }
}

// Four-warp (128-thread) 128 x 32 tile (20 KiB SMEM, 4 blocks/SM = 16 warps/SM, 4 tiles/warp).
// Keeps 128 rows/block (zero extra HBM weight reads) while quadrupling block count on 2048-col
// projections at 128..256 rows. Exact same K=32 HMMA.884 accumulation order.
template <class Product>
__device__ __forceinline__ void multiply_128x32(const Product& a, int first, int start) {
  static_assert(Product::width % 32 == 0 && Product::width >= 64);
  constexpr int Steps = Product::width / 32;
  constexpr int RowSide = 512, ColSide = 128, TurnN = RowSide + ColSide, RoomN = 2 * TurnN;  // 20 KiB
  __shared__ uint4 room[RoomN];
  const int y = (threadIdx.x / 32) * 32;
  const int own = threadIdx.x / 4, eighth = threadIdx.x % 4;  // own in 0..31
  const Seat seat(threadIdx.x % 32);

  const uint4* line[5];
  uint4 coming[5];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    line[i] = reinterpret_cast<const uint4*>(a.row(min(first + own + 32 * i, a.rows - 1))) + eighth;
  line[4] = reinterpret_cast<const uint4*>(a.column(min(start + own, a.columns - 1))) + eighth;

  int r_to = spot(own, eighth);
  int c_to = RowSide + spot(own, eighth);
  const auto fetch = [&](int i, int step) { coming[i] = i < 4 ? line[i][4 * step] : __ldg(line[i] + 4 * step); };
  const auto lay = [&](int i) {
    if (i < 4) room[r_to + i * 128] = as_laid(own, coming[i]);
    else room[c_to] = as_laid(own, coming[4]);
  };
  const auto on = [&]() {
    r_to += (r_to < TurnN) ? TurnN : -TurnN;
    c_to += (c_to < TurnN) ? TurnN : -TurnN;
#pragma unroll
    for (int i = 0; i < 5; ++i) line[i] += 4;
  };

#pragma unroll
  for (int i = 0; i < 5; ++i) fetch(i, 0);
#pragma unroll
  for (int i = 0; i < 5; ++i) lay(i);
#pragma unroll
  for (int i = 0; i < 5; ++i) fetch(i, 1);
  on();

  Tile of[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) of[i].clear();
  int rows = place(y + seat.line, 0);
  int columns = 2 * RowSide + place(seat.group * 8 + seat.line, 0);
  int stage = 0;

  const auto step = [&](auto lays, auto asks) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if constexpr (decltype(lays)::value) if (k < 5) lay(k);
      if constexpr (decltype(asks)::value) if (k < 5) fetch(k, 1);
      const uint2* sm = reinterpret_cast<const uint2*>(room);
      const uint2 v = sm[columns ^ k];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint2 u = sm[(((rows ^ k) ^ ((i & 1) << 2)) ^ (i >> 1)) + i * 64];
        of[i].add_row_column(u, v);
      }
    }
    __syncthreads();
    on();
    const int delta = stage ? -2 * TurnN : 2 * TurnN;
    rows += delta;
    columns += delta;
    stage ^= 1;
  };

  __syncthreads();
#pragma unroll 1
  for (int more = Steps - 2; more; --more) step(std::true_type{}, std::true_type{});
  step(std::true_type{}, std::false_type{});
  step(std::false_type{}, std::false_type{});

  const int c = start + seat.column;
  if (c < a.columns) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = first + y + i * 8 + seat.row;
      if (r < a.rows) {
        a.store_pair(r, c, of[i].v0, of[i].v1);
        a.store_pair(r, c + 4, of[i].v4, of[i].v5);
      }
      if (r + 2 < a.rows) {
        a.store_pair(r + 2, c, of[i].v2, of[i].v3);
        a.store_pair(r + 2, c + 4, of[i].v6, of[i].v7);
      }
    }
  }
}

}  // namespace honeypot::tiles
