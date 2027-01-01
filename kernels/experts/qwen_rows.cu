// SPDX-License-Identifier: Apache-2.0
// PLI Labs. The eight routed experts of every row of a long prompt, on one or four cards: 512 or 128 middle channels.
// A slot is a row with one of its experts.
//
//   inward   slots of one expert times its gate and up matrices: SiLU(gate x) (up x)
//   outward  the same slots times its last matrix: what the slot adds to its row, weighed
//
// Both leave halves. On four cards links/qwen_stripes.cuh adds the eight parts; on one card experts/shared.cu does.
// The weights stay in their four bits until a block's own memory; there a step of 32 numbers is multiplied while the next
// one is on its way.
#include "../common/door.hpp"
#include "../common/lines.cuh"
#include "../common/nvfp4.cuh"
#include "../include/experts_doors.h"
#include <type_traits>

namespace honeypot::experts::prompt {
using namespace honeypot::lines;
constexpr int Slots = 64, Across = 256, Width = 2048;

template <int Middle>
using WorkOf = std::conditional_t<Middle == 128, experts_qwen_rows_t, experts_qwen_rows_one_t>;

// Give each expert the blocks from begin / 64 up to (but excluding) end / 64, then one at the end of the grid.
// The first range holds every full block. It has an extra place if the remainder crosses a multiple of 64.
// Use that place when the remainder fills at least half a block. Leave smaller jobs for the end of the launch.
struct Group {
  int expert, count;
  const int* slots;

  template <class Work>
  __device__ __forceinline__ Group(const Work& a, int block) {
    const int t = threadIdx.x;
    const int* offsets = static_cast<const int*>(a.offsets);
    const int boundary = a.rows * 8 / Slots;
    const bool tail = block >= boundary;
    const int ahead = __syncthreads_count(offsets[t] / Slots <= block) - 1;
    const int group = tail ? block - boundary : ahead;
    const int begin = offsets[group], end = offsets[group + 1];
    const int left = (end - begin) % Slots;
    const int first = tail ? end - left : begin + Slots * (block - begin / Slots);
    const bool earlier = left >= Slots / 2 && end % Slots < begin % Slots;
    count = tail ? (earlier ? 0 : left) : (end - first >= Slots / 2 ? end - first : 0);
    expert = static_cast<const int*>(a.ids)[group];
    slots = static_cast<const int*>(a.perm) + first;
  }
};

// Which of the thread's four results and which row of the block it belongs to.
struct Output {
  int index, row;
};

// 2,048 numbers of the row times 128 columns of the gate and 128 of the other one (four quarters when Middle == 512).
template <int Middle>
struct Inward {
  using Work = WorkOf<Middle>;
  static constexpr int depth = Width, tiles = 1;
  static constexpr bool whole = false, outward = false;
  const Work& a;
  const Group& own;
  int chunk;
  float scale;

  __device__ __forceinline__ Inward(const Work& a, const Group& own, int side)
      : a(a), own(own), chunk(Middle == 128 ? 0 : side), scale(static_cast<const float*>(a.g13)[own.expert] * Undone) {}
  __device__ __forceinline__ const half* row(int slot) const { return static_cast<const half*>(a.hidden) + slot / 8 * Width; }
  __device__ __forceinline__ int panel(int warp) const {
    if constexpr (Middle == 128) return own.expert * 8 + warp;
    return own.expert * 32 + (warp < 4 ? chunk * 4 + warp : 16 + chunk * 4 + (warp - 4));
  }
  __device__ __forceinline__ const void* codes() const { return a.w13; }
  __device__ __forceinline__ const void* scales() const { return a.s13; }
  __device__ __forceinline__ void store(Output to, int, int c, const Eight& gate, const Eight& up) const {
    const int slot = own.slots[to.row];
    Eight v;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float g = gate[i] * scale;
      v[i] = g / (1.f + expf(-g)) * (up[i] * scale);
    }
    *reinterpret_cast<uint4*>(static_cast<half*>(a.middle) + size_t(slot) * Middle + chunk * 128 + c) = close(v);
  }
};

// Middle channels times 2,048 columns: 1,024 per block (4 tiles) at width 128, or 256 per block (1 tile, streaming) at width 512.
template <int Middle>
struct Outward {
  using Work = WorkOf<Middle>;
  static constexpr int depth = Middle, tiles = Middle == 128 ? 4 : 1;
  static constexpr bool whole = Middle == 128, outward = Middle == 128;
  const Work& a;
  const Group& own;
  int half_of;
  float scale;
  int slots[tiles > 1 ? 4 : 1];
  float gains[tiles > 1 ? 4 : 1];

  __device__ __forceinline__ Outward(const Work& a, const Group& own, int side)
      : a(a), own(own), half_of(side), scale(static_cast<const float*>(a.g2)[own.expert] * Undone) {
    if constexpr (tiles > 1) {
      // The four tiles go to the same slots. Look up their weights once. A missing row borrows the last slot and never stores.
      const int first = threadIdx.x / 64 * 16 + Seat(threadIdx.x % 32).row;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        slots[i] = own.slots[min(first + 8 * (i / 2) + 2 * (i % 2), own.count - 1)];
        gains[i] = scale * static_cast<const float*>(a.weights)[slots[i]];
      }
    }
  }
  __device__ __forceinline__ const half* row(int slot) const { return static_cast<const half*>(a.middle) + size_t(slot) * Middle; }
  __device__ __forceinline__ int panel(int warp) const {
    return own.expert * 64 + half_of * (8 * tiles) + warp;
  }
  __device__ __forceinline__ const void* codes() const { return a.w2; }
  __device__ __forceinline__ const void* scales() const { return a.s2; }
  __device__ __forceinline__ void store(Output to, int tile, int c, const Eight& left, const Eight& right) const {
    const int slot = tiles > 1 ? slots[to.index] : own.slots[to.row];
    const float by = tiles > 1 ? gains[to.index] : scale * static_cast<const float*>(a.weights)[slot];
    half* const out = static_cast<half*>(a.parts) + size_t(slot) * Width + (half_of * tiles + tile) * Across + c;
    const auto put = [&](int at, const Eight& x) {
      Eight v;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = x[i] * by;
      *reinterpret_cast<uint4*>(out + at) = close(v);
    };
    put(0, left);
    put(Across / 2, right);
  }
};

// Up to 64 slots by 256 columns, 256 threads; `tiles` such products one behind the other. A warp has 16 slots and twice
// two tiles of columns: 64 beside each other of the first and of the second 128. Every number comes once from the block's
// memory for two or four products. A warp whose slots the expert does not have only fetches for the others.
template <class Of>
__device__ __forceinline__ void multiply(const Of& of, const Group& own) {
  constexpr int Steps = Of::depth / 32, Matrix = 4 * Across, Turn = 4 * Slots;
  constexpr bool Whole = Of::whole;  // when true, the slots' numbers stay for all tiles and come at once
  constexpr int Rows = 2 * Matrix, Turns = Whole ? Steps : 2;
  __shared__ uint4 room[Rows + Turns * Turn];
  const int t = threadIdx.x, warp = t / 32, l = t % 32;
  const Seat seat(l);
  const int y = warp / 2 * 16, x = warp % 2 * 64;
  const bool live = y < own.count;

  // A panel keeps 32 columns side by side. Its warp takes them in an order in which eight neighbours store to eight banks.
  const int lane = (l & 1) | (l & 8) >> 2 | (l & 6) << 1 | (l & 16);
  const int line = (warp & 6) << 5 | (l & 16) << 1 | (warp & 1) << 4 | (l & 4) << 1 | (l & 8) >> 1 | (l & 3);
  int at = of.panel(warp) * (Of::depth / 16) * 32 + lane;
  const half* row = of.row(own.slots[min(t / 4, own.count - 1)]) + t % 4 * 8;
  uint2 codes[2];
  half2 scale[2];
  uint4 numbers;
  int to = spot(line, 0);
  const int slot = Rows + spot(t / 4, t % 4);
  const auto fetch = [&](bool second) {
    codes[second] = __ldg(static_cast<const uint2*>(of.codes()) + at);
    scale[second] = as_halves(uint32_t(__ldg(static_cast<const uint8_t*>(of.scales()) + at)) * 0x00800080u);
    at += 32;
    if (!Whole && !second) {
      numbers = eight(row);
      row += 32;
    }
  };
  const auto lay = [&](bool second, int turn) {
    const half2 by = __hmul2(scale[second], as_halves(0x78007800u));
    room[to ^ 2 * second] = eight_of_panel(codes[second].x, by);
    room[to ^ 2 * second ^ 1] = eight_of_panel(codes[second].y, by);
    if (!Whole && !second) room[slot + turn * Turn] = numbers;
  };
  if constexpr (Whole) {
#pragma unroll
    for (int i = 0; i < Turns; ++i) room[slot + i * Turn] = eight(row + 32 * i);
  }
  fetch(false);
  fetch(true);
  lay(false, 0);
  lay(true, 0);
  Tile sum[2][4]{};
  const int left = Rows + spot(y + seat.line, 0);
  int right = spot(x + seat.group * 8 + seat.line, 0);
  __syncthreads();
  // Request both halves before the first multiply. The last step needs neither another panel nor a barrier.
  const auto advance = [&](int step, auto next) {
    constexpr bool more = decltype(next)::value;
    const int from = left + step % Turns * Turn;
    to ^= Matrix;
    if (more) {
      // Behind a column's last number come the panels of the next tile.
      if (Whole && (step + 1) % Steps == 0) at += 7 * (Of::depth / 16) * 32;
      fetch(false);
      fetch(true);
    }
    if (live) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint4 u[2] = {room[from ^ k], room[(from ^ k ^ 2) + 32]};
        const auto column = [&](int j) { return room[(right ^ k) + j % 2 * 128 + j / 2 * 512]; };
        // Inward keeps all eight sums independent before returning to the first. Outward needs those
        // registers for the slot weights, so take one column at a time. Each sum sees the same order.
        if constexpr (Of::outward) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint4 v = column(j);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              sum[i][j].add_row_column(make_uint2(u[i].x, u[i].y), make_uint2(v.x, v.y));
              sum[i][j].add_row_column(make_uint2(u[i].z, u[i].w), make_uint2(v.z, v.w));
            }
          }
        } else {
          const uint4 v[4] = {column(0), column(1), column(2), column(3)};
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const auto four = [&](uint4 a) { return h ? make_uint2(a.z, a.w) : make_uint2(a.x, a.y); };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
              for (int i = 0; i < 2; ++i) sum[i][j].add_row_column(four(u[i]), four(v[j]));
            }
          }
        }
      }
    }
    if (more) {
      lay(false, (step + 1) % Turns);
      lay(true, (step + 1) % Turns);
    }
    right ^= Matrix;
    if (live && (step + 1) % Steps == 0) {
      const int c = x + column_of(seat);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = y + 8 * i + seat.row;
        const Tile* const s = sum[i];
        if (r < own.count) of.store({2 * i, r}, step / Steps, c, upper(s[0], s[1]), upper(s[2], s[3]));
        if (r + 2 < own.count) of.store({2 * i + 1, r + 2}, step / Steps, c, lower(s[0], s[1]), lower(s[2], s[3]));
      }
      if (more) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i / 4][i % 4].clear();
      }
    }
    if (more) __syncthreads();
  };
#pragma unroll 1
  for (int step = 0; step < Of::tiles * Steps - 1; ++step) advance(step, std::true_type{});
  advance(Of::tiles * Steps - 1, std::false_type{});
}

template <class Of>
__global__ __launch_bounds__(256, 2) void project(typename Of::Work a) {
  const Group own(a, blockIdx.y);
  if (own.count > 0) multiply(Of(a, own, blockIdx.x), own);
}

Kernels programs(project<Inward<128>>, project<Outward<128>>, project<Inward<512>>, project<Outward<512>>);
}  // namespace honeypot::experts::prompt

#include "qwen_few.cuh"

int32_t experts_qwen_rows(const experts_qwen_rows_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::experts::prompt;
  constexpr auto name = "experts_qwen_rows";
  // Below 256 rows an expert has fewer than eight slots on average.
  if (d->rows < 256) return few::run<128>(*d, queue, name);
  const int blocks = 256 + d->rows * 8 / Slots;
  if (int e = launch(name, project<Inward<128>>, dim3(1, blocks), 256, *d, queue)) return e;
  return launch(name, project<Outward<128>>, dim3(2, blocks), 256, *d, queue);
}

int32_t experts_qwen_rows_one(const experts_qwen_rows_one_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::experts::prompt;
  constexpr auto name = "experts_qwen_rows_one";
  if (d->rows < 9 || d->rows > 4096) return refuse(name, "invalid rows");
  if (bad_ptrs<4>(d->perm, d->ids, d->offsets, d->g13, d->g2) ||
      bad_ptrs(d->hidden, d->weights, d->w13, d->s13, d->w2, d->s2, d->middle, d->parts))
    return refuse(name, "null or misaligned pointer");
  if (d->rows < 128) return few::run<512>(*d, queue, name);
  const int blocks = 256 + d->rows * 8 / Slots;
  if (int e = launch(name, project<Inward<512>>, dim3(4, blocks), 256, *d, queue)) return e;
  return launch(name, project<Outward<512>>, dim3(8, blocks), 256, *d, queue);
}
