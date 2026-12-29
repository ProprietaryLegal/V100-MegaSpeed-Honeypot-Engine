// SPDX-License-Identifier: Apache-2.0
// The products of nano_dense.cuh for more than eight rows: the same sums, to the last bit.
//
// A block multiplies up to four strips at once, with all rows. A warp has eight rows and two of the strips: so it has two chains of tensor steps side by side, and waits less for each. The codes
// come once for all rows: every warp brings two columns of each of its strips, two windows of inputs ahead. All that a thread reads of a window lies at fixed distances from one address, or
// working that out for every eight inputs would take longer than the products.
#pragma once
#include "nano_dense.cuh"

namespace honeypot::nano {

constexpr int Beside = BlockWarps / Eights;  // strips that a block has at a time for one tile of each warp; a warp has two (nano_list.cu)
struct ManyRoom {
  // A window of eight rows' inputs, or of the eight columns of a strip: [row or column][part and eight inputs, by turned()]. With sixteen bytes more each no eight threads beside each other meet a
  // bank of the shared memory twice.
  using Eight = uint4[8][4 * 8 + 1];
  Eight rows[Eights];
  union {
    Eight weights[2 * Beside];
    float2 sums[BlockWarps][2][4][8][4];  // of a warp's strips and rows: [strip][part][row][pair of columns]
  };
  float2 total[2][256], both[256];     // what each thread has added up of these, for each strip; of two phases of the router
  const half* codes[BlockWarps][2];    // where the first column of each strip begins that a warp brings, or nothing
};
static_assert(sizeof(ManyRoom) <= sizeof(walk::Hall::room));

__device__ __forceinline__ void dense_many_step(Here& here) {
  constexpr int Brings = 8 / Eights, Ways = 2;  // columns that a warp brings of a strip, and windows that are on their way
  ManyRoom& room = *reinterpret_cast<ManyRoom*>(here.room());
  const auto door = [&]() -> const Dense& { return here.step().as<Dense>(); };  // read from the step each time: the loop has no registers for it
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, eight = warp % Eights, own = warp / Eights;
  const int span = door().width / door().parts, mine = (lane >> 3) * span + (lane & 7) * 8;  // where in a window's four parts the thread's inputs are
  const Seat seat(lane);

  // A window: four parts of the width are a phase, and the strips of a block begin at `base`.
  struct Place {
    int base, phase, at;
  };
  const auto behind = [&](Place p) {
    if ((p.at += Window) >= span) {
      p.at = 0;
      if (++p.phase == door().parts / 4) p.phase = 0, p.base += here.step().blocks * door().each;
    }
    return p;
  };
  const auto strip_of = [&](int base, int k) {
    const int number = own + k * Beside;
    return number < door().each && (base + number) * 8 < door().columns ? base + number : -1;
  };
  uint4 codes[Ways][2][Brings] = {}, inputs[Eights] = {};
  const auto ask_codes = [&](uint4 (&to)[2][Brings], Place p) __attribute__((always_inline)) {
    if (!p.phase && !p.at) {
      if (lane < 2) {
        const int strip = strip_of(p.base, lane), second = strip * 8 >= door().first;
        room.codes[warp][lane] = strip < 0 ? nullptr : door().matrix[second] + size_t(strip * 8 - second * door().first + eight * Brings) * door().width;
      }
      __syncwarp();
    }
    if (p.at + (lane & 7) * 8 >= span) return;
    const int width = door().width, from = 4 * p.phase * span + p.at + mine;
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (const half* const strip = room.codes[warp][k])
#pragma unroll
        for (int i = 0; i < Brings; ++i) to[k][i] = __ldcs(reinterpret_cast<const uint4*>(strip + from + i * width));
  };
  const auto ask_inputs = [&](Place p) __attribute__((always_inline)) {
    if (p.at + (lane & 7) * 8 >= span) return;
    const int width = door().width, rows = here.step().rows;
    const half* const from = door().input + (warp * width + 4 * p.phase * span + p.at + mine);
#pragma unroll
    for (int k = 0; k < Eights; ++k)
      if (k * 8 + warp < rows) inputs[k] = __ldcg(reinterpret_cast<const uint4*>(from + k * 8 * width));
  };

  Place now{here.block() * door().each, 0, 0};
  ask_codes(codes[0], now), ask_codes(codes[1], behind(now));
  here.wait_for_all();
  ask_inputs(now);
  Tile sum[2];
  sum[0].clear(), sum[1].clear();
  room.total[0][t] = room.total[1][t] = room.both[t] = {};
#pragma unroll 1
  while (now.base * 8 < door().columns) {
#pragma unroll
    for (int way = 0; way < Ways; ++way) {
      if (now.base * 8 >= door().columns) continue;
      const Place next = behind(now);
      __syncthreads();  // nobody needs what lies there any more
#pragma unroll
      for (int k = 0; k < Eights; ++k) room.rows[k][warp][turned(lane, lane >> 3)] = inputs[k];
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < Brings; ++i) room.weights[own + k * Beside][eight * Brings + i][turned(lane, lane >> 3)] = codes[way][k][i];
      ask_inputs(next), ask_codes(codes[way], behind(next));
      __syncthreads();
      const bool two = door().each > Beside, apart = door().put == Put::Sigmoids && (now.base + own) * 8 < door().first;
      if (eight * 8 < here.step().rows)
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
          if (now.at + half_ * 32 >= span) continue;
          const auto multiply = [&](auto strips, auto alone) __attribute__((always_inline)) {
            // Alone: each eight inputs are a sum of their own.
            constexpr int Strips = decltype(strips)::value;
            constexpr bool Alone = decltype(alone)::value;
            const int from = turned(seat.group * 8 + half_ * 4, seat.group);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint4 x = room.rows[eight][seat.line][from + i];
#pragma unroll
              for (int k = 0; k < Strips; ++k) {
                const uint4 w = room.weights[own + k * Beside][seat.line][from + i];
                Tile few = sum[k];
                if constexpr (Alone) few.clear();
                few.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
                few.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
                if constexpr (Alone) sum[1].add(few);
                else sum[k] = few;
              }
            }
          };
          using One = std::integral_constant<int, 1>;
          if (apart) multiply(One{}, std::true_type{});
          else if (two) multiply(std::integral_constant<int, 2>{}, std::false_type{});
          else multiply(One{}, std::false_type{});
        }
      // The windows of the router are sums of their own too: then the second tile is that of the window.
      if (apart) sum[0].add(sum[1]), sum[1].clear();
      if (!next.at) {
        __syncthreads();  // the sums lie where the codes were
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          float2(&to)[8][4] = room.sums[warp][k][seat.group];
          const int c = (seat.column & 7) / 2;
          to[seat.row][c] = {sum[k].v0, sum[k].v1};
          to[seat.row][c + 2] = {sum[k].v4, sum[k].v5};
          to[seat.row + 2][c] = {sum[k].v2, sum[k].v3};
          to[seat.row + 2][c + 2] = {sum[k].v6, sum[k].v7};
          sum[k].clear();
        }
        __syncwarp();
        const auto plus = [](float2 a, float2 b) { return float2{a.x + b.x, a.y + b.y}; };
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const auto part = [&](int p) { return room.sums[warp][k][p][lane / 4][lane % 4]; };
          float2& total = room.total[k][t];
          if (apart && !k) {
            // Two phases are a branch of the tree.
            const float2 both = plus(room.both[t], plus(plus(part(0), part(1)), plus(part(2), part(3))));
            if (now.phase & 1) total = plus(total, both);
            room.both[t] = now.phase & 1 ? float2{} : both;
          } else {
            total = plus(plus(plus(plus(total, part(0)), part(1)), part(2)), part(3));
          }
        }
        if (!next.phase) {
          const int row = eight * 8 + lane / 4;
#pragma unroll 1
          for (int k = 0; k < 2; ++k) {
            const int strip = strip_of(now.base, k);
            const float2 total = room.total[k][t];
            if (row < here.step().rows && strip >= 0) put(here, door(), row, strip * 8 + 2 * (lane % 4), total.x, total.y);
            room.total[k][t] = {};
          }
        }
      }
      now = next;
    }
  }
}
}  // namespace honeypot::nano
