// SPDX-License-Identifier: Apache-2.0
// The head as a step of a walk: a matrix with more panels than the card has warps, for up to sixteen rows, to the bits of a multiply in one part.
//
// One panel a warp would leave a second round to a few of them, while the others stand. So the panels of a block are laid end to end and cut into as many stretches of the same length as
// it has warps. Where a cut falls inside a panel, the warp behind the cut begins with that panel's first windows, and the warp before it ends with the last ones: by then
// the sums so far have been handed over in the block, and a panel is added up in one chain as ever. No panel is longer than a stretch, so nobody waits for anybody who waits.
#pragma once

#include "shared.cuh"

namespace honeypot::walk {

struct HeadStep {
  const uint2* codes;  // [panel][group][32]
  const uint8_t* scales;
  const uint8_t* bases;  // or null: see planes.cuh
  const half* input;
  half* output;
  int panels, columns;  // columns: of the output, 32 a panel
  float scale;
};
constexpr int HeadGroups = RowWidth / 16;
// Every block needs as many panels as it has warps, or a panel would be longer than a stretch.
constexpr bool head_fits(int width, int panels) { return width == RowWidth && panels >= Blocks * BlockWarps; }

template <int Tall, class Form>
__device__ __forceinline__ void head_step(Here& here, Form) {
  constexpr int Ahead = Tall == 1 ? 8 : 4, Eights = Ahead * 2, Windows = HeadGroups / Ahead, Fours = Tall * 2, Loads = Eights / 8 * Fours;
  struct Stage {
    uint4 rows[Tall][Eights][Rows];
    Tile handed[Tall][32];
  };
  struct Room {
    Stage of[BlockWarps];
    int there[BlockWarps];  // whether what is handed to a warp has come
  };
  static_assert(sizeof(Room) <= sizeof Hall::room);
  Room& room = *reinterpret_cast<Room*>(here.room());
  const auto door = [&]() -> const HeadStep& { return here.step().as<HeadStep>(); };
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const Seat seat(lane);
  if (threadIdx.x < BlockWarps) room.there[threadIdx.x] = 0;

  const int begin = here.block() * door().panels / here.step().blocks, all = ((here.block() + 1) * door().panels / here.step().blocks - begin) * Windows;
  const int stretch = (all + BlockWarps - 1) / BlockWarps, from = warp * stretch, until = min(from + stretch, all);
  // A place of the stretch as a panel and a window of it. Of a panel that the warp before has the end of, this one does the first windows, and of its own last panel, if that is cut, the last ones.
  const auto window = [&](int at) { return at / Windows * Windows < from ? at - from : (at / Windows + 1) * Windows > until ? Windows - (until - at) : at % Windows; };
  const auto group = [&](int at) { return (size_t(begin + at / Windows) * HeadGroups + window(at) * Ahead) * 32; };

  typename Form::template Reader<Ahead> weights;
  const auto ask = [&](int at, size_t on, int g) {
    if (at < until) weights.load(door(), on + g * 32 + lane, g);
  };
  // The panel of a window, if that is the first one that this warp has of it.
  const auto turn = [&](int at) {
    if (at < until && (at == from || at % Windows == 0)) weights.turn(door(), begin + at / Windows, lane);
  };
  turn(from);
#pragma unroll
  for (int g = 0; g < Ahead; ++g) ask(from, group(from), g);

  // A load is 64 values of four rows, through the processor's own cache as in within().
  uint4 brought[Loads];
  const auto bring = [&](int at) {
    const uint4* rows = reinterpret_cast<const uint4*>(door().input) + (at < until ? window(at) * Ahead * 2 : 0) + (lane & 7);
#pragma unroll
    for (int i = 0; i < Loads; ++i) {
      const int row = (lane >> 3) + i % Fours * 4;
      brought[i] = row < here.step().rows && at < until ? rows[row * (HeadGroups * 2) + i / Fours * 8] : uint4{};
    }
  };
  const auto lay_down = [&] {
    __syncwarp();
#pragma unroll
    for (int i = 0; i < Loads; ++i) room.of[warp].rows[i % Fours / 2][(lane & 7) + i / Fours * 8][((lane >> 3) + (i & 1) * 4) ^ (lane & 1) * 4] = brought[i];
    __syncwarp();
  };
  here.wait();
  bring(from);
  lay_down();

  Tile sum[Tall] = {};
#pragma unroll 1
  for (int at = from; at < until; ++at) {
    if (at == from || at % Windows == 0) {  // a panel begins
      weights.ready();
      const bool taken = (at / Windows + 1) * Windows > until;
      if (taken) {
        while (!*const_cast<const volatile int*>(&room.there[warp])) {}
        __threadfence_block();  // or what was handed over may be read before the word that it has come
      }
#pragma unroll
      for (int k = 0; k < Tall; ++k) {
        if (taken) sum[k] = room.of[warp].handed[k][lane];
        else sum[k].clear();
      }
    }
    bring(at + 1);  // no window further: 1,280 warps with two windows each on their way drive each other out of the second cache (four cards: 338 us then, 253 without)
    const size_t on = at + 1 < until ? group(at + 1) : 0;
    turn(at + 1);
#pragma unroll
    for (int g = 0; g < Ahead; ++g) {
      uint4 b[2];
      weights.values(g, b[0], b[1]);
      ask(at + 1, on, g);
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int k = 0; k < Tall; ++k) {
          const uint4 x = room.of[warp].rows[k][g * 2 + e][seat.line ^ e * 4];
          sum[k].add_row_column(crew::low(x), crew::low(b[e]));
          sum[k].add_row_column(crew::high(x), crew::high(b[e]));
        }
    }
    if (at + 1 == until || (at + 1) % Windows == 0) {  // it ends, or goes to the warp before
      if (at / Windows * Windows < from) {
#pragma unroll
        for (int k = 0; k < Tall; ++k) room.of[warp - 1].handed[k][lane] = sum[k];
        __threadfence_block();
        __syncwarp();
        if (lane == 0) *const_cast<volatile int*>(&room.there[warp - 1]) = 1;
      } else {
#pragma unroll
        for (int k = 0; k < Tall; ++k) {
          const int row = k * Rows + seat.row;
          half* to = door().output + size_t(row) * door().columns + (begin + at / Windows) * Panel + seat.column;
          const auto put = [&](half* to, float a, float b) { *reinterpret_cast<half2*>(to) = __floats2half2_rn(a * door().scale, b * door().scale); };
          if (row < here.step().rows) put(to, sum[k].v0, sum[k].v1), put(to + 4, sum[k].v4, sum[k].v5);
          if (row + 2 < here.step().rows) put(to + 2 * door().columns, sum[k].v2, sum[k].v3), put(to + 2 * door().columns + 4, sum[k].v6, sum[k].v7);
        }
      }
    }
    if (at + 1 < until) lay_down();
  }
  here.block_tells();
}
template <int Tall>
__device__ __forceinline__ void head_step(Here& here) {
  if (here.step().as<HeadStep>().bases) head_step<Tall>(here, Bases{});
  else head_step<Tall>(here, Scales{});
}

}  // namespace honeypot::walk
