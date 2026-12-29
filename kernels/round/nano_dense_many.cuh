// SPDX-License-Identifier: Apache-2.0
// The products of nano_dense.cuh for more than eight rows: the same sums, to the last bit.
//
// The codes come once for all rows. A strip is multiplied by several warps at once, each with eight other rows, and these bring its codes between them. And a block goes through all of its strips
// before it goes on to the next window of inputs, for the rows' inputs are as many bytes as the codes of thirty-two columns: read again for each strip they would be twice what the codes are.
#pragma once
#include "nano_dense.cuh"

namespace honeypot::nano {

constexpr int Beside = BlockWarps / Eights;  // strips that a block multiplies at the same time; in `Eights` turns it is through with all that it has
struct ManyRoom {
  // A window of eight rows' inputs, or of the eight columns of a strip: [row or column][part and eight inputs]. Sixteen bytes more each: so eight threads with a row each meet every bank once, and
  // all that a thread reads lies at fixed distances from one address. Turned by the row, as nano_dense.cuh has them, they took registers that are not there.
  using Eight = uint4[8][4 * 8 + 1];
  Eight rows[2 * Eights - 1];  // see place()
  union {
    Eight weights[Beside];
    float2 sums[BlockWarps][4][8][4];  // of a warp's strip and rows: [part][row][pair of columns]
  };
  float2 total[Eights][256];  // what each thread has added up of these, for the strips of each turn
};
static_assert(sizeof(ManyRoom) <= sizeof(walk::Hall::room));

// `Turns`: how often a block brings codes for one window. With one turn the next window's inputs all wait in registers. With more turns there is a register for eight rows only: they are asked for
// at one turn and laid down at the next, beside those that are still in use. The router's strips are always done in one turn (nano_list.cu).
template <int Turns>
__device__ __forceinline__ void multiply_many(Here& here) {
  constexpr int Brings = 8 / Eights, Waiting = Turns == 1 ? Eights : 1;  // columns that a warp brings of its strip, and rows whose inputs it has in registers
  ManyRoom& room = *reinterpret_cast<ManyRoom*>(here.room());
  const auto door = [&]() -> const Dense& { return here.step().as<Dense>(); };
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, line = lane & 7, group = lane >> 3;
  const int span = door().width / door().parts, eight = warp % Eights, own = warp / Eights;  // the rows that the warp multiplies, and its strip among those beside each other
  const auto width = [&]() { return door().width; };  // read from the step each time, as the others: the loop has no registers for them
  const auto columns = [&]() { return door().columns; };
  const auto rows = [&]() { return here.step().rows; };
  const auto each = [&]() { return door().each; };
  const Seat seat(lane);
  // Where the window of these eight rows lies. The last eight are laid down when nobody needs the window before any more, so they have one place; the others have two, by turns.
  const auto place = [&](int k, int side) { return Turns == 1 ? k : k == Eights - 1 ? 0 : 1 + k + side * (Eights - 1); };

  uint4 codes[Brings] = {}, inputs[Waiting] = {};
  // The block's strips begin at `base`. Is there one for this warp at this turn?
  const auto strip_of = [&](int base, int turn) { return turn * Beside + own < each() ? base + turn * Beside + own : 1 << 20; };
  const auto ask_codes = [&](int base, int turn, int phase, int at) __attribute__((always_inline)) {
    const int strip = strip_of(base, turn);
    if (strip * 8 >= columns() || at + line * 8 >= span) return;
    const int second = strip * 8 >= door().first;
    const half* const from = door().matrix[second] + (strip * 8 - second * door().first + eight * Brings) * width() + (4 * phase + group) * span + at + line * 8;
#pragma unroll
    for (int i = 0; i < Brings; ++i) codes[i] = __ldcs(reinterpret_cast<const uint4*>(from + i * width()));
  };
  const auto ask_inputs = [&](int k, int phase, int at) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < Waiting; ++i)
      if ((k + i) * 8 + warp < rows() && at + line * 8 < span)
        inputs[i] = __ldcg(reinterpret_cast<const uint4*>(door().input + size_t((k + i) * 8 + warp) * width() + (4 * phase + group) * span + at + line * 8));
  };
  const auto lay_inputs = [&](int k, int side) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < Waiting; ++i) room.rows[place(k + i, side)][warp][group * 8 + line] = inputs[i];
  };

  int base = here.block() * each(), side = 0;
  ask_codes(base, 0, 0, 0);
  here.wait();
#pragma unroll
  for (int k = 0; k < Eights; k += Waiting) {
    ask_inputs(k, 0, 0);
    if (k + Waiting < Eights) lay_inputs(k, 0);
  }
#pragma unroll 1
  while (base * 8 < columns()) {
#pragma unroll
    for (int turn = 0; turn < Turns; ++turn) room.total[turn][t] = {};
    float2 both{};  // of two phases of the router
#pragma unroll 1
    for (int phase = 0; phase < door().parts / 4; ++phase) {
      Tile sum[Turns];
#pragma unroll
      for (int turn = 0; turn < Turns; ++turn) sum[turn].clear();
#pragma unroll 1
      for (int at = 0; at < span; at += Window, side ^= 1) {
        int next = at + Window, then = phase, later = base;
        if (next >= span) {
          next = 0;
          if (++then == door().parts / 4) then = 0, later += here.step().blocks * each();
        }
#pragma unroll
        for (int turn = 0; turn < Turns; ++turn) {
          __syncthreads();  // nobody needs what lies there any more
          if (Turns == 1) lay_inputs(0, 0);
          else lay_inputs((turn + Eights - 1) % Eights, turn ? side ^ 1 : 0);
          ask_inputs(turn, then, next);
#pragma unroll
          for (int i = 0; i < Brings; ++i) room.weights[own][eight * Brings + i][group * 8 + line] = codes[i];
          if (turn + 1 < Turns && (turn + 1) * Beside < each()) ask_codes(base, turn + 1, phase, at);
          else if ((turn + 1) * Beside - each() < Beside) ask_codes(later, 0, then, next);
          __syncthreads();
          const int strip = strip_of(base, turn);
          if (strip * 8 >= columns()) continue;
          const auto multiply = [&](auto what) __attribute__((always_inline)) {
            constexpr bool Apart = decltype(what)::value;
            Tile window;
            if constexpr (Apart) window.clear();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (at + i * 8 >= span) continue;
              const uint4 x = room.rows[place(eight, side)][seat.line][seat.group * 8 + i], w = room.weights[own][seat.line][seat.group * 8 + i];
              Tile few = sum[turn];
              if constexpr (Apart) few.clear();
              few.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
              few.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
              if constexpr (Apart) window.add(few);
              else sum[turn] = few;
            }
            if constexpr (Apart) sum[turn].add(window);
          };
          if constexpr (Turns == 1)
            if (door().put == Put::Sigmoids && strip * 8 < door().first) {
              multiply(std::true_type{});
              continue;
            }
          multiply(std::false_type{});
        }
      }
      __syncthreads();  // the sums lie where the codes were
#pragma unroll
      for (int turn = 0; turn < Turns; ++turn) {
        const int strip = strip_of(base, turn);
        if (strip * 8 >= columns()) break;
        __syncwarp();
        float2(&to)[8][4] = room.sums[warp][seat.group];
        const int c = (seat.column & 7) / 2;
        to[seat.row][c] = {sum[turn].v0, sum[turn].v1};
        to[seat.row][c + 2] = {sum[turn].v4, sum[turn].v5};
        to[seat.row + 2][c] = {sum[turn].v2, sum[turn].v3};
        to[seat.row + 2][c + 2] = {sum[turn].v6, sum[turn].v7};
        __syncwarp();
        const auto plus = [](float2 a, float2 b) { return float2{a.x + b.x, a.y + b.y}; };
        const auto part = [&](int p) { return room.sums[warp][p][lane / 4][lane % 4]; };
        float2& total = room.total[turn][t];
        if (Turns == 1 && door().put == Put::Sigmoids && strip * 8 < door().first) {
          // Two phases are a branch of the tree.
          both = plus(both, plus(plus(part(0), part(1)), plus(part(2), part(3))));
          if (phase & 1) total = plus(total, both), both = {};
        } else {
          float2 all = total;
#pragma unroll
          for (int p = 0; p < 4; ++p) all = plus(all, part(p));
          total = all;
        }
      }
    }
    const int row = eight * 8 + lane / 4;
    if (row < rows())
#pragma unroll
      for (int turn = 0; turn < Turns; ++turn) {
        const int strip = strip_of(base, turn);
        if (strip * 8 < columns()) put(here, door(), row, strip * 8 + 2 * (lane % 4), room.total[turn][t].x, room.total[turn][t].y);
      }
    base += here.step().blocks * each();
  }
}
__device__ __forceinline__ void dense_many_step(Here& here) {
  if (here.step().as<Dense>().each <= Beside) multiply_many<1>(here);
  else multiply_many<Eights>(here);
}
}  // namespace honeypot::nano
