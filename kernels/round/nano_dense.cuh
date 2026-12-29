// SPDX-License-Identifier: Apache-2.0
// An FP16 matrix times the rows of a round, for every such matrix of Nano's layers: one loop, so that a layer's text stays short.
//
// A strip is eight columns and all rows. Its width is added up in 8, 12 or 16 parts, each from its first input to its last, then the parts in their order. These are the sums of
// multiply_half_rows, links_nano_wide and links_nano_latent, to the last bit. The router's scores are weighed against each other, and a tensor step rounds worse than an addition when much has been
// added up already: there each eight inputs are a sum of their own, those of a window are added up in FP32, the windows of a part too, and the parts as a tree. On rows of real texts the router is
// then nearer to FP64 than experts_choose_ten (kernels/test/walk_nano.py --recorded).
//
// A warp does four parts of a strip at once, a quarter, and then the next quarter. Where a matrix has few columns two warps share a strip and each does every other quarter. What a window of
// inputs needs is asked for while the window before it is multiplied. The rows lie in shared memory once for all strips of a block: a load of them for each strip would wait behind all codes
// that the processor has asked for.
#pragma once
#include <type_traits>
#include "../common/tensor.cuh"
#include "../experts/nano_product.cuh"
#include "../links/nano_mail.cuh"
#include "nano_list.cuh"
#include "nano_seek.cuh"

namespace honeypot::nano {

constexpr int Window = 64;  // inputs of each part that are brought at a time: 128 bytes

struct DenseRoom {
  union {
    uint4 weights[4][8][8];  // [part][column][eight inputs], turned by the column so that no load meets a bank twice
    float2 sums[4][8][4];    // [part][row][pair of columns]
  } strip[BlockWarps];
  union {
    uint4 rows[2][FewRows][4][8];  // [warp of a strip][row][part][eight inputs], turned by the row
    half whole[4096];           // the mixer's rows, normed here, sixteen bytes more each: so eight threads with a row each meet every bank once
  };
};
static_assert(sizeof(DenseRoom) <= sizeof(walk::Hall::room));

// A half as it is goes from card to card in a word of its own, behind another that is nothing but the mark.
__device__ __forceinline__ uint32_t exact(float x, unsigned turn) { return as_bits(__floats2half2_rn(0.f, x)) | links::mark(turn); }

// Two columns of a row are done.
__device__ __forceinline__ void put(const Here& here, const Dense& a, int row, int column, float x, float y) {
  const int second = column >= a.first, c = column - second * a.first, columns = second ? a.columns - a.first : a.first;
  const Put how = second ? a.rest : a.put;
  if (how == Put::Words) {
    const unsigned turn = here.turns()[row] + unsigned(a.exchange), word = links::pack(x, y) | links::mark(turn);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (i < a.mail.cards) a.mail.row(i, a.mail.rank, row, turn)[c / 2] = word;
  } else if (Drafts && how == Put::Exact) {
    // The other half of the line's words are nothing, but their marks have to turn as well.
    const unsigned turn = links::now_here(&a.mail.head(a.exchange + row).turn[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i >= a.mail.cards) break;
      uint2* const to = reinterpret_cast<uint2*>(a.mail.row(i, a.mail.rank, a.exchange + row, turn) + c);
      to[0] = {exact(x, turn), exact(y, turn)}, to[a.columns / 2] = {exact(0.f, turn), exact(0.f, turn)};
    }
  } else if (how == Put::Sigmoids) {
    static_cast<float2*>(a.output[second])[(row * columns + c) / 2] = {rows::sigmoid(x), rows::sigmoid(y)};
  } else {
    half2 v = __floats2half2_rn(x, y);
    if (how == Put::Squares) v = __floats2half2_rn(expert::activate(__low2float(v)), expert::activate(__high2float(v)));
    static_cast<half2*>(a.output[second])[(row * columns + c) / 2] = v;
  }
}

// The rows of the mixer as its next matrix wants them: each head's 64 values by their root mean square, as state::normalize() has them. Every block does it for itself: that takes less than to
// wait for one that does. The first block leaves them where that launch would.
__device__ __forceinline__ void norm_rows(const Here& here, const Dense& a, half* whole) {
  constexpr int Each = 6;  // heads of rows that a warp has at a time
  const int lane = threadIdx.x & 31, all = here.step().rows * (a.width / 64);
  const auto row_of = [&](int at) { return at * 43 >> (a.width == 384 ? 8 : 9); };  // at / heads, for the six heads or twelve that there are, and up to eight rows
#pragma unroll 1
  for (int from = threadIdx.x >> 5; from < all; from += Each * BlockWarps) {
    float x[Each] = {}, y[Each] = {};
    half n[Each] = {}, m[Each] = {};
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const int at = from + i * BlockWarps;
      if (at >= all) break;
      x[i] = __ldcg(a.raw + at * 64 + lane), y[i] = __ldcg(a.raw + at * 64 + lane + 32);
      const half* const weight = a.norm + at * 64 - row_of(at) * a.width + lane;
      n[i] = __ldg(weight), m[i] = __ldg(weight + 32);
    }
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const int at = from + i * BlockWarps;
      if (at >= all) break;
      const float gain = rsqrtf(warp_sum(x[i] * x[i] + y[i] * y[i]) / 64.f + 1.e-5f);
      const half front = x[i] * gain * float(n[i]), back = y[i] * gain * float(m[i]);
      half* const to = whole + at * 64 + row_of(at) * 8 + lane;
      to[0] = front, to[32] = back;
      if (here.block() == 0) {
        half* const out = const_cast<half*>(a.input) + at * 64 + lane;
        out[0] = front, out[32] = back;
      }
    }
  }
}

__device__ __forceinline__ void dense_step(Here& here) {
  DenseRoom& room = *reinterpret_cast<DenseRoom*>(here.room());
  const auto door = [&]() -> const Dense& { return here.step().as<Dense>(); };
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, line = lane & 7, group = lane >> 3;
  const int width = door().width, span = width / door().parts, team = door().team, side = warp & (team - 1), own = warp >> (team - 1);  // the warp's strip of those that the block has at a time
  // Read from the step each time, or they take registers that the loop needs.
  const auto columns = [&]() { return door().columns; };
  const auto rows = [&]() { return here.step().rows; };
  const auto phases = [&]() { return door().parts >> (team + 1); };
  const auto stride = [&]() { return here.step().blocks * door().each; };
  const Seat seat(lane);

  uint4 codes[8] = {}, inputs[2] = {};
  const auto ask_codes = [&](int strip, int phase, int at) __attribute__((always_inline)) {
    if (strip * 8 >= columns() || at + line * 8 >= span) return;
    const int second = strip * 8 >= door().first;
    const half* const from = door().matrix[second] + (strip * 8 - second * door().first) * width + (4 * (phase * team + side) + group) * span + at + line * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) codes[i] = __ldcs(reinterpret_cast<const uint4*>(from + i * door().width));
  };
  const auto ask_inputs = [&](int phase, int at) __attribute__((always_inline)) {
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (k < team && warp < rows() && at + line * 8 < span)
        inputs[k] = __ldcg(reinterpret_cast<const uint4*>(door().input + warp * width + (4 * (phase * team + k) + group) * span + at + line * 8));
  };

  int strip = here.block() * door().each + own;
  if (own >= door().each) strip = 1 << 20;  // there may be more warps than strips
  ask_codes(strip, 0, 0);
  here.wait_for_all();
  const bool raw = door().raw;  // the rows are the mixer's, and nobody has normed them yet
  if (raw) norm_rows(here, door(), room.whole);
  else ask_inputs(0, 0);
#pragma unroll 1
  for (int turn = 0; (turn * stride() + here.block() * door().each) * 8 < columns(); ++turn, strip += stride()) {
    const bool apart = door().put == Put::Sigmoids && strip * 8 < door().first;
    float2 total{};
#pragma unroll 1
    for (int phase = 0; phase < phases(); ++phase) {
      Tile sum;
      sum.clear();
#pragma unroll 1
      for (int at = 0; at < span; at += Window) {
        __syncthreads();  // nobody needs what lies there any more
#pragma unroll
        for (int i = 0; i < 8; ++i) room.strip[warp].weights[group][i][turned(line ^ i, group)] = codes[i];
        if (!raw)
#pragma unroll
          for (int k = 0; k < 2; ++k) room.rows[k][warp][group][turned(line ^ warp, group)] = inputs[k];
        int next = at + Window, then = phase, later = strip;
        if (next >= span) {
          next = 0;
          if (++then == phases()) then = 0, later += stride();
        }
        if (!raw) ask_inputs(then, next);
        ask_codes(later, then, next);
        __syncthreads();
        const auto multiply = [&](auto what) __attribute__((always_inline)) {
          constexpr bool Few = decltype(what)::value;
          Tile window;
          if constexpr (Few) window.clear();
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (at + i * 8 >= span) continue;
            const uint4 x = raw ? reinterpret_cast<const uint4*>(room.whole)[seat.line * (width / 8 + 1) + ((4 * phase + seat.group) * span + at) / 8 + i] : room.rows[side][seat.line][seat.group][turned(i ^ seat.line, seat.group)],
                        w = room.strip[warp].weights[seat.group][seat.line][turned(i ^ seat.line, seat.group)];
            Tile few = sum;
            if constexpr (Few) few.clear();
            few.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
            few.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
            if constexpr (Few) window.add(few);
            else sum = few;
          }
          if constexpr (Few) sum.add(window);
        };
        if (strip * 8 >= columns()) continue;
        if (apart) multiply(std::true_type{});
        else multiply(std::false_type{});
      }
      __syncwarp();
      float2(&to)[8][4] = room.strip[warp].sums[seat.group];
      const int c = (seat.column & 7) / 2;
      to[seat.row][c] = {sum.v0, sum.v1};
      to[seat.row][c + 2] = {sum.v4, sum.v5};
      to[seat.row + 2][c] = {sum.v2, sum.v3};
      to[seat.row + 2][c + 2] = {sum.v6, sum.v7};
      __syncthreads();
      if (side) continue;
      const auto plus = [](float2 a, float2 b) { return float2{a.x + b.x, a.y + b.y}; };
      float2 both{};
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const auto part = [&](int p) { return room.strip[warp + q].sums[p][lane / 4][lane % 4]; };
        if (q >= team) continue;
        if (apart) {
          both = plus(both, plus(plus(part(0), part(1)), plus(part(2), part(3))));
        } else {
#pragma unroll
          for (int p = 0; p < 4; ++p) total = plus(total, part(p));
        }
      }
      if (apart) total = plus(total, both);
    }
    if (strip * 8 < columns() && side == 0 && lane / 4 < rows()) put(here, door(), lane / 4, strip * 8 + 2 * (lane % 4), total.x, total.y);
  }
}

// One column a warp and eight rows, whose codes come all at once: the sums of rows::dots(), for the index keys, which are no eights of columns and which the search of a later round compares.
__device__ __forceinline__ void columns_step(Here& here) {
  constexpr int Pieces = 12, Rounds = 4, Each = Pieces / Rounds;  // of 512 bytes, which a warp loads at a time
  const auto door = [&]() -> const Columns& { return here.step().as<Columns>(); };
  struct Room {
    half column[BlockWarps][Each * 256], rows[8][Each * 256];
  };
  Room& room = *reinterpret_cast<Room*>(here.room());
  static_assert(sizeof(Room) <= sizeof(walk::Hall::room));
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  // Blocks beside each other have all columns for eight rows, the next ones for the next eight.
  const int across = (door().columns + BlockWarps - 1) / BlockWarps, own = Eights == 1 ? here.block() : here.block() % across, first = Eights == 1 ? 0 : here.block() / across * 8;
  const auto many = [&]() { return min(here.step().rows - first, 8); };
  // The rows of a quarter of the width: 96 loads of 16 bytes each, over the whole block.
  const auto ask = [&](uint4 (&to)[Each], int round) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < Each; ++i)
      if (t + i * 256 < many() * Each * 32) to[i] = __ldcg(reinterpret_cast<const uint4*>(door().input) + (first + (t + i * 256) / (Each * 32)) * (D / 8) + round * Each * 32 + (t + i * 256) % (Each * 32));
  };

  const int column = own * BlockWarps + warp;
  const bool works = column < door().columns;
  uint4 codes[Pieces] = {}, coming[2][Each] = {};
  if (works)
#pragma unroll
    for (int i = 0; i < Pieces; ++i) codes[i] = __ldcs(reinterpret_cast<const uint4*>(door().matrix) + column * (D / 8) + i * 32 + lane);
  here.wait();
  float sum[8] = {};
  ask(coming[0], 0);
  ask(coming[1], 1);
#pragma unroll
  for (int round = 0; round < Rounds; ++round) {
    uint4(&x)[Each] = coming[round & 1];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      reinterpret_cast<uint4*>(room.column[warp])[i * 32 + lane] = codes[round * Each + i];
      if (t + i * 256 < 8 * Each * 32) reinterpret_cast<uint4*>(room.rows[(t + i * 256) / (Each * 32)])[(t + i * 256) % (Each * 32)] = x[i];
    }
    if (round + 2 < Rounds) ask(x, round + 2);
    __syncthreads();
    if (works)
#pragma unroll 1
      for (int i = lane; i < Each * 256; i += 32) {
        const float weight = float(room.column[warp][i]);
#pragma unroll
        for (int r = 0; r < 8; ++r)
          if (r < many()) sum[r] = fmaf(float(room.rows[r][i]), weight, sum[r]);
      }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const float all = warp_sum(sum[r]);
    if (works && r < many() && !lane) door().output[(first + r) * door().stride + column] = all;
  }
  here.block_tells();
}
}  // namespace honeypot::nano
