// SPDX-License-Identifier: Apache-2.0
// Include with HONEYPOT_QWEN_WALK. All steps take one to eight rows.
// Projection and posting take one share per participating block.
// The walk's router takes one extra share for grouping the winners.
// The mixer adds eight stripes per row to the shares of mix::step.
#pragma once
#include "qwen_out.cuh"
#include "../experts/qwen.cuh"
#include "../state/qwen_project.cuh"
#include "../state/qwen_mix.cuh"

namespace honeypot::qwen {
template <class Door>
__device__ __forceinline__ Mail step_mail(const Door& d) {
  return {static_cast<links::Box*>(d.state), d.rank, d.cards, d.most, d.columns / 2,
          static_cast<char*>(d.mail0), static_cast<char*>(d.mail1), static_cast<char*>(d.mail2), static_cast<char*>(d.mail3)};
}

// Partition a walk block among independent eight-column panels. Each
// group contributes four dot pieces. Sum in the standalone door's order.
template <int Pieces, class Here, class Product>
__device__ __forceinline__ void panels_step(Here& here, const Product& a, int block, int blocks) {
  static_assert(Pieces == 4 || Pieces == 8 || Pieces == 16);
  constexpr int panels = 32 / Pieces;
  const int t = threadIdx.x, lane = t % 32;
  const Seat seat(lane);
  const int piece = t / 32 * 4 + seat.group;
  const int group = piece / Pieces;
  const int r = seat.line < a.rows ? seat.line : 0;
  auto* sums = reinterpret_cast<float2 (*)[8][4]>(here.room());
  for (int first = panels * block; first < Product::columns / 8; first += panels * blocks) {
    const int col = (first + group) * 8;
    constexpr int span = Product::width / Pieces;
    Tile tile{};
#pragma unroll 2
    for (int i = 0; i < span; i += 8) {
      const int k = piece % Pieces * span + i;
      const uint4 x = a.left(r, k), w = a.right(col + seat.line, k);
      tile.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
      tile.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
    }
    const int c = (seat.column & 7) / 2;
    sums[piece][seat.row][c] = make_float2(tile.v0, tile.v1);
    sums[piece][seat.row + 2][c] = make_float2(tile.v2, tile.v3);
    sums[piece][seat.row][c + 2] = make_float2(tile.v4, tile.v5);
    sums[piece][seat.row + 2][c + 2] = make_float2(tile.v6, tile.v7);
    __syncthreads();
    if constexpr (requires { a.before_sum(); }) a.before_sum();
    if (t / 32 % (Pieces / 4) == 0 && lane / 4 < a.rows) {
      float2 v{};
#pragma unroll
      for (int i = 0; i < Pieces; ++i) {
        const auto p = sums[group * Pieces + i][lane / 4][lane % 4];
        v.x += p.x;
        v.y += p.y;
      }
      a.store(lane / 4, col + 2 * (lane % 4), v.x, v.y);
    }
    __syncthreads();
  }
}

template <int Pieces, class Here, class Product>
__device__ __forceinline__ void post_step(Here& here, const Product& a) {
  here.wait();
  panels_step<Pieces>(here, a, here.block(), here.step().blocks);
  here.block_tells();
}

// Eight scores per block, two gate panels per block, one block for all
// gains. The walk groups all winners in one block.
template <int Cards, bool Group = false, class Here>
__device__ __forceinline__ void route_step(Here& here) {
  const auto& d = here.step().template as<experts_qwen_route_t>();
  const SharedGate<Cards> a{d};
  const int b = here.block(), t = threadIdx.x, warp = t / 32;
  const int tile = Group && (Cards == 4 || a.rows <= 6) ? 2 : 4;
  const int scores = 32 * ((a.rows + tile - 1) / tile);
  constexpr int panels = SharedGate<Cards>::columns / 16;
  if (b < 32) {
    const auto* w = rows::h(a.router) + (8 * b + warp) * 2048 + (t % 32) * 64;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(w));
  }
  here.wait();
  if (b < scores) {
    const int expert = (b % 32) * 8 + warp;
    if (a.rows == 1) solo_score(a, expert);
    else if (tile == 2) route_scores<2>(a, expert, b / 32 * 2);
    else route_scores<4>(a, expert, b / 32 * 4);
  } else if (b < scores + panels) {
    panels_step<16>(here, a, b - scores, panels);
  } else if (warp < a.rows) {
    if (a.rows == 1) solo_score(a, 256);
    else gain(a, warp);
  }
  here.block_tells();
  // The sharded walk gives one warp to each row. All choices thus
  // stay in the same block until the slot grouping has finished.
  if (Group ? b == 0 : b < a.rows) {
    here.wait_for_own(scores + panels + 1);
    const int row = Group ? warp : b, lane = t % 32;
    if (Group ? warp < a.rows : !warp) {
      const int at = row * 8 + lane;
      if (lane < 8) ints(a.perm)[at] = ints(a.offsets)[at] = at;
      if (!row && !lane) ints(a.offsets)[8 * a.rows] = 8 * a.rows;
      const experts_route_t route{a.rows, a.hidden, a.router, a.weights, a.perm, a.ids, a.offsets};
      winners(route, row, lane, f(a.scores) + row * 256);
    }
    if constexpr (Group) {
      __syncthreads();
      if (!warp) {
        auto& groups = *static_cast<ShortGroups*>(a.scores);
        if (a.rows == 1) {
          if (lane < 8) {
            groups.ids[lane] = ints(a.ids)[lane];
            groups.perm[lane] = lane;
          }
          if (lane <= 8) groups.offsets[lane] = lane;
        } else {
          collect_slots(lane, a, *reinterpret_cast<SlotMasks*>(here.room()), groups);
        }
      }
    }
    here.block_tells();
  }
}

// Two eight-column panels of the four-card projection fit in one
// block. All eight warps ask for the weights together. Two consume
// them in four 256-element pieces and post the result in rank order.
struct OutRoom {
  uint4 weights[4][32][16];
  float2 sums[2][4][8][4];

  __device__ uint4& at(int part, int k, int col) {
    return weights[part][k][col ^ (k & 7) ^ ((part & 1) * 4)];
  }
};

template <class Here>
__device__ __forceinline__ void output_pair(Here& here, const Out<4>& a) {
  static_assert(sizeof(OutRoom) <= 9472 * sizeof(float));
  auto& room = *reinterpret_cast<OutRoom*>(here.room());
  const int warp = threadIdx.x / 32, t = threadIdx.x % 32;
  const int first = 16 * here.block();
  uint4 cache[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    cache[i] = a.right(first + warp + (i / 4) * 8, (i % 4) * 256 + 8 * t);
#pragma unroll
  for (int i = 0; i < 8; ++i) room.at(i % 4, t, warp + (i / 4) * 8) = cache[i];
  here.wait();
  if (warp < 2) {
    const Seat seat(t);
    const int row = seat.line < a.rows ? seat.line : 0;
    const int col = 8 * warp + seat.line;
    Tile tile{};
#pragma unroll 8
    for (int j = 0; j < 32; ++j) {
      const uint4 x = a.left(row, seat.group * 256 + j * 8);
      const uint4 w = room.at(seat.group, j, col);
      tile.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
      tile.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
    }
    const int c = (seat.column & 7) / 2;
    auto& p = room.sums[warp][seat.group];
    p[seat.row][c] = make_float2(tile.v0, tile.v1);
    p[seat.row + 2][c] = make_float2(tile.v2, tile.v3);
    p[seat.row][c + 2] = make_float2(tile.v4, tile.v5);
    p[seat.row + 2][c + 2] = make_float2(tile.v6, tile.v7);
    __syncwarp();
    if (t / 4 < a.rows) {
      float2 total{};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 v = room.sums[warp][i][t / 4][t % 4];
        total.x += v.x;
        total.y += v.y;
      }
      a.store(t / 4, first + 8 * warp + 2 * (t % 4), total.x, total.y);
    }
  }
  here.block_tells();
}

template <int Cards, class Here>
__device__ __forceinline__ void output_step(Here& here) {
  const auto& d = here.step().template as<links_qwen_out_t>();
  const Out<Cards> a{d.rows, step_mail(d), rows::h(d.input), rows::h(d.matrix)};
  if constexpr (Cards == 4) output_pair(here, a);
  else post_step<8>(here, a);
}

template <int Cards, class Here>
__device__ __forceinline__ void shared_step(Here& here) {
  const auto& d = here.step().template as<experts_qwen_send_t>();
  post_step<4>(here, SharedDown<Cards>{d.rows, step_mail(d), rows::h(d.middle), rows::h(d.down),
                                      rows::f(d.gain), rows::f(d.routed)});
}

// The last eight blocks per row take one stripe each. Apply the same
// word to all four streams before any normalizer starts. Most blocks
// already hold the first matrix when the senders arrive.
template <int Cards>
__device__ __forceinline__ void add_stripe(const Mail& mail, int block, float* wide, const float* gains) {
  const int t = threadIdx.x, row = block / 8, col = block % 8 * 256 + t;
  const float v = take<Cards>(mail, block * 256 + t);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int stream = 4 * row + s;
    wide[stream * 2048 + col] += gains[stream] * v;
  }
  __syncthreads();
  if (!t) ++mail.head(block).turn[0];
}

// Let the ordinary walk mixer load down before it waits. Its internal
// counts start after the incoming stripes and its input is already wide.
template <int Cards, class Here, class Door = state_qwen_mix_t>
struct Receiver {
  Here& here;
  const Door& d;
  __device__ const Receiver& step() const { return *this; }
  template <class T>
  __device__ T as() const {
    return T{d.rows, d.wide, d.norm, d.down, d.up, d.block, d.hidden, d.gains, d.scratch};
  }
  __device__ float* room() const { return here.room(); }
  __device__ int block() const { return here.block(); }
  __device__ void wait() {
    here.wait();
    const int stripe = block() - (160 - 8 * d.rows);
    if (stripe >= 0) {
      add_stripe<Cards>(step_mail(d), stripe, rows::f(d.wide), rows::f(d.gains));
      here.block_tells();
    }
    if (block() >= 128) wait_for_own(0);
  }
  __device__ void wait_for_own(int n) const { here.wait_for_own(8 * d.rows + n); }
  __device__ void block_tells() const { here.block_tells(); }
};

template <int Cards, class Here>
__device__ __forceinline__ void mixer_step(Here& here) {
  Receiver<Cards, Here> input{here, here.step().template as<state_qwen_mix_t>()};
  mix::step<false>(input);
}
}  // namespace honeypot::qwen
