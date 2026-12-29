// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// The filter, the residual and the norm from 1CatRT 651a55f5cd csrc/sm70/kernels/norm_quant/hc_dflash2.cu, through draft/block.cu.
//
// The drafter's filter over several cards: for the programs of draft.cu, and for a walk that goes through all its layers (round/draft.cuh). It mixes a row with the one before it in
// its block; how, that hangs on the row itself: a matrix of 1,664 columns says it, which the cards share by its width.
//
// `turn_of(row, piece)` says how often a row was sent before; `wait()` comes before rows are read that others write, and behind what can be asked for without them.
#pragma once

#include "next.cuh"

namespace honeypot::links {
namespace filter {
using namespace drafting;

constexpr int Deltas = 4 * Groups, DeltaWords = Deltas / 2;  // two sides with two taps, a number for each sixteen columns
static_assert(DeltaWords == RowPieces * 32);

// The filter for eight columns: what this row and the one before it are multiplied with.
struct Tap {
  uint4 base, row;
  float first, second;  // what the matrix says for this thread's two fours
};
__device__ __forceinline__ void add(float (&y)[8], const Tap& tap) {
  const auto pair = [&](int i, uint32_t base, uint32_t row, float delta) {
    const float2 b = as_floats(base), x = as_floats(row);
    y[i] = fmaf(b.x + delta, x.x, y[i]);
    y[i + 1] = fmaf(b.y + delta, x.y, y[i + 1]);
  };
  pair(0, tap.base.x, tap.row.x, tap.first);
  pair(2, tap.base.y, tap.row.y, tap.first);
  pair(4, tap.base.z, tap.row.z, tap.second);
  pair(6, tap.base.w, tap.row.w, tap.second);
}
__device__ __forceinline__ float once(float x) { return __half2float(__float2half_rn(x)); }

constexpr int Teams = 2, TeamWarps = 4, Step = TeamWarps * 4;  // a team has eight columns; its warps' groups take eight values each at a step
constexpr int DeltaBlocks = Deltas / (8 * Teams);              // for every strip of rows

// Sixteen columns and `Eights` times eight rows. `Ahead`: so many steps are on their way while one is multiplied.
template <int Eights, class A, class TurnOf, class Wait>
__device__ __forceinline__ void send_deltas(const A& a, int block, float (&parts)[Teams][TeamWarps][Eights][64], const TurnOf& turn_of, const Wait& wait) {
  constexpr int Ahead = Eights > 2 ? 2 : 4;
  const int t = threadIdx.x, warp = t >> 5, team = warp / TeamWarps, member = warp % TeamWarps;
  const int column = (block % DeltaBlocks * Teams + team) * 8, top = block / DeltaBlocks * Eights * 8;
  const int word = t % (TeamWarps * 32), mine = top + word / 4;  // two columns of a row, for this thread to send
  const bool sends = word < Eights * 32 && mine < a.rows;
  const unsigned turn = sends ? turn_of(mine, column / 64) : 0;
  const Seat seat(t & 31);
  const int steps = H / 8 / Step / a.mail.cards, first = a.mail.rank * steps * Step + member * 4 + seat.group;
  const uint4* weight = a.weight + size_t(column + seat.line) * (H / 8) + first;
  const uint4* input = a.input + size_t(top + seat.line) * (H / 8) + first;
  const int left = a.rows - top - seat.line;

  Tile sums[Eights];
#pragma unroll
  for (int i = 0; i < Eights; ++i) sums[i].clear();
  uint4 w[Ahead], x[Ahead][Eights];
  const auto bring_weights = [&](int slot, int step) { w[slot] = step < steps ? __ldcs(weight + step * Step) : uint4{}; };
  const auto bring_rows = [&](int slot, int step) {
#pragma unroll
    for (int i = 0; i < Eights; ++i) x[slot][i] = step < steps && i * 8 < left ? __ldcg(input + size_t(i) * 8 * (H / 8) + step * Step) : uint4{};
  };
#pragma unroll
  for (int k = 0; k < Ahead; ++k) bring_weights(k, k);
  wait();
#pragma unroll
  for (int k = 0; k < Ahead; ++k) bring_rows(k, k);
#pragma unroll 1
  for (int step = 0; step < steps; step += Ahead)
#pragma unroll
    for (int k = 0; k < Ahead; ++k) {
      if (step + k >= steps) break;
#pragma unroll
      for (int i = 0; i < Eights; ++i) sums[i].add_row_column(make_uint2(x[k][i].x, x[k][i].y), make_uint2(w[k].x, w[k].y));
#pragma unroll
      for (int i = 0; i < Eights; ++i) sums[i].add_row_column(make_uint2(x[k][i].z, x[k][i].w), make_uint2(w[k].z, w[k].w));
      bring_weights(k, step + k + Ahead);
      bring_rows(k, step + k + Ahead);
    }

#pragma unroll
  for (int i = 0; i < Eights; ++i) {
    const auto groups = [](float v) {
      v += __shfl_xor_sync(~0u, v, 4);
      return v + __shfl_xor_sync(~0u, v, 8);
    };
    const Tile& s = sums[i];
    const float2 p = {groups(s.v0), groups(s.v1)}, q = {groups(s.v4), groups(s.v5)}, u = {groups(s.v2), groups(s.v3)}, v = {groups(s.v6), groups(s.v7)};
    if (seat.group) continue;
    float* to = parts[team][member][i] + seat.row * 8 + seat.column;
    *reinterpret_cast<float2*>(to) = p;
    *reinterpret_cast<float2*>(to + 4) = q;
    *reinterpret_cast<float2*>(to + 16) = u;
    *reinterpret_cast<float2*>(to + 20) = v;
  }
  __syncthreads();
  if (!sends) return;
  float2 sum = {};
#pragma unroll
  for (int k = 0; k < TeamWarps; ++k) {
    const float2 two = reinterpret_cast<const float2*>(parts[team][k][word / 32])[word % 32];
    sum.x += two.x;
    sum.y += two.y;
  }
  const unsigned out = pack(sum.x, sum.y) | mark(turn);
#pragma unroll
  for (int k = 0; k < 4; ++k)
    if (k < a.mail.cards) a.mail.row(k, a.mail.rank, mine, turn)[column / 2 + word % 4] = out;
}

// A piece of a row takes the words of all cards for it and gives the filter's first side.
template <int Cards, class A, class Wait>
__device__ __forceinline__ void first_side(const A& a, int row, int piece, unsigned turn, const Wait& wait) {
  const int lane = threadIdx.x & 31, group = piece * 16 + lane / 4;
  Tap taps[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) taps[k].base = fours_of(a.base + k * (H / 8), piece);
  wait();
#pragma unroll
  for (int k = 0; k < 2; ++k) taps[k].row = k && row % a.block == 0 ? uint4{} : fours_of(a.input + size_t(row - k) * (H / 8), piece);
  // Each word once: a piece of the whole row goes to memory, for the other side; and what the first side needs of both taps.
  const int word[5] = {piece * 32 + lane, group / 2, (group + 8) / 2, (Groups + group) / 2, (Groups + group + 8) / 2};
  uint32_t got[5];
  words_of_all<Cards>(a.mail, row, word, turn, got);
  a.delta[size_t(row) * DeltaWords + word[0]] = got[0];
  const auto part = [&](uint32_t two) { const float2 v = as_floats(two); return group & 1 ? v.y : v.x; };
  float y[8] = {};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    taps[k].first = part(got[1 + 2 * k]);
    taps[k].second = part(got[2 + 2 * k]);
    if (k == 0 || row % a.block) add(y, taps[k]);
  }
  const auto two = [&](int i) { return as_bits(__floats2half2_rn(once(y[i]) * a.scale, once(y[i + 1]) * a.scale)); };
  put_fours(a.output + size_t(row) * (H / 8), piece, make_uint4(two(0), two(2), two(4), two(6)));
}

// A piece of a row takes O or down of all cards, for its own row and for the one before it in the block (`again`: how often that was sent), gives the filter's second side to the
// residual, and norms that for the next part.
template <int Cards, class A, class Wait>
__device__ __forceinline__ void second_side(const A& a, int row, int piece, unsigned turn, unsigned again, const Wait& wait) {
  const int lane = threadIdx.x & 31, group = piece * 16 + lane / 4;
  const bool two = row % a.block;
  const uint4 bases[2] = {fours_of(a.base + 2 * (H / 8), piece), fours_of(a.base + 3 * (H / 8), piece)}, weight = fours_of(a.weight, piece);
  wait();
  float y[8] = {};
#pragma unroll
  for (int k = 0; k < 2; ++k)
    if (k == 0 || two) {
      const half* delta = a.delta + size_t(row) * Deltas + (2 + k) * Groups + group;
      Tap tap;
      tap.base = bases[k];
      tap.first = __half2float(delta[0]);
      tap.second = __half2float(delta[8]);
      tap.row = row_of_all<Cards>(a.mail, row - k, piece, k ? again : turn);
      add(y, tap);
    }
  float* past = a.past + size_t(row) * H + 4 * first_four(piece);
  float4 lo = *reinterpret_cast<const float4*>(past), hi = *reinterpret_cast<const float4*>(past + 4 * NextFour);
  float sum = 0.f;
  const auto residual = [&](float& past, float y) {
    past = bf(fmaf(once(y), 256.f, past));
    sum = fmaf(past, past, sum);
  };
  residual(lo.x, y[0]), residual(lo.y, y[1]), residual(lo.z, y[2]), residual(lo.w, y[3]);
  residual(hi.x, y[4]), residual(hi.y, y[5]), residual(hi.z, y[6]), residual(hi.w, y[7]);
  *reinterpret_cast<float4*>(past) = lo;
  *reinterpret_cast<float4*>(past + 4 * NextFour) = hi;
  const float factor = rsqrtf(row_sum(sum, piece, a.mail.head(row).sum[0], turn, a.mail) / float(H) + Epsilon);
  const auto pair = [&](float x, float y, uint32_t weight) {
    const float2 w = as_floats(weight);
    return as_bits(__floats2half2_rn(bf(x * factor * bf(w.x)), bf(y * factor * bf(w.y))));
  };
  put_fours(a.hidden + size_t(row) * (H / 8), piece,
            make_uint4(pair(lo.x, lo.y, weight.x), pair(lo.z, lo.w, weight.y), pair(hi.x, hi.y, weight.z), pair(hi.z, hi.w, weight.w)));
}

// ---- what no launch and no walk takes

template <class Door>
const char* wrong_rows(const Door& d) {
  return !chats_ok(d.chats) || !block_ok(d.block) ? "expected 1 to 16 blocks of 2 to 16 rows" : wrong_mail(d, d.chats * d.block);
}
template <class Door>
const char* wrong_inlet(const Door& d) {
  if (const char* error = wrong_rows(d)) return error;
  if (What(d.what) == What::Silu) return "the drafter's gate has an activation of its own";
  return wrong_next(d, d.chats * d.block, 2 * Strip);
}
template <class Door>
const char* wrong_outlet(const Door& d) {
  if (const char* error = wrong_rows(d)) return error;
  if (const char* error = wrong(d.width, d.columns)) return error;
  if (d.width < BlockWarps * WindowValues) return "a share has at least 512 values";
  return d.factor > 0 ? nullptr : "bad scale";
}

}  // namespace filter
}  // namespace honeypot::links
