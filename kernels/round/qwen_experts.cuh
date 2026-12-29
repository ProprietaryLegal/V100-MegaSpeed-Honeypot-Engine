// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "qwen_list.cuh"
#include "qwen_route.cuh"
#include "../multiply/panels.cuh"

namespace honeypot::qwen {
using rows::h;
using rows::lane;

// Each warp owns one expert for a pair of rows in a short round.
// Wider rounds reuse the router weight across four rows.
__device__ __forceinline__ void route(Here& here) {
  const auto& a = here.step().as<Router>();
  const bool pair = a.d.rows <= 4;
  const int first = (pair ? 2 : 4) * (here.block() / 32);
  const int e = 8 * (here.block() % 32) + threadIdx.x / 32;
  const half* w = h(a.d.router) + e * 2048;
  if (pair) {
    const int second = min(first + 1, a.d.rows - 1);
    // A short round can issue every router weight before the mixer
    // finishes. The eight warps each own one row of the router.
    auto* tile = reinterpret_cast<uint4*>(here.room()) + (threadIdx.x / 32) * 256;
    uint4 stripe[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) stripe[i] = __ldcs(reinterpret_cast<const uint4*>(w) + lane() + i * 32);
    here.wait();
#pragma unroll
    for (int i = 0; i < 8; ++i) tile[lane() + i * 32] = stripe[i];
    __syncwarp();
    float x = 0, y = 0;
#pragma unroll 16
    for (int k = lane(); k < 2048; k += 32) {
      const float weight = float(h(tile)[k]);
      x = fmaf(float(h(a.d.hidden)[first * 2048 + k]), weight, x);
      y = fmaf(float(h(a.d.hidden)[second * 2048 + k]), weight, y);
    }
    x = warp_sum(x);
    y = warp_sum(y);
    if (!lane()) {
      a.scores[256 * first + e] = x;
      if (second != first) a.scores[256 * second + e] = y;
    }
    here.block_tells();
    return;
  }
  float s[4]{};
  here.wait();
#pragma unroll 4
  for (int k = lane(); k < 2048; k += 32) {
    float weight = float(w[k]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = first + j < a.d.rows ? first + j : first;
      s[j] = fmaf(float(h(a.d.hidden)[row * 2048 + k]), weight, s[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float total = warp_sum(s[j]);
    if (!lane() && first + j < a.d.rows) a.scores[(first + j) * 256 + e] = total;
  }
  here.block_tells();
}

__device__ __forceinline__ void choose(Here& here) {
  const auto& a = here.step().as<Router>();
  const auto& d = a.d;
  const int r = here.block(), t = threadIdx.x;
  here.wait();
  if (t < 8) {
    int slot = 8 * r + t;
    ints(d.perm)[slot] = slot;
    ints(d.offsets)[slot] = slot;
  }
  if (!t && !r) ints(d.offsets)[8 * d.rows] = 8 * d.rows;
  if (t < 32) {
    winners({d.rows, d.hidden, d.router, d.weights, d.perm, d.ids, d.offsets}, r, t, a.scores + r * 256);
    if (d.rows == 1) {
      // A single row has eight distinct choices. Its winning warp
      // already knows all the groups. No separate scan is needed.
      __syncwarp();
      auto& groups = *reinterpret_cast<ShortGroups*>(a.scores);
      if (t < 8) {
        groups.ids[t] = ints(d.ids)[t];
        groups.perm[t] = t;
      }
      if (t <= 8) groups.offsets[t] = t;
    }
  }
  here.block_tells();
}

__device__ __forceinline__ void collect(Here& here) {
  const auto& a = here.step().as<experts_skinny_t>();
  here.wait();
  if (threadIdx.x < 32)
    collect_slots(lane(), a, *reinterpret_cast<SlotMasks*>(here.room()), *static_cast<ShortGroups*>(a.routed));
  here.block_tells();
}

// An eighth of one panel. The two halves of a group accumulate
// separately, exactly as for the ordinary skinny door. Only weights are
// read-only here: another block produced the input in this very launch.
template <int Width>
__device__ __forceinline__ Tile product(const void* codes, const void* scales, const half* row,
                                       int panel, int part, int lane) {
  constexpr int groups = Width / (8 * 16);
  const int begin = (panel * 8 + part) * groups;
  const uint2* packed = static_cast<const uint2*>(codes) + begin * 32 + lane;
  const auto* by = static_cast<const uint8_t*>(scales) + begin * 32 + lane;
  const uint4* values = reinterpret_cast<const uint4*>(row) + part * groups * 2;
  Tile low{}, high{};
#pragma unroll 4
  for (int k = 0; k < groups; ++k) {
    const uint2 pair = __ldcs(packed + k * 32);
    const half2 scale = scale_pair(__ldcs(by + k * 32));
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const uint4 x = __ldcg(values + 2 * k + side);
      half2 a, b, c, d;
      values_of_panel(side ? pair.y : pair.x, scale, a, b, c, d);
      low.add_row_column(make_uint2(x.x, x.y), make_uint2(as_bits(a), as_bits(b)));
      high.add_row_column(make_uint2(x.z, x.w), make_uint2(as_bits(c), as_bits(d)));
    }
  }
  low.add(high);
  return low;
}

// Each warp visits all eight stripes of its 32 columns in sum order.
// The gate has already populated the routed slots, including duplicates.
template <int Width>
__device__ __forceinline__ void down_warp(Here& here) {
  const auto& a = here.step().as<experts_skinny_t>();
  const auto& groups = *static_cast<const ShortGroups*>(a.routed);
  const int l = lane();
  const Seat seat(l);
  here.wait();
  for (int i = here.block(); i < a.rows * 8 * 8; i += here.step().blocks) {
    const int group = i / 8, col = (i % 8) * 8 + threadIdx.x / 32;
    const int first = groups.offsets[group], count = groups.offsets[group + 1] - first;
    if (!count) break;
    const int e = groups.ids[group];
    const int* slots = groups.perm + first;
    const int slot = slots[seat.line < count ? seat.line : 0];
    const half* x = h(a.middle) + slot * Width;
    Tile sum{};
#pragma unroll 1
    for (int part = 0; part < 8; ++part) sum.add(product<Width>(a.w2, a.s2, x, e * 64 + col, part, l));
    const float scale = f(a.g2)[e] * Undone;
    auto save = [&](int row, float left, float right, float next, float last) {
      if (row >= count) return;
      const int dest = slots[row];
      const float by = f(a.weights)[dest];
      auto* out = reinterpret_cast<float2*>(f(a.partial) + dest * 2048 + col * 32 + seat.column);
      out[0] = make_float2(left * scale * by, right * scale * by);
      out[2] = make_float2(next * scale * by, last * scale * by);
    };
    save(seat.row, sum.v0, sum.v1, sum.v4, sum.v5);
    save(seat.row + 2, sum.v2, sum.v3, sum.v6, sum.v7);
  }
  here.block_tells();
}

struct Parts {
  float sums[8][256];
  __device__ void put(Seat s, int part, Tile x) {
    float* out = sums[part] + 32 * s.row + s.column;
    out[0] = x.v0;
    out[1] = x.v1;
    out[4] = x.v4;
    out[5] = x.v5;
    out[64] = x.v2;
    out[65] = x.v3;
    out[68] = x.v6;
    out[69] = x.v7;
  }
  __device__ float at(int i) const {
    float sum = 0;
#pragma unroll
    for (int part = 0; part < 8; ++part) sum += sums[part][i];
    return sum;
  }
};

#include "../experts/qwen_gate.cuh"

// Gate and up share the same activation, produced by a preceding step.
// Keep these loads coherent with other blocks in this launch.
template <int Width>
__device__ __forceinline__ void gate_pair(const experts_skinny_t& a, Parts* parts, Seat seat, const half* x,
                                         int e, int col, int warp, int lane) {
  constexpr int up = Width * 128;
  const int start = 2 * e * up + col * 4096 + warp * 512 + lane;
  const auto* p = static_cast<const uint2*>(a.w13) + start;
  const auto* q = static_cast<const uint8_t*>(a.s13) + start;
  const auto* hidden = reinterpret_cast<const uint4*>(x + warp * 256);
  Tile ge{}, go{}, ue{}, uo{};
#pragma unroll 2
  for (int j = 0; j < 16; ++j) {
    const uint2 gate = __ldcs(p + j * 32), next = __ldcs(p + up + j * 32);
    const uint8_t sg = __ldcs(q + j * 32), su = __ldcs(q + up + j * 32);
    const uint4 left = __ldcg(hidden + 2 * j), right = __ldcg(hidden + 2 * j + 1);
    const half2 g = scale_pair(sg), u = scale_pair(su);
    pair_eight(ge, go, left, gate.x, g);
    pair_eight(ue, uo, left, next.x, u);
    pair_eight(ge, go, right, gate.y, g);
    pair_eight(ue, uo, right, next.y, u);
  }
  ge.add(go);
  ue.add(uo);
  parts[0].put(seat, warp, ge);
  parts[1].put(seat, warp, ue);
}

template <int Width>
__device__ __forceinline__ void gate_up(Here& here) {
  constexpr int panels = Width / 32;
  const auto& a = here.step().as<experts_skinny_t>();
  const auto& groups = *static_cast<const ShortGroups*>(a.routed);
  auto* parts = reinterpret_cast<Parts*>(here.room());
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const Seat seat(lane);
  here.wait();
  for (int panel = here.block(); panel < a.rows * 8 * panels; panel += here.step().blocks) {
    const int group = panel / panels, col = panel % panels;
    const int first = groups.offsets[group], count = groups.offsets[group + 1] - first;
    if (!count) break;
    const int e = groups.ids[group];
    const int slot = groups.perm[first + (seat.line < count ? seat.line : 0)];
    const float scale = f(a.g13)[e] * Undone;
    gate_pair<Width>(a, parts, seat, h(a.hidden) + slot / 8 * 2048, e, col, warp, lane);
    __syncthreads();
    if (warp < count) {
      const int dest = groups.perm[first + warp];
      const float x = parts[0].at(t) * scale;
      const float up = parts[1].at(t) * scale;
      h(a.middle)[dest * Width + col * 32 + lane] = __float2half_rn(honeypot::silu(x) * up);
    }
    __syncthreads();
  }
  here.block_tells();
}

// The temporary shared gate is in the second half of routed. Each
// thread moves its own pair before overwriting that word with a sum.
__device__ __forceinline__ void combine(Here& here) {
  const auto& a = here.step().as<Combine>();
  const int n = here.step().rows;
  const int at = here.block() * 256 + threadIdx.x;
  const int pair = at - 1024 * n;
  here.wait();
  if (pair >= 0 && pair < n * 256)
    static_cast<float*>(a.middle)[pair] = a.routed[at];
  const float* part = a.partial + (at / 2048) * (8 * 2048) + at % 2048;
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += part[i * 2048];
  a.routed[at] = sum;
  here.block_tells();
}

template <bool Gate>
__device__ __forceinline__ void shared(Here& here) {
  constexpr int pieces = Gate ? 16 : 8;
  constexpr int span = Gate ? 128 : 64;
  const auto& a = here.step().as<experts_shared_t>();
  const int block = here.block(), t = threadIdx.x, lane = t % 32;
  const Seat seat(lane);
  here.wait();
  if (Gate && block >= 64) {
    const int r = block - 64;
    if (t < 32) {
      const float gain = rows::sigmoid(rows::dot(h(a.hidden) + r * 2048, h(a.bypass), 2048));
      if (!t) here.room()[0] = gain;
    }
    __syncthreads();
    for (int i = t; i < 1024; i += 256) f(a.result)[r * 1024 + i] = here.room()[0];
  } else {
    // Two gate/up panels or four down panels, reduced as dense::few.
    const int team = t / (8 * pieces), piece = (t / 32 * 4 + seat.group) % pieces;
    const int first = (block * (32 / pieces) + team) * 8;
    const int c = first + seat.line;
    const int row = seat.line < a.rows ? seat.line : 0;
    const half* x = Gate ? h(a.hidden) + row * 2048 : h(a.middle) + row * 512;
    const half* w = Gate ? h(c % 2 ? a.up : a.gate) + c / 2 * 2048 : h(a.down) + c * 512;
    Tile tile{};
#pragma unroll 4
    for (int k = 0; k < span; k += 8) {
      const int i = piece * span + k;
      const uint4 left = *reinterpret_cast<const uint4*>(x + i);
      const uint4 right = *reinterpret_cast<const uint4*>(w + i);
      tile.add_row_column(make_uint2(left.x, left.y), make_uint2(right.x, right.y));
      tile.add_row_column(make_uint2(left.z, left.w), make_uint2(right.z, right.w));
    }
    float2* sums = reinterpret_cast<float2*>(here.room()) + team * pieces * 32;
    float2* p = sums + piece * 32 + seat.row * 4 + (seat.column & 7) / 2;
    p[0] = make_float2(tile.v0, tile.v1);
    p[8] = make_float2(tile.v2, tile.v3);
    p[2] = make_float2(tile.v4, tile.v5);
    p[10] = make_float2(tile.v6, tile.v7);
    __syncthreads();
    const int r = lane / 4;
    if (t % (8 * pieces) < 32 && r < a.rows) {
      float2 total{};
#pragma unroll
      for (int i = 0; i < pieces; ++i) {
        const float2 v = sums[32 * i + lane];
        total.x += v.x;
        total.y += v.y;
      }
      const int j = first + 2 * (lane % 4);
      if constexpr (Gate) {
        h(a.middle)[r * 512 + j / 2] = __float2half_rn(rows::silu(total.x) * total.y);
      } else {
        const int at = r * 2048 + j;
        auto* dest = static_cast<half2*>(a.result) + at / 2;
        const float gain = f(a.result)[at / 2];
        *dest = __floats2half2_rn(f(a.routed)[at] + gain * total.x, f(a.routed)[at + 1] + gain * total.y);
      }
    }
  }
  here.block_tells();
}

}  // namespace honeypot::qwen
