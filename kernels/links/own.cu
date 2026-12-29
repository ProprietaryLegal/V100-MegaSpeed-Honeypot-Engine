// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// RMS arithmetic via norm/eights.cuh from 1CatRT 651a55f5cd csrc/sm70/kernels/norm_quant/rmsnorm.cu.
// After deal, one block of the owner takes one row through both norms.
// The residual stays local. The next projection reads identical rows.
#include "rows.cuh"
#include "../norm/eights.cuh"
#include "../common/nvfp4.cuh"

namespace honeypot::links {
namespace {

constexpr int Eights = Hidden / 8;
static_assert(Threads == 256 && Eights == Threads * 3 + 64);

struct Others {
  uint4 *a, *b, *c;

  __device__ __forceinline__ void put(int i, uint4 value) const {
    a[i] = value;
    if (b) {
      b[i] = value;
      c[i] = value;
    }
  }
};

template<class Door>
Others others(const Door& d) {
  // Every sender first writes its paired rank, then the other pair.
  // Keep successive stores from all four devices off a single receiver.
  auto* a = static_cast<uint4*>(d.peer0);
  auto* b = static_cast<uint4*>(d.peer1);
  auto* c = static_cast<uint4*>(d.peer2);
  if (d.cards == 2 || d.rank == 0) return {a, b, c};
  if (d.rank == 1) return {a, c, b};
  if (d.rank == 2) return {c, a, b};
  return {c, b, a};
}

template<class Door>
bool mapped(const Door& d) {
  return d.peer0 && bool(d.peer1) == (d.cards == 4) && bool(d.peer2) == (d.cards == 4);
}

struct Owned {
  Group g;
  uint4 shape;
  Others peers;
  const uint4 *post, *next;
  uint4 *hidden, *past;
  int rows;
  float factor, post_eps, next_eps;
  bool gemma, ahead;
};

template<int Cards>
__device__ __forceinline__ uint4 combine(const float4* const (&sources)[Cards], float factor, int at) {
  float4 low{}, high{};
#pragma unroll
  for (int r = 0; r < Cards; ++r) {
    const auto* sums = sources[r] + at * 2;
    const float4 a = sums[0], b = sums[1];
    low.x += a.x; low.y += a.y; low.z += a.z; low.w += a.w;
    high.x += b.x; high.y += b.y; high.z += b.z; high.w += b.w;
  }
  auto pair = [&](float a, float b) { return as_bits(__floats2half2_rn(a * factor, b * factor)); };
  return make_uint4(pair(low.x, low.y), pair(high.x, high.y), pair(low.z, low.w), pair(high.z, high.w));
}

template<int Cards, bool Early>
__global__ __launch_bounds__(Threads, 2) void own(Owned d) {
  const int packed = blockIdx.x;
  // Norm weights are local and read-only. Get them on the way while block zero publishes.
  uint4 post[4], next[4];
  if constexpr (Early) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = j * Threads + threadIdx.x;
      if (col < Eights) {
        post[j] = __ldg(d.post + col);
        next[j] = __ldg(d.next + col);
      }
    }
  }
  // Even an empty rank publishes. Each block reads the epoch it met
  // on, since the last arriving block advances the local generation.
  __shared__ Epoch ready;
  if (threadIdx.x == 0) ready = meet(d.g, d.shape, packed, gridDim.x);
  __syncthreads();
  const int row = (packed / RowTile * Cards + d.g.rank) * RowTile + packed % RowTile;
  if (row >= d.rows || !ready) return;
  const int bank = (ready & 1) * (Cards - 1);
  const auto* base = reinterpret_cast<const char*>(d.g.here()) + 256;
  // The next publication carries only a stamp. It joins all readers
  // before any subsequent door can reuse the local or incoming slots.
  const float4* sources[Cards];
#pragma unroll
  for (int r = 0; r < Cards; ++r) {
    const int slot = r == d.g.rank ? Cards - 1 - bank : bank + r - (r > d.g.rank);
    sources[r] = reinterpret_cast<const float4*>(base + size_t(slot) * d.g.stride);
  }
  __shared__ float scratch[2][Threads / 32];
  uint4 sums[4], past[4];
  float sq = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = j * Threads + threadIdx.x;
    if (col < Eights) {
      // A line contains two eights for the even row, two for the odd.
      const int at = (packed & ~1) * Eights + (col & ~1) * 2 + (packed & 1) * 2 + (col & 1);
      sums[j] = combine<Cards>(sources, d.factor, at);
      past[j] = d.past[row * Eights + col];
      sq += squares(sums[j]);
    }
  }
  const float after = to_unit(block_sum(sq, scratch[0]), Hidden, d.post_eps);
  sq = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = j * Threads + threadIdx.x;
    if (col < Eights) {
      past[j] = plus(times<true>(sums[j], Early ? post[j] : __ldg(d.post + col), after), past[j]);
      d.past[row * Eights + col] = past[j];
      sq += squares(past[j]);
    }
  }
  const float before = to_unit(block_sum(sq, scratch[1]), Hidden, d.next_eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = j * Threads + threadIdx.x;
    if (col < Eights) {
      const uint4 w = Early ? next[j] : __ldg(d.next + col);
      const auto v = d.gemma ? times<true>(past[j], w, before) : times<false>(past[j], w, before);
      const int at = row * Eights + col;
      d.hidden[at] = v;
      if (!d.ahead || (Cards == 2 && col < Sent)) d.peers.put(at, v);
    }
  }
}

struct Share {
  Group g;
  Others peers;
  const uint4* local;
  int first, rows;
};

__global__ void spread(Share d) {
  const int row = blockIdx.x;
  if ((row + d.first) / RowTile % d.g.cards != d.g.rank || d.g.here()->fault) return;
  for (int col = threadIdx.x; col < Eights; col += Threads) {
    const int at = row * Eights + col;
    d.peers.put(at, d.local[at]);
  }
}

const Kernels kernels(own<2, false>, own<4, false>, own<2, true>, own<4, true>, spread);

// Distinguish these publications from an ordinary sum and each other.
// A publication after the row stores also orders the next use of hidden.
int barrier(Group g, int rows, int phase, int detail, void* q) {
  return publish(g, {Job::Sum, rows, Hidden, phase, detail}, q);
}

} // namespace
} // namespace honeypot::links

using namespace honeypot;
using namespace honeypot::links;

int32_t links_own(const links_own_t* d, void* q) {
  constexpr char Door[] = "links_own";
  if (const char* why = invalid_rows(*d)) return refuse(Door, why);
  if (!mapped(*d)) return refuse(Door, "missing or extra peer rows");
  const Group g = group(*d);
  const bool ahead = d->columns != 0, split = d->kv_columns != 0;
  if (ahead && (d->rows != 4096 || d->columns != (split ? 4096 : 19968) / g.cards ||
                (split && d->kv_columns != 128) || !d->codes || !d->scales || !d->q))
    return refuse(Door, "wrong full-pass projection");
  if (bool(d->gate) != split || bool(d->k) != split || bool(d->v) != split ||
      (!ahead && (d->codes || d->scales || d->q || split)))
    return refuse(Door, "missing or extra following matrix or rows");
  const uint4 shape = described(g, {Job::Sum, d->rows, Hidden, 1, 2 * d->columns + d->next_gemma});
  const Owned a{g, shape, others(*d), static_cast<const uint4*>(d->post),
                static_cast<const uint4*>(d->next), static_cast<uint4*>(d->hidden), static_cast<uint4*>(d->past),
                d->rows, d->factor * Undone, d->post_eps, d->next_eps, bool(d->next_gemma), ahead};
  const int wave = RowTile * g.cards;
  const int blocks = ((d->rows + wave - 1) / wave) * RowTile;
  const bool early = !ahead && d->rows >= 1024;
  const auto run = early ? (g.cards == 4 ? own<4, true> : own<2, true>)
                         : (g.cards == 4 ? own<4, false> : own<2, false>);
  if (int e = launch(Door, run, blocks, Threads, a, q)) return e;
  if (ahead) return honeypot::links::ahead(*d, q);
  return barrier(g, d->rows, 2, d->next_gemma, q);
}

int32_t links_spread(const links_spread_t* d, void* q) {
  constexpr char Door[] = "links_spread";
  if (const char* why = invalid(*d, 0, 8192)) return refuse(Door, why);
  if (!mapped(*d) || d->first < 0 || d->first > 8192 - d->rows) return refuse(Door, "bad row range or peers");
  const Group g = group(*d);
  const Share a{g, others(*d), static_cast<const uint4*>(d->local), d->first, d->rows};
  if (int e = barrier(g, d->rows, 3, d->first, q)) return e;
  if (int e = launch(Door, spread, d->rows, Threads, a, q)) return e;
  return barrier(g, d->rows, 4, d->first, q);
}
