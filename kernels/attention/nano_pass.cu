// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Nano's attention in a long pass, by rows: a card has the whole numbers of the rows that it keeps, makes all their queries, and gives their keys and values to every card.
//
// The rows come before their norm, with the squares of their 128 numbers each (state/nano_between.cuh): every product's sums are multiplied by the row's gain.
//
// known    a row's gain, its mean and spread, and the weights of its four index queries
// project  5,248 columns in one product: 4,096 of the queries, 512 of key and value, 128 of the index key, 512 of the index queries. Their LayerNorms are done where the sums are: the one in
//          front of the index queries takes a mean from each row and multiplies column i by qw[i], so its weights went into the matrix before (`asks`), and what the mean and the bias add to a
//          column is known (`turns`). Keys and values go straight to the place where each card keeps them.
// joined   the cards meet: everybody's keys and values are there
// screen, choose   nano_pass_search.cuh
// attend           nano_pass_attend.cuh
#include "../include/attention_doors.h"
#include "../links/exchange.cuh"
#include "../multiply/nano_tiles.cuh"
#include "nano_pass_attend.cuh"

namespace honeypot::nano_pass {
constexpr int Width = 3072, Asks = Queries * Depth, Kept = 512, Keyed = 128, Sought = 512, Columns = Asks + Kept + Keyed + Sought;

struct Pass {
  attention_nano_pass_t d;
  links::Group g;
  uint4 shape;
};

__global__ __launch_bounds__(256) void known(Pass a) {
  const int r = blockIdx.x, t = threadIdx.x;
  const half* const x = h(a.d.input) + size_t(r) * Width;
  const half* const weights = h(a.d.index) + size_t(Keyed) * Width;
  const float* const parts = static_cast<const float*>(a.d.sizes) + size_t(r) * 32;
  const float size = rsqrtf(sum(t < Width / 128 ? parts[t] : 0.f) / Width + 1.e-5f);
  float value[Width / 256], all = 0, w[4]{};
#pragma unroll
  for (int i = 0; i < Width / 256; ++i) {
    value[i] = float(x[256 * i + t]) * size;
    all += value[i];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = fmaf(value[i], float(weights[k * Width + 256 * i + t]), w[k]);
  }
  const float mean = sum(all) / Width;
  float squares = 0;
#pragma unroll
  for (int i = 0; i < Width / 256; ++i) squares = fmaf(value[i] - mean, value[i] - mean, squares);
  const float gain = rsqrtf(sum(squares) / Width + 1.e-6f);
#pragma unroll
  for (int k = 0; k < 4; ++k) w[k] = float(__float2half_rn(sum(w[k])));  // halves, as the short passes have them
  if (t == 0) {
    float4* const to = reinterpret_cast<float4*>(static_cast<float*>(a.d.known) + size_t(r) * Numbers);
    to[0] = make_float4(mean, gain, size, 0);
    to[1] = make_float4(w[0], w[1], w[2], w[3]);
  }
}

struct Sides {
  static constexpr int columns = Columns;
  int rows;
  const half *input, *queries, *keys, *index, *asks;
  __device__ __forceinline__ const half* row(int r) const { return input + size_t(r) * Width; }
  __device__ __forceinline__ const half* column(int c) const {
    if (c < Asks) return queries + size_t(c) * Width;
    c -= Asks;
    if (c < Kept) return keys + size_t(c) * Width;
    c -= Kept;
    return c < Keyed ? index + size_t(c) * Width : asks + size_t(c - Keyed) * Width;
  }
};

__global__ __launch_bounds__(128, 2) void project(Pass a) {
  __shared__ uint4 room[tiles::Room];
  const auto& d = a.d;
  const int start = 128 * blockIdx.x, first = 128 * blockIdx.y;
  tiles::Sixteen sum{};
  nano_tiles::add_up(sum, Sides{d.own, h(d.input), h(d.queries), h(d.keys), h(d.index), h(d.asks)}, first, start, Width / 32, room);
  const nano_tiles::Hold hold(sum);
  // The mean, the spread and the gain of row r; nothing of a row that is not there.
  const auto of = [&](int r) { return r < d.own ? *reinterpret_cast<const float4*>(static_cast<const float*>(d.known) + size_t(r) * Numbers) : float4{}; };
  const auto numbers = [&](int i, int j, float size) {
    Eight v = hold.of(i, j);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= size;
    return v;
  };
  if (start < Asks) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = first + hold.row(i);
      if (r >= d.own) continue;
      const float size = of(r).z;
#pragma unroll
      for (int j = 0; j < 2; ++j) *reinterpret_cast<uint4*>(h(d.q) + size_t(r) * Asks + start + hold.column(j)) = close(numbers(i, j, size));
    }
    return;
  }
  if (start >= Asks + Kept + Keyed) {
    const int column = start - (Asks + Kept + Keyed);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = first + hold.row(i);
      if (r >= d.own) continue;
      const float4 of_row = of(r);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = column + hold.column(j);
        const float* const turns = static_cast<const float*>(d.turns) + c;
        const Eight of_mean = take(turns), of_bias = take(turns + Sought);
        Eight v = numbers(i, j, of_row.z);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = fmaf(of_row.y, fmaf(-of_row.x, of_mean[k], v[k]), of_bias[k]);
        *reinterpret_cast<uint4*>(h(d.iq) + size_t(r) * Sought + c) = close(v);
      }
    }
    return;
  }
  const int column = start - Asks;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = first + hold.row(i);
    const float size = of(r).z;
    Eight v[2] = {numbers(i, 0, size), numbers(i, 1, size)};
    if (column == Index) {
      float all = 0, squares = 0;
#pragma unroll
      for (int k = 0; k < 16; ++k) all += v[k / 8][k % 8];
      const float mean = nano_tiles::across(all) / Keyed;
#pragma unroll
      for (int k = 0; k < 16; ++k) squares = fmaf(v[k / 8][k % 8] - mean, v[k / 8][k % 8] - mean, squares);
      const float gain = rsqrtf(nano_tiles::across(squares) / Keyed + 1.e-6f);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const Eight weight = open(eight(h(d.kw) + hold.column(j))), bias = open(eight(h(d.kb) + hold.column(j)));
#pragma unroll
        for (int k = 0; k < 8; ++k) v[j][k] = fmaf((v[j][k] - mean) * gain, weight[k], bias[k]);
      }
    }
    if (r >= d.own) continue;
    const int place = ints(d.places)[d.first + r];
    if (place < 0) continue;
    const uint4 out[2] = {close(v[0]), close(v[1])};
    const auto give = [&](void* cache) {
      half* const to = h(cache) + size_t(place) * Entry + column;
      *reinterpret_cast<uint4*>(to + hold.column(0)) = out[0];
      *reinterpret_cast<uint4*>(to + hold.column(1)) = out[1];
    };
    give(d.cache0);
    if (d.cards == 1) continue;
    give(d.cache1);
    give(d.cache2);
    give(d.cache3);
  }
}

// Once, when the weights are on the card.
__global__ __launch_bounds__(256) void folded(attention_nano_pass_asks_t d) {
  __shared__ double part[2][256];
  const int c = blockIdx.x, t = threadIdx.x;
  double of_mean = 0, of_bias = 0;
#pragma unroll
  for (int i = t; i < Width; i += 256) {
    const float w = float(h(d.matrix)[size_t(c) * Width + i]);
    const half both = __float2half_rn(w * float(h(d.weight)[i]));
    h(d.asks)[size_t(c) * Width + i] = both;
    of_mean += double(float(both));
    of_bias += double(w) * double(float(h(d.bias)[i]));
  }
  part[0][t] = of_mean;
  part[1][t] = of_bias;
  __syncthreads();
  if (t > 1) return;
  double all = 0;
#pragma unroll 1
  for (int i = 0; i < 256; ++i) all += part[t][i];
  static_cast<float*>(d.turns)[t * Sought + c] = float(all);
}

__global__ void joined(Pass a) {
  if (threadIdx.x == 0) links::meet(a.g, a.shape, 0, 1);
}

static Kernels few(known, project, folded, joined, choose);
static Kernels searching(ScreenShared, screen);
static Kernels attending(int(sizeof(Shared)), attend);
}  // namespace honeypot::nano_pass

int32_t attention_nano_pass(const attention_nano_pass_t* d, void* queue) {
  using namespace honeypot::nano_pass;
  namespace links = honeypot::links;
  using honeypot::launch;
  constexpr char name[] = "attention_nano_pass";
  if (d->cards != 1 && d->cards != 4) return honeypot::refuse(name, "one card or four");
  if (d->first + d->own > d->rows) return honeypot::refuse(name, "the card's rows go beyond the pass");
  void* const caches[] = {d->cache0, d->cache1, d->cache2, d->cache3};
  for (int i = 0; i < 4; ++i)
    if ((i < d->cards) != (caches[i] != nullptr)) return honeypot::refuse(name, "a cache for every card, and no more");
  links::Group g{};
  uint4 shape{};
  if (d->cards > 1) {
    if (auto why = links::invalid(*d, 16)) return honeypot::refuse(name, why);
    g = links::group(*d);
    shape = links::described(g, {links::Job::Stage, d->rows, Width, Columns, 7});
  }
  const Pass a{*d, g, shape};
  if (int rc = launch(name, known, d->own, 256, a, queue)) return rc;
  if (int rc = launch(name, project, dim3(Columns / 128, (d->own + 127) / 128), 128, a, queue)) return rc;
  if (d->cards > 1)
    if (int rc = launch(name, joined, 1, 1, a, queue)) return rc;
  using honeypot::rows::h;
  using honeypot::rows::ints;
  auto* const cache = static_cast<const half*>(caches[d->cards > 1 ? d->rank : 0]);
  auto* const where_at = static_cast<const int*>(d->where_at);
  auto* const table = static_cast<const int*>(d->table);
  auto* const picked = static_cast<int*>(d->picked);
  const int segments = search_segments(d->own);
  const Search seek{d->own, d->first, d->pages, segments, where_at, table, static_cast<const half*>(d->iq), cache,
                    static_cast<const float*>(d->known), static_cast<half*>(d->sheet), picked};
  if (int rc = launch(name, screen, dim3(segments, (d->own + 31) / 32), 128, seek, queue)) return rc;
  if (int rc = launch(name, choose, d->own, 256, seek, queue)) return rc;
  const int blocks = attention_blocks(d->own);
  const Attention look{d->own, d->first, d->pages, blocks, where_at, table, picked, static_cast<const half*>(d->q), cache,
                       static_cast<int*>(d->lists), static_cast<half*>(d->output)};
  return launch(name, attend, blocks, 256, look, queue);
}

int32_t attention_nano_pass_asks(const attention_nano_pass_asks_t* d, void* queue) {
  using namespace honeypot::nano_pass;
  return honeypot::launch("attention_nano_pass_asks", folded, Sought, 256, *d, queue);
}
