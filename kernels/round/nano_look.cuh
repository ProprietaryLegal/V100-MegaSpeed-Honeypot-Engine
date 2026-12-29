// SPDX-License-Identifier: Apache-2.0
// Nano's layers that look back, in a walk. A row looks at all rows before it, or in a text of more than 2,048 at those that nano_seek.cuh has found.
//
// A block has sixty-four keys of one row's text and gives the scores of all its heads. Then a block has sixteen columns of the values of that text, and all scores of the row: so nothing but the
// scores goes from block to block. Both sums have parts of their own, by columns and by keys, whatever else is in the round.
#pragma once
#include "../attention/nano_rows.cuh"
#include "../common/tensor.cuh"
#include "nano_list.cuh"
#include "nano_seek.cuh"

namespace honeypot::nano {

static_assert(MostKeys == attention::K);

// attention::prepare_row(), with everything asked for at once.
__device__ __forceinline__ void keys_step(Here& here) {
  using namespace rows;
  const auto door = [&]() -> const attention_index_keys_t& { return here.step().as<Keys>().door; };
  constexpr int Many = D / 256;
  const int t = threadIdx.x, row = here.block();
  half x[Many], w[Many], b[Many];
#pragma unroll
  for (int i = 0; i < Many; ++i) w[i] = h(door().qw)[t + i * 256], b[i] = h(door().qb)[t + i * 256];
  const half kw = t < 128 ? h(door().kw)[t] : half{}, kb = t < 128 ? h(door().kb)[t] : half{};
  const int place = ints(door().places)[row];
  if (float* const scores = here.step().as<Keys>().scores) reinterpret_cast<uint4*>(tally(scores, row).scores)[t] = {};
  here.wait();
#pragma unroll
  for (int i = 0; i < Many; ++i) x[i] = h(door().input)[row * D + t + i * 256];
  const half key[2] = {h(door().kv)[row * 512 + t], h(door().kv)[row * 512 + t + 256]}, raw = t < 128 ? h(door().raw)[row * 132 + t] : half{};
  float s = 0;
#pragma unroll
  for (int i = 0; i < Many; ++i) s += float(x[i]);
  const float mean = sum(s) / D;
  s = 0;
#pragma unroll
  for (int i = 0; i < Many; ++i) {
    const float d = float(x[i]) - mean;
    s += d * d;
  }
  const float gain = rsqrtf(sum(s) / D + 1.e-6f);
#pragma unroll
  for (int i = 0; i < Many; ++i) h(door().normalized)[row * D + t + i * 256] = (float(x[i]) - mean) * gain * float(w[i]) + float(b[i]);
  const float middle = sum(t < 128 ? float(raw) : 0.f) / 128;
  const float off = float(raw) - middle, by = rsqrtf(sum(t < 128 ? off * off : 0.f) / 128 + 1.e-6f);
  if (place >= 0) {
    half* const cache = h(door().cache) + size_t(place) * Slot;
    cache[t] = key[0], cache[t + 256] = key[1];
    if (t < 128) cache[512 + t] = off * by * float(kw) + float(kb);
  }
  here.block_tells();
}

// Where a row's text lies. Its last rows are of this very round: they are there when the step before is through, all others now.
struct Text {
  int slot, count, old;
  bool found;  // `picked` says where in the cache they lie
  __device__ __forceinline__ Text(const attention_sparse_mqa_t& a, int row) {
    const int2 at = static_cast<const int2*>(a.where_at)[row];
    slot = at.x;
    count = slot < 0 ? 0 : min(MostKeys, at.y + 1);
    found = searched(at);
    old = max(count - Rows, 0);
  }
};

struct ScoreRoom {
  uint4 keys[KeyTile][HeadWidth / 8], query[8][HeadWidth / 8];  // turned by the row, so that no load meets a bank twice
  int at[KeyTile];                                              // where in the cache the keys lie
};
static_assert(sizeof(ScoreRoom) <= sizeof(walk::Hall::room));

__device__ __forceinline__ void score_step(Here& here) {
  constexpr int Parts = HeadWidth / 4 / 8;  // eights of a quarter of the columns
  const auto door = [&]() -> const attention_sparse_mqa_t& { return here.step().as<attention_sparse_mqa_t>(); };
  ScoreRoom& room = *reinterpret_cast<ScoreRoom*>(here.room());
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, tiles = min(MostKeys, door().pages * 16) / KeyTile;
  const Seat seat(lane);
  if (door().pages * 16 > MostKeys && any_searched(door().where_at, here.step().rows)) here.wait(), here.meet(), seek(here);
  uint4 key[8] = {};
  Text text(door(), here.block() % here.step().rows);
  // The keys of a tile from number `from` on, up to `upto`.
  const auto find = [&](int row, int tile) __attribute__((always_inline)) {
    const int i = tile * KeyTile + t;
    if (t < KeyTile && i < text.count) room.at[t] = text.found ? __ldcg(rows::ints(door().picked) + row * MostKeys + i) : rows::ints(door().table)[text.slot * door().pages + i / 16] * 16 + i % 16;
    __syncthreads();
  };
  const auto ask = [&](int tile, int from, int upto) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int at = tile * KeyTile + warp + 8 * i;
      if (at >= from && at < upto) key[i] = __ldcg(reinterpret_cast<const uint4*>(rows::h(door().cache) + size_t(room.at[warp + 8 * i]) * Slot) + lane);
    }
  };
  // A unit is a tile of a row's text.
  int row = here.block() % here.step().rows, tile = here.block() / here.step().rows;
  if (tile < tiles) find(row, tile), ask(tile, 0, text.old);
  here.wait();
  bool late = true;
#pragma unroll 1
  for (int unit = here.block(); unit < here.step().rows * tiles; unit += Team) {
    if (!late) row = unit % here.step().rows, tile = unit / here.step().rows, text = Text(door(), row), find(row, tile);
    if (tile * KeyTile < text.count) {
      ask(tile, late ? text.old : 0, text.count);
      const uint4 q = t < Heads * 32 ? __ldcg(reinterpret_cast<const uint4*>(rows::h(door().q) + row * Heads * HeadWidth) + t) : uint4{};
      room.query[warp][lane ^ (warp & 7)] = q;
#pragma unroll
      for (int i = 0; i < 8; ++i) room.keys[warp + 8 * i][lane ^ (warp & 7)] = key[i];
      __syncthreads();
      Tile sum;
      sum.clear();
#pragma unroll
      for (int i = 0; i < Parts; ++i) {
        const int at = (seat.group * Parts + i) ^ seat.line;
        const uint4 x = room.query[seat.line][at], y = room.keys[warp * 8 + seat.line][at];
        sum.add_row_column(make_uint2(x.x, x.y), make_uint2(y.x, y.y));
        sum.add_row_column(make_uint2(x.z, x.w), make_uint2(y.z, y.w));
      }
#pragma unroll
      for (int mask = 4; mask <= 8; mask *= 2) {
        const auto fold = [&](float& x) { x += __shfl_xor_sync(~0u, x, mask); };
        fold(sum.v0), fold(sum.v1), fold(sum.v2), fold(sum.v3), fold(sum.v4), fold(sum.v5), fold(sum.v6), fold(sum.v7);
      }
      // Each of the four groups has all sixty-four sums now, and writes a quarter.
      const int g = seat.group, head = seat.row + (g >> 1) * 2;
      const float x = g == 0 ? sum.v0 : g == 1 ? sum.v4 : g == 2 ? sum.v2 : sum.v6, y = g == 0 ? sum.v1 : g == 1 ? sum.v5 : g == 2 ? sum.v3 : sum.v7;
      if (head < Heads) *reinterpret_cast<float2*>(rows::f(door().scores) + (row * Heads + head) * MostKeys + tile * KeyTile + warp * 8 + (lane & 2) + (g & 1) * 4) = {x / 16.f, y / 16.f};
      __syncthreads();
    }
    late = false;
  }
  here.block_tells();
}

constexpr int Chunk = 512, Chunks = MostKeys / Chunk;  // keys that a block multiplies at a time
struct ValueRoom {
  union {
    half2 weights[8][Chunk / 4][2];  // of each head the upper halves of the weights, then the lower ones
    float parts[BlockWarps][Heads][16];
  };
  uint2 values[Chunk][Slices * 16 / 64];
  union {
    int pages[MostKeys / 16];  // of the text
    int4 at[MostKeys / 4];     // or of each of its keys, where in the cache it lies
  };
  float best[Heads][BlockWarps], total[Heads][BlockWarps];
};
static_assert(sizeof(ValueRoom) <= sizeof(walk::Hall::room));

__device__ __forceinline__ void value_step(Here& here) {
  const auto door = [&]() -> const attention_sparse_mqa_t& { return here.step().as<attention_sparse_mqa_t>(); };
  ValueRoom& room = *reinterpret_cast<ValueRoom*>(here.room());
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  int row = here.block() % here.step().rows, slice = here.block() / here.step().rows;  // of a row's values sixteen columns
  uint4 value[4] = {};
  Text text(door(), row);
  const auto find = [&]() __attribute__((always_inline)) {
    if (text.found) {
#pragma unroll
      for (int k = 0; k < 2; ++k) room.at[t + k * 256] = __ldcg(reinterpret_cast<const int4*>(rows::ints(door().picked) + row * MostKeys) + t + k * 256);
    } else if (t * 16 < text.count) room.pages[t] = rows::ints(door().table)[text.slot * door().pages + t];
    __syncthreads();
  };
  // Sixteen columns of 512 values: a thread has eight of four rows.
  const auto ask = [&](int chunk, int from, int upto) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int at = chunk * Chunk + t / 2 + 128 * i;
      if (at < from || at >= upto) continue;
      const int lies = text.found ? reinterpret_cast<const int*>(room.at)[at] : room.pages[at / 16] * 16 + at % 16;
      value[i] = __ldcg(reinterpret_cast<const uint4*>(rows::h(door().cache) + size_t(lies) * Slot + HeadWidth + slice * 16) + (t & 1));
    }
  };
  if (slice < Slices) find(), ask(0, 0, text.old);
  here.wait();
  bool late = true;
#pragma unroll 1
  for (int unit = here.block(); unit < here.step().rows * Slices; unit += Team) {
    if (!late) row = unit % here.step().rows, slice = unit / here.step().rows, text = Text(door(), row), find();
    ask(0, late ? text.old : 0, text.count);
    late = false;
    half* const output = rows::h(door().output) + row * Heads * HeadWidth;
    if (!text.count) {
      if (t < Heads * 16) output[t / 16 * HeadWidth + slice * 16 + t % 16] = 0.f;
      continue;
    }
    // A thread has the scores of two heads for four keys of each chunk.
    const int four = t % 128;
    const auto exists = [&](int chunk, int i) { return chunk * Chunk + four * 4 + i < text.count; };
    float4 score[Chunks][2];
#pragma unroll
    for (int c = 0; c < Chunks; ++c)
#pragma unroll
      for (int k = 0; k < 2; ++k)
        score[c][k] = exists(c, 0) ? __ldcg(reinterpret_cast<const float4*>(rows::f(door().scores) + (row * Heads + t / 128 + 2 * k) * MostKeys + c * Chunk) + four) : float4{};
    float top[2] = {-CUDART_INF_F, -CUDART_INF_F}, total[2] = {};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
      for (int c = 0; c < Chunks; ++c) {
        const float4 s = score[c][k];
        if (exists(c, 0)) top[k] = fmaxf(top[k], s.x);
        if (exists(c, 1)) top[k] = fmaxf(top[k], s.y);
        if (exists(c, 2)) top[k] = fmaxf(top[k], s.z);
        if (exists(c, 3)) top[k] = fmaxf(top[k], s.w);
      }
      top[k] = warp_max(top[k]);
      if (lane == 0) room.best[t / 128 + 2 * k][warp % 4] = top[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) top[k] = warp_max(lane < 4 ? room.best[t / 128 + 2 * k][lane] : -CUDART_INF_F);
    Tile sum[2];
    sum[0].clear(), sum[1].clear();
#pragma unroll 1
    for (int c = 0; c * Chunk < text.count; ++c) {
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float4 s = c == 0 ? score[0][k] : c == 1 ? score[1][k] : c == 2 ? score[2][k] : score[3][k];
        const auto weight = [&](float score, int i) { return exists(c, i) ? expf(score - top[k]) : 0.f; };
        const float4 w = {weight(s.x, 0), weight(s.y, 1), weight(s.z, 2), weight(s.w, 3)};
        total[k] += (w.x + w.y) + (w.z + w.w);
        // In two halves, or the weights would be known to eleven bits only.
        const int head = t / 128 + 2 * k;
        const half2 upper[2] = {__floats2half2_rn(w.x, w.y), __floats2half2_rn(w.z, w.w)};
        const auto lower = [](float a, float b, half2 up) { return __floats2half2_rn(a - __low2float(up), b - __high2float(up)); };
        *reinterpret_cast<uint2*>(room.weights[head][four]) = {as_bits(upper[0]), as_bits(upper[1])};
        *reinterpret_cast<uint2*>(room.weights[Heads + head][four]) = {as_bits(lower(w.x, w.y, upper[0])), as_bits(lower(w.z, w.w, upper[1]))};
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) *reinterpret_cast<uint4*>(room.values[t / 2 + 128 * i] + (t & 1) * 2) = value[i];
      ask(c + 1, 0, text.count);
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int fours = warp * 16 + i * 4 + seat.group;
        const uint2 w = *reinterpret_cast<const uint2*>(room.weights[seat.line][fours]);
        const uint2* const v = room.values[fours * 4 + (seat.line & 3)] + (seat.line >> 2);
        sum[0].add_row_row(w, v[0]);
        sum[1].add_row_row(w, v[2]);
      }
    }
    // Upper and lower halves, the four groups by pairs, then the warps in their order.
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int mask = k == 0 ? 16 : 2 << k;
        const auto fold = [&](float& x) { x += __shfl_xor_sync(~0u, x, mask); };
        fold(sum[p].v0), fold(sum[p].v1), fold(sum[p].v2), fold(sum[p].v3), fold(sum[p].v4), fold(sum[p].v5), fold(sum[p].v6), fold(sum[p].v7);
      }
    __syncthreads();
    if (lane < 4)
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        float(&up)[16] = room.parts[warp][lane & 1];
        float(&down)[16] = room.parts[warp][(lane & 1) + 2];
        const int d = p * 8 + (lane & 2);
        up[d] = sum[p].v0, up[d + 1] = sum[p].v1, up[d + 4] = sum[p].v4, up[d + 5] = sum[p].v5;
        down[d] = sum[p].v2, down[d + 1] = sum[p].v3, down[d + 4] = sum[p].v6, down[d + 5] = sum[p].v7;
      }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const float all = warp_sum(total[k]);
      if (lane == 0) room.total[t / 128 + 2 * k][warp % 4] = all;
    }
    __syncthreads();
    if (t < Heads * 16) {
      const int head = t / 16, d = t % 16;
      float n = 0, all = 0;
#pragma unroll
      for (int w = 0; w < BlockWarps; ++w) n += room.parts[w][head][d];
#pragma unroll
      for (int w = 0; w < 4; ++w) all += room.total[head][w];
      output[head * HeadWidth + slice * 16 + d] = n / all;
    }
    __syncthreads();
  }
  here.block_tells();
}
}  // namespace honeypot::nano
