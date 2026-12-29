// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mix.cuh"
#include "../include/state_doors.h"

namespace honeypot::mix {
using rows::f;
using rows::h;
using rows::silu;
using rows::sigmoid;

constexpr int stride = 8192 + 256;
constexpr int streams = 4, channels = 2048, rank = 256;
constexpr int columns = rank + 8;

// While reading down, the first half of a scratch row holds 8192
// halves and the second holds the partial sums from the four streams.
// Reading up reuses all 8192 floats for masks. The last 256 floats
// hold 256 halves for the rank and the four FP32 norms.
__device__ __forceinline__ float* row(state_mix_t a, int r) { return f(a.scratch) + r * stride; }

struct Read : state_mix_t {
  const void* result;
  void* updated;
};

template <class Add, class Sum>
__device__ __forceinline__ void from_stream(Read a, int stream, int r, Add add, Sum sum) {
  const float* x = f(a.wide) + (r * streams + stream) * channels;
  float v = 0;
#pragma unroll
  for (int i = threadIdx.x; i < channels; i += 256) {
    float value = x[i];
    if (a.result) {
      value = add(value, i);
      f(a.updated)[(r * streams + stream) * channels + i] = value;
    }
    v += value * value;
  }
  const float inv = rsqrtf(sum(v) / channels + 1e-6f);
  float* p = row(a, r);
  if (!threadIdx.x) p[8192 + rank / 2 + stream] = inv;
#pragma unroll
  for (int i = threadIdx.x; i < channels; i += 256) {
    const int j = stream * channels + i;
    h(p)[j] = __float2half_rn(x[i] * inv * (1.f + float(h(a.norm)[j])));
  }
}

__device__ __forceinline__ void finish(state_mix_t a, int r) {
  const int c = threadIdx.x;
  float* p = row(a, r);
  const auto read = [&](int i) {
    const float* y = p + 4096 + i;
    return .25f * (y[0] + y[columns] + y[2 * columns] + y[3 * columns]);
  };
  h(p + 8192)[c] = __float2half_rn(silu(read(c)));
  if (c < streams) f(a.gains)[streams * r + c] = a.block ? 2 * sigmoid(read(c + rank)) : 0;
}

struct UpPanel : state_mix_t {
  static constexpr int width = rank, columns = 8192;
  __device__ uint4 left(int r, int k) const { return *reinterpret_cast<const uint4*>(h(row(*this, r) + 8192) + k); }
  __device__ uint4 right(int c, int k) const { return *reinterpret_cast<const uint4*>(h(up) + c * width + k); }
  __device__ void store(int r, int c, float x, float y) const {
    float* p = row(*this, r) + c;
    p[0] = sigmoid(x);
    p[1] = sigmoid(y);
  }
  __device__ float normalized(int r, int stream, int i) const {
    const int j = stream * channels + i;
    return f(wide)[r * 8192 + j] * row(*this, r)[8192 + rank / 2 + stream] * (1.f + float(h(norm)[j]));
  }
};

// One of 33 panels per stream. The 132 blocks request weights while
// the remaining 28 blocks normalize. Give every warp a contiguous load
// and every group a bank of its own when the tensor cores read it back.
struct MixerRoom {
  union {
    float norms[8];
    uint4 weights[8][32][8];
    honeypot::mix::Masks masks[2];
  };
  float2 pieces[8][8][4];

  __device__ uint4& vector(int piece, int k, int col) {
    return weights[piece][k][col ^ (k & 7) ^ ((piece & 1) * 4)];
  }
};
static_assert(sizeof(MixerRoom) <= 9472 * sizeof(float));

__device__ __forceinline__ void load_panel(Read a, MixerRoom& room, int panel, int stream, int warp, int lane) {
  const int col = 8 * panel + warp;
  const half* w = nullptr;
  if (col < rank) w = h(a.down) + 8192 * col;
  else if (a.block && col < rank + streams) w = h(a.block) + 8192 * (col - rank);
  uint4 stripe[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int at = stream * channels + p * 256 + lane * 8;
    stripe[p] = w ? __ldcs(reinterpret_cast<const uint4*>(w + at)) : uint4{};
  }
#pragma unroll
  for (int p = 0; p < 8; ++p) room.vector(p, lane, warp) = stripe[p];
}

__device__ __forceinline__ void read_panel(Read a, MixerRoom& room, int panel, int stream, int warp, int lane) {
  if (warp < 2) {
    const honeypot::Seat seat(lane);
    const int piece = 4 * warp + seat.group;
    const int r = seat.line < a.rows ? seat.line : 0;
    const half* first = h(row(a, r)) + stream * channels + 256 * piece;
    honeypot::Tile s{};
#pragma unroll 8
    for (int k = 0; k < 32; ++k) {
      const uint4 x = *reinterpret_cast<const uint4*>(first + 8 * k);
      const uint4 y = room.vector(piece, k, seat.line);
      s.add_row_column(make_uint2(x.x, x.y), make_uint2(y.x, y.y));
      s.add_row_column(make_uint2(x.z, x.w), make_uint2(y.z, y.w));
    }
    const int c = (seat.column & 7) / 2;
    auto& p = room.pieces[piece];
    p[seat.row][c] = make_float2(s.v0, s.v1);
    p[seat.row + 2][c] = make_float2(s.v2, s.v3);
    p[seat.row][c + 2] = make_float2(s.v4, s.v5);
    p[seat.row + 2][c + 2] = make_float2(s.v6, s.v7);
  }
  __syncthreads();
  if (!warp && lane / 4 < a.rows) {
    float2 total{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 v = room.pieces[i][lane / 4][lane % 4];
      total.x += v.x;
      total.y += v.y;
    }
    float* p = row(a, lane / 4) + 4096 + stream * columns + 8 * panel + 2 * (lane % 4);
    p[0] = total.x;
    p[1] = total.y;
  }
}

// All 160 blocks take part. The counters advance by 160 for the first
// stage, by rows for finish, then by 128 for up. Only the 28 normalizing
// blocks may report before the readers see the normalized streams.
struct WalkUp : UpPanel {
  uint4 weights[8];
  __device__ __forceinline__ uint4 right(int, int k) const { return weights[(k % 64) / 8]; }
  __device__ void write(int r, int i, float value) const {
    h(hidden)[channels * r + i] = __float2half_rn(.25f * value);
  }
};

template <bool Add, class Here>
__device__ __forceinline__ void step(Here& here) {
  Read a;
  if constexpr (Add) {
    const auto& d = here.step().template as<state_add_mix_t>();
    a = Read{{d.rows, d.wide, d.norm, d.down, d.up, d.block, d.hidden, d.gains, d.scratch}, d.result, d.wide};
  } else {
    a = Read{here.step().template as<state_mix_t>(), nullptr, nullptr};
  }
  a.scratch = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(a.scratch) + 15) & ~uintptr_t{15});
  auto& room = *reinterpret_cast<MixerRoom*>(here.room());
  const int block = here.block(), warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int panel = block / streams, stream = block % streams;
  constexpr int readers = (columns / 8) * streams;
  if (block < readers) load_panel(a, room, panel, stream, warp, lane);
  here.wait();
  if (block >= readers) {
    for (int i = block - readers; i < streams * a.rows; i += 160 - readers) {
      const auto inject = [&](float value, int col) {
        return value + f(a.gains)[i] * float(h(a.result)[(i / streams) * channels + col]);
      };
      const auto sum = [&](float x) {
        x = honeypot::warp_sum(x);
        if (!lane) room.norms[warp] = x;
        __syncthreads();
        const float total = honeypot::warp_sum(lane < 8 ? room.norms[lane] : 0.f);
        __syncthreads();
        return total;
      };
      from_stream(a, i % streams, i / streams, inject, sum);
    }
  } else {
    here.wait_for_own(160 - readers);
    read_panel(a, room, panel, stream, warp, lane);
  }
  here.block_tells();
  // Ask for the second matrix before the rank reduction. Only the
  // activation depends on that reduction.
  WalkUp second{UpPanel{a}, {}};
  const int pair = 2 * block + warp / 4;
  if (block < 128) {
    // Read whole columns in order. Each warp owns a slice of the
    // down weights' former space and transposes eight columns there.
    const auto* weights = reinterpret_cast<const uint4*>(h(a.up)) +
                          (rank / 8) * ((warp % streams) * channels + pair * 8);
    uint4 raw[8];
#pragma unroll
    for (int col = 0; col < 8; ++col) raw[col] = __ldcs(weights + col * (rank / 8) + lane);
#pragma unroll
    for (int col = 0; col < 8; ++col) room.vector(warp, lane, col) = raw[col];
    __syncwarp();
    const Seat seat(lane);
#pragma unroll
    for (int i = 0; i < 8; ++i) second.weights[i] = room.vector(warp, 8 * seat.group + i, seat.line);
  }
  if (block < a.rows) {
    here.wait_for_own(160);
    finish(a, block);
    here.block_tells();
  }
  if (block < 128) {
    here.wait_for_own(160 + a.rows);
    up(second, pair, warp % 4, lane, room.masks[warp / 4]);
    here.block_tells();
  }
}

}  // namespace honeypot::mix
