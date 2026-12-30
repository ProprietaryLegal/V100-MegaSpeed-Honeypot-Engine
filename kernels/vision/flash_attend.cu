// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1's tower for still pictures: every patch looks at every patch of its picture, 16 heads of 64. A block has one head of up to 128 patches that ask, a warp 32 of them. The patches
// that are looked at come 32 at a time, always from the first one on, so that no number hangs on who asks beside it.
#include "../attention/tiles.cuh"
#include "../common/door.hpp"
#include "../include/vision_doors.h"
#include "../multiply/half_tiles.cuh"

#include <cfloat>

namespace honeypot {
namespace {

constexpr int Asking = 128;
constexpr int Seen = 32;
constexpr int Heads = 16;
constexpr int Vectors = 8;  // of eight halves: a head's 64 numbers

struct Room {
  uint4 query[Asking][Vectors];
  uint4 key[2][Seen][Vectors], value[2][Seen][Vectors];
  uint4 share[Asking][Seen / 8];

  // Eight threads beside each other read four rows of queries, or eight of keys: each of them another place in the banks.
  __device__ static __forceinline__ int asks(int row, int k) { return k ^ (row & 3); }
  __device__ static __forceinline__ int is_seen(int row, int k) { return k ^ (row & 3) ^ ((row >> 1) & 4); }
};

// What is known of a warp's asking patches so far: the largest score, and the sum of all shares measured against it.
struct Mass {
  float peak, sum;

  // Four scores of a row in this thread. Their shares go to shared memory; what was added before is worth `return` times as much against the new peak.
  __device__ __forceinline__ float take(float a, float b, float c, float d, half2& first, half2& second) {
    const float now = fmaxf(peak, row_max(fmaxf(fmaxf(a, b), fmaxf(c, d))));
    const float less = exp2_fast(peak - now);
    a = exp2_fast(a - now);
    b = exp2_fast(b - now);
    c = exp2_fast(c - now);
    d = exp2_fast(d - now);
    peak = now;
    sum = fmaf(sum, less, row_sum((a + b) + (c + d)));
    first = __floats2half2_rn(a, b);
    second = __floats2half2_rn(c, d);
    return less;
  }
};

__global__ void __launch_bounds__(Asking, 2) attend(vision_flash_attend_t a) {
  __shared__ Room room;
  // The root of 64, and scores as powers of two.
  constexpr float Scale = 1.4426950408889634f / 8.f;
  const int t = threadIdx.x, warp = t / 32, top = blockIdx.x * Asking, head = blockIdx.y;
  const Seat seat(t % 32);
  const uint4* asking = static_cast<const uint4*>(a.q) + head * Vectors;
  const uint4* seen = static_cast<const uint4*>(a.kv) + head * Vectors;
#pragma unroll
  for (int i = 0; i < Asking * Vectors / Asking; ++i) {
    const int n = i * Asking + t, row = n / Vectors, k = n % Vectors;
    room.query[row][Room::asks(row, k)] = top + row < a.rows ? asking[(top + row) * (Heads * Vectors) + k] : uint4{};
  }

  uint4 keys[Seen * Vectors / Asking], values[Seen * Vectors / Asking];
  const auto fetch = [&](int from) {
#pragma unroll
    for (int i = 0; i < Seen * Vectors / Asking; ++i) {
      const int n = i * Asking + t, row = n / Vectors, k = n % Vectors, at = (from + row) * (2 * Heads * Vectors) + k;
      const bool there = from + row < a.all;
      keys[i] = there ? seen[at] : uint4{};
      values[i] = there ? seen[at + Heads * Vectors] : uint4{};
    }
  };
  const auto put = [&](int side) {
#pragma unroll
    for (int i = 0; i < Seen * Vectors / Asking; ++i) {
      const int n = i * Asking + t, row = n / Vectors, k = n % Vectors;
      room.key[side][row][Room::is_seen(row, k)] = keys[i];
      room.value[side][row][k] = values[i];
    }
  };
  fetch(0);
  put(0);
  Tile out[4][2]{};
  Mass mass[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) mass[i][0] = mass[i][1] = {-FLT_MAX, 0.f};
  __syncthreads();

#pragma unroll 1
  for (int from = 0, side = 0; from < a.all; from += Seen, side ^= 1) {
    const bool more = from + Seen < a.all;
    if (more) fetch(from + Seen);
    Tile score[4]{};
#pragma unroll
    for (int k = 0; k < Vectors; ++k) {
      const int row = seat.group * 8 + seat.line;
      const uint4 b = room.key[side][row][Room::is_seen(row, k)];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = warp * 32 + i * 8 + seat.line;
        const uint4 q = room.query[r][Room::asks(r, k)];
        score[i].add_row_column(make_uint2(q.x, q.y), make_uint2(b.x, b.y));
        score[i].add_row_column(make_uint2(q.z, q.w), make_uint2(b.z, b.w));
      }
    }
    // Rows of 32 shares lie as 16 pairs, turned like the places they are read from below.
    const auto share = [&](int row, int column) -> half2& {
      const int k = dense::Stage::slot(row, column / 8);
      return *(reinterpret_cast<half2*>(&room.share[row][k]) + column % 8 / 2);
    };
    const int left = a.all - from;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      Tile& s = score[i];
      const int row = warp * 32 + i * 8 + seat.row;
      const auto scaled = [&](float x, int column) { return column < left ? x * Scale : -FLT_MAX; };
      const float upper = mass[i][0].take(scaled(s.v0, seat.column), scaled(s.v1, seat.column + 1), scaled(s.v4, seat.column + 4), scaled(s.v5, seat.column + 5),
                                          share(row, seat.column), share(row, seat.column + 4));
      const float lower = mass[i][1].take(scaled(s.v2, seat.column), scaled(s.v3, seat.column + 1), scaled(s.v6, seat.column + 4), scaled(s.v7, seat.column + 5),
                                          share(row + 2, seat.column), share(row + 2, seat.column + 4));
      out[i][0].scale(upper, lower);
      out[i][1].scale(upper, lower);
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < Seen / 8; ++k) {
      // Four patches' numbers of two times 32 columns, for each half of the eight shares.
      const int quad = seat.group * 2 + (seat.line >> 2), row = k * 8 + (seat.line & 3);
      const uint2* v0 = reinterpret_cast<const uint2*>(room.value[side][row]);
      const uint2* v1 = reinterpret_cast<const uint2*>(room.value[side][row + 4]);
      const uint2 a0 = v0[quad], a1 = v0[quad + 8], b0 = v1[quad], b1 = v1[quad + 8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = warp * 32 + i * 8 + seat.line;
        const uint4 p = room.share[r][dense::Stage::slot(r, k)];
        out[i][0].add_row_row(make_uint2(p.x, p.y), a0);
        out[i][1].add_row_row(make_uint2(p.x, p.y), a1);
        out[i][0].add_row_row(make_uint2(p.z, p.w), b0);
        out[i][1].add_row_row(make_uint2(p.z, p.w), b1);
      }
    }
    if (more) put(side ^ 1);
    __syncthreads();
  }

  half* to = static_cast<half*>(a.output) + head * 64;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = top + warp * 32 + i * 8 + seat.row;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const Tile& z = out[i][j];
      const auto store = [&](int r, int column, float x, float y, float sum) {
        if (r < a.rows) *reinterpret_cast<half2*>(to + r * 1024 + j * 32 + column) = __floats2half2_rn(x / sum, y / sum);
      };
      store(row, seat.column, z.v0, z.v1, mass[i][0].sum);
      store(row, seat.column + 4, z.v4, z.v5, mass[i][0].sum);
      store(row + 2, seat.column, z.v2, z.v3, mass[i][1].sum);
      store(row + 2, seat.column + 4, z.v6, z.v7, mass[i][1].sum);
    }
  }
}

const Kernels kernels(attend);

}  // namespace
}  // namespace honeypot

int32_t vision_flash_attend(const vision_flash_attend_t* d, void* queue) {
  using namespace honeypot;
  if (d->rows > d->all) return refuse("vision_flash_attend", "more patches ask than the picture has");
  return launch("vision_flash_attend", attend, dim3((d->rows + Asking - 1) / Asking, Heads), Asking, *d, queue);
}
