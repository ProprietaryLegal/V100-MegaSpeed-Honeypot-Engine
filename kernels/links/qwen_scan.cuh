// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../common/tensor.cuh"
#include "../common/warp.cuh"
#include "../include/head_doors.h"
#include <cfloat>
#include <climits>

namespace honeypot::qwen::scan {
// The rank keeps four candidates per one of 320 stripes, then rescans
// eight per forty stripes in FP16. The records also fit head_scan.
struct Word {
  float score = -FLT_MAX;
  int id = INT_MAX;

  __device__ bool ahead(Word other) const {
    return score > other.score || (score == other.score && id < other.id);
  }
  __device__ Word best() const {
    Word high = *this;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      Word next{__shfl_xor_sync(~0u, high.score, d), __shfl_xor_sync(~0u, high.id, d)};
      if (next.ahead(high)) high = next;
    }
    return high;
  }
};
struct Top {
  float scores[320][8];
  int ids[320][8];
  __device__ Word get(int stripe, int row) const { return {scores[stripe][row], ids[stripe][row]}; }
  __device__ void set(int stripe, int row, Word x) {
    scores[stripe][row] = x.score;
    ids[stripe][row] = x.id;
  }
};

struct Scratch {
  float sums[8][8][33];
  __device__ void put(int part, const Seat& seat, Tile v) {
    auto* p = sums[part][seat.row] + seat.column;
    p[0] = v.v0;
    p[1] = v.v1;
    p[4] = v.v4;
    p[5] = v.v5;
    auto* q = sums[part][seat.row + 2] + seat.column;
    q[0] = v.v2;
    q[1] = v.v3;
    q[4] = v.v6;
    q[5] = v.v7;
  }
  __device__ float sum(int r, int c) const {
    float s = 0;
#pragma unroll
    for (int i = 0; i < 8; i += 2) s += sums[i][r][c] + sums[i + 1][r][c];
    return s;
  }
};

// Each byte supplies alternating values in the two halves of a pair.
// An FP16 unit above 1024 is one, so subtracting 1032 removes the bias.
template <int I>
__device__ __forceinline__ unsigned pair(unsigned packed) {
  const auto v = as_halves(0x64006400 | ((packed >> (4 * I)) & 0x000f000f));
  return as_bits(__hsub2(v, __float2half2_rn(1032.f)));
}

__device__ __forceinline__ void dot(Tile& acc, uint4 x, unsigned w) {
  acc.add_row_column(make_uint2(x.x, x.y), make_uint2(pair<0>(w), pair<1>(w)));
  acc.add_row_column(make_uint2(x.z, x.w), make_uint2(pair<2>(w), pair<3>(w)));
}

__device__ __forceinline__ Tile stripe(const head_scan_t& d, int first, int w, int lane, Seat seat) {
  const auto* codes = static_cast<const uint4*>(d.panel) + first * 64 + 256 * w + lane;
  const auto* scales = reinterpret_cast<const half*>(static_cast<const uint8_t*>(d.panel) + d.columns * 1024);
  const auto* input = static_cast<const uint4*>(d.input) + (seat.line < d.rows ? seat.line : 0) * 256 + w * 32;
  Tile total{};
#pragma unroll 1
  for (int g = 0; g < 4; ++g) {
    const float s = float(scales[(4 * w + g) * d.columns + first + lane]);
    Tile part{};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 packed = __ldcs(codes + 64 * g + 32 * i);
      const uint4* x = input + 8 * g + 4 * i;
      dot(part, x[0], packed.x);
      dot(part, x[1], packed.y);
      dot(part, x[2], packed.z);
      dot(part, x[3], packed.w);
    }
    const float a = __shfl_sync(~0u, s, seat.column);
    const float b = __shfl_sync(~0u, s, seat.column + 1);
    const float c = __shfl_sync(~0u, s, seat.column + 4);
    const float e = __shfl_sync(~0u, s, seat.column + 5);
    total.v0 = fmaf(a, part.v0, total.v0);
    total.v1 = fmaf(b, part.v1, total.v1);
    total.v2 = fmaf(a, part.v2, total.v2);
    total.v3 = fmaf(b, part.v3, total.v3);
    total.v4 = fmaf(c, part.v4, total.v4);
    total.v5 = fmaf(e, part.v5, total.v5);
    total.v6 = fmaf(c, part.v6, total.v6);
    total.v7 = fmaf(e, part.v7, total.v7);
  }
  return total;
}

__device__ __forceinline__ void find(const head_scan_t& d, int block, Scratch& room) {
  const int t = threadIdx.x % 32, w = threadIdx.x / 32;
  const Seat seat(t);
  auto* saved = static_cast<Top*>(d.partial);
#pragma unroll 1
  for (int b = block; b < 320; b += 160) {
    Word four[4]{};
    for (int first = 32 * b; first < d.columns; first += 320 * 32) {
      room.put(w, seat, stripe(d, first, w, t, seat));
      __syncthreads();
      if (w < d.rows) {
        Word contender = first + t < d.live ? Word{room.sum(w, t), d.first + first + t} : Word{};
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
          Word add = contender.best();
          if (!add.ahead(four[3])) break;
          if (add.id == contender.id) contender = {};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (add.ahead(four[k])) {
              const Word old = four[k];
              four[k] = add;
              add = old;
            }
          }
        }
      }
      __syncthreads();
    }
    if (!t && w < d.rows) {
#pragma unroll
      for (int k = 0; k < 4; ++k) saved[k].set(b, w, four[k]);
    }
  }
}

struct Result {
  uint4 input[256];
  Word best[8];
};

__device__ __forceinline__ void choose(const head_scan_t& d, int row, Result& room) {
  const int t = threadIdx.x % 32, warp = threadIdx.x / 32;
  const uint4 x = static_cast<const uint4*>(d.input)[row * 256 + threadIdx.x];
  room.input[threadIdx.x] = x;
  const auto invalid = [](unsigned v) { return (v & 0x7c00u) == 0x7c00u || (v & 0x7c000000u) == 0x7c000000u; };
  const bool bad = __syncthreads_or(invalid(x.x) || invalid(x.y) || invalid(x.z) || invalid(x.w));
  auto* ids = static_cast<int*>(d.ids);
  auto* scores = static_cast<float*>(d.scores);
  if (bad) {
    if (!threadIdx.x) {
      ids[row] = -1;
      scores[row] = __int_as_float(0x7fc00000);
    }
    return;
  }
  const auto* picks = static_cast<const Top*>(d.partial);
  Word shortlist[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int n = 32 * i + t;
    shortlist[i] = picks[n % 4].get(warp * 40 + n / 4, row);
  }
  Word best;
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    Word next;
#pragma unroll
    for (const auto& x : shortlist) if (x.ahead(next)) next = x;
    next = next.best();
#pragma unroll
    for (auto& x : shortlist) if (next.id == x.id) x = {};
    const int local = next.id - d.first;
    if (local < 0 || local >= d.live) break;
    const auto* w = static_cast<const half*>(d.matrix) + 2048 * local;
    const auto* v = reinterpret_cast<const half*>(room.input);
    float sum = 0;
#pragma unroll 2
    for (int start = 8 * t; start < 2048; start += 256) {
#pragma unroll
      for (int k = 0; k < 8; ++k) sum = fmaf(float(w[start + k]), float(v[start + k]), sum);
    }
    next.score = float(__float2half_rn(warp_sum(sum)));
    if (next.ahead(best)) best = next;
  }
  if (!t) room.best[warp] = best;
  __syncthreads();
  if (!warp) {
    best = (t < 8 ? room.best[t] : Word{}).best();
    if (!t) {
      const bool valid = best.id != INT_MAX && isfinite(best.score);
      ids[row] = valid ? best.id : -1;
      scores[row] = valid ? best.score : __int_as_float(0x7fc00000);
    }
  }
}
}  // namespace honeypot::qwen::scan
