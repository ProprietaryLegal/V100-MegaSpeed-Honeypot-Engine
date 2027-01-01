// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// wq_b, wo_a, wo_b and the Engram's projection for up to eight rows (single m8n8k4 tile, same reduction order as latent_dense.cu).
// One unified single-buffered kernel serves all four shapes plus optional late stream coefficients on block 64: half the shared memory
// (34,816 B <= 48 KB -> more L1), activations requested before HBM weights, and ~8 KB less text across every multi-chat layer.
#include "../common/balance.cuh"
#include "../common/door.hpp"
#include "../common/five.cuh"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 8, Pitch = 17, One = Rows * Pitch;
constexpr int WarpBytes = One * 16;  // 2,176 B/warp single-buffered (16 warps = 34,816 B <= 48 KB)

struct Plane {
  const uint4 *codes, *high, *scale;
  half* out;
  long long out_ld, x_off;
  int tile0;
};
struct Launch {
  Plane s[2];
  const half* x;
  int ldx, groups;
  int chains;
  int splits;
  int span;
  int rows;
};
struct LaunchLate {
  Launch base;
  honeypot::streams::Late late;
};
struct Group {
  uint4 code[4], scale, high;
};

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i ? v.y : v.x; }

__device__ __forceinline__ void step_mma_lds(float (&sum)[8], const uint4* s_in, const uint4& code, uint32_t high, uint32_t scale) {
  constexpr int P[4] = {4, 4, 5, 6};
  const half2 offset = honeypot::as_halves(__byte_perm(scale, scale, 0x3232)), up = honeypot::as_halves(0x60006000u);
  half2 by[7];
  by[6] = __hmul2(__hmul2(honeypot::as_halves(__byte_perm(scale, scale, 0x1010)), up), up);
  by[5] = __hadd2(by[6], by[6]);
  by[4] = __hadd2(by[5], by[5]);
  const uint32_t codes[4] = {code.x, code.y, code.z, code.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 in = s_in[i];
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = P[j], n = 4 * i + j;
      const uint32_t bits =
          (honeypot::five::moved(codes[i], p - 4 * j) & (0x000f000fu << p)) |
          (honeypot::five::moved(high, p + 4 - n) & (0x00100010u << p));
      w[j] = honeypot::as_bits(__hfma2(honeypot::as_halves(bits), by[p], offset));
    }
    row_col(sum, in.x, in.y, w[0], w[1]);
    row_col(sum, in.z, in.w, w[2], w[3]);
  }
}

__global__ void __launch_bounds__(512) lean8(const __grid_constant__ LaunchLate pl) {
  if (blockIdx.x == 64 && pl.late.rows) {
    if (threadIdx.x < 32 * 8) honeypot::streams::coefficients(pl.late.sums, pl.late.half, pl.late.pre, pl.late.mix, pl.late.rows);
    return;
  }
  const Launch& p = pl.base;
  extern __shared__ uint4 data[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const Plane& plane = p.s[blockIdx.x >= p.s[1].tile0];
  const int tile = blockIdx.x - plane.tile0, row = (lane & 3) + (lane >> 4) * 4;
  const half* const x = p.x + plane.x_off;
  const int turn = blockIdx.x + blockIdx.x / 80;
  const int part = warp & -p.chains, chain = (warp + turn) & (p.chains - 1), from_k = part ? p.span : 0;
  const int first = from_k + chain, end = from_k + p.span;
  uint4* const inputs = data + One * warp;
  const uint4* const in_row = inputs + row * Pitch;

  Group now, next;
  uint4 rows[Rows / 2];
  float sum[8] = {};
#pragma unroll 1
  for (int g = first - p.chains;;) {
    const int ahead = g + p.chains;
    if (ahead < end) {
      // Request activations FIRST (L1/L2) BEFORE HBM weights so rows[] never queues behind 3 KB of HBM fetches.
#pragma unroll
      for (int i = 0; i < Rows / 2; ++i) {
        const int r = min((lane >> 4) + 2 * i, p.rows - 1);
        rows[i] = __ldg(reinterpret_cast<const uint4*>(x + static_cast<long long>(r) * p.ldx + ahead * 128) + (lane & 15));
      }
      const size_t at = static_cast<size_t>(tile) * p.groups + ahead;
      next.scale = __ldcs(plane.scale + at * 32 + lane);
      next.high = __ldcs(plane.high + at * 32 + lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) next.code[i] = __ldcs(plane.codes + (at * 4 + i) * 32 + lane);
    }
    if (g >= first) {
#pragma unroll 1
      for (int step = 0; step < 4; step += 2) {
#pragma unroll
        for (int u = 0; u < 2; ++u)
          step_mma_lds(sum, in_row + (step + u) * 4, now.code[u], word(now.high, u), word(now.scale, u));
        now.code[0] = now.code[2];
        now.code[1] = now.code[3];
        now.scale.x = now.scale.z, now.scale.y = now.scale.w;
        now.high.x = now.high.z, now.high.y = now.high.w;
      }
    }
    if (ahead >= end) break;
    g = ahead;
    now = next;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < Rows / 2; ++i) inputs[((lane >> 4) + 2 * i) * Pitch + (lane & 15)] = rows[i];
    __syncwarp();
  }
  __syncthreads();
  float2* const sums = reinterpret_cast<float2*>(data);
#pragma unroll
  for (int j = 0; j < 4; ++j) sums[((part + chain) * 4 + j) * 32 + lane] = make_float2(sum[2 * j], sum[2 * j + 1]);
  __syncthreads();
  const int m = (lane & 1) + (lane >> 4) * 4 + 2 * (warp & 1), column = 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (warp >> 1);
  if (warp < 4 && m < Rows) {
    float2 total{};
    const float2* from = sums + threadIdx.x;
#pragma unroll 1
    for (int s = 0; s < p.splits; ++s) {
      float2 one{};
#pragma unroll 1
      for (int c = 0; c < p.chains; ++c, from += 128) one.x = __fadd_rn(one.x, from->x), one.y = __fadd_rn(one.y, from->y);
      total.x = s ? __fadd_rn(total.x, one.x) : one.x;
      total.y = s ? __fadd_rn(total.y, one.y) : one.y;
    }
    *reinterpret_cast<half2*>(plane.out + plane.out_ld * m + tile * 32 + column) = __floats2half2_rn(total.x, total.y);
  }
}

struct Shape {
  int inputs, width, chains, splits, outputs;
};
template <class Door>
int32_t dense(const char* door, const Door* d, const Shape& s, const Plane& first, int blocks, void* queue,
              const Plane& second = {nullptr, nullptr, nullptr, nullptr, 0, 0, 1 << 30}, int rows = Rows,
              honeypot::streams::Late late = {}) {
  const int warps = s.chains * s.splits, groups = s.width / 128;
  const Launch base{{first, second}, static_cast<const half*>(d->hidden), s.inputs, groups, s.chains, s.splits, groups / s.splits, rows};
  lean8<<<blocks, 32 * warps, warps * WarpBytes, static_cast<cudaStream_t>(queue)>>>(LaunchLate{base, late});
  return honeypot::answer(door, cudaGetLastError());
}
template <class Door>
Plane plane0(const Door* d, const Shape& s) {
  return {static_cast<const uint4*>(d->codes0), static_cast<const uint4*>(d->high0), static_cast<const uint4*>(d->scale0), static_cast<half*>(d->output), s.outputs, 0, 0};
}
template <class Door>
Plane plane1(const Door* d, const Shape& s, int column, int from, int tile) {
  return {static_cast<const uint4*>(d->codes1), static_cast<const uint4*>(d->high1), static_cast<const uint4*>(d->scale1), static_cast<half*>(d->output) + column, s.outputs, from, tile};
}
}  // namespace

static honeypot::Kernels ready(16 * WarpBytes, lean8);

int32_t attention_eight_query(const attention_eight_query_t* d, void* queue) {
  const Shape s{1280, 1280, 4, 1, 8192};
  return dense(__func__, d, s, plane0(d, s), 256, queue);
}
int32_t attention_eight_groups(const attention_eight_groups_t* d, void* queue) {
  if (d->rows < 1 || d->rows > 8) return honeypot::refuse(__func__, "rows must lie in 1..=8");
  honeypot::streams::Late late{};
  if (!honeypot::streams::late(*d, late)) return honeypot::refuse(__func__, "late coefficients want sums, half, pre and mix, all or none");
  const Shape s{8192, 4096, 8, 2, 2048};
  const int blocks = late.rows ? 65 : 64;
  return dense(__func__, d, s, plane0(d, s), blocks, queue, plane1(d, s, 1024, 4096, 32), d->rows, late);
}
int32_t attention_eight_back(const attention_eight_back_t* d, void* queue) {
  const Shape s{2048, 2048, 4, 1, 5120};
  return dense(__func__, d, s, plane0(d, s), 160, queue);
}
int32_t attention_eight_engram(const attention_eight_engram_t* d, void* queue) {
  const Shape s{6144, 6144, 4, 1, 6400};
  return dense(__func__, d, s, plane0(d, s), 200, queue);
}
