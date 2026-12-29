// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/moe/skinny_moe_nvfp4.cu and skinny_moe_nvfp4_w2.cu.
// The grouped QPN2 path. The inner multiply and tile store use our multiply/eighth.cuh
// (from 1CatRT gemm/nvfp4_qpn2_sota.cu). Reduction stays in original slot order.
#include "../multiply/eighth.cuh"
#include "../state/rows.cuh"
#include "../include/experts_doors.h"
#include "read.cuh"
#include "../round/qwen_route.cuh"

namespace {
using namespace honeypot;
using rows::f;
using rows::h;
using rows::ints;

template <int Tiles>
__device__ __forceinline__ void panel_sum(const Matrix& m, const half* input, const int (&row)[Tiles], int panel, int eighth, float* sums) {
  const Seat seat(threadIdx.x & 31);
  Tile sum[Tiles];
  multiply_eighth<2>(m, input, row, panel, eighth, sum);
#pragma unroll
  for (int i = 0; i < Tiles; ++i) {
    const Tile& one = sum[i];
    float* upper = sums + i * 256 + seat.row * Panel + seat.column;
    upper[0] = one.v0;
    upper[1] = one.v1;
    upper[4] = one.v4;
    upper[5] = one.v5;
    float* lower = upper + 2 * Panel;
    lower[0] = one.v2;
    lower[1] = one.v3;
    lower[4] = one.v6;
    lower[5] = one.v7;
  }
}

template <int N>
__device__ __forceinline__ float total(const float (&sums)[8][N], int at) {
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += sums[i][at];
  return sum;
}

// One block per expert and panel. A tile takes up to eight slots, even when
// the same expert serves several neighbours. Padded lanes read slot zero.
template <bool Gate, int Tiles>
__device__ __forceinline__ void grouped(experts_skinny_t a) {
  __shared__ float sums[Gate ? 2 : 1][8][Tiles * 256];
  const int tile = static_cast<int>(blockIdx.x);
  const int grp = static_cast<int>(blockIdx.y);
  const int* goff = ints(a.offsets);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;
  const int e = __ldg(ints(a.ids) + grp);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const float ep_sc = (Gate ? f(a.g13)[e] : f(a.g2)[e]) * Undone;
  const Matrix m{static_cast<const uint2*>(Gate ? a.w13 : a.w2), static_cast<const uint8_t*>(Gate ? a.s13 : a.s2),
                 Gate ? 2048 : a.width};
  const int panel = Gate ? (2 * e + tid / 256) * (a.width / 32) + tile : e * 64 + tile;
  const int* perm = ints(a.perm) + beg;
  for (int base = 0; base < cnt; base += Tiles * 8) {
    if (base > 0) __syncthreads();
    int row[Tiles];
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      const int n = min(8, cnt - base - i * 8);
      const int si = lane < n ? __ldg(perm + base + 8 * i + lane) : 0;
      const int sl = __shfl_sync(0xffffffffu, si, r < n ? r : 0);
      row[i] = Gate ? sl / 8 : sl;
    }
    panel_sum(m, Gate ? h(a.hidden) : h(a.middle), row, panel, warp % 8, sums[tid / 256][warp % 8]);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      const int j = tid + 256 * i;
      if (tid < 256 && base + j / 32 < cnt) {
        const int slot = perm[base + j / 32], col = tile * 32 + lane;
        float x = total(sums[0], j) * ep_sc;
        if constexpr (Gate) {
          const float up = total(sums[1], j) * ep_sc;
          h(a.middle)[slot * a.width + col] = __float2half_rn(silu(x) * up);
        } else {
          f(a.partial)[slot * 2048 + col] = x * f(a.weights)[slot];
        }
      }
    }
  }
}

#include "short.cuh"

template <bool Gate>
__global__ void prompt_group(experts_skinny_t a) {
  grouped<Gate, 2>(a);
}

__global__ void combine(experts_skinny_t a) {
  const int col = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  const float* part = f(a.partial) + 8 * r * 2048 + col;
  float sum = 0;
  if (a.width == 512) {
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += part[j * 2048];
  } else {
    // Each stripe has another addition on the wire. Limit each value
    // to three rounded additions here before the rank reduction.
    float pair[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) pair[j] = part[2 * j * 2048] + part[(2 * j + 1) * 2048];
    sum = (pair[0] + pair[1]) + (pair[2] + pair[3]);
  }
  f(a.routed)[r * 2048 + col] = sum;
}
honeypot::Kernels brought(collect, round_group<true>, round_group<false>, prompt_group<true>, prompt_group<false>, combine);
}

int32_t experts_skinny(const experts_skinny_t* d, void* queue) {
  if (d->width != 128 && d->width != 256 && d->width != 512)
    return honeypot::refuse("experts_skinny", "width must be 128, 256 or 512");
  if (d->rows >= 1024) {
    using namespace honeypot::experts;
    const int error = d->width == 512 ? project<512>(*d, queue) :
                      d->width == 256 ? project<256>(*d, queue) : project<128>(*d, queue);
    if (error) return error;
    return honeypot::launch("experts_skinny", combine, dim3(8, d->rows), 256, *d, queue);
  }
  const int groups = d->rows < 32 ? d->rows * 8 : 256;
  experts_skinny_t compact = *d;
  if (d->rows <= 8)
    if (int e = group_round(compact, queue)) return e;
  auto w13 = d->rows <= 8 ? round_group<true> : prompt_group<true>;
  auto w2 = d->rows <= 8 ? round_group<false> : prompt_group<false>;
  if (int e = honeypot::launch("experts_skinny", w13, dim3(d->width / 32, groups), 512, compact, queue)) return e;
  if (int e = honeypot::launch("experts_skinny", w2, dim3(64, groups), 256, compact, queue)) return e;
  return honeypot::launch("experts_skinny", combine, dim3(8, d->rows), 256, *d, queue);
}
