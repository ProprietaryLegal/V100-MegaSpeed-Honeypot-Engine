// SPDX-License-Identifier: Apache-2.0
// Prompt routing. Each card computes one quarter of the rows as in
// GATE_ROWS. BF16 and FP16 are exact in float. Keep one accumulator in K
// order for each logit. No reduced precision multiply or rounded scores.
#include "../common/balance.cuh"
#include "../common/door.hpp"
#include "../include/experts_doors.h"
#include <cuda_fp16.h>
#include <math_constants.h>

namespace {
using namespace honeypot;
constexpr int K = 5120, N = 384, Picks = 6;

// A 1023-row quarter takes 13 by 12 blocks of four warps. Share a
// strip of sixteen input positions across 80 rows and 32 experts.
constexpr int Rows = 80, Side = 32, Depth = 16, Threads = 128;
struct Stage {
  // Neighbouring lanes read the two halves of a sector. Offset the
  // second eight by sixteen banks when writing the transposed strips.
  alignas(16) float data[2][8 * (Rows + Side) + 16];
  __device__ __forceinline__ void put(int t, uint4 x, uint4 y) {
    auto* d = data[t & 1] + t / 2;
    // Convert the first strip without branching. Decide once per warp
    // whether the second strip carries more inputs or router weights.
    auto place = [&](uint4 values, int offset) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __half22float2(reinterpret_cast<const half2*>(&values)[i]);
        float* r = d + offset + 2 * i * (Rows + Side);
        r[0] = a.x;
        r[Rows + Side] = a.y;
      }
    };
    place(x, 0);
    if (t < 32) {
      place(y, 64);
    } else if (t < 96) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const unsigned b = (&y.x)[i];
        float* r = d + 64 + 2 * i * (Rows + Side);
        r[0] = __uint_as_float(b << 16);
        r[Rows + Side] = __uint_as_float(b & 0xffff0000u);
      }
    }
  }
};

__global__ void __launch_bounds__(Threads) logits(experts_flash_logits_t a) {
  __shared__ Stage bank[2];
  const int t = threadIdx.x, first = blockIdx.y * Rows, col = blockIdx.x * Side;
  const int count = (a.rows + 3) / 4, base = a.rank * count;
  const int here = min(count, a.rows - base);
  if (first >= here) return;
  const auto* hidden = static_cast<const uint4*>(a.hidden) + base * (K / 8) + t % 2;
  const auto* x = hidden + min(first + t / 2, here - 1) * (K / 8);
  // The second load supplies sixteen more hidden rows and all 32
  // weights. Wrap the spare warp to valid addresses. It skips that store.
  const auto* w = t >= 32
      ? static_cast<const uint4*>(a.router) + (col + (t / 2 - 16) % Side) * (K / 8) + t % 2
      : hidden + min(first + t / 2 + 64, here - 1) * (K / 8);
  const int group = t / 8, v = t % 8 * 4;
  float acc[5][4]{};
  uint4 xn = __ldg(x + 2), wn = __ldg(w + 2);
  bank[0].put(t, __ldg(x), __ldg(w));
  __syncthreads();
#pragma unroll 1
  for (int s = 0; s < K / Depth; ++s) {
    const uint4 xp = xn, wp = wn;
    if (s + 2 < K / Depth) {
      xn = __ldg(x + 2 * s + 4);
      wn = __ldg(w + 2 * s + 4);
    }
    const Stage& tile = bank[s & 1];
#pragma unroll
    for (int p = 0; p < Depth; ++p) {
      if (p == 8) bank[(s + 1) & 1].put(t, xp, wp);
      const float* d = tile.data[p / 8] + (p % 8) * (Rows + Side);
      const float4 left = *reinterpret_cast<const float4*>(d + group * 4);
      const float last = d[64 + group];
      const float4 right = *reinterpret_cast<const float4*>(d + Rows + v);
#pragma unroll
      for (int i = 0; i < 5; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[i][j] = __fmaf_rn(i == 4 ? last : (&left.x)[i], (&right.x)[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int row = first + (i == 4 ? 64 + group : group * 4 + i);
    if (row < here)
      *reinterpret_cast<float4*>(static_cast<float*>(a.logits) + row * N + col + v) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  }
}

// A warp a row. Each lane has twelve consecutive experts, so between
// lanes the first maximum wins a tie. Bias affects selection only.
__global__ void choose(experts_flash_choose_t a) {
  constexpr int Lane = N/32;
  const int lane = threadIdx.x % 32, i = blockIdx.x * 4 + threadIdx.x / 32;
  const int count = (a.rows+3)/4, row = a.rank * count + i;
  if (i >= count || row >= a.rows) return;
  // A prompt of words alone names no kinds, and nothing is read for them.
  const bool picture = a.kinds && static_cast<const unsigned char*>(a.kinds)[row];
  const auto* bias = static_cast<const float*>(picture ? a.picture_bias : a.bias);
  float raw[Lane], score[Lane], best[Picks];
  int winners[Picks];
#pragma unroll
  for (int k = 0; k < Lane; ++k) {
    const int id = lane*Lane + k;
    const float g = static_cast<const float*>(a.logits)[i*N + id];
    const float s = g > 20.f ? g : logf(__fadd_rn(1.f, streams::expo(fminf(g, 20.f))));
    asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(raw[k]) : "f"(s));
    score[k] = __fadd_rn(raw[k], bias[id]);
  }
#pragma unroll 1
  for (int p = 0; p < Picks; ++p) {
    float high = -CUDART_INF_F, value = 0;
    int which = 0;
#pragma unroll
    for (int k = 0; k < Lane; ++k)
      if (score[k] > high) high = score[k], value = raw[k], which = k;
    const float mine = high;
#pragma unroll
    for (int d = 16; d; d /= 2) high = fmaxf(high, __shfl_xor_sync(~0u, high, d));
    const int source = __ffs(__ballot_sync(~0u, high == mine)) - 1;
    winners[p] = source * Lane + __shfl_sync(~0u, which, source);
    best[p] = __shfl_sync(~0u, value, source);
#pragma unroll
    for (int k = 0; k < Lane; ++k)
      if (lane == source && k == which) score[k] = -CUDART_INF_F;
  }
  const float total = ((best[0]+best[4])+best[2]) + ((best[1]+best[5])+best[3]);
  if (lane < Picks) {
    void* dst[4] = {a.dst0, a.dst1, a.dst2, a.dst3};
    const int at = row*Picks + lane;
    const float gain = streams::div_full(best[lane], total + 1.e-20f) * 1.5f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      static_cast<float*>(dst[j])[at] = gain;
      static_cast<int*>(dst[j])[a.rows*Picks + at] = winners[lane];
    }
  }
}
Kernels brought(logits, choose);
}  // namespace

int32_t experts_flash_logits(const experts_flash_logits_t* d, void* q) {
  return honeypot::launch(__func__, logits, dim3(N / Side, (d->rows + 4 * Rows - 1) / (4 * Rows)), Threads, *d, q);
}
int32_t experts_flash_choose(const experts_flash_choose_t* d, void* q) {
  if (!d->kinds != !d->picture_bias) return honeypot::refuse(__func__, "kinds of rows and the pictures' bias, or neither");
  return honeypot::launch(__func__, choose, (d->rows+15)/16, 128, *d, q);
}
