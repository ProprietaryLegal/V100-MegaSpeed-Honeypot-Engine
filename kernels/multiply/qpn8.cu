// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT 651a55f5cd, csrc/sm70/kernels/gemm/fp8_gemm_common.cuh,
// fp8_qpn8_gemm.cu and fp8_qpn8_splitk.cu. One output in model order.
#include "../common/door.hpp"
#include "../include/multiply_doors.h"
#include <cuda_fp16.h>

namespace {
#define FP16_MMA_8N8K4(C, A0, A1, B0, B1)                           \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

static __device__ __forceinline__ void int8x8_to_u32x4_fast(uint2 q, unsigned& b0,
                                                     unsigned& b1, unsigned& b2,
                                                     unsigned& b3) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  const unsigned p0 = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  const unsigned p1 = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  const unsigned p2 = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  const unsigned p3 = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
  const half2 h0 = __hsub2(*reinterpret_cast<const half2*>(&p0), kNine);
  const half2 h1 = __hsub2(*reinterpret_cast<const half2*>(&p1), kNine);
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&p2), kNine);
  const half2 h3 = __hsub2(*reinterpret_cast<const half2*>(&p3), kNine);
  b0 = *reinterpret_cast<const unsigned*>(&h0);
  b1 = *reinterpret_cast<const unsigned*>(&h1);
  b2 = *reinterpret_cast<const unsigned*>(&h2);
  b3 = *reinterpret_cast<const unsigned*>(&h3);
}


// This is the checkpoint order consumed by attention_indexed.
__device__ __forceinline__ int indexed_column(int col) {
  if (col < 4096) return (col / 256) * 512 + col % 256;
  if (col < 5120) return 8192 + col - 4096;
  if (col < 9216) return ((col - 5120) / 256) * 512 + 256 + col % 256;
  return col;
}

template <bool FusedBA, bool Indexed, bool GatesOnly = false>
__global__ __launch_bounds__(256, 5) void input_projection(multiply_qpn8_t d) {
  const int first = blockIdx.y * 8;
  const int n = d.columns, m = min(d.rows - first, 8);
  constexpr int ba_n = FusedBA ? 64 : 0;
  const auto* ba_weight = static_cast<const half*>(d.ba);
  const auto* input = static_cast<const half*>(d.input) + first * 2048;
  const auto* codes = static_cast<const uint8_t*>(d.matrix);
  const auto* group_scales = reinterpret_cast<const half*>(codes + n * 2048);
  auto* output = static_cast<half*>(d.output) + first * (n + ba_n);
  constexpr int kK = 2048;
  alignas(16) __shared__ float partials[16][8 * 17];
  __shared__ float s_rg_sc[16][16];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qpn_ctas = GatesOnly ? 0 : n >> 4;

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= qpn_ctas) {
      const int ba_cta = static_cast<int>(blockIdx.x) - qpn_ctas;
      const int r0 = ba_cta * 2;
      const int r1 = r0 + 1;
      constexpr int n_u4 = kK >> 3;
      uint4* s_w4 = reinterpret_cast<uint4*>(&partials[0][0]);
      if (r0 < ba_n) {
        s_w4[threadIdx.x] =
            __ldg(reinterpret_cast<const uint4*>(
                      ba_weight + static_cast<size_t>(r0) * kK) +
                  threadIdx.x);
      }
      if (r1 < ba_n) {
        s_w4[256 + threadIdx.x] =
            __ldg(reinterpret_cast<const uint4*>(
                      ba_weight + static_cast<size_t>(r1) * kK) +
                  threadIdx.x);
      }
      __syncthreads();
      if (warp < m && r0 < ba_n) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(warp) * kK);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll 4
        for (int idx = lane; idx < n_u4; idx += 32) {
          const uint4 x4 = __ldg(x_u4 + idx);
          const float2 xf0 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.x));
          const float2 xf1 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.y));
          const float2 xf2 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.z));
          const float2 xf3 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.w));
          const uint4 w4a = s_w4[idx];
          const float2 w00 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.x));
          const float2 w01 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.y));
          const float2 w02 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.z));
          const float2 w03 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.w));
          acc0 = fmaf(xf0.x, w00.x, acc0);
          acc0 = fmaf(xf0.y, w00.y, acc0);
          acc0 = fmaf(xf1.x, w01.x, acc0);
          acc0 = fmaf(xf1.y, w01.y, acc0);
          acc0 = fmaf(xf2.x, w02.x, acc0);
          acc0 = fmaf(xf2.y, w02.y, acc0);
          acc0 = fmaf(xf3.x, w03.x, acc0);
          acc0 = fmaf(xf3.y, w03.y, acc0);
          if (r1 < ba_n) {
            const uint4 w4b = s_w4[256 + idx];
            const float2 w10 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.x));
            const float2 w11 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.y));
            const float2 w12 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.z));
            const float2 w13 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.w));
            acc1 = fmaf(xf0.x, w10.x, acc1);
            acc1 = fmaf(xf0.y, w10.y, acc1);
            acc1 = fmaf(xf1.x, w11.x, acc1);
            acc1 = fmaf(xf1.y, w11.y, acc1);
            acc1 = fmaf(xf2.x, w12.x, acc1);
            acc1 = fmaf(xf2.y, w12.y, acc1);
            acc1 = fmaf(xf3.x, w13.x, acc1);
            acc1 = fmaf(xf3.y, w13.y, acc1);
          }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
          acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
        }
        if (lane == 0) {
          half* gates = output + warp * (n + ba_n) + n;
          gates[r0] = __float2half_rn(acc0);
          gates[r1] = __float2half_rn(acc1);
        }
      }
      return;
    }
  }

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 2 + (quad >> 1);
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 128 + group_begin) * 32 + lane_code;
  const half* xp = input +
                   static_cast<size_t>(row < m ? row : (m - 1)) * kK +
                   group_begin * 16;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  const half sc_h =
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col);

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
    const uint4 in23 =
        __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    unsigned b0, b1, b2, b3, b4, b5, b6, b7;
    int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
    int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
    FP16_MMA_8N8K4(accum, in01.x, in01.y, b0, b1);
    FP16_MMA_8N8K4(accum, in01.z, in01.w, b2, b3);
    FP16_MMA_8N8K4(accum, in23.x, in23.y, b4, b5);
    FP16_MMA_8N8K4(accum, in23.z, in23.w, b6, b7);
  }
  s_rg_sc[split][sc_col] = __half2float(sc_h);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][output_row * 17 + local_qp * 8 + output_col] = accum[i];
  }
  __syncthreads();

  if (threadIdx.x < 128) {
    const int r = static_cast<int>(threadIdx.x) >> 4;
    const int c = static_cast<int>(threadIdx.x) & 15;
    if (r < m) {
      float val = 0.0f;
      const int p_idx = r * 17 + c;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        val = fmaf(partials[s][p_idx], s_rg_sc[s][c], val);
      }
      const int col = col_base + c;
      output[r * (n + ba_n) + (Indexed ? indexed_column(col) : col)] = __float2half_rn(val);
    }
  }
}

// During a prompt each warp reuses a decoded panel across four
// eight-row groups. Keep the same 16 fused additions as the short tile.
__global__ __launch_bounds__(128, 3) void read_input(multiply_qpn8_t d) {
  constexpr int groups = 4;
  const int tile = blockIdx.x;
  const int first = (blockIdx.y * 4 + threadIdx.x / 32) * (groups * 8);
  if (first >= d.rows) return;
  const int lane = threadIdx.x % 32, q = lane / 4 % 4;
  const int x_row = lane % 4 + (lane / 16) * 4;
  const int y_row = (lane & 1) + (lane / 16) * 4;
  const int y_col = q * 8 + (lane & 2);
  const int n = d.columns;
  const auto* x = static_cast<const half*>(d.input);
  const auto* codes = static_cast<const uint4*>(d.matrix) + tile * 128 * 32 + lane;
  const auto* scales = reinterpret_cast<const half*>(static_cast<const uint8_t*>(d.matrix) + n * 2048);
  float sums[groups][8] = {};
#pragma unroll 1
  for (int s = 0; s < 16; ++s) {
    float part[groups][8] = {};
    const float scale = float(__ldg(scales + s * n + tile * 32 + lane));
#pragma unroll 2
    for (int step = 0; step < 8; ++step) {
      const int k = s * 8 + step;
      const uint4 packed = __ldg(codes + 32 * k);
      unsigned b0, b1, b2, b3, b4, b5, b6, b7;
      int8x8_to_u32x4_fast(make_uint2(packed.x, packed.y), b0, b1, b2, b3);
      int8x8_to_u32x4_fast(make_uint2(packed.z, packed.w), b4, b5, b6, b7);
#pragma unroll
      for (int g = 0; g < groups; ++g) {
        const int r = min(first + 8 * g + x_row, d.rows - 1);
        const auto* in = reinterpret_cast<const uint4*>(x + r * 2048 + 16 * k);
        const uint4 a = __ldg(in), b = __ldg(in + 1);
        FP16_MMA_8N8K4(part[g], a.x, a.y, b0, b1);
        FP16_MMA_8N8K4(part[g], a.z, a.w, b2, b3);
        FP16_MMA_8N8K4(part[g], b.x, b.y, b4, b5);
        FP16_MMA_8N8K4(part[g], b.z, b.w, b6, b7);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float f = __shfl_sync(~0u, scale, y_col + (i & 5));
#pragma unroll
      for (int g = 0; g < groups; ++g) sums[g][i] = fmaf(part[g][i], f, sums[g][i]);
    }
  }
#pragma unroll
  for (int g = 0; g < groups; ++g) {
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const int r = first + 8 * g + y_row + (j & 2);
      const int c = tile * 32 + y_col + (j & 4);
      const int at = r * (n + d.gates) + (d.indexed ? indexed_column(c) : c);
      if (r < d.rows)
        static_cast<half2*>(d.output)[at / 2] = __floats2half2_rn(sums[g][j], sums[g][j + 1]);
    }
  }
}

// Output and drafter projections have more than sixteen scale groups.
// Every eight rows take the same sums, including the tail of a prompt.
__global__ __launch_bounds__(256, 4) void output_projection(multiply_qpn8_t d) {
  constexpr int Warps = 8, RowGroups = 1;
  const int m = d.rows, n = d.columns, k = d.width;
  const auto* input = static_cast<const half*>(d.input);
  const auto* codes = static_cast<const uint8_t*>(d.matrix);
  const auto* group_scales = reinterpret_cast<const half*>(codes + n * k);
  auto* output = static_cast<half*>(d.output);
  constexpr int kSplits = Warps * 2;
  alignas(16) __shared__ float partials[kSplits][8][17];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int row_tile_base = static_cast<int>(blockIdx.y) * (RowGroups * 8);
  const int split = warp * 2 + (quad >> 1);
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int groups_k16 = k >> 4;
  const int k_blocks = k >> 7;
  const int col_base = tile32 * 32 + half_out * 16;
  const int c_base = col_base + local_qp * 8 + (((lane >> 1) & 1) << 1);

  float tot[RowGroups][8];
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) tot[mg][i] = 0.0f;
  }

  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);

  // Iterate over warp-uniform base_kb so all 32 lanes execute every
  // mma.sync.aligned.m8n8k4 in lockstep even when k_blocks is odd (e.g.,
  // K=1920 -> k_blocks=15). Guard inactive half-warp scale loads and FMA.
  for (int base_kb = warp * 2; base_kb < k_blocks; base_kb += kSplits) {
    const int kb = base_kb + (quad >> 1);
    const bool active = (kb < k_blocks);
    const int safe_kb = active ? kb : 0;
    const int group_begin = safe_kb * 8;
    const uint4* cp =
        reinterpret_cast<const uint4*>(codes) +
        (static_cast<size_t>(tile32) * groups_k16 + group_begin) * 32 +
        lane_code;
    float sc0 = 0.0f, sc1 = 0.0f, sc4 = 0.0f, sc5 = 0.0f;
    if (active) {
      const half* sc_row = group_scales + static_cast<size_t>(kb) * n + c_base;
      sc0 = __half2float(__ldg(sc_row + 0));
      sc1 = __half2float(__ldg(sc_row + 1));
      sc4 = __half2float(__ldg(sc_row + 4));
      sc5 = __half2float(__ldg(sc_row + 5));
    }

    float sub[RowGroups][8];
#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sub[mg][i] = 0.0f;
    }

    if constexpr (RowGroups <= 2) {
      uint4 p0 = __ldcs(cp);
      uint4 p1 = __ldcs(cp + 32);
#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        const uint4 cur_p = p0;
        p0 = p1;
        if (step + 2 < 8) p1 = __ldcs(cp + (step + 2) * 32);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
        const int k_off = (group_begin + step) * 16;
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = row_tile_base + mg * 8 + row;
          const int r_eff = (r_glob < m) ? r_glob : safe_row;
          const half* xp = input + static_cast<size_t>(r_eff) * k + k_off;
          const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
          const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          FP16_MMA_8N8K4(sub[mg], in01.x, in01.y, b0, b1);
          FP16_MMA_8N8K4(sub[mg], in01.z, in01.w, b2, b3);
          FP16_MMA_8N8K4(sub[mg], in23.x, in23.y, b4, b5);
          FP16_MMA_8N8K4(sub[mg], in23.z, in23.w, b6, b7);
        }
      }
    } else {
      uint4 cur_p = __ldcs(cp);
#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint4 nxt_p = make_uint4(0u, 0u, 0u, 0u);
        if (step + 1 < 8) nxt_p = __ldcs(cp + (step + 1) * 32);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
        const int k_off = (group_begin + step) * 16;
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = row_tile_base + mg * 8 + row;
          const int r_eff = (r_glob < m) ? r_glob : safe_row;
          const half* xp = input + static_cast<size_t>(r_eff) * k + k_off;
          const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
          const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          FP16_MMA_8N8K4(sub[mg], in01.x, in01.y, b0, b1);
          FP16_MMA_8N8K4(sub[mg], in01.z, in01.w, b2, b3);
          FP16_MMA_8N8K4(sub[mg], in23.x, in23.y, b4, b5);
          FP16_MMA_8N8K4(sub[mg], in23.z, in23.w, b6, b7);
        }
        cur_p = nxt_p;
      }
    }

    if (active) {
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
        tot[mg][0] = fmaf(sub[mg][0], sc0, tot[mg][0]);
        tot[mg][1] = fmaf(sub[mg][1], sc1, tot[mg][1]);
        tot[mg][2] = fmaf(sub[mg][2], sc0, tot[mg][2]);
        tot[mg][3] = fmaf(sub[mg][3], sc1, tot[mg][3]);
        tot[mg][4] = fmaf(sub[mg][4], sc4, tot[mg][4]);
        tot[mg][5] = fmaf(sub[mg][5], sc5, tot[mg][5]);
        tot[mg][6] = fmaf(sub[mg][6], sc4, tot[mg][6]);
        tot[mg][7] = fmaf(sub[mg][7], sc5, tot[mg][7]);
      }
    }
  }

#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      partials[split][out_r][out_c] = tot[mg][i];
    }
    __syncthreads();
    if (tid < 128) {
      const int r_loc = tid >> 4;
      const int c_loc = tid & 15;
      const int out_row = row_tile_base + mg * 8 + r_loc;
      if (out_row < m) {
        float val = 0.0f;
#pragma unroll
        for (int s = 0; s < kSplits; ++s) {
          val += partials[s][r_loc][c_loc];
        }
        output[out_row * n + col_base + c_loc] = __float2half_rn(val);
      }
    }
    if (mg + 1 < RowGroups) __syncthreads();
  }
}

// Five chunks of eight pairs of scale groups, just as in the served
// DFlash context projection. Keep this reduction local to one tile.
__global__ __launch_bounds__(256, 4) void feature_projection(multiply_qpn8_t d) {
  constexpr int k = 10240, kb_per_warp = 2;
  const int n = d.columns, tile = blockIdx.x, first = blockIdx.y * 8;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const auto* codes = static_cast<const uint8_t*>(d.matrix);
  const auto* group_scales = reinterpret_cast<const half*>(codes + n * k);
  const auto* code_ptr = reinterpret_cast<const uint4*>(codes) + tile * (k / 16) * 32 + lane;
  const auto* single_input_row = static_cast<const half*>(d.input) + min(first + row, d.rows - 1) * k;
  __shared__ float partials[8][8][33];
  float total = 0.f;
#pragma unroll 1
  for (int part = 0; part < 5; ++part) {
    float accum[8] = {};
    const int global_w = part * 8 + warp;
    const int kb_begin = global_w * kb_per_warp;
    const int c0 = quadpair * 8 + (((lane >> 1) & 1) << 1);
    for (int kbl = 0; kbl < kb_per_warp; ++kbl) {
      const int kb = kb_begin + kbl;
      const half sc_h =
          __ldg(group_scales + static_cast<size_t>(kb) * n + tile * 32 + lane);
      float blk[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const int gb = kb * 8;
      const uint4* cp = code_ptr + static_cast<size_t>(gb) * 32;
      const half* xp = single_input_row + gb * 16;
#pragma unroll 4
      for (int step = 0; step < 8; ++step) {
        const uint4 packed = __ldcs(cp + static_cast<size_t>(step) * 32);
        const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
        const uint4 in23 =
            __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(packed.x, packed.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(packed.z, packed.w), b4, b5, b6, b7);
        FP16_MMA_8N8K4(blk, in01.x, in01.y, b0, b1);
        FP16_MMA_8N8K4(blk, in01.z, in01.w, b2, b3);
        FP16_MMA_8N8K4(blk, in23.x, in23.y, b4, b5);
        FP16_MMA_8N8K4(blk, in23.z, in23.w, b6, b7);
      }
      const float sc_lane = __half2float(sc_h);
      const float s0 = __shfl_sync(0xffffffffu, sc_lane, c0);
      const float s1 = __shfl_sync(0xffffffffu, sc_lane, c0 + 1);
      const float s4 = __shfl_sync(0xffffffffu, sc_lane, c0 + 4);
      const float s5 = __shfl_sync(0xffffffffu, sc_lane, c0 + 5);
      accum[0] = fmaf(blk[0], s0, accum[0]);
      accum[1] = fmaf(blk[1], s1, accum[1]);
      accum[2] = fmaf(blk[2], s0, accum[2]);
      accum[3] = fmaf(blk[3], s1, accum[3]);
      accum[4] = fmaf(blk[4], s4, accum[4]);
      accum[5] = fmaf(blk[5], s5, accum[5]);
      accum[6] = fmaf(blk[6], s4, accum[6]);
      accum[7] = fmaf(blk[7], s5, accum[7]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      partials[warp][r][quadpair * 8 + c] = accum[i];
    }
    __syncthreads();
    float eight = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) eight += partials[j][warp][lane];
    total += eight;
    __syncthreads();
  }
  if (first + warp < d.rows)
    static_cast<half*>(d.output)[(first + warp) * n + tile * 32 + lane] = __float2half_rn(total);
}

honeypot::Kernels brought(input_projection<true, false>, input_projection<false, true>,
                         input_projection<false, false>, output_projection, feature_projection,
                         input_projection<true, false, true>, read_input);
}  // namespace

int32_t multiply_qpn8(const multiply_qpn8_t* d, void* queue) {
  const char* name = "multiply_qpn8";
  if (d->rows < 1 || d->rows > 4096 || d->columns < 32 || d->columns > 12288 ||
      d->columns % 32 || d->width < 2048 || d->width > 10240 || d->width % 2048 ||
      !d->input || !d->matrix || !d->output)
    return honeypot::refuse(name, "expected whole panels with K a multiple of 2048");
  if ((d->gates != 0 && (d->gates != 64 || d->columns != 12288 || d->width != 2048)) ||
      bool(d->ba) != bool(d->gates) ||
      (d->indexed != 0 && (d->indexed != 1 || d->columns != 9856 || d->width != 2048)))
    return honeypot::refuse(name, "inconsistent gates or indexed projection");
  if (d->width == 2048 && d->rows >= 64) {
    if (int e = honeypot::launch(name, read_input, dim3(d->columns / 32, (d->rows + 127) / 128), 128, *d, queue))
      return e;
    if (!d->gates) return 0;
    return honeypot::launch(name, input_projection<true, false, true>, dim3(32, (d->rows + 7) / 8), 256, *d, queue);
  }
  if (d->width == 10240)
    return honeypot::launch(name, feature_projection, dim3(d->columns / 32, (d->rows + 7) / 8), 256, *d, queue);
  auto kernel = d->width != 2048 ? output_projection : d->gates ? input_projection<true, false>
                : d->indexed ? input_projection<false, true> : input_projection<false, false>;
  return honeypot::launch(name, kernel, dim3(d->columns / 16 + d->gates / 2, (d->rows + 7) / 8), 256, *d, queue);
}
