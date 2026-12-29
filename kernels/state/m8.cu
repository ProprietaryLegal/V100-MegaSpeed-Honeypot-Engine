// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT 651a55f5cd, csrc/sm70/kernels/norm_quant/hc_pack.cu,
// hc_common.cuh and common/sm70_common.cuh. Each group of eight prompt
// rows owns its partial products and counters in the door's scratch.
#include "rows.cuh"
#include "../include/state_doors.h"

namespace {
#define HC_MMA_8N8K4(C, A0, A1, B0, B1)                             \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))


__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float fast_sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }

struct Mix {
  int rows, inject;
  const float* wide;
  float* updated;
  const half *result, *norm, *down, *up;
  half* hidden;
  float *gains, *scratch;
  __device__ half* unit() const { return reinterpret_cast<half*>(scratch); }
  __device__ half* low() const { return unit() + rows * 8192; }
  __device__ float* parts() const { return scratch + rows * 4224; }
  __device__ unsigned* counts() const { return reinterpret_cast<unsigned*>(parts() + rows * 4 * 33 * 8); }
};

__global__ void normalize(Mix a) {
  const int row = blockIdx.y, stream = blockIdx.x, tid = threadIdx.x;
  const int position = row * 4 + stream, first = position * 2048;
  if (!stream && !(row % 8) && tid < 33) a.counts()[(row / 8) * 33 + tid] = 0;
  const float gain = a.result ? a.gains[position] : 0.f;
  float values[8], squares = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = j * 256 + tid;
    float value = a.wide[first + i];
    if (a.result) {
      value = fmaf(gain, float(a.result[row * 2048 + i]), value);
      a.updated[first + i] = value;
    }
    values[j] = value;
    squares = fmaf(value, value, squares);
  }
  const float inv = rsqrtf(honeypot::rows::sum(squares) / 2048.f + 1.e-6f);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = j * 256 + tid;
    a.unit()[first + i] = __float2half_rn(values[j] * inv * (1.f + float(a.norm[stream * 2048 + i])));
  }
}

// Eight groups of eight rows share the same weight tile while their
// normalized inputs still fit in L2. The sums stay in the original order.
template <bool Prompt>
__global__ __launch_bounds__(256, 4) void down_panel(Mix a) {
  const int group_id = Prompt ? blockIdx.z * 8 + blockIdx.x : blockIdx.z;
  const int first = group_id * 8, m = min(8, a.rows - first);
  if (Prompt && m <= 0) return;
  const int tile = Prompt ? blockIdx.y / 4 : blockIdx.x;
  const int sz = Prompt ? blockIdx.y % 4 : blockIdx.y;
  const half* x_normed = a.unit() + first * 8192;
  const half* w_down_packed = a.down;
  half* out_lora = a.low() + first * 256;
  float* partial = a.parts();
  unsigned* count = a.counts() + group_id * 33 + tile;
  constexpr int kK = 8192;
  constexpr int kGroups = 512;
  constexpr int kLora = 256;
  constexpr int kSplitZ = 4;
  constexpr int kSplit = 32;  // 8 warps * 4 splits/warp (Tile=8)

  __shared__ float partials[kSplit][8 * 8];
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 4 + quad;
  const int slot = (lane & 3) | ((lane & 16) >> 2);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const bool is_inj = (tile == 32);

  const int begin = sz * 128 + split * 4;
  const __half* x_row =
      (row < m) ? (x_normed + static_cast<size_t>(row) * kK) : nullptr;

  float accum[2][8] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int group = begin + i;
    const __half* wp =
        w_down_packed +
        ((static_cast<size_t>(tile) * kGroups + group) * 8 + slot) * 16;
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wp));
    const uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(wp + 8));
    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if (x_row != nullptr) {
      const __half* x = x_row + group * 16;
      a0 = __ldg(reinterpret_cast<const uint4*>(x));
      a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
    }
    HC_MMA_8N8K4(accum[0], a0.x, a0.y, w0.x, w0.y);
    HC_MMA_8N8K4(accum[1], a0.z, a0.w, w0.z, w0.w);
    HC_MMA_8N8K4(accum[0], a1.x, a1.y, w1.x, w1.y);
    HC_MMA_8N8K4(accum[1], a1.z, a1.w, w1.z, w1.w);
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][out_row * 8 + out_col] = accum[0][i] + accum[1][i];
  }
  __syncthreads();

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplit; ++s) {
      sum += partials[s][tid];
    }
    asm volatile("st.global.cg.f32 [%0], %1;"
                 :
                 : "l"(partial + ((sz * 33 + tile) * a.rows + first + rr) * 8 + cc), "f"(sum)
                 : "memory");
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev = atomicAdd(count, 1u);
    const bool last = (prev == static_cast<unsigned>(kSplitZ - 1));
    s_is_last = last ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) return;

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    float tot = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplitZ; ++s) {
      float pv;
      asm volatile("ld.global.cg.f32 %0, [%1];"
                   : "=f"(pv)
                   : "l"(partial + ((s * 33 + tile) * a.rows + first + rr) * 8 + cc));
      tot += pv;
    }
    if (is_inj) {
      if (cc < 4) {
        a.gains[(first + rr) * 4 + cc] = 2.f * fast_sigmoid_f32(__half2float(__float2half_rn(tot)) * .25f);
      }
    } else {
      const float scaled = __half2float(__float2half_rn(tot)) * 0.25f;
      out_lora[static_cast<size_t>(rr) * kLora + tile * 8 + cc] =
          __float2half_rn(silu_f32(scaled));
    }
  }
}


template <bool Prompt>
__global__ __launch_bounds__(256, 4) void up_panel(Mix a) {
  const int group_id = Prompt ? blockIdx.z * 8 + blockIdx.x : blockIdx.y;
  const int first = group_id * 8, m = min(8, a.rows - first);
  if (Prompt && m <= 0) return;
  const int tile_idx = Prompt ? blockIdx.y : blockIdx.x;
  const half* lora = a.low() + first * 256;
  const half* x_normed = a.unit() + first * 8192;
  const half* w_up_packed = a.up;
  half* out_hidden = a.hidden + first * 2048;
  if (!a.inject && !tile_idx && int(threadIdx.x) < m * 4) a.gains[first * 4 + threadIdx.x] = 0.f;
  constexpr int kHidden = 2048;
  constexpr int kLora = 256;

  __shared__ float s_part[4][4][8 * 16];  // 8,192 B

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int b = warp >> 1;      // branch 0..3
  const int w_b = warp & 1;     // 0..1 within branch
  const int quad = (lane >> 2) & 3;
  const int split = w_b * 2 + (quad >> 1);  // 0..3
  const int slot = (lane & 7) | ((lane & 16) >> 1);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int begin = split * 4;

  const __half* x_row =
      (row < m) ? (lora + static_cast<size_t>(row) * kLora) : nullptr;
  const size_t wb_base =
      (static_cast<size_t>(tile_idx) * 4 + b) * 16;

  float accum[2][8] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int group = begin + i;
    const __half* wp =
        w_up_packed + ((wb_base + group) * 16 + slot) * 16;
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wp));
    const uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(wp + 8));
    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if (x_row != nullptr) {
      const __half* x = x_row + group * 16;
      a0 = __ldg(reinterpret_cast<const uint4*>(x));
      a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
    }
    HC_MMA_8N8K4(accum[0], a0.x, a0.y, w0.x, w0.y);
    HC_MMA_8N8K4(accum[1], a0.z, a0.w, w0.z, w0.w);
    HC_MMA_8N8K4(accum[0], a1.x, a1.y, w1.x, w1.y);
    HC_MMA_8N8K4(accum[1], a1.z, a1.w, w1.z, w1.w);
  }

  const int tile_quad = quad & 1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    s_part[b][split][out_row * 16 + tile_quad * 8 + out_col] =
        accum[0][i] + accum[1][i];
  }
  __syncthreads();

  if (tid < m * 16) {
    const int rr = tid >> 4;
    const int cc = tid & 15;
    const int gcol = tile_idx * 16 + cc;
    float sum = 0.0f;
#pragma unroll
    for (int br = 0; br < 4; ++br) {
      const float gb = s_part[br][0][tid] + s_part[br][1][tid] +
                       s_part[br][2][tid] + s_part[br][3][tid];
      const float xb = __half2float(__ldg(
          x_normed + (static_cast<size_t>(rr) * 4 + br) * kHidden + gcol));
      sum = fmaf(fast_sigmoid_f32(__half2float(__float2half_rn(gb))), xb, sum);
    }
    out_hidden[static_cast<size_t>(rr) * kHidden + gcol] =
        __float2half_rn(sum * 0.25f);
  }
}

honeypot::Kernels kernels(normalize, down_panel<false>, up_panel<false>, down_panel<true>, up_panel<true>);

int32_t mix(const char* name, Mix a, void* queue) {
  if (a.rows < 1 || a.rows > 4096 || (a.inject != 0 && a.inject != 1) ||
      !a.scratch || !a.down || !a.up || !a.gains || !a.hidden || !a.norm || !a.wide)
    return honeypot::refuse(name, "invalid M8 weights, rows or buffers");
  const int groups = (a.rows + 7) / 8;
  int rc = honeypot::launch(name, normalize, dim3(4, a.rows), 256, a, queue);
  if (rc) return rc;
  if (a.rows >= 64) {
    const int sets = (groups + 7) / 8;
    rc = honeypot::launch(name, down_panel<true>, dim3(8, (32 + a.inject) * 4, sets), 256, a, queue);
    if (rc) return rc;
    return honeypot::launch(name, up_panel<true>, dim3(8, 128, sets), 256, a, queue);
  }
  rc = honeypot::launch(name, down_panel<false>, dim3(32 + a.inject, 4, groups), 256, a, queue);
  if (rc) return rc;
  return honeypot::launch(name, up_panel<false>, dim3(128, groups), 256, a, queue);
}
}  // namespace

int32_t state_m8(const state_m8_t* d, void* queue) {
  return mix("state_m8", {d->rows, d->inject, static_cast<const float*>(d->wide), nullptr, nullptr,
                          static_cast<const half*>(d->norm), static_cast<const half*>(d->down),
                          static_cast<const half*>(d->up), static_cast<half*>(d->hidden),
                          static_cast<float*>(d->gains), static_cast<float*>(d->scratch)}, queue);
}

int32_t state_add_m8(const state_add_m8_t* d, void* queue) {
  if (!d->result) return honeypot::refuse("state_add_m8", "missing residual update");
  auto* wide = static_cast<float*>(d->wide);
  return mix("state_add_m8", {d->rows, d->inject, wide, wide, static_cast<const half*>(d->result),
                              static_cast<const half*>(d->norm), static_cast<const half*>(d->down),
                              static_cast<const half*>(d->up), static_cast<half*>(d->hidden),
                              static_cast<float*>(d->gains), static_cast<float*>(d->scratch)}, queue);
}
