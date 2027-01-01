// SPDX-License-Identifier: Apache-2.0
// Expand Qwen4 twelve-bit coalesced weight units (links/qwen_twelve.cuh) to exact row-major FP16
// for prompt-pass GEMMs, mixers, and shared experts without keeping an FP16 copy on the card.
#include "../common/door.hpp"
#include "../common/twelve.cuh"
#include "../include/state_doors.h"

#include <cmath>
#include <cuda_fp16.h>

namespace {
using namespace honeypot;

constexpr int Warps = 8, Threads = Warps * 32, UnitWords = 96;

struct OpenArgs {
  const uint4* codes;
  uint4* out;
  int rows;
  int cols;
  half2 s2;
};

__device__ __forceinline__ uint4 scale_eight(uint4 v, half2 s2) {
  const half2 r0 = __hmul2(*reinterpret_cast<const half2*>(&v.x), s2);
  const half2 r1 = __hmul2(*reinterpret_cast<const half2*>(&v.y), s2);
  const half2 r2 = __hmul2(*reinterpret_cast<const half2*>(&v.z), s2);
  const half2 r3 = __hmul2(*reinterpret_cast<const half2*>(&v.w), s2);
  return make_uint4(*reinterpret_cast<const unsigned*>(&r0), *reinterpret_cast<const unsigned*>(&r1),
                    *reinterpret_cast<const unsigned*>(&r2), *reinterpret_cast<const unsigned*>(&r3));
}

// Layout 0: Standard [rows/8][cols/128][3][32] of uint4 -> row-major [rows][cols] FP16.
// Shared-memory tile [Warps][8][17] uint4 gives 100% coalesced reads and 100% coalesced stores with 0 bank conflicts.
__global__ void __launch_bounds__(Threads, 4) open_standard(const OpenArgs a) {
  __shared__ uint4 tile[Warps][8][17];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int units_k = a.cols >> 7;
  const int total_units = (a.rows >> 3) * units_k;
  const int stride_u4 = a.cols >> 3;
  const int line = (lane & 3) + ((lane >> 4) << 2);
  const int group = (lane >> 2) & 3;
  const int r_off = lane >> 4, c_off = lane & 15;
  for (int u = int(blockIdx.x) * Warps + warp; u < total_units; u += int(gridDim.x) * Warps) {
    const uint4* const src = a.codes + size_t(u) * UnitWords + lane;
    const uint4 w0 = __ldcs(src);
    const uint4 w1 = __ldcs(src + 32);
    const uint4 w2 = __ldcs(src + 64);
    tile[warp][line][0 + group] = scale_eight(twelve::open(w0.x, w0.y, w0.z), a.s2);
    tile[warp][line][4 + group] = scale_eight(twelve::open(w0.w, w1.x, w1.y), a.s2);
    tile[warp][line][8 + group] = scale_eight(twelve::open(w1.z, w1.w, w2.x), a.s2);
    tile[warp][line][12 + group] = scale_eight(twelve::open(w2.y, w2.z, w2.w), a.s2);
    __syncwarp();
    const int strip = u / units_k, unit_k = u - strip * units_k;
    const size_t base = size_t(strip * 8) * stride_u4 + size_t(unit_k) * 16 + c_off;
#pragma unroll
    for (int r0 = 0; r0 < 8; r0 += 2) {
      a.out[base + size_t(r0 + r_off) * stride_u4] = tile[warp][r0 + r_off][c_off];
    }
    __syncwarp();
  }
}

// Layout 1: SharedUp [64][4][4][3][32] of uint4 -> row-major [512][2048] FP16.
__global__ void __launch_bounds__(Threads, 4) open_shared_up(const OpenArgs a) {
  __shared__ uint4 tile[Warps][8][17];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int line = (lane & 3) + ((lane >> 4) << 2);
  const int group = (lane >> 2) & 3;
  const int r_off = lane >> 4, c_off = lane & 15;
  for (int idx = int(blockIdx.x) * Warps + warp; idx < 64 * 4 * 4; idx += int(gridDim.x) * Warps) {
    const uint4* const src = a.codes + size_t(idx) * UnitWords + lane;
    const uint4 w0 = __ldcs(src);
    const uint4 w1 = __ldcs(src + 32);
    const uint4 w2 = __ldcs(src + 64);
    tile[warp][line][group * 4 + 0] = scale_eight(twelve::open(w0.x, w0.y, w0.z), a.s2);
    tile[warp][line][group * 4 + 1] = scale_eight(twelve::open(w0.w, w1.x, w1.y), a.s2);
    tile[warp][line][group * 4 + 2] = scale_eight(twelve::open(w1.z, w1.w, w2.x), a.s2);
    tile[warp][line][group * 4 + 3] = scale_eight(twelve::open(w2.y, w2.z, w2.w), a.s2);
    __syncwarp();
    const int col_strip = idx >> 4, warp4 = (idx >> 2) & 3, u = idx & 3;
    const int piece = warp4 * 4 + (c_off >> 2);
    const int col8 = piece * 16 + u * 4 + (c_off & 3);
    const size_t base = size_t(col_strip * 8) * 256 + col8;
#pragma unroll
    for (int r0 = 0; r0 < 8; r0 += 2) {
      a.out[base + size_t(r0 + r_off) * 256] = tile[warp][r0 + r_off][c_off];
    }
    __syncwarp();
  }
}

// Layout 2: SharedDown [64][16][3][32] of uint4 -> row-major [2048][512] FP16.
__global__ void __launch_bounds__(Threads, 4) open_shared_down(const OpenArgs a) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int line = (lane & 3) + ((lane >> 4) << 2);
  const int group = (lane >> 2) & 3;
  for (int idx = int(blockIdx.x) * Warps + warp; idx < 64 * 16; idx += int(gridDim.x) * Warps) {
    const uint4* const src = a.codes + size_t(idx) * UnitWords + lane;
    const uint4 w0 = __ldcs(src);
    const uint4 w1 = __ldcs(src + 32);
    const uint4 w2 = __ldcs(src + 64);
    const int panel = idx >> 4, w_idx = idx & 15;
    const size_t row_base = size_t(panel * 32 + group * 8 + line) * 64 + w_idx;
    a.out[row_base + 0 * 16] = scale_eight(twelve::open(w0.x, w0.y, w0.z), a.s2);
    a.out[row_base + 1 * 16] = scale_eight(twelve::open(w0.w, w1.x, w1.y), a.s2);
    a.out[row_base + 2 * 16] = scale_eight(twelve::open(w1.z, w1.w, w2.x), a.s2);
    a.out[row_base + 3 * 16] = scale_eight(twelve::open(w2.y, w2.z, w2.w), a.s2);
  }
}

Kernels open_kernels(open_standard, open_shared_up, open_shared_down);
}  // namespace

int32_t state_qwen_open_twelve(const state_qwen_open_twelve_t* d, void* queue) {
  if (d->rows < 256 || d->rows > 12352 || d->cols < 256 || d->cols > 8192 || (d->rows & 7) || (d->cols & 127))
    return refuse("state_qwen_open_twelve", "rows must be a multiple of 8 and cols a multiple of 128");
  if (!std::isfinite(d->scale) || d->scale <= 0.f || d->scale > 32768.f) return refuse("state_qwen_open_twelve", "invalid twelve-bit scale");
  if (bad_ptrs(d->codes, d->output)) return refuse("state_qwen_open_twelve", "null or misaligned pointer");
  const OpenArgs args{static_cast<const uint4*>(d->codes), static_cast<uint4*>(d->output), d->rows, d->cols, __half2half2(__float2half_rn(d->scale))};
  if (d->layout == 0) {
    const int units = (d->rows >> 3) * (d->cols >> 7);
    const int blocks = (units + Warps - 1) / Warps;
    return launch("state_qwen_open_twelve", open_standard, dim3(blocks < 320 ? blocks : 320), Threads, args, queue);
  }
  if (d->layout == 1) {
    if (d->rows != 512 || d->cols != 2048) return refuse("state_qwen_open_twelve", "shared_up requires 512x2048");
    return launch("state_qwen_open_twelve", open_shared_up, dim3(128), Threads, args, queue);
  }
  if (d->layout == 2) {
    if (d->rows != 2048 || d->cols != 512) return refuse("state_qwen_open_twelve", "shared_down requires 2048x512");
    return launch("state_qwen_open_twelve", open_shared_down, dim3(128), Threads, args, queue);
  }
  return refuse("state_qwen_open_twelve", "unknown layout");
}
