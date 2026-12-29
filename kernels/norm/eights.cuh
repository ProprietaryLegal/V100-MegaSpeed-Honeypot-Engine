// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/norm_quant/rmsnorm.cu and common/sm70_common.cuh.
//
// The parts of an RMS norm, eight halves of a row at a time.
#pragma once

#include "../common/threads.cuh"
#include "../common/warp.cuh"

namespace honeypot {

__device__ __forceinline__ float squares(uint4 x) {
  const float2 a = as_floats(x.x), b = as_floats(x.y), c = as_floats(x.z), d = as_floats(x.w);
  float sum = fmaf(a.x, a.x, a.y * a.y);
  sum = fmaf(b.x, b.x, sum);
  sum = fmaf(b.y, b.y, sum);
  sum = fmaf(c.x, c.x, sum);
  sum = fmaf(c.y, c.y, sum);
  sum = fmaf(d.x, d.x, sum);
  return fmaf(d.y, d.y, sum);
}

// The sum over a block, known to all its threads. `room` serves for one sum a kernel, so one barrier is enough.
__device__ __forceinline__ float block_sum(float value, float (&room)[Threads / 32]) {
  value = warp_sum(value);
  if ((threadIdx.x & 31) == 0) room[threadIdx.x >> 5] = value;
  __syncthreads();
  float total = room[threadIdx.x & 7];
#pragma unroll
  for (int mask = 4; mask > 0; mask >>= 1) total += __shfl_xor_sync(~0u, total, mask);
  return total;
}

// What a row is multiplied by, from the sum of its squares.
__device__ __forceinline__ float to_unit(float sum, int width, float eps) { return rsqrtf(sum / float(width) + eps); }

// Gemma: the weight counts as 1 + w.
template <bool Gemma>
__device__ __forceinline__ uint4 times(uint4 x, uint4 weight, float by) {
  const auto pair = [by](uint32_t x, uint32_t w) {
    const float2 a = as_floats(x), b = as_floats(w);
    return as_bits(__floats2half2_rn(a.x * by * (Gemma ? 1.f + b.x : b.x), a.y * by * (Gemma ? 1.f + b.y : b.y)));
  };
  return make_uint4(pair(x.x, weight.x), pair(x.y, weight.y), pair(x.z, weight.z), pair(x.w, weight.w));
}

__device__ __forceinline__ uint4 plus(uint4 x, uint4 y) {
  const auto pair = [](uint32_t x, uint32_t y) {
    const float2 a = as_floats(x), b = as_floats(y);
    return as_bits(__floats2half2_rn(a.x + b.x, a.y + b.y));
  };
  return make_uint4(pair(x.x, y.x), pair(x.y, y.y), pair(x.z, y.z), pair(x.w, y.w));
}

}  // namespace honeypot
