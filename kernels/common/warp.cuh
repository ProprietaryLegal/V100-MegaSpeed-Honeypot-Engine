// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/common/sm70_common.cuh.
//
// What the 32 threads of a warp do together, and halves in pairs.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace honeypot {

__device__ __forceinline__ half2 as_halves(uint32_t bits) { return *reinterpret_cast<const half2*>(&bits); }
__device__ __forceinline__ uint32_t as_bits(half2 pair) { return *reinterpret_cast<const uint32_t*>(&pair); }
__device__ __forceinline__ float2 as_floats(uint32_t bits) { return __half22float2(as_halves(bits)); }

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) value += __shfl_xor_sync(~0u, value, mask);
  return value;
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(~0u, value, mask));
  return value;
}

}  // namespace honeypot
