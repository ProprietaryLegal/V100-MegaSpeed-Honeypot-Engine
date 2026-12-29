// SPDX-License-Identifier: Apache-2.0
// One warp per dot product. Tile width and reduction order are independent of row count.
#pragma once
#include "../common/door.hpp"
#include "../common/warp.cuh"

namespace honeypot::rows {
__device__ inline const half* h(const void* p) { return static_cast<const half*>(p); }
__device__ inline half* h(void* p) { return static_cast<half*>(p); }
__device__ inline const float* f(const void* p) { return static_cast<const float*>(p); }
__device__ inline float* f(void* p) { return static_cast<float*>(p); }
__device__ inline const int* ints(const void* p) { return static_cast<const int*>(p); }
__device__ inline int* ints(void* p) { return static_cast<int*>(p); }
__device__ inline int lane() { return threadIdx.x & 31; }
__device__ inline int warp() { return (blockIdx.x * blockDim.x + threadIdx.x) / 32; }
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float silu(float x) { return x * sigmoid(x); }

template <class X>
__device__ __forceinline__ float dot(const X* x, const half* w, int n) {
  float s = 0;
  for (int i = lane(); i < n; i += 32) s = fmaf(float(x[i]), __half2float(w[i]), s);
  return warp_sum(s);
}

// Read a weight once for a tile of rows. Never change the order of
// products in a lane or the shuffle tree, even on a partial tile.
template <int Tile, class X>
__device__ __forceinline__ void dots(float (&s)[Tile], const X* x, int stride, const half* w, int width, int rows) {
#pragma unroll
  for (int j = 0; j < Tile; ++j) s[j] = 0.f;
  for (int i = lane(); i < width; i += 32) {
    float weight = float(w[i]);
#pragma unroll
    for (int j = 0; j < Tile; ++j) {
      if (Tile == 1 || j < rows) s[j] = fmaf(float(x[j * stride + i]), weight, s[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < Tile; ++j) s[j] = warp_sum(s[j]);
}

// Each thread in a block of 256 contributes one number.
__device__ __forceinline__ float sum(float x) {
  __shared__ float partial[8];
  x = warp_sum(x);
  if (lane() == 0) partial[threadIdx.x / 32] = x;
  __syncthreads();
  const float total = warp_sum(lane() < 8 ? partial[lane()] : 0.f);
  __syncthreads();
  return total;
}
}  // namespace honeypot::rows
