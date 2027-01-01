// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41ask6/chain.cuh. Shared by latent_ask and the compressors of keys.
// Chains of tensor-core steps in the order of cuBLASLt's FP16 multiplies: four places of K a step, in rising order.
#pragma once
#include <cuda_fp16.h>

namespace {
constexpr int Step = 4, Load = 8;

__device__ __forceinline__ void mma(float (&c)[8], uint2 a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
// Where a lane's pair j of sums lies in its 8 x 8 product: this row, columns at + 0 and at + 1.
__device__ __forceinline__ int pair_row(int lane, int j) { return (lane & 1) + 2 * (j & 1) + 4 * (lane >> 4); }
__device__ __forceinline__ int pair_col(int lane, int j) { return (lane & 2) + 4 * (j >> 1); }

// One chain: `places` of K from `a` (this lane's row) and `b` (its column), Load of them on their way at a time.
template <int Places>
__device__ __forceinline__ void chain(float (&c)[8], const half* a, const half* b) {
  constexpr int Ahead = 4;  // loads of eight places in flight
  static_assert(Places % (Ahead * Load) == 0);
#pragma unroll 1
  for (int k = 0; k < Places; k += Ahead * Load) {
    uint4 p[Ahead], q[Ahead];
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      p[i] = __ldg(reinterpret_cast<const uint4*>(a + k) + i);
      q[i] = __ldg(reinterpret_cast<const uint4*>(b + k) + i);
    }
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      mma(c, make_uint2(p[i].x, p[i].y), make_uint2(q[i].x, q[i].y));
      mma(c, make_uint2(p[i].z, p[i].w), make_uint2(q[i].z, q[i].w));
    }
  }
}

// Pipelined chain: double-buffers 16 places (Ahead=2) and requests activations `a` BEFORE weights `b`.
// Exact same MMA step order (k = 0, 4, 8, ...), bit-for-bit identical to `chain`.
template <int Places>
__device__ __forceinline__ void chain_pipe(float (&c)[8], const half* a, const half* b) {
  constexpr int Ahead = 2;
  static_assert(Places % (Ahead * Load) == 0);
  uint4 pa[Ahead], pb[Ahead], na[Ahead], nb[Ahead];
#pragma unroll
  for (int i = 0; i < Ahead; ++i) pa[i] = __ldg(reinterpret_cast<const uint4*>(a) + i);
#pragma unroll
  for (int i = 0; i < Ahead; ++i) pb[i] = __ldg(reinterpret_cast<const uint4*>(b) + i);
#pragma unroll 1
  for (int k = 0; k < Places; k += Ahead * Load) {
    const int kn = k + Ahead * Load;
    if (kn < Places) {
#pragma unroll
      for (int i = 0; i < Ahead; ++i) na[i] = __ldg(reinterpret_cast<const uint4*>(a + kn) + i);
#pragma unroll
      for (int i = 0; i < Ahead; ++i) nb[i] = __ldg(reinterpret_cast<const uint4*>(b + kn) + i);
    }
#pragma unroll
    for (int i = 0; i < Ahead; ++i) {
      mma(c, make_uint2(pa[i].x, pa[i].y), make_uint2(pb[i].x, pb[i].y));
      mma(c, make_uint2(pa[i].z, pa[i].w), make_uint2(pb[i].z, pb[i].w));
    }
    if (kn < Places) {
#pragma unroll
      for (int i = 0; i < Ahead; ++i) pa[i] = na[i], pb[i] = nb[i];
    }
  }
}

__device__ __forceinline__ float rounded(float v) { return __half2float(__float2half_rn(v)); }
}  // namespace
