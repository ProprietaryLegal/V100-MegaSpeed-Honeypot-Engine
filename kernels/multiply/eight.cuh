// SPDX-License-Identifier: Apache-2.0
// Both the joined walk and the prompt transpose consume the same 32
// adjacent weights. Each set of 128 within one source row has one S.
#pragma once
#include "../common/warp.cuh"
#include "strip_order.cuh"
#include <cuda_fp16.h>
#include <cstdint>

namespace honeypot::strips {
template<class Door>
inline bool eight(const Door& d) {
  if constexpr (requires { d.eight; }) return d.eight == 1;
  else return false;  // the attention split is always fp12
}

namespace w8 {
template<int First>
__host__ __device__ __forceinline__ uint32_t pair(uint32_t bytes, half2 s) {
  // 8 + byte / 128 is exact. Subtract the bias before the only rounding.
#ifdef __CUDA_ARCH__
  const half2 q = as_halves(__byte_perm(bytes, 0x4800u, First ? 0x5352 : 0x5150));  // three steps in all: taken apart into two halves they were five
  return as_bits(__hmul2(__hsub2(q, __float2half2_rn(9.f)), s));
#else
  const unsigned x = bytes >> (8 * First);
  const unsigned v = 0x48004800u | (x & 255u) | ((x & 0xff00u) << 8);
  const half2 q = __half2_raw{uint16_t(v), uint16_t(v >> 16)};
  const __half2_raw y = __hmul2(__hsub2(q, __float2half2_rn(9.f)), s);
  return uint32_t(y.x) | (uint32_t(y.y) << 16);
#endif
}

__host__ __device__ __forceinline__ uint4 open(uint32_t a, uint32_t b, half2 s) {
  return make_uint4(pair<0>(a,s), pair<2>(a,s), pair<0>(b,s), pair<2>(b,s));
}

struct Weights { uint4 a, b, c, d; };

__host__ __device__ __forceinline__ Weights read(const uint4* base, int strip, int width, int unit, int lane, int input) {
  const auto* first = base + eight_at(strip, width);
  const auto* p = first + unit * 64 + lane;
  const auto* scales = reinterpret_cast<const uint16_t*>(first + (width / 128) * 64);
  const int line = (lane & 3) + 4 * (lane >> 4);
  const uint16_t bits = scales[(input / 128) * 8 + line];
  const half2 s = __half2_raw{bits, bits};
#ifdef __CUDA_ARCH__
  const uint4 x = __ldcs(p), y = __ldcs(p + 32);
#else
  const uint4 x = *p, y = p[32];
#endif
  return {open(x.x, x.y, s), open(x.z, x.w, s), open(y.x, y.y, s), open(y.z, y.w, s)};
}
}  // namespace w8
}  // namespace honeypot::strips
