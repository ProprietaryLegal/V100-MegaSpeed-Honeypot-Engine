// SPDX-License-Identifier: Apache-2.0
// A place is a (physical slot, local KV head) pair. Each 16-token page
// contains whole Ink slabs for either one or two local heads.
#pragma once

#include "../common/ink_kv8.cuh"

namespace honeypot::muse_ink {

// The warp that normalized the head holds four consecutive halves per lane.
template <ink::kv8::Kind Kind>
__device__ __forceinline__ void store(void* to, size_t at, uint2 raw) {
  using namespace ink::kv8;
  const int lane = at % 32;
  const int64_t place = at / 32;
  auto* base = static_cast<unsigned char*>(to);
  const float2 x = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
  const float2 y = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
  float lo = fminf(fminf(x.x, x.y), fminf(y.x, y.y));
  float hi = fmaxf(fmaxf(x.x, x.y), fmaxf(y.x, y.y));
  float check = (x.x + x.y + y.x + y.y) * 0.f;
#pragma unroll
  for (int d = 4; d; d >>= 1) {
    lo = fminf(lo, __shfl_xor_sync(~0u, lo, d));
    hi = fmaxf(hi, __shfl_xor_sync(~0u, hi, d));
    check += __shfl_xor_sync(~0u, check, d);
  }
  const Scale g = scale_of(lo, hi, check);
  reinterpret_cast<uint32_t*>(base + codes_at(Kind, place, lane / 4))[lane % 4] = word(g, x.x, x.y, y.x, y.y);
  if (lane % 8 == 0) reinterpret_cast<uint32_t*>(base + scales_at(place))[lane / 8] = g.word;
}

// Keep the same index in eights as the FP16 inner loop. Byte offsets in
// the whole pool are 64 bit, even when each individual index fits in 32.
template <ink::kv8::Kind Kind>
__device__ __forceinline__ uint4 read(const void* from, int at) {
  using namespace ink::kv8;
  const auto* base = static_cast<const unsigned char*>(from);
  const int place = at / 16, piece = at % 16 / 2;
  const uint2 codes = __ldcs(reinterpret_cast<const uint2*>(base + codes_at(Kind, place, piece)) + at % 2);
  const uint32_t scale = __ldcs(reinterpret_cast<const uint32_t*>(base + scales_at(place)) + piece / 2);
  const uint2 lo = open(codes.x, scale), hi = open(codes.y, scale);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

}  // namespace honeypot::muse_ink
