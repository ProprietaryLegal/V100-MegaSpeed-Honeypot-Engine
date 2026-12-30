// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/common/sm70_common.cuh.
//
// NVFP4: a value is a code of four bits (E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and a sign) times a scale of eight bits
// (E4M3) that sixteen neighbours share, times one global scale a matrix. Without tables: the bits of a code or of a
// scale, moved to the right place, are a half that is off by a power of two.
#pragma once

#include "warp.cuh"

namespace honeypot {

// A scale times 2^7. Exact for all of them: the largest, 448, gives 57,344, and a half goes to 65,504.
__device__ __forceinline__ half2 scale_pair(uint8_t scale) {
  const uint16_t small = uint16_t((uint32_t(scale) & 0x80u) << 8 | (uint32_t(scale) & 0x7fu) << 7);  // scale / 2^8
  const half value = __hmul(__ushort_as_half(small), __ushort_as_half(0x7800u));                     // times 2^15
  return __halves2half2(value, value);
}

// The same for a scale of a pack, which is not negative and not below the smallest normal number (docs/formats.md): its exponent takes the 15 as a sum. A scale of 0
// comes out as if it were 2^-7, and stands only where all sixteen codes are 0.
__device__ __forceinline__ half2 pack_scale_pair(uint32_t scale) {
  const half value = __ushort_as_half(uint16_t((scale << 7) + 0x3c00u));
  return __halves2half2(value, value);
}

// For any scale that is not negative, also one below the smallest normal number: two steps for both halves together.
__device__ __forceinline__ half2 plain_scale_pair(uint32_t scale) { return __hmul2(as_halves(scale * 0x00800080u), as_halves(0x78007800u)); }

// Eight codes as a panel holds them (values 0 2 4 6 in the low half, 1 3 5 7 in the high one) times scale_pair(): four
// pairs of neighbours. A code's bits give E2M1 / 2^14, so with the scale's 2^7 what comes out is too small by 2^7,
// exact, and the caller puts that into the global scale: see Undone.
__device__ __forceinline__ void values_of_panel(uint32_t codes, half2 scale, half2& v01, half2& v23, half2& v45, half2& v67) {
  constexpr uint32_t Sign = 0x80008000u, Rest = 0x0e000e00u;
  v01 = __hmul2(as_halves((codes << 12 & Sign) | (codes << 9 & Rest)), scale);
  v23 = __hmul2(as_halves((codes << 8 & Sign) | (codes << 5 & Rest)), scale);
  v45 = __hmul2(as_halves((codes << 4 & Sign) | (codes << 1 & Rest)), scale);
  v67 = __hmul2(as_halves((codes & Sign) | (codes >> 3 & Rest)), scale);
}
constexpr float Undone = 128.f;

// The same eight values with fewer steps: the high bytes of all of them first, then each to its half.
__device__ __forceinline__ uint4 eight_of_panel(uint32_t codes, half2 scale) {
  constexpr uint32_t Sign = 0x80808080u, Rest = 0x0e0e0e0eu;
  const uint32_t even = (codes << 4 & Sign) | (codes << 1 & Rest), odd = (codes & Sign) | (codes >> 3 & Rest);
  const auto times = [&](uint32_t bits) { return as_bits(__hmul2(as_halves(bits), scale)); };
  return make_uint4(times(__byte_perm(even, 0u, 0x2404u)), times(__byte_perm(odd, 0u, 0x2404u)), times(even & 0xff00ff00u), times(odd & 0xff00ff00u));
}

// The scales of a matrix with bases can be told from its codes (docs/formats.md, "Bases"). This sum over the eight words that a lane has of four neighbouring groups ends in sixteen bits, its top
// ones, that are four numbers from 0 to 15, the first group's on top. The byte of a group's scale is its number more than the base of its lane.
__device__ __forceinline__ uint32_t mix_of_four(uint2 a, uint2 b, uint2 c, uint2 d) {
  return a.x * 0x9e3779b1u + a.y * 0x85ebca77u + b.x * 0xc2b2ae3du + b.y * 0x27d4eb2fu + c.x * 0x165667b1u + c.y * 0xd6e8feb9u + d.x * 0xa0761d65u + d.y * 0xe7037ed1u;
}
// The base as the next one wants it, once for all groups of a lane.
__device__ __forceinline__ uint32_t ready_base(uint32_t base) { return (base << 7) + 0x3c00u; }
// What pack_scale_pair() makes of the scale of group g, 0 to 3, of the four.
__device__ __forceinline__ half2 scale_of_mix(uint32_t mix, int g, uint32_t ready) {
  const half value = __ushort_as_half(uint16_t((mix >> 21 - 4 * g & 0x780u) + ready));
  return __halves2half2(value, value);
}

// One code as FP32, exact.
__device__ __forceinline__ float value_of_code(uint32_t code) {
  const uint16_t small = uint16_t((code & 8u) << 12 | (code & 7u) << 9);
  return __half2float(__hmul(__ushort_as_half(small), __ushort_as_half(0x7400u)));
}

// One scale as FP32, exact.
__device__ __forceinline__ float value_of_scale(uint8_t scale) {
  const uint16_t small = uint16_t((uint32_t(scale) & 0x80u) << 8 | (uint32_t(scale) & 0x7fu) << 7);
  return __half2float(__hmul(__ushort_as_half(small), __ushort_as_half(0x5c00u)));
}

}  // namespace honeypot
