// SPDX-License-Identifier: Apache-2.0
// PLI Labs. What the products of long prompts share: sixteen bytes at a time, and where they lie in a block's memory.
#pragma once

#include "tensor.cuh"
#include "warp.cuh"

namespace honeypot::lines {

__device__ __forceinline__ uint4 eight(const half* p) { return *reinterpret_cast<const uint4*>(p); }

// Eight numbers beside each other.
struct Eight {
  float v[8];
  __device__ __forceinline__ float& operator[](int i) { return v[i]; }
  __device__ __forceinline__ float operator[](int i) const { return v[i]; }
};
__device__ __forceinline__ Eight open(uint4 bits) {
  const float2 a = as_floats(bits.x), b = as_floats(bits.y), c = as_floats(bits.z), d = as_floats(bits.w);
  return {{a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y}};
}
__device__ __forceinline__ uint4 close(const Eight& e) {
  const auto two = [](float x, float y) { return as_bits(__floats2half2_rn(x, y)); };
  return make_uint4(two(e[0], e[1]), two(e[2], e[3]), two(e[4], e[5]), two(e[6], e[7]));
}
__device__ __forceinline__ Eight take(const float* p) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  return {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
}
__device__ __forceinline__ void put(float* p, const Eight& e) {
  reinterpret_cast<float4*>(p)[0] = make_float4(e[0], e[1], e[2], e[3]);
  reinterpret_cast<float4*>(p)[1] = make_float4(e[4], e[5], e[6], e[7]);
}

// Where the k-th sixteen bytes of a line of 64 lie: eight threads beside each other read four lines of two groups, each in a bank of its own.
__device__ __forceinline__ int spot(int line, int k) { return 4 * line + (k ^ ((line >> 1) & 1) ^ ((line >> 2) & 2)); }

// A thread ends with columns 8 g + 2 q + {0, 1, 4, 5} of a tile. So that two tiles beside each other give it eight neighbours,
// line 64 X + 32 j + 8 g + 4 b + 2 q + a of a block holds column 64 X + 16 g + 8 q + 4 j + 2 b + a of the matrix.
__device__ __forceinline__ int column_of(int line) {
  return (line & 64) | (line & 24) << 1 | (line & 2) << 2 | (line & 32) >> 3 | (line & 4) >> 1 | (line & 1);
}
// The first of a thread's eight, within the 64.
__device__ __forceinline__ int column_of(const Seat& seat) { return seat.group * 16 + (seat.column & 2) * 4; }
// Its eight numbers in the upper and in the lower one of its two rows.
__device__ __forceinline__ Eight upper(const Tile& l, const Tile& m) { return {{l.v0, l.v1, l.v4, l.v5, m.v0, m.v1, m.v4, m.v5}}; }
__device__ __forceinline__ Eight lower(const Tile& l, const Tile& m) { return {{l.v2, l.v3, l.v6, l.v7, m.v2, m.v3, m.v6, m.v7}}; }

}  // namespace honeypot::lines
