// SPDX-License-Identifier: Apache-2.0
// BF16 rounding and activation adapted and changed by PLI Labs; whose work it goes back to: README.md, Credits.
//
// The gate of the drafter's MLP: SiLU(gate) times up, every step rounded to BF16 as in its training. Both come divided by 32.
#pragma once

#include "shared.cuh"

namespace honeypot::drafting {

__device__ __forceinline__ float bf(float x) {
  const unsigned bits = __float_as_uint(x);
  return __uint_as_float((bits + 32767u + ((bits >> 16) & 1u)) & 0xffff0000u);
}

__device__ __forceinline__ float activation(float gate, float up) {
  const float g = bf(gate * 32.f);
  return bf(bf(g / (1.f + __expf(-g))) * bf(up * 32.f));
}

// Eight of them, side by side.
struct Eight {
  float y[8];

  __device__ __forceinline__ Eight() {}
  __device__ __forceinline__ Eight(uint4 gate, uint4 up) {
    pair(0, gate.x, up.x);
    pair(2, gate.y, up.y);
    pair(4, gate.z, up.z);
    pair(6, gate.w, up.w);
  }
  __device__ __forceinline__ void pair(int i, uint32_t gates, uint32_t ups) {
    const float2 g = as_floats(gates), u = as_floats(ups);
    y[i] = activation(g.x, u.x);
    y[i + 1] = activation(g.y, u.y);
  }
  __device__ __forceinline__ float peak() const {
    float most = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) most = fmaxf(most, fabsf(y[i]));
    return most;
  }
  // As halves, times `by`.
  __device__ __forceinline__ uint4 halves(float by) const {
    const auto two = [&](int i) { return as_bits(__floats2half2_rn(y[i] * by, y[i + 1] * by)); };
    return make_uint4(two(0), two(2), two(4), two(6));
  }
};

// The same for all rows, where nobody sees a whole one: 1 / 256. An activation has eight bits, so all from 1 / 128 to 16 million stay exact, and what lies below is
// off by less than a hundred thousandth.
__device__ __forceinline__ float held(float y) { return fminf(fmaxf(y * (1.f / 256.f), -65504.f), 65504.f); }

// The power of two that brings a row whose largest activation is `peak` into the range of a half.
__device__ __forceinline__ float scale_for(float peak) {
  return __uint_as_float((__float_as_uint(fmaxf(peak / 32752.f, 1.f)) + 8388607u) & 0x7f800000u);
}

}  // namespace honeypot::drafting
