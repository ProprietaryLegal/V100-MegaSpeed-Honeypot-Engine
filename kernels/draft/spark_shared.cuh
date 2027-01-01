// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41draft5/shared.h. Changed for Honeypot.
// What two or more of the drafter's kernels do alike.
#pragma once
#include "../common/settle.cuh"
#include "spark_card.cuh"

constexpr int Cards = 4, Hidden = 5120, Rows = 5, Heads = 16, KeyDim = 512, Context = 128, Inner = 576;  // of the drafter; Rows: a round's guesses
constexpr float NormEps = 1.0e-20f;

__device__ __forceinline__ float2 halves(uint32_t bits) {
  return make_float2(__half2float(__ushort_as_half(uint16_t(bits))), __half2float(__ushort_as_half(uint16_t(bits >> 16))));
}
__device__ __forceinline__ uint32_t rounded(float2 v) {
  return uint32_t(__half_as_ushort(__float2half_rn(v.x))) | uint32_t(__half_as_ushort(__float2half_rn(v.y))) << 16;
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = __fadd_rn(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
__device__ __forceinline__ float warp_most(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, i));
  return x;
}
using honeypot::settle::fold;

__device__ __forceinline__ float2 rotate(float2 v, float c, float s) {
  return make_float2(__fsub_rn(__fmul_rn(v.x, c), __fmul_rn(v.y, s)), __fadd_rn(__fmul_rn(v.x, s), __fmul_rn(v.y, c)));
}
// The E4M3 round trip of keys and answers: the group's largest value fixes a power of two, and adding and taking away a power of two with the step's size
// rounds to the step, ties to even. Nothing clips.
__device__ __forceinline__ int trip_exponent(float most) {
  return ((__float_as_int(__fmul_rn(fmaxf(most, 1.0e-4f), 1.0f / 448.0f)) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x), bias = __int_as_float(max(__float_as_int(a) & 0x7f800000, lowest) + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}

// A matrix of FP8 as draft_pack.pack_dense8 lays it: [tile of 32 outputs][16 inputs][lane 32] x 16 codes, and a scale byte for each 32 x 32 block. A code
// becomes FP16 by moving its bits, its value times 2^-8; the block's scale is a power of two and moves the FP32 sum instead.
struct Dense {
  const uint4* codes;
  const uint8_t* scale;
};
// Bytes 0 and 2 hold one pair of neighbouring inputs, bytes 1 and 3 the next one.
__device__ __forceinline__ void pairs(uint32_t w, uint32_t& lo, uint32_t& hi) {
  lo = ((w & 0x007f007fu) << 7) | ((w << 8) & 0x80008000u);
  hi = ((w & 0x7f007f00u) >> 1) | (w & 0x80008000u);
}
__device__ __forceinline__ float two_to(int e) { return __uint_as_float(uint32_t(127 + e) << 23); }

// The routed experts' matrices are of E2M1, four bits a weight, and an E8M0 scale for 32 inputs (docs/formats.md: bytes 99 to 128). Eight weights are the high
// bytes of eight FP16, inputs in pairs: their values times 2^-14. The scale's own bits, moved, are its value times 2^14.
__device__ __forceinline__ void spread(uint32_t q, uint32_t* out) {
  const uint32_t evens = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0e0e0e0eu), odds = (q & 0x80808080u) | ((q >> 3) & 0x0e0e0e0eu);
  out[0] = __byte_perm(evens, 0, 0x2404), out[1] = __byte_perm(odds, 0, 0x2404);
  out[2] = __byte_perm(evens, 0, 0x3414), out[3] = __byte_perm(odds, 0, 0x3414);
}
__device__ __forceinline__ uint32_t power(uint8_t scale) { return ((uint32_t(scale) - 98u) << 10) * 0x10001u; }
// c += the sixteen inputs x0, x1 of the lane's row times its sixteen weights.
__device__ __forceinline__ void sixteen(float (&c)[8], uint4 x0, uint4 x1, uint2 q, uint32_t scale) {
  uint32_t v[8];
  spread(q.x, v), spread(q.y, v + 4);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = times(v[i], scale);
  MMA(c, x0.x, x0.y, v[0], v[1]);
  MMA(c, x0.z, x0.w, v[2], v[3]);
  MMA(c, x1.x, x1.y, v[4], v[5]);
  MMA(c, x1.z, x1.w, v[6], v[7]);
}
// Where a register of the eight sums stands: its row of eight, and its pair of the 32 columns.
__device__ __forceinline__ int row_of(int lane, int i) { return (lane & 1) + (i & 2) + (lane >> 4) * 4; }
__device__ __forceinline__ int pair_of(int lane, int i) { return (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2; }

// The step that balances a mix: twenty rounds over a 4 x 4 grid of lanes, rows and columns in turn to sum 1. Lane = 4 * source + output; lanes 16 to 31 do
// the same. `v`: the lane's weight before.
__device__ __forceinline__ float balanced(float v) {
  constexpr float Eps = 1.0e-6f;
  float top = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
  top = fmaxf(top, __shfl_xor_sync(~0u, top, 2));
  v = exponential(__fsub_rn(v, top));
  auto across = [](float x, int bit) {
    x = __fadd_rn(x, __shfl_xor_sync(~0u, x, bit));
    return __fadd_rn(x, __shfl_xor_sync(~0u, x, bit * 2));
  };
  v = __fadd_rn(div_full(v, across(v, 1)), Eps);
  v = div_full(v, __fadd_rn(across(v, 4), Eps));
#pragma unroll 1
  for (int i = 1; i < 20; ++i) {
    v = div_full(v, __fadd_rn(across(v, 1), Eps));
    v = div_full(v, __fadd_rn(across(v, 4), Eps));
  }
  return v;
}
// What the settle before this launch left to be done: the rows' next weights, from the partial sums of 80 strips. A warp a row, in a block of its own.
__device__ __forceinline__ void weigh_row(const honeypot::streams::Late& a, int row) {
  namespace streams = honeypot::streams;
  constexpr float Eps = 1.0e-6f;
  constexpr int Used = 7;  // fours of a strip's sums: 24 products and the streams' squares
  const int lane = threadIdx.x & 31;
  float v[32] = {};
#pragma unroll
  for (int i = 0; i < 3; ++i) {  // the strips 32 and 64 further first, then the warp's
    const bool there = lane + i * 32 < streams::Strips;
    const float4* const at = reinterpret_cast<const float4*>(a.sums + (row * streams::Strips + (there ? lane + i * 32 : 0)) * streams::Sums);
#pragma unroll
    for (int k = 0; k < Used; ++k) {
      const float4 x = __ldg(at + k);
      const float one[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (there) v[k * 4 + j] = i ? __fadd_rn(v[k * 4 + j], one[j]) : one[j];
    }
  }
  const float sum = fold(v);  // lane k has sum k
  const auto of = [&](int k) { return __shfl_sync(~0u, sum, k); };
  const float inv = rsqrt_ftz(__fadd_rn(div_full(of(24), float(4 * Hidden)), NormEps));
  const streams::Half next(a.half);
  const auto mixed = [&](float m, int k, int s) { return __fadd_rn(__fmul_rn(__fmul_rn(m, inv), __ldg(next.scale + s)), __ldg(next.base + k)); };
  const auto sigmoid = [](float x) { return div_full(1.f, __fadd_rn(1.f, exponential(-x))); };
  const int id = lane & 15, side = lane & 3;
  const float before = sigmoid(mixed(sum, side, 0)), after = sigmoid(mixed(of(4 + side), 4 + side, 1)), turn = balanced(mixed(of(8 + id), 8 + id, 2));
  if (lane < 4) a.pre[row * 4 + lane] = __fadd_rn(before, Eps), a.mix[row * streams::Mix + lane] = 2.f * after;
  if (lane < 16) a.mix[row * streams::Mix + 4 + lane] = turn;
}
__device__ __forceinline__ void weigh(const honeypot::streams::Late& a) {
  const int row = threadIdx.x >> 5;
  if (row < a.rows) weigh_row(a, row);
}
__device__ __forceinline__ void weigh_many(const honeypot::streams::Late& a) {
  const int warps = blockDim.x >> 5;
#pragma unroll 1
  for (int row = threadIdx.x >> 5; row < a.rows; row += warps) weigh_row(a, row);
}
