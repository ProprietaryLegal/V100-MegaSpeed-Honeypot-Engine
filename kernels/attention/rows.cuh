// SPDX-License-Identifier: Apache-2.0
// What all attention programs do with a head's 128 values of one row: norm and turn them, take the softmax of its scores.
#pragma once

#include "tiles.cuh"

#include <cfloat>
#include <cmath>

namespace honeypot {

constexpr int Page = 16;    // rows
constexpr int Back = 2048;  // keys a row sees in a window, itself among them

// A score becomes a power of two.
constexpr float Log2OfE = 1.4426950408889634f;

// A warp norms the 128 values of one head to mean square 1 and turns them by their position: pairs are 64 apart.
template <bool Turn>
__device__ __forceinline__ uint2 norm_and_turn(uint2 bits, const float* angles, float eps) {
  const int lane = threadIdx.x & 31;
  const float2 low = as_floats(bits.x), high = as_floats(bits.y);
  float x[] = {low.x, low.y, high.x, high.y};
  float squares = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) squares = fmaf(x[j], x[j], squares);
  const float by = rsqrtf(warp_sum(squares) * (1.f / Head) + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] *= by;
  if constexpr (Turn) {
    const int at = (lane & 15) * 4;
    const float4 c = __ldg(reinterpret_cast<const float4*>(angles + at));
    const float4 s = __ldg(reinterpret_cast<const float4*>(angles + at + Head / 2));
    const float cosine[] = {c.x, c.y, c.z, c.w}, sine[] = {s.x, s.y, s.z, s.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float other = __shfl_xor_sync(~0u, x[j], 16);
      x[j] = fmaf(x[j], cosine[j], (lane < 16 ? -other : other) * sine[j]);
    }
  }
  return make_uint2(as_bits(__floats2half2_rn(x[0], x[1])), as_bits(__floats2half2_rn(x[2], x[3])));
}

// One head of K and V of a row, as they are kept: K normed and turned.
struct Kept {
  uint2 key, value;
};

// A warp makes them. A value that is infinite or no number would reach even rows that do not see this one: their weight
// for it is 0, and 0 times infinity is no number. So the key says it, to those who see it, and the values are 0.
template <bool Turn>
__device__ __forceinline__ Kept kept(uint2 k, uint2 v, const float* angles, float eps) {
  const Kept all{norm_and_turn<Turn>(k, angles, eps), v};
  // Such a half has all bits of the exponent: with one more there, the sign comes on.
  const auto wrong = [](uint32_t two) { return ((two & 0x7c007c00u) + 0x04000400u) & 0x80008000u; };
  return __any_sync(~0u, wrong(v.x) | wrong(v.y)) ? Kept{make_uint2(~0u, ~0u), uint2{}} : all;
}

// A page table says -1 where a chat has no page. If somebody looks there all the same, the row's key is that number, which as
// two halves is none: whoever sees the row says so. The page of a row that nobody looks at is, as two halves, zeros.
constexpr int Nobody = int(0x80008000u);
__device__ __forceinline__ uint4 key_without_page(int page) { return make_uint4(page, page, page, page); }

// Where eight neighbouring halves of a row lie in shared memory. Eight threads read four rows each of two groups
// together: other banks.
__device__ __forceinline__ int staggered_eights(int row, int eight) {
  return row * 16 + (eight ^ (row & 3) ^ ((row & 8) >> 1));
}

// The softmax of a row while its tiles pass by: weights relative to the largest score so far.
struct Softmax {
  float peak = -FLT_MAX, sum = 0.f;

  // The largest score of the next tile, over the eight threads that hold the row; gives the factor for all that was
  // summed before.
  __device__ __forceinline__ float raise(float score) {
    const float higher = fmaxf(peak, row_max(score)), before = exp2_fast(peak - higher);
    peak = higher;
    return before;
  }
  // The weights of four scores, written as halves; gives their sum. The values are multiplied by weights in half
  // precision, so those are the ones that are summed.
  __device__ __forceinline__ float weigh(float x, float y, float z, float w, half* weights) const {
    const half2 low = __floats2half2_rn(exp2_fast(x - peak), exp2_fast(y - peak));
    const half2 high = __floats2half2_rn(exp2_fast(z - peak), exp2_fast(w - peak));
    *reinterpret_cast<half2*>(weights) = low;
    *reinterpret_cast<half2*>(weights + 4) = high;
    const float2 a = __half22float2(low), b = __half22float2(high);
    return (a.x + a.y) + (b.x + b.y);
  }
  __device__ __forceinline__ void add(float before, float weights) { sum = sum * before + row_sum(weights); }

  // All of that for a tile of 32 keys: four scores of the row in each of eight threads.
  __device__ __forceinline__ float take(float x, float y, float z, float w, half* weights) {
    const float before = raise(fmaxf(fmaxf(x, y), fmaxf(z, w)));
    add(before, weigh(x, y, z, w, weights));
    return before;
  }
};

}  // namespace honeypot
