// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../state/rows.cuh"
#include "../include/experts_doors.h"

namespace honeypot::nano::expert {
using namespace rows;

__device__ inline float activate(float x) {
  float z = 16.f * tanhf(fmaxf(x, 0.f) / 16.f);
  return z * z;
}

__device__ inline float gate_score(experts_choose_ten_t a, int row, int e) {
  float sum = 0;
#pragma unroll 8
  for (int k = lane(); k < 3072; k += 32)
    sum = fmaf(float(h(a.gate)[e * 3072 + k]), float(h(a.shortcut)[row * 3072 + k]), sum);
  return sigmoid(honeypot::warp_sum(sum));
}

// All eight E2M1 magnitudes have zero low bytes in binary16. Select
// the two high bytes in one permutation, then restore the signs.
__device__ inline float2 unpack(unsigned pair) {
  unsigned high = __byte_perm(0x3e3c3800, 0x46444240, pair & 0x77);
  unsigned signs = ((pair & 8) << 12) | ((pair & 128) << 24);
  return honeypot::as_floats(__byte_perm(high, 0, 0x1404) | signs);
}

// A lane reads a pair of nibbles. Scales belong to groups of 16 pairs
// inside one row. No expert is expanded to a half matrix.
__device__ inline float project(const void* codes, const void* scales, int row, const half* x, int width) {
  const auto* w = static_cast<const uint8_t*>(codes) + row * (width / 2);
  const auto* s = static_cast<const uint8_t*>(scales) + row * (width / 32);
  float result = 0;
  for (int i = lane(); i < width / 2; i += 32) {
    float2 weight = unpack(w[i]);
    float2 input = __half22float2(reinterpret_cast<const half2*>(x)[i]);
    float product = weight.x * input.x + weight.y * input.y;
    // UE8M0 and binary32 share a bias. Exponent zero means 2^-127.
    unsigned scale = s[i / 16];
    float factor = __uint_as_float(scale ? scale << 23 : 1u << 22);
    result += __fmul_rn(product, factor);
  }
  return honeypot::warp_sum(result);
}

// Four neighbouring neurons share the same activation pair. Preserve
// the old per-lane column sequence and shuffle order for each dot.
constexpr int Strip = 4;

__device__ __forceinline__ void strip(const void* codes, const void* scales, int row, const half* x, int width,
                                      float (&sum)[Strip]) {
  const auto* w = static_cast<const uint8_t*>(codes) + row * (width / 2);
  const auto* s = static_cast<const uint8_t*>(scales) + row * (width / 32);
#pragma unroll 4
  for (int i = lane(); i < width / 2; i += 32) {
    const float2 input = __half22float2(reinterpret_cast<const half2*>(x)[i]);
#pragma unroll
    for (int j = 0; j < Strip; ++j) {
      const float2 weight = unpack(w[j * (width / 2) + i]);
      const unsigned scale = s[j * (width / 32) + i / 16];
      const float factor = __uint_as_float(scale ? scale << 23 : 1u << 22);
      const float pair = weight.x * input.x + weight.y * input.y;
      sum[j] += __fmul_rn(pair, factor);
    }
  }
#pragma unroll
  for (int j = 0; j < Strip; ++j) sum[j] = honeypot::warp_sum(sum[j]);
}

__device__ __forceinline__ void first_four(const experts_latent_t& a, int i) {
  const int slot = i / a.width;
  const int row = ints(a.ids)[slot] * a.width + i % a.width;
  float sums[Strip]{};
  strip(a.w1, a.s1, row, h(a.x) + slot / 10 * 768, 768, sums);
  if (lane() < Strip) {
    const float value = lane() < 2 ? (lane() ? sums[1] : sums[0]) : (lane() == 2 ? sums[2] : sums[3]);
    h(a.mid)[i + lane()] = activate(value);
  }
}

__device__ __forceinline__ void last_four(const experts_latent_t& a, int slot, int col, float* out) {
  const int row = ints(a.ids)[slot] * 768 + col;
  float sums[Strip]{};
  strip(a.w2, a.s2, row, h(a.mid) + slot * a.width, a.width, sums);
  if (!lane()) {
#pragma unroll
    for (int j = 0; j < Strip; ++j) out[j] = sums[j];
  }
}

template <int Columns>
__device__ __forceinline__ void combine(const experts_latent_t& a, int i, const float* products) {
  if (threadIdx.x >= Columns) return;
  const int start = i / 768 * 10;
  float sum = 0;
#pragma unroll
  for (int k = 0; k < 10; ++k) sum += f(a.gains)[start + k] * products[k * Columns + threadIdx.x];
  h(a.output)[i + threadIdx.x] = sum;
}
}  // namespace honeypot::nano::expert
