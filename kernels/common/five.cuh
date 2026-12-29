// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41lean6/lean6.cu (`unpack`), after sm70_turbomind/ops/gguf_dp4a_sm70.cu in PLI Labs engine 4784adc3.
//
// Weights in five bits (Q5_K): a tile of 32 columns has a group for every 128 places, a group is four steps of 32, and a lane has of each
// group four words of codes a step, one word of their high bits, and one of the step's scale, two halves.
#pragma once

#include "warp.cuh"

namespace honeypot::five {

struct Plane {
  const uint4 *codes, *high, *scale;
};
struct Group {
  uint4 code[4], scale, high;
};

// `at`: tile * groups + group. A group's lines are read once a round, so they are the first to leave the second cache.
__device__ __forceinline__ Group load(const Plane& p, int at, int lane) {
  Group g;
  g.scale = __ldcs(p.scale + at * 32 + lane);
  g.high = __ldcs(p.high + at * 32 + lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) g.code[i] = __ldcs(p.codes + (at * 4 + i) * 32 + lane);
  return g;
}

__device__ __forceinline__ uint32_t moved(uint32_t v, int left) { return left > 0 ? v << (left > 0 ? left : 0) : v >> (left < 0 ? -left : 0); }

// 32 weights of a lane, code x step + offset rounded once. A code (0 to 31) laid at bit p of a half, p at most 6, IS the number
// code x 2^(p - 24): below 2048 every half counts in steps of 2^-24. So one fused multiply-add with step x 2^(24 - p) gives the weight.
// step x 2^20 must be finite: the packer refuses a plane with a step of 0.0625 or more (the largest of 1214's is 0.049).
// The four codes of a word go to p = 4, 4, 5 and 6. The fifth bits lie side by side in the group's high bits, so three of them need one shift.
__device__ __forceinline__ void unpack(const uint4& code, uint32_t high, uint32_t scale, uint32_t (&w)[16]) {
  constexpr int P[4] = {4, 4, 5, 6};
  const half2 offset = as_halves(__byte_perm(scale, scale, 0x3232)), up = as_halves(0x60006000u);  // 512
  half2 by[7];  // step x 2^(24 - p)
  by[6] = __hmul2(__hmul2(as_halves(__byte_perm(scale, scale, 0x1010)), up), up), by[5] = __hadd2(by[6], by[6]), by[4] = __hadd2(by[5], by[5]);
  const uint32_t codes[4] = {code.x, code.y, code.z, code.w};
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = P[j], n = 4 * i + j;
      const uint32_t bits = (moved(codes[i], p - 4 * j) & (0x000f000fu << p)) | (moved(high, p + 4 - n) & (0x00100010u << p));
      w[n] = as_bits(__hfma2(as_halves(bits), by[p], offset));
    }
}

}  // namespace honeypot::five
