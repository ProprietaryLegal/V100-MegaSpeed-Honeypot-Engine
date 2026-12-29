// SPDX-License-Identifier: Apache-2.0
// The hyper-connections of DeepSeek V4.1 for up to six rows. PLI Labs' twelve-card build e1bc3acc3a2a355b: v41late6/balance.cuh
// and `mixed` of v41unit6/choose6.cu. Changed: gains and transport of a row lie together, as our doors have them.
//
// The exchange of one half (links/six.cu) leaves the partial sums of what the next half's coefficients come from. A block of the
// launch behind it makes the coefficients: forty divisions one after another, which nothing reads before the next exchange, and for
// which nobody waits.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace honeypot::streams {
constexpr int Hidden = 5120, Rows = 6;
constexpr int Strips = 80, Strip = Hidden / Strips;  // a row's columns in strips of 64, a warp's
constexpr int Pieces = Strips / 4;                   // four of them are added as (0 + 2) + (1 + 3), and the twenty pieces that this makes one after the other
constexpr int Sums = 32;                             // of a strip: 24 products with fn, the streams' squares; the rest of the line is free
constexpr int Mix = 20;                                 // a row's four gains, then the transport from stream i to stream j

// A half's own numbers, as its span has them.
struct Half {
  const float *fn, *scale, *base;  // [24][4][5120], [3], [24]
  const uint16_t* norm;            // [5120] BF16
  __device__ __forceinline__ explicit Half(const void* span)
      : fn(static_cast<const float*>(span)), scale(fn + 24 * 4 * Hidden), base(scale + 64), norm(reinterpret_cast<const uint16_t*>(base + 64)) {}
};
constexpr int HalfBytes = 24 * 4 * Hidden * 4 + 512 + 2 * Hidden;

__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float div_full(float a, float b) {
  float z;
  asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(a), "f"(b));
  return z;
}
__device__ __forceinline__ float inverse_rms(float squares, int n) {
  float z;
  const float mean = add(div_full(squares, float(n)), 1.0e-20f);
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(mean));
  return z;
}
__device__ __forceinline__ float expo(float a) {
  float z;
  asm("ex2.approx.f32 %0,%1;" : "=f"(z) : "f"(mul(a, __uint_as_float(0x3fb8aa3bu))));
  return z;
}
template <int Off>
__device__ __forceinline__ float four(float v) {
  const float b = add(v, __shfl_xor_sync(~0u, v, Off * 2));
  return add(b, __shfl_xor_sync(~0u, b, Off));
}

// A piece out of its four strips.
__device__ __forceinline__ float piece_of(float a, float b, float c, float d) { return add(add(a, c), add(b, d)); }

// A warp a row, the first six of its block. Every lane has a place of the 4 x 4 transport, the grid twice over, and one of the eight
// weights before and after.
__device__ __forceinline__ void coefficients(const float* sums, const void* span, float* pre, float* mix, int rows) {
  constexpr float Eps = 1.e-6f;
  const Half half(span);
  const int row = threadIdx.x >> 5, lane = threadIdx.x & 31, grid = lane & 15, side = lane & 7;
  const float* from = sums + row * (Strips * Sums);
  float whole[3] = {};
  constexpr int Ahead = 5;  // pieces asked for before the first of them is needed
#pragma unroll 1
  for (int i = 0; i < Pieces; i += Ahead) {
    float part[Ahead][3][4];
#pragma unroll
    for (int j = 0; j < Ahead; ++j)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float* strip = from + ((i + j) * 4 + k) * Sums;
        part[j][0][k] = __ldg(strip + 8 + grid), part[j][1][k] = __ldg(strip + side), part[j][2][k] = __ldg(strip + 24);
      }
#pragma unroll
    for (int j = 0; j < Ahead; ++j)
#pragma unroll
      for (int k = 0; k < 3; ++k) whole[k] = add(whole[k], piece_of(part[j][k][0], part[j][k][1], part[j][k][2], part[j][k][3]));
  }
  const float kind = whole[0], edge = whole[1], square = whole[2];
  const float root = inverse_rms(square, 4 * Hidden);
  const float y = add(mul(mul(edge, root), __ldg(half.scale + side / 4)), __ldg(half.base + side));
  const float sig = div_full(1.f, add(1.f, expo(-y)));
  const float x = add(mul(mul(kind, root), __ldg(half.scale + 2)), __ldg(half.base + 8 + grid));
  float h = fmaxf(x, __shfl_xor_sync(~0u, x, 2));
  h = fmaxf(h, __shfl_xor_sync(~0u, h, 1));
  float s = expo(add(x, -h));
  s = add(div_full(s, four<1>(s)), Eps);
  s = div_full(s, add(four<4>(s), Eps));
#pragma unroll 1
  for (int i = 1; i < 20; ++i) {
    s = div_full(s, add(four<1>(s), Eps));
    s = div_full(s, add(four<4>(s), Eps));
  }
  if (row >= rows) return;
  if (lane < 16) mix[row * Mix + 4 + grid] = s;
  if (lane < 4)
    pre[row * 4 + side] = add(sig, Eps);
  else if (lane < 8)
    mix[row * Mix + side - 4] = mul(2.f, sig);
}

// The same as a block more of a launch that does something else, of 192 threads or more. rows 0: there is no such block.
struct Late {
  const float* sums;
  const void* half;
  float *pre, *mix;
  int rows;
  __device__ __forceinline__ void make() const {
    if (threadIdx.x < 32 * Rows) coefficients(sums, half, pre, mix, rows);
  }
};
// What a door says of it. False: something is missing, or there is something without rows.
template <class Door>
bool late(const Door& d, Late& to) {
  to = {static_cast<const float*>(d.sums), d.half, static_cast<float*>(d.pre), static_cast<float*>(d.mix), d.late};
  return !!d.sums + !!d.half + !!d.pre + !!d.mix == (d.late ? 4 : 0);
}
}  // namespace honeypot::streams
