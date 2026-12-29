// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41pf25/norm.cu. Changed for Honeypot.
// The norms of a DeepSeek-V4.1 prompt chunk or turn on SM70, one launch each. Two forms:
//   plain:  V41Norm.forward for 16 rows and more, today eight launches: x to FP32, squares, mean, + 1e-20, 1/sqrt, times x, times weight, to FP16;
//   window: the same for the window's keys (512 columns), then step_rope._turn of the last 64 columns and quant_rope._qdq's rounding by 128, today ten.
// Bit for bit theirs. The mean adds as PyTorch 2.10's reduce_kernel does it for 16 rows and more of 128 columns and more (Reduce.cuh, sha256 afbb0118):
// one warp a row; lane l keeps four chains, chain i over columns 4 (l + 32 j) + i with j rising, each from 0; ((v0 + v1) + v2) + v3; then lanes 16, 8, 4,
// 2, 1 apart; times float(1 / columns). No multiply and add is ever fused: they are launches of their own there.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {
__device__ __forceinline__ float nearest(float x, int least) {  // e4m3 on a power of two, as in attn.cu
  const int bits = __float_as_int(fabsf(x)) & 0x7F800000;
  const float bias = __int_as_float((bits > least ? bits : least) + (20 << 23));
  const float near = __fsub_rn(__fadd_rn(fabsf(x), bias), bias);
  return __int_as_float(__float_as_int(near) | (__float_as_int(x) & int(0x80000000)));
}

// A warp is a row: lane l holds columns 128 j + 4 l + 0..3. It has read its whole row before it writes, so out may be x.
template <int W, bool Window, int Width = 128>
__global__ void __launch_bounds__(128)
    norm(const half2* __restrict__ x, const float4* __restrict__ weight, const float* __restrict__ angles, half2* out, int rows) {
  constexpr int Groups = W / 128;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (row >= rows) return;
  const int64_t base = int64_t(row) * (W / 2);
  float2 v[Groups][2];
  float acc[4] = {};
#pragma unroll
  for (int j = 0; j < Groups; j++) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + base + 64 * j + 2 * l));
    v[j][0] = __half22float2(*reinterpret_cast<const half2*>(&raw.x)), v[j][1] = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    const float f[4] = {v[j][0].x, v[j][0].y, v[j][1].x, v[j][1].y};
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i] = __fadd_rn(acc[i], __fmul_rn(f[i], f[i]));
  }
  float s = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
#pragma unroll
  for (int o = 0; o < 5; o++) s = __fadd_rn(s, __shfl_xor_sync(~0u, s, 16 >> o));  // lane 0's sum, in every lane
  const float r = rsqrtf(__fadd_rn(__fmul_rn(s, 1.0f / float(W)), 1e-20f));
#pragma unroll
  for (int j = 0; j < Groups; j++) {
    const float4 w = __ldg(weight + 32 * j + l);
    half2 a = __floats2half2_rn(__fmul_rn(__fmul_rn(v[j][0].x, r), w.x), __fmul_rn(__fmul_rn(v[j][0].y, r), w.y));
    half2 b = __floats2half2_rn(__fmul_rn(__fmul_rn(v[j][1].x, r), w.z), __fmul_rn(__fmul_rn(v[j][1].y, r), w.w));
    if (Window) {
      float2 p[2] = {__half22float2(a), __half22float2(b)};
      if (j == Groups - 1 && l >= 16) {  // columns 448 + 2 n and the next turn by angle n
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int n = 2 * (l - 16) + k;
          const float c = angles[row * 64 + n], q = angles[row * 64 + 32 + n], xk = p[k].x, yk = p[k].y;
          p[k] = __half22float2(__floats2half2_rn(__fsub_rn(__fmul_rn(xk, c), __fmul_rn(yk, q)), __fadd_rn(__fmul_rn(xk, q), __fmul_rn(yk, c))));
        }
      }
      float m = fmaxf(fmaxf(fabsf(p[0].x), fabsf(p[0].y)), fmaxf(fabsf(p[1].x), fabsf(p[1].y)));
#pragma unroll
      for (int d = Width / 8; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
      const int scale = (__float_as_int(__fmul_rn(fmaxf(m, 1e-4f), 1.0f / 448.0f)) + 0x7FFFFF) & 0x7F800000, least = scale - (6 << 23);
      a = __floats2half2_rn(nearest(p[0].x, least), nearest(p[0].y, least)), b = __floats2half2_rn(nearest(p[1].x, least), nearest(p[1].y, least));
    }
    uint2 raw;
    *reinterpret_cast<half2*>(&raw.x) = a, *reinterpret_cast<half2*>(&raw.y) = b;
    *reinterpret_cast<uint2*>(out + base + 64 * j + 2 * l) = raw;
  }
}

__global__ void input32(attention_latent_fp8_t a) {
  const int at = blockIdx.x * 256 + threadIdx.x;
  if (at >= a.rows * a.columns) return;
  const float x = __half2float(static_cast<const half*>(a.input)[at]);
  float peak = fmaxf(fabsf(x), 1e-4f);
#pragma unroll
  for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
  const int scale = (__float_as_int(__fmul_rn(peak, 1.0f / 448.0f)) + 0x7FFFFF) & 0x7F800000;
  static_cast<half*>(a.output)[at] = __float2half_rn(nearest(x, scale - (6 << 23)));
}
}  // namespace

static honeypot::Kernels ready(norm<128,false>, norm<512,false>, norm<1280,false>, norm<512,true>, norm<512,true,32>, input32);

int32_t attention_latent_norm128(const attention_latent_norm128_t* d, void* queue) {
  norm<128,false><<<(d->rows + 3) / 4, 128, 0, static_cast<cudaStream_t>(queue)>>>(
      static_cast<const half2*>(d->input), static_cast<const float4*>(d->weight),
      nullptr, static_cast<half2*>(d->output), d->rows);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_norm512(const attention_latent_norm512_t* d, void* queue) {
  norm<512,false><<<(d->rows + 3) / 4, 128, 0, static_cast<cudaStream_t>(queue)>>>(
      static_cast<const half2*>(d->input), static_cast<const float4*>(d->weight),
      nullptr, static_cast<half2*>(d->output), d->rows);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_norm1280(const attention_latent_norm1280_t* d, void* queue) {
  norm<1280,false><<<(d->rows + 3) / 4, 128, 0, static_cast<cudaStream_t>(queue)>>>(
      static_cast<const half2*>(d->input), static_cast<const float4*>(d->weight),
      nullptr, static_cast<half2*>(d->output), d->rows);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_window(const attention_latent_window_t* d, void* queue) {
  norm<512,true><<<(d->rows + 3) / 4, 128, 0, static_cast<cudaStream_t>(queue)>>>(
      static_cast<const half2*>(d->input), static_cast<const float4*>(d->weight),
      static_cast<const float*>(d->angles), static_cast<half2*>(d->output), d->rows);
  return honeypot::answer(__func__, cudaGetLastError());
}

int32_t attention_latent_fp8(const attention_latent_fp8_t* d, void* queue) {
  if (d->columns % 32) return honeypot::refuse(__func__, "expected complete groups of 32");
  return honeypot::launch(__func__, input32, (d->rows * d->columns + 255) / 256, 256, *d, queue);
}

int32_t attention_latent_window32(const attention_latent_window32_t* d, void* queue) {
  norm<512,true,32><<<(d->rows + 3) / 4, 128, 0, static_cast<cudaStream_t>(queue)>>>(
      static_cast<const half2*>(d->input), static_cast<const float4*>(d->weight),
      static_cast<const float*>(d->angles), static_cast<half2*>(d->output), d->rows);
  return honeypot::answer(__func__, cudaGetLastError());
}
