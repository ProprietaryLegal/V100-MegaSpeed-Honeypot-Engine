// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../state/rows.cuh"
#include "../common/nvfp4.cuh"
#include "../include/state_doors.h"

namespace honeypot::lexicon {
using namespace honeypot::rows;
constexpr int stride = 8192 * 3 + 2048;
__device__ __forceinline__ void unpack(state_lexical_t a, int block, int row) {
  int r = row, i = block * 256 + threadIdx.x;
  auto bits = static_cast<const uint8_t*>(a.features)[2048 * r + i];
  f(a.scratch)[r * stride + i] = honeypot::value_of_scale(bits) * a.scale;
}

// One stream, with all its normalized values ready before any convolution reads it.
__device__ __forceinline__ void gate(state_lexical_t a, int block, int row) {
  const int r = row, off = 2048 * block;
  float* x = f(a.scratch) + r * stride;
  const float* k = x + 2048 + off;
  const float* q = f(a.wide) + 8192 * r + off;
  const float* v = x + 10240;
  float* g = x + 12288 + off;
  float kk = 0, qq = 0;
  for (int i = threadIdx.x; i < 2048; i += 256) {
    kk += k[i] * k[i];
    qq += q[i] * q[i];
  }
  const float ik = rsqrtf(sum(kk) / 2048 + 1e-6f);
  const float iq = rsqrtf(sum(qq) / 2048 + 1e-6f);
  float product = 0;
  for (int i = threadIdx.x; i < 2048; i += 256) {
    float key = k[i] * ik * (1.f + float(h(a.nk)[off + i]));
    float query = q[i] * iq * (1.f + float(h(a.nq)[off + i]));
    product += key * query;
  }
  const float d = sum(product) * rsqrtf(2048.f);
  const float gain = sigmoid(d == 0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d));
  float gg = 0;
  for (int i = threadIdx.x; i < 2048; i += 256) {
    g[i] = v[i] * gain;
    gg += g[i] * g[i];
  }
  const float ig = rsqrtf(sum(gg) / 2048 + 1e-6f);
  for (int i = threadIdx.x; i < 2048; i += 256) {
    const float value = g[i] * ig * (1.f + float(h(a.nc)[off + i]));
    // The key is dead. Keep the rounded value here until the pass is convolved.
    x[2048 + off + i] = float(__float2half_rn(value));
  }
}

__device__ inline half value(state_lexical_t a, int r, int i) {
  return r < 0 ? h(a.past)[(9 + r) * 8192 + i] : __float2half_rn(f(a.scratch)[r * stride + 2048 + i]);
}
__device__ __forceinline__ void convolve(state_lexical_t a, int block, int row) {
  const int r = row, i = block * 256 + threadIdx.x;
  float c = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) c += float(value(a, r - 9 + j * 3, i)) * float(h(a.conv)[i * 4 + j]);
  f(a.wide)[r * 8192 + i] += f(a.scratch)[r * stride + 12288 + i] + rows::silu(c);
  const int snapshot = r - (a.rows - a.keep);
  if (snapshot < 0) return;
#pragma unroll
  for (int j = 0; j < 9; ++j) h(a.history)[(snapshot * 9 + j) * 8192 + i] = value(a, r - 8 + j, i);
}
}  // namespace honeypot::lexicon
