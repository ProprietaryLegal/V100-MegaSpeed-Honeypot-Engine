// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rows.cuh"
#include "../include/state_doors.h"

namespace honeypot::nano::state {
using namespace rows;
constexpr int D = 3072;

__device__ __forceinline__ void read_row(state_read_three_t a, int r) {
  const int row = r * D;
  float weight[3], values[D / 256];
#pragma unroll
  for (int s = 0; s < 3; ++s) weight[s] = sigmoid(float(h(a.read)[s]));
  float squares = 0;
#pragma unroll
  for (int i = 0; i < D / 256; ++i) {
    const half* p = h(a.wide) + 3 * row + i * 256 + threadIdx.x;
    float x = 0;
#pragma unroll
    for (int s = 0; s < 3; ++s) x += weight[s] * float(p[s * D]);
    values[i] = x;
    squares += x * x;
  }
  float gain = rsqrtf(sum(squares) / D + 1.e-5f);
#pragma unroll
  for (int i = 0; i < D / 256; ++i) {
    int j = i * 256 + threadIdx.x;
    h(a.output)[row + j] = values[i] * gain * float(h(a.norm)[j]);
  }
}

// One lane per channel. History stores projections, before the taps and SiLU.
__device__ inline void channel(state_gdp_t a, const int* span, int c, half* scratch) {
  const int width = 704 * a.heads;
  half* base = h(a.tail) + span[2] * 10 * 3 * width + c;
  const half* w = h(a.taps) + 4 * c;
  half x = base[0], y = base[width], z = base[2 * width];
  for (int j = 0; j < span[1]; ++j) {
    int row = span[0] + j;
    half v = h(a.projected)[row * a.heads * 772 + c];
    float t = float(x) * float(w[0]) + float(y) * float(w[1]) + float(z) * float(w[2]) + float(v) * float(w[3]);
    half value = rows::silu(t);
    h(a.conv)[row * width + c] = value;
    if (scratch) scratch[j * 704] = value;
    x = y; y = z; z = v;
    const bool last = j + 1 == span[1];
    if (span[1] <= 8 || last) {
      half* dst = base + (span[1] <= 8 ? j + 1 : 1) * 3 * width;
      dst[0] = x; dst[width] = y; dst[2 * width] = z;
      if (last && span[3]) {
        base[27 * width] = x; base[28 * width] = y; base[29 * width] = z;
      }
    }
  }
}

__device__ inline float fade(state_gdp_t a, int head, const half* raw) {
  float t = float(raw[768 * a.heads + head]) + float(h(a.bias)[head]);
  return expf(-expf(float(h(a.decay)[head])) * (fmaxf(t, 0.f) + log1pf(expf(-fabsf(t)))));
}

// One warp holds a column of the FP32 matrix. An accepted boundary can
// be copied to bank zero on the next call without playing a token twice.
__device__ __forceinline__ void correct_column(state_gdp_t a, int group, int col) {
  const int* span = ints(a.spans) + 4 * group;
  const int head = col / 64, H = a.heads;
  if (span[2] < 0) {
    for (int j = 0; j < span[1]; ++j)
      if (!lane()) f(a.gated)[(span[0] + j) * H * 64 + col] = 0;
    return;
  }
  const int stride = H * 128 * 64;
  float* base = f(a.state) + span[2] * 10 * stride + (head * 128 + lane()) * 64 + col % 64;
  float s[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) s[k] = base[k * 32 * 64];
  for (int j = 0; j < span[1]; ++j) {
    int row = span[0] + j;
    const half* raw = h(a.projected) + row * H * 772;
    const half* x = h(a.conv) + row * H * 704;
    // The three corrections are ordered. Their four vector norms, the
    // decay and the gates are independent of the incoming matrix.
    float part[4][4], gain[4], v[3], gate[3];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const half* vec = x + (pass == 3 ? head : H + 3 * head + pass) * 128;
      float squared = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float z = float(vec[k * 32 + lane()]);
        part[pass][k] = z;
        squared += z * z;
      }
      gain[pass] = rsqrtf(warp_sum(squared) + 1.e-6f);
      if (pass < 3) {
        v[pass] = float(x[512 * H + (3 * head + pass) * 64 + col % 64]);
        gate[pass] = sigmoid(float(raw[769 * H + head * 3 + pass]));
      }
    }
    float decay = fade(a, head, raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) s[k] *= decay;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      float inner = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) inner += s[k] * part[pass][k];
      // Round the projection before subtracting it from V, as in the
      // shared query/key loop. An FMA here changes the saved state.
      float value = __fmul_rn(warp_sum(inner), gain[pass]);
      if (pass == 3) {
        float u = value * rsqrtf(128.f) * rows::silu(float(raw[704 * H + col]));
        if (!lane()) f(a.gated)[row * H * 64 + col] = u;
      } else {
        float delta = (v[pass] - value) * gate[pass] * gain[pass];
#pragma unroll
        for (int k = 0; k < 4; ++k) s[k] += delta * part[pass][k];
      }
    }
    bool last = j + 1 == span[1];
    if (span[1] <= 8 || last) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int off = k * 32 * 64;
        base[(span[1] <= 8 ? j + 1 : 1) * stride + off] = s[k];
        if (last && span[3]) base[9 * stride + off] = s[k];
      }
    }
  }
}

__device__ inline void normalize(state_gdp_t a, int i) {
  int off = i * 64 + lane(), j = off % (a.heads * 64);
  float x = f(a.gated)[off], y = f(a.gated)[off + 32];
  float gain = rsqrtf(warp_sum(x * x + y * y) / 64.f + 1.e-5f);
  h(a.output)[off] = x * gain * float(h(a.norm)[j]);
  h(a.output)[off + 32] = y * gain * float(h(a.norm)[j + 32]);
}
}  // namespace honeypot::nano::state
