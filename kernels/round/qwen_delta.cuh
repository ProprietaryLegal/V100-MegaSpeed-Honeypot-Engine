// SPDX-License-Identifier: Apache-2.0
#pragma once

// A block keeps a quarter or half of a value head. Its warps prepare
// separate rows, then step through the rows together. Keep the original
// four-lane sums, FP32 tape and history order of state_delta.
__device__ __forceinline__ float convolve(state_delta_t a, int r, int channel, bool save) {
  float c = 0;
  const auto* w = h(a.conv) + channel * 4;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int row = r + t - 3;
    const half x = row < 0 ? h(a.past)[(3 + row) * 8192 + channel] : h(a.projected)[row * 12352 + channel];
    c += float(x) * float(w[t]);
    if (save && t) h(a.history)[(r * 3 + t - 1) * 8192 + channel] = x;
  }
  return silu(c);
}

template <int Warps>
__global__ __launch_bounds__(32 * Warps, Warps == 4 ? 3 : 2) void recurrent(state_delta_t a) {
  static_assert(Warps == 4 || Warps == 8);
  alignas(16) __shared__ float keys[8][128], queries[8][128];
  __shared__ float values[8][8 * Warps];
  __shared__ float2 gates[8];
  const int slice = blockIdx.x * (Warps / 4);
  const int head = slice / 4, w = threadIdx.x / 32;
  const int first = head / 2 * 128;
  for (int r = w; r < a.rows; r += Warps) {
    float q[4], k[4], qq = 0.f, kk = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int channel = first + lane() + 32 * j;
      q[j] = convolve(a, r, channel, slice % 8 == 0);
      k[j] = convolve(a, r, channel + 2048, slice % 8 == 0);
      qq += q[j] * q[j];
      kk += k[j] * k[j];
    }
#pragma unroll
    for (int i = lane(); i < 8 * Warps; i += 32)
      values[r][i] = convolve(a, r, 4096 + slice * 32 + i, true);
    const float qs = rsqrtf(honeypot::warp_sum(qq) + 1e-6f);
    const float ks = rsqrtf(honeypot::warp_sum(kk) + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      queries[r][lane() + 32 * j] = q[j] * qs;
      keys[r][lane() + 32 * j] = k[j] * ks;
    }
    if (!lane()) {
      const auto* b = h(a.projected) + r * 12352 + 12288 + head;
      const float dt = float(b[32]) + float(h(a.bias)[head]);
      const float g = expf(-expf(float(h(a.decay)[head])) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt)))));
      gates[r] = make_float2(g, sigmoid(float(b[0])));
    }
  }

  const int stripe = lane() / 8;
  const int col = 8 * w + lane() % 8;
  const int v = 32 * slice + col;
  const int base = head * 16384 + stripe * 4096 + v % 128;
  float4 st[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float* p = f(a.before) + base + j * 512;
    st[j] = make_float4(p[0], p[128], p[256], p[384]);
  }
  __syncthreads();
  for (int r = 0; r < a.rows; ++r) {
    const auto* k = reinterpret_cast<const float4*>(keys[r]) + stripe * 8;
    const auto* q = reinterpret_cast<const float4*>(queries[r]) + stripe * 8;
    const float2 gate = gates[r];
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) dot = product(dot, st[j], k[j]);
    const float u = (values[r][col] - gate.x * reduce(dot)) * gate.y;
    float output = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      gdn_upd_f4_1step(st[j], gate.x, u, k[j]);
      float* p = f(a.matrices) + r * 524288 + base + j * 512;
      __stcs(p, st[j].x);
      __stcs(p + 128, st[j].y);
      __stcs(p + 256, st[j].z);
      __stcs(p + 384, st[j].w);
      output = product(output, st[j], q[j]);
    }
    const float y = reduce(output) * rsqrtf(128.f);
    if (!stripe) f(a.scratch)[r * 8192 + 4096 + v] = y;
  }
}

honeypot::Kernels recurrent_kernel(recurrent<4>, recurrent<8>);
