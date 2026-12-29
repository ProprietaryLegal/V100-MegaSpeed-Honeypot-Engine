// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../links/qwen_mail.cuh"
#include "../round/mixer.cuh"

namespace honeypot::qwen {
template <int Cards, int Group>
struct Incoming : mix::Read {
  static_assert(Group == 1 || Group == 2);
  static constexpr int readers = 4 / Group;
  Mail mail;
  // Up to seven rows, all four streams have their own normalizer.
  // At eight, pairs share incoming stripes so all fit beside down.
  __device__ __forceinline__ void receive(int group, int r) const {
    const int t = threadIdx.x;
    float sum[Group]{};
#pragma unroll
    for (int u = 0; u < 8; u += 4) {
      float partial[4]{};
      take_four<Cards>(mail, r * 8 + u, t, partial);
#pragma unroll
      for (int s = 0; s < Group; ++s) {
        const int row = 4 * r + Group * group + s;
        const float gain = rows::f(gains)[row];
        float* x = rows::f(updated) + row * 2048;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = t + (u + j) * 256;
          const float value = x[i] + gain * partial[j];
          x[i] = value;
          sum[s] += value * value;
        }
      }
    }
    float* work = mix::row(*this, r);
#pragma unroll
    for (int s = 0; s < Group; ++s) {
      const int stream = Group * group + s;
      const float inv = rsqrtf(rows::sum(sum[s]) / 2048 + 1e-6f);
      if (!t) work[8192 + mix::rank / 2 + stream] = inv;
#pragma unroll
      for (int i = t; i < 2048; i += 256) {
        const int j = stream * 2048 + i;
        rows::h(work)[j] = __float2half_rn(rows::f(updated)[r * 8192 + j] * inv * (1.f + float(rows::h(norm)[j])));
      }
    }
  }
  __device__ __forceinline__ void received(int r) const { advance(mail, r); }
};
}  // namespace honeypot::qwen
