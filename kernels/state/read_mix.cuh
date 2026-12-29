// SPDX-License-Identifier: Apache-2.0
// The four groups of a tensor instruction project the same eight channels
// for different streams. Pass the running sum from one group to the next
// in stream order, so the masks never make a trip through scratch memory.
#pragma once

struct Blend : Up {
  __device__ static int channel(int c) { return (c / 32) * 8 + c % 8; }
  __device__ static int stream(int c) { return c / 8 % streams; }

  __device__ uint4 right(int c, int k) const { return Up::right(stream(c) * channels + channel(c), k); }

  __device__ void store(int r, int c, float x, float y) const {
    const int s = stream(c), at = channel(c);
    const float inv = row(*this, r)[8192 + rank / 2 + s];
    const auto blend = [&](int i, float gate) {
      const int j = s * channels + at + i;
      const float v = f(wide)[r * 8192 + j] * inv * (1.f + float(h(norm)[j]));
      const float mask = sigmoid(gate);
      // A partial tile can omit some rows. These four lanes always share a row.
      const unsigned group = 0x1111u << (lane() & 19);
      float sum = v * mask;
#pragma unroll
      for (int stage = 1; stage < streams; ++stage)
        sum = fmaf(v, mask, __shfl_up_sync(group, sum, 4, 16));
      return sum;
    };
    const float a = blend(0, x), b = blend(1, y);
    if (s == streams - 1) {
      h(hidden)[r * channels + at] = average(a);
      h(hidden)[r * channels + at + 1] = average(b);
    }
  }
};

const honeypot::Kernels prompt_blend(dense::many<Blend, 4>);
