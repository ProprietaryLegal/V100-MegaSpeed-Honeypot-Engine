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

__device__ __forceinline__ float fast_sigmoid(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}

// Column-major tiles::multiply (2 blocks/SM) reading FP16 normalized streams from scratch.
// Columns are permuted as (channel * 4 + stream) so each thread owns all 4 streams of
// two adjacent channels in Eight e[0..7], needing no warp shuffle.
struct BlendTile : Up {
  static constexpr int width = rank, columns = 8192;
  __device__ __forceinline__ const half* row(int r) const { return h(honeypot::mix::row(*this, r) + 8192); }
  __device__ __forceinline__ const half* column(int c) const {
    return h(up) + size_t((c & 3) * channels + (c >> 2)) * width;
  }
  __device__ __forceinline__ void store(int r, int c, const honeypot::lines::Eight& e) const {
    const int ch = c >> 2;
    const half* xs = h(honeypot::mix::row(*this, r));
    half2 vh[streams];
#pragma unroll
    for (int s = 0; s < streams; ++s) vh[s] = *reinterpret_cast<const half2*>(xs + s * channels + ch);
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int s = 0; s < streams; ++s) {
      const float2 v = __half22float2(vh[s]);
      s0 = fmaf(v.x, fast_sigmoid(e[s]), s0);
      s1 = fmaf(v.y, fast_sigmoid(e[4 + s]), s1);
    }
    *reinterpret_cast<half2*>(h(hidden) + r * channels + ch) = __halves2half2(average(s0), average(s1));
  }
};

__global__ __launch_bounds__(128, 2) void blend_tiles(BlendTile a) {
  honeypot::tiles::multiply(a, 128 * blockIdx.x, 128 * blockIdx.y);
}

__global__ __launch_bounds__(32, 8) void blend_warp32(BlendTile a) {
  honeypot::tiles::multiply_warp<32>(a, 32 * blockIdx.x, 64 * blockIdx.y);
}

__global__ __launch_bounds__(32, 9) void blend_warp16(BlendTile a) {
  honeypot::tiles::multiply_warp<16>(a, 16 * blockIdx.x, 64 * blockIdx.y);
}

__global__ __launch_bounds__(64, 6) void blend_64x64(BlendTile a) {
  honeypot::tiles::multiply_64x64(a, 64 * blockIdx.x, 64 * blockIdx.y);
}

const honeypot::Kernels prompt_blend(dense::many<Blend, 4>, blend_tiles, blend_warp32, blend_warp16, blend_64x64);
