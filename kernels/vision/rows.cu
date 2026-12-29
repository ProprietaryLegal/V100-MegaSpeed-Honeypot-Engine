// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/vision_doors.h"
#include "../norm/eights.cuh"

#include <cmath>
#include <math_constants.h>

namespace honeypot {
namespace {

constexpr int Width = 1536;
constexpr int PerThread = Width / Threads;
constexpr float Epsilon = 1.e-5f;

__device__ __forceinline__ const half* halves(const void* p) { return static_cast<const half*>(p); }

// Both forms use the same two-pass reduction. Only the first one interpolates
// the positions and opens the FP32 residual stream.
template <class Args>
__global__ void normalize(Args a) {
  constexpr bool Start = std::is_same_v<Args, vision_start_t>;
  __shared__ float sums[2][Threads / 32];
  const int r = blockIdx.x;
  const int base = r * Width + threadIdx.x;
  float x[PerThread];
  float total = 0.f;
#pragma unroll
  for (int k = 0; k < PerThread; ++k) {
    int at = base + k * Threads;
    if constexpr (Start) {
      float position = 0.f;
#pragma unroll
      for (int tap = 0; tap < 4; ++tap) {
        const int t = r * 4 + tap;
        const int i = static_cast<const int*>(a.index)[t];
        const float share = static_cast<const float*>(a.share)[t];
        const int col = threadIdx.x + k * Threads;
        const float sample = unsigned(i) < 1024u ? __half2float(halves(a.table)[i * Width + col]) : CUDART_NAN_F;
        position = fmaf(sample, share, position);
      }
      x[k] = position + static_cast<const float*>(a.past)[at];
    } else {
      x[k] = static_cast<const float*>(a.past)[at];
    }
    total += x[k];
  }
  const float mean = block_sum(total, sums[0]) / float(Width);
  float variance = 0.f;
#pragma unroll
  for (int k = 0; k < PerThread; ++k) {
    x[k] -= mean;
    variance = fmaf(x[k], x[k], variance);
  }
  const float inv = to_unit(block_sum(variance, sums[1]), Width, Epsilon);
#pragma unroll
  for (int k = 0; k < PerThread; ++k) {
    const int col = threadIdx.x + k * Threads;
    const float value = fmaf(x[k] * inv, __half2float(halves(a.weight)[col]), __half2float(halves(a.bias)[col]));
    if constexpr (Start) {
      static_cast<float*>(a.past)[base + k * Threads] = value;
    } else {
      static_cast<half*>(a.output)[base + k * Threads] = __float2half_rn(value);
    }
  }
}

__global__ void rotate(vision_turn_t a) {
  const float* angles = static_cast<const float*>(a.angles) + 96 * blockIdx.x;
  half* row = static_cast<half*>(a.qkv) + blockIdx.x * (3 * Width);
  for (int pair = threadIdx.x; pair < Width / 2; pair += Threads) {
    const int j = pair % 48;
    const float c = angles[j], s = angles[j + 48];
#pragma unroll
    for (int which = 0; which < 2; ++which) {
      half* u = row + which * Width + pair / 48 * 96 + j;
      const float x = __half2float(u[0]), y = __half2float(u[48]);
      u[0] = __float2half_rn(x * c - y * s);
      u[48] = __float2half_rn(y * c + x * s);
    }
  }
}

__global__ void activate(vision_gelu_t a) {
  const int col = blockIdx.x * Threads + threadIdx.x;
  half* at = static_cast<half*>(a.values) + blockIdx.y * a.width + col;
  const float x = __half2float(*at) + (a.bias ? __half2float(halves(a.bias)[col]) : 0.f);
  *at = __float2half_rn(0.5f * x * (1.f + erff(x * 0.7071067811865475f)));
}

__global__ void gather(vision_shuffle_t a) {
  const int* from = static_cast<const int*>(a.source) + 4 * blockIdx.x;
  half* out = static_cast<half*>(a.output) + blockIdx.x * (4 * Width);
  for (int col = threadIdx.x; col < Width; col += Threads) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = from[i];
      out[col * 4 + i] = unsigned(row) < unsigned(4 * a.cells) ? halves(a.input)[row * Width + col]
                                                               : __float2half_rn(CUDART_NAN_F);
    }
  }
}

__global__ void replace(vision_put_t a) {
  const int cell = static_cast<const int*>(a.source)[blockIdx.x];
  if (cell == -1) return;
  constexpr int Vectors = 6656 / 8;
  uint4* to = static_cast<uint4*>(a.past) + blockIdx.x * Vectors;
  for (int i = threadIdx.x; i < Vectors; i += Threads) {
    to[i] = unsigned(cell) < unsigned(a.cells) ? static_cast<const uint4*>(a.features)[cell * Vectors + i]
                                               : make_uint4(~0u, ~0u, ~0u, ~0u);
  }
}

const Kernels kernels(normalize<vision_start_t>, normalize<vision_center_t>, rotate, activate, gather, replace);

}  // namespace
}  // namespace honeypot

using namespace honeypot;

uint64_t vision_doors(void) { return VISION_DOORS; }
int32_t vision_open(void*) { return Kernels::bring("vision_open"); }
const char* vision_why(void) { return why; }

int32_t vision_start(const vision_start_t* d, void* queue) {
  return launch("vision_start", normalize<vision_start_t>, dim3(d->rows), Threads, *d, queue);
}

int32_t vision_center(const vision_center_t* d, void* queue) {
  return launch("vision_center", normalize<vision_center_t>, dim3(d->rows), Threads, *d, queue);
}

int32_t vision_turn(const vision_turn_t* d, void* queue) {
  return launch("vision_turn", rotate, dim3(d->rows), Threads, *d, queue);
}

int32_t vision_gelu(const vision_gelu_t* d, void* queue) {
  if (!((d->width == 4096 && !d->bias) || (d->width == 8960 && d->bias)))
    return refuse("vision_gelu", "expected width 4096 without bias or 8960 with bias");
  return launch("vision_gelu", activate, dim3(d->width / Threads, d->rows), Threads, *d, queue);
}

int32_t vision_shuffle(const vision_shuffle_t* d, void* queue) {
  return launch("vision_shuffle", gather, dim3(d->cells), Threads, *d, queue);
}

int32_t vision_put(const vision_put_t* d, void* queue) {
  return launch("vision_put", replace, dim3(d->rows), Threads, *d, queue);
}
