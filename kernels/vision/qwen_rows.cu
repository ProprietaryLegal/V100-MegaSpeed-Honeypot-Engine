// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/vision_doors.h"
#include "../norm/eights.cuh"

namespace honeypot {
namespace {

__global__ void center(vision_qwen_center_t a) {
  __shared__ float sums[Threads / 32], squares[Threads / 32];
  const int at = blockIdx.x * 1152;
  const float* x = static_cast<const float*>(a.past) + at;
  float sum = 0.f;
  for (int j = threadIdx.x; j < 1152; j += Threads) sum += x[j];
  const float mean = block_sum(sum, sums) / 1152.f;
  float variance = 0.f;
  for (int j = threadIdx.x; j < 1152; j += Threads) {
    const float d = x[j] - mean;
    variance = fmaf(d, d, variance);
  }
  const float scale = rsqrtf(block_sum(variance, squares) / 1152.f + 1.e-6f);
  for (int j = threadIdx.x; j < 1152; j += Threads) {
    const float w = __half2float(static_cast<const half*>(a.weight)[j]);
    const float b = __half2float(static_cast<const half*>(a.bias)[j]);
    static_cast<half*>(a.output)[at + j] = __float2half_rn(fmaf((x[j] - mean) * scale, w, b));
  }
}

__global__ void turn(vision_qwen_turn_t a) {
  const int r = blockIdx.x, p = a.first + r, cells = a.across / 2;
  const int y = p / 4 / cells * 2 + p / 2 % 2;
  const int x = p / 4 % cells * 2 + p % 2;
  for (int i = threadIdx.x; i < 16 * 36; i += Threads) {
    const int j = i % 36, c = i / 36 * 72 + j;
    const float* angle = static_cast<const float*>(a.angles) + (j < 18 ? y : x) * 36 + j % 18;
    const half* from = static_cast<const half*>(a.input) + r * 3456 + c;
    half* kv = static_cast<half*>(a.kv) + r * 2304 + c;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      half* out = k ? kv : static_cast<half*>(a.q) + r * 1152 + c;
      const float lo = __half2float(from[k * 1152]), hi = __half2float(from[k * 1152 + 36]);
      out[0] = __float2half_rn(lo * angle[0] - hi * angle[18]);
      out[36] = __float2half_rn(hi * angle[0] + lo * angle[18]);
    }
    kv[1152] = from[2304];
    kv[1152 + 36] = from[2304 + 36];
  }
}

__global__ void over(vision_qwen_over_t a) {
  const int r = blockIdx.x, cell = static_cast<const int*>(a.source)[r];
  if (cell < 0 || cell >= a.taken) return;
  for (int i = threadIdx.x; i < 2048; i += Threads) {
    const float value = __half2float(static_cast<const half*>(a.kept)[cell * 2048 + i]);
    for (int j = 0; j < 4; ++j) static_cast<float*>(a.wide)[(4 * r + j) * 2048 + i] = value;
  }
}

const Kernels kernels(center, turn, over);

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t vision_qwen_center(const vision_qwen_center_t* d, void* queue) {
  return launch("vision_qwen_center", center, d->rows, Threads, *d, queue);
}

int32_t vision_qwen_turn(const vision_qwen_turn_t* d, void* queue) {
  if (d->first % 4 || d->rows % 4 || d->across % 2 || d->across > d->places || d->first + d->rows > d->places * d->across)
    return refuse("vision_qwen_turn", "expected whole cells covered by the angles");
  return launch("vision_qwen_turn", turn, d->rows, Threads, *d, queue);
}

int32_t vision_qwen_over(const vision_qwen_over_t* d, void* queue) {
  return launch("vision_qwen_over", over, d->rows, Threads, *d, queue);
}
