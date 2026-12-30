// SPDX-License-Identifier: Apache-2.0
#include "../include/experts_doors.h"
#include "../links/exchange.cuh"
#include <cuda_fp16.h>

namespace {
using Post = experts_sweep_post_t;

// The routed sum has already rounded to half. Add the shared expert
// in exactly the same order as the ordinary prompt join.
__device__ __forceinline__ unsigned plus_pair(unsigned shared, unsigned routed) {
  const float2 a = __half22float2(*reinterpret_cast<half2*>(&shared));
  const float2 b = __half22float2(*reinterpret_cast<half2*>(&routed));
  return honeypot::as_bits(__floats2half2_rn(a.x + b.x, a.y + b.y));
}

constexpr int Vectors = 5120 / 8;
__global__ void add_shared(Post d) {
  const int to = blockIdx.y % 4, row = blockIdx.y / 4;
  const int token = to * honeypot::links::quarter(d.rows) + row;
  if (token >= d.rows) return;
  auto* out = static_cast<uint4*>(honeypot::links::destination(d, to));
  if (!out) return;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int at = token * Vectors + col;
  const uint4 s = static_cast<const uint4*>(d.shared)[at];
  const uint4 r = static_cast<const uint4*>(d.routed)[at];
  out[row * Vectors + col] = make_uint4(plus_pair(s.x, r.x), plus_pair(s.y, r.y),
                                        plus_pair(s.z, r.z), plus_pair(s.w, r.w));
}
honeypot::Kernels posted(add_shared);
}  // namespace

int32_t experts_sweep_post(const experts_sweep_post_t* d, void* queue) {
  if (const char* error = honeypot::links::invalid_post(*d)) return honeypot::refuse(__func__, error);
  return honeypot::launch(__func__, add_shared, dim3(Vectors / 128, 4 * honeypot::links::quarter(d->rows)),
                          128, *d, queue);
}
