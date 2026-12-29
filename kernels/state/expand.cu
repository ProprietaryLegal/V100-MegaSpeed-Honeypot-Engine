// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../common/warp.cuh"
#include "../include/state_doors.h"

namespace {
__global__ void expand(state_expand_t a) {
  const int row = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  const int word = static_cast<const int*>(a.words)[row];
  const float value = word < 0 ? 0.f : __half2float(static_cast<const half*>(a.table)[2048 * word + i]);
  auto wide = static_cast<float*>(a.wide) + 8192 * row;
#pragma unroll
  for (int s = 0; s < 4; ++s) wide[s * 2048 + i] = value;
}
honeypot::Kernels brought(expand);
}

int32_t state_expand(const state_expand_t* d, void* queue) {
  return honeypot::launch("state_expand", expand, dim3(8, d->rows), 256, *d, queue);
}
