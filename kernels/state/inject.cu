// SPDX-License-Identifier: Apache-2.0
#include "rows.cuh"
#include "../include/state_doors.h"

namespace {
using namespace honeypot::rows;
__global__ void inject(state_inject_t a) {
  int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  const float value = __half2float(h(a.result)[r * 2048 + i]);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    int stream = 4 * r + s;
    f(a.wide)[stream * 2048 + i] += f(a.gains)[stream] * value;
  }
}
honeypot::Kernels brought(inject);
}

int32_t state_inject(const state_inject_t* d, void* queue) {
  return honeypot::launch("state_inject", inject, dim3(8, d->rows), 256, *d, queue);
}
