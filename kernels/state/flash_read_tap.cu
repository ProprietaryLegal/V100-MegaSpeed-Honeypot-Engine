// SPDX-License-Identifier: Apache-2.0
// Only the two 128-row windows of the committed suffix can be read
// after the prompt or when resuming from its saved ring.
#include "../common/door.hpp"
#include "../include/state_doors.h"
#include <cuda_fp16.h>

namespace {
constexpr int H = 5120;

__global__ void capture(state_flash_read_tap_t a) {
  const int r = a.rows - 1 - int(blockIdx.y);
  const int col = 256 * blockIdx.x + threadIdx.x;
  const float* p = static_cast<const float*>(a.wide) + r * (4 * H) + col;
  const float total = (p[0] + p[H]) + p[2*H] + p[3*H];
  // Mean over four streams times 2^-6. Round only once, after scaling.
  static_cast<half*>(a.tap)[r*H + col] = __float2half_rn(total * 0x1p-8f);
}
honeypot::Kernels ready(capture);
}  // namespace

int32_t state_flash_read_tap(const state_flash_read_tap_t* a, void* q) {
  const int keep = a->rows < 256 ? a->rows : 256;
  return honeypot::launch(__func__, capture, dim3(H/256, keep), 256, *a, q);
}
