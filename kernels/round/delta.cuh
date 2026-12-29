// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qwen_delta.cuh"

inline int32_t short_delta(const state_delta_t* d, void* queue) {
  if (d->rows > 4) {
    if (int e = honeypot::launch("state_delta", recurrent<8>, 64, 256, *d, queue)) return e;
  } else if (d->rows == 2 || d->rows == 4) {
    if (int e = honeypot::launch("state_delta", recurrent<4>, 128, 128, *d, queue)) return e;
  } else {
    if (int e = honeypot::launch("state_delta", prepare<true>, dim3(8, d->rows), 256, *d, queue)) return e;
    if (int e = honeypot::launch("state_delta", verify<true>, 128, 128, *d, queue)) return e;
  }
  return honeypot::launch("state_delta", gated_norm, dim3(4, d->rows), 256, *d, queue);
}
