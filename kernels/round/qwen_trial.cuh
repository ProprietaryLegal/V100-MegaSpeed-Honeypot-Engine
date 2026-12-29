// SPDX-License-Identifier: Apache-2.0
// Compile only for qwen_trial.py. The three numbers belong to this
// trial, outside the production list builder.
#include "fresh.cuh"
#include "walk.cuh"
#include "half_rows.cuh"
#include "mixer.cuh"

namespace honeypot::walk {
extern "C" __global__ __launch_bounds__(BlockThreads, 2)
void qwalk(const Step* list, unsigned* counts, int count) {
  __shared__ Hall hall;
  walk(Walk{list, counts, count}, hall, [](Here& here, Kind kind) {
    switch (int(kind)) {
      case 64: project::step(here); break;
      case 65: mix::step<false>(here); break;
      case 66: mix::step<true>(here); break;
      default: break;
    }
  });
}
}  // namespace honeypot::walk
