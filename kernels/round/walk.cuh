// SPDX-License-Identifier: Apache-2.0
// The way of a block through the list.
#pragma once

#include "step.cuh"

namespace honeypot::walk {

// `work(here, kind)` does a step in which the block has a share.
template <class Work>
__device__ __forceinline__ void walk(const Walk& w, Hall& hall, const Work& work) {
  Here here(w, hall);
  while (here.on()) {
    const Step& s = here.step();
    if (here.block() < 0 || here.block() >= s.blocks) continue;
    work(here, s.kind);
  }
  // Whoever is through last leaves the counts as they were.
  __syncthreads();
  uint32_t* const through = w.counts + 2 * Apart;
  if (threadIdx.x == 0 && atomicAdd(through, 1u) == Blocks - 1) {
#pragma unroll 1
    for (int i = 0; i < Hands; ++i) w.counts[3 * Apart + i] = 0;
    w.counts[0] = w.counts[Apart] = *through = 0;
  }
}

}  // namespace honeypot::walk
