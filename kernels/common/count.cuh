// SPDX-License-Identifier: Apache-2.0
// Blocks of one launch that wait for each other: counts in the card's memory, zero before the launch.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace honeypot {

// One more is done: what all threads of the block stored before their last barrier can be read by whoever sees it. One thread is enough
// (PTX manual, memory consistency model: a barrier synchronizes, a release behind it covers what came before), and a release does not throw
// away the first cache as a fence does, in which the other block has its rows.
__device__ __forceinline__ void add_after(unsigned* count) {
  asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(count) : "memory");
}

// The same, and how many were done before. Who comes last reads what all the others wrote.
__device__ __forceinline__ unsigned count_up(unsigned* count) {
  unsigned before;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(count) : "memory");
  return before;
}

// A plain load of a count could be answered by the processor's own cache for ever; and what the others wrote must be read behind it. But a
// load that acquires empties that cache, in which the other block on this processor has its lines: so only the last look does it.
// What is waited for is on the card already, so a wait that does not end is a fault of the program: it says so in this card's box.
constexpr uint64_t Patience = 10'000'000'000;  // ns; no launch comes near it
__device__ __forceinline__ void until(const unsigned* count, unsigned wanted, void* status, unsigned fault) {
  uint64_t end = 0;
  for (unsigned looks = 1;; ++looks) {
    unsigned there;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(there) : "l"(count) : "memory");
    if (there >= wanted) {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(there) : "l"(count) : "memory");
      return;
    }
    if (looks & 63) continue;
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (!end) end = now + Patience;
    if (now > end) {
      atomicCAS(static_cast<unsigned*>(status), 0u, fault);
      return;
    }
  }
}

}  // namespace honeypot
