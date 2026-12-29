// SPDX-License-Identifier: Apache-2.0
//
// Where the time inside a program goes. Built with -DSTAMPS (MORE=-DSTAMPS kernels/build.sh ...) a warp writes down when it passes a place, and on which processor;
// tests/stamps.py reads that and says when the first, the middle and the last warp were where. Without it nothing of this is left. The clock of a V100 goes on by
// 1,024 ns at a time, so only means over many programs say anything.
#pragma once

#ifdef STAMPS
#include <cuda_runtime.h>

namespace honeypot::links {
struct Stamp {
  unsigned long long ns, processor;
};
constexpr int StampedPrograms = 64, StampedWarps = 1280, StampedPlaces = 8;
static __device__ Stamp stamps[StampedPrograms][StampedWarps][StampedPlaces];

__device__ __forceinline__ void stamp(unsigned program, int place) {
  if (threadIdx.x & 31) return;
  Stamp s;
  unsigned processor;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(s.ns));
  asm volatile("mov.u32 %0, %%smid;" : "=r"(processor));
  s.processor = processor;
  stamps[program % StampedPrograms][blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)][place] = s;
}
}  // namespace honeypot::links

extern "C" inline __attribute__((used, visibility("default"))) int32_t links_stamps(void* to) {
  return cudaMemcpyFromSymbol(to, honeypot::links::stamps, sizeof honeypot::links::stamps);
}
#define STAMP(program, place) ::honeypot::links::stamp(program, place)
#else
#define STAMP(program, place)
#endif
