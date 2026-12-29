// SPDX-License-Identifier: Apache-2.0
// For a program with many kinds of steps, before every header with code for the card: each use of threadIdx.x and blockIdx.x asks the card anew. Otherwise the
// compiler works out once, before the first step, whatever hangs on them for steps of every kind, and keeps it to the end: more registers than a thread has.
#pragma once

#include <cuda_runtime.h>

namespace honeypot::walk {
struct Asked {
  unsigned x;
};
__device__ __forceinline__ Asked this_thread() {
  Asked t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t.x));
  return t;
}
struct AskedBlock : Asked {
  static constexpr unsigned y = 0, z = 0;  // the blocks of a walk stand in one row
};
__device__ __forceinline__ AskedBlock this_block() {
  AskedBlock b;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b.x));
  return b;
}
}  // namespace honeypot::walk

#define threadIdx ::honeypot::walk::this_thread()
#define blockIdx ::honeypot::walk::this_block()
