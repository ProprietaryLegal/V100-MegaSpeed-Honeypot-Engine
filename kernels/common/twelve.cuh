// SPDX-License-Identifier: Apache-2.0
// Weights of twelve bits. The matrices of a model that was published in BF16 have eight significant bits a weight and no more, also where they lie in memory as FP16: a sign, an exponent and seven
// bits behind the point. Four bits of exponent are enough for them, with FP16's own smallest step below the last one, so a quarter of what a product reads is nothing.
//
// What comes out of the codes is an FP16 number as a tensor core takes it, 2^(3 - by) times the weight: its second highest bit and its last three are nothing then. `by` is one number for a matrix, the
// smallest from nothing on with which its largest weight stays below 2^(by - 2). A weight that is no multiple of 2^(by - 24) was rounded to one when the codes were made; with `by` nothing there is
// none. The sums are as much too large as the numbers, exactly, and a power of two puts that right.
//
// Three words hold eight weights that follow each other. Which bit lies where was chosen so that four registers of two halves each take twelve steps: no field is turned that could lie right.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace honeypot::twelve {

constexpr uint32_t FrontMost = 0xa7e0a7e0u, FrontRest = 0x18181818u;  // of a register that takes most of its bits from a word as it lies, and four a half from the third word
constexpr uint32_t BackMost = 0x1f581f58u, BackRest = 0xa0a0a0a0u;    // of the one that takes them from the same word, turned by eight places

__host__ __device__ __forceinline__ uint32_t turned_up(uint32_t x, int by) {
#ifdef __CUDA_ARCH__
  return __funnelshift_l(x, x, by);
#else
  return x << by | x >> (32 - by);
#endif
}

__host__ __device__ __forceinline__ uint4 open(uint32_t first, uint32_t second, uint32_t both) {
  return {(first & FrontMost) | (both & FrontRest), (turned_up(first, 24) & BackMost) | (both & BackRest), (second & FrontMost) | (turned_up(both, 2) & FrontRest),
          (turned_up(second, 24) & BackMost) | (turned_up(both, 31) & BackRest)};
}
// The other way: four registers of two halves that have nothing where the codes have nothing.
__host__ __device__ __forceinline__ uint3 close(uint4 x) {
  return {(x.x & FrontMost) | turned_up(x.y & BackMost, 8), (x.z & FrontMost) | turned_up(x.w & BackMost, 8),
          (x.x & FrontRest) | (x.y & BackRest) | turned_up(x.z & FrontRest, 30) | turned_up(x.w & BackRest, 1)};
}

// A matrix lies strip by strip, a strip being eight outputs; in a strip phase by phase, four parts of the width; in a phase unit by unit, 32 inputs of each of these parts. A unit is what a warp loads
// with three loads of sixteen bytes a thread: each thread has the weights that a tensor step takes from it, see Seat.
constexpr int Inputs = 32, Loads = 3, Words = Loads * 32;  // of a unit: inputs of a part, loads, and how many times sixteen bytes
}  // namespace honeypot::twelve
