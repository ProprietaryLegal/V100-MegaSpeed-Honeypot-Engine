// SPDX-License-Identifier: Apache-2.0
// How a row's word is drawn, as crates/layers/src/dice.rs writes it, and the noise of a word. The drafter knows both before the target has scored anything.
#pragma once
#include <cstdint>

namespace honeypot::draw {

struct Dice {
  float temperature, p, minimum;
  unsigned k;
  uint2 seed, place;

  __device__ bool greedy() const { return temperature == 0 || k == 1; }
  __device__ bool valid() const {
    return temperature >= 0 && temperature <= 2 && p > 0 && p <= 1 && minimum >= 0 && minimum <= 1;
  }
};

__device__ inline Dice read(const void* letters, int row) {
  const auto* d = static_cast<const unsigned*>(letters) + row * 8;
  return {__uint_as_float(d[0]), __uint_as_float(d[1]), __uint_as_float(d[2]), d[3], {d[4], d[5]}, {d[6], d[7]}};
}

// Philox4x32-10. No mutable stream, one global word per counter.
__device__ inline double uniform(Dice dice, int id) {
  uint4 c = {dice.place.x, dice.place.y, unsigned(id), 0};
  uint2 key = dice.seed;
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    constexpr unsigned A = 0xd2511f53u, B = 0xcd9e8d57u;
    c = {__umulhi(B, c.z) ^ c.y ^ key.x, B * c.z, __umulhi(A, c.x) ^ c.w ^ key.y, A * c.x};
    key.x += 0x9e3779b9u;
    key.y += 0xbb67ae85u;
  }
  return (double(c.x) * 0x1p20 + double(c.y >> 12) + 0.5) * 0x1p-52;
}

// A word's part in the draw besides its score: the one with the largest log weight plus noise wins.
__device__ inline double noise(Dice dice, int id) { return -log(-log(uniform(dice, id))); }

}  // namespace honeypot::draw
