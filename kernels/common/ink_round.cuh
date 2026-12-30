// SPDX-License-Identifier: Apache-2.0
// PLI Labs V-12 7cc56eb3, models/inkling2/include/inkling2_abi.h.
// Only the shape constants and the round shared by attention and stage exits.
#pragma once
#include <stdint.h>

namespace ink {
constexpr int Hidden = 4608, Cards = 4, MaxBlocks = 8;
constexpr int Head = 128, Rel = 16, Reach = 1024, Taps = 4;
constexpr int Rows = 8, Ring = 1088, History = 32, HeadsCard = 12, KeyHeadsCard = 2;
constexpr int WideOut = 3872, AtQ = 0, AtGate = 1536, AtR = 3072, AtSink = 3264;
constexpr int AtK = 3296, AtKDyn = 3552, AtV = 3584, AtVDyn = 3840;
constexpr unsigned Empty = 0x7f7f7f7fu;
struct alignas(16) Round {
  uint32_t step;
  int32_t slot, pos, live, token[Rows], chain, first, after, hosted;
};
static_assert(sizeof(Round) == 64);

// The slot comes from the letter, the bounds from the recorded call.
// The local history wraps, but a global prefix must fit in its own slot.
constexpr int Longest = 425000;
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool fits(int slot, int pos, int live, int slots, int capacity) {
  return slot >= 0 && slot < slots && live >= 0 && live <= Rows &&
         pos >= 0 && pos <= Longest - live && live <= capacity - pos;
}
}  // namespace ink
