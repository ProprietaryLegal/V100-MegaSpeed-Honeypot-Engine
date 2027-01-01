// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "placed.cuh"

// A transfer may run on its own or alongside the resident gate strips.
// Only choose and publish, on either side of it, change the directory.
namespace keeper {
using Request = experts_keep_t;
constexpr int Count = 384;
enum class Phase : int { Empty, Arriving, There, Lent, Leaving };
struct Move {
  int slot, old_id, next_id;
  Phase phase;
};
struct Batch {
  int count, pad[3];
  Move list[Count];
};
static_assert(sizeof(Batch) == 385 * 16);

template<int Size>
__device__ __forceinline__ void plane(const void* from, void* to, int item, int stride) {
  static_assert(Size % 16 == 0);
  for (int i = item; i < Size / 16; i += stride) static_cast<uint4*>(to)[i] = static_cast<const uint4*>(from)[i];
}

// The first products need a quarter's gate and up, the second ones its down.
enum class Half : int { Gate, Down, Both };

template<Half H = Half::Both>
__device__ __forceinline__ void copy(const placed::Quarter& from, const placed::Quarter& to, int item, int stride) {
  if constexpr (H != Half::Down) {
    plane<placed::Gate>(from.gate, to.gate, item, stride);
    plane<placed::GateScales>(from.gate_scale, to.gate_scale, item, stride);
  }
  if constexpr (H != Half::Gate) {
    plane<placed::Down>(from.down, to.down, item, stride);
    plane<placed::DownScales>(from.down_scale, to.down_scale, item, stride);
  }
}

// Where the host has the quarter that a move brings.
__device__ __forceinline__ placed::Quarter packed(const Request& a, int expert) {
  auto of = [&](const void* all, int size) { return static_cast<uint8_t*>(const_cast<void*>(all)) + int64_t(expert) * size; };
  return {of(a.up, placed::Gate), of(a.up_scale, placed::GateScales), of(a.down, placed::Down), of(a.down_scale, placed::DownScales)};
}

int32_t withdraw(const char* name, const Request& a, void* queue, const void* processor = nullptr);
int32_t finish(const char* name, const Request& a, void* queue);
}  // namespace keeper
