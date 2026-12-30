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
__device__ __forceinline__ void plane(const void* from, uint8_t* to, const Move& move, int item, int stride) {
  static_assert(Size % 8 == 0);
  const auto* source = static_cast<const uint2*>(from) + (Size / 8) * move.next_id;
  auto* target = reinterpret_cast<uint2*>(to) + (Size / 8) * move.slot;
  for (int i = item; i < Size / 8; i += stride) target[i] = source[i];
}

__device__ __forceinline__ void copy(Request a, const Move& move, int at, int stride) {
  auto* to = static_cast<uint8_t*>(a.cache);
  plane<placed::Gate>(a.up, to, move, at, stride);
  plane<placed::Gate / 16>(a.up_scale, to + placed::Gate * a.slots, move, at, stride);
  to += placed::GateBytes * a.slots;
  plane<placed::Down>(a.down, to, move, at, stride);
  plane<placed::Down / 16>(a.down_scale, to + placed::Down * a.slots, move, at, stride);
}

int32_t withdraw(const char* name, const Request& a, void* queue, const void* processor = nullptr);
int32_t finish(const char* name, const Request& a, void* queue);
}  // namespace keeper
