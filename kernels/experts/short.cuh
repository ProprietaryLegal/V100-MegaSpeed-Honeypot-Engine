// SPDX-License-Identifier: Apache-2.0
#pragma once

using honeypot::qwen::collect_slots;
using honeypot::qwen::ShortGroups;
using honeypot::qwen::SlotMasks;

__global__ void collect(experts_skinny_t a) {
  __shared__ SlotMasks masks;
  collect_slots(threadIdx.x, a, masks, *static_cast<ShortGroups*>(a.routed));
}

inline int group_round(experts_skinny_t& a, void* queue) {
  // One row has no repeated expert. At two rows on four cards,
  // collecting the slots cost as much as the panels it saved.
  if (a.rows == 1 || (a.width == 128 && a.rows == 2)) return 0;
  if (int e = honeypot::launch("experts_skinny", collect, 1, 32, a, queue)) return e;
  const auto* work = static_cast<const ShortGroups*>(a.routed);
  a.perm = work->perm;
  a.ids = work->ids;
  a.offsets = work->offsets;
  return 0;
}

// The short block never needs a second accumulator tile. Use
// the known block size for its register budget alone.
template <bool Gate>
__global__ __launch_bounds__(Gate ? 512 : 256) void round_group(experts_skinny_t a) {
  grouped<Gate, 1>(a);
}
