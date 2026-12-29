// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../state/rows.cuh"
#include "../include/experts_doors.h"
#include <math_constants.h>

namespace honeypot::qwen {
using rows::f;
using rows::ints;

__device__ __forceinline__ void winners(experts_route_t a, int r, int t, const float* scores) {
  float candidates[8];
  bool bad = false;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    candidates[i] = scores[t + 32 * i];
    bad |= !isfinite(candidates[i]);
  }
  if (__any_sync(~0u, bad)) {
    // An invalid softmax must reach the head as NaN, with valid addresses
    // throughout dispatch and both grouped multiplies.
    if (t < 8) {
      ints(a.ids)[r * 8 + t] = t;
      f(a.weights)[r * 8 + t] = CUDART_NAN_F;
    }
    return;
  }
  float winner = 0, peak = 0;
  for (int j = 0; j < 8; ++j) {
    float best = -CUDART_INF_F;
    int id = 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (candidates[i] > best) {
        best = candidates[i];
        id = t + 32 * i;
      }
    }
    const float maximum = honeypot::warp_max(best);
    if (best != maximum) id = 256;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) id = min(id, __shfl_xor_sync(~0u, id, mask));
    // Only the lane that owns the winning score removes it. Shared
    // scores stay read-only after the block barrier.
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (id == t + 32 * i) candidates[i] = -CUDART_INF_F;
    if (!j) peak = maximum;
    if (t == j) {
      winner = maximum;
      ints(a.ids)[r * 8 + j] = id;
    }
  }
  const float scale = t < 8 ? expf(winner - peak) : 0.f;
  const float total = honeypot::warp_sum(scale);
  if (t < 8) f(a.weights)[r * 8 + t] = scale / total;
}

// Before the final sum, routed has room for a private dispatch. Keep the
// router's original slot numbers for both products and the final additions.
struct ShortGroups {
  int perm[64], ids[64], offsets[65];
};
static_assert(sizeof(ShortGroups) <= 2048 * sizeof(float));

struct SlotMasks {
  unsigned half[2][256];
};

// One warp. Each expert occurs at most once per row, so all its slots
// together fit a single eight-row tile. A grouped input is already compact.
template <class D>
__device__ inline void collect_slots(int lane, const D& a, SlotMasks& masks, ShortGroups& out) {
  const int slots = 8 * a.rows;
  if (ints(a.ids)[slots - 1] < 0) {
    for (int j = lane; j < slots; j += 32) {
      out.ids[j] = ints(a.ids)[j];
      out.perm[j] = ints(a.perm)[j];
      out.offsets[j] = ints(a.offsets)[j];
    }
    if (!lane) out.offsets[slots] = slots;
    return;
  }

  for (int e = lane; e < 256; e += 32) masks.half[0][e] = masks.half[1][e] = 0;
  __syncwarp();
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int j = lane + side * 32;
    const int e = j < slots ? ints(a.ids)[j] : -1;
    const unsigned same = __match_any_sync(~0u, e);
    if (e >= 0 && lane == __ffs(same) - 1) masks.half[side][e] = same;
  }
  __syncwarp();

  // Scan two counts at once. At most 64 slots (low byte) and 64 groups.
  int base = 0;
  for (int side = 0; side * 32 < slots; ++side) {
    const int j = lane + side * 32;
    const int e = j < slots ? ints(a.ids)[j] : 0;
    const unsigned lo = masks.half[0][e], hi = masks.half[1][e];
    const int first = lo ? __ffs(lo) - 1 : 31 + __ffs(hi);
    const int add = j < slots && first == j ? 256 + __popc(lo) + __popc(hi) : 0;
    int prefix = add;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int before = __shfl_up_sync(~0u, prefix, d);
      if (lane >= d) prefix += before;
    }
    const int at = base + prefix - add;
    base += __shfl_sync(~0u, prefix, 31);
    if (add) {
      const int group = at >> 8;
      out.ids[group] = e;
      out.offsets[group] = at & 255;
      int pos = at & 255;
      for (unsigned bits = lo; bits; bits &= bits - 1) out.perm[pos++] = ints(a.perm)[__ffs(bits) - 1];
      for (unsigned bits = hi; bits; bits &= bits - 1) out.perm[pos++] = ints(a.perm)[31 + __ffs(bits)];
    }
  }
  for (int j = (base >> 8) + lane; j <= slots; j += 32) out.offsets[j] = slots;
}
}  // namespace honeypot::qwen
