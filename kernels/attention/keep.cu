// SPDX-License-Identifier: Apache-2.0
// K and V of the many rows of a prompt to their slots, K normed and turned: a warp for each head of a row.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "rows.cuh"
#include "muse_ink.cuh"

namespace honeypot {
namespace {

struct Keep {
  const uint2 *k, *v;
  const float* angles;
  const int *positions, *places;
  uint2 *keys, *values;
  int rows, kv_heads;  // one or two heads
  float eps;
  bool eight;
};

constexpr int Threads = 128;

template <bool Turn>
__global__ __launch_bounds__(Threads) void keep_kernel(Keep a) {
  const int warp = blockIdx.x * (Threads / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  const int row = warp >> (a.kv_heads - 1), head = warp & (a.kv_heads - 1);
  if (row >= a.rows) return;
  const int place = __ldg(a.places + row);
  if (place < 0) return;
  const size_t from = size_t(warp) * 32 + lane, to = (size_t(place) * a.kv_heads + head) * 32 + lane;
  const float* angles = Turn ? a.angles + size_t(__ldg(a.positions + row)) * Head : nullptr;
  const Kept x = kept<Turn>(__ldcs(a.k + from), __ldcs(a.v + from), angles, a.eps);
  if (a.eight) {
    muse_ink::store<ink::kv8::Key>(a.keys, to, x.key);
    muse_ink::store<ink::kv8::Value>(a.values, to, x.value);
  } else {
    a.keys[to] = x.key;
    a.values[to] = x.value;
  }
}

const Kernels kernels(keep_kernel<true>, keep_kernel<false>);

template <class Door>
Keep common(const Door& d, bool eight = false) {
  return {static_cast<const uint2*>(d.k), static_cast<const uint2*>(d.v), nullptr, nullptr, static_cast<const int*>(d.places),
          static_cast<uint2*>(d.keys),    static_cast<uint2*>(d.values),  d.rows,  d.kv_heads, d.eps, eight};
}

template <bool Turn>
int32_t go(const char* door, const Keep& a, void* queue) {
  return launch(door, keep_kernel<Turn>, dim3((a.rows * a.kv_heads + Threads / 32 - 1) / (Threads / 32)), Threads, a, queue);
}

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t attention_keep_window(const attention_keep_window_t* d, void* queue) {
  Keep a = common(*d);
  a.angles = static_cast<const float*>(d->angles);
  a.positions = static_cast<const int*>(d->positions);
  return go<true>("attention_keep_window", a, queue);
}

int32_t attention_keep_all(const attention_keep_all_t* d, void* queue) {
  return go<false>("attention_keep_all", common(*d), queue);
}

int32_t attention_keep_eight(const attention_keep_eight_t* d, void* queue) {
  return go<false>("attention_keep_eight", common(*d, true), queue);
}
