// SPDX-License-Identifier: Apache-2.0
// Shared mailbox and proportional-block helpers for 8-row multi-chat index search (up to 4 chats, 8 rows).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace honeypot::search8 {
constexpr int Rows = 8, MaxChats = 4, Cards = 4, Top = 512, Stripe = Top / Cards, Room = 1024;
constexpr int Shift = 5, Bins = 65536 >> Shift;

struct Mail8 {
  unsigned count[Cards][Rows];     // places + 1, zero until posted
  uint2 place[Cards][Rows][Room];  // place + 1, score's order + 65536
};
static_assert(sizeof(Mail8) == 262272);

struct Work8 {
  int size[Rows][Bins];
  int sent[Rows];
};
static_assert(sizeof(Work8) == 16392 * sizeof(int));

__device__ __forceinline__ int owned(int n, int card) {
  return n / Top * Stripe + min(max(n % Top - card * Stripe, 0), Stripe);
}

__device__ __forceinline__ bool valid_count(unsigned count, int n, int card) {
  const int share = owned(n, card);
  return share <= Room ? count == unsigned(share + 1) : count >= Top + 1 && count <= Room + 1;
}

// Distribute `total_blocks` across `n_items` (<= 8) proportional to `weight[i]`, guaranteeing at least `min_b[i]`
// for every item with `weight[i] > 0`. Writes counts into `out[i]`. Returns total weight (0 if nothing active).
template <int MaxN>
__device__ __forceinline__ uint64_t distribute_blocks(
    int n_items, int total_blocks, const int (&weight)[MaxN], const int (&min_b)[MaxN], int (&out)[MaxN]) {
  uint64_t w_sum = 0;
  int min_sum = 0;
  int biggest = -1;
#pragma unroll
  for (int i = 0; i < MaxN; ++i) {
    out[i] = 0;
    if (i < n_items && weight[i] > 0) {
      w_sum += uint64_t(weight[i]);
      min_sum += min_b[i];
      out[i] = min_b[i];
      if (biggest < 0 || weight[i] > weight[biggest]) biggest = i;
    }
  }
  if (!w_sum) return 0;
  int rem = total_blocks - min_sum;
  if (rem > 0) {
    int used = 0;
#pragma unroll
    for (int i = 0; i < MaxN; ++i) {
      if (i < n_items && weight[i] > 0) {
        const int extra = int(uint64_t(rem) * uint64_t(weight[i]) / w_sum);
        out[i] += extra;
        used += extra;
      }
    }
    if (biggest >= 0) out[biggest] += rem - used;
  }
  return w_sum;
}

// Map `block_id` to `(item_idx, local_idx, item_blocks)`. Returns false if `block_id` has no work.
template <int MaxN>
__device__ __forceinline__ bool locate_block(
    int block_id, int n_items, const int (&alloc)[MaxN], int& item, int& local, int& count) {
  int base = 0;
#pragma unroll
  for (int i = 0; i < MaxN; ++i) {
    if (i < n_items && alloc[i] > 0) {
      if (block_id < base + alloc[i]) {
        item = i;
        local = block_id - base;
        count = alloc[i];
        return true;
      }
      base += alloc[i];
    }
  }
  return false;
}
}  // namespace honeypot::search8
