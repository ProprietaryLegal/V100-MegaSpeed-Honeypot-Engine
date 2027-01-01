// SPDX-License-Identifier: Apache-2.0
// Absolute row positions and RoPE turns for up to four chats in one launch (from flash.cu::prepare).
// Runs indexed (layers 2..39) and optionally non-indexed (layers 0..1, when both=true) together:
// chats * (both ? 2 : 1) blocks of 192 threads (6 rows x 32 frequencies).
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int MaxChats = 4, Rows = 6, Threads = Rows * 32;

struct Slot {
  const int* meta;
  uint64_t* positions[2];  // [0]=indexed, [1]=near (non-indexed)
  uint8_t* valid[2];
  float* angles[2];
  int rows;
};

struct Args {
  Slot slot[MaxChats];
};

__global__ void __launch_bounds__(Threads) eight_clock_kernel(const __grid_constant__ Args a) {
  const Slot& s = a.slot[blockIdx.x];
  const int kind = blockIdx.y;  // 0 = indexed, 1 = non-indexed
  const bool indexed = kind == 0;
  const int t = threadIdx.x, r = t >> 5, i = t & 31;
  const int p = s.meta[1] + r;
  if (!i) {
    s.positions[kind][r] = uint64_t(p);
    s.valid[kind][r] = uint8_t(r < s.rows);
  }
  float theta = p * powf(indexed ? 160000.f : 10000.f, -i / 32.f);
  if (indexed) theta *= 1.f - 0.9375f * fminf(1.f, fmaxf(0.f, (i - 15) * .1f));
  float* turns = s.angles[kind] + 64 * r;
  sincosf(theta, turns + 32 + i, turns + i);
}
}  // namespace

static honeypot::Kernels ready(eight_clock_kernel);

int32_t attention_eight_clock(const attention_eight_clock_t* d, void* queue) {
  const void* const metas[MaxChats] = {d->meta0, d->meta1, d->meta2, d->meta3};
  void* const pos_i[MaxChats] = {d->positions0, d->positions1, d->positions2, d->positions3};
  void* const val_i[MaxChats] = {d->valid0, d->valid1, d->valid2, d->valid3};
  void* const ang_i[MaxChats] = {d->angles0, d->angles1, d->angles2, d->angles3};
  void* const pos_n[MaxChats] = {d->near_positions0, d->near_positions1, d->near_positions2, d->near_positions3};
  void* const val_n[MaxChats] = {d->near_valid0, d->near_valid1, d->near_valid2, d->near_valid3};
  void* const ang_n[MaxChats] = {d->near_angles0, d->near_angles1, d->near_angles2, d->near_angles3};

  Args a{};
  int chats = 0;
  bool ended = false;
  for (int c = 0; c < MaxChats; ++c) {
    const int n = d->counts[c];
    if (n < 0 || n > Rows) return honeypot::refuse(__func__, "chat row count must be 0..6");
    if (n == 0) {
      if (c == 0) return honeypot::refuse(__func__, "first chat must have at least one row");
      ended = true;
      continue;
    }
    if (ended) return honeypot::refuse(__func__, "nonzero chat count after zero");
    if (!metas[c] || !pos_i[c] || !val_i[c] || !ang_i[c])
      return honeypot::refuse(__func__, "missing indexed output pointer for active chat");
    if (d->both && (!pos_n[c] || !val_n[c] || !ang_n[c]))
      return honeypot::refuse(__func__, "missing non-indexed output pointer for active chat");
    a.slot[c].meta = static_cast<const int*>(metas[c]);
    a.slot[c].positions[0] = static_cast<uint64_t*>(pos_i[c]);
    a.slot[c].valid[0] = static_cast<uint8_t*>(val_i[c]);
    a.slot[c].angles[0] = static_cast<float*>(ang_i[c]);
    a.slot[c].positions[1] = static_cast<uint64_t*>(pos_n[c]);
    a.slot[c].valid[1] = static_cast<uint8_t*>(val_n[c]);
    a.slot[c].angles[1] = static_cast<float*>(ang_n[c]);
    a.slot[c].rows = n;
    chats = c + 1;
  }
  return honeypot::launch(__func__, eight_clock_kernel, dim3(chats, d->both ? 2 : 1), Threads, a, queue);
}
