// SPDX-License-Identifier: Apache-2.0
// Target-layer attention for up to eight rows of up to four chats in one launch (from latent_quick.cuh).
//
// Each row of the round gets ten blocks (rows * 10 <= 80, no late block). With 92 KiB dynamic shared memory
// and 256 threads, one block fits on each of V100's 80 SMs, so all <= 80 blocks are co-resident via
// launch_together (cudaLaunchCooperativeKernel), which waits at launch if a concurrent prompt-read queue
// holds SMs so no partial grid enters and spins. Within each row, the two non-waiting window blocks come
// first (raw slice 0, 1 -> slice 8, 9), followed by the eight waiting far blocks (raw slice 2..9 -> 0..7):
// every row's ten blocks stay contiguous and its window producers finish without waiting.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "latent_quick.cuh"

namespace {
using namespace honeypot::quick;
constexpr int Mixed = 356;
constexpr int MaxChats = 4;

struct Chat {
  half* ring;
  const int64_t* positions;
  const bool* valid;
  const float* angles;
  const uint8_t* cache;
  int rows;
  int first;
};

struct MultiArgs {
  unsigned* status;
  const half* q;
  const half* low;
  const float* norm;
  const float* sink;
  const int* topk;
  uint32_t* scores;
  unsigned* taken;
  half* zero;
  half* out;
  int rows, groups, ratio;
  Chat chat[MaxChats];
};

__global__ void __launch_bounds__(Threads, 1) eight_mixed_kernel(const __grid_constant__ MultiArgs m) {
  if (!blockIdx.x && m.rows < 8) {
    uint4* const tail = reinterpret_cast<uint4*>(m.out + size_t(m.rows) * Heads * Dim);
    const int n = (8 - m.rows) * (Heads * Dim / 8);
    for (int i = threadIdx.x; i < n; i += Threads) tail[i] = make_uint4(0, 0, 0, 0);
  }
  extern __shared__ __align__(16) uint8_t shared[];
  __shared__ __align__(16) bool kept[Slice];
  const int round_row = blockIdx.x / Slices;
  const int raw_slice = blockIdx.x % Slices;
  // Two non-waiting window blocks first, then the eight waiting far blocks of the row.
  const int slice = raw_slice < 2 ? Outs + raw_slice : raw_slice - 2;

  int c = 0;
#pragma unroll
  for (int k = 1; k < MaxChats; ++k)
    if (m.chat[k].rows > 0 && round_row >= m.chat[k].first) c = k;
  const Chat& ch = m.chat[c];
  const int first = ch.first;
  const int local_row = round_row - first;

  Args a{};
  a.status = m.status;
  a.q = m.q + size_t(first) * Heads * Dim;
  a.low = m.low + size_t(first) * Dim;
  a.norm = m.norm;
  a.ring = ch.ring;
  a.positions = ch.positions;
  a.valid = ch.valid;
  a.topk = m.topk + size_t(first) * Far;
  a.hot = ch.cache;
  a.sink = m.sink;
  a.angles = ch.angles;
  a.scores = m.scores + size_t(first) * Heads * Keys;
  a.taken = m.taken + size_t(first) * 2 * Chains;
  a.made = m.zero;
  a.out = m.out + size_t(first) * Heads * Dim;
  a.rows = m.groups;
  a.ratio = m.ratio;
  a.insert = true;

  read_row_of<Mixed, true>(a, local_row, slice, ch.rows, shared, kept, [] { __syncthreads(); }, [] {}, [] {});
}
}  // namespace

static honeypot::Kernels ready(SharedBytes, eight_mixed_kernel);

int32_t attention_eight_mixed(const attention_eight_mixed_t* d, void* queue) {
  if (d->rows < 1 || d->rows > 8) return honeypot::refuse(__func__, "rows must be 1..8");
  if (d->ratio < 1 || d->ratio > 2 || d->groups < 1 || d->groups > 1048576)
    return honeypot::refuse(__func__, "invalid compression ratio or cache size");

  void* const rings[MaxChats] = {d->ring0, d->ring1, d->ring2, d->ring3};
  const void* const positions[MaxChats] = {d->positions0, d->positions1, d->positions2, d->positions3};
  const void* const valids[MaxChats] = {d->valid0, d->valid1, d->valid2, d->valid3};
  const void* const angles[MaxChats] = {d->angles0, d->angles1, d->angles2, d->angles3};
  const void* const caches[MaxChats] = {d->cache0, d->cache1, d->cache2, d->cache3};

  MultiArgs m{};
  m.status = static_cast<unsigned*>(d->status);
  m.q = static_cast<const half*>(d->query);
  m.low = static_cast<const half*>(d->raw);
  m.norm = static_cast<const float*>(d->norm);
  m.sink = static_cast<const float*>(d->sink);
  m.topk = static_cast<const int*>(d->chosen);
  m.scores = static_cast<uint32_t*>(d->scores);
  m.taken = static_cast<unsigned*>(d->taken);
  m.zero = static_cast<half*>(const_cast<void*>(d->zero));
  m.out = static_cast<half*>(d->output);
  m.rows = d->rows;
  m.groups = d->groups;
  m.ratio = d->ratio;

  int sum = 0;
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
    if (!rings[c] || !positions[c] || !valids[c] || !angles[c] || !caches[c])
      return honeypot::refuse(__func__, "missing per-chat pointer for active chat");
    m.chat[c].ring = static_cast<half*>(rings[c]);
    m.chat[c].positions = static_cast<const int64_t*>(positions[c]);
    m.chat[c].valid = static_cast<const bool*>(valids[c]);
    m.chat[c].angles = static_cast<const float*>(angles[c]);
    m.chat[c].cache = static_cast<const uint8_t*>(caches[c]);
    m.chat[c].rows = n;
    m.chat[c].first = sum;
    sum += n;
  }
  if (sum != d->rows) return honeypot::refuse(__func__, "sum of chat counts must equal rows");

  return honeypot::launch_together(__func__, eight_mixed_kernel, d->rows * Slices, Threads, m, queue);
}
