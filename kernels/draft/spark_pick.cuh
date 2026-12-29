// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41dk23_ops/pick.cuh. Changed for Honeypot.
// The largest (value, token) pair a row over four cards' vocabulary shards, without a
// collective: each card pushes its pairs into the other three cards' mailboxes and reads
// theirs from its own. The protocol is transition.cu's: two epochs, one writer a slot, a
// reserved word for "nothing yet". The word is 3.4e38 as a value and no token id.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "spark_card.cuh"
// PLI Labs, engine 4784adc3, v41dk23_ops/draft.h. Expanded for copied rows.
namespace dk {
constexpr int kPickRows = 16;
constexpr size_t kPickBoxBytes = 16 + 2 * 4 * (kPickRows / 2) * 16;
struct PickBox;
struct AcceptArgs {
  PickBox* box[4];
  int rank, rows, start, count, stride;  // this card's ids are start..start + count - 1
  const half* logits;                    // [rows, >= count]
  const float* temperature;              // [1], 0: greedy
  const int64_t *key, *positions;        // [1], [rows]
  const int* drafts;                     // drafts[r + 1] was guessed for row r
  int2* scratch;                         // [rows, chunks]
  int* arrived;                          // zero between launches
  int64_t* tokens;                       // [width], zero past the rows
  int width;
  int dead;                              // a draft that is never confirmed (live rows), or -1
  int* kept;                             // drafts confirmed, plus one
};
}  // namespace dk

struct alignas(16) dk::PickBox {
  uint32_t epoch[4];
  uint4 data[2][4][dk::kPickRows / 2];  // two rows a packet: value, id, value, id
};
static_assert(sizeof(dk::PickBox) == dk::kPickBoxBytes);

namespace {
constexpr uint32_t kNone = 0x7f7f7f7fu;

struct Best {
  float value;
  int id;
};
// Largest value, lowest id on a tie: torch.argmax's and triton's order.
__device__ __forceinline__ Best better(Best a, Best b) {
  const bool other = b.value > a.value || (b.value == a.value && b.id < a.id);
  return other ? b : a;
}
__device__ __forceinline__ Best warp_best(Best a) {
#pragma unroll
  for (int i = 16; i; i >>= 1)
    a = better(a, {__shfl_xor_sync(~0u, a.value, i), __shfl_xor_sync(~0u, a.id, i)});
  return a;
}
// Threads 0..(rows + 1) / 2 - 1 of one block carry a packet each; `row` is in shared memory
// and holds this card's pair a row on entry, the four cards' on return. Every thread calls.
// `again`: whether to go on waiting, asked after every look at a packet that is not there.
template <class Boxes, class Again>
__device__ __forceinline__ void exchange(const Boxes& box, int rank, Best* row, int rows, Again&& again) {
  const int t = threadIdx.x;
  const uint32_t epoch = box[rank]->epoch[0] & 1u;
  __syncthreads();
  if (t < (rows + 1) / 2) {
    const Best a = row[2 * t], b = 2 * t + 1 < rows ? row[2 * t + 1] : Best{0.f, 0};
    const uint4 own = make_uint4(__float_as_uint(a.value), uint32_t(a.id),
                                 __float_as_uint(b.value), uint32_t(b.id));
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (k != rank) put_packet(&box[k]->data[epoch][rank][t], own);
    uint4 w[4];
    bool wait;
    do {
      wait = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        w[k] = k == rank ? own : get_packet(&box[rank]->data[epoch][k][t]);
        wait |= w[k].x == kNone || w[k].y == kNone || w[k].z == kNone || w[k].w == kNone;
      }
    } while (wait && again());
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (k != rank)
        put_packet(&box[rank]->data[epoch][k][t], make_uint4(kNone, kNone, kNone, kNone));
    Best u{__uint_as_float(w[0].x), int(w[0].y)}, v{__uint_as_float(w[0].z), int(w[0].w)};
#pragma unroll
    for (int k = 1; k < 4; ++k) {
      u = better(u, {__uint_as_float(w[k].x), int(w[k].y)});
      v = better(v, {__uint_as_float(w[k].z), int(w[k].w)});
    }
    row[2 * t] = u;
    if (2 * t + 1 < rows) row[2 * t + 1] = v;
  }
  __syncthreads();
  if (!t) box[rank]->epoch[0] = epoch ^ 1u;
}
__device__ __forceinline__ void exchange(dk::PickBox* const* box, int rank, Best* row, int rows) {
  exchange(box, rank, row, rows, [start = now()] {
    look(start, "DSpark token exchange", 0);
    return true;
  });
}

// The engine's keyed draws (vllm/v1/spec_decode/coupled_draw.py) on 32-bit lanes.
__device__ __forceinline__ uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  return x ^ (x >> 16);
}
__device__ __forceinline__ uint32_t row_seed(int64_t key, int64_t position) {
  const uint32_t hi = mix32(uint32_t(uint64_t(key) >> 32) ^ 0x9E3779B9u);
  return mix32(mix32(uint32_t(key) ^ hi) ^ uint32_t(position));
}
__device__ __forceinline__ float keyed_noise(uint32_t seed, uint32_t token) {
  const uint32_t h = mix32(mix32(seed ^ token) ^ (seed + 0x6A09E667u));
  const float u = __fmul_rn(__fadd_rn(float(h >> 9), 0.5f), 1.0f / 8388608.0f);
  return -logf(-logf(u));
}
}  // namespace
