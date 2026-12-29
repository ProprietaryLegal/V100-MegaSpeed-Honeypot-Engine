// SPDX-License-Identifier: Apache-2.0
// Each rank produced a quarter of the rows. Send the ten choices and
// weights with their 768-wide input before any expert uses the row.
#include "../include/experts_doors.h"
#include "../links/exchange.cuh"

namespace honeypot::nano_join {
using namespace honeypot::links;

constexpr int Bytes = 10 * 4 * 2 + 768 * 2;

struct Batch {
  Group g;
  uint4 shape;
  int picks, vectors;
  const uint4 *local_ids, *local_gains, *local_latent;
  uint4 *ids, *gains, *latent;

  __device__ uint4 own(int j) const {
    if (j < picks) return local_ids[j];
    if (j < 2 * picks) return local_gains[j - picks];
    return local_latent[j - 2 * picks];
  }

  __device__ uint4* at(int rank, int j) const {
    if (j < picks) return ids + rank * picks + j;
    if (j < 2 * picks) return gains + rank * picks + j - picks;
    return latent + rank * (vectors - 2 * picks) + j - 2 * picks;
  }
};

__global__ void give(Batch b) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= b.vectors) return;
  const Group& g = b.g;
  const Epoch next = g.here()->generation + 1;
  const uint4 word = b.own(j);
  *b.at(g.rank, j) = word;
#pragma unroll
  for (int i = 1; i < 4; ++i) g.slot((g.rank + i) & 3, g.rank, next)[j] = word;
}

__global__ void take(Batch b) {
  __shared__ Epoch ready;
  const Group& g = b.g;
  if (!threadIdx.x) ready = meet(g, b.shape, blockIdx.x, gridDim.x);
  __syncthreads();
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (!ready || j >= b.vectors) return;
#pragma unroll
  for (int i = 1; i < 4; ++i) {
    int from = (g.rank + i) & 3;
    *b.at(from, j) = g.slot(g.rank, from, ready)[j];
  }
}

// Ten picks fill five pairs even when a rank ends on an odd row.
// Each peer gets its own fixed slot. The last vector sent belongs to a
// real row, so no rank consumes an uninitialised gain or latent.
struct Tail {
  Group g;
  uint4 shape;
  experts_nano_read_tail_t d;
  static constexpr int Pairs = Bytes / sizeof(uint2);

  __device__ int length(int r) const { return d.rows / 4 + (r < d.rows % 4); }

  __device__ uint2* target(int rank, int i) const {
    int first = rank * (d.rows / 4) + min(rank, d.rows % 4);
    int picks = 5 * length(rank);
    if (i < picks) return static_cast<uint2*>(d.ids) + first * 5 + i;
    if (i < 2 * picks) return static_cast<uint2*>(d.gains) + first * 5 + i - picks;
    return static_cast<uint2*>(d.latent) + first * 192 + i - 2 * picks;
  }
};

__global__ void post_tail(Tail b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const auto& g = b.g;
  int rows = b.length(g.rank);
  if (i >= rows * Tail::Pairs) return;
  const auto& d = b.d;
  uint2 v = i < 5 * rows ? static_cast<const uint2*>(d.local_ids)[i]
          : i < 10 * rows ? static_cast<const uint2*>(d.local_gains)[i - 5 * rows]
                          : static_cast<const uint2*>(d.local_latent)[i - 10 * rows];
  *b.target(g.rank, i) = v;
  const Epoch next = g.here()->generation + 1;
#pragma unroll
  for (int k = 1; k < 4; ++k)
    reinterpret_cast<uint2*>(g.slot((g.rank + k) & 3, g.rank, next))[i] = v;
}

__global__ void take_tail(Tail b) {
  __shared__ Epoch ready;
  const auto& g = b.g;
  if (!threadIdx.x) ready = meet(g, b.shape, blockIdx.x, gridDim.x);
  __syncthreads();
  if (!ready) return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll
  for (int k = 1; k < 4; ++k) {
    int r = (g.rank + k) & 3;
    if (i < b.length(r) * Tail::Pairs)
      *b.target(r, i) = reinterpret_cast<const uint2*>(g.slot(g.rank, r, ready))[i];
  }
}

static Kernels brought(give, take, post_tail, take_tail);
}  // namespace honeypot::nano_join

int32_t experts_nano_read_tail(const experts_nano_read_tail_t* d, void* queue) {
  using namespace honeypot::nano_join;
  constexpr char name[] = "experts_nano_read_tail";
  if (d->cards != 4 || d->rows < 512 || d->rows > 4096)
    return honeypot::refuse(name, "expected four cards and 512 to 4096 rows");
  if ((uintptr_t(d->ids) | uintptr_t(d->gains) | uintptr_t(d->latent) |
       uintptr_t(d->local_ids) | uintptr_t(d->local_gains) | uintptr_t(d->local_latent)) & 7)
    return honeypot::refuse(name, "the three row arrays require 8-byte alignment");
  int n = quarter(d->rows);
  if (auto why = invalid(*d, n * Bytes)) return honeypot::refuse(name, why);
  Group g = group(*d);
  Tail b{g, described(g, {Job::Stage, d->rows, 768, 10, Tail::Pairs}), *d};
  int blocks = (n * Tail::Pairs + 255) / 256;
  if (int rc = honeypot::launch(name, post_tail, blocks, 256, b, queue)) return rc;
  return honeypot::launch(name, take_tail, blocks, 256, b, queue);
}

int32_t experts_nano_read_join(const experts_nano_read_join_t* d, void* queue) {
  using namespace honeypot::nano_join;
  constexpr char name[] = "experts_nano_read_join";
  if (d->cards != 4 || d->rows < 512 || d->rows > 4096 || d->rows % 512)
    return honeypot::refuse(name, "expected four cards and whole 512-row tiles");
  if ((uintptr_t(d->ids) | uintptr_t(d->gains) | uintptr_t(d->latent) |
       uintptr_t(d->local_ids) | uintptr_t(d->local_gains) | uintptr_t(d->local_latent)) & 15)
    return honeypot::refuse(name, "the three quarter rows require 16-byte alignment");
  int n = d->rows / 4;
  if (auto why = invalid(*d, n * Bytes)) return honeypot::refuse(name, why);
  Group g = group(*d);
  Batch b{g, described(g, {Job::Stage, d->rows, 768, 10, Bytes}), n * 40 / 16, n * Bytes / 16,
          static_cast<const uint4*>(d->local_ids), static_cast<const uint4*>(d->local_gains),
          static_cast<const uint4*>(d->local_latent), static_cast<uint4*>(d->ids), static_cast<uint4*>(d->gains), static_cast<uint4*>(d->latent)};
  const int blocks = (b.vectors + 255) / 256;
  if (int rc = honeypot::launch(name, give, blocks, 256, b, queue)) return rc;
  return honeypot::launch(name, take, blocks, 256, b, queue);
}
