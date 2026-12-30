// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "movement.cuh"
#include "sweep_filter.cuh"

namespace ahead {
using Group = experts_ahead_read_t;
constexpr int Count = keeper::Count;
constexpr int CopyThreads = 2048;

// A positive tag identifies a fully prefetched layer by its number plus
// one. The negative of that tag reserves an unfinished bank. In that
// state through is the first row whose attention still owes a copy.
// A consumed bank cannot be reused by a subsequent prompt.
struct Table {
  int tag, at[Count], size, id[191], through, pad[62];
};
static_assert(sizeof(Table) == 640 * sizeof(int));

struct Bank {
  Table* table;
  uint8_t* data;
};

__host__ __device__ inline Bank bank(const Group& a, int layer) {
  int side = layer & 1;
  return {static_cast<Table*>(a.tables) + side,
          static_cast<uint8_t*>(a.pool) + side * a.width * placed::Total};
}

__device__ __forceinline__ void fault(const Group& a) {
  atomicCAS(static_cast<unsigned*>(a.status), 0u, placed::BadPlacement);
}

// Between two groups a writer can replace slots. Keep every correct
// arrival at its old address, then assign the holes to newly absent IDs.
// No requests or scores are taken from the writer's earlier directory.
template<bool Split>
__device__ __forceinline__ void prepare(Group a, const unsigned* selected = nullptr) {
  const int t = threadIdx.x;
  auto* active = bank(a, a.layer).table;
  auto* next = bank(a, a.layer + 1).table;
  auto* requests = static_cast<int*>(a.plan);
  const auto* ids = static_cast<const int*>(a.group_ids);
  const auto* places = static_cast<const int*>(a.places);
  const auto* future = static_cast<const int*>(a.future_places);
  __shared__ int seen[Count], occupied[Count], reserved[Count], missing[Count], later[Count];
  seen[t] = occupied[t] = reserved[t] = 0;
  __syncthreads();
  for (int i = t; i < a.group_rows * 6; i += Count) {
    const int id = ids[i];
    if (unsigned(id) < Count) atomicExch(seen + id, 1);
    else atomicCAS(static_cast<unsigned*>(a.status), 0u, 22u);
  }
  const int slot = places[t];
  if (slot < -1 || slot >= a.slots || (slot >= 0 && atomicExch(occupied + slot, 1))) fault(a);
  later[t] = sweep_filter::fetch(future, selected ? selected + Count + 2 : nullptr, t);
  __syncthreads();
  if (t < a.slots && !occupied[t]) fault(a);
  const bool need = seen[t] && sweep_filter::fetch(places, selected, t);
  int here = need && active->tag == a.layer + 1 ? active->at[t] : -1;
  if (here < -1 || here >= a.width || (here >= 0 && atomicExch(reserved + here, 1))) {
    fault(a);
    here = -1;
  }
  missing[t] = need && here < 0;
  __syncthreads();
  requests[t] = -1;
  if (missing[t]) {
    int before = 0;
    for (int i = 0; i < t; ++i) before += missing[i];
    for (int i = 0; i < a.width; ++i) {
      if (!reserved[i] && before-- == 0) {
        here = i;
        break;
      }
    }
    if (here < 0) fault(a);
    requests[t] = here;
  }
  active->at[t] = here;

  // This group finishes before another changes either directory. All
  // absent quarters of the following layer can therefore travel now.
  int n = 0;
  if (later[t] || t == Count - 1)
    for (int i = 0; i < t; ++i) n += later[i];
  next->at[t] = -1;
  if (later[t]) {
    if (n < a.width) {
      next->at[t] = n;
      next->id[n] = t;
    } else fault(a);
  }
  if (t == Count - 1) {
    active->tag = 0;
    next->tag = future ? (Split ? -1 : 1) * (a.layer + 2) : 0;
    next->through = 0;
    next->size = min(n + later[t], a.width);
  }
}

__global__ void begin(Group a) { prepare<false>(a); }

// Same four planes as the resident cache. The only difference here is
// that the destination holds a complement, never all 384 quarters.
__host__ __device__ inline keeper::Request planes(const Group& a, const void* source, int width) {
  const auto* gate = static_cast<const uint8_t*>(source);
  const auto* down = gate + width * placed::GateBytes;
  return {a.status, a.group_rows, a.group_ids, a.slots, a.places, a.history, a.mid, a.cache,
          gate, gate + width * placed::Gate, down, down + width * placed::Down};
}

__global__ void complete(Group a) {
  const int id = blockIdx.y;
  const int position = static_cast<const int*>(a.plan)[id];
  if (position < 0) return;
  auto r = planes(a, a.source, Count);
  r.slots = a.width;
  r.cache = bank(a, a.layer).data;
  keeper::copy(r, {position, -1, id, keeper::Phase::Arriving},
               blockIdx.x * blockDim.x + threadIdx.x, blockDim.x * gridDim.x);
}

struct Read : experts_placed_read_t {
  const Table* current;
  const Table* next;
  keeper::Request transfer;
  int index, pieces;
};

// Gate and down each send a stripe of the next layer. They touch
// disjoint quarters, distinct from the entire bank of the active layer.
template<bool Down>
__device__ __forceinline__ void send(const Read& a) {
  if (!a.next) return;
  const int at = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = a.index * 2 + Down; i < a.next->size; i += 2 * a.pieces) {
    const int expert = a.next->id[i];
    keeper::copy(a.transfer, {i, -1, expert, keeper::Phase::Arriving}, at, CopyThreads);
  }
}

// Only current arrivals, already in the compact bank, are eligible to
// be promoted. The original ID in the batch survives for publication.
__global__ void promote(Group a) {
  auto source = bank(a, a.layer);
  auto r = planes(a, source.data, a.width);
  const auto* batch = static_cast<const keeper::Batch*>(a.mid);
  for (int i = 0; i < batch->count; ++i) {
    auto move = batch->list[i];
    move.next_id = source.table->at[move.next_id];
    if (unsigned(move.next_id) >= unsigned(a.width)) {
      fault(a);
      return;
    }
    keeper::copy(r, move, blockIdx.x * blockDim.x + threadIdx.x, blockDim.x * gridDim.x);
  }
}
}  // namespace ahead
