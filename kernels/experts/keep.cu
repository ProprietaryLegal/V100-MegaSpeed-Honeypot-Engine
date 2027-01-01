// SPDX-License-Identifier: Apache-2.0
// A rank owns its directory. A move never spans two graph launches. The
// recorded stream orders selection, copies and publication, including when
// other cards on the board have no work. No block waits for another block.
#include <cuda_runtime.h>
#include <cstdint>
#include "../common/door.hpp"
#include "../include/experts_doors.h"
#include "movement.cuh"

namespace {
using keeper::Batch;
using keeper::Count;
using keeper::Move;
using keeper::Phase;
using keeper::Request;
constexpr int Places = 40 * Count;  // no pool has more

__device__ void fault(Request a) { atomicCAS(static_cast<unsigned*>(a.status), 0u, 27u); }

// The move owns the slot from withdrawal through publication. A lent slot
// may return to its owner only after its old contents have been restored.
__device__ void change(Request a, Move& m, Phase next) {
  auto* directory = static_cast<int*>(a.places);
  switch (m.phase) {
    case Phase::There:
      if (next != Phase::Leaving && next != Phase::Lent) return fault(a);
      directory[m.old_id] = -1;
      break;
    case Phase::Leaving:
      if (next != Phase::Empty) return fault(a);
      break;
    case Phase::Empty:
      if (next != Phase::Arriving) return fault(a);
      break;
    case Phase::Arriving:
      if (next != Phase::There) return fault(a);
      directory[m.next_id] = m.slot;
      break;
    case Phase::Lent:
      if (next != Phase::There) return fault(a);
      directory[m.old_id] = m.slot;
      break;
  }
  m.phase = next;
}

struct Demand {
  Request request;
  const unsigned* processor;
};

// Score in fixed point, identical on the four ranks. The weights decay by
// 3/1024 per row. Break a tie in favour of the resident then the smaller id.
template<bool Writing>
__global__ void choose(Demand demand) {
  const Request a = demand.request;
  const int id = threadIdx.x;
  auto* batch = static_cast<Batch*>(a.moves);
  auto* history = static_cast<unsigned*>(a.history);
  auto* directory = static_cast<int*>(a.places);
  const auto* picks = static_cast<const int*>(a.ids);
  // Places lie anywhere in the pool, one bit for each.
  __shared__ unsigned taken[(Places + 31) / 32];
  __shared__ int enter[Count], leave[Count];
  __shared__ unsigned long long keys[Count];
  if (!id) batch->count = 0;
  for (int i = id; i < (Places + 31) / 32; i += Count) taken[i] = 0;
  __syncthreads();
  const int slot = directory[id];
  bool bad = slot < -1 || slot >= a.slots;
  if (!bad && slot >= 0) bad = atomicOr(taken + slot / 32, 1u << (slot % 32)) >> (slot % 32) & 1;
  for (int p = id; p < a.rows * 6; p += Count) bad |= unsigned(picks[p]) >= Count;
  if (__syncthreads_or(bad)) {
    if (!id) fault(a);
    return;
  }
  // The layer keeps as many places as it has.
  const int residents = __syncthreads_count(slot >= 0);
  unsigned score = history[id];
  int visits = 0, row = 0;
  if constexpr (!Writing) {
    // 64 rows of six picks are exactly one pick per thread. Transpose
    // them into two 32-bit visit masks per expert. The earlier bounds
    // check covers all picks. Count repeated IDs in a row just once.
    __shared__ unsigned selected[2][Count];
    static_assert(Count == 64 * 6);
#pragma unroll 1
    for (; row + 64 <= a.rows; row += 64) {
      const int expert = picks[6 * row + id];
      selected[0][id] = selected[1][id] = 0;
      __syncthreads();
      const int offset = id / 6;
      atomicOr(&selected[offset / 32][expert], 1u << (offset % 32));
      __syncthreads();
      // The two words are now private to this thread. Apply the decay
      // in row order, including its rounding on every absent row.
#pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        const unsigned mask = selected[half][id];
        visits += __popc(mask);
#pragma unroll
        for (int bit = 0; bit < 32; ++bit)
          score = score - ((3 * score + 1023) >> 10) + ((mask >> bit & 1u) << 16);
      }
    }
  }
  for (; row < a.rows; ++row) {
    bool used = false;
#pragma unroll
    for (int i = 0; i < 6; ++i) used |= picks[6 * row + i] == id;
    visits += used;
    score = score - ((3 * score + 1023) >> 10) + (used ? 65536u : 0u);
  }
  history[id] = score;
  // A processor visit counts in the chat but saves no card tiles this
  // round. A later card request still competes with its full history.
  if constexpr (!Writing) {
    if (demand.processor && demand.processor[id]) visits = 0;
  }
  // flash_read.cu reads all four planes once per tile. A new slot
  // costs one such read. First save as many transfers as possible,
  // then follow the chat. The score stays below 2^25 by the decay.
  const int tall = a.rows < 1536 ? 32 : 40;
  const int saved = Writing ? 0 : (visits + tall - 1) / tall - (slot < 0);
  const uint64_t key = slot < 0 && !visits ? 0 :
      (uint64_t(saved) << 36) + (uint64_t(score) << 10) + (slot >= 0 ? 512 : 0) + (Count - id);
  keys[id] = key;
  __syncthreads();
  int rank = 0;
#pragma unroll 8
  for (int i = 0; i < Count; ++i) rank += keys[i] > key;
  const bool in = rank < residents && slot < 0;
  const bool out = rank >= residents && slot >= 0;
  enter[id] = in;
  leave[id] = out;
  __syncthreads();
  // Pair arrivals and departures by expert number. The two sets have
  // exactly the same size since the old and the new set fill the same places.
  if (in || out) {
    int nth = 0;
    for (int i = 0; i < id; ++i) nth += in ? enter[i] : leave[i];
    if (in) batch->list[nth].next_id = id;
    if (out) {
      batch->list[nth].slot = slot;
      batch->list[nth].old_id = id;
      batch->list[nth].phase = Phase::There;
      atomicAdd(&batch->count, 1);
    }
  }
  __syncthreads();
  if (id < batch->count) {
    Move& move = batch->list[id];
    change(a, move, Phase::Leaving);
    change(a, move, Phase::Empty);
    change(a, move, Phase::Arriving);
  }
}

struct Transfer {
  Request request;
  const uint8_t* carried;
};
template<bool FromWrite>
__global__ void transfer(Transfer t) {
  const Request& a = t.request;
  const auto* batch = static_cast<const Batch*>(a.moves);
  const int at = blockDim.x * blockIdx.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (int i = 0; i < batch->count; ++i) {
    const Move move = batch->list[i];
    const auto to = placed::in_place(a.cache, move.slot);
    if constexpr (!FromWrite) {
      keeper::copy(keeper::packed(a, move.next_id), to, at, stride);
    } else {
      // The chooser admits only residents and this round's misses.
      const auto* picks = static_cast<const int*>(a.ids);
      int first = 0;
      bool found = false;
      for (int j = 0; j < a.rows * 6; ++j) {
        first += picks[j] < move.next_id;
        found |= picks[j] == move.next_id;
      }
      if (!found) {
        if (!blockIdx.x && !threadIdx.x) fault(a);
        return;
      }
      keeper::copy(placed::in_place(t.carried, first), to, at, stride);
    }
  }
}

__global__ void publish(Request a) {
  auto* batch = static_cast<Batch*>(a.moves);
  if (threadIdx.x < batch->count) change(a, batch->list[threadIdx.x], Phase::There);
}

// Between two launches nothing is on its way, so a directory is all that names a place.
__global__ void forget(experts_forget_t a) {
  auto* directory = static_cast<int*>(a.places);
  for (int i = threadIdx.x; i < a.count; i += blockDim.x)
    if (directory[i] < a.own) directory[i] = -1;
}
honeypot::Kernels brought(choose<true>, choose<false>, transfer<true>, transfer<false>, publish, forget);
}  // namespace

int32_t keeper::withdraw(const char* name, const Request& a, void* queue, const void* processor) {
  const Demand demand{a, static_cast<const unsigned*>(processor)};
  return honeypot::launch(name, choose<false>, 1, Count, demand, queue);
}

int32_t keeper::finish(const char* name, const Request& a, void* queue) {
  return honeypot::launch(name, publish, 1, Count, a, queue);
}

int32_t experts_keep(const Request* a, void* queue) {
  if (int e = keeper::withdraw(__func__, *a, queue)) return e;
  if (int e = honeypot::launch(__func__, transfer<false>, 160, 128, Transfer{*a, nullptr}, queue)) return e;
  return keeper::finish(__func__, *a, queue);
}

int32_t experts_forget(const experts_forget_t* a, void* queue) {
  return honeypot::launch(__func__, forget, 1, 1024, *a, queue);
}

int32_t experts_keep_six(const experts_keep_six_t* a, void* queue) {
  const Request r{a->status, a->rows, a->ids, a->slots, a->places, a->history, a->moves, a->cache,
                  nullptr, nullptr, nullptr, nullptr};
  if (int e = honeypot::launch(__func__, choose<true>, 1, Count, Demand{r, nullptr}, queue)) return e;
  const Transfer t{r, static_cast<const uint8_t*>(a->carried)};
  if (int e = honeypot::launch(__func__, transfer<true>, 160, 128, t, queue)) return e;
  return keeper::finish(__func__, r, queue);
}
