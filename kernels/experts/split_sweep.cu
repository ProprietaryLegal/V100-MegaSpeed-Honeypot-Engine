// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/experts_doors.h"
#include "host.cuh"
#include "read_cost.cuh"
#include "sweep_filter.cuh"

namespace {
using Split = experts_split_sweep_t;
using Send = experts_sweep_send_t;
using Sum = experts_sweep_sum_t;
using host_experts::E;
using host_experts::Pairs;
constexpr int Capacity = 4092;
static_assert(3 * Capacity <= E * 32);

__global__ void split(Split a) {
  using sweep_filter::heat;
  const int t = threadIdx.x;
  const auto* ids = static_cast<const int*>(a.ids);
  const auto* places = static_cast<const int*>(a.places);
  const auto* bank = static_cast<const int*>(a.active);
  auto* flags = static_cast<unsigned*>(a.selected);
  __shared__ int count[E];
  __shared__ unsigned cpu[4], bus[4];
  __shared__ uint64_t here[E], next[E], estimate[E], cost[E];
  flags[t] = flags[E + 2 + t] = 0;
  if (t < 2) flags[E + t] = 0;
  if (t < 4) {
    cpu[t] = static_cast<const unsigned*>(a.processor)[t];
    bus[t] = static_cast<const unsigned*>(a.links)[t];
  }
  count[t] = 0;
  if (a.future_places) {
    const auto* prior = static_cast<const uint16_t*>(a.priority) + a.layer * E;
    estimate[t] = 0;
    here[t] = heat(places, static_cast<const unsigned*>(a.history), prior, t);
    next[t] = heat(static_cast<const int*>(a.future_places),
                   static_cast<const unsigned*>(a.future_history), prior + E, t);
  }
  __syncthreads();
  const bool staged = bank[0] == a.layer + 1;
  bool bad = (t < 4 && (!cpu[t] || !bus[t])) || (!a.priority && !staged);
  for (int i = t; i < a.rows * 6; i += E) {
    const int id = ids[i];
    if (unsigned(id) >= E) bad = true;
    else atomicAdd(count + id, 1);
  }
  if (__syncthreads_or(bad)) {
    if (!t) atomicCAS(static_cast<unsigned*>(a.status), 0u, host_experts::Fault);
    return;
  }

  // Price the next layer's nth coldest miss by this layer's nth
  // coldest miss. An oversized job costs an on-demand transfer.
  const unsigned link = max(max(bus[0], bus[1]), max(bus[2], bus[3]));
  const uint64_t copy = uint64_t(link) * 48;
  if (a.future_places) {
    int rank = 0, following = 0, absent = 0;
    for (int i = 0; i < E; ++i) {
      rank += here[i] < here[t];
      following += next[i] < next[t];
      absent += next[i] != ~uint64_t(0);
    }
    if (places[t] == -1)
      estimate[rank] = count[t] > 64 ? copy : read_cost::price(cpu, count[t]);
    __syncthreads();
    flags[E + 2 + t] = sweep_filter::withhold(following, absent, a.rows, estimate, copy);
  }
  if (places[t] != -1 || (staged && bank[1 + t] != -1)) count[t] = 0;
  cost[t] = read_cost::price(cpu, count[t]);
  __syncthreads();

  // Only the alternating banks have a previous layer's forecast.
  // In the one bank, price every miss left after attention. Counting
  // visits bounds packed rows even when no jobs share a row.
  const bool forecast = staged && a.priority;
  if (!cost[t] || (!forecast && !read_cost::send(t, count, cost, link))) return;
  int visits = 0;
  for (int i = 0; i < E; ++i)
    if (cost[i] && (count[i] < count[t] || (count[i] == count[t] && i <= t))) visits += count[i];
  flags[t] = visits <= Capacity;
}

// One ballot per 32 consecutive rows. The prefix gives each active row
// its unique mailbox position, in piece order, before the send starts.
__global__ void compact(Send a) {
  if (*static_cast<const unsigned*>(a.status)) return;
  const int t = threadIdx.x;
  auto* flags = static_cast<unsigned*>(a.selected);
  const auto* ids = static_cast<const int*>(a.ids);
  auto* offsets = static_cast<int*>(a.offsets);
  __shared__ unsigned masks[E];
  bool bad = false;
  for (int r = t; r < E * 32; r += E) {
    bool use = false;
    if (r < a.rows) {
      for (int j = 0; j < 6; ++j) {
        const int id = ids[r * 6 + j];
        if (unsigned(id) >= E) bad = true;
        else use |= flags[id] != 0;
      }
    }
    const unsigned mask = __ballot_sync(0xffffffff, use);
    if (!(t % 32)) masks[r / 32] = mask;
  }
  __syncthreads();
  int start = 0;
  for (int i = 0; i < t; ++i) start += __popc(masks[i]);
  for (int j = 0; j < 32 && t * 32 + j < a.rows; ++j)
    offsets[t * 32 + j] = (masks[t] >> j & 1u) ? start++ : -1;
  if (__syncthreads_or(bad || start > Capacity)) {
    if (!t) {
      flags[E] = 0;
      atomicCAS(static_cast<unsigned*>(a.status), 0u, host_experts::Fault);
    }
    return;
  }
  if (t == E - 1) flags[E] = start;
}

__global__ void forward(Send a) {
  const int row = blockIdx.x;
  if (*static_cast<const unsigned*>(a.status)) return;
  const int at = static_cast<const int*>(a.offsets)[row];
  if (at < 0) return;
  // send addresses both source and mailbox by the packed index.
  // Slide only the three sources up by the number of skipped rows.
  const int skipped = row - at;
  a.hidden = static_cast<const unsigned*>(a.hidden) + skipped * Pairs;
  a.ids = static_cast<const int*>(a.ids) + skipped * 6;
  a.gains = static_cast<const float*>(a.gains) + skipped * 6;
  a.rows = static_cast<const unsigned*>(a.selected)[E];
  host_experts::send(a, a.gains, at, 1);
}

__global__ void add(Sum a) {
  if (*static_cast<const unsigned*>(a.status)) return;
  const int row = blockIdx.x;
  const int at = static_cast<const int*>(a.offsets)[row];
  if (at < 0) return;
  auto* sum = static_cast<half2*>(a.sum) + row * Pairs;
  const auto* from = static_cast<const half2*>(a.mail) + host_experts::Output + at * Pairs;
  for (int i = threadIdx.x; i < Pairs; i += blockDim.x) sum[i] = __hadd2(sum[i], from[i]);
}

honeypot::Kernels programs(split, compact, forward, host_experts::wait<Sum>, add);
}  // namespace

int32_t experts_split_sweep(const Split* a, void* queue) {
  using honeypot::launch;
  if (a->rows < 14 || a->rows > 3 * Capacity || a->layer < 0 || a->layer > 19 ||
      (a->future_places != nullptr) != (a->future_history != nullptr) ||
      (a->future_places && (!a->priority || a->layer == 19)))
    return honeypot::refuse(__func__, "invalid group or following directory");
  return launch(__func__, split, 1, E, *a, queue);
}

int32_t experts_sweep_send(const Send* a, void* queue) {
  using honeypot::launch;
  if (a->rows < 14 || a->rows > 3 * Capacity || a->layer < 0 || a->layer > 19)
    return honeypot::refuse(__func__, "invalid group");
  if (int e = launch(__func__, compact, 1, E, *a, queue)) return e;
  return launch(__func__, forward, a->rows, 256, *a, queue);
}

int32_t experts_sweep_sum(const Sum* a, void* queue) {
  if (int e = honeypot::launch(__func__, host_experts::wait<Sum>, 1, 1, *a, queue)) return e;
  return honeypot::launch(__func__, add, a->rows, 256, *a, queue);
}
