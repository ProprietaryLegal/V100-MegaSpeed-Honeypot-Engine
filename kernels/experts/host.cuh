// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Copyright 2026 Proprietary Legal Intelligence LLC
// PLI Labs V-4 v41ram/mailbox.h and card.cu. A board has one outstanding
// ticket. The stream consumes the sum before the next layer can post.
#pragma once
#include "../common/count.cuh"
#include "../common/mailbox.cuh"
#include "placed.cuh"
#include <cuda_fp16.h>

namespace host_experts {
using namespace honeypot::mailbox;
using Write = experts_host_six_t;
using Post = experts_host_post_t;
using Sum = experts_host_sum_t;
constexpr int E = Experts;
constexpr unsigned Fault = 29;

// What the processor is asked for a route: the expert, and from bit 16 on how
// many tiles of its gate and of its up the cards compute themselves, the first ones. The processor computes the others.
constexpr unsigned Nothing = ~0u;
constexpr int Tiles = 18, Shift = 16;

__device__ __forceinline__ bool missing(const Write& a, int id) { return placed::slot(a, id) < 0; }
template<class A>
__device__ __forceinline__ bool chosen(const A& a, int id) {
  return unsigned(id) < E && static_cast<const unsigned*>(a.selected)[id];
}
template<class A>
__device__ __forceinline__ unsigned asked(const A& a, int route) {
  const int id = static_cast<const volatile int*>(a.ids)[route];
  return chosen(a, id) ? unsigned(id) : Nothing;
}

// How many tiles of a missing expert the cards compute, with its weights by PCIe, while the processor computes the rest: so many that both
// are likely to end together, as the processor has learned for this kind of layer (crates/deepseek/src/processor/learned.rs). All four cards
// have the same table and so the same answer. Whole experts first, those with the most rows, for a row more costs the processor something
// and the cards next to nothing; then a part of one more, in steps of the five groups that a sum of the third matrix has.
constexpr int Sizes = 6;
__device__ __forceinline__ int kind_of(int experts, int routes) {
  return (experts < 5 ? experts - 1 : experts < 7 ? 4 : 5) + (routes > experts ? Sizes : 0);
}
// `named`: a missing route's expert, and no two alike for the others. `leads`: this route speaks for its expert.
struct Division {
  int named[Routes], lead[Routes];
};
__device__ __forceinline__ int tiles(const unsigned char* shares, Division& d, bool miss, bool& leads) {
  const int t = threadIdx.x;
  int first = t, rows = 0;
  if (t < Routes) {
    const int mine = d.named[t];
#pragma unroll 4
    for (int u = Routes - 1; u >= 0; --u)
      if (d.named[u] == mine) first = u, ++rows;
    leads = miss && first == t;
    d.lead[t] = leads ? rows * 64 + 63 - t : 0;
  }
  __syncthreads();
  if (!miss) return 0;
  const int mine = d.lead[first];
  int experts = 0, routes = 0, before = 0;
#pragma unroll 4
  for (int u = 0; u < Routes; ++u) {
    const int v = d.lead[u];
    experts += v > 0, routes += v >> 6, before += v > mine;
  }
  const int own = shares[kind_of(experts, routes)] * experts / 4 - Tiles * before;
  return own >= Tiles - 1 ? Tiles : own < 3 ? 0 : (own + 2) / 5 * 5;
}

// This card's quarter of a round's rows to the processor, and its bell. One block does it while the layer's experts are being chosen.
__device__ __forceinline__ void rows_out(const Write& a) {
  constexpr int Line = Pairs / 4, Own = Line / Cards;  // vectors of four words, eight columns
  const auto* from = static_cast<const uint4*>(a.hidden);
  auto* words = static_cast<unsigned*>(a.mail);
  auto* to = reinterpret_cast<uint4*>(words + Input);
  for (int i = threadIdx.x; i < a.rows * Own; i += blockDim.x) {
    const int at = i / Own * Line + a.rank * Own + i % Own;
    to[at] = from[at];
  }
  __syncthreads();
  if (!threadIdx.x) release(words + Bells + a.rank, number(a.turn, a.layer));
}

// The routes of a layer that misses some: what is asked for each, and its gain. `whole`: how many missing experts the cards have for themselves, and their routes << 8.
// All cards know them, the first one says them.
__device__ __forceinline__ void ask(const Write& a, const unsigned (&asks)[Routes], int whole) {
  const int t = threadIdx.x;
  if (a.rank || t > Routes) return;
  auto* slots = reinterpret_cast<volatile uint64_t*>(static_cast<unsigned*>(a.mail) + Asks);
  uint64_t high, low;
  if (t < Routes) high = t < a.rows * 6 ? static_cast<const volatile unsigned*>(a.weights)[t] : 0, low = asks[t];
  else high = number(a.turn, a.layer), low = unsigned(a.layer) | unsigned(a.rows) << 6 | unsigned(whole) << 12;
  slots[t] = high << 32 | There | low;
}

// A prompt has one block per row and the last one publishes all the preceding stores.
template<class A>
__device__ __forceinline__ void send(const A& a, const void* gains, int row) {
  const int t = threadIdx.x;
  auto* words = static_cast<unsigned*>(a.mail);
  auto* selected = static_cast<unsigned*>(a.selected);
  bool use = false;
  if (t < 6) {
    const int p = 6 * row + t;
    const unsigned word = asked(a, p);
    use = word != Nothing;
    words[Picks + 2 * p] = word;
    if (use) words[Picks + 2 * p + 1] = static_cast<const volatile unsigned*>(gains)[p];
  }
  if (__syncthreads_or(use)) {
    const int base = row * Pairs;
    for (int i = t; i < Pairs; i += blockDim.x)
      words[Input + base + i] = static_cast<const unsigned*>(a.hidden)[base + i];
  }
  __syncthreads();
  if (t) return;
  if (honeypot::count_up(selected + E + 1) + 1 != unsigned(a.rows)) return;
  const unsigned ticket = acquire(words + Done) + 1;
  words[1] = a.layer;
  words[2] = a.rows;
  words[3] = 0;
  selected[E + 1] = ticket;
  release(words, ticket);
}

template<class A>
__global__ void wait(A a) {
  const auto* selected = static_cast<const unsigned*>(a.selected);
  if (!selected[E]) return;
  const auto* words = static_cast<const unsigned*>(a.mail);
  const unsigned ticket = selected[E + 1];
  uint64_t start;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  while (acquire(words + Done) != ticket) {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (now - start > honeypot::Patience) {
      atomicCAS(static_cast<unsigned*>(a.status), 0u, Fault);
      return;
    }
    if (*static_cast<const volatile unsigned*>(a.status)) return;  // in an earlier layer: nothing that comes counts any more
    __nanosleep(256);
  }
  if (acquire(words + Failed)) atomicCAS(static_cast<unsigned*>(a.status), 0u, Fault);
}
}  // namespace host_experts
