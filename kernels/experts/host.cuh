// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Copyright 2026 Proprietary Legal Intelligence LLC
// PLI Labs V-4 v41ram/mailbox.h and card.cu. A board has one outstanding
// ticket. The stream consumes the sum before the next layer can post.
#pragma once
#include "../common/count.cuh"
#include "placed.cuh"
#include <cuda_fp16.h>

namespace host_experts {
using Write = experts_host_six_t;
using Post = experts_host_post_t;
using Sum = experts_host_sum_t;
constexpr int E = 384, Pairs = 2560, Picks = 32;
constexpr int Input = Picks + 4092 * 12, Output = Input + 4092 * Pairs;
constexpr unsigned Fault = 29;

__device__ __forceinline__ unsigned acquire(const unsigned* p) {
  unsigned value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
  return value;
}

__device__ __forceinline__ bool chosen(const Write& a, int id) { return placed::slot(a, id) < 0; }
template<class A>
__device__ __forceinline__ bool chosen(const A& a, int id) {
  return unsigned(id) < E && static_cast<const unsigned*>(a.selected)[id];
}

// The writing planner handles all its rows in one block. A prompt has
// one block per row and the last one publishes all the preceding stores.
template<class A>
__device__ __forceinline__ void send(const A& a, const void* gains, int first, int count) {
  const int t = threadIdx.x;
  auto* words = static_cast<unsigned*>(a.mail);
  auto* selected = static_cast<unsigned*>(a.selected);
  for (int r = first; r < first + count; ++r) {
    bool use = false;
    if (t < 6) {
      const int p = 6 * r + t;
      const int id = static_cast<const volatile int*>(a.ids)[p];
      use = chosen(a, id);
      words[Picks + 2 * p] = use ? unsigned(id) : ~0u;
      if (use) words[Picks + 2 * p + 1] = static_cast<const volatile unsigned*>(gains)[p];
    }
    if (__syncthreads_or(use)) {
      const int base = r * Pairs;
      for (int i = t; i < Pairs; i += blockDim.x)
        words[Input + base + i] = static_cast<const unsigned*>(a.hidden)[base + i];
    }
  }
  __syncthreads();
  if (t) return;
  if constexpr (requires { a.gains; }) {
    if (honeypot::count_up(selected + E + 1) + 1 != unsigned(a.rows)) return;
  }
  const unsigned ticket = acquire(words + 16) + 1;
  words[1] = a.layer;
  words[2] = a.rows;
  selected[E + 1] = ticket;
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(words), "r"(ticket) : "memory");
}

template<class A>
__global__ void wait(A a) {
  const auto* selected = static_cast<const unsigned*>(a.selected);
  if (!selected[E]) return;
  const auto* words = static_cast<const unsigned*>(a.mail);
  const unsigned ticket = selected[E + 1];
  uint64_t start;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  while (acquire(words + 16) != ticket) {
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (now - start > honeypot::Patience) {
      atomicCAS(static_cast<unsigned*>(a.status), 0u, Fault);
      return;
    }
    __nanosleep(256);
  }
  if (acquire(words + 17)) atomicCAS(static_cast<unsigned*>(a.status), 0u, Fault);
}

// A CPU answer already includes all four quarters and the gains. Add
// it only once, on rank zero. The unchanged join sees zero for each
// omitted route on every rank, including rows left over from earlier calls.
template<class A>
__global__ void finish(A a) {
  const int row = blockIdx.x, t = threadIdx.x;
  if (!static_cast<const unsigned*>(a.selected)[E] || *static_cast<const unsigned*>(a.status)) return;
  auto* routes = static_cast<half2*>(a.routes);
  bool use = false;
#pragma unroll 1
  for (int j = 0; j < 6; ++j) {
    const int p = 6 * row + j;
    if (chosen(a, static_cast<const int*>(a.ids)[p])) {
      use = true;
      for (int i = t; i < Pairs; i += blockDim.x) routes[p * Pairs + i] = __float2half2_rn(0.f);
    }
  }
  if (use && a.mail) {
    const auto* answer = static_cast<const half2*>(a.mail) + Output;
    auto* shared = static_cast<half2*>(a.shared);
    for (int i = t; i < Pairs; i += blockDim.x) {
      const int k = row * Pairs + i;
      shared[k] = __hadd2(shared[k], answer[k]);
    }
  }
}

template<class A>
int32_t collect(const char* name, const A& a, void* queue) {
  if (a.mail) {
    if (int e = honeypot::launch(name, wait<A>, 1, 1, a, queue)) return e;
  }
  return honeypot::launch(name, finish<A>, a.rows, 256, a, queue);
}
}  // namespace host_experts
