// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Copyright 2026 Proprietary Legal Intelligence LLC
#include "../common/door.hpp"
#include "../include/experts_doors.h"
#include "host.cuh"

namespace {
using namespace host_experts;

// The planner owns the first 384 flags. Validate every pick before
// posting. A layer with no selected picks never wakes the processor.
__global__ void prepare(Post a) {
  const int t = threadIdx.x;
  __shared__ unsigned count[E];
  count[t] = 0;
  __syncthreads();
  bool bad = false;
  for (int i = t; i < a.rows * 6; i += E) {
    const int id = static_cast<const int*>(a.ids)[i];
    if (unsigned(id) >= E) bad = true;
    else if (chosen(a, id)) atomicAdd(count + id, 1u);
  }
  __syncthreads();
  const bool reject = __syncthreads_or(bad || count[t] > 64);
  const int active = __syncthreads_count(count[t] != 0);
  if (!t) {
    auto* flags = static_cast<unsigned*>(a.selected);
    flags[E] = reject ? 0 : active;
    flags[E + 1] = 0;
    if (reject) atomicCAS(static_cast<unsigned*>(a.status), 0u, Fault);
  }
}

__global__ void forward(Post a) {
  if (static_cast<const unsigned*>(a.selected)[E]) send(a, a.gains, blockIdx.x, 1);
}

__global__ void receive(Sum a) {
  const int row = blockIdx.x;
  if (*static_cast<const unsigned*>(a.status)) return;
  bool active = false;
  for (int i = 0; i < 6; ++i)
    active |= chosen(a, static_cast<const int*>(a.ids)[row * 6 + i]);
  if (!active && a.add) return;
  auto* to = static_cast<half2*>(a.sum);
  const auto* reply = static_cast<const half2*>(a.mail) + Output;
  for (int i = threadIdx.x; i < Pairs; i += blockDim.x) {
    const int at = row * Pairs + i;
    const half2 x = active ? reply[at] : __float2half2_rn(0.f);
    to[at] = a.add ? __hadd2(to[at], x) : x;
  }
}

honeypot::Kernels borrowed(prepare, forward, host_experts::wait<Sum>, receive);
}

int32_t experts_host_post(const experts_host_post_t* a, void* queue) {
  if (int e = honeypot::launch(__func__, prepare, 1, host_experts::E, *a, queue)) return e;
  return honeypot::launch(__func__, forward, a->rows, 256, *a, queue);
}

int32_t experts_host_sum(const experts_host_sum_t* a, void* queue) {
  if (int e = honeypot::launch(__func__, host_experts::wait<host_experts::Sum>, 1, 1, *a, queue)) return e;
  return honeypot::launch(__func__, receive, a->rows, 256, *a, queue);
}
