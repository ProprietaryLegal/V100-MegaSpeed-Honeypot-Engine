// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../include/experts_doors.h"
#include "placed.cuh"
#include "read_cost.cuh"

namespace {
using read_cost::Experts;
using Timing = experts_time_read_t;
using Split = experts_split_read_t;

__device__ __forceinline__ uint64_t now() {
  uint64_t ns;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
  return ns;
}

__global__ void start(Timing a) {
  *static_cast<uint64_t*>(a.ticks) = now();
}

__global__ void copy_quarters(Timing a) {
  const auto* src = static_cast<const uint4*>(a.source);
  auto* dst = static_cast<uint4*>(a.copy);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 16 * placed::Total / int(sizeof(uint4));
       i += gridDim.x * blockDim.x) dst[i] = src[i];
}

__global__ void stop(Timing a) {
  const auto ns = now() - *static_cast<const uint64_t*>(a.ticks);
  static_cast<unsigned*>(a.times)[a.rank] = unsigned((ns + 8000) / 16000);
  __threadfence_system();
}

__global__ void divide(Split a) {
  const int t = threadIdx.x;
  __shared__ int visits[Experts];
  __shared__ uint64_t cost[Experts];
  __shared__ unsigned cpu[4], bus[4];
  auto* selected = static_cast<unsigned*>(a.selected);
  visits[t] = 0;
  selected[t] = 0;
  if (t < 2) selected[Experts + t] = 0;
  if (t < 4) {
    cpu[t] = static_cast<const unsigned*>(a.processor)[t];
    bus[t] = static_cast<const unsigned*>(a.links)[t];
  }
  __syncthreads();
  bool bad = t < 4 && (!cpu[t] || !bus[t]);
  const auto* ids = static_cast<const int*>(a.ids);
  for (int i = t; i < a.rows * 6; i += Experts) {
    const int id = ids[i];
    if (unsigned(id) >= Experts) bad = true;
    else atomicAdd(visits + id, 1);
  }
  if (__syncthreads_or(bad)) {
    if (!t) atomicCAS(static_cast<unsigned*>(a.status), 0u, 29u);
    return;
  }
  if (static_cast<const int*>(a.places)[t] != -1) visits[t] = 0;
  cost[t] = read_cost::price(cpu, visits[t]);
  __syncthreads();
  const unsigned link = max(max(bus[0], bus[1]), max(bus[2], bus[3]));
  selected[t] = read_cost::send(t, visits, cost, link);
}

honeypot::Kernels split(start, copy_quarters, stop, divide);
}  // namespace

int32_t experts_time_read(const Timing* a, void* queue) {
  if (int e = honeypot::launch(__func__, start, 1, 1, *a, queue)) return e;
  if (int e = honeypot::launch(__func__, copy_quarters, 16, 128, *a, queue)) return e;
  return honeypot::launch(__func__, stop, 1, 1, *a, queue);
}

int32_t experts_split_read(const Split* a, void* queue) {
  return honeypot::launch(__func__, divide, 1, Experts, *a, queue);
}
