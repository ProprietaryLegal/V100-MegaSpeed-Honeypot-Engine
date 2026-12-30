// SPDX-License-Identifier: Apache-2.0
// One pass over the IDs of all pieces, then fetch each missing quarter
// once. No block waits for another. The directory stays fixed through
// the last read, so neither unused nor resident planes need a copy.
#include <cuda_runtime.h>
#include <cstdint>
#include "../common/door.hpp"
#include "../include/experts_doors.h"
#include "placed.cuh"

namespace {
using Gather = experts_gather_cold_t;
constexpr int Count = 384;
__global__ void requests(Gather a) {
  const auto* ids = static_cast<const int*>(a.ids);
  const auto* places = static_cast<const int*>(a.places);
  auto* need = static_cast<unsigned*>(a.requested);
  __shared__ unsigned seen[Count], occupied[Count];
  const int t = threadIdx.x;
  if (t < Count) seen[t] = occupied[t] = 0;
  __syncthreads();
  for (int at = t; at < a.rows * 6; at += blockDim.x) {
    const int id = ids[at];
    if (unsigned(id) < Count) atomicExch(seen + id, 1u);
    else atomicCAS(static_cast<unsigned*>(a.status), 0u, 22u);
  }
  if (t < Count) {
    const int slot = places[t];
    if (slot < -1 || slot >= a.slots || (slot >= 0 && atomicExch(occupied + slot, 1u)))
      atomicCAS(static_cast<unsigned*>(a.status), 0u, placed::BadPlacement);
  }
  __syncthreads();
  if (t < a.slots && !occupied[t]) atomicCAS(static_cast<unsigned*>(a.status), 0u, placed::BadPlacement);
  if (t < Count) need[t] = seen[t] && places[t] == -1;
}

template<int Bytes>
__device__ void bring(const void* source, uint8_t* panel) {
  const int first = blockIdx.y * (Bytes / 8);
  const auto* from = static_cast<const uint2*>(source) + first;
  auto* to = reinterpret_cast<uint2*>(panel) + first;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < Bytes / 8; i += gridDim.x * blockDim.x)
    to[i] = from[i];
}

__global__ void fetch(Gather a) {
  if (!static_cast<const unsigned*>(a.requested)[blockIdx.y]) return;
  auto* to = static_cast<uint8_t*>(a.panel);
  bring<placed::Gate>(a.gate, to);
  bring<placed::Gate / 16>(a.gate_scale, to + Count * placed::Gate);
  to += Count * placed::GateBytes;
  bring<placed::Down>(a.down, to);
  bring<placed::Down / 16>(a.down_scale, to + Count * placed::Down);
}

honeypot::Kernels swept(requests, fetch);
}  // namespace

int32_t experts_gather_cold(const Gather* a, void* queue) {
  if (int e = honeypot::launch(__func__, requests, 1, 512, *a, queue)) return e;
  return honeypot::launch(__func__, fetch, dim3(16, Count), 128, *a, queue);
}
