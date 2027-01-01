// SPDX-License-Identifier: Apache-2.0
// Brought in with bank.cuh. No extra read of the host for a directory,
// and no modification of the owner's place numbers or promotion history.
#pragma once

namespace {
__global__ void refill(experts_refill_t a) {
  constexpr int Places = 40 * keeper::Count;
  __shared__ unsigned taken[(Places + 31) / 32];
  __shared__ int where[keeper::Count];
  __shared__ int invalid;
  if (!threadIdx.x) invalid = 0;
  for (int i = threadIdx.x; i < (Places + 31) / 32; i += blockDim.x) taken[i] = 0;
  __syncthreads();
  const auto* directory = static_cast<const int*>(a.places);
  for (int k = threadIdx.x; k < keeper::Count; k += blockDim.x) {
    const int slot = directory[k];
    where[k] = slot;
    if (slot == -1) continue;
    if (unsigned(slot) >= unsigned(a.slots) || slot >= Places ||
        ((atomicOr(taken + slot / 32, 1u << (slot % 32)) >> (slot % 32)) & 1u))
      atomicExch(&invalid, 1);
  }
  __syncthreads();
  if (invalid) return bank::fault(a);
  const int at = blockIdx.x * blockDim.x + threadIdx.x;
  for (int k = 0; k < keeper::Count; ++k) {
    const int slot = where[k];
    if (slot >= 0) {
      keeper::copy(placed::among(a.source, keeper::Count, k),
                   placed::in_place(a.cache, slot), at, CopyThreads);
    }
  }
}
honeypot::Kernels restored(refill);
}  // namespace

int32_t experts_refill(const experts_refill_t* a, void* queue) {
  if (a->layer >= 20 && a->layer < 29) return honeypot::refuse(__func__, "layer has no loan");
  return honeypot::launch(__func__, refill, CopyThreads / 128, 128, *a, queue);
}
