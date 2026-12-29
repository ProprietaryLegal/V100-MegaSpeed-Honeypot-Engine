// SPDX-License-Identifier: Apache-2.0
// The reading of a target layer's attention by itself (latent_quick.cuh), of keys that lie alone or, mixed, each before its index.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "latent_quick.cuh"

namespace {
using namespace honeypot::quick;
constexpr int Mixed = 356;  // bytes from key to key where their index lies between them

template <int Stride>
__global__ void __launch_bounds__(Threads, 1) quick6_kernel(const __grid_constant__ Args a) {
  if (blockIdx.x == Rows * Slices) return a.late.make();
  extern __shared__ __align__(16) uint8_t shared[];
  __shared__ __align__(16) bool kept[Slice];
  read_row<Stride>(a, shared, kept, [] { __syncthreads(); }, [] {}, [] {});
}

template <int Stride, class Door>
int32_t quick(const char* door, const Door* d, void* queue) {
  Args a;
  if (const char* wrong = given(*d, a)) return honeypot::refuse(door, wrong);
  a.out = static_cast<half*>(d->output);
  return honeypot::launch_together(door, quick6_kernel<Stride>, Rows * Slices + (a.late.rows > 0), Threads, a, queue);
}
}  // namespace

static honeypot::Kernels ready(SharedBytes, quick6_kernel<Packed>, quick6_kernel<Mixed>);

int32_t attention_latent_read(const attention_latent_read_t* d, void* queue) { return quick<Packed>(__func__, d, queue); }
int32_t attention_latent_mixed(const attention_latent_mixed_t* d, void* queue) { return quick<Mixed>(__func__, d, queue); }
