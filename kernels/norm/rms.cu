// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0): csrc/sm70/kernels/norm_quant/rmsnorm.cu (rms_norm_fp16_kernel).
//
// RMS norm of whole rows, a block a row.
#include "../common/door.hpp"
#include "../include/norm_doors.h"
#include "eights.cuh"

namespace honeypot {
namespace {

struct Rms {
  const uint4 *input, *weight;
  uint4* output;
  int width;
  float eps;
};

template <bool Gemma>
__global__ __launch_bounds__(Threads, 4) void rms_kernel(Rms a) {
  __shared__ float room[Threads / 32];
  const int eights = a.width / 8;
  const uint4* x = a.input + size_t(blockIdx.x) * eights;
  uint4* y = a.output + size_t(blockIdx.x) * eights;
  float sum = 0.f;
  for (int i = threadIdx.x; i < eights; i += Threads) sum += squares(x[i]);
  const float by = to_unit(block_sum(sum, room), a.width, a.eps);
  for (int i = threadIdx.x; i < eights; i += Threads) y[i] = times<Gemma>(x[i], __ldg(a.weight + i), by);
}

const Kernels kernels(rms_kernel<false>, rms_kernel<true>);

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t norm_rms(const norm_rms_t* d, void* queue) {
  constexpr char Door[] = "norm_rms";
  if (d->width % 8) return refuse(Door, "width is no multiple of 8");
  const Rms a{static_cast<const uint4*>(d->input), static_cast<const uint4*>(d->weight), static_cast<uint4*>(d->output), d->width, d->eps};
  return launch(Door, d->gemma ? rms_kernel<true> : rms_kernel<false>, dim3(d->rows), Threads, a, queue);
}
