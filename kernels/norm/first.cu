// SPDX-License-Identifier: Apache-2.0
// The first rows of a pass in one program, a block a row: the word's row of the table, straight from NVFP4; its norm
// without weights, which is what goes past the layers; and that normed again for the first layer.
#include "../common/door.hpp"
#include "../common/nvfp4.cuh"
#include "../include/norm_doors.h"
#include "eights.cuh"

namespace honeypot {
namespace {

struct First {
  const int* word;
  const uint32_t* codes;  // [words][width / 8]: eight codes, the first in the lowest bits
  const uint8_t* scales;  // [words][width / 16]
  const uint4* next;
  uint4 *past, *hidden;
  int words, width;
  float eps, scale;
};

// Code times scale is exact in FP32, times the global scale is rounded once, and once more to a half.
__device__ __forceinline__ uint4 table_eight(const First& a, int word, int i) {
  const uint32_t codes = __ldg(a.codes + size_t(word) * (a.width / 8) + i);
  const float scale = value_of_scale(__ldg(a.scales + size_t(word) * (a.width / 16) + i / 2));
  const auto pair = [&](int first) {
    const float x = value_of_code(codes >> 4 * first & 15u) * scale * a.scale;
    const float y = value_of_code(codes >> 4 * (first + 1) & 15u) * scale * a.scale;
    return as_bits(__floats2half2_rn(x, y));
  };
  return make_uint4(pair(0), pair(2), pair(4), pair(6));
}

__global__ __launch_bounds__(Threads, 2) void first_kernel(First a) {
  __shared__ float room[2][Threads / 32];
  const int eights = a.width / 8, t = threadIdx.x;
  const int word = __ldg(a.word + blockIdx.x);
  const bool known = word >= 0 && word < a.words;
  uint4* past = a.past + size_t(blockIdx.x) * eights;
  uint4* hidden = a.hidden + size_t(blockIdx.x) * eights;
  const uint4 ones = make_uint4(0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u);

  float sum = 0.f;
  for (int i = t; i < eights; i += Threads) sum += squares(known ? table_eight(a, word, i) : uint4{});
  const float first = to_unit(block_sum(sum, room[0]), a.width, a.eps);
  sum = 0.f;
  for (int i = t; i < eights; i += Threads) {
    const uint4 x = times<false>(known ? table_eight(a, word, i) : uint4{}, ones, first);
    past[i] = x;
    sum += squares(x);
  }
  const float second = to_unit(block_sum(sum, room[1]), a.width, a.eps);
  for (int i = t; i < eights; i += Threads) hidden[i] = times<true>(past[i], __ldg(a.next + i), second);
}

// Keep the single read from the mapped table in registers through the
// first norm. The rounded residual is exactly the input to the second.
__global__ __launch_bounds__(Threads, 2) void first_half(norm_first_half_t d) {
  constexpr int Width = 6656, Eights = Width / 8;
  __shared__ float room[2][Threads / 32];
  const int word = static_cast<const int*>(d.word)[blockIdx.x];
  const auto* table = static_cast<const uint4*>(d.table);
  auto* past = static_cast<uint4*>(d.past) + blockIdx.x * Eights;
  auto* hidden = static_cast<uint4*>(d.hidden) + blockIdx.x * Eights;
  const uint4 ones = make_uint4(0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u);
  uint4 x[4]{};
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = j * Threads + threadIdx.x;
    if (word >= 0 && word < d.words && i < Eights) x[j] = table[word * Eights + i];
    sum += squares(x[j]);
  }
  const float first = to_unit(block_sum(sum, room[0]), Width, d.eps);
  sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = j * Threads + threadIdx.x;
    x[j] = times<false>(x[j], ones, first);
    if (i < Eights) past[i] = x[j];
    sum += squares(x[j]);
  }
  const float second = to_unit(block_sum(sum, room[1]), Width, d.eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = j * Threads + threadIdx.x;
    if (i < Eights) hidden[i] = times<true>(x[j], static_cast<const uint4*>(d.next)[i], second);
  }
}
const Kernels kernels(first_kernel, first_half);

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t norm_first_half(const norm_first_half_t* d, void* queue) {
  return launch("norm_first_half", first_half, d->rows, Threads, *d, queue);
}

int32_t norm_first(const norm_first_t* d, void* queue) {
  constexpr char Door[] = "norm_first";
  if (d->width % 128) return refuse(Door, "width is no multiple of 128");
  const First a{static_cast<const int*>(d->word),   static_cast<const uint32_t*>(d->codes), static_cast<const uint8_t*>(d->scales),
                static_cast<const uint4*>(d->next), static_cast<uint4*>(d->past),           static_cast<uint4*>(d->hidden),
                d->words,                           d->width,                               d->eps,
                d->scale};
  return launch(Door, first_kernel, dim3(d->rows), Threads, a, queue);
}
