// SPDX-License-Identifier: Apache-2.0
// The norm behind a part of a layer, the sum, and the norm before the next part, in one program: a block a row. For
// rows of 6,656 values (Muse Glimmer), whose eights a thread can hold in registers from the first norm to the second.
#include "../common/door.hpp"
#include "../include/norm_doors.h"
#include "eights.cuh"

namespace honeypot {
namespace {

constexpr int Width = 6656;
constexpr int Eights = Width / 8;
static_assert(Eights == 3 * Threads + 64);

struct Sandwich {
  uint4 *hidden, *past;
  const uint4 *post, *next;
  float post_eps, next_eps;
};

template <bool Gemma, bool Long>
__global__ __launch_bounds__(Threads, Long ? 3 : 2) void sandwich_kernel(Sandwich a) {
  __shared__ float room[2][Threads / 32];
  const int t = threadIdx.x;
  uint4* hidden = a.hidden + size_t(blockIdx.x) * Eights + t;
  uint4* past = a.past + size_t(blockIdx.x) * Eights + t;
  const auto mine = [t](int j) { return j < 3 || t < 64; };
  uint4 x[4], r[4], post[4], next[4];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (mine(j)) {
      x[j] = hidden[j * Threads];
      r[j] = past[j * Threads];
      post[j] = __ldg(a.post + t + j * Threads);
      if constexpr (!Long) next[j] = __ldg(a.next + t + j * Threads);
      sum += squares(x[j]);
    }
  }
  const float first = to_unit(block_sum(sum, room[0]), Width, a.post_eps);
  sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (mine(j)) {
      if constexpr (Long) next[j] = __ldg(a.next + t + j * Threads);
      r[j] = plus(times<true>(x[j], post[j], first), r[j]);  // two roundings to halves, as in two programs
      past[j * Threads] = r[j];
      sum += squares(r[j]);
    }
  }
  const float second = to_unit(block_sum(sum, room[1]), Width, a.next_eps);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (mine(j)) hidden[j * Threads] = times<Gemma>(r[j], next[j], second);
}

const Kernels kernels(sandwich_kernel<false, false>, sandwich_kernel<true, false>, sandwich_kernel<false, true>, sandwich_kernel<true, true>);

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t norm_sandwich(const norm_sandwich_t* d, void* queue) {
  const Sandwich a{static_cast<uint4*>(d->hidden), static_cast<uint4*>(d->past), static_cast<const uint4*>(d->post),
                   static_cast<const uint4*>(d->next), d->post_eps, d->next_eps};
  // Beyond a few waves the extra blocks pay for delaying the second weight load.
  const auto run = d->rows >= 1024 ? (d->next_gemma ? sandwich_kernel<true, true> : sandwich_kernel<false, true>)
                                  : (d->next_gemma ? sandwich_kernel<true, false> : sandwich_kernel<false, false>);
  return launch("norm_sandwich", run, dim3(d->rows), Threads, a, queue);
}
