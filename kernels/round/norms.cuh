// SPDX-License-Identifier: Apache-2.0
// The two norms and the sum between two parts of a layer, as a step: norm/sandwich.cu, a block a row.
#pragma once

#include "../norm/eights.cuh"
#include "step.cuh"

namespace honeypot::walk {

struct NormsStep {
  uint4 *hidden, *past;
  const uint4 *post, *next;
  uint4* tap;  // the drafter reads `past` here: [rows][5] rows; null if it does not
  float post_eps, next_eps;
  int next_gemma;
  int own_past;  // nobody but the very threads of this step has written `past` in this walk, so it can be read before the step may begin
};
constexpr int NormedWidth = 6656, NormedEights = NormedWidth / 8, Taps = 5;

__device__ __forceinline__ void norms_step(Here& here) {
  float(&sums)[2][Threads / 32] = reinterpret_cast<float(&)[2][Threads / 32]>(*here.room());
  const auto n = [&]() -> const NormsStep& { return here.step().as<NormsStep>(); };
  const int t = threadIdx.x, row = here.block();
  uint4 *const hidden = n().hidden + size_t(row) * NormedEights + t, *const past = n().past + size_t(row) * NormedEights + t;
  const uint4 *const post_of = n().post + t, *const next_of = n().next + t;
  const auto each = [&](const auto& what) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j * Threads + t < NormedEights) what(j);
  };
  uint4 x[4] = {}, r[4] = {}, post[4] = {}, next[4] = {};
  const auto read_past = [&] { each([&](int j) { r[j] = __ldcg(past + j * Threads); }); };
  if (n().own_past) read_past();
  each([&](int j) {
    post[j] = __ldg(post_of + j * Threads);
    next[j] = __ldg(next_of + j * Threads);
  });
  here.wait();
  if (!n().own_past) read_past();
  each([&](int j) { x[j] = __ldcg(hidden + j * Threads); });

  float sum = 0.f;
  each([&](int j) { sum += squares(x[j]); });
  const float first = to_unit(block_sum(sum, sums[0]), NormedWidth, n().post_eps);
  sum = 0.f;
  each([&](int j) {
    r[j] = plus(times<true>(x[j], post[j], first), r[j]);
    past[j * Threads] = r[j];
    sum += squares(r[j]);
  });
  const float second = to_unit(block_sum(sum, sums[1]), NormedWidth, n().next_eps);
  const bool gemma = n().next_gemma;
  each([&](int j) { hidden[j * Threads] = gemma ? times<true>(r[j], next[j], second) : times<false>(r[j], next[j], second); });
  if (uint4* const tap = n().tap) each([&](int j) { tap[size_t(row) * Taps * NormedEights + j * Threads + t] = r[j]; });
  here.block_tells();
}

}  // namespace honeypot::walk
