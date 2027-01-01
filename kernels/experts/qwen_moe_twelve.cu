// SPDX-License-Identifier: Apache-2.0
// Twelve-bit shared expert and mixer weights for Qwen4 experts on one card (links/qwen_moe.cuh + links/qwen_twelve.cuh).
#include "../links/qwen_moe.cuh"

#include "../common/door.hpp"
#include "../include/experts_doors.h"

#include <cmath>

namespace {
using namespace honeypot;
using namespace honeypot::qwen;
using moe::Hall;
static_assert(sizeof(Hall<1, 1>) <= 96 << 10 && sizeof(Hall<2, 1>) <= 96 << 10);

template <int Eights>
__global__ void __launch_bounds__(moe::Threads, moe::Crew / 80) experts_twelve_one(const __grid_constant__ experts_qwen_moe_twelve_one_t a) {
  const auto post = [](void* p) { return static_cast<PostT<1>*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto floats = [](const void* p) { return static_cast<const float*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint2*>(p); };
  const auto scales = [](const void* p) { return static_cast<const uint8_t*>(p); };
  const auto w12 = [](const void* p, float s) { return weights::Twelve::Source{static_cast<const uint4*>(p), s}; };
  const mixer::RoundT<1, weights::Twelve> next{
      0,
      a.rows,
      1,
      a.state,
      post(a.post),
      nullptr,
      nullptr,
      nullptr,
      static_cast<float*>(a.wide),
      halves(a.mix_norm),
      w12(a.mix_down, a.scale[3]),
      w12(a.mix_up, a.scale[4]),
      halves(a.mix_block),
      static_cast<half*>(a.mixed),
      static_cast<float*>(a.gains),
      static_cast<mixer::WorkT<1>*>(a.mix_work),
  };
  const moe::RoundT<weights::Twelve> own{
      0,
      a.rows,
      a.state,
      halves(a.router),
      w12(a.gate, a.scale[0]),
      w12(a.up, a.scale[1]),
      halves(a.bypass),
      w12(a.down, a.scale[2]),
      codes(a.w13),
      codes(a.w2),
      scales(a.s13),
      scales(a.s2),
      floats(a.g13),
      floats(a.g2),
      static_cast<float4*>(a.scores),
      static_cast<half*>(a.middle),
      static_cast<unsigned*>(a.work),
  };
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights, 1>*>(room);
  unsigned* const work = own.work;
  const auto take = [&] { return moe::Crew + atomicAdd(work, 1u); };
  mixer::all_parts(next, hall.mixing, hall.task, moe::layer(own, mixer::Plain{halves(a.hidden)}, next, hall, blockIdx.x, take), take);
  const int t = threadIdx.x;
  if (!t) hall.task = count_up(work + moe::Through) == moe::Crew - 1;
  __syncthreads();
  if (hall.task) moe::clear(own, hall.plan);
  if (hall.task && !t && weights::Twelve::present(next.down)) mixer::turn_page(next);
}

Kernels few_twelve_one(int(sizeof(Hall<1, 1>)), experts_twelve_one<1>), many_twelve_one(int(sizeof(Hall<2, 1>)), experts_twelve_one<2>);
}  // namespace

int32_t experts_qwen_moe_twelve_one(const experts_qwen_moe_twelve_one_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Most) return refuse("experts_qwen_moe_twelve_one", "rows out of range");
  if (!d->mix_norm != !d->mix_down || !d->mix_up != !d->mix_down || (d->mix_block && !d->mix_down))
    return refuse("experts_qwen_moe_twelve_one", "a part of a mixer");
  for (int i = 0; i < (d->mix_down ? 5 : 3); ++i)
    if (!std::isfinite(d->scale[i]) || d->scale[i] <= 0.f) return refuse("experts_qwen_moe_twelve_one", "invalid twelve-bit scale");
  if (bad_ptrs<4>(d->g13, d->g2) ||
      bad_ptrs(d->state, d->post, d->hidden, d->router, d->gate, d->up, d->bypass, d->down, d->w13, d->s13, d->w2, d->s2, d->scores, d->middle, d->work, d->wide, d->gains, d->mix_work) ||
      bad_opts(d->mix_norm, d->mix_down, d->mix_up, d->mix_block, d->mixed))
    return refuse("experts_qwen_moe_twelve_one", "null or misaligned pointer");
  experts_qwen_moe_twelve_one_t all = *d;
  if (!all.mixed) all.mixed = all.hidden;
  return launch_together("experts_qwen_moe_twelve_one", d->rows > Rows ? experts_twelve_one<2> : experts_twelve_one<1>, moe::Crew, moe::Threads, all, queue);
}
