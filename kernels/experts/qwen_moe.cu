// SPDX-License-Identifier: Apache-2.0
// All that one of four cards does for the experts of a round of Qwen4 in one launch, with the mixer behind them (links/qwen_moe.cuh). Most of a round's
// layers of experts are turns of a walk instead (round/qwen_layers.cu).
#include "../links/qwen_moe.cuh"

#include "../common/door.hpp"
#include "../include/experts_doors.h"

namespace {
using namespace honeypot;
using namespace honeypot::qwen;
using moe::Hall;
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

template <int Eights>
__global__ void __launch_bounds__(moe::Threads, moe::Crew / 80) experts(const __grid_constant__ experts_qwen_moe_t a) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  const auto post = [](void* p) { return static_cast<Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto floats = [](const void* p) { return static_cast<const float*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint2*>(p); };
  const auto scales = [](const void* p) { return static_cast<const uint8_t*>(p); };
  unsigned* const work = static_cast<unsigned*>(a.work);
  const mixer::Round next{a.rank, a.rows, 1, a.state, post(a.post0), post(a.post1), post(a.post2), post(a.post3), static_cast<float*>(a.wide),
                          halves(a.mix_norm), halves(a.mix_down), halves(a.mix_up), halves(a.mix_block), static_cast<half*>(a.mixed),
                          static_cast<float*>(a.gains), static_cast<mixer::Work*>(a.mix_work)};
  const moe::Round own{a.rank, a.rows, a.state, halves(a.router), halves(a.gate), halves(a.up), halves(a.bypass), halves(a.down), codes(a.w13), codes(a.w2),
                       scales(a.s13), scales(a.s2), floats(a.g13), floats(a.g2), static_cast<float4*>(a.scores), static_cast<half*>(a.middle), work};
  const auto take = [&] { return moe::Crew + atomicAdd(work, 1u); };
  mixer::all_parts(next, hall.mixing, hall.task, moe::layer(own, mixer::Plain{halves(a.hidden)}, next, hall, blockIdx.x, take), take);
  // The last block through clears what the blocks have told each other: nobody reads it any more.
  const int t = threadIdx.x;
  if (!t) hall.task = count_up(work + moe::Through) == moe::Crew - 1;
  __syncthreads();
  if (hall.task) moe::clear(own, hall.plan);
  if (hall.task && !t && next.down) mixer::turn_page(next);  // without a mixer whoever takes the sums does that
}
Kernels few(int(sizeof(Hall<1>)), experts<1>), many(int(sizeof(Hall<2>)), experts<2>);
}  // namespace

int32_t experts_qwen_moe(const experts_qwen_moe_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("experts_qwen_moe", "two cards share a post");
  if (!d->mix_norm != !d->mix_down || !d->mix_up != !d->mix_down || (d->mix_block && !d->mix_down)) return refuse("experts_qwen_moe", "a part of a mixer");
  experts_qwen_moe_t all = *d;
  if (!all.mixed) all.mixed = all.hidden;  // by then every expert has read them
  return launch_together("experts_qwen_moe", d->rows > Rows ? experts<2> : experts<1>, moe::Crew, moe::Threads, all, queue);
}
