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

template <int Eights, int C>
__device__ __forceinline__ void experts_body(const moe::Round& own, const mixer::RoundT<C>& next, const half* hidden) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights, C>*>(room);
  unsigned* const work = own.work;
  const auto take = [&] { return moe::Crew + atomicAdd(work, 1u); };
  mixer::all_parts(next, hall.mixing, hall.task, moe::layer(own, mixer::Plain{hidden}, next, hall, blockIdx.x, take), take);
  // The last block through clears what the blocks have told each other: nobody reads it any more.
  const int t = threadIdx.x;
  if (!t) hall.task = count_up(work + moe::Through) == moe::Crew - 1;
  __syncthreads();
  if (hall.task) moe::clear(own, hall.plan);
  if (hall.task && !t && next.down) mixer::turn_page(next);  // without a mixer whoever takes the sums does that
}

template <int Eights>
__global__ void __launch_bounds__(moe::Threads, moe::Crew / 80) experts(const __grid_constant__ experts_qwen_moe_t a) {
  const auto post = [](void* p) { return static_cast<Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto floats = [](const void* p) { return static_cast<const float*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint2*>(p); };
  const auto scales = [](const void* p) { return static_cast<const uint8_t*>(p); };
  const mixer::Round next{a.rank, a.rows, 1, a.state, post(a.post0), post(a.post1), post(a.post2), post(a.post3), static_cast<float*>(a.wide),
                          halves(a.mix_norm), halves(a.mix_down), halves(a.mix_up), halves(a.mix_block), static_cast<half*>(a.mixed),
                          static_cast<float*>(a.gains), static_cast<mixer::Work*>(a.mix_work)};
  const moe::Round own{a.rank, a.rows, a.state, halves(a.router), halves(a.gate), halves(a.up), halves(a.bypass), halves(a.down), codes(a.w13), codes(a.w2),
                       scales(a.s13), scales(a.s2), floats(a.g13), floats(a.g2), static_cast<float4*>(a.scores), static_cast<half*>(a.middle), static_cast<unsigned*>(a.work)};
  experts_body<Eights, Cards>(own, next, halves(a.hidden));
}

template <int Eights>
__global__ void __launch_bounds__(moe::Threads, moe::Crew / 80) experts_one(const __grid_constant__ experts_qwen_moe_one_t a) {
  const auto post = [](void* p) { return static_cast<PostT<1>*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto floats = [](const void* p) { return static_cast<const float*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint2*>(p); };
  const auto scales = [](const void* p) { return static_cast<const uint8_t*>(p); };
  const mixer::RoundT<1> next{0, a.rows, 1, a.state, post(a.post), nullptr, nullptr, nullptr, static_cast<float*>(a.wide),
                              halves(a.mix_norm), halves(a.mix_down), halves(a.mix_up), halves(a.mix_block), static_cast<half*>(a.mixed),
                              static_cast<float*>(a.gains), static_cast<mixer::WorkT<1>*>(a.mix_work)};
  const moe::Round own{0, a.rows, a.state, halves(a.router), halves(a.gate), halves(a.up), halves(a.bypass), halves(a.down), codes(a.w13), codes(a.w2),
                       scales(a.s13), scales(a.s2), floats(a.g13), floats(a.g2), static_cast<float4*>(a.scores), static_cast<half*>(a.middle), static_cast<unsigned*>(a.work)};
  experts_body<Eights, 1>(own, next, halves(a.hidden));
}
Kernels few(int(sizeof(Hall<1, Cards>)), experts<1>), many(int(sizeof(Hall<2, Cards>)), experts<2>),
    few_one(int(sizeof(Hall<1, 1>)), experts_one<1>), many_one(int(sizeof(Hall<2, 1>)), experts_one<2>);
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

int32_t experts_qwen_moe_one(const experts_qwen_moe_one_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Most) return refuse("experts_qwen_moe_one", "rows out of range");
  if (!d->mix_norm != !d->mix_down || !d->mix_up != !d->mix_down || (d->mix_block && !d->mix_down)) return refuse("experts_qwen_moe_one", "a part of a mixer");
  if (bad_ptrs<4>(d->g13, d->g2) ||
      bad_ptrs(d->state, d->post, d->hidden, d->router, d->gate, d->up, d->bypass, d->down, d->w13, d->s13, d->w2, d->s2, d->scores, d->middle, d->work, d->wide, d->gains, d->mix_work) ||
      bad_opts(d->mix_norm, d->mix_down, d->mix_up, d->mix_block, d->mixed))
    return refuse("experts_qwen_moe_one", "null or misaligned pointer");
  experts_qwen_moe_one_t all = *d;
  if (!all.mixed) all.mixed = all.hidden;
  return launch_together("experts_qwen_moe_one", d->rows > Rows ? experts_one<2> : experts_one<1>, moe::Crew, moe::Threads, all, queue);
}
