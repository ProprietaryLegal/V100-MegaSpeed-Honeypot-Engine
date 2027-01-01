// SPDX-License-Identifier: Apache-2.0
// Twelve-bit projection and output weights for a Qwen4 state layer on one card (links/qwen_delta.cuh + links/qwen_twelve.cuh).
#include "../links/qwen_delta.cuh"

#include "../common/door.hpp"
#include "../include/state_doors.h"

#include <cmath>

namespace {
using namespace honeypot;
namespace delta = qwen::delta;
namespace mixer = qwen::mixer;
namespace weights = qwen::weights;
using qwen::Crew;
using qwen::Sides;

struct LaunchTwelve {
  state_qwen_delta_twelve_one_t d;
  qwen::Groups chats;
};

using delta::Hall;
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) layer_twelve_one(const __grid_constant__ LaunchTwelve launch) {
  const state_qwen_delta_twelve_one_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<qwen::PostT<1>*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint4*>(p); };
  const delta::RoundT<1, weights::Twelve> a{
      0,
      d.rows,
      launch.chats,
      d.state,
      {codes(d.matrix), d.scale[0]},
      halves(d.conv),
      halves(d.decay),
      halves(d.bias),
      halves(d.norm),
      {codes(d.last), d.scale[1]},
      static_cast<delta::WorkT<1>*>(d.work),
      static_cast<float*>(d.before),
      halves(d.tail),
      static_cast<char*>(d.tapes),
      size_t(d.stride),
      static_cast<const unsigned*>(d.pending),
  };
  const mixer::RoundT<1, weights::Twelve> next{
      0,
      d.rows,
      1,
      d.state,
      post(d.post),
      nullptr,
      nullptr,
      nullptr,
      static_cast<float*>(d.wide),
      halves(d.mix_norm),
      {codes(d.mix_down), d.scale[2]},
      {codes(d.mix_up), d.scale[3]},
      halves(d.mix_block),
      static_cast<half*>(d.mixed),
      static_cast<float*>(d.gains),
      static_cast<mixer::WorkT<1>*>(d.mix_work),
  };
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  delta::WorkT<1>& work = *a.work;
  const delta::NowT<1> now(a, qwen::look(&work.page));
  const auto take = [&] { return delta::Blocks + atomicAdd(&work.next, 1u); };
  const int own = blockIdx.x;
  mixer::all_parts(next, hall.mixing, hall.number, delta::layer<delta::Blocks>(a, mixer::Plain{halves(d.hidden)}, next, hall, now, own, take), take);
  if (!threadIdx.x && count_up(&work.through) == unsigned(gridDim.x) - 1) {
    work.next = work.through = 0;
    ++work.page;
    mixer::turn_page(next);
  }
}

Kernels few_twelve_one(int(sizeof(Hall<1>)), layer_twelve_one<1>), many_twelve_one(int(sizeof(Hall<2>)), layer_twelve_one<2>);
}  // namespace

int32_t state_qwen_delta_twelve_one(const state_qwen_delta_twelve_one_t* d, void* queue) {
  if (d->stride < 755712 || d->stride % 16) return refuse("state_qwen_delta_twelve_one", "tapes at odd places");
  for (int i = 0; i < 4; ++i)
    if (!std::isfinite(d->scale[i]) || d->scale[i] <= 0.f) return refuse("state_qwen_delta_twelve_one", "invalid twelve-bit scale");
  if (bad_ptrs(d->state, d->post, d->hidden, d->matrix, d->conv, d->decay, d->bias, d->norm, d->pending, d->before, d->tail, d->tapes, d->last, d->wide, d->mix_norm, d->mix_down, d->mix_up, d->gains, d->mix_work, d->work) ||
      bad_opts(d->mix_block, d->mixed))
    return refuse("state_qwen_delta_twelve_one", "null or misaligned pointer");
  LaunchTwelve all{*d, {}};
  if (!d->mixed) all.d.mixed = all.d.hidden;
  if (const char* wrong = qwen::take(all.chats, d->rows, d->slots, d->which, d->counts)) return refuse("state_qwen_delta_twelve_one", wrong);
  return launch_together("state_qwen_delta_twelve_one", d->rows > qwen::Rows ? layer_twelve_one<2> : layer_twelve_one<1>, Crew / Sides, 256 * Sides, all, queue);
}
