// SPDX-License-Identifier: Apache-2.0
// All of a state layer that comes before its experts, on one of four cards in one launch: a block on each processor (links/qwen_delta.cuh). Most of a round's
// state layers are turns of a walk instead (round/qwen_layers.cu).
#include "../links/qwen_delta.cuh"

#include "../common/door.hpp"
#include "../include/state_doors.h"

namespace {
using namespace honeypot;
namespace delta = qwen::delta;
namespace mixer = qwen::mixer;
using qwen::Crew;
using qwen::Sides;
using delta::Tape;

template <class D>
struct LaunchT {
  D d;
  qwen::Groups chats;
};

using delta::Hall;
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

template <int Eights, int C>
__device__ __forceinline__ void layer_body(const delta::RoundT<C>& a, const mixer::RoundT<C>& next, const half* hidden) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  delta::WorkT<C>& work = *a.work;
  const delta::NowT<C> now(a, qwen::look(&work.page));
  const auto take = [&] { return delta::Blocks + atomicAdd(&work.next, 1u); };
  const int own = blockIdx.x;
  mixer::all_parts(next, hall.mixing, hall.number, delta::layer<delta::Blocks>(a, mixer::Plain{hidden}, next, hall, now, own, take), take);
  if (!threadIdx.x && count_up(&work.through) == unsigned(gridDim.x) - 1) {
    work.next = work.through = 0;
    ++work.page;
    mixer::turn_page(next);
  }
}

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) layer(const __grid_constant__ LaunchT<state_qwen_delta_t> launch) {
  const state_qwen_delta_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<qwen::Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const delta::Round a{d.rank, d.rows, launch.chats, d.state, halves(d.matrix), halves(d.conv), halves(d.decay), halves(d.bias),
                       halves(d.norm), halves(d.last), static_cast<delta::Work*>(d.work), static_cast<float*>(d.before), halves(d.tail), static_cast<char*>(d.tapes),
                       size_t(d.stride), static_cast<const unsigned*>(d.pending)};
  const mixer::Round next{d.rank, d.rows, 1, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3), static_cast<float*>(d.wide),
                          halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<half*>(d.mixed),
                          static_cast<float*>(d.gains), static_cast<mixer::Work*>(d.mix_work)};
  layer_body<Eights, qwen::Cards>(a, next, halves(d.hidden));
}

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) layer_one(const __grid_constant__ LaunchT<state_qwen_delta_one_t> launch) {
  const state_qwen_delta_one_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<qwen::PostT<1>*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const delta::RoundT<1> a{0, d.rows, launch.chats, d.state, halves(d.matrix), halves(d.conv), halves(d.decay), halves(d.bias),
                           halves(d.norm), halves(d.last), static_cast<delta::WorkT<1>*>(d.work), static_cast<float*>(d.before), halves(d.tail), static_cast<char*>(d.tapes),
                           size_t(d.stride), static_cast<const unsigned*>(d.pending)};
  const mixer::RoundT<1> next{0, d.rows, 1, d.state, post(d.post), nullptr, nullptr, nullptr, static_cast<float*>(d.wide),
                              halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<half*>(d.mixed),
                              static_cast<float*>(d.gains), static_cast<mixer::WorkT<1>*>(d.mix_work)};
  layer_body<Eights, 1>(a, next, halves(d.hidden));
}

// A pass that reads goes on from the states themselves: so what stayed of the chat's last written round is brought into them first, in all
// state layers, and with it the three rows that the convolution takes.
template <int C, class D>
__device__ __forceinline__ void settle_body(const D& d) {
  using Dim = delta::Dims<C>;
  extern __shared__ uint4 room[];
  auto& in = *reinterpret_cast<delta::Steps<1>*>(room);
  const delta::Pending was(static_cast<const unsigned*>(d.pending)[4 * d.slot]);
  if (was.fresh) return;
  constexpr int Parts = Dim::States / Sides;
  const int t = threadIdx.x;
#pragma unroll 1
  for (int i = blockIdx.x; i < d.layers * Parts; i += gridDim.x) {
    const int at = i / Parts * d.slots + d.slot, part = i % Parts;
    const delta::TapeT<C>& done = reinterpret_cast<const delta::TapeT<C>*>(static_cast<const char*>(d.tapes) + size_t(at) * d.stride)[was.tape];
    if (was.rows) {
      const delta::Part<16 * Sides> own(part);
      float4* const whole = own.of(static_cast<float*>(d.before) + size_t(at) * Dim::Heads * delta::Wide * delta::Wide);
      const float4 low = whole[0], high = whole[1];
      own.of(in.state[0], 0) = low, own.of(in.state[0], 1) = high;
      delta::bring_in(in, in.state[0], delta::Stayed(done, was.rows, own), was.rows);
      whole[0] = own.of(in.state[0], 0), whole[1] = own.of(in.state[0], 1);
    }
    if (part < delta::Past) {
#pragma unroll 1
      for (int j = t; j < Dim::Mixed / 8; j += 256 * Sides)
        static_cast<uint4*>(d.tail)[(at * delta::Past + part) * (Dim::Mixed / 8) + j] = reinterpret_cast<const uint4*>(done.window[was.rows + part])[j];
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) settle_all(const __grid_constant__ state_qwen_settle_t d) {
  settle_body<qwen::Cards>(d);
}

__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) settle_all_one(const __grid_constant__ state_qwen_settle_one_t d) {
  settle_body<1>(d);
}

Kernels few(int(sizeof(Hall<1>)), layer<1>), many(int(sizeof(Hall<2>)), layer<2>),
    few_one(int(sizeof(Hall<1>)), layer_one<1>), many_one(int(sizeof(Hall<2>)), layer_one<2>),
    settling(int(sizeof(delta::Steps<1>)), settle_all), settling_one(int(sizeof(delta::Steps<1>)), settle_all_one);
}  // namespace

int32_t state_qwen_settle(const state_qwen_settle_t* d, void* queue) {
  if (d->slot >= d->slots) return refuse("state_qwen_settle", "no such slot");
  if (d->stride % 16) return refuse("state_qwen_settle", "tapes at odd places");
  return launch("state_qwen_settle", settle_all, Crew / Sides, 256 * Sides, *d, queue);
}

int32_t state_qwen_settle_one(const state_qwen_settle_one_t* d, void* queue) {
  if (d->layers < 1 || d->layers > 48 || d->slots < 1 || d->slots > 64 || d->slot < 0 || d->slot >= d->slots)
    return refuse("state_qwen_settle_one", "no such slot");
  if (d->stride < 755712 || d->stride % 16) return refuse("state_qwen_settle_one", "tapes at odd places");
  if (bad_ptrs(d->pending, d->tapes, d->before, d->tail)) return refuse("state_qwen_settle_one", "null or misaligned pointer");
  return launch("state_qwen_settle_one", settle_all_one, Crew / Sides, 256 * Sides, *d, queue);
}

int32_t state_qwen_delta(const state_qwen_delta_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("state_qwen_delta", "two cards share a post");
  if (d->stride % 16) return refuse("state_qwen_delta", "tapes at odd places");
  LaunchT<state_qwen_delta_t> all{*d, {}};
  if (!d->mixed) all.d.mixed = all.d.hidden;  // the mixer's rows come when all cards have what every projection went into
  if (const char* wrong = qwen::take(all.chats, d->rows, d->slots, d->which, d->counts)) return refuse("state_qwen_delta", wrong);
  return launch_together("state_qwen_delta", d->rows > qwen::Rows ? layer<2> : layer<1>, Crew / Sides, 256 * Sides, all, queue);
}

int32_t state_qwen_delta_one(const state_qwen_delta_one_t* d, void* queue) {
  if (d->stride < 755712 || d->stride % 16) return refuse("state_qwen_delta_one", "tapes at odd places");
  if (bad_ptrs(d->state, d->post, d->hidden, d->matrix, d->conv, d->decay, d->bias, d->norm, d->pending, d->before, d->tail, d->tapes, d->last, d->wide, d->mix_norm, d->mix_down, d->mix_up, d->gains, d->mix_work, d->work) ||
      bad_opts(d->mix_block, d->mixed))
    return refuse("state_qwen_delta_one", "null or misaligned pointer");
  LaunchT<state_qwen_delta_one_t> all{*d, {}};
  if (!d->mixed) all.d.mixed = all.d.hidden;
  if (const char* wrong = qwen::take(all.chats, d->rows, d->slots, d->which, d->counts)) return refuse("state_qwen_delta_one", wrong);
  return launch_together("state_qwen_delta_one", d->rows > qwen::Rows ? layer_one<2> : layer_one<1>, Crew / Sides, 256 * Sides, all, queue);
}
