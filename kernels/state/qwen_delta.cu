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

struct Launch {
  state_qwen_delta_t d;
  qwen::Groups chats;
};

using delta::Hall;
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) layer(const __grid_constant__ Launch launch) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  const state_qwen_delta_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<qwen::Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  delta::Work& work = *static_cast<delta::Work*>(d.work);
  const delta::Round a{d.rank, d.rows, launch.chats, d.state, halves(d.matrix), halves(d.conv), halves(d.decay), halves(d.bias),
                       halves(d.norm), halves(d.last), &work, static_cast<float*>(d.before), halves(d.tail), static_cast<char*>(d.tapes),
                       size_t(d.stride), static_cast<const unsigned*>(d.pending)};
  const mixer::Round next{d.rank, d.rows, 1, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3), static_cast<float*>(d.wide),
                          halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<half*>(d.mixed),
                          static_cast<float*>(d.gains), static_cast<mixer::Work*>(d.mix_work)};
  const delta::Now now(a, qwen::look(&work.page));
  const auto take = [&] { return delta::Blocks + atomicAdd(&work.next, 1u); };
  const int own = blockIdx.x;
  mixer::all_parts(next, hall.mixing, hall.number, delta::layer<delta::Blocks>(a, mixer::Plain{halves(d.hidden)}, next, hall, now, own, take), take);
  if (!threadIdx.x && count_up(&work.through) == unsigned(gridDim.x) - 1) {
    work.next = work.through = 0;
    ++work.page;
    mixer::turn_page(next);
  }
}

// A pass that reads goes on from the states themselves: so what stayed of the chat's last written round is brought into them first, in all
// state layers, and with it the three rows that the convolution takes.
__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) settle_all(const __grid_constant__ state_qwen_settle_t d) {
  extern __shared__ uint4 room[];
  auto& in = *reinterpret_cast<delta::Steps<1>*>(room);
  const delta::Pending was(static_cast<const unsigned*>(d.pending)[4 * d.slot]);
  if (was.fresh) return;
  constexpr int Parts = delta::States / Sides;
  const int t = threadIdx.x;
#pragma unroll 1
  for (int i = blockIdx.x; i < d.layers * Parts; i += gridDim.x) {
    const int at = i / Parts * d.slots + d.slot, part = i % Parts;
    const Tape& done = reinterpret_cast<const Tape*>(static_cast<const char*>(d.tapes) + size_t(at) * d.stride)[was.tape];
    if (was.rows) {
      const delta::Part<16 * Sides> own(part);
      float4* const whole = own.of(static_cast<float*>(d.before) + size_t(at) * delta::Heads * delta::Wide * delta::Wide);
      const float4 low = whole[0], high = whole[1];
      own.of(in.state[0], 0) = low, own.of(in.state[0], 1) = high;
      delta::bring_in(in, in.state[0], delta::Stayed(done, was.rows, own), was.rows);
      whole[0] = own.of(in.state[0], 0), whole[1] = own.of(in.state[0], 1);
    }
    if (part < delta::Past && t < delta::Mixed / 8)
      static_cast<uint4*>(d.tail)[(at * delta::Past + part) * (delta::Mixed / 8) + t] = reinterpret_cast<const uint4*>(done.window[was.rows + part])[t];
    __syncthreads();
  }
}

Kernels few(int(sizeof(Hall<1>)), layer<1>), many(int(sizeof(Hall<2>)), layer<2>), settling(int(sizeof(delta::Steps<1>)), settle_all);
}  // namespace

int32_t state_qwen_settle(const state_qwen_settle_t* d, void* queue) {
  if (d->slot >= d->slots) return refuse("state_qwen_settle", "no such slot");
  if (d->stride % 16) return refuse("state_qwen_settle", "tapes at odd places");
  return launch("state_qwen_settle", settle_all, Crew / Sides, 256 * Sides, *d, queue);
}

int32_t state_qwen_delta(const state_qwen_delta_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("state_qwen_delta", "two cards share a post");
  if (d->stride % 16) return refuse("state_qwen_delta", "tapes at odd places");
  Launch all{*d, {}};
  if (!d->mixed) all.d.mixed = all.d.hidden;  // the mixer's rows come when all cards have what every projection went into
  if (const char* wrong = qwen::take(all.chats, d->rows, d->slots, d->which, d->counts)) return refuse("state_qwen_delta", wrong);
  return launch_together("state_qwen_delta", d->rows > qwen::Rows ? layer<2> : layer<1>, Crew / Sides, 256 * Sides, all, queue);
}
