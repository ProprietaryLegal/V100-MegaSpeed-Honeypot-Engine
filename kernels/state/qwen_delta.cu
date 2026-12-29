// SPDX-License-Identifier: Apache-2.0
// All of a state layer that comes before its experts, on one of four cards in one launch: a block on each processor, whose two sides first do
// what each of them has to do for the layer's first half (links/qwen_delta.cuh). Then they take parts by number, two at a time: those of the
// last matrix and those of the mixer behind it (links/qwen_mixer.cuh). A part waits only for the first half or for lower numbers, here or on another
// card: so nobody waits for ever.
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

template <int Eights>
struct Hall {
  union {
    delta::Carrying<Eights> carrying;
    delta::Steps<Eights> steps;
    qwen::Last<Eights> last;
    mixer::Hall<Eights> mixing[Sides];
  };
  int number;
};
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, Crew / Sides / 80) layer(const __grid_constant__ Launch launch) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  const state_qwen_delta_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<qwen::Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  delta::Work& work = *static_cast<delta::Work*>(d.work);
  const delta::Round a{d.rank, d.rows, launch.chats, d.state, halves(d.hidden), halves(d.matrix), halves(d.conv), halves(d.decay), halves(d.bias),
                       halves(d.norm), halves(d.last), &work, static_cast<float*>(d.before), halves(d.tail), static_cast<char*>(d.tapes),
                       size_t(d.stride), static_cast<const unsigned*>(d.pending)};
  const mixer::Round next{d.rank, d.rows, 1, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3), static_cast<float*>(d.wide),
                          halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<half*>(d.mixed),
                          static_cast<float*>(d.gains), static_cast<mixer::Work*>(d.mix_work)};
  constexpr int Bearing = delta::States / Sides;
  const int t = threadIdx.x, block = blockIdx.x;
  const delta::Now now(a, qwen::look(&work.page));
  unsigned number = 0;
  // Whoever asks early gets a number that he is late for, and nobody else can take it: so each asks when only little is left to do.
  const auto ask = [&] { if (!t) number = atomicAdd(&work.next, 1u); };
  const auto turn = [&] {
    __syncthreads();
    if (!t) hall.number = number;
    __syncthreads();
    return hall.number * Sides;
  };
  const bool bears = block < Bearing;
  const int own = (bears ? block : block - Bearing) * Sides + qwen::side();
  if (!bears || block * Sides < delta::Projects - delta::Carried)
    delta::carry(a, hall.carrying, now, bears ? delta::Carried + own : own, delta::Carriers, bears ? delta::Projects : delta::Carried, [&] { if (!bears) ask(); });
  if (bears) delta::bear(a, hall.steps, now, block), ask();
  // A number is a part for each side.
#pragma unroll 1
  for (int part = turn(); part < mixer::Outs + mixer::parts(next); part = turn()) {
    if (part < mixer::Outs) qwen::last(next, a.last, now.own.output, hall.last, part + qwen::side(), ask);
    else mixer::part(next, hall.mixing[qwen::side()], part - mixer::Outs + qwen::side(), ask);
  }
  if (!t && count_up(&work.through) == unsigned(gridDim.x) - 1) {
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
      float4 *const whole = own.of(static_cast<float*>(d.before) + size_t(at) * delta::Heads * delta::Wide * delta::Wide), *const here = own.of(in.state[0]);
      const float4 low = whole[0], high = whole[1];
      here[0] = low, here[1] = high;
      delta::bring_in(in, in.state[0], delta::Stayed(done, was.rows, own), was.rows);
      whole[0] = here[0], whole[1] = here[1];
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
