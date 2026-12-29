// SPDX-License-Identifier: Apache-2.0
// All of a state layer that comes before its experts, on one of four cards in one launch: 160 blocks, two on each processor, take the parts
// of the layer's first half (links/qwen_delta.cuh) and then those of the mixer behind it (links/qwen_mixer.cuh). A part waits only for
// lower numbers, here or on another card: so nobody waits for ever.
#include "../links/qwen_delta.cuh"

#include "../common/door.hpp"
#include "../include/state_doors.h"

namespace {
using namespace honeypot;
namespace delta = qwen::delta;
namespace mixer = qwen::mixer;
constexpr int Crew = 160, Threads = 256;

__global__ void __launch_bounds__(Threads, Crew / 80) layer(const __grid_constant__ state_qwen_delta_t d) {
  __shared__ struct {
    union {
      delta::Hall first;
      mixer::Hall second;
    };
    int part;
  } hall;
  const auto post = [](void* p) { return static_cast<qwen::Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  delta::Work& work = *static_cast<delta::Work*>(d.work);
  const delta::Round a{d.rank, d.rows, d.state, halves(d.hidden), halves(d.matrix), halves(d.conv), halves(d.decay), halves(d.bias), halves(d.norm),
                       static_cast<float*>(d.before), halves(d.tail), static_cast<delta::Tape*>(d.tapes), static_cast<const unsigned*>(d.pending),
                       halves(d.last), &work};
  const mixer::Round next{d.rank, d.rows, 1, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3), static_cast<float*>(d.wide),
                          halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up), halves(d.mix_block), static_cast<half*>(d.mixed),
                          static_cast<float*>(d.gains), static_cast<mixer::Work*>(d.mix_work)};
  const int t = threadIdx.x;
  unsigned then = 0;
#pragma unroll 1
  for (int part = blockIdx.x; part < delta::Parts + mixer::parts(next); part = hall.part) {
    // The next part of this half already now: these are many and short, and their number comes back late from a memory that is busy.
    const auto ask = [&] { if (!t) then = Crew + atomicAdd(&work.next, 1u); };
    if (part < delta::Parts) ask(), delta::part(a, next, hall.first, part);
    else mixer::part(next, hall.second, part - delta::Parts, ask);
    __syncthreads();
    if (!t) hall.part = then;
    __syncthreads();
  }
  if (!t && count_up(&work.through) == Crew - 1) {
    work.next = work.through = 0;
    ++work.page;
    mixer::turn_page(next);
  }
}

// A pass that reads goes on from the states themselves: so what stayed of the last written round is brought into them first, in all state
// layers of the chat, and with it the three rows that the convolution takes.
__global__ void __launch_bounds__(Threads, 2) settle_all(const __grid_constant__ state_qwen_settle_t d) {
  __shared__ delta::Steps in;
  const delta::Pending was(static_cast<const unsigned*>(d.pending));
  if (was.fresh) return;
  const int t = threadIdx.x;
#pragma unroll 1
  for (int i = blockIdx.x; i < d.layers * delta::Recurs; i += gridDim.x) {
    const int at = i / delta::Recurs, part = i % delta::Recurs;
    const delta::Tape& done = static_cast<const delta::Tape*>(d.tapes)[2 * at + was.tape];
    float s[8];
    delta::bring_in(s, in, static_cast<float*>(d.before) + size_t(at) * delta::Heads * delta::Wide * delta::Wide, done, was.rows, part);
    if (part < delta::Past)
      static_cast<uint4*>(d.tail)[(at * delta::Past + part) * (delta::Mixed / 8) + t] = reinterpret_cast<const uint4*>(done.window[was.rows + part])[t];
    __syncthreads();
  }
}
Kernels programs(layer, settle_all);
}  // namespace

int32_t state_qwen_settle(const state_qwen_settle_t* d, void* queue) {
  return launch("state_qwen_settle", settle_all, Crew, Threads, *d, queue);
}

int32_t state_qwen_delta(const state_qwen_delta_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("state_qwen_delta", "two cards share a post");
  state_qwen_delta_t all = *d;
  if (!all.mixed) all.mixed = all.hidden;  // the mixer's rows come when all cards have what every projection went into
  return launch_together("state_qwen_delta", layer, Crew, Threads, all, queue);
}
