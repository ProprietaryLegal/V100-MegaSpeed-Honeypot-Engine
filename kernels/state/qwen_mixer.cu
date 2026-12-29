// SPDX-License-Identifier: Apache-2.0
// The mixer over four cards as a launch of its own, or behind the last matrix of the attention or of the recurrence: a block for each part.
#include "../links/qwen_mixer.cuh"

#include "../common/door.hpp"
#include "../include/state_doors.h"

namespace {
using namespace honeypot;
namespace mixer = qwen::mixer;
constexpr int Threads = 256;

__global__ void __launch_bounds__(Threads, 2) mix(const __grid_constant__ state_qwen_mixer_t d) {
  __shared__ mixer::Hall hall;
  const auto post = [](void* p) { return static_cast<qwen::Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const mixer::Round a{d.rank, d.rows, d.incoming, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3),
                       static_cast<float*>(d.wide), halves(d.norm), halves(d.down), halves(d.up), halves(d.block), static_cast<half*>(d.hidden),
                       static_cast<float*>(d.gains), static_cast<mixer::Work*>(d.work)};
  const int number = blockIdx.x, blocks = mixer::parts(a), last = number - (blocks - mixer::Ups);
  if (d.matrix && last >= 0) {
    mixer::out(a, hall.sums, last, halves(d.matrix), [&] { return static_cast<const uint4*>(d.seen); }, [] {});
    __syncthreads();
  }
  mixer::part(a, hall, number, [] {});  // a block has but one
  __syncthreads();
  if (!threadIdx.x && count_up(&a.own().through) == unsigned(blocks) - 1) mixer::turn_page(a);
}
Kernels programs(mix);
}  // namespace

int32_t state_qwen_mixer(const state_qwen_mixer_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("state_qwen_mixer", "two cards share a post");
  if (!d->matrix != !d->seen || (d->matrix && !d->incoming)) return refuse("state_qwen_mixer", "a matrix needs what it is multiplied with, and brings sums");
  return launch_together("state_qwen_mixer", mix, mixer::Downs + mixer::Quarters * d->rows + mixer::Ups, Threads, *d, queue);
}
