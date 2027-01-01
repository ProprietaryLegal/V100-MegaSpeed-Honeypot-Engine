// SPDX-License-Identifier: Apache-2.0
// The mixer over four cards as a launch of its own, or behind the last matrix of the attention or of the recurrence: a block for each part, as
// far as the card has room for blocks that wait for each other. With more than eight rows the first ones, which wait for nobody, take a second.
#include "../links/qwen_mixer.cuh"

#include "../common/door.hpp"
#include "../include/state_doors.h"

namespace {
using namespace honeypot;
namespace mixer = qwen::mixer;
constexpr int Threads = 256, Crew = 160;

// Every fourth place of a row in the card's memory.
struct AsTheyLie {
  const uint4* first;
  __device__ __forceinline__ uint4 operator[](int i) const { return first[4 * i]; }
};

template <int Eights>
union Room {
  mixer::Outcome<Eights> ours;
  mixer::Hall<Eights> mixing;
};

template <int Eights, int C>
__device__ __forceinline__ void mix_body(const mixer::RoundT<C>& a, const void* matrix, const void* seen) {
  extern __shared__ __align__(256) char everything[];
  auto& hall = *reinterpret_cast<Room<Eights>*>(everything);
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const int block = blockIdx.x, blocks = gridDim.x, last = block - (blocks - mixer::Outs);
  if (matrix && last >= 0) {
    mixer::out<Eights>(a, hall.ours, last, halves(matrix), [&](int chunk) {
      return [&, chunk](int row, int half, int group) {
        return AsTheyLie{static_cast<const uint4*>(seen) + ((row * (4 / C) + chunk) * 2 + half) * (mixer::Seen / 16) + group};
      };
    }, [] {});
    __syncthreads();
  }
#pragma unroll 1
  for (int part = block; part < mixer::parts(a); part += blocks) {
    mixer::part(a, hall.mixing, part, [] {});  // nobody asks for another
    __syncthreads();
  }
  if (!threadIdx.x && count_up(a.work->spare) == unsigned(blocks) - 1) a.work->spare[0] = 0, mixer::turn_page(a);
}

template <int Eights>
__global__ void __launch_bounds__(Threads, 2) mix(const __grid_constant__ state_qwen_mixer_t d) {
  const auto post = [](void* p) { return static_cast<qwen::Post*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const mixer::Round a{d.rank, d.rows, d.incoming, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3),
                       static_cast<float*>(d.wide), halves(d.norm), halves(d.down), halves(d.up), halves(d.block), static_cast<half*>(d.hidden),
                       static_cast<float*>(d.gains), static_cast<mixer::Work*>(d.work)};
  mix_body<Eights, qwen::Cards>(a, d.matrix, d.seen);
}

template <int Eights>
__global__ void __launch_bounds__(Threads, 2) mix_one(const __grid_constant__ state_qwen_mixer_one_t d) {
  const auto post = [](void* p) { return static_cast<qwen::PostT<1>*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const mixer::RoundT<1> a{0, d.rows, d.incoming, d.state, post(d.post), nullptr, nullptr, nullptr,
                           static_cast<float*>(d.wide), halves(d.norm), halves(d.down), halves(d.up), halves(d.block), static_cast<half*>(d.hidden),
                           static_cast<float*>(d.gains), static_cast<mixer::WorkT<1>*>(d.work)};
  mix_body<Eights, 1>(a, d.matrix, d.seen);
}
Kernels few(int(sizeof(Room<1>)), mix<1>), many(int(sizeof(Room<2>)), mix<2>),
    few_one(int(sizeof(Room<1>)), mix_one<1>), many_one(int(sizeof(Room<2>)), mix_one<2>);
}  // namespace

int32_t state_qwen_mixer(const state_qwen_mixer_t* d, void* queue) {
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse("state_qwen_mixer", "two cards share a post");
  if (!d->matrix != !d->seen || (d->matrix && !d->incoming)) return refuse("state_qwen_mixer", "a matrix needs what it is multiplied with, and brings sums");
  const int blocks = min(mixer::Downs + mixer::Quarters * d->rows + mixer::Ups, Crew);
  return launch_together("state_qwen_mixer", d->rows > qwen::Rows ? mix<2> : mix<1>, blocks, Threads, *d, queue);
}

int32_t state_qwen_mixer_one(const state_qwen_mixer_one_t* d, void* queue) {
  if (d->rows < 1 || d->rows > qwen::Most || (d->incoming != 0 && d->incoming != 1)) return refuse("state_qwen_mixer_one", "rows or incoming out of range");
  if (!d->matrix != !d->seen || (d->matrix && !d->incoming)) return refuse("state_qwen_mixer_one", "a matrix needs what it is multiplied with, and brings sums");
  if (bad_ptrs(d->state, d->post, d->wide, d->norm, d->down, d->up, d->hidden, d->gains, d->work) || bad_opts(d->seen, d->matrix, d->block))
    return refuse("state_qwen_mixer_one", "null or misaligned pointer");
  return launch_together("state_qwen_mixer_one", d->rows > qwen::Rows ? mix_one<2> : mix_one<1>, Crew, Threads, *d, queue);
}
