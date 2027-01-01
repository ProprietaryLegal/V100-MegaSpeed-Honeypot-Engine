// SPDX-License-Identifier: Apache-2.0
// Twelve-bit mixer (and optional twelve-bit output matrix) on one card (links/qwen_mixer.cuh + links/qwen_twelve.cuh).
#include "../links/qwen_mixer.cuh"

#include "../common/door.hpp"
#include "../include/state_doors.h"

#include <cmath>

namespace {
using namespace honeypot;
namespace mixer = qwen::mixer;
namespace weights = qwen::weights;
constexpr int Threads = 256, Crew = 160;

struct AsTheyLie {
  const uint4* first;
  __device__ __forceinline__ uint4 operator[](int i) const { return first[4 * i]; }
};

template <int Eights>
union Room {
  mixer::Outcome<Eights> ours;
  mixer::Hall<Eights> mixing;
};

template <int Eights>
__global__ void __launch_bounds__(Threads, 2) mix_twelve_one(const __grid_constant__ state_qwen_mixer_twelve_one_t d) {
  extern __shared__ __align__(256) char everything[];
  auto& hall = *reinterpret_cast<Room<Eights>*>(everything);
  const auto post = [](void* p) { return static_cast<qwen::PostT<1>*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint4*>(p); };
  const mixer::RoundT<1, weights::Twelve> a{
      0,
      d.rows,
      d.incoming,
      d.state,
      post(d.post),
      nullptr,
      nullptr,
      nullptr,
      static_cast<float*>(d.wide),
      halves(d.norm),
      {codes(d.down), d.scale[0]},
      {codes(d.up), d.scale[1]},
      halves(d.block),
      static_cast<half*>(d.hidden),
      static_cast<float*>(d.gains),
      static_cast<mixer::WorkT<1>*>(d.work),
  };
  const int block = blockIdx.x, blocks = gridDim.x, last = block - (blocks - mixer::Outs);
  if (d.matrix && last >= 0) {
    const weights::Twelve::Source mat{codes(d.matrix), d.scale[2]};
    mixer::out<Eights, weights::Twelve>(
        a, hall.ours, last, mat,
        [&](int chunk) {
          return [&, chunk](int row, int half, int group) {
            return AsTheyLie{static_cast<const uint4*>(d.seen) + ((row * 4 + chunk) * 2 + half) * (mixer::Seen / 16) + group};
          };
        },
        [] {});
    __syncthreads();
  }
#pragma unroll 1
  for (int part = block; part < mixer::parts(a); part += blocks) {
    mixer::part(a, hall.mixing, part, [] {});
    __syncthreads();
  }
  if (!threadIdx.x && count_up(a.work->spare) == unsigned(blocks) - 1) a.work->spare[0] = 0, mixer::turn_page(a);
}

Kernels few_twelve_one(int(sizeof(Room<1>)), mix_twelve_one<1>), many_twelve_one(int(sizeof(Room<2>)), mix_twelve_one<2>);
}  // namespace

int32_t state_qwen_mixer_twelve_one(const state_qwen_mixer_twelve_one_t* d, void* queue) {
  if (d->rows < 1 || d->rows > qwen::Most || (d->incoming != 0 && d->incoming != 1)) return refuse("state_qwen_mixer_twelve_one", "rows or incoming out of range");
  if (!d->matrix != !d->seen || (d->matrix && !d->incoming)) return refuse("state_qwen_mixer_twelve_one", "a matrix needs what it is multiplied with, and brings sums");
  if (!std::isfinite(d->scale[0]) || d->scale[0] <= 0.f || !std::isfinite(d->scale[1]) || d->scale[1] <= 0.f ||
      (d->matrix && (!std::isfinite(d->scale[2]) || d->scale[2] <= 0.f)))
    return refuse("state_qwen_mixer_twelve_one", "invalid twelve-bit scale");
  if (bad_ptrs(d->state, d->post, d->wide, d->norm, d->down, d->up, d->hidden, d->gains, d->work) || bad_opts(d->seen, d->matrix, d->block))
    return refuse("state_qwen_mixer_twelve_one", "null or misaligned pointer");
  return launch_together("state_qwen_mixer_twelve_one", d->rows > qwen::Rows ? mix_twelve_one<2> : mix_twelve_one<1>, Crew, Threads, *d, queue);
}
