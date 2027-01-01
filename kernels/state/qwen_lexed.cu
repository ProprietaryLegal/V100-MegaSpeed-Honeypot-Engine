// SPDX-License-Identifier: Apache-2.0
// The n-gram update of a written round and the mixer behind it, on one of four cards in one launch (links/qwen_lexed.cuh): a block on each processor. It takes the sums that the first
// layer's experts have told (experts_qwen_moe without a mixer behind it).
#include "../links/qwen_lexed.cuh"

#include "../common/door.hpp"
#include "../include/state_doors.h"

namespace {
using namespace honeypot;
using namespace honeypot::qwen;
using lexed::Hall;
constexpr int Blocks = 80;
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

template <class D>
struct LaunchT {
  D d;
  Groups chats;
};

template <int Eights, int C>
__device__ __forceinline__ void update_body(const lexed::RoundT<C>& a, Hall<Eights>& hall) {
  constexpr int TotalMeasures = (4 / C) * lexed::Measures;
  constexpr int FirstPart = TotalMeasures + (4 / C) * Sides;
  static_assert(FirstPart % Sides == 0);
  // Two counts of the mixer's work that are spare: the next number, and the blocks that are through.
  const auto take = [&] { return Blocks + atomicAdd(&a.work->spare[1], 1u); };
  int number = blockIdx.x;
#pragma unroll 1
  while (number * Sides < FirstPart) {
    const int part = number * Sides + side();
    if (part < TotalMeasures) {
      const int stream = C == 4 ? a.rank : part / lexed::Measures;
      lexed::measure<Eights, C>(a, stream, part % lexed::Measures);
    } else {
      const int s = part - TotalMeasures;
      const int stream = C == 4 ? a.rank : s / Sides;
      lexed::steps<C>(a, stream, s % Sides);
    }
    __syncthreads();
    if (!self()) hall.number = take();
    __syncthreads();
    number = hall.number;
  }
  mixer::all_parts(a, hall.mixing, hall.number, {number, FirstPart / Sides}, take);
  if (!threadIdx.x && count_up(&a.work->spare[2]) == Blocks - 1) a.work->spare[1] = a.work->spare[2] = 0, mixer::turn_page(a);
}

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, 1) update(const __grid_constant__ LaunchT<state_qwen_lexed_t> launch) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  const state_qwen_lexed_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<Post*>(p); };
  const auto mail = [](void* p) { return static_cast<lexed::Mail*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  mixer::Work* const work = static_cast<mixer::Work*>(d.mix_work);
  const lexed::Round a{{d.rank, d.rows, 1, d.state, post(d.post0), post(d.post1), post(d.post2), post(d.post3), static_cast<float*>(d.wide), halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up),
                        halves(d.mix_block), static_cast<half*>(d.hidden), static_cast<float*>(d.gains), work},
                       launch.chats, mail(d.mail0), mail(d.mail1), mail(d.mail2), mail(d.mail3), static_cast<const float*>(d.keys), halves(d.nk), halves(d.nq), halves(d.nc), halves(d.conv),
                       halves(d.past), static_cast<half*>(d.history), hall.fresh};
  update_body<Eights, Cards>(a, hall);
}

template <int Eights>
__global__ void __launch_bounds__(256 * Sides, 1) update_one(const __grid_constant__ LaunchT<state_qwen_lexed_one_t> launch) {
  extern __shared__ uint4 room[];
  auto& hall = *reinterpret_cast<Hall<Eights>*>(room);
  const state_qwen_lexed_one_t& d = launch.d;
  const auto post = [](void* p) { return static_cast<PostT<1>*>(p); };
  const auto mail = [](void* p) { return static_cast<lexed::MailT<1>*>(p); };
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  mixer::WorkT<1>* const work = static_cast<mixer::WorkT<1>*>(d.mix_work);
  const lexed::RoundT<1> a{{0, d.rows, 1, d.state, post(d.post), nullptr, nullptr, nullptr, static_cast<float*>(d.wide), halves(d.mix_norm), halves(d.mix_down), halves(d.mix_up),
                            halves(d.mix_block), static_cast<half*>(d.hidden), static_cast<float*>(d.gains), work},
                           launch.chats, mail(d.mail), nullptr, nullptr, nullptr, static_cast<const float*>(d.keys), halves(d.nk), halves(d.nq), halves(d.nc), halves(d.conv),
                           halves(d.past), static_cast<half*>(d.history), hall.fresh};
  update_body<Eights, 1>(a, hall);
}
Kernels few(int(sizeof(Hall<1>)), update<1>), many(int(sizeof(Hall<2>)), update<2>),
    few_one(int(sizeof(Hall<1>)), update_one<1>), many_one(int(sizeof(Hall<2>)), update_one<2>);
}  // namespace

int32_t state_qwen_lexed(const state_qwen_lexed_t* d, void* queue) {
  LaunchT<state_qwen_lexed_t> a{*d, {}};
  if (const char* error = take(a.chats, d->rows, d->slots, d->which, d->counts)) return refuse("state_qwen_lexed", error);
  const void* all[] = {d->post0, d->post1, d->post2, d->post3, d->mail0, d->mail1, d->mail2, d->mail3};
  for (int i = 0; i < 2 * Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (all[i] == all[j]) return refuse("state_qwen_lexed", "two cards share a post or a mail");
  return launch_together("state_qwen_lexed", d->rows > Rows ? update<2> : update<1>, Blocks, 256 * Sides, a, queue);
}

int32_t state_qwen_lexed_one(const state_qwen_lexed_one_t* d, void* queue) {
  LaunchT<state_qwen_lexed_one_t> a{*d, {}};
  if (const char* error = take(a.chats, d->rows, d->slots, d->which, d->counts)) return refuse("state_qwen_lexed_one", error);
  if (bad_ptrs(d->state, d->post, d->mail, d->hidden, d->keys, d->nk, d->nq, d->nc, d->conv, d->past, d->history, d->wide, d->mix_norm, d->mix_down, d->mix_up, d->gains, d->mix_work) ||
      bad_opt(d->mix_block, 16))
    return refuse("state_qwen_lexed_one", "null or misaligned pointer");
  return launch_together("state_qwen_lexed_one", d->rows > Rows ? update_one<2> : update_one<1>, Blocks, 256 * Sides, a, queue);
}
