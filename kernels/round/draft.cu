// SPDX-License-Identifier: Apache-2.0
// The walk through the drafter's layers of a card that shares the model with one or three others: draft.cuh.
// These layers lose with codes that the cache of all processors throws out first: 1 % for one block of eight rows on four cards, 5 % on two (MEASURED on a V100).
#define HONEYPOT_CODES_STAY
#include "fresh.cuh"

#include "draft.cuh"
#include "head.cuh"
#include "shared.hpp"
#include "walk.cuh"

namespace honeypot::walk {
namespace {

template <int Cards, int Tall>
__global__ __launch_bounds__(BlockThreads, 2) void draft_kernel(Walk w) {
  __shared__ Hall hall;
  walk(w, hall, [](Here& here, Kind kind) __attribute__((always_inline)) {
    constexpr int KvHeads = 8 / Cards;
    if (kind == Kind::Within) within_step<Tall, DraftedTimes>(here);
    else if (kind == Kind::Send) send_step<Tall>(here);
    else if (kind == Kind::Deltas) deltas_step<Tall>(here);
    else if (kind == Kind::First) first_step<Cards>(here);
    else if (kind == Kind::Second) second_step<Cards>(here);
    else if (kind == Kind::Back) back_step<KvHeads>(here);
    else if (kind == Kind::Heads) heads_step<KvHeads>(here);
    else if (kind == Kind::Head) head_step<Tall>(here);
    else draft_turns_step(here);
  });
}
const Kernels kernels(draft_kernel<2, 1>, draft_kernel<2, 2>, draft_kernel<4, 1>, draft_kernel<4, 2>);

}  // namespace

int32_t walk_draft(const char* door, const Walk& w, int cards, int rows, void* queue) {
  if (cards != 2 && cards != 4) return refuse(door, "a walk through the drafter's layers is for two or four cards");
  if (rows != 8 && rows != MostRows) return refuse(door, "a program is for up to eight rows or for up to sixteen");
  const auto program = cards == 2 ? (rows > 8 ? draft_kernel<2, 2> : draft_kernel<2, 1>) : rows > 8 ? draft_kernel<4, 2> : draft_kernel<4, 1>;
  return launch_together(door, program, dim3(Blocks), BlockThreads, w, queue);
}

}  // namespace honeypot::walk
