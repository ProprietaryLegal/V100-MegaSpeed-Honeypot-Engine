// SPDX-License-Identifier: Apache-2.0
// Launches of a round in one program: list.cu makes the list, walk.cuh goes through it. Here for a card that has the whole model, in shared.cu for two and four cards.
#include "fresh.cuh"

#include "look.cuh"
#include "matrix.cuh"
#include "norms.cuh"
#include "shared.hpp"
#include "walk.cuh"

#include "../include/round_doors.h"
#include "list.h"

namespace honeypot::walk {
namespace {

// `Groups`: of eight heads of Q. `Several`: chats.
template <int Groups, bool Several>
__global__ __launch_bounds__(BlockThreads, 2) void walk_kernel(Walk w) {
  __shared__ Hall hall;
  walk(w, hall, [](Here& here, Kind kind) __attribute__((always_inline)) {  // by itself the compiler leaves a program of this size outside, and then everything goes over a stack
    if (kind == Kind::Matrix) matrix_step(here);
    else if (kind == Kind::Norms) norms_step(here);
    else look_or_sums<Form<true, Groups>, Form<false, Groups>, Several>(here, kind);
  });
}

const Kernels kernels(walk_kernel<1, false>, walk_kernel<2, false>, walk_kernel<4, false>, walk_kernel<1, true>, walk_kernel<2, true>, walk_kernel<4, true>);

template <int Groups>
int32_t go(const char* door, const Walk& w, bool several, void* queue) {
  return launch_together(door, several ? walk_kernel<Groups, true> : walk_kernel<Groups, false>, dim3(Blocks), BlockThreads, w, queue);
}

}  // namespace
}  // namespace honeypot::walk

using namespace honeypot;
using namespace honeypot::walk;

int32_t round_walk(const round_walk_t* d, void* queue) {
  constexpr char Door[] = "round_walk";
  const Walk w{static_cast<const Step*>(d->list), static_cast<uint32_t*>(d->counts), d->steps};
  if (d->several == ROUND_DRAFTS) return walk_draft(Door, w, d->cards, d->rows, queue);
  if (d->cards != 1) return walk_shared(Door, w, d->heads, d->cards, d->several, d->rows, queue);
  if (d->rows != 8) return refuse(Door, "on one card a walk is for up to eight rows");
  switch (d->heads) {
    case 0:
    case 8: return go<1>(Door, w, d->several, queue);
    case 16: return go<2>(Door, w, d->several, queue);
    case 32: return go<4>(Door, w, d->several, queue);
    default: return refuse(Door, "heads are 8, 16 or 32, or 0 without attention");
  }
}
