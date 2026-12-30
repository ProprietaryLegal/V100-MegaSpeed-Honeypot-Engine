// SPDX-License-Identifier: Apache-2.0
// The walk of a card that shares the model with one or three others: shared.cuh.
#include "fresh.cuh"

#include "head.cuh"
#include "look.cuh"
#include "shared.cuh"
#include "shared.hpp"
#include "twelve.cuh"
#include "walk.cuh"

namespace honeypot::walk {
namespace {

// `Groups`: of eight heads of Q on this card. `Several`: chats. `Tall`: rows, in eights.
template <int Cards, int Groups, bool Several, int Tall>
__global__ __launch_bounds__(BlockThreads, 2) void shared_kernel(Walk w) {
  __shared__ Hall hall;
  walk(w, hall, [](Here& here, Kind kind) __attribute__((always_inline)) {  // by itself the compiler leaves a program of this size outside, and then everything goes over a stack
    if (kind == Kind::Within) within_step<Tall>(here);
    else if (kind == Kind::Send) send_step<Tall>(here);
    else if (kind == Kind::Take) take_step<Cards>(here);
    else if (kind == Kind::Turns) turns_step(here);
    else if (kind == Kind::Head) head_step<Tall>(here);
    else if (kind == Kind::Twelve) twelve_step<Tall>(here);
    else look_or_sums<Slice<true, Groups>, Slice<false, Groups>, Several>(here, kind);
  });
}

template <bool Several, int Tall>
constexpr void (*Programs[])(Walk) = {shared_kernel<2, 1, Several, Tall>, shared_kernel<2, 2, Several, Tall>, shared_kernel<4, 1, Several, Tall>, shared_kernel<4, 2, Several, Tall>};
template <bool Several, int Tall>
Kernels all() {
  return Kernels(Programs<Several, Tall>[0], Programs<Several, Tall>[1], Programs<Several, Tall>[2], Programs<Several, Tall>[3]);
}
const Kernels one_chat = all<false, 1>(), several_chats = all<true, 1>(), more_rows = all<true, 2>();

}  // namespace

int32_t walk_shared(const char* door, const Walk& w, int heads, int cards, bool several, int rows, void* queue) {
  if (cards != 2 && cards != 4) return refuse(door, "a walk is for one, two or four cards");
  if (heads != 0 && heads != 8 && heads != 16) return refuse(door, "one of several cards has 8 or 16 heads, or 0 without attention");
  if (rows != 8 && rows != MostRows) return refuse(door, "a program is for up to eight rows or for up to sixteen");
  const auto programs = rows > 8 ? Programs<true, 2> : several ? Programs<true, 1> : Programs<false, 1>;
  return launch_together(door, programs[(cards == 4 ? 2 : 0) + (heads == 16)], dim3(Blocks), BlockThreads, w, queue);
}

}  // namespace honeypot::walk
