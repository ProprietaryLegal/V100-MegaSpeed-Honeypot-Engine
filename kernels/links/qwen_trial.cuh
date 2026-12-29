// SPDX-License-Identifier: Apache-2.0
// Standalone test entry points for qwen_walk.py. These five numbers
// have meaning only in this test list.
#include "../round/fresh.cuh"
#include "../round/walk.cuh"
#define HONEYPOT_QWEN_WALK
#include "qwen_step.cuh"
#undef HONEYPOT_QWEN_WALK

namespace honeypot::walk {
template <int Cards>
__device__ __forceinline__ void run_cards(const Step* list, unsigned* counts, int count) {
  __shared__ Hall hall;
  walk(Walk{list, counts, count}, hall, [](Here& here, Kind kind) {
    switch (int(kind)) {
      case 64: qwen::output_step<Cards>(here); break;
      case 65: qwen::mixer_step<Cards>(here); break;
      case 66: {
        const auto& d = here.step().as<state_delta_project_t>();
        qwen::project_step(here, qwen::Projection<state_delta_project_t, Cards, false>{d});
        break;
      }
      case 67: qwen::shared_step<Cards>(here); break;
      case 68: qwen::route_step<Cards>(here); break;
      default: break;
    }
  });
}
extern "C" __global__ __launch_bounds__(BlockThreads, 2)
void pair(const Step* list, unsigned* counts, int count) { run_cards<2>(list, counts, count); }
extern "C" __global__ __launch_bounds__(BlockThreads, 2)
void board(const Step* list, unsigned* counts, int count) { run_cards<4>(list, counts, count); }
}  // namespace honeypot::walk
