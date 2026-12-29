// SPDX-License-Identifier: Apache-2.0
#include "../round/fresh.cuh"
#define HONEYPOT_QWEN_WALK
#include "../links/qwen_step.cuh"
#undef HONEYPOT_QWEN_WALK
namespace {
template <int Cards>
__global__ void add(state_qwen_m8_t d) {
  using namespace honeypot;
  qwen::add_stripe<Cards>(qwen::step_mail(d), blockIdx.x, rows::f(d.wide), rows::f(d.gains));
}
const honeypot::Kernels inject(add<2>, add<4>);
}  // namespace

int32_t state_qwen_m8(const state_qwen_m8_t* d, void* queue) {
  using namespace honeypot;
  if (const char* error = qwen::wrong(*d)) return refuse("state_qwen_m8", error);
  const state_m8_t mix{d->rows, d->inject, d->wide, d->norm, d->down, d->up, d->hidden, d->gains, d->scratch};
  if (int e = launch("state_qwen_m8", d->cards == 2 ? add<2> : add<4>, 8 * d->rows, 256, *d, queue)) return e;
  return state_m8(&mix, queue);
}
