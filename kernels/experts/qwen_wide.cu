// SPDX-License-Identifier: Apache-2.0
// Wide one-card Qwen4 routed + shared experts and mixer doors (1..64 rows, FP16 and twelve-bit).
#include "../links/qwen_wide.cuh"

#include "../common/door.hpp"
#include "../include/experts_doors.h"

#include <cmath>

namespace {
using namespace honeypot;
using namespace honeypot::qwen;
using namespace honeypot::qwen::wide;

Kernels wide_programs(
    wide_route_shared<weights::Half>,
    wide_route_shared<weights::Twelve>,
    wide_plan,
    wide_down<weights::Half>,
    wide_down<weights::Twelve>,
    wide_mix_down<weights::Half>,
    wide_mix_down<weights::Twelve>,
    wide_mix_inner,
    wide_mix_up<weights::Half>,
    wide_mix_up<weights::Twelve>,
    post_sums_one);
Kernels wide_up_program(UpSmemBytes, wide_up);

template <class Loader>
int32_t run_wide(const char* name, const ArgsT<Loader>& a, bool has_mix, void* queue) {
  const RoutedArgs ra{a.rows, a.hidden, a.w13, a.s13, a.g13, a.g2, a.work};
  if (int e = launch(name, wide_route_shared<Loader>, dim3(65), 512, a, queue)) return e;
  if (int e = launch(name, wide_plan, dim3(1), 512, ra, queue)) return e;
  if (int e = launch(name, wide_up, dim3(UpTasks, Experts), 256, ra, queue)) return e;
  if (int e = launch(name, wide_down<Loader>, dim3(Downs), 512, a, queue)) return e;
  if (has_mix) {
    const MixInnerArgs ia{a.rows, a.work, a.mix_block};
    if (int e = launch(name, wide_mix_down<Loader>, dim3(MixDowns), 256, a, queue)) return e;
    if (int e = launch(name, wide_mix_inner, dim3(4, a.rows), 256, ia, queue)) return e;
    if (int e = launch(name, wide_mix_up<Loader>, dim3(MixUps), 256, a, queue)) return e;
  }
  return 0;
}
}  // namespace

int32_t experts_qwen_wide_one(const experts_qwen_wide_one_t* d, void* queue) {
  if (d->rows < 1 || d->rows > MaxRows) return refuse("experts_qwen_wide_one", "rows out of range");
  if (!d->mix_norm != !d->mix_down || !d->mix_up != !d->mix_down || (d->mix_block && !d->mix_down))
    return refuse("experts_qwen_wide_one", "a part of a mixer");
  if (bad_ptr(d->work, 256) || bad_ptrs<4>(d->g13, d->g2) ||
      bad_ptrs(d->hidden, d->router, d->gate, d->up, d->bypass, d->down, d->w13, d->s13, d->w2, d->s2, d->wide, d->gains) ||
      bad_opts(d->mixed, d->mix_norm, d->mix_down, d->mix_up, d->mix_block))
    return refuse("experts_qwen_wide_one", "null or misaligned pointer");

  const ArgsT<weights::Half> a{
      d->rows,
      static_cast<half*>(d->hidden),
      static_cast<const half*>(d->router),
      static_cast<const half*>(d->gate),
      static_cast<const half*>(d->up),
      static_cast<const half*>(d->bypass),
      static_cast<const half*>(d->down),
      static_cast<const uint2*>(d->w13),
      static_cast<const uint2*>(d->w2),
      static_cast<const uint8_t*>(d->s13),
      static_cast<const uint8_t*>(d->s2),
      static_cast<const float*>(d->g13),
      static_cast<const float*>(d->g2),
      static_cast<WideWork*>(d->work),
      static_cast<float*>(d->wide),
      static_cast<float*>(d->gains),
      static_cast<half*>(d->mixed),
      static_cast<const half*>(d->mix_norm),
      static_cast<const half*>(d->mix_down),
      static_cast<const half*>(d->mix_up),
      static_cast<const half*>(d->mix_block),
  };
  return run_wide("experts_qwen_wide_one", a, d->mix_down != nullptr, queue);
}

int32_t experts_qwen_wide_twelve_one(const experts_qwen_wide_twelve_one_t* d, void* queue) {
  if (d->rows < 1 || d->rows > MaxRows) return refuse("experts_qwen_wide_twelve_one", "rows out of range");
  if (!d->mix_norm != !d->mix_down || !d->mix_up != !d->mix_down || (d->mix_block && !d->mix_down))
    return refuse("experts_qwen_wide_twelve_one", "a part of a mixer");
  for (int i = 0; i < (d->mix_down ? 5 : 3); ++i)
    if (!std::isfinite(d->scale[i]) || d->scale[i] <= 0.f) return refuse("experts_qwen_wide_twelve_one", "invalid twelve-bit scale");
  if (bad_ptr(d->work, 256) || bad_ptrs<4>(d->g13, d->g2) ||
      bad_ptrs(d->hidden, d->router, d->gate, d->up, d->bypass, d->down, d->w13, d->s13, d->w2, d->s2, d->wide, d->gains) ||
      bad_opts(d->mixed, d->mix_norm, d->mix_down, d->mix_up, d->mix_block))
    return refuse("experts_qwen_wide_twelve_one", "null or misaligned pointer");

  const auto w12 = [](const void* p, float s) { return weights::Twelve::Source{static_cast<const uint4*>(p), s}; };
  const ArgsT<weights::Twelve> a{
      d->rows,
      static_cast<half*>(d->hidden),
      static_cast<const half*>(d->router),
      w12(d->gate, d->scale[0]),
      w12(d->up, d->scale[1]),
      static_cast<const half*>(d->bypass),
      w12(d->down, d->scale[2]),
      static_cast<const uint2*>(d->w13),
      static_cast<const uint2*>(d->w2),
      static_cast<const uint8_t*>(d->s13),
      static_cast<const uint8_t*>(d->s2),
      static_cast<const float*>(d->g13),
      static_cast<const float*>(d->g2),
      static_cast<WideWork*>(d->work),
      static_cast<float*>(d->wide),
      static_cast<float*>(d->gains),
      static_cast<half*>(d->mixed),
      static_cast<const half*>(d->mix_norm),
      w12(d->mix_down, d->scale[3]),
      w12(d->mix_up, d->scale[4]),
      static_cast<const half*>(d->mix_block),
  };
  return run_wide("experts_qwen_wide_twelve_one", a, d->mix_down != nullptr, queue);
}

int32_t experts_qwen_post_one(const experts_qwen_post_one_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Most) return refuse("experts_qwen_post_one", "rows out of range");
  if (bad_ptrs(d->sums, d->post)) return refuse("experts_qwen_post_one", "null or misaligned pointer");
  const int total = d->rows * (Hidden / 8);
  const int blocks = (total + 255) / 256;
  const PostArgs a{d->rows, static_cast<const half*>(d->sums), static_cast<PostT<1>*>(d->post)};
  return launch("experts_qwen_post_one", post_sums_one, dim3(blocks), 256, a, queue);
}
