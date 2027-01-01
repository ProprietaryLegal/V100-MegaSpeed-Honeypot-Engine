// SPDX-License-Identifier: Apache-2.0
// Wide twelve-bit state layer (9 to 64 rows, up to 8 chats) on one card (links/qwen_delta_wide.cuh).
#include "../links/qwen_delta_wide.cuh"

#include "../common/door.hpp"
#include "../include/state_doors.h"

#include <cmath>

namespace {
using namespace honeypot;
namespace dw = qwen::delta_wide;

Kernels wide_proj_32(int(sizeof(dw::PanelProj64Hall<32>)), dw::wide_project_conv<32>);
Kernels wide_proj_48(int(sizeof(dw::PanelProj64Hall<48>)), dw::wide_project_conv<48>);
Kernels wide_proj_64(int(sizeof(dw::PanelProj64Hall<64>)), dw::wide_project_conv<64>);

Kernels wide_recur_k(int(sizeof(dw::WideSteps)), dw::wide_bear_recur);
Kernels wide_norm_k(dw::wide_bear_norm);

Kernels wide_last_32(int(sizeof(dw::Panel32Hall<32>)), dw::wide_last<32>);
Kernels wide_last_48(int(sizeof(dw::Panel32Hall<48>)), dw::wide_last<48>);
Kernels wide_last_64(int(sizeof(dw::Panel32Hall<64>)), dw::wide_last<64>);

Kernels wide_mix_norm_k(dw::wide_mix_norm);
Kernels wide_mix_down_32(int(sizeof(dw::Panel32Hall<32>)), dw::wide_mix_down<32>);
Kernels wide_mix_down_48(int(sizeof(dw::Panel32Hall<48>)), dw::wide_mix_down<48>);
Kernels wide_mix_down_64(int(sizeof(dw::Panel32Hall<64>)), dw::wide_mix_down<64>);
Kernels wide_mix_inner_k(dw::wide_mix_inner);
Kernels wide_mix_up_32(int(sizeof(dw::PanelUp32Hall<32>)), dw::wide_mix_up<32>);
Kernels wide_mix_up_48(int(sizeof(dw::PanelUp32Hall<48>)), dw::wide_mix_up<48>);
Kernels wide_mix_up_64(int(sizeof(dw::PanelUp32Hall<64>)), dw::wide_mix_up<64>);

template <int BM>
int32_t run_wide(const dw::WideArgs& args, void* queue) {
  constexpr const char* Door = "state_qwen_delta_wide_twelve_one";
  if (int32_t err = launch(Door, dw::wide_project_conv<BM>, dim3(193), BM * 8, args, queue)) return err;
  if (int32_t err = launch(Door, dw::wide_bear_recur, dim3(128, args.chats.count), 512, args, queue)) return err;
  if (int32_t err = launch(Door, dw::wide_bear_norm, dim3(args.rows, 4), 256, args, queue)) return err;
  if (int32_t err = launch(Door, dw::wide_last<BM>, dim3(64, 2), BM * 4, args, queue)) return err;
  if (int32_t err = launch(Door, dw::wide_mix_norm, dim3(args.rows, 4), 512, args, queue)) return err;
  if (int32_t err = launch(Door, dw::wide_mix_down<BM>, dim3(8, 16), BM * 4, args, queue)) return err;
  if (int32_t err = launch(Door, dw::wide_mix_inner, dim3(args.rows), 256, args, queue)) return err;
  return launch(Door, dw::wide_mix_up<BM>, dim3(256), BM * 4, args, queue);
}
}  // namespace

int32_t state_qwen_delta_wide_twelve_one(const state_qwen_delta_wide_twelve_one_t* d, void* queue) {
  constexpr const char* Door = "state_qwen_delta_wide_twelve_one";
  if (d->rows < 9 || d->rows > dw::WideMost) return refuse(Door, "rows out of range");
  if (d->slots < 1 || d->slots > 64) return refuse(Door, "slots out of range");
  if (d->stride < 755712 || d->stride > 67108864 || d->stride % 16) return refuse(Door, "tapes at odd places");
  for (int i = 0; i < 4; ++i)
    if (!std::isfinite(d->scale[i]) || d->scale[i] <= 0.f) return refuse(Door, "invalid twelve-bit scale");
  if (bad_ptr(d->work, 256) ||
      bad_ptrs(d->hidden, d->matrix, d->conv, d->decay, d->bias, d->norm, d->pending, d->before, d->tail, d->tapes, d->last, d->wide, d->mix_norm, d->mix_down, d->mix_up, d->gains) ||
      bad_opts(d->mix_block, d->mixed))
    return refuse(Door, "null or misaligned pointer");

  dw::WideArgs args{};
  args.rows = d->rows;
  if (const char* wrong = dw::take_wide(args.chats, d->rows, d->slots, d->which, d->counts)) return refuse(Door, wrong);
  for (int i = 0; i < 4; ++i) args.scale[i] = d->scale[i];
  const auto halves = [](const void* p) { return static_cast<const half*>(p); };
  const auto codes = [](const void* p) { return static_cast<const uint4*>(p); };
  args.hidden = halves(d->hidden);
  args.matrix = codes(d->matrix);
  args.conv = halves(d->conv);
  args.decay = halves(d->decay);
  args.bias = halves(d->bias);
  args.norm = halves(d->norm);
  args.pending = static_cast<const unsigned*>(d->pending);
  args.states = static_cast<float*>(d->before);
  args.tails = halves(d->tail);
  args.tapes = static_cast<char*>(d->tapes);
  args.stride = size_t(d->stride);
  args.last = codes(d->last);
  args.wide = static_cast<float*>(d->wide);
  args.mix_norm = halves(d->mix_norm);
  args.mix_down = codes(d->mix_down);
  args.mix_up = codes(d->mix_up);
  args.mix_block = halves(d->mix_block);
  args.mixed = static_cast<half*>(d->mixed ? d->mixed : d->hidden);
  args.gains = static_cast<float*>(d->gains);
  args.work = static_cast<dw::WideWork*>(d->work);

  if (d->rows <= 32) return run_wide<32>(args, queue);
  if (d->rows <= 48) return run_wide<48>(args, queue);
  return run_wide<64>(args, queue);
}
