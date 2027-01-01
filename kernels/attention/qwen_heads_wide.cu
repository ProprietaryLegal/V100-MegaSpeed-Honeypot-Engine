// SPDX-License-Identifier: Apache-2.0
// Wide one-card Qwen4 indexed attention + mixer doors (1..64 rows, 1..8 chats, FP16 and twelve-bit).
#include "../links/qwen_heads_wide.cuh"

#include "../common/door.hpp"
#include "../include/attention_doors.h"

#include <cmath>

namespace {
using namespace honeypot;
using namespace honeypot::qwen;
using namespace honeypot::qwen::heads_wide;

Kernels wide_heads_programs(
    wide_heads_prep,
    wide_heads_proj<weights::Half, 8>,
    wide_heads_proj<weights::Twelve, 4>,
    wide_heads_proj<weights::Twelve, 8>,
    wide_heads_score,
    wide_heads_narrow,
    wide_heads_tell,
    wide_heads_gather,
    wide_heads_out<weights::Half, 8>,
    wide_heads_out<weights::Twelve, 4>,
    wide_heads_out<weights::Twelve, 8>,
    wide_heads_mix_down<weights::Half>,
    wide_heads_mix_down<weights::Twelve>,
    wide_heads_mix_inner,
    wide_heads_mix_up<weights::Half>,
    wide_heads_mix_up<weights::Twelve>);
Kernels wide_heads_read_program(int(sizeof(heads::Reading)), wide_heads_read);

template <class Loader>
int32_t run_heads_wide(const char* name, const ArgsT<Loader>& a, int room, void* queue) {
  // No chat has more pages than the cache, but chats with one beginning share theirs, and each of their rows has its own score for every page.
  if (int64_t(room / heads::Leaf) * a.rows > PageRows) return refuse(name, "more rows than there is room for scores");
  const AttnArgs attn{
      a.rows,    a.chats,  a.qnorm,  a.knorm,  a.iqnorm, a.iknorm, a.letters, a.stride,
      a.first,   a.places, a.angles, a.table,  a.past,   a.history, a.keys,   a.values,
      a.index,   a.work,
  };
  if (int e = launch(name, wide_heads_prep, dim3(1), 256, attn, queue)) return e;
  if constexpr (Loader::Scaled) {
    auto proj_fn = a.rows <= 32 ? wide_heads_proj<Loader, 4> : wide_heads_proj<Loader, 8>;
    if (int e = launch(name, proj_fn, dim3(ProjBlocksAll), 128, a, queue)) return e;
  } else {
    if (int e = launch(name, wide_heads_proj<Loader, 8>, dim3(ProjBlocksAll), 128, a, queue)) return e;
  }
  if (int e = launch(name, wide_heads_score, dim3(80), 512, attn, queue)) return e;
  if (int e = launch(name, wide_heads_narrow, dim3(a.rows), 256, attn, queue)) return e;
  if (int e = launch(name, wide_heads_tell, dim3(80), 512, attn, queue)) return e;

  // Run persistent 80-block read + fused gather/keep in waves of <= 16 rows (0 extra VRAM).
  for (int c_begin = 0; c_begin < a.chats.count;) {
    int c_end = c_begin + 1;
    const int row_base = a.chats.first(c_begin);
    while (c_end < a.chats.count && a.chats.first(c_end + 1) - row_base <= Most) ++c_end;
    const int wave_rows = a.chats.first(c_end) - row_base;
    const WaveArgs wa{attn, c_begin, c_end, row_base, wave_rows};
    if (int e = launch(name, wide_heads_read, dim3(ReadBlocks), 512, wa, queue)) return e;
    if (int e = launch(name, wide_heads_gather, dim3(D::Heads + 1, wave_rows), 256, wa, queue)) return e;
    c_begin = c_end;
  }

  if constexpr (Loader::Scaled) {
    auto out_fn = a.rows <= 32 ? wide_heads_out<Loader, 4> : wide_heads_out<Loader, 8>;
    if (int e = launch(name, out_fn, dim3(OutBlocks), 128, a, queue)) return e;
  } else {
    if (int e = launch(name, wide_heads_out<Loader, 8>, dim3(OutBlocks), 128, a, queue)) return e;
  }

  const MixInnerArgs ia{a.rows, a.mix_work, a.mix_block};
  if (int e = launch(name, wide_heads_mix_down<Loader>, dim3(MixDowns), 256, a, queue)) return e;
  if (int e = launch(name, wide_heads_mix_inner, dim3(4, a.rows), 256, ia, queue)) return e;
  if (int e = launch(name, wide_heads_mix_up<Loader>, dim3(MixUps), 256, a, queue)) return e;
  return 0;
}
}  // namespace

int32_t attention_qwen_heads_wide_one(const attention_qwen_heads_wide_one_t* d, void* queue) {
  if (d->room < heads::Leaf || d->room > heads::ChatPages<1> * heads::Leaf || d->room % heads::Leaf)
    return refuse("attention_qwen_heads_wide_one", "invalid room");
  if (d->stride < 16 || d->stride % 16)
    return refuse("attention_qwen_heads_wide_one", "letters at odd places");
  for (const int at : {d->first, d->places, d->angles, d->table})
    if (at < 0 || at % 16) return refuse("attention_qwen_heads_wide_one", "letters at odd places");
  if (bad_ptr(d->work, 256) || bad_ptr(d->mix_work, 256) ||
      bad_ptrs(d->hidden, d->matrix, d->qnorm, d->knorm, d->iqnorm, d->iknorm, d->letters, d->past, d->history, d->keys, d->values, d->index, d->last, d->wide, d->mix_norm, d->mix_down, d->mix_up, d->gains) ||
      bad_opts(d->mix_block, d->mixed))
    return refuse("attention_qwen_heads_wide_one", "null or misaligned pointer");
  WideGroups chats;
  if (const char* wrong = take_wide(chats, d->rows, d->slots, d->which, d->counts))
    return refuse("attention_qwen_heads_wide_one", wrong);

  const ArgsT<weights::Half> a{
      d->rows,
      chats,
      static_cast<half*>(d->hidden),
      static_cast<const half*>(d->matrix),
      static_cast<const half*>(d->qnorm),
      static_cast<const half*>(d->knorm),
      static_cast<const half*>(d->iqnorm),
      static_cast<const half*>(d->iknorm),
      static_cast<const char*>(d->letters),
      size_t(d->stride),
      d->first,
      d->places,
      d->angles,
      d->table,
      static_cast<const half*>(d->past),
      static_cast<half*>(d->history),
      static_cast<half*>(d->keys),
      static_cast<half*>(d->values),
      static_cast<half*>(d->index),
      static_cast<const half*>(d->last),
      static_cast<float*>(d->wide),
      static_cast<const half*>(d->mix_norm),
      static_cast<const half*>(d->mix_down),
      static_cast<const half*>(d->mix_up),
      static_cast<const half*>(d->mix_block),
      static_cast<half*>(d->mixed),
      static_cast<float*>(d->gains),
      static_cast<HeadsWideWork*>(d->work),
      static_cast<HeadsMixWork*>(d->mix_work),
  };
  return run_heads_wide("attention_qwen_heads_wide_one", a, d->room, queue);
}

int32_t attention_qwen_heads_wide_twelve_one(const attention_qwen_heads_wide_twelve_one_t* d, void* queue) {
  if (d->room < heads::Leaf || d->room > heads::ChatPages<1> * heads::Leaf || d->room % heads::Leaf)
    return refuse("attention_qwen_heads_wide_twelve_one", "invalid room");
  if (d->stride < 16 || d->stride % 16)
    return refuse("attention_qwen_heads_wide_twelve_one", "letters at odd places");
  for (const int at : {d->first, d->places, d->angles, d->table})
    if (at < 0 || at % 16) return refuse("attention_qwen_heads_wide_twelve_one", "letters at odd places");
  for (int i = 0; i < 4; ++i)
    if (!std::isfinite(d->scale[i]) || d->scale[i] <= 0.f)
      return refuse("attention_qwen_heads_wide_twelve_one", "invalid twelve-bit scale");
  if (bad_ptr(d->work, 256) || bad_ptr(d->mix_work, 256) ||
      bad_ptrs(d->hidden, d->matrix, d->qnorm, d->knorm, d->iqnorm, d->iknorm, d->letters, d->past, d->history, d->keys, d->values, d->index, d->last, d->wide, d->mix_norm, d->mix_down, d->mix_up, d->gains) ||
      bad_opts(d->mix_block, d->mixed))
    return refuse("attention_qwen_heads_wide_twelve_one", "null or misaligned pointer");
  WideGroups chats;
  if (const char* wrong = take_wide(chats, d->rows, d->slots, d->which, d->counts))
    return refuse("attention_qwen_heads_wide_twelve_one", wrong);

  const auto w12 = [](const void* p, float s) { return weights::Twelve::Source{static_cast<const uint4*>(p), s}; };
  const ArgsT<weights::Twelve> a{
      d->rows,
      chats,
      static_cast<half*>(d->hidden),
      w12(d->matrix, d->scale[0]),
      static_cast<const half*>(d->qnorm),
      static_cast<const half*>(d->knorm),
      static_cast<const half*>(d->iqnorm),
      static_cast<const half*>(d->iknorm),
      static_cast<const char*>(d->letters),
      size_t(d->stride),
      d->first,
      d->places,
      d->angles,
      d->table,
      static_cast<const half*>(d->past),
      static_cast<half*>(d->history),
      static_cast<half*>(d->keys),
      static_cast<half*>(d->values),
      static_cast<half*>(d->index),
      w12(d->last, d->scale[1]),
      static_cast<float*>(d->wide),
      static_cast<const half*>(d->mix_norm),
      w12(d->mix_down, d->scale[2]),
      w12(d->mix_up, d->scale[3]),
      static_cast<const half*>(d->mix_block),
      static_cast<half*>(d->mixed),
      static_cast<float*>(d->gains),
      static_cast<HeadsWideWork*>(d->work),
      static_cast<HeadsMixWork*>(d->mix_work),
  };
  return run_heads_wide("attention_qwen_heads_wide_twelve_one", a, d->room, queue);
}
