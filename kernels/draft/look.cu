// SPDX-License-Identifier: Apache-2.0
// The drafter's look back on one card.
#include "window.cuh"

namespace honeypot::drafting {
namespace {
const Kernels kernels(rotate_block<2, draft_sized_turn_t>, rotate_block<8, draft_sized_turn_t>, remember<8, draft_remember_t>, rotate_block<8, draft_turn_t>, attend<8, draft_look_t>, combine<8, draft_collect_t>);
}  // namespace
}  // namespace honeypot::drafting

using namespace honeypot;
using namespace honeypot::drafting;

int32_t draft_remember(const draft_remember_t* d, void* queue) {
  if (!pass_rows(d->rows) || d->slots < 16 || d->slots % 16)
    return refuse("draft_remember", "expected 1 to 8192 rows and whole pages");
  return launch("draft_remember", remember<8, draft_remember_t>, d->rows, 256, *d, queue);
}

int32_t draft_turn(const draft_turn_t* d, void* queue) {
  if (!chats_ok(d->chats) || !block_ok(d->block)) return refuse("draft_turn", "expected 1 to 16 blocks of 2 to 16 rows");
  return launch("draft_turn", rotate_block<8, draft_turn_t>, dim3(5, d->chats * d->block), 256, *d, queue);
}

int32_t draft_look(const draft_look_t* d, void* queue) {
  constexpr char Door[] = "draft_look";
  if (const char* error = wrong_look(*d)) return refuse(Door, error);
  return launch(Door, attend<8, draft_look_t>, dim3(Pieces<8>, 8, d->chats), 256, *d, queue);
}

int32_t draft_collect(const draft_collect_t* d, void* queue) {
  if (d->rows < 2 || d->rows > 256) return refuse("draft_collect", "expected 2 to 256 rows");
  return launch("draft_collect", combine<8, draft_collect_t>, 32 * d->rows, 128, *d, queue);
}

int32_t draft_sized_turn(const draft_sized_turn_t* d, void* queue) {
  if (!chats_ok(d->chats) || !block_ok(d->block) || !(d->epsilon > 0) || !isfinite(d->epsilon)
      || (d->keys != 2 && d->keys != 8) || d->queries < 16 || d->queries > 32 || d->queries % d->keys)
    return refuse("draft_sized_turn", "invalid GQA block");
  const dim3 grid((d->keys + d->queries + 7) / 8, d->chats * d->block);
  auto rotate = d->keys == 2 ? rotate_block<2, draft_sized_turn_t> : rotate_block<8, draft_sized_turn_t>;
  return launch("draft_sized_turn", rotate, grid, 256, *d, queue);
}
