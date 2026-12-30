// SPDX-License-Identifier: Apache-2.0
// PLI Labs V-12 7cc56eb3, decode/kernels/inkling2_attend/attend.cu.
// One door per cache format. The split blocks must be resident together.
// V-12 credits the idea of splits and one owner of the new keys to
// 1Cat v1.6.1 decode_attention2.py (2e4c060). No lines taken from it.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "ink_round_far.cuh"

namespace {
static_assert(sizeof(Table) == 47872 && sizeof(Room) == 1228800);
static_assert(ink::Ring * ink::KeyHeadsCard * 2 * ink::Head * sizeof(half) == 1114112);
static_assert(4096 / ink::kv8::Places * ink::kv8::Slab * 2 * ink::KeyHeadsCard == 2359296);

__global__ void prepare(const __grid_constant__ attention_ink_table_t w) {
  auto* table = static_cast<Table*>(w.table);
  const int n = blockIdx.x * 256 + threadIdx.x;
  const auto* bank = static_cast<const float*>(w.rel_proj);
  table->rel[n / ink::Rel][n % ink::Rel] = __float2half_rn(bank[(n % ink::Rel) * ink::Reach + n / ink::Rel]);
  if (n < ink::HeadsCard * Head) table->q_scale[n / Head][n % Head] = static_cast<const float*>(w.q_scale)[n];
  if (n < ink::HeadsCard * ink::Rel) table->r_scale[n / ink::Rel][n % ink::Rel] = static_cast<const float*>(w.r_scale)[n];
  if (n < ink::Taps * Side)
    for (int kind = 0; kind < 2; ++kind) {
      const auto* taps = static_cast<const float*>(kind ? w.v_taps : w.k_taps);
      table->taps[kind][n / Side][n % Side] = taps[n] + (n < Side ? 1.f : 0.f);
    }
}

template <class Door>
int32_t round(const char* name, const Door& d, int places, void* queue) {
  const bool far = places != ink::Ring;
  const uint64_t length = uint64_t(places) * (far ? 576 : 1024);
  if (d.kv_step % 16 || d.history_step % 16 || (d.slots > 1 && (d.kv_step < length || d.history_step < 32768)))
    return honeypot::refuse(name, "misaligned or overlapping chat slots");
  Args a{};
  a.wide = static_cast<const half*>(d.wide);
  a.round = static_cast<ink::Round*>(d.head);
  a.kv = static_cast<half*>(d.kv);
  a.history = static_cast<half*>(d.history);
  a.table = static_cast<const Table*>(d.table);
  a.out = static_cast<half*>(d.gated);
  a.room = static_cast<Room*>(d.room);
  a.status = static_cast<uint32_t*>(d.status);
  a.kv_step = d.kv_step;
  a.history_step = d.history_step;
  a.limit = d.limit;
  a.slots = d.slots;
  a.places = places;
  a.far = far;
  a.splits = far ? FarSplits : NearSplits;
  a.reach = far ? 1 << 30 : ink::Reach - 1;
  a.down = far ? 30.f : 0.f;
  a.lowered = far ? 0xcf80u : 0u;
  a.rehearse = true;
  if (far)
    return honeypot::launch_together(name, far_keys::attend, ink::KeyHeadsCard * FarSplits, far_keys::Threads, a, queue);
  return honeypot::launch_together(name, attend, ink::KeyHeadsCard * NearSplits, Threads, a, queue);
}

const honeypot::Kernels kernels(prepare, attend);
const honeypot::Kernels far_kernel(sizeof(far_keys::Shared), far_keys::attend);
}  // namespace

int32_t attention_ink_table(const attention_ink_table_t* d, void* queue) {
  return honeypot::launch("attention_ink_table", prepare, ink::Reach * ink::Rel / 256, 256, *d, queue);
}

int32_t attention_ink_local(const attention_ink_local_t* d, void* queue) {
  return round("attention_ink_local", *d, ink::Ring, queue);
}

int32_t attention_ink_global(const attention_ink_global_t* d, void* queue) {
  return round("attention_ink_global", *d, d->pages * 4096, queue);
}
