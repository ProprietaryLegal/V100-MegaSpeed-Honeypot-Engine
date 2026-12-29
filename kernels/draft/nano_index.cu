// SPDX-License-Identifier: Apache-2.0
#include "../attention/nano_search.cuh"
#include "../include/draft_doors.h"

namespace {
using namespace honeypot::rows;
using namespace honeypot::nano::attention;
namespace regions = honeypot::nano::search::regions;

// Draft pages belong to a single chat and never enter the target cache.
// Append two 64-code groups and their FP32 scales after the original KV.
__global__ void pack_keys(draft_nano_keys_t a) {
  __shared__ half index[128];
  const int row = blockIdx.x, place = ints(a.places)[row], t = threadIdx.x;
  normalize<3072>(h(a.input) + row * 3072, h(a.qw), h(a.qb), h(a.normalized) + row * 3072);
  if (place < 0) return;
  half* cache = h(a.cache) + place * 580;
  for (int i = t; i < 512; i += 256) cache[i] = h(a.kv)[row * 512 + i];
  normalize<128>(h(a.raw) + row * 132, h(a.kw), h(a.kb), index);
  __syncthreads();
  if (t >= 64) return;
  const float x = float(index[2 * t]), y = float(index[2 * t + 1]);
  const float peak = honeypot::warp_max(fmaxf(fabsf(x), fabsf(y)));
  const float scale = peak == 0.f ? 1.f : peak / 127.f;
  auto* codes = reinterpret_cast<int8_t*>(cache + 512);
  if (!lane()) reinterpret_cast<float*>(codes + 128)[t / 32] = scale;
  codes[2 * t] = static_cast<int8_t>(__float2int_rn(x / scale));
  codes[2 * t + 1] = static_cast<int8_t>(__float2int_rn(y / scale));
}

__global__ void proposal_attention(attention_sparse_mqa_t a) {
  __shared__ float scratch[8 * 258];
  attend_row<1, true>(a, blockIdx.x, scratch);
}
honeypot::Kernels brought(pack_keys, regions::held<true>, proposal_attention);
}  // namespace

int32_t draft_nano_keys(const draft_nano_keys_t* d, void* queue) {
  return honeypot::launch("draft_nano_keys", pack_keys, d->rows, 256, *d, queue);
}

int32_t draft_nano_search(const draft_nano_search_t* d, void* queue) {
  const attention_sparse_mqa_t a{d->rows, d->heads, d->pages, d->slots, d->chats, d->where_at, d->table,
                                 d->q, d->iq, d->raw, d->cache, d->picked, d->scores, d->output};
  if (int code = regions::select<true>(a, queue)) return code;
  return honeypot::launch("draft_nano_search", proposal_attention, a.rows * a.heads, 256, a, queue);
}
