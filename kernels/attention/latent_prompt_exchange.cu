// SPDX-License-Identifier: Apache-2.0
// A complete prompt index owns the exchange area until every rank has
// copied back its choices. Use the board's existing two-bank epoch and
// error word, including on ranks with no rows in the final slice.
#include "../include/attention_doors.h"
#include "../links/exchange.cuh"

namespace {
using namespace honeypot;
__global__ void spread(attention_latent_prompt_spread_t a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.length / 16) return;
  const uint4 v = static_cast<const uint4*>(a.input)[i];
  static_cast<uint4*>(a.dst0)[i] = v;
  static_cast<uint4*>(a.dst1)[i] = v;
  static_cast<uint4*>(a.dst2)[i] = v;
  static_cast<uint4*>(a.dst3)[i] = v;
}

// The gates take contiguous [sender][owned row][6400] quarters. Each
// sender has a disjoint range on every card between the two meetings.
constexpr int Vectors = 6400 / 8;
__global__ void scatter(attention_latent_prompt_scatter_t a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int size = links::quarter(a.rows) * Vectors;
  if (i >= size) return;
  const auto* input = static_cast<const uint4*>(a.input);
  static_cast<uint4*>(a.dst0)[i] = input[i];
  static_cast<uint4*>(a.dst1)[i] = input[size + i];
  static_cast<uint4*>(a.dst2)[i] = input[2 * size + i];
  if (3 * size + i < a.rows * Vectors) static_cast<uint4*>(a.dst3)[i] = input[3 * size + i];
}

__global__ void fence(attention_latent_prompt_meet_t a) {
  using namespace honeypot::links;
  const Group board{a.rank, 4, 0, static_cast<Box*>(a.box0), static_cast<Box*>(a.box1),
                    static_cast<Box*>(a.box2), static_cast<Box*>(a.box3)};
  const auto* meta = static_cast<const unsigned*>(a.meta);
  meet(board, make_uint4(0xd5000000u | (a.layer << 16) | a.phase, meta[1], meta[6], a.rows), 0, 1);
}
// A score tile reuses the same keys across eight questions. Stage once
// for the entire chunk so that consecutive keys hit neighbouring sectors.
__global__ void keys(attention_latent_prompt_keys_t a) {
  const int at = blockIdx.x * blockDim.x + threadIdx.x;
  const int end = (static_cast<const int*>(a.meta)[1] + a.rows) / a.ratio;
  if (at < min(a.groups, end) * 17) {
    static_cast<unsigned*>(a.output)[at] =
        static_cast<const unsigned*>(a.cache)[(at / 17) * 89 + 72 + at % 17];
  }
}
const Kernels ready(spread, scatter, fence, keys);
}  // namespace

int32_t attention_latent_prompt_spread(const attention_latent_prompt_spread_t* a, void* q) {
  if (a->length % 16) return honeypot::refuse(__func__, "expected complete vectors");
  return honeypot::launch(__func__, spread, (a->length + 4095) / 4096, 256, *a, q);
}

int32_t attention_latent_prompt_scatter(const attention_latent_prompt_scatter_t* a, void* q) {
  if (a->rows < 8 || a->rows > 4092) return honeypot::refuse(__func__, "expected 8 to 4092 rows");
  const int size = honeypot::links::quarter(a->rows) * Vectors;
  return honeypot::launch(__func__, scatter, (size + 255) / 256, 256, *a, q);
}

int32_t attention_latent_prompt_meet(const attention_latent_prompt_meet_t* a, void* q) {
  return honeypot::launch(__func__, fence, 1, 1, *a, q);
}

int32_t attention_latent_prompt_keys(const attention_latent_prompt_keys_t* a, void* q) {
  return honeypot::launch(__func__, keys, (a->groups * 17 + 255) / 256, 256, *a, q);
}
