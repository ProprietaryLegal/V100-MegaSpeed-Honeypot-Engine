// SPDX-License-Identifier: Apache-2.0
// Fused index clock + query/weight projection for up to eight rows of up to four chats in one launch
// (from latent_ask.cu and flash.cu::index_clock).
// All eight rows fit natively in a single m8n8k4 MMA tile: 32 query blocks + 1 weights/clock block = 33 blocks.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "latent_chain.cuh"

namespace {
constexpr int Rows = 8, MaxChats = 4, Heads = 8, Head = 128, Group = 32, Deep = 5120, Low = 1280, Turn = 64;
constexpr int Splits = 4, Part = Low / Splits, WeightSplits = 40, WeightPart = Deep / WeightSplits;
constexpr int Tiles = Heads * Head / Group, Threads = 32 * Splits;

struct Chat {
  const int* meta;
  int rows;
  int first;
};

struct Args {
  int rows;
  bool narrow;
  const half *low, *wq;
  const half *x, *wp;
  uint64_t* positions;
  uint8_t* valid;
  uint64_t* stats;
  half *query, *weights;
  Chat chat[MaxChats];
};

__device__ __forceinline__ int raw_pos(const Args& a, int round_row) {
  int c = 0;
#pragma unroll
  for (int k = 1; k < MaxChats; ++k)
    if (a.chat[k].rows > 0 && round_row >= a.chat[k].first) c = k;
  return a.chat[c].meta[1] + (round_row - a.chat[c].first);
}

__device__ __forceinline__ float fp4(float x) {
  const float a = fabsf(x);
  float v = a > 0.25f ? 0.5f : 0.f;
  v = a >= 0.75f ? 1.f : v;
  v = a > 1.25f ? 1.5f : v;
  v = a >= 1.75f ? 2.f : v;
  v = a > 2.5f ? 3.f : v;
  v = a >= 3.5f ? 4.f : v;
  v = a > 5.f ? 6.f : v;
  return __uint_as_float(__float_as_uint(v) | (__float_as_uint(x) & 0x80000000u));
}

__device__ __forceinline__ float power_above(float x) {
  const unsigned u = __float_as_uint(x);
  return __uint_as_float(((u >> 23) + ((u & 0x7fffffu) != 0)) << 23);
}

__device__ __forceinline__ void queries(const Args& a, float* room) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x;
  const int row = min((lane & 3) + 4 * (lane >> 4), a.rows - 1);
  const int col = tile * Group + 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4);
  float c[8] = {};
  chain<Part>(c, a.low + row * Low + warp * Part, a.wq + col * Low + warp * Part);
  float2* red = reinterpret_cast<float2*>(room);
#pragma unroll
  for (int j = 0; j < 4; ++j) red[(warp * 4 + j) * 32 + lane] = make_float2(c[2 * j], c[2 * j + 1]);
  __syncthreads();
  float2 v = red[threadIdx.x];
#pragma unroll
  for (int s = 1; s < Splits; ++s) {
    const float2 w = red[s * Threads + threadIdx.x];
    v.x = __fadd_rn(v.x, w.x), v.y = __fadd_rn(v.y, w.y);
  }
  __syncthreads();
  v.x = rounded(v.x), v.y = rounded(v.y);
  const int m = pair_row(lane, warp), at = 8 * ((lane >> 2) & 3) + pair_col(lane, warp), quarter = tile % (Head / Group);
  if (m < a.rows && quarter >= (Head - Turn) / Group) {
    const int i = ((quarter * Group - (Head - Turn)) + at) / 2;
    const int p = raw_pos(a, m);
    const float f = powf(160000.f, -i / 32.f) * (1.f - 0.9375f * fminf(1.f, fmaxf(0.f, (i - 15) * .1f)));
    float sn, cs;
    sincosf(p * f, &sn, &cs);
    v = make_float2(rounded(__fsub_rn(__fmul_rn(v.x, cs), __fmul_rn(v.y, sn))),
                    rounded(__fadd_rn(__fmul_rn(v.x, sn), __fmul_rn(v.y, cs))));
  }
  float most = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
  for (int d = 2; d < 16; d *= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, d));
  room[threadIdx.x] = most;
  __syncthreads();
  most = fmaxf(fmaxf(most, room[threadIdx.x ^ 64]), 0x1.8p-124f);
  const float scale = power_above(__fmul_rn(most, float(1.0 / 6.0)));
  *reinterpret_cast<half2*>(a.query + m * Heads * Head + tile * Group + at) =
      m < a.rows ? __floats2half2_rn(__fmul_rn(fp4(__fdiv_rn(v.x, scale)), scale),
                                     __fmul_rn(fp4(__fdiv_rn(v.y, scale)), scale))
                 : __floats2half2_rn(0.f, 0.f);
}

__device__ __forceinline__ void weights_and_clock(const Args& a, float* room) {
  const int t = threadIdx.x;
  if (t < 4) a.stats[t] = 0;
  if (t < Rows) {
    if (t < a.rows) {
      const int p = raw_pos(a, t);
      a.valid[t] = 1;
      a.positions[t] = a.narrow && p >= 16384 ? uint64_t(16376 + (p & 7)) : uint64_t(p);
    } else {
      a.valid[t] = 0;
      a.positions[t] = 0;
    }
  }
  const int lane = t & 31, quad = (t >> 5) * Splits + ((lane >> 2) & 3);
  const int row = min((lane & 3) + 4 * (lane >> 4), a.rows - 1), col = (lane & 3) + 4 * (lane >> 4);
  float* part = room;  // [40][8][8]
#pragma unroll 1
  for (int split = quad; split < quad + 48; split += 16) {
    const int s = min(split, WeightSplits - 1);
    float c[8] = {};
    chain<WeightPart>(c, a.x + row * Deep + s * WeightPart, a.wp + col * Deep + s * WeightPart);
    if (split >= WeightSplits) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (const int m = pair_row(lane, j); m < a.rows) {
        float* to = part + (split * Rows + m) * Heads + pair_col(lane, j);
        to[0] = c[2 * j], to[1] = c[2 * j + 1];
      }
  }
  __syncthreads();
  if (t < Rows * Heads) {
    if (t < a.rows * Heads) {
      float v = part[t];
#pragma unroll 4
      for (int s = 1; s < WeightSplits; ++s) v = __fadd_rn(v, part[s * Rows * Heads + t]);
      a.weights[t] = __float2half_rn(__fmul_rn(rounded(v), 1.f / 64.f));
    } else {
      a.weights[t] = __float2half_rn(0.f);
    }
  }
}

__global__ void __launch_bounds__(Threads) eight_index_ask_kernel(const __grid_constant__ Args a) {
  __shared__ __align__(8) float room[WeightSplits * Rows * Heads];
  static_assert(sizeof(room) >= Splits * Threads * sizeof(float2));
  if (blockIdx.x < Tiles)
    queries(a, room);
  else
    weights_and_clock(a, room);
}
}  // namespace

static honeypot::Kernels ready(eight_index_ask_kernel);

int32_t attention_eight_index_ask(const attention_eight_index_ask_t* d, void* queue) {
  if (d->rows < 1 || d->rows > Rows) return honeypot::refuse(__func__, "rows must be 1..8");
  const void* const metas[MaxChats] = {d->meta0, d->meta1, d->meta2, d->meta3};

  Args a{};
  a.rows = d->rows;
  a.narrow = d->narrow;
  a.low = static_cast<const half*>(d->low);
  a.wq = static_cast<const half*>(d->matrix);
  a.x = static_cast<const half*>(d->hidden);
  a.wp = static_cast<const half*>(d->project);
  a.positions = static_cast<uint64_t*>(d->positions);
  a.valid = static_cast<uint8_t*>(d->valid);
  a.stats = static_cast<uint64_t*>(d->stats);
  a.query = static_cast<half*>(d->query);
  a.weights = static_cast<half*>(d->weights);

  int sum = 0;
  bool ended = false;
  for (int c = 0; c < MaxChats; ++c) {
    const int n = d->counts[c];
    if (n < 0 || n > 6) return honeypot::refuse(__func__, "chat row count must be 0..6");
    if (n == 0) {
      if (c == 0) return honeypot::refuse(__func__, "first chat must have at least one row");
      ended = true;
      continue;
    }
    if (ended) return honeypot::refuse(__func__, "nonzero chat count after zero");
    if (!metas[c]) return honeypot::refuse(__func__, "missing meta pointer for active chat");
    a.chat[c].meta = static_cast<const int*>(metas[c]);
    a.chat[c].rows = n;
    a.chat[c].first = sum;
    sum += n;
  }
  if (sum != d->rows) return honeypot::refuse(__func__, "sum of chat counts must equal rows");

  return honeypot::launch(__func__, eight_index_ask_kernel, Tiles + 1, Threads, a, queue);
}
