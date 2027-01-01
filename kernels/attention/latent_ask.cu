// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41ask6/ask6.cu. Changed for Honeypot.
// VLLM_V41_ASK6: what a round's six rows ask of the index, in one launch: the eight heads' queries and their weights.
//
// It stands for seven: the indexer's wq_b (cuBLASLt's multiply and its sum of splits), step_rope._turn,
// quant_rope._qdq in groups of 32, weights_proj (two again) and the product with 1/64. The same bytes: the sums keep
// the library's order, found from its answers (one card, 704,256 words, half of them nothing but rounding error):
//
//   wq_b          K 1280 in 4 splits of 320, each one chain of tensor-core steps of 4 in rising order; the splits are
//                 added in line in FP32 and rounded once
//   weights_proj  K 5120 in 40 splits of 128, each such a chain; added in the same way
//
// Under the server's setting (torch_utils.set_high_precision_cuda_matmul_defaults). Without it the library rounds every
// split of weights_proj to FP16 before it adds.
//
// A block has 32 columns of wq_b, a quarter of a head: one group of the rounding, and pairs turn within it. So nothing
// leaves its block. One more block makes the weights. No block waits for another.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "latent_chain.cuh"
#include "../multiply/half_tiles.cuh"

namespace {
constexpr int Rows = 6, Heads = 8, Head = 128, Group = 32, Deep = 5120, Low = 1280, Turn = 64;
constexpr int Splits = 4, Part = Low / Splits, WeightSplits = 40, WeightPart = Deep / WeightSplits;
constexpr int Tiles = Heads * Head / Group, Threads = 32 * Splits;

struct Args {
  int rows;
  const half *low, *wq;     // [6, 1280], [1024, 1280]
  const float* angles;      // [6, 64]: cos of 32 frequencies, then their sin
  const half *x, *wp;       // [6, 5120], [8, 5120]
  half *query, *weights;    // [6, 8, 128], [6, 8]
};

// quant_rope._fp4_value: E2M1, to the nearest, ties to even; the sign stays.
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
__device__ __forceinline__ float power_above(float x) {  // quant_rope._ceil_power_two
  const unsigned u = __float_as_uint(x);
  return __uint_as_float(((u >> 23) + ((u & 0x7fffffu) != 0)) << 23);
}

__device__ __forceinline__ void queries(const Args& a, float* room) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x;
  const int row = min((lane & 3) + 4 * (lane >> 4), a.rows - 1), col = tile * Group + 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4);
  float c[8] = {};
  chain<Part>(c, a.low + row * Low + warp * Part, a.wq + col * Low + warp * Part);
  float2* red = reinterpret_cast<float2*>(room);  // [split][pair][lane]
#pragma unroll
  for (int j = 0; j < 4; ++j) red[(warp * 4 + j) * 32 + lane] = make_float2(c[2 * j], c[2 * j + 1]);
  __syncthreads();
  // Now a thread has one pair of columns of one row: pair j = its warp's number.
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
    const float cs = a.angles[m * Turn + i], sn = a.angles[m * Turn + Turn / 2 + i];
    v = make_float2(rounded(__fsub_rn(__fmul_rn(v.x, cs), __fmul_rn(v.y, sn))), rounded(__fadd_rn(__fmul_rn(v.x, sn), __fmul_rn(v.y, cs))));
  }
  // The largest of the row's 32: eight lanes of this warp and eight of the one with the other four columns of each eight.
  float most = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
  for (int d = 2; d < 16; d *= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, d));
  room[threadIdx.x] = most;
  __syncthreads();
  most = fmaxf(fmaxf(most, room[threadIdx.x ^ 64]), 0x1.8p-124f);  // 6 x 2^-126
  const float scale = power_above(__fmul_rn(most, float(1.0 / 6.0)));
  if (m < a.rows)
    *reinterpret_cast<half2*>(a.query + m * Heads * Head + tile * Group + at) =
        __floats2half2_rn(__fmul_rn(fp4(__fdiv_rn(v.x, scale)), scale), __fmul_rn(fp4(__fdiv_rn(v.y, scale)), scale));
}

__device__ __forceinline__ void weights(const Args& a, float* room) {
  const int lane = threadIdx.x & 31, quad = (threadIdx.x >> 5) * Splits + ((lane >> 2) & 3);  // sixteen products of 8 x 8 at a time, a split each
  const int row = min((lane & 3) + 4 * (lane >> 4), a.rows - 1), col = (lane & 3) + 4 * (lane >> 4);
  float* part = room;  // [40][6][8]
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
  if (threadIdx.x < unsigned(a.rows * Heads)) {
    float v = part[threadIdx.x];
#pragma unroll 4
    for (int s = 1; s < WeightSplits; ++s) v = __fadd_rn(v, part[s * Rows * Heads + threadIdx.x]);
    a.weights[threadIdx.x] = __float2half_rn(__fmul_rn(rounded(v), 1.f / 64.f));
  }
}

struct RoundAskArgs {
  int rows;
  int narrow;
  const int* meta;
  const half *low, *wq;
  const half *x, *wp;
  uint64_t* positions;
  uint8_t* valid;
  uint64_t* stats;
  half *query, *weights;
};

__device__ __forceinline__ void round_queries(const RoundAskArgs& a, float* room) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x;
  const int pos0 = a.meta[1];
  const int row = min((lane & 3) + 4 * (lane >> 4), a.rows - 1), col = tile * Group + 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4);
  float c[8] = {};
  chain_pipe<Part>(c, a.low + row * Low + warp * Part, a.wq + col * Low + warp * Part);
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
    const float f = powf(160000.f, -i / 32.f) * (1.f - 0.9375f * fminf(1.f, fmaxf(0.f, (i - 15) * .1f)));
    float sn, cs;
    sincosf((pos0 + m) * f, &sn, &cs);
    v = make_float2(rounded(__fsub_rn(__fmul_rn(v.x, cs), __fmul_rn(v.y, sn))), rounded(__fadd_rn(__fmul_rn(v.x, sn), __fmul_rn(v.y, cs))));
  }
  float most = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
  for (int d = 2; d < 16; d *= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, d));
  room[threadIdx.x] = most;
  __syncthreads();
  most = fmaxf(fmaxf(most, room[threadIdx.x ^ 64]), 0x1.8p-124f);
  const float scale = power_above(__fmul_rn(most, float(1.0 / 6.0)));
  if (m < Rows) {
    *reinterpret_cast<half2*>(a.query + m * Heads * Head + tile * Group + at) =
        m < a.rows ? __floats2half2_rn(__fmul_rn(fp4(__fdiv_rn(v.x, scale)), scale), __fmul_rn(fp4(__fdiv_rn(v.y, scale)), scale))
                   : __floats2half2_rn(0.f, 0.f);
  }
}

__device__ __forceinline__ void round_weights(const RoundAskArgs& a, float* room) {
  const int t = threadIdx.x, lane = t & 31, quad = (t >> 5) * Splits + ((lane >> 2) & 3);
  if (t < Rows) {
    const int p = a.meta[1] + t;
    a.valid[t] = uint8_t(t < a.rows);
    a.positions[t] = uint64_t(a.narrow && p >= 16384 ? 16376 + (p & 7) : p);
  }
  if (t < 4) a.stats[t] = 0;
  const int row = min((lane & 3) + 4 * (lane >> 4), a.rows - 1), col = (lane & 3) + 4 * (lane >> 4);
  float* part = room;
#pragma unroll 1
  for (int split = quad; split < quad + 48; split += 16) {
    const int s = min(split, WeightSplits - 1);
    float c[8] = {};
    chain_pipe<WeightPart>(c, a.x + row * Deep + s * WeightPart, a.wp + col * Deep + s * WeightPart);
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

__global__ void __launch_bounds__(Threads) round_ask_kernel(const __grid_constant__ RoundAskArgs a) {
  __shared__ __align__(8) float room[WeightSplits * Rows * Heads];
  static_assert(sizeof(room) >= Splits * Threads * sizeof(float2));
  if (blockIdx.x < Tiles)
    round_queries(a, room);
  else
    round_weights(a, room);
}

__global__ void __launch_bounds__(Threads) ask6_kernel(const __grid_constant__ Args step) {
  const int first = blockIdx.y * Rows;
  const Args a{min(Rows, step.rows - first), step.low + first * Low, step.wq,
               step.angles + first * Turn, step.x + first * Deep, step.wp,
               step.query + first * Heads * Head, step.weights + first * Heads};
  __shared__ __align__(8) float room[WeightSplits * Rows * Heads];
  static_assert(sizeof(room) >= Splits * Threads * sizeof(float2));
  if (blockIdx.x < Tiles)
    queries(a, room);
  else
    weights(a, room);
}

// latent_ask repeats a projection for each set of six. On a long read keep
// the four 320-column partial sums but tile their inputs 128 by 128.
struct QueryMatrix {
  static constexpr int width = Low, columns = Heads * Head;
  int rows;
  const half *low, *matrix;
  half* query;
  __device__ uint4 left(int r, int k) const { return honeypot::dense::eight(low + r * width + k); }
  __device__ uint4 right(int c, int k) const { return honeypot::dense::eight(matrix + c * width + k); }
  __device__ void store(int r, int c, float x, float y) const {
    *reinterpret_cast<half2*>(query + r * columns + c) = __floats2half2_rn(x, y);
  }
};
constexpr auto project = honeypot::dense::many<QueryMatrix, Splits>;

// Four blocks turn a row. A half warp covers a full group of 32. Its
// neighbours share the exponent, including where the source was zero.
// The small weight projection still uses all 40 of its original chains.
__global__ void finish_ask(const __grid_constant__ Args a) {
  const int first = int(blockIdx.x) - (a.query ? a.rows * 4 : 0);
  if (first >= 0) {
    __shared__ float room[WeightSplits * Rows * Heads];
    const int r = first * Rows;
    weights(Args{min(Rows, a.rows - r), nullptr, nullptr, nullptr, a.x + r * Deep, a.wp,
                 nullptr, a.weights + r * Heads}, room);
    return;
  }
  const int row = blockIdx.x / 4;
  const int c = 2 * ((blockIdx.x % 4) * Threads + threadIdx.x);
  auto* pair = reinterpret_cast<half2*>(a.query + row * Heads * Head + c);
  float2 v = __half22float2(*pair);
  if (c % Head >= Head - Turn) {
    const int at = row * Turn + (c % Head - (Head - Turn)) / 2;
    const float cs = a.angles[at], sn = a.angles[at + Turn / 2];
    v = make_float2(rounded(__fsub_rn(__fmul_rn(v.x, cs), __fmul_rn(v.y, sn))),
                    rounded(__fadd_rn(__fmul_rn(v.x, sn), __fmul_rn(v.y, cs))));
  }
  float peak = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
  for (int d = 8; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d, 16));
  const float scale = power_above(__fmul_rn(fmaxf(peak, 0x1.8p-124f), float(1.0 / 6.0)));
  *pair = __floats2half2_rn(__fmul_rn(fp4(__fdiv_rn(v.x, scale)), scale),
                            __fmul_rn(fp4(__fdiv_rn(v.y, scale)), scale));
}
}  // namespace

static honeypot::Kernels ready(ask6_kernel, round_ask_kernel, project, finish_ask);

int32_t attention_latent_round_ask(const attention_latent_round_ask_t* d, void* queue) {
  const RoundAskArgs a{d->rows, d->narrow, static_cast<const int*>(d->meta),
                       static_cast<const half*>(d->low), static_cast<const half*>(d->matrix),
                       static_cast<const half*>(d->hidden), static_cast<const half*>(d->project),
                       static_cast<uint64_t*>(d->positions), static_cast<uint8_t*>(d->valid),
                       static_cast<uint64_t*>(d->stats), static_cast<half*>(d->query), static_cast<half*>(d->weights)};
  return honeypot::launch(__func__, round_ask_kernel, Tiles + 1, Threads, a, queue);
}

int32_t attention_latent_ask(const attention_latent_ask_t* d, void* queue) {
  const Args a{d->rows, static_cast<const half*>(d->low), static_cast<const half*>(d->matrix),
               static_cast<const float*>(d->angles), static_cast<const half*>(d->hidden),
               static_cast<const half*>(d->project), static_cast<half*>(d->query), static_cast<half*>(d->weights)};
  return honeypot::launch(__func__, ask6_kernel, dim3(Tiles + 1, (d->rows+5)/6), Threads, a, queue);
}

int32_t attention_latent_prompt_ask(const attention_latent_prompt_ask_t* d, void* queue) {
  const Args a{d->rows, static_cast<const half*>(d->low), static_cast<const half*>(d->matrix),
               static_cast<const float*>(d->angles), static_cast<const half*>(d->hidden),
               static_cast<const half*>(d->project), static_cast<half*>(d->query), static_cast<half*>(d->weights)};
  const QueryMatrix mat{a.rows, a.low, a.wq, a.query};
  if (int err = honeypot::launch(__func__, project, dim3(8, (a.rows+127)/128), 256, mat, queue)) return err;
  return honeypot::launch(__func__, finish_ask, a.rows * 4 + (a.rows+5)/6, Threads, a, queue);
}

int32_t attention_latent_prompt_queries(const attention_latent_prompt_queries_t* d, void* queue) {
  const Args a{d->rows, static_cast<const half*>(d->low), static_cast<const half*>(d->matrix),
               static_cast<const float*>(d->angles), nullptr, nullptr, static_cast<half*>(d->query), nullptr};
  const QueryMatrix mat{a.rows, a.low, a.wq, a.query};
  if (int err = honeypot::launch(__func__, project, dim3(8, (a.rows+127)/128), 256, mat, queue)) return err;
  return honeypot::launch(__func__, finish_ask, a.rows * 4, Threads, a, queue);
}

int32_t attention_latent_prompt_weights(const attention_latent_prompt_weights_t* d, void* queue) {
  const Args a{d->rows, nullptr, nullptr, nullptr, static_cast<const half*>(d->hidden),
               static_cast<const half*>(d->project), nullptr, static_cast<half*>(d->weights)};
  return honeypot::launch(__func__, finish_ask, (a.rows+5)/6, Threads, a, queue);
}
