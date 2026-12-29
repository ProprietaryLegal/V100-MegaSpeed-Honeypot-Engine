// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41dk23_ops/accept.cu. Changed for Honeypot.
// Checks a round's drafts from the four vocabulary shards in one launch: each verify row's
// token is argmax(logits), or argmax(logits / T + G(key, position)) for a sampled request,
// lowest id on a tie. The longest draft prefix that equals those tokens is kept and the
// token at the first difference is the round's last one.
//
// These are the tokens the engine's gathered path (T = 0) and its shard path (T > 0) give,
// so the text does not change. What goes: the all-gather of 6 x 129,280 logits, the block
// statistics, the rejection and resampling kernels.
#include "../common/door.hpp"
#include "../include/draft_doors.h"
#include <cuda_fp16.h>

#include "spark_pick.cuh"

namespace {
constexpr int kSpan = 2048, kThreads = 256, kEach = kSpan / 2 / kThreads;

template <bool Sharded>
__global__ void __launch_bounds__(kThreads, 2)
    accept_kernel(const __grid_constant__ dk::AcceptArgs a) {
  __shared__ Best part[dk::kPickRows > kThreads / 32 ? dk::kPickRows : kThreads / 32];
  __shared__ int turn;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int row = blockIdx.x, chunk = blockIdx.y, chunks = gridDim.y;
  Best best{-INFINITY, 0x7fffffff};
  {
    const half2* x = reinterpret_cast<const half2*>(a.logits + row * a.stride + chunk * kSpan);
    const float temperature = *a.temperature;
    const bool noisy = temperature > 0.f;
    const uint32_t seed = noisy ? row_seed(*a.key, a.positions[row] + 1) : 0u;
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const int at = i * kThreads + t, id = chunk * kSpan + 2 * at;
      if (id >= a.count) break;
      float2 v = __half22float2(__ldg(x + at));
      if (noisy) {
        v.x = __fadd_rn(v.x / temperature, keyed_noise(seed, uint32_t(a.start + id)));
        v.y = __fadd_rn(v.y / temperature, keyed_noise(seed, uint32_t(a.start + id + 1)));
      }
      best = better(best, {v.x, a.start + id});
      if (id + 1 < a.count) best = better(best, {v.y, a.start + id + 1});
    }
  }
  best = warp_best(best);
  if (!lane) part[warp] = best;
  __syncthreads();
  if (!t) {
    best = part[0];
#pragma unroll
    for (int i = 1; i < kThreads / 32; ++i) best = better(best, part[i]);
    a.scratch[row * chunks + chunk] = {__float_as_int(best.value), best.id};
    __threadfence();
    turn = atomicAdd(a.arrived, 1);
  }
  __syncthreads();
  if (turn != a.rows * chunks - 1) return;  // the whole block leaves or stays
  // The block that came last does the rest.
  if (!t) *a.arrived = 0;
  for (int r = warp; r < a.rows; r += kThreads / 32) {
    Best v{-INFINITY, 0x7fffffff};
#pragma unroll 1
    for (int c = lane; c < chunks; c += 32) {
      const int2 s = __ldcg(a.scratch + r * chunks + c);
      v = better(v, {__int_as_float(s.x), s.y});
    }
    v = warp_best(v);
    if (!lane) part[r] = v;
  }
  __syncthreads();
  if constexpr (Sharded) exchange(a.box, a.rank, part, a.rows);
  __syncthreads();
  if (!t) {
    int kept = 0;
    bool same = true;
#pragma unroll 1
    for (int r = 0; r < a.rows; ++r) {
      a.tokens[r] = same ? part[r].id : -1;
      if (r + 1 < a.rows) {
        same = same && a.drafts[r + 1] == part[r].id && part[r].id != a.dead;
        kept += same;
      }
    }
    *a.kept = kept + 1;
  }
}
}  // namespace

static honeypot::Kernels ready(accept_kernel<false>, accept_kernel<true>);

template <bool Sharded, class T>
static int32_t verify(const char* name, const T& d, void* queue) {
  dk::AcceptArgs a{};
  if constexpr (Sharded) {
    a.rank = d.rank;
    a.box[0] = static_cast<dk::PickBox*>(d.box0);
    a.box[1] = static_cast<dk::PickBox*>(d.box1);
    a.box[2] = static_cast<dk::PickBox*>(d.box2);
    a.box[3] = static_cast<dk::PickBox*>(d.box3);
  }
  a.rows = d.rows;
  a.count = a.stride = Sharded ? 32320 : 129280;
  a.start = a.rank * a.count;
  a.logits = static_cast<const half*>(d.logits);
  a.temperature = static_cast<const float*>(d.temperature);
  a.key = static_cast<const int64_t*>(d.key);
  a.positions = static_cast<const int64_t*>(d.positions);
  a.drafts = static_cast<const int*>(d.drafts);
  a.scratch = static_cast<int2*>(d.scratch);
  a.arrived = static_cast<int*>(d.arrived);
  a.tokens = static_cast<int64_t*>(d.tokens);
  a.width = d.rows;
  a.dead = d.dead;
  a.kept = static_cast<int*>(d.kept);
  return honeypot::launch(name, accept_kernel<Sharded>, dim3(a.rows, (a.count+kSpan-1)/kSpan), kThreads, a, queue);
}

int32_t draft_spark_verify(const draft_spark_verify_t* d, void* queue) {
  return verify<false>(__func__, *d, queue);
}

int32_t draft_spark_verify_four(const draft_spark_verify_four_t* d, void* queue) {
  return verify<true>(__func__, *d, queue);
}
