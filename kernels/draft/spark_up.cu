// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41dk23_ops/experts.cu, adapted there from the grouped SM70 MoE and QPN code in vLLM, derived from
// dnv2003/v100-skinny (MIT). Changed for Honeypot: the scales as they are published, so nothing is left to multiply them with.
// Gate and up of the routed experts of a round's five guesses, fifteen routes in all. A block makes 32 outputs of one expert for the routes that chose it. Those
// are five at most, for a guess asks three different ones. Each of eight warps takes 640 of the 5,120 inputs; their sums are added in the order of the warps.
#include "spark_shared.cuh"

namespace {
constexpr int Top = 3, Routes = Rows * Top, Warps = 8, Threads = Warps * 32;
constexpr int Tiles = 2 * Inner / 32, Groups = Hidden / 16, Each = Groups / Warps;  // of 32 outputs; of 16 inputs, two under a scale

struct Up {
  const half* x;                // [5, 5120]
  const uint2* code;            // [experts][36 tiles][320 groups][32 lanes]
  const uint8_t* scale;         // [experts][36][160][32]
  const int *perm, *ids, *off;  // [15], [15], [16]: routes by expert, the experts, where each begins
  half* out;                    // [15, 1152]
};

__global__ void __launch_bounds__(Threads, 2) up_kernel(const __grid_constant__ Up a) {
  __shared__ float2 part[Warps][8][16];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, tile = blockIdx.x % Tiles, group = blockIdx.x / Tiles;
  const int first = a.off[group], rows = a.off[group + 1] - first;
  if (rows <= 0) return;
  const size_t at = size_t(a.ids[group]) * Tiles + tile;
  const uint2* const code = a.code + (at * Groups + warp * Each) * 32 + lane;
  const uint8_t* const scale = a.scale + (at * (Groups / 2) + warp * (Each / 2)) * 32 + lane;
  const int own = min((lane & 3) + (lane >> 4) * 4, rows - 1);
  const uint4* const x = reinterpret_cast<const uint4*>(a.x + a.perm[first + own] / Top * Hidden) + warp * Each * 2;
  float c[8] = {};
#pragma unroll
  for (int j = 0; j < Each / 2; ++j) {  // read once a round, so they leave the second cache first
    const uint32_t by = power(__ldcs(scale + j * 32));
    uint2 q[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) q[i] = __ldcs(code + (j * 2 + i) * 32);
#pragma unroll
    for (int i = 0; i < 2; ++i) sixteen(c, x[j * 4 + i * 2], x[j * 4 + i * 2 + 1], q[i], by);
  }
#pragma unroll
  for (int i = 0; i < 8; i += 2) part[warp][row_of(lane, i)][pair_of(lane, i) ^ (row_of(lane, i) & 1) * 2] = make_float2(c[i], c[i + 1]);
  __syncthreads();
  const int row = t / 16, pair = t % 16;
  if (row >= rows) return;
  float2 v = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < Warps; ++k) {
    const float2 p = part[k][row][pair ^ (row & 1) * 2];
    v.x = __fadd_rn(v.x, p.x), v.y = __fadd_rn(v.y, p.y);
  }
  reinterpret_cast<uint32_t*>(a.out)[a.perm[first + row] * Inner + tile * 16 + pair] = rounded(v);
}
honeypot::Kernels brought(up_kernel);
}  // namespace

int32_t draft_spark_up(const draft_spark_up_t* d, void* queue) {
  const Up a{static_cast<const half*>(d->input), static_cast<const uint2*>(d->codes), static_cast<const uint8_t*>(d->scales), static_cast<const int*>(d->perm),
             static_cast<const int*>(d->ids), static_cast<const int*>(d->off), static_cast<half*>(d->output)};
  return honeypot::launch(__func__, up_kernel, Tiles * Routes, Threads, a, queue);
}
