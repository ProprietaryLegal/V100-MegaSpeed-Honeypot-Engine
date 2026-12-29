// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41lean6/lean6.cu. Changed for Honeypot.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// wq_b, wo_a, wo_b and the Engram's projection for six rows, one program for the four launches. (The shared expert's gate and up are in
// experts/six.cu.)
// The planes, products, sums and their order are those of slim.cu's slim5.
//
// Why: such a launch waits for its own work, not for the memory, and most of the work is to unpack the 5-bit codes. Here 32 weights take 118
// instructions, of which 32 multiply: a code becomes a number in one fused multiply-add behind two logic steps (five.cuh), two steps of a group
// are one turn of the loop, a row's inputs lie at fixed places, and the warps' groups turn from block to block, because ten groups on four
// warps are 3, 3, 2, 2 and the blocks of one unit would all give the same quarter of it the longer share.
#include "../common/door.hpp"
#include "../common/five.cuh"
#include "../include/attention_doors.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, Pitch = 17, Half = Rows * Pitch;  // one group's inputs, 16 places of 16 bytes a row; a warp holds two groups
constexpr int WarpBytes = 4096;

struct Plane {  // Q5_K, tiles of 32 columns: codes, high bits, then step and offset, 16 bytes a lane; a group is four steps of 32 weights
  const uint4 *codes, *high, *scale;
  half* out;
  long long out_ld, x_off;
  int tile0;
};
struct Launch {
  Plane s[2];
  const half* x;
  int ldx, groups;
  int chains;  // 4 or 8 warps that share a split: chain c adds groups c, c + chains, ... in order
  int splits;  // halves of the width with a sum of their own, added last
  int span;    // groups of a split
};
struct Group {
  uint4 code[4], scale, high;
};

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i ? v.y : v.x; }

__global__ void lean6(Launch p) {
  extern __shared__ uint4 data[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const Plane& plane = p.s[blockIdx.x >= p.s[1].tile0];
  const int tile = blockIdx.x - plane.tile0, row = min((lane & 3) + (lane >> 4) * 4, Rows - 1);
  const half* x = p.x + plane.x_off;
  const int turn = blockIdx.x + blockIdx.x / 80;  // the blocks of a unit come 80 apart, or one after the other
  const int part = warp & -p.chains, chain = (warp + turn) & (p.chains - 1), from_k = part ? p.span : 0;
  const int first = from_k + chain, end = from_k + p.span;
  uint4* inputs = data + 2 * Half * warp;
  Group now, next;
  uint4 rows[Rows / 2];
  float sum[8] = {};
  int held = 0;
#pragma unroll 1
  for (int g = first - p.chains;;) {
    const int ahead = g + p.chains;
    if (ahead < end) {  // one group on its way while one is multiplied
      const size_t at = static_cast<size_t>(tile) * p.groups + ahead;
      next.scale = __ldcs(plane.scale + at * 32 + lane);
      next.high = __ldcs(plane.high + at * 32 + lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) next.code[i] = __ldcs(plane.codes + (at * 4 + i) * 32 + lane);
#pragma unroll
      for (int i = 0; i < Rows / 2; ++i) rows[i] = __ldg(reinterpret_cast<const uint4*>(x + ((lane >> 4) + 2 * i) * p.ldx + ahead * 128) + (lane & 15));
    }
    if (g >= first) {
#pragma unroll 1
      for (int step = 0; step < 4; step += 2) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint4 in[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) in[j] = inputs[held + row * Pitch + (step + u) * 4 + j];
          uint32_t w[16];
          honeypot::five::unpack(now.code[u], word(now.high, u), word(now.scale, u), w);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            row_col(sum, in[j].x, in[j].y, w[4 * j], w[4 * j + 1]);
            row_col(sum, in[j].z, in[j].w, w[4 * j + 2], w[4 * j + 3]);
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) now.code[u] = now.code[u + 2];
        now.scale.x = now.scale.z, now.scale.y = now.scale.w, now.high.x = now.high.z, now.high.y = now.high.w;
      }
    }
    if (ahead >= end) break;
    g = ahead;
    now = next;
    held = Half - held;
#pragma unroll
    for (int i = 0; i < Rows / 2; ++i) inputs[held + ((lane >> 4) + 2 * i) * Pitch + (lane & 15)] = rows[i];
    __syncwarp();
  }
  __syncthreads();
  float2* sums = reinterpret_cast<float2*>(data);
#pragma unroll
  for (int j = 0; j < 4; ++j) sums[((part + chain) * 4 + j) * 32 + lane] = make_float2(sum[2 * j], sum[2 * j + 1]);
  __syncthreads();
  const int m = (lane & 1) + (lane >> 4) * 4 + 2 * (warp & 1), column = 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (warp >> 1);
  if (warp < 4 && m < Rows) {
    float2 total{};
    const float2* from = sums + threadIdx.x;
#pragma unroll 1
    for (int s = 0; s < p.splits; ++s) {
      float2 one{};
#pragma unroll 1
      for (int c = 0; c < p.chains; ++c, from += 128) one.x += from->x, one.y += from->y;
      total.x = s ? total.x + one.x : one.x;
      total.y = s ? total.y + one.y : one.y;
    }
    *reinterpret_cast<half2*>(plane.out + plane.out_ld * m + tile * 32 + column) = __floats2half2_rn(total.x, total.y);
  }
}

// A matrix as its door names it, or two that share a launch. `inputs`: the pitch of the rows of x; `width`: how many of them a plane takes.
struct Shape {
  int inputs, width, chains, splits, outputs;  // outputs: the pitch of the result's rows
};
template <class Door>
int32_t dense(const char* door, const Door* d, const Shape& s, const Plane& first, int blocks, void* queue, const Plane& second = {nullptr, nullptr, nullptr, nullptr, 0, 0, 1 << 30}) {
  const int warps = s.chains * s.splits, groups = s.width / 128;
  const Launch p{{first, second}, static_cast<const half*>(d->hidden), s.inputs, groups, s.chains, s.splits, groups / s.splits};
  lean6<<<blocks, 32 * warps, warps * WarpBytes, static_cast<cudaStream_t>(queue)>>>(p);
  return honeypot::answer(door, cudaGetLastError());
}
template <class Door>
Plane plane0(const Door* d, const Shape& s) {
  return {static_cast<const uint4*>(d->codes0), static_cast<const uint4*>(d->high0), static_cast<const uint4*>(d->scale0), static_cast<half*>(d->output), s.outputs, 0, 0};
}
template <class Door>
Plane plane1(const Door* d, const Shape& s, int column, int from, int tile) {
  return {static_cast<const uint4*>(d->codes1), static_cast<const uint4*>(d->high1), static_cast<const uint4*>(d->scale1), static_cast<half*>(d->output) + column, s.outputs, from, tile};
}
}  // namespace

static honeypot::Kernels ready(16 * WarpBytes, lean6);

int32_t attention_latent_query(const attention_latent_query_t* d, void* queue) {
  const Shape s{1280, 1280, 4, 1, 8192};
  return dense(__func__, d, s, plane0(d, s), 256, queue);
}
int32_t attention_latent_groups(const attention_latent_groups_t* d, void* queue) {  // each plane has its half of the inputs
  const Shape s{8192, 4096, 8, 2, 2048};
  return dense(__func__, d, s, plane0(d, s), 64, queue, plane1(d, s, 1024, 4096, 32));
}
int32_t attention_latent_back(const attention_latent_back_t* d, void* queue) {
  const Shape s{2048, 2048, 4, 1, 5120};
  return dense(__func__, d, s, plane0(d, s), 160, queue);
}
int32_t attention_latent_engram(const attention_latent_engram_t* d, void* queue) {
  const Shape s{6144, 6144, 4, 1, 6400};
  return dense(__func__, d, s, plane0(d, s), 200, queue);
}
