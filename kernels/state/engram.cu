// SPDX-License-Identifier: Apache-2.0
// The Engram of a round of up to six rows of DeepSeek: its rows as FP16, and the gate that lets the value into each stream. The gate is the
// one of PLI Labs' twelve-card build (engine 4784adc3, vllm/model_executor/layers/deepseek_v41_engram.py, _engram_gate, after vLLM's
// contributors), written in CUDA and with an order of its own for the sums.
#include "../common/deepseek.cuh"
#include "../include/state_doors.h"

namespace {
using honeypot::flash::e8;
using honeypot::flash::f8;
using honeypot::flash::H;
using honeypot::flash::Byte;
constexpr int Rows = 6, Pieces = 24, Codes = 256, Row = 264, Each = 8, Threads = 256;  // a row of the table: 256 E4M3, then 8 E8M0

// Eight pieces a block, a warp each. A thread makes eight neighbours.
__global__ void rows(state_engram_rows_t a) {
  const int piece = threadIdx.x / 32 + blockIdx.x * Each, lane = threadIdx.x % 32, row = piece / Pieces;
  const Byte* const from = static_cast<const Byte*>(a.features) + (min(row, a.rows - 1) * Pieces + piece % Pieces) * Row;
  const float scale = e8(from[Codes + lane / 4]);
  const uint2 codes = *reinterpret_cast<const uint2*>(from + lane * 8);
  uint4 out;
  unsigned* const words = &out.x;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned two = (i < 2 ? codes.x : codes.y) >> (i % 2 * 16);
    const half2 v = __floats2half2_rn(f8(Byte(two)) * scale, f8(Byte(two >> 8)) * scale);
    words[i] = reinterpret_cast<const unsigned&>(v);
  }
  static_cast<uint4*>(a.output)[(piece * Codes + lane * 8) / 8] = out;
}

// A stream of a row is a block. A thread adds five pairs of columns, the warps their 32, then the block.
constexpr int Pairs = 5, Warps = H / (2 * Pairs * 32), Width = Warps * 32;
__global__ void __launch_bounds__(Width) gate(state_engram_gate_t a) {
  __shared__ float part[Warps][3];
  __shared__ float share;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32, stream = blockIdx.x, row = blockIdx.y;
  const half2* const vectors = static_cast<const half2*>(a.vectors) + row * 5 * (H / 2);
  const float2* const weight = static_cast<const float2*>(a.weight) + stream * (H / 2);
  float2* const wide = static_cast<float2*>(a.wide) + (row * 4 + stream) * (H / 2);
  float2 h[Pairs], value[Pairs];
  float dot = 0.f, own = 0.f, theirs = 0.f;
#pragma unroll
  for (int i = 0; i < Pairs; ++i) {
    const int at = i * Width + t;
    h[i] = wide[at], value[i] = __half22float2(vectors[4 * (H / 2) + at]);
    const float2 key = __half22float2(vectors[stream * (H / 2) + at]), w = __ldg(weight + at);
    dot += h[i].x * w.x * key.x + h[i].y * w.y * key.y;
    own += h[i].x * h[i].x + h[i].y * h[i].y;
    theirs += key.x * key.x + key.y * key.y;
  }
#pragma unroll
  for (int step = 16; step; step /= 2)
    dot += __shfl_xor_sync(~0u, dot, step), own += __shfl_xor_sync(~0u, own, step), theirs += __shfl_xor_sync(~0u, theirs, step);
  if (lane < 3) part[warp][lane] = lane == 0 ? dot : lane == 1 ? own : theirs;
  __syncthreads();
  if (t == 0) {
    float s[3] = {};
#pragma unroll 4
    for (int i = 0; i < Warps; ++i) s[0] += part[i][0], s[1] += part[i][1], s[2] += part[i][2];
    const float says = s[0] * (rsqrtf(s[1] / H + 1e-20f) * rsqrtf(s[2] / H + 1e-20f)) * (1.f / 71.55417527999327f);  // the root of 5,120
    share = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(says), 1e-6f)), says)));
  }
  __syncthreads();
  const float by = share;
#pragma unroll
  for (int i = 0; i < Pairs; ++i) wide[i * Width + t] = make_float2(h[i].x + by * value[i].x, h[i].y + by * value[i].y);
}
honeypot::Kernels brought(rows, gate);
}  // namespace

int32_t state_engram_rows(const state_engram_rows_t* d, void* queue) { return honeypot::launch(__func__, rows, Rows * Pieces / Each, Threads, *d, queue); }
int32_t state_engram_gate(const state_engram_gate_t* d, void* queue) { return honeypot::launch(__func__, gate, dim3(4, d->rows), Width, *d, queue); }
