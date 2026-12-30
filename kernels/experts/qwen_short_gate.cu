// SPDX-License-Identifier: Apache-2.0
// PLI Labs. The dense shared gate accumulates sixteen pieces in order. For
// short prompts those pieces can run at the same time, one warp per piece.
#include "../common/door.hpp"
#include "../common/lines.cuh"
#include "../include/experts_doors.h"
#include "qwen.cuh"

namespace {
using namespace honeypot;
using Work = experts_qwen_short_gate_t;
constexpr int Pieces = 16, Depth = 2048, Columns = 128, Piece = Depth / Pieces;

__global__ __launch_bounds__(32 * Pieces) void gates(Work a) {
  const int lane = threadIdx.x % 32, part = threadIdx.x / 32, first = blockIdx.y * 8;
  const auto* input = static_cast<const half*>(a.hidden);
  if (blockIdx.x == Columns / 16) {
    const int r = first + part;
    if (part < 8 && r < a.rows) {
      const float dot = rows::dot(input + r * Depth, static_cast<const half*>(a.bypass), Depth);
      if (!lane) static_cast<float*>(a.gain)[r] = rows::sigmoid(dot);
    }
    return;
  }
  const Seat seat(lane);
  const int line = seat.group * 8 + seat.line, start = blockIdx.x * 16;
  const half* weights = static_cast<const half*>(line % 2 ? a.up : a.gate);
  const half* x = input + min(first + seat.line, a.rows - 1) * Depth + part * Piece;
  const half* w = weights + (start + line / 2) * Depth + part * Piece;
  Tile sum{};
#pragma unroll
  for (int k = 0; k < Piece; k += 8) {
    const uint4 u = lines::eight(x + k), v = lines::eight(w + k);
    sum.add_row_column(make_uint2(u.x, u.y), make_uint2(v.x, v.y));
    sum.add_row_column(make_uint2(u.z, u.w), make_uint2(v.z, v.w));
  }

  // One warp adds in exactly the same order as dense::many_tile<SharedGate, 16>.
  __shared__ uint4 room[2 * Pieces][32];
  sum.store(room[2 * part][lane], room[2 * part + 1][lane]);
  __syncthreads();
  if (part) return;
  Tile total{};
#pragma unroll
  for (int i = 0; i < Pieces; ++i) total.add(Tile::load(room[2 * i][lane], room[2 * i + 1][lane]));
  const auto put = [&](int r, float g, float u, float next_g, float next_u) {
    if (r >= a.rows) return;
    half* to = static_cast<half*>(a.middle) + r * Columns + start + seat.column / 2;
    to[0] = __float2half_rn(rows::silu(g) * u);
    to[2] = __float2half_rn(rows::silu(next_g) * next_u);
  };
  put(first + seat.row, total.v0, total.v1, total.v4, total.v5);
  put(first + seat.row + 2, total.v2, total.v3, total.v6, total.v7);
}

Kernels programs(gates);
}  // namespace

int32_t experts_qwen_short_gate(const experts_qwen_short_gate_t* d, void* queue) {
  return launch("experts_qwen_short_gate", gates, dim3(Columns / 16 + 1, (d->rows + 7) / 8), Pieces * 32, *d, queue);
}
