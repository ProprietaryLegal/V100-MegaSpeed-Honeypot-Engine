// SPDX-License-Identifier: Apache-2.0
#include "../include/multiply_doors.h"
#include "half_tiles.cuh"

namespace {
namespace dense = honeypot::dense;

// For a 3,072-wide product each of the 16 sums spans six stripes.
// Keep the split points and the final rounding of half_rows.
struct Projection : multiply_nano_panel_t {
  __device__ uint4 left(int r, int k) const {
    return dense::eight(static_cast<const half*>(input) + r * 3072 + k);
  }
  __device__ uint4 right(int c, int k) const {
    return dense::eight(static_cast<const half*>(matrix) + size_t(c) * 3072 + k);
  }
  __device__ void store(int r, int c, float x, float y) const {
    auto* p = static_cast<half*>(output) + r * columns + c;
    *reinterpret_cast<half2*>(p) = __floats2half2_rn(x, y);
  }
};

#include "together.cuh"

// For 9..16 rows a 32-row tile computes too many unused sums. Keep the
// original sixteen partials of each dot, with both halves of the batch
// reading the same weight pair before going on to the next.
__global__ void paired(Projection a) {
  const int t = threadIdx.x;
  const honeypot::Seat seat(t & 31);
  const int piece = (t >> 5) * 4 + seat.group;
  const int column = blockIdx.x * 8;
  const int other = seat.line + 8;
  honeypot::Tile parts[2];
  parts[0].clear();
  parts[1].clear();
#pragma unroll 4
  for (int k = 0; k < 192; k += 8) {
    const int offset = piece * 192 + k;
    const uint4 w = a.right(column + seat.line, offset);
    const uint4 x = a.left(seat.line, offset);
    const uint4 y = a.left(other < a.rows ? other : seat.line, offset);
    parts[0].add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
    parts[1].add_row_column(make_uint2(y.x, y.y), make_uint2(w.x, w.y));
    parts[0].add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
    parts[1].add_row_column(make_uint2(y.z, y.w), make_uint2(w.z, w.w));
  }
  __shared__ float2 partial[16][16][4];
  const int pair = (seat.column & 7) / 2;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = seat.row + i * 8;
    const auto& p = parts[i];
    partial[piece][r][pair] = make_float2(p.v0, p.v1);
    partial[piece][r + 2][pair] = make_float2(p.v2, p.v3);
    partial[piece][r][pair + 2] = make_float2(p.v4, p.v5);
    partial[piece][r + 2][pair + 2] = make_float2(p.v6, p.v7);
  }
  __syncthreads();
  if (t / 4 < a.rows) {
    float2 sum{};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const auto v = partial[i][t / 4][t % 4];
      sum.x += v.x;
      sum.y += v.y;
    }
    a.store(t / 4, column + 2 * (t % 4), sum.x, sum.y);
  }
}

honeypot::Kernels brought(paired, panel<32, 32>, panel<64, 32>);
}  // namespace

int32_t multiply_nano_panel(const multiply_nano_panel_t* d, void* queue) {
  if (d->width != 3072 || d->columns % 8)
    return honeypot::refuse("multiply_nano_panel", "expected width 3072 and whole groups of eight columns");
  if (d->rows < 9 || d->rows > 64)
    return honeypot::refuse("multiply_nano_panel", "expected 9 to 64 rows");
  if (d->rows <= 16)
    return honeypot::launch("multiply_nano_panel", paired, d->columns / 8, 128, Projection{*d}, queue);
  auto kernel = d->rows <= 32 ? panel<32, 32> : panel<64, 32>;
  return honeypot::launch("multiply_nano_panel", kernel, (d->columns + 31) / 32, 128, Projection{*d}, queue);
}
