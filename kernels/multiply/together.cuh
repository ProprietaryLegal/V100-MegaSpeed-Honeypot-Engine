// SPDX-License-Identifier: Apache-2.0
#pragma once

// Each warp owns 32 columns. Narrow outputs need more blocks to share the work.
// The two stages trade places after a whole 32-wide stripe of the product.
template <int Rows, int Columns>
__global__ void panel(Projection a) {
  constexpr int across = Columns / 32, tiles = Rows * across / 32;
  static_assert((Rows == 32 || Rows == 64) && (Columns == 32 || Columns == 64));
  struct Stage {
    uint4 x[Rows][4], w[Columns][4];
  };
  __shared__ Stage stage[2];
  const int t = threadIdx.x, warp = t / 32;
  const int first = blockIdx.y * Rows, col = blockIdx.x * Columns;
  const int x = (warp % across) * 32, y = (warp / across) * tiles * 8;
  const honeypot::Seat seat(t & 31);
  uint4 left[Rows / 32], right[across];
  const auto fetch = [&](int step) {
    const int k = step * 32 + (t % 4) * 8;
#pragma unroll
    for (int i = 0; i < Rows / 32; ++i) {
      const int r = first + t / 4 + i * 32;
      left[i] = r < a.rows ? a.left(r, k) : uint4{};
    }
#pragma unroll
    for (int i = 0; i < across; ++i) {
      const int c = col + t / 4 + i * 32;
      right[i] = c < a.columns ? a.right(c, k) : uint4{};
    }
  };
  const auto put = [&](Stage& s) {
    const int k = dense::Stage::slot(t / 4, t % 4);
#pragma unroll
    for (int i = 0; i < Rows / 32; ++i) s.x[t / 4 + i * 32][k] = left[i];
#pragma unroll
    for (int i = 0; i < across; ++i) s.w[t / 4 + i * 32][k] = right[i];
  };
  fetch(0);
  put(stage[0]);
  const int steps = a.width / 32, span = steps / 16;
  honeypot::Tile total[tiles]{}, part[tiles]{};
  __syncthreads();
  int end = span;
#pragma unroll 1
  for (int step = 0; step < steps; ++step) {
    if (step + 1 < steps) fetch(step + 1);
    const Stage& s = stage[step & 1];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = x + seat.group * 8 + seat.line;
      const uint4 b = s.w[c][dense::Stage::slot(c, k)];
#pragma unroll
      for (int i = 0; i < tiles; ++i) {
        const int r = y + i * 8 + seat.line;
        const uint4 v = s.x[r][dense::Stage::slot(r, k)];
        part[i].add_row_column(make_uint2(v.x, v.y), make_uint2(b.x, b.y));
        part[i].add_row_column(make_uint2(v.z, v.w), make_uint2(b.z, b.w));
      }
    }
    if (step + 1 == end) {
#pragma unroll
      for (int i = 0; i < tiles; ++i) {
        total[i].add(part[i]);
        part[i].clear();
      }
      end += span;
    }
    if (step + 1 < steps) put(stage[(step + 1) & 1]);
    __syncthreads();
  }
  const int c = col + x + seat.column;
  if (c >= a.columns) return;
#pragma unroll
  for (int i = 0; i < tiles; ++i) {
    const int r = first + y + i * 8 + seat.row;
    const auto& v = total[i];
    if (r < a.rows) {
      a.store(r, c, v.v0, v.v1);
      a.store(r, c + 4, v.v4, v.v5);
    }
    if (r + 2 < a.rows) {
      a.store(r + 2, c, v.v2, v.v3);
      a.store(r + 2, c + 4, v.v6, v.v7);
    }
  }
}
