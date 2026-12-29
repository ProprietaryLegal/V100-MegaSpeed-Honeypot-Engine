// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../common/tensor.cuh"
#include "../state/rows.cuh"

namespace honeypot::mix {

// Four warps work on the same eight channels, one per residual stream.
// The warp reduces four consecutive pieces, exactly as in dense::few.
// Only the masks cross warps. They never need to leave shared memory.
struct Masks {
  float2 sums[4][4][8][4];
  float2 mask[4][8][4];
};

template <class Product>
__device__ __forceinline__ void up(const Product& a, int panel, int stream, int lane, Masks& w) {
  const Seat seat(lane);
  const int row = seat.line < a.rows ? seat.line : 0;
  const int column = panel * 8 + seat.line;
  Tile s{};
#pragma unroll
  for (int j = 0; j < 64; j += 8) {
    const int k = 64 * seat.group + j;
    const uint4 x = a.left(row, k), y = a.right(stream * 2048 + column, k);
    s.add_row_column(make_uint2(x.x, x.y), make_uint2(y.x, y.y));
    s.add_row_column(make_uint2(x.z, x.w), make_uint2(y.z, y.w));
  }
  const int c = (seat.column & 7) / 2;
  auto& tile = w.sums[stream][seat.group];
  tile[seat.row][c] = make_float2(s.v0, s.v1);
  tile[seat.row + 2][c] = make_float2(s.v2, s.v3);
  tile[seat.row][c + 2] = make_float2(s.v4, s.v5);
  tile[seat.row + 2][c + 2] = make_float2(s.v6, s.v7);
  __syncwarp();
  const int r = lane / 4, pair = lane % 4;
  if (r < a.rows) {
    float2 total{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 v = w.sums[stream][i][r][pair];
      total.x += v.x;
      total.y += v.y;
    }
    w.mask[stream][r][pair] = make_float2(rows::sigmoid(total.x), rows::sigmoid(total.y));
  }
  __syncthreads();
  if (!stream && r < a.rows) {
    const int i = panel * 8 + 2 * pair;
    float2 value{};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const float2 gain = w.mask[t][r][pair];
      value.x += a.normalized(r, t, i) * gain.x;
      value.y += a.normalized(r, t, i + 1) * gain.y;
    }
    a.write(r, i, value.x);
    a.write(r, i + 1, value.y);
  }
}

}  // namespace honeypot::mix
