// SPDX-License-Identifier: Apache-2.0
// Eight warps, 128 rows by 128 columns. A thread keeps two sets of eight
// tiles: a short tensor sum, and the sum of those pieces in FP64.
// One tensor sum over all 2,048 terms would truncate at every step.
#pragma once

__global__ __launch_bounds__(256, 1) void project(Projection a) {
  using namespace lines;
  constexpr int Turn = 2 * 128 * 4;
  __shared__ uint4 room[2][Turn];
  const int t = threadIdx.x, line = t / 4, y = t / 64 * 32, x = t / 32 % 2 * 64;
  const int first = 128 * blockIdx.y, start = 128 * blockIdx.x;
  const Seat seat(t % 32);
  const uint4* source[4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = min(first + line + 64 * i, a.owned - 1);
    source[i] = reinterpret_cast<const uint4*>(h(a.gated) + r * Width) + t % 4;
    const int c = start + column_of(line + 64 * i);
    const half* w = c < Wide ? h(a.key) + c * Width : h(a.value) + (c - Wide) * Width;
    source[2 + i] = reinterpret_cast<const uint4*>(w) + t % 4;
  }
  const int to = spot(line, t % 4), left = spot(y + seat.line, 0), right = 512 + spot(x + seat.group * 8 + seat.line, 0);
  // Keep the weights a step ahead. The feature rows serve 80 blocks each.
  uint4 next[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    room[0][to + 256 * i] = source[i][0];
    if (i >= 2) next[i - 2] = source[i][4];
  }
  double total[4][2][8]{};
  __syncthreads();
#pragma unroll 1
  for (int s = 0; s < Width / 32; ++s) {
    Tile part[4][2]{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (s + 1 < Width / 32) room[(s + 1) & 1][to + 256 * k] = k < 2 ? source[k][4 * (s + 1)] : next[k - 2];
      if (k >= 2 && s + 2 < Width / 32) next[k - 2] = source[k][4 * (s + 2)];
      const uint4* in = room[s & 1];
      const uint4 b[2] = {in[right ^ k], in[(right ^ k) + 128]};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 p = in[(left ^ k ^ (i & 1) * 2) + i * 32];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          part[i][j].add_row_column(make_uint2(p.x, p.y), make_uint2(b[j].x, b[j].y));
          part[i][j].add_row_column(make_uint2(p.z, p.w), make_uint2(b[j].z, b[j].w));
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const Tile& p = part[i][j];
        const float terms[] = {p.v0, p.v1, p.v2, p.v3, p.v4, p.v5, p.v6, p.v7};
#pragma unroll
        for (int n = 0; n < 8; ++n) total[i][j][n] += terms[n];
      }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const int r = first + y + i * 8 + seat.row + 2 * row;
      if (r >= a.owned) continue;
      const int c = start + x + column_of(seat);
      double v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        v[j] = total[i][j / 4][(j & 1) + 2 * row + (j & 2) * 2] * a.scale;
      // The value feeds all four streams and rounds just once into the saved history.
      if (c < Wide) {
        Eight key;
#pragma unroll
        for (int j = 0; j < 8; ++j) key[j] = float(v[j]);
        put(projected(a, r) + c, key);
      } else {
        auto* value = reinterpret_cast<double2*>(projected(a, r) + Wide) + (c - Wide) / 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) value[j] = make_double2(v[j * 2], v[j * 2 + 1]);
      }
    }
  }
}
