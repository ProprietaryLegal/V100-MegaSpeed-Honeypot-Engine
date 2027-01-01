// SPDX-License-Identifier: Apache-2.0
// 128 rows by 128 columns on the tensor cores (8 warps, K=32 double-buffered),
// reading E4M3FN features directly (exact halves) and accumulating each K=32
// tensor sum in FP64 before scaling once. Column-major grid keeps each 512 KiB
// weight tile in L2 across all row tiles.
#pragma once

__device__ __forceinline__ uint32_t e4m3_pair(uint32_t lo16) {
  const uint32_t b0 = lo16 & 0xffu, b1 = (lo16 >> 8) & 0xffu;
  const uint32_t s0 = ((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7);
  const uint32_t s1 = ((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7);
  return ::honeypot::as_bits(__hmul2(::honeypot::as_halves(s0 | (s1 << 16)), ::honeypot::as_halves(0x5c005c00u)));
}

__device__ __forceinline__ uint4 e4m3_eight(uint2 raw) {
  return make_uint4(e4m3_pair(raw.x), e4m3_pair(raw.x >> 16), e4m3_pair(raw.y), e4m3_pair(raw.y >> 16));
}

__global__ __launch_bounds__(256, 1) void read_lexical(state_lexical_t a) {
  using namespace honeypot;
  using namespace honeypot::lines;
  constexpr int Width = 2048, Wide = 8192, Turn = 2 * 128 * 4;
  __shared__ uint4 room[2][Turn];
  const int t = threadIdx.x, line = t / 4, y = t / 64 * 32, x = t / 32 % 2 * 64;
  const int first = 128 * blockIdx.x, start = 128 * blockIdx.y;
  const Seat seat(t % 32);
  const uint2* feat[2];
  const uint4* wsrc[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = min(first + line + 64 * i, a.rows - 1);
    feat[i] = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(a.features) + r * Width) + t % 4;
    const int c = start + column_of(line + 64 * i);
    const half* w = c < Wide ? h(a.key) + c * Width : h(a.value) + (c - Wide) * Width;
    wsrc[i] = reinterpret_cast<const uint4*>(w) + t % 4;
  }
  const int to = spot(line, t % 4), left = spot(y + seat.line, 0), right = 512 + spot(x + seat.group * 8 + seat.line, 0);
  uint4 next[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    room[0][to + 256 * i] = e4m3_eight(feat[i][0]);
    room[0][to + 256 * (2 + i)] = __ldg(wsrc[i]);
    next[i] = __ldg(wsrc[i] + 4);
  }
  double total[4][2][8]{};
  __syncthreads();
#pragma unroll 1
  for (int s = 0; s < Width / 32; ++s) {
    Tile part[4][2]{};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (s + 1 < Width / 32)
        room[(s + 1) & 1][to + 256 * k] = k < 2 ? e4m3_eight(feat[k][4 * (s + 1)]) : next[k - 2];
      if (k >= 2 && s + 2 < Width / 32) next[k - 2] = __ldg(wsrc[k - 2] + 4 * (s + 2));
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
  const double scale = double(a.scale);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const int r = first + y + i * 8 + seat.row + 2 * row;
      if (r >= a.rows) continue;
      const int c = start + x + column_of(seat);
      Eight out;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        out[j] = float(total[i][j / 4][(j & 1) + 2 * row + (j & 2) * 2] * scale);
      float* dst = f(a.scratch) + r * stride + 2048 + c;
      if (!(reinterpret_cast<uintptr_t>(dst) & 15)) {
        put(dst, out);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = out[j];
      }
    }
  }
}
