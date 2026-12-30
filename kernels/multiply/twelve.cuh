// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../common/twelve.cuh"
#include "eight.cuh"

namespace honeypot::twelve {

// Four strips by one unit. Rotate the 8-column groups so all 32 lanes
// can put one pair into distinct banks. Read back four columns at once.
struct Expansion {
  const uint4* codes;
  uint16_t* output;
  int span, parts, columns, first, gap;
  bool eight;
};

struct alignas(16) Tile { uint32_t pair[64][32]; };

__host__ __device__ __forceinline__ void read(Expansion d, Tile& tile, int base, int unit, int t) {
  const int lane = t % 32, warp = t / 32;
  const int strip = base + 8 * warp;
  if (strip >= d.columns) return;
  const int from = strip + d.first + (strip >= d.columns / 2 ? d.gap : 0);
  const int group = (lane >> 2) & 3, line = (lane & 3) + 4 * (lane >> 4);
  const int col = ((warp + group) & 3) * 8 + line;
  const auto put = [&](int j, uint4 v) {
    const int row = group * 16 + j;
    tile.pair[row][col] = v.x;
    tile.pair[row + 1][col] = v.y;
    tile.pair[row + 2][col] = v.z;
    tile.pair[row + 3][col] = v.w;
  };
  if (d.eight) {
    const int units = d.span / Inputs;
    const int k = (unit / units * 4 + group) * d.span + unit % units * Inputs;
    const auto w = strips::w8::read(d.codes, from / 8, d.span * d.parts, unit, lane, k);
    put(0, w.a);
    put(4, w.b);
    put(8, w.c);
    put(12, w.d);
    return;
  }
  const uint4* p = d.codes + (from / 8 * (d.span * d.parts / 128) + unit) * Words + lane;
  const uint4 a = p[0], b = p[32], c = p[64];
  put(0, open(a.x, a.y, a.z));
  put(4, open(a.w, b.x, b.y));
  put(8, open(b.z, b.w, c.x));
  put(12, open(c.y, c.z, c.w));
}

__host__ __device__ __forceinline__ void write(Expansion d, const Tile& tile, int base, int unit, int t) {
  const int col = t % 8 * 4, group = t / 32;
  if (base + col >= d.columns) return;
  const int units = d.span / Inputs;
  const int k = (unit / units * 4 + group) * d.span + unit % units * Inputs;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
  for (int j = 0; j < 16; j += 4) {
    const int pair = j + (t % 32) / 8;
    const auto* p = tile.pair[group * 16 + pair] + ((col + group * 8) & 31);
    auto* dst = d.output + (k + 2 * pair) * d.columns + base + col;
#ifdef __CUDA_ARCH__
    const uint4 bits = *reinterpret_cast<const uint4*>(p);
    *reinterpret_cast<uint2*>(dst) = make_uint2(__byte_perm(bits.x, bits.y, 0x5410), __byte_perm(bits.z, bits.w, 0x5410));
    *reinterpret_cast<uint2*>(dst + d.columns) = make_uint2(__byte_perm(bits.x, bits.y, 0x7632), __byte_perm(bits.z, bits.w, 0x7632));
#else
    for (int i = 0; i < 4; ++i) {
      dst[i] = uint16_t(p[i]);
      dst[d.columns + i] = uint16_t(p[i] >> 16);
    }
#endif
  }
}

struct Position { int owner, at; };

// Same order as links/own.cu. Each line holds two eights of each of two rows.
__host__ __device__ __forceinline__ Position destination(int cards, int row, int col) {
  const int packed = row / (128 * cards) * 128 + row % 128;
  return {row / 128 % cards, (packed & ~1) * 832 + (col & ~1) * 2 + (packed & 1) * 2 + (col & 1)};
}
}  // namespace honeypot::twelve
