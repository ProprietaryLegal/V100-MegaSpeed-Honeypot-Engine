// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "panels.cuh"

namespace honeypot {
namespace {

// A group of sixteen K values from four panels. Each lane unpacks one column.
// Read the tile across columns to write four adjacent halves per store.
struct Expand {
  Matrix a;
  int columns, start, gap;  // gap before the matching half of a gate/up slab
  half* output;
};

__global__ void expand_nn(Expand d) {
  __shared__ uint32_t pair[8][128];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int base = blockIdx.x * 128, col = base + warp * 32;
  const int k = blockIdx.y;
  if (col < d.columns) {
    const int from = col + d.start + (col >= d.columns / 2 ? d.gap : 0);
    const int at = from * (d.a.width / 16) + k * 32 + lane;
    const uint2 codes = __ldcs(d.a.codes + at);
    const half2 scale = scale_pair(__ldcs(d.a.scales + at));
    const uint4 first = eight_of_panel(codes.x, scale), last = eight_of_panel(codes.y, scale);
    const Seat seat(lane);
    const int c = warp * 32 + seat.group * 8 + seat.line;
    const uint32_t words[] = {first.x, first.y, first.z, first.w, last.x, last.y, last.z, last.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) pair[i][c] = words[i];
  }
  __syncthreads();
  const int out = base + 4 * lane;
  if (out >= d.columns) return;
#pragma unroll
  for (int j = warp; j < 8; j += 4) {
    const uint4 bits = reinterpret_cast<const uint4*>(pair[j])[lane];
    half* into = d.output + (16 * k + 2 * j) * d.columns + out;
    *reinterpret_cast<uint2*>(into) = make_uint2(__byte_perm(bits.x, bits.y, 0x5410), __byte_perm(bits.z, bits.w, 0x5410));
    *reinterpret_cast<uint2*>(into + d.columns) = make_uint2(__byte_perm(bits.x, bits.y, 0x7632), __byte_perm(bits.z, bits.w, 0x7632));
  }
}

}  // namespace
}  // namespace honeypot
