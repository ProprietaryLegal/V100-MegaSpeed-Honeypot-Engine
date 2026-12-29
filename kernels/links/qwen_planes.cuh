// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qwen_mail.cuh"
#include "../common/tensor.cuh"
#include "../common/warp.cuh"
#include "../state/qwen_project.cuh"

namespace honeypot::qwen::planes {
// One plane stores sixteen bytes per lane. Consecutive pairs are
// separated by four bytes. Within a half at 8 each bit is 1/128,
// exactly the factor the plane's half scale takes out.
template <int Pair>
__device__ __forceinline__ unsigned decode(uint32_t even, uint32_t odd) {
  const unsigned pair = __byte_perm(even, odd, 0x0400 + 0x101 * Pair);
  const half2 offset = as_halves(0x48004800u | (pair & 0xff00ffu));
  return as_bits(__hsub2(offset, __float2half2_rn(9.f)));
}

__device__ __forceinline__ void eight(Tile& tile, uint4 input, uint32_t even, uint32_t odd) {
  tile.add_row_column(make_uint2(input.x, input.y), make_uint2(decode<0>(even, odd), decode<1>(even, odd)));
  tile.add_row_column(make_uint2(input.z, input.w), make_uint2(decode<2>(even, odd), decode<3>(even, odd)));
}

// The plane stores all Q, K, V, gates, then the complete shared index.
// The indexed state wants the gate beside each query.
__device__ __forceinline__ int packed(int c) {
  if (c >= 9216) return c;
  if (c >= 8192) return c - 4096;
  return c / 512 * 256 + c % 256 + (c % 512 < 256 ? 0 : 5120);
}

struct Sums {
  float value[16][8 * 32], scale[16][32];
};

// One warp per group of 128 inputs. The reduction order of the input
// and output products differs. Each group of the output is rounded
// before summing so one rank with all the other inputs zeroed agrees.
template <int Cards, bool Output, class Store>
__device__ __forceinline__ void panel(Sums& sums, int rank, int rows, const half* x,
                                     const void* matrix, int columns, int src, Store store) {
  constexpr int width = Output ? 4096 : 2048, groups = (Output ? width / Cards : width) / 128;
  const int t = threadIdx.x, lane = t % 32;
  const Seat seat(lane);
  const int row = seat.line < rows ? seat.line : 0;
  const int shift = Output ? rank * groups : 0;
  const auto* scale = reinterpret_cast<const half*>(static_cast<const uint8_t*>(matrix) + columns * width);
#pragma unroll 1
  for (int g = t / 32; g < groups; g += 8) {
    const auto* w = static_cast<const uint4*>(matrix) + (src / 32 * (width / 16) + (shift + g) * 8) * 32 + lane;
    const auto* input = reinterpret_cast<const uint4*>(x) + (row * groups + g) * 16;
    const int c = seat.group * 8 + seat.line;
    sums.scale[g][c] = float(scale[(shift + g) * columns + src + c]);
    Tile tile{};
#pragma unroll 4
    for (int k = 0; k < 8; ++k) {
      const uint4 codes = __ldcs(w + 32 * k);
      eight(tile, input[2 * k], codes.x, codes.y);
      eight(tile, input[2 * k + 1], codes.z, codes.w);
    }
    auto* out = sums.value[g] + seat.row * 32 + seat.column;
    out[0] = tile.v0;
    out[1] = tile.v1;
    out[4] = tile.v4;
    out[5] = tile.v5;
    out[64] = tile.v2;
    out[65] = tile.v3;
    out[68] = tile.v6;
    out[69] = tile.v7;
  }
  __syncthreads();
  const int r = t / 32;
  if (r < rows) {
    float result = 0.f;
#pragma unroll
    for (int g = 0; g < groups; ++g) {
      const float v = sums.value[g][32 * r + lane], factor = sums.scale[g][lane];
      if constexpr (Output) result += __fmul_rn(v, factor);
      else result = fmaf(v, factor, result);
    }
    store(r, lane, result);
  }
}

// B and A remain unquantized, with the same consecutive eights and
// lane reduction as the whole plane. Each warp takes one column.
template <int Cards>
__device__ __forceinline__ void gates(int rank, int rows, const half* input, const half* ba, half* output, int group) {
  const int local = group * 8 + threadIdx.x / 32;
  const int col = delta_column<Cards>(rank, 12288 / Cards + local) - 12288;
  const int lane = threadIdx.x % 32;
  for (int r = 0; r < rows; ++r) {
    float acc = 0;
#pragma unroll 2
    for (int first = lane * 8; first < 2048; first += 256) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc = fmaf(float(input[r * 2048 + first + j]), float(ba[col * 2048 + first + j]), acc);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(~0u, acc, d);
    if (!lane) output[r * (12352 / Cards) + 12288 / Cards + local] = __float2half_rn(acc);
  }
}

template <int Cards, bool Indexed>
__device__ __forceinline__ void project(Sums& room, int block, int rank, int rows, const half* input,
                                       const void* matrix, const half* ba, half* output) {
  constexpr int width = Indexed ? 8192 / Cards + 1152 : 12352 / Cards;
  if constexpr (!Indexed) {
    if (block >= 384 / Cards) return gates<Cards>(rank, rows, input, ba, output, block - 384 / Cards);
  }
  const int first = block * 32;
  const int src = Indexed ? packed(index_column<Cards>(rank, first)) : delta_column<Cards>(rank, first);
  panel<Cards, false>(room, rank, rows, input, matrix, Indexed ? 9856 : 12288, src,
                      [&](int r, int c, float v) { output[r * width + first + c] = __float2half_rn(v); });
}

// The sender never shortens its partial sums to half precision. Pair
// lanes to fill the same stamped mailbox as the FP16 output product.
template <int Cards, class Door>
__device__ __forceinline__ void send(Sums& room, int block, int start, const Door& a, const Mail& mail) {
  const int n = min(a.rows - start, 8);
  const auto* x = static_cast<const half*>(a.input) + start * (4096 / Cards);
  panel<Cards, true>(room, a.rank, n, x, a.matrix, 2048, 32 * block, [&](int r, int c, float v) {
    const float other = __shfl_xor_sync(~0u, v, 1);
    if (!(c & 1)) post_pair<Cards>(mail, (start + r) * 2048 + block * 32 + c, v, other);
  });
}
template <int Cards, bool Indexed, class D>
__device__ __forceinline__ void take_input(Sums& room, int block, int start, const D& d) {
  constexpr int stride = Indexed ? 8192 / Cards + 1152 : 12352 / Cards;
  const half* ba = nullptr;
  if constexpr (!Indexed) ba = static_cast<const half*>(d.ba);
  project<Cards, Indexed>(room, block, d.rank, min(d.rows - start, 8), static_cast<const half*>(d.hidden) + 2048 * start,
                          d.matrix, ba, static_cast<half*>(d.projected) + stride * start);
}
template <int Cards, bool Indexed>
constexpr int panels = Indexed ? 256 / Cards + 36 : 392 / Cards;
}  // namespace honeypot::qwen::planes
