// SPDX-License-Identifier: Apache-2.0
// Words by their codes, and words in full: for the head (nano_sift.cu, qwen_sift.cu), and for the drafter's guesses (guess.cu, round/nano_draft.cuh).
#pragma once
#include <climits>
#include "../common/tensor.cuh"
#include "../common/warp.cuh"
#include "../state/rows.cuh"

namespace honeypot::head {

constexpr int Full = 3072, Columns = 65536, Strips = Columns / 8;  // a card's words; a strip: eight of them
constexpr unsigned Nobody = UINT_MAX;
constexpr float Least = -3.402823466e+38f;

struct Offer {
  float score;
  unsigned id;
};
__device__ __forceinline__ Offer better(Offer x, Offer y) {
  if (x.id == Nobody || y.id == Nobody) return {0.f, Nobody};
  return y.score > x.score || (y.score == x.score && y.id < x.id) ? y : x;
}
// The best that a warp has.
__device__ __forceinline__ Offer best_of_warp(Offer x) {
#pragma unroll
  for (int mask = 16; mask; mask >>= 1) x = better(x, {__shfl_xor_sync(~0u, x.score, mask), __shfl_xor_sync(~0u, x.id, mask)});
  return x;
}
__device__ __forceinline__ uint64_t packed(Offer x) { return uint64_t(__float_as_uint(x.score)) << 32 | x.id; }

// 32 codes of a word: four bits each, and for six bits the two low ones apart. Stored are code + 8 or code + 32. In a word of eight codes the inputs 0 2 4 6 1 3 5 7 follow each other, so that a
// shift and a mask give two neighbours as the halves that a tensor step takes; the two low bits lie so that this fits them too.
template <int Bits>
struct Codes {
  static constexpr int Bytes = Bits == 6 ? 768 : 512;  // of a step: 32 codes for each quarter of the width and each word of a strip
  uint4 high{};
  uint2 low{};
  __device__ __forceinline__ void ask(const uint8_t* step, int seat) {
    high = __ldcs(reinterpret_cast<const uint4*>(step) + seat);
    if constexpr (Bits == 6) low = __ldcs(reinterpret_cast<const uint2*>(step + 512) + seat);
  }
  __device__ __forceinline__ static unsigned pair(unsigned four, unsigned two, int at) {
    if constexpr (Bits == 6) {
      const unsigned up = at ? four >> (4 * at - 2) : four << 2, code = (up & 0x003c003cu) | (two >> (2 * at) & 0x00030003u);
      return as_bits(__hsub2(as_halves(code | 0x64006400u), as_halves(0x64206420u)));  // 1024 + code + 32, less 1056
    } else {
      return as_bits(__hsub2(as_halves((four >> (4 * at) & 0x000f000fu) | 0x64006400u), as_halves(0x64086408u)));
    }
  }
  // With `Many` times eight rows, `apart` from each other: of each the 32 inputs of every quarter, [eight of them][thread].
  template <int Many>
  __device__ __forceinline__ void multiply(Tile (&sum)[Many], const uint4* rows, int apart = 0) const {
    multiply_with(sum, [&](int e, int j) { return rows[e * apart + j * 32]; });
  }
  // The same, and `rows_at(e, j)` gives the thread's part of the j-th eight inputs of the e-th eight rows.
  template <int Many, class At>
  __device__ __forceinline__ void multiply_with(Tile (&sum)[Many], const At& rows_at) const {
    const unsigned fours[4] = {high.x, high.y, high.z, high.w}, twos[4] = {low.x, low.x >> 8, low.y, low.y >> 8};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint2 front = make_uint2(pair(fours[j], twos[j], 0), pair(fours[j], twos[j], 1)), back = make_uint2(pair(fours[j], twos[j], 2), pair(fours[j], twos[j], 3));
#pragma unroll
      for (int e = 0; e < Many; ++e) {
        const uint4 x = rows_at(e, j);
        sum[e].add_row_column(make_uint2(x.x, x.y), front);
        sum[e].add_row_column(make_uint2(x.z, x.w), back);
      }
    }
  }
};

// Words in full, with the sums of rows::dots(). What sixteen products of a thread need is asked for at once. `Fresh`: the row was written by this very launch, and the first cache may not know that.
template <int Many, bool Fresh = false, int Width = Full>
__device__ __forceinline__ Offer in_full(const half* row, const half* matrix, int first, const int (&words)[Many]) {
  constexpr int Each = 16;
  const int lane = threadIdx.x & 31;
  float sum[Many]{};
#pragma unroll 1
  for (int at = lane; at < Width; at += Each * 32) {
    half x[Each], w[Many][Each];
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      if constexpr (Fresh) x[i] = __ushort_as_half(__ldcg(reinterpret_cast<const uint16_t*>(row) + at + i * 32));
      else x[i] = row[at + i * 32];
    }
#pragma unroll
    for (int k = 0; k < Many; ++k)
#pragma unroll
      for (int i = 0; i < Each; ++i) w[k][i] = matrix[size_t(words[k]) * Width + at + i * 32];
#pragma unroll
    for (int k = 0; k < Many; ++k)
#pragma unroll
      for (int i = 0; i < Each; ++i) sum[k] = fmaf(float(x[i]), float(w[k][i]), sum[k]);
  }
  Offer best{Least, 0};
#pragma unroll
  for (int k = 0; k < Many; ++k) {
    const float score = warp_sum(sum[k]);
    best = better(best, {score, isfinite(score) ? unsigned(first + words[k]) : Nobody});
  }
  return best;
}
}  // namespace honeypot::head
